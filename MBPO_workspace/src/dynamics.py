# PVWATT_DEV_REPAIR_V3
"""Geometry10 one-step MBPO: learned DNI/DHI/power deltas, exact pose,
clock, solar ephemeris and actuator-energy calculation. The exogenous model
uses current solar geometry and tau, never actions or future weather."""
from __future__ import annotations
from mbpo.env.simulation_clock import CLOCK
from mbpo.geometry10 import (STATE_DIM, WEATHER_DIM, POWER_DIM, TAU, PANEL_AZ, SOLAR,
    weather_features, check_batch, pose_transition, SolarContext, ACTION_SEMANTICS,
    validate_target_actuation)
from mbpo.geometry10 import POWER_NORM

import copy
import math
import numpy as np
import torch
from torch import nn
from MBPO_workspace.src.ensemble_tools import (mlp, gaussian_nll as standard_gaussian_nll, fit_group, fit_with_calibration, apply_gjs_gate, day_balanced_indices, stochastic_reward_metrics, probabilistic_acceptance_metrics)
from functools import wraps

DYNAMICS_SCHEMA = 7


class GaussianDeltaNet(nn.Module):
    """Gaussian delta network retaining the prior four-layer MLP structure."""
    def __init__(self, hidden_dim=64, input_dim=8, output_dim=3):
        super().__init__()
        self.net = mlp(int(input_dim), int(2 * output_dim), (int(hidden_dim),) * 4)

    def forward(self, x):
        mean, log_std = self.net(x).chunk(2, dim=-1)
        return mean, torch.clamp(log_std, -10.0, 2.0)


def gaussian_nll(mean, log_std, target):
    return standard_gaussian_nll(mean, log_std, target)


class DynamicsEnsemble:
    """Five-member (configurable) weather + power probabilistic ensemble."""

    def __init__(self, num_models=5, num_elites=3, hidden_dim=64,
                 lr=0.001, device='cpu', seed=0):
        if not 2 <= int(num_elites) <= int(num_models):
            raise ValueError('Invalid ensemble elite count')
        if int(hidden_dim) <= 0 or not math.isfinite(float(lr)) or lr <= 0:
            raise ValueError('Invalid network hyperparameters')
        self.device = torch.device(device)
        self.num_models = int(num_models)
        self.num_elites = int(num_elites)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        # GaussianDeltaNet builds nn.Linear layers on CPU, then moves them to
        # self.device. Give ensemble initialization a private deterministic CPU
        # RNG scope so it cannot advance SAC's global PyTorch initialization /
        # training stream. The ensemble's NumPy bootstrap RNG remains self.rng.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.weather_nets = [GaussianDeltaNet(hidden_dim, WEATHER_DIM, 2).to(self.device)
                                 for _ in range(self.num_models)]
            self.power_nets = [GaussianDeltaNet(hidden_dim, POWER_DIM, 2).to(self.device)
                               for _ in range(self.num_models)]
        self.weather_optimizers = [torch.optim.Adam(m.parameters(), lr=lr)
                                   for m in self.weather_nets]
        self.power_optimizers = [torch.optim.Adam(m.parameters(), lr=lr)
                                 for m in self.power_nets]
        self.weather_xmean = np.zeros(WEATHER_DIM, np.float32)
        self.weather_xstd = np.ones(WEATHER_DIM, np.float32)
        self.weather_ymean = np.zeros(2, np.float32)
        self.weather_ystd = np.ones(2, np.float32)
        self.power_xmean = np.zeros(POWER_DIM, np.float32)
        self.power_xstd = np.ones(POWER_DIM, np.float32)
        self.power_ymean = np.zeros(2, np.float32)
        self.power_ystd = np.ones(2, np.float32)
        self.weather_elites = list(range(self.num_elites))
        self.power_elites = list(range(self.num_elites))
        self.elites = list(self.weather_elites)  # diagnostic compatibility
        self.rng = np.random.default_rng(seed)
        self.fitted = False
        self.fit_count = 0
        self.last_metrics = {}
        self.gjs_min_days = 8

    @staticmethod
    def make_xy(replay, indices):
        states = np.asarray(replay.states[indices], np.float32)
        actions = np.asarray(replay.actions[indices], np.float32)
        nxt = np.asarray(replay.next_states[indices], np.float32)
        if (states.ndim != 2 or states.shape[1] != STATE_DIM
                or actions.shape != (len(states), 2) or nxt.shape != states.shape):
            raise ValueError('Expected geometry10 observation and 2D action transitions')
        if np.any(states[:, TAU] <= 0) or not all(
                np.isfinite(arr).all() for arr in (states, actions, nxt)):
            raise ValueError('Non-finite or terminal-start training data')
        xw = weather_features(states)
        check_batch(states); check_batch(nxt)
        if np.any(np.abs(actions)>1.0):
            raise ValueError('Invalid model-fit actions')
        yw = (nxt[:, :2] - states[:, :2]).astype(np.float32)
        # Teacher-forced next weather is used only to fit the conditional power model.
        xp = np.concatenate((states, actions, nxt[:, :2]), axis=1).astype(np.float32)
        mean = np.asarray(replay.interval_mean_power_norm[indices],np.float32)
        if mean.shape!=(len(states),) or not np.isfinite(mean).all() or ((mean<0)|(mean>1)).any():
            raise ValueError('Missing or invalid real interval-average power labels')
        yp = np.column_stack((nxt[:,2]-states[:,2],mean)).astype(np.float32)
        return xw, yw, xp, yp

    @staticmethod
    def _scalers(x, y):
        return (x.mean(0).astype(np.float32), x.std(0).clip(min=1e-4).astype(np.float32),
                y.mean(0).astype(np.float32), y.std(0).clip(min=1e-4).astype(np.float32))

    def _fit_group(self, nets, optimizers, xtrain, ytrain, xvalid, yvalid,
                   xmean, xstd, ymean, ystd, epochs, patience, batch_size):
        return fit_group(self, nets, optimizers, xtrain, ytrain, xvalid, yvalid, xmean, xstd, ymean, ystd, epochs, patience, batch_size)

    @torch.no_grad()
    def _members(self, nets, elite, inputs, xmean, xstd, ymean, ystd):
        inputs = np.asarray(inputs, dtype=np.float32)
        tx = torch.as_tensor((inputs-xmean)/xstd, dtype=torch.float32, device=self.device)
        mus, sigmas = [], []
        for k in elite:
            m, log_s = nets[k](tx)
            mus.append(m.cpu().numpy() * ystd + ymean)
            sigmas.append(np.exp(log_s.cpu().numpy()) * ystd)
        mus, sigmas = np.stack(mus).astype(np.float32), np.stack(sigmas).astype(np.float32)
        if not np.isfinite(mus).all() or not np.isfinite(sigmas).all() or np.any(sigmas < 0):
            raise FloatingPointError('Invalid ensemble distribution parameters')
        return mus, sigmas

    def _weather_features(self, states):
        return weather_features(states)

    def _power_features(self, states, actions, next_weather):
        return np.concatenate((states, actions, next_weather), axis=1).astype(np.float32)

    @staticmethod
    def _check(states, actions):
        states = np.asarray(states, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        if (states.ndim != 2 or states.shape[1] != STATE_DIM or actions.shape != (len(states), 2)
                or not np.isfinite(states).all() or not np.isfinite(actions).all()
                or np.any(np.abs(actions) > 1.0)):
            raise ValueError('Dynamics expects finite geometry10 states and bounded (N,2) actions')
        return states, actions

    def _fit_base(self, replay, *, holdout_fraction=0.2, max_samples=6000,
            epochs=12, patience=4, batch_size=256,
            stochastic_validation_indices=None, min_acceptance_fraction=0.25,
            acceptance_bootstrap_replicates=1000, acceptance_confidence=0.95,
            acceptance_max_std=None):
        if acceptance_max_std is not None and (not math.isfinite(float(acceptance_max_std))
                                               or float(acceptance_max_std) <= 0):
            raise ValueError('Invalid acceptance epistemic cutoff')
        if len(replay) < 2*int(batch_size):
            raise ValueError('Insufficient real transitions')
        train, holdout = replay.scenario_split(holdout_fraction,
                                              seed=int(self.rng.integers(0, 2**31)))
        if len(train) < 16 or len(holdout) < 16:
            raise ValueError('Insufficient held-out model rows')
        if len(train) > max_samples:
            train = self.rng.choice(train, int(max_samples), replace=False)
        if len(holdout) > max_samples:
            # Keep every selected day represented in early stopping/elite selection.
            n_days = len(np.unique(replay.scenario_ids[holdout]))
            if int(max_samples) < n_days:
                raise ValueError('Model selection sample cap cannot represent every day')
            holdout = day_balanced_indices(replay, holdout, max_per_day=int(max_samples)//n_days)
        xwt, ywt, xpt, ypt = self.make_xy(replay, train)
        xwv, ywv, xpv, ypv = self.make_xy(replay, holdout)
        if self.fit_count == 0:
            (self.weather_xmean, self.weather_xstd,
             self.weather_ymean, self.weather_ystd) = self._scalers(xwt, ywt)
            (self.power_xmean, self.power_xstd,
             self.power_ymean, self.power_ystd) = self._scalers(xpt, ypt)
        we, ws = self._fit_group(
            self.weather_nets, self.weather_optimizers, xwt, ywt, xwv, ywv,
            self.weather_xmean, self.weather_xstd, self.weather_ymean, self.weather_ystd,
            epochs, patience, batch_size)
        pe, ps = self._fit_group(
            self.power_nets, self.power_optimizers, xpt, ypt, xpv, ypv,
            self.power_xmean, self.power_xstd, self.power_ymean, self.power_ystd,
            epochs, patience, batch_size)
        self.weather_elites, self.power_elites = we, pe
        self.elites = list(we)
        # The power assessment uses WEATHER PREDICTED BY THE MODEL, not true next weather.
        states = np.asarray(replay.states[holdout], np.float32)
        actions = np.asarray(replay.actions[holdout], np.float32)
        next_states = np.asarray(replay.next_states[holdout], np.float32)
        mw, _sw = self._members(self.weather_nets, we, xwv,
                                self.weather_xmean, self.weather_xstd,
                                self.weather_ymean, self.weather_ystd)
        weather = np.clip(states[:, :2] + mw.mean(0), 0., 1.)
        mp, _sp = self._members(self.power_nets, pe,
                                self._power_features(states, actions, weather),
                                self.power_xmean, self.power_xstd,
                                self.power_ymean, self.power_ystd)
        # Score raw conditional means, not clipped predictions, for the skill gate.
        predicted = np.column_stack((states[:,:2]+mw.mean(0),states[:,2]+mp.mean(0)[:,0],mp.mean(0)[:,1]))
        truth = np.column_stack((next_states[:,:3],ypv[:,1]))
        persist = np.column_stack((states[:,:3],states[:,2]))
        rmse = np.sqrt(np.mean(np.square(predicted-truth), axis=0))
        persist_rmse = np.sqrt(np.mean(np.square(persist-truth), axis=0))
        # Floor only the denominator, not the persistence error in the
        # numerator. A strictly positive score must mean strictly lower RMSE.
        p_power, e_power = float(persist_rmse[2]), float(rmse[2])
        p_all, e_all = float(np.linalg.norm(persist_rmse)), float(np.linalg.norm(rmse))
        skill_power = (p_power-e_power)/max(p_power,1e-8)
        skill_all = (p_all-e_all)/max(p_all,1e-8)
        p_interval,e_interval=float(persist_rmse[3]),float(rmse[3])
        skill_interval=(p_interval-e_interval)/max(p_interval,1e-8)
        self.last_metrics = {
            'model_val_nll': float((np.mean([ws[i] for i in we]) / 2.0
                                    + np.mean([ps[i] for i in pe]) / 2.0) / 2.0),
            'model_val_dni_rmse_norm': float(rmse[0]),
            'model_val_dhi_rmse_norm': float(rmse[1]),
            'model_val_power_rmse_norm': float(rmse[2]),
            'model_persistence_power_rmse_norm': float(persist_rmse[2]),
            'model_skill_power_vs_persistence': float(skill_power),
            'model_skill_all_channels_vs_persistence': float(skill_all),
            'model_val_interval_mean_power_rmse_norm': e_interval,
            'model_persistence_interval_mean_power_rmse_norm': p_interval,
            'model_skill_interval_mean_power_vs_persistence': skill_interval,
            'model_train_rows': int(len(train)), 'model_holdout_rows': int(len(holdout)),
            'model_train_scenarios': int(len(np.unique(replay.scenario_ids[train]))),
            'model_holdout_scenarios': int(len(np.unique(replay.scenario_ids[holdout]))),
            'model_selection_scenarios': int(len(np.unique(replay.scenario_ids[holdout]))),
            'model_selection_rows': int(len(holdout)),
            'model_elites_weather': list(map(int, we)),
            'model_elites_power': list(map(int, pe)),
            # Selection days are reused for early stopping: do NOT treat these
            # numbers as an independent final model generalization estimate.
            'model_metrics_role': ('selection_diagnostics_plus_independent_acceptance_gate'
                if stochastic_validation_indices is not None else 'selection_diagnostics_only'),
        }
        self.fit_count += 1  # Do not advance on unsuccessful split or model fitting.
        self.fitted = True
        # Evaluate the exact stochastic distribution used by MBPO. A single
        # draw over all rows is too noisy; use 16 iid draws on <=32 chronological
        # rows per independent acceptance day. This gate is disjoint from
        # model fitting/early stopping; final policy test days remain separate.
        stochastic_indices = (holdout if stochastic_validation_indices is None
                              else np.asarray(stochastic_validation_indices, dtype=np.int64))
        if stochastic_indices.ndim != 1 or not len(stochastic_indices):
            raise ValueError('Independent stochastic acceptance split is empty')
        stoch_idx=day_balanced_indices(replay,stochastic_indices,max_per_day=32)
        stoch_states=np.asarray(replay.states[stoch_idx],np.float32)
        stoch_actions=np.asarray(replay.actions[stoch_idx],np.float32)
        sampled=[]; support=[]
        for draw_id in range(16):
            outcome,uncertainty=self.predict_outcome(stoch_states,stoch_actions,stochastic=True,
                rng=np.random.default_rng(12801+self.fit_count*100+draw_id),
                record=False,clip_to_bounds=False)
            raw=np.column_stack((stoch_states[:,:3]+outcome[:,:3],outcome[:,3]))
            # Same learned-output support and epistemic filter as StructuredFakeEnv.
            # Geometry, clock and analytic actuator reward remain in that environment.
            valid=(np.isfinite(outcome).all(1)&np.isfinite(raw).all(1)
                   &((raw>=0.)&(raw<=1.)).all(1)
                   &np.isfinite(uncertainty)&(uncertainty>=0))
            if acceptance_max_std is not None:
                valid &= uncertainty <= float(acceptance_max_std)
            sampled.append(outcome[:,3])
            support.append(valid)
        self.last_metrics.update(stochastic_reward_metrics(
            stoch_states,
            np.asarray(replay.interval_mean_power_norm[stoch_idx],float),
            np.asarray(replay.scenario_ids[stoch_idx]),
            np.stack(sampled),np.stack(support),
            power_norm=POWER_NORM,kwh_per_w=CLOCK.kwh_per_w,
            min_acceptance_fraction=min_acceptance_fraction,
            bootstrap_replicates=acceptance_bootstrap_replicates,
            confidence=acceptance_confidence,
            seed=12801+self.fit_count*1009))
        self.last_metrics.update(probabilistic_acceptance_metrics(
            stoch_states, np.asarray(replay.interval_mean_power_norm[stoch_idx],float),
            np.asarray(replay.scenario_ids[stoch_idx]), np.stack(sampled),
            power_norm=POWER_NORM, kwh_per_w=CLOCK.kwh_per_w,
            bootstrap_replicates=acceptance_bootstrap_replicates,
            confidence=acceptance_confidence, seed=12801+self.fit_count*1009))
        if stochastic_validation_indices is None:
            self.last_metrics['model_holdout_bootstrap_role'] = 'selection_only; stability diagnostic only'
        return dict(self.last_metrics)

    @wraps(_fit_base)
    def fit(self, replay, **kwargs):
        return fit_with_calibration(self, replay, **kwargs)

    @torch.no_grad()
    def predict_outcome_distribution(self, states, actions):
        """Deterministic ensemble-mixture moments (delta channels).\n
        Power variance approximates aleatoric uncertainty conditional on mean
        next weather; external coverage tests must assess its calibration.
        """
        if not self.fitted:
            raise RuntimeError('Dynamics ensemble not fitted')
        states, actions = self._check(states, actions)
        wmu, wsd = self._members(self.weather_nets, self.weather_elites,
                                 self._weather_features(states),
                                 self.weather_xmean, self.weather_xstd,
                                 self.weather_ymean, self.weather_ystd)
        weather = np.clip(states[:, :2] + wmu.mean(0), 0., 1.)
        pmu, psd = self._members(self.power_nets, self.power_elites,
                                 self._power_features(states, actions, weather),
                                 self.power_xmean, self.power_xstd,
                                 self.power_ymean, self.power_ystd)
        # The deterministic predictive mean is clipped by the same physical
        # observation bounds as a model-generated transition.
        mean = np.column_stack((weather-states[:,:2],
             np.clip(states[:,2]+pmu.mean(0)[:,0],0.,1.)-states[:,2],np.clip(pmu.mean(0)[:,1],0.,1.)))
        ale = np.concatenate((np.sqrt(np.mean(wsd**2, axis=0)),
                              np.sqrt(np.mean(psd**2, axis=0))), axis=1)
        epi = np.concatenate((wmu.std(0), pmu.std(0)), axis=1)
        total = np.sqrt(ale**2 + epi**2)
        norm_scale = np.concatenate((self.weather_ystd, self.power_ystd))
        score = np.sqrt(np.mean((epi/np.maximum(norm_scale[None, :], 1e-8))**2, axis=1))
        if not all(np.isfinite(v).all() for v in (mean, ale, epi, total, score)):
            raise FloatingPointError('Nonfinite model distribution')
        return (mean.astype(np.float32), ale.astype(np.float32), epi.astype(np.float32),
                total.astype(np.float32), score.astype(np.float32))

    @torch.no_grad()
    def predict_outcome(self, states, actions, stochastic=True, *, rng=None, record=True,
                      clip_to_bounds=True):
        """One-step weather first, then response; action never controls weather."""
        if not self.fitted:
            raise RuntimeError('Dynamics ensemble not fitted')
        states, actions = self._check(states, actions)
        rng = self.rng if rng is None else rng
        wmu, wsd = self._members(self.weather_nets, self.weather_elites,
                                 self._weather_features(states),
                                 self.weather_xmean, self.weather_xstd,
                                 self.weather_ymean, self.weather_ystd)
        if stochastic:
            ix = rng.integers(len(self.weather_elites), size=len(states))
            ii = np.arange(len(states))
            dw = wmu[ix, ii] + wsd[ix, ii]*rng.normal(size=(len(states), 2))
        else:
            dw = wmu.mean(0)
        raw_weather = states[:, :2]+dw
        if not np.isfinite(raw_weather).all(): raise FloatingPointError('Nonfinite raw weather sample')
        # Keep power-network inputs inside their training feature domain. For
        # accepted samples raw_weather is already in [0,1], so this is exact.
        power_weather = np.clip(raw_weather, 0., 1.)
        if clip_to_bounds:
            dw = power_weather - states[:, :2]
        else:
            dw = raw_weather - states[:, :2]
        pmu, psd = self._members(self.power_nets, self.power_elites,
                                 self._power_features(states, actions, power_weather),
                                 self.power_xmean, self.power_xstd,
                                 self.power_ymean, self.power_ystd)
        if stochastic:
            ix = rng.integers(len(self.power_elites), size=len(states))
            dp = pmu[ix, np.arange(len(states))] + psd[ix, np.arange(len(states))]*rng.normal(size=(len(states), 2))
        else:
            dp = pmu.mean(0)
        raw_power = states[:, 2:3]+dp[:,:1]
        raw_mean = dp[:,1:2]
        if not np.isfinite(raw_power).all() or not np.isfinite(raw_mean).all(): raise FloatingPointError('Nonfinite raw power sample')
        dp = (np.clip(raw_power, 0., 1.) if clip_to_bounds else raw_power) - states[:, 2:3]
        if record:
            self.last_sample_diagnostics = {
                'raw_weather_outside':int(((raw_weather<0)|(raw_weather>1)).any(axis=1).sum()),
                'raw_power_outside':int(((raw_power<0)|(raw_power>1)).any(axis=1).sum()),
                'raw_interval_power_outside':int(((raw_mean<0)|(raw_mean>1)).any(axis=1).sum())}
        score = np.sqrt(np.mean(np.column_stack((wmu.std(0)/self.weather_ystd,pmu.std(0)/self.power_ystd))**2,axis=1))
        mean = np.clip(raw_mean,0.,1.) if clip_to_bounds else raw_mean
        return np.concatenate((dw,dp,mean),axis=1).astype(np.float32),score.astype(np.float32)

    def predict_delta(self,states,actions,stochastic=True,**kwargs):
        # Compatibility: state delta remains strictly three-dimensional.
        outcome,score=self.predict_outcome(states,actions,stochastic=stochastic,**kwargs)
        return outcome[:,:3],score

    def predict_distribution(self,states,actions):
        mean,ale,epi,total,score=self.predict_outcome_distribution(states,actions)
        return mean[:,:3],ale[:,:3],epi[:,:3],total[:,:3],score

    def _state_dict_base(self):
        return {
            'schema': DYNAMICS_SCHEMA, 'action_semantics': ACTION_SEMANTICS,
            'state_dim': STATE_DIM, 'num_models': self.num_models,
            'num_elites': self.num_elites, 'hidden_dim': self.hidden_dim, 'lr': self.lr,
            'weather_nets': [m.state_dict() for m in self.weather_nets],
            'power_nets': [m.state_dict() for m in self.power_nets],
            'weather_optimizers': [o.state_dict() for o in self.weather_optimizers],
            'power_optimizers': [o.state_dict() for o in self.power_optimizers],
            'weather_xmean': self.weather_xmean, 'weather_xstd': self.weather_xstd,
            'weather_ymean': self.weather_ymean, 'weather_ystd': self.weather_ystd,
            'power_xmean': self.power_xmean, 'power_xstd': self.power_xstd,
            'power_ymean': self.power_ymean, 'power_ystd': self.power_ystd,
            'weather_elites': self.weather_elites, 'power_elites': self.power_elites,
            'rng': self.rng.bit_generator.state, 'fitted': self.fitted,
            'fit_count': self.fit_count, 'last_metrics': self.last_metrics,
        }

    def state_dict(self):
        data = self._state_dict_base()
        data['model_backend'] = 'torch_gaussian_interval_ensemble_v2'
        data['gjs_quantile'] = getattr(self, 'gjs_quantile', None)
        data['gjs_threshold'] = getattr(self, 'gjs_threshold', None)
        data['gjs_min_days'] = int(getattr(self,'gjs_min_days',8))
        return data

    def _load_state_dict_base(self, data):
        if data.get('action_semantics') != ACTION_SEMANTICS:
            raise ValueError('Dynamics checkpoint uses incompatible action semantics')
        if data.get('schema') != DYNAMICS_SCHEMA or data.get('state_dim') != STATE_DIM:
            raise ValueError('Dynamics architecture changed: old MBPO model checkpoints cannot be resumed')
        if (data['num_models'],data['num_elites'],data['hidden_dim'],data['lr']) != (
                self.num_models,self.num_elites,self.hidden_dim,self.lr):
            raise ValueError('Dynamics ensemble hyperparameters mismatch')
        for field, nets in (('weather_nets',self.weather_nets),('power_nets',self.power_nets)):
            if len(data[field]) != len(nets):
                raise ValueError('Incorrect saved dynamics network count')
            for net, saved in zip(nets,data[field]):
                net.load_state_dict(saved)
        for field, opts in (('weather_optimizers',self.weather_optimizers),('power_optimizers',self.power_optimizers)):
            if len(data[field]) != len(opts):
                raise ValueError('Incorrect saved dynamics optimizer count')
            for opt, saved in zip(opts,data[field]):
                opt.load_state_dict(saved)
        for field in ('weather_xmean','weather_xstd','weather_ymean','weather_ystd',
                      'power_xmean','power_xstd','power_ymean','power_ystd'):
            saved = np.asarray(data[field],dtype=np.float32)
            if saved.shape != getattr(self,field).shape or not np.isfinite(saved).all() or (field.endswith('std') and np.any(saved <= 0)):
                raise ValueError(f'Invalid saved dynamics scaler: {field}')
            setattr(self, field, saved)
        self.weather_elites = list(map(int,data['weather_elites']))
        self.power_elites = list(map(int,data['power_elites']))
        if (len(self.weather_elites) != self.num_elites or len(self.power_elites) != self.num_elites
                or len(set(self.weather_elites)) != self.num_elites
                or len(set(self.power_elites)) != self.num_elites
                or any(k<0 or k>=self.num_models for k in self.weather_elites+self.power_elites)):
            raise ValueError('Invalid saved elite network indices')
        self.elites = list(self.weather_elites)
        self.rng.bit_generator.state = data['rng']
        self.fitted, self.fit_count = bool(data['fitted']), int(data['fit_count'])
        self.last_metrics = dict(data['last_metrics'])

    def load_state_dict(self, data):
        if data.get('model_backend') != 'torch_gaussian_interval_ensemble_v2':
            raise ValueError('Incompatible dynamics backend; start a fresh run')
        if hasattr(self, 'gjs_quantile') and self.gjs_quantile != data.get('gjs_quantile'):
            raise ValueError('GJS calibration configuration changed')
        saved_min_days=int(data.get('gjs_min_days',8))
        if int(getattr(self,'gjs_min_days',8))!=saved_min_days:
            raise ValueError('GJS independent-day minimum changed')
        self._load_state_dict_base(data)
        self.gjs_min_days=saved_min_days
        self.gjs_quantile = data.get('gjs_quantile')
        self.gjs_threshold = data.get('gjs_threshold')
        if self.gjs_quantile is not None and not 0 < float(self.gjs_quantile) < 1:
            raise ValueError('Invalid GJS checkpoint quantile')
        if self.gjs_threshold is not None and (not math.isfinite(float(self.gjs_threshold)) or self.gjs_threshold < 0):
            raise ValueError('Invalid GJS checkpoint threshold')


class StructuredFakeEnv:
    """Reconstruct exact finite-horizon pose transitions and net-energy reward."""
    def __init__(self, ensemble, reference_env):
        self.ensemble = ensemble
        self.solar_context = SolarContext(reference_env)
        self.reference_physics = reference_env.unwrapped
        self.last_feasibility = {}
        e = reference_env.unwrapped
        self.movement_penalty = float(e.movement_penalty)
        self.movement_cost_mode = str(e.movement_cost_mode)
        self.actuator_power_w = float(e.actuator_power_w)
        self.slew_rate_tilt_deg_s = float(e.slew_rate_tilt_deg_s)
        self.slew_rate_azimuth_deg_s = float(e.slew_rate_azimuth_deg_s)
        # Test doubles and legacy reference environments may not expose
        # command-step limits. In that case preserve the original unbounded
        # Geometry10 transition; the real PV environment supplies both values.
        self.max_delta_tilt_deg = getattr(e, 'max_delta_tilt', None)
        self.max_delta_azimuth_deg = getattr(e, 'max_delta_azimuth', None)
        self.interval_hours = float(e.interval_hours)
        self.power_norm = float(POWER_NORM)
        self.horizon = int(reference_env.horizon)
        if (self.horizon <= 0 or self.horizon != CLOCK.horizon
                or self.horizon != int(e.num_action_steps)
                or self.horizon != int(e.periods)-1
                or not np.isclose(self.interval_hours, CLOCK.control_dt_h,
                                  rtol=0.0, atol=1e-12)):
            raise ValueError('Fake and real environment must share the canonical Geometry10 clock')
        validate_target_actuation(
            self.movement_cost_mode, self.movement_penalty, self.actuator_power_w,
            self.slew_rate_tilt_deg_s, self.slew_rate_azimuth_deg_s, self.interval_hours)

    def _step_base(self, states, actions, max_std=None, stochastic=True, *, scenario_ids=None,
             project_to_bounds=True):
        """One-step synthetic transition.

        ``project_to_bounds=True`` is retained for bounded diagnostic predictions.
        MBPO training explicitly sets it to False: out-of-support model samples are
        rejected, never projected onto a boundary and inserted into replay.
        """
        from mbpo.env.pvlib_physics import actuator_movement_cost_kwh
        states = np.asarray(states, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        states = check_batch(states)
        if states.ndim != 2 or not len(states):
            raise ValueError('Expected nonempty geometry10 rollout batch')
        if actions.shape != (len(states), 2) or not np.isfinite(actions).all() or np.any(np.abs(actions) > 1.0):
            raise ValueError('Invalid synthetic action batch')
        if not isinstance(project_to_bounds, (bool, np.bool_)):
            raise ValueError('project_to_bounds must be boolean')

        # Preserve the policy command exactly; only geometry/time are reconstructed.
        next_solar = self.solar_context.next(states, scenario_ids)
        new_tilt, new_az, tau, executed_tilt, executed_az, done = pose_transition(
            states, actions, self.horizon,
            max_delta_tilt_deg=self.max_delta_tilt_deg,
            max_delta_azimuth_deg=self.max_delta_azimuth_deg)
        delta, uncertainty = self.ensemble.predict_outcome(
            states, actions, stochastic=stochastic, clip_to_bounds=bool(project_to_bounds))
        delta = np.asarray(delta, dtype=np.float32)
        uncertainty = np.asarray(uncertainty, dtype=np.float32)
        if delta.shape != (len(states), 4) or uncertainty.shape != (len(states),):
            raise ValueError('Invalid ensemble prediction dimensions')

        finite_prediction = (np.isfinite(delta).all(axis=1)
                             & np.isfinite(uncertainty) & (uncertainty >= 0))
        raw_next = states[:, :3] + delta[:,:3]
        interval_mean = delta[:,3]
        support_valid = (np.isfinite(raw_next).all(axis=1)
                         & ((raw_next >= 0.0) & (raw_next <= 1.0)).all(axis=1)
                         & (interval_mean>=0.) & (interval_mean<=1.))

        nxt = np.empty_like(states)
        nxt[:, :3] = raw_next
        nxt[:, 3] = new_tilt
        nxt[:, PANEL_AZ] = new_az
        nxt[:, SOLAR] = next_solar
        nxt[:, TAU] = tau
        self.last_interval_mean_power_norm = interval_mean.copy()
        gross = interval_mean * self.power_norm * CLOCK.kwh_per_w

        if self.movement_penalty <= 0:
            movement = np.zeros(len(states), dtype=np.float64)
        else:
            movement = np.asarray([
                actuator_movement_cost_kwh(
                    float(dt), float(da), actuator_power_w=self.actuator_power_w,
                    slew_rate_tilt_deg_s=self.slew_rate_tilt_deg_s,
                    slew_rate_azimuth_deg_s=self.slew_rate_azimuth_deg_s,
                    scale=self.movement_penalty)
                for dt, da in zip(executed_tilt, executed_az)
            ], dtype=np.float64)
        self.last_movement_kwh = movement.copy()
        reward = (gross - movement).astype(np.float32)

        mask = (finite_prediction & support_valid
                & np.isfinite(nxt).all(axis=1) & np.isfinite(reward))
        uncertainty_rejected = 0
        if max_std is not None:
            if not math.isfinite(float(max_std)) or float(max_std) <= 0:
                raise ValueError('Invalid epistemic cutoff')
            uncertainty_rejected = int((mask & (uncertainty > float(max_std))).sum())
            mask &= uncertainty <= float(max_std)

        self.last_feasibility = dict(getattr(self.ensemble, 'last_sample_diagnostics', {}))
        self.last_feasibility.update({
            'model_support_rejected': int((finite_prediction & ~support_valid).sum()),
            'model_invalid_prediction_rejected': int((~finite_prediction).sum()),
            'model_uncertainty_rejected': uncertainty_rejected,
        })
        if np.any(mask):
            check_batch(nxt[mask])

        # The operational power envelope is intentionally diagnostic only. Its
        # isotropic/temperature/albedo assumptions are not a rigorous support set.
        from mbpo.audit_support import envelope_counts
        e = self.reference_physics
        if all(hasattr(e, k) for k in ('area', 'efficiency', 'power_model')) and np.any(mask):
            self.last_feasibility.update(envelope_counts(nxt[mask], e))

        # Invalid rows are explicit sentinels. Callers must honor ``mask``.
        nxt[~mask] = np.nan
        reward[~mask] = np.nan
        return nxt, reward, done, uncertainty, mask

    @wraps(_step_base)
    def step(self, states, actions, *args, **kwargs):
        result=self._step_base(states, actions, *args, **kwargs)
        # Bounded predictions are diagnostics, not training data. The training
        # call explicitly passes project_to_bounds=False and retains every gate.
        return result if kwargs.get('project_to_bounds',True) else apply_gjs_gate(self,states,actions,result)
