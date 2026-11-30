#!/usr/bin/env python3
"""Focused V1.2 installer for the SB3 multirate PV-tracking repository.

Base reference: hossein-omidi/mbpo_custom, SB3-multirate-v1
Base commit inspected: a5c5140e297132946c71885c80417ec244e797e4

The installer uses exact source anchors, checks every change before writing,
creates a timestamped backup, and supports --check / --rollback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

PATCH_VERSION = "1.2"
PATCH_DIR = Path(__file__).resolve().parent


def add(ops, rel, old, new, expected=1):
    ops.setdefault(rel, []).append((old, new, expected))


def build_operations():
    ops = {}

    # ------------------------------------------------------------------
    # 1. Canonical multirate clock: retain 300 s weather/control, use 15 s
    #    midpoint integration, and expose one explicit versioned contract.
    # ------------------------------------------------------------------
    add(ops, "mbpo/env/simulation_clock.py",
        "    integration_dt_s: int = 30",
        "    integration_dt_s: int = 15")
    add(ops, "mbpo/env/simulation_clock.py",
        """        if self.control_dt_s % self.integration_dt_s:
            raise ValueError('Integration step must divide the control interval')""",
        """        if self.weather_dt_s != self.control_dt_s:
            raise ValueError('This PV protocol requires one shared weather/control interval')
        if self.weather_dt_s % self.integration_dt_s or self.control_dt_s % self.integration_dt_s:
            raise ValueError('Integration step must divide both weather and control intervals')
        if self.episode_duration_s % self.control_dt_s:
            raise ValueError('Episode duration must be an integer number of control intervals')""")
    add(ops, "mbpo/env/simulation_clock.py",
        """    @property
    def horizon(self): return self.episode_duration_s // self.control_dt_s""",
        """    @property
    def episode_start_hour_utc(self):
        hour, minute = map(int, self.episode_start_utc.split(':'))
        return hour + minute / 60.0

    @property
    def horizon(self): return self.episode_duration_s // self.control_dt_s""")
    add(ops, "mbpo/env/simulation_clock.py",
        """    def contract(self):
        return dict(weather_dt_s=self.weather_dt_s, control_dt_s=self.control_dt_s,
                    integration_dt_s=self.integration_dt_s, episode_duration_s=self.episode_duration_s,
                    episode_start_utc=self.episode_start_utc, horizon=self.horizon, periods=self.periods,
                    quadrature='common_composite_midpoint', weather_reconstruction='point_linear_closure_residual_v1',
                    actuator='sequential_tilt_first_constant_rate_signed_azimuth_v1',
                    reward='integrated_gross_minus_analytic_motor_v1')

# Change only this numerical parameter, after the convergence gate. New run required.
CLOCK = SimulationClock(integration_dt_s=30)""",
        """    def contract(self):
        return dict(contract_version='geometry10_multirate_v2',
                    weather_dt_s=self.weather_dt_s, control_dt_s=self.control_dt_s,
                    integration_dt_s=self.integration_dt_s, integration_substeps=self.substeps,
                    episode_duration_s=self.episode_duration_s,
                    episode_start_utc=self.episode_start_utc,
                    episode_start_hour_utc=self.episode_start_hour_utc,
                    horizon=self.horizon, periods=self.periods,
                    quadrature='common_composite_midpoint',
                    weather_reconstruction='point_linear_closure_residual_v1',
                    actuator='sequential_tilt_first_constant_rate_signed_azimuth_v1',
                    reward='integrated_gross_minus_analytic_motor_v1')

# V1.2: 15 s passed the stored four-day convergence comparison. New run required.
CLOCK = SimulationClock(integration_dt_s=15)""")

    # Derive the PVTrackingEnv default episode grid from the canonical clock.
    add(ops, "mbpo/env/pv_tracking.py",
        """DEFAULT_START_TIME = '08:45'
DEFAULT_PERIODS = 196
DEFAULT_FREQ = '5min'
DEFAULT_EPISODE_STEPS = DEFAULT_PERIODS - 1  # 195 transitions per episode
DEFAULT_CONTROL_INTERVAL_MINUTES = 5.0""",
        """from mbpo.env.simulation_clock import CLOCK

DEFAULT_START_TIME = CLOCK.episode_start_utc
DEFAULT_PERIODS = CLOCK.periods
DEFAULT_FREQ = CLOCK.freq
DEFAULT_EPISODE_STEPS = CLOCK.horizon
DEFAULT_CONTROL_INTERVAL_MINUTES = CLOCK.control_dt_s / 60.0""")
    add(ops, "mbpo/env/pv_tracking.py",
        """            info.update(integration_dt_s=CLOCK.integration_dt_s, control_dt_s=CLOCK.control_dt_s,
                decision_timestamp_utc=self.times[self.step_index-1].isoformat(),
                response_timestamp_utc=self.current_time.isoformat(),
                movement_seconds=interval_result.movement_seconds,
                integration_weather_nodes=interval_result.nodes.tolist())""",
        """            info.update(
                weather_dt_s=CLOCK.weather_dt_s,
                integration_dt_s=CLOCK.integration_dt_s,
                control_dt_s=CLOCK.control_dt_s,
                integration_substeps=CLOCK.substeps,
                clock_contract_version=CLOCK.contract()['contract_version'],
                decision_timestamp_utc=self.times[self.step_index-1].isoformat(),
                response_timestamp_utc=self.current_time.isoformat(),
                movement_seconds=interval_result.movement_seconds,
                integration_weather_nodes=interval_result.nodes.tolist())""")

    add(ops, "mbpo/env/interval_physics.py",
        """    if any((b-a).total_seconds()!=clock.control_dt_s for a,b in zip(times[:-1],times[1:])) or times[0].strftime('%H:%M')!=clock.episode_start_utc or times[0].utcoffset().total_seconds()!=0:
        raise ValueError('Unexpected physical clock')""",
        """    if (clock.weather_dt_s != clock.control_dt_s
            or any((b-a).total_seconds()!=clock.weather_dt_s for a,b in zip(times[:-1],times[1:]))
            or times[0].strftime('%H:%M')!=clock.episode_start_utc
            or times[0].utcoffset().total_seconds()!=0):
        raise ValueError('Weather timestamps do not match the canonical multirate clock')""")

    # ------------------------------------------------------------------
    # 2. Runtime clock and energy-accounting guards at the environment edge.
    # ------------------------------------------------------------------
    add(ops, "SAC_workspace/src/environment/environment.py",
        "from mbpo.geometry10 import (MODE, STATE_DIM, TAU, FEATURE_NAMES, LOW, HIGH,",
        "from mbpo.env.simulation_clock import CLOCK\nfrom mbpo.geometry10 import (MODE, STATE_DIM, TAU, FEATURE_NAMES, LOW, HIGH,")
    add(ops, "SAC_workspace/src/environment/environment.py",
        """        from mbpo.env.simulation_clock import CLOCK
        if self.env.multirate_enabled and (self.horizon != CLOCK.horizon or not np.isclose(self.env.interval_hours, CLOCK.control_dt_h)):
            raise ValueError('Canonical clock mismatch')""",
        """        if self.env.multirate_enabled:
            clock_ok = (
                self.horizon == CLOCK.horizon
                and int(self.env.periods) == CLOCK.periods
                and str(self.env.start_time) == CLOCK.episode_start_utc
                and str(self.env.freq) == CLOCK.freq
                and str(self.env.location.tz).upper() == 'UTC'
                and np.isclose(self.env.interval_hours, CLOCK.control_dt_h, rtol=0, atol=1e-12)
            )
            if not clock_ok:
                raise ValueError('Resolved physical environment differs from the canonical multirate clock')""")
    add(ops, "SAC_workspace/src/environment/environment.py",
        """        if getattr(self.env, 'power_model', 'legacy') == 'pvwatts_sapm':""",
        """        if self.env.multirate_enabled:
            if (info.get('clock_contract_version') != CLOCK.contract()['contract_version']
                    or int(info.get('weather_dt_s', -1)) != CLOCK.weather_dt_s
                    or int(info.get('control_dt_s', -1)) != CLOCK.control_dt_s
                    or int(info.get('integration_dt_s', -1)) != CLOCK.integration_dt_s
                    or int(info.get('integration_substeps', -1)) != CLOCK.substeps):
                raise RuntimeError('Transition metadata violates the canonical multirate clock')
            nodes = np.asarray(info.get('integration_weather_nodes'), dtype=float)
            if nodes.shape != (CLOCK.substeps, 8) or not np.isfinite(nodes).all():
                raise RuntimeError('Within-interval weather quadrature does not match the clock')
            decision = pd.Timestamp(info['decision_timestamp_utc'])
            response = pd.Timestamp(info['response_timestamp_utc'])
            if (response - decision).total_seconds() != CLOCK.control_dt_s:
                raise RuntimeError('Decision and response timestamps are not one control interval apart')
            if float(info['movement_seconds']) > CLOCK.control_dt_s + 1e-8:
                raise RuntimeError('Actuator movement exceeds the available control interval')
            expected_interval_energy = float(info['interval_mean_power_w']) * CLOCK.kwh_per_w
            if not np.isclose(expected_interval_energy, float(info['energy_kwh']), rtol=0, atol=1e-10):
                raise RuntimeError('Integrated interval power and gross energy are inconsistent')
        if getattr(self.env, 'power_model', 'legacy') == 'pvwatts_sapm':""")

    add(ops, "SB3_workspace/env.py",
        """    if not np.isclose(float(getattr(base, 'interval_hours', np.nan)),
                       float(interval_seconds) / 3600.0, rtol=0.0, atol=1e-12):
        raise ValueError('Physical interval_hours is not the audited 5-minute interval')
    times = getattr(base, 'times', None)""",
        """    if int(horizon) != CLOCK.horizon or int(interval_seconds) != CLOCK.control_dt_s:
        raise ValueError('Native Geometry10 adapter arguments differ from the canonical clock')
    if not np.isclose(float(getattr(base, 'interval_hours', np.nan)),
                       float(interval_seconds) / 3600.0, rtol=0.0, atol=1e-12):
        raise ValueError('Physical interval_hours differs from the configured control interval')
    if not bool(getattr(base, 'multirate_enabled', False)):
        raise ValueError('Native Geometry10 training requires the multirate physical simulator')
    if (str(getattr(base, 'start_time', '')) != CLOCK.episode_start_utc
            or str(getattr(base, 'freq', '')) != CLOCK.freq
            or str(getattr(base.location, 'tz', '')).upper() != 'UTC'
            or CLOCK.weather_dt_s != CLOCK.control_dt_s):
        raise ValueError('Physical weather/control grid differs from the canonical clock')
    times = getattr(base, 'times', None)""")
    add(ops, "SB3_workspace/env.py",
        """    return {'horizon': int(horizon), 'interval_seconds': int(interval_seconds),
            'interval_hours': float(interval_seconds) / 3600.0}""",
        """    return {'horizon': int(horizon), 'interval_seconds': int(interval_seconds),
            'interval_hours': float(interval_seconds) / 3600.0,
            'clock_contract': CLOCK.contract()}""")

    # ------------------------------------------------------------------
    # 3. MBPO: empirical disagreement gate + independent day-level skill gate.
    # ------------------------------------------------------------------
    add(ops, "MBPO_workspace/src/config.py",
        "from SAC_workspace.src.config.config import (",
        "from mbpo.env.simulation_clock import CLOCK\nfrom SAC_workspace.src.config.config import (")
    add(ops, "MBPO_workspace/src/config.py",
        """    gjs_quantile:float|None=None

    def validate(self):
        if self.gjs_quantile is not None and not 0 < self.gjs_quantile < 1:
            raise ValueError("Invalid GJS calibration quantile")
        if self.gjs_quantile is not None and self.min_holdout_scenarios < 8:
            raise ValueError('GJS requires at least eight independent days in each split')""",
        """    # Empirical disagreement quantile; this is not a conformal coverage guarantee.
    gjs_quantile:float|None=0.95
    model_acceptance_samples:int=16
    model_acceptance_rows_per_day:int=32
    model_acceptance_min_day_fraction:float=0.80
    model_acceptance_confidence:float=0.95

    def validate(self):
        if self.gjs_quantile is not None and not 0 < self.gjs_quantile < 1:
            raise ValueError("Invalid GJS disagreement quantile")
        if self.min_holdout_scenarios < 8:
            raise ValueError('Independent day-level acceptance requires at least eight days in each split')
        if self.model_acceptance_samples < 8 or self.model_acceptance_rows_per_day < 8:
            raise ValueError('Independent model acceptance requires at least eight draws and rows per day')
        if not math.isfinite(float(self.model_acceptance_min_day_fraction)) or not 0 < self.model_acceptance_min_day_fraction <= 1:
            raise ValueError('Invalid minimum accepted fraction per independent day')
        if not math.isfinite(float(self.model_acceptance_confidence)) or not 0.5 < self.model_acceptance_confidence < 1:
            raise ValueError('Model acceptance confidence must be in (0.5, 1)')""")
    add(ops, "MBPO_workspace/src/config.py",
        """    mc.update(model_overrides or {})
    model=ModelConfig(**mc);model.validate()""",
        """    # Refit the probabilistic model every five complete PV days, not every day.
    # Preserve an explicitly supplied model_train_freq override.
    if ('model_train_freq' not in (model_overrides or {})
            and int(mc['model_train_freq']) == CLOCK.horizon):
        mc['model_train_freq'] = 5 * CLOCK.horizon
    mc.update(model_overrides or {})
    model=ModelConfig(**mc);model.validate()""")

    add(ops, "MBPO_workspace/src/ensemble_tools.py",
        """Fixed, scenario-level partition *inside* the existing model holdout.
    Membership does not change when other days enter or leave the buffer.
    """,
        """Deterministic whole-day split for one fit generation.
    Membership is stable as the buffer grows; fold alternates across successful fits.
    The second returned holdout subset is independent of that generation's fit.
    """)

    add(ops, "MBPO_workspace/src/ensemble_tools.py",
        "def calibration_indices(replay, fraction):",
        "def calibration_indices(replay, fraction, fold=0):")
    add(ops, "MBPO_workspace/src/ensemble_tools.py",
        "digest()[:8],'big')%2==0 for i in ids],bool)",
        "digest()[:8],'big')%2==int(fold)%2 for i in ids],bool)")
    add(ops, "MBPO_workspace/src/ensemble_tools.py",
        "def calibration_counts(replay, fraction):",
        "def calibration_counts(replay, fraction, fold=0):")
    add(ops, "MBPO_workspace/src/ensemble_tools.py",
        "_,sel,cal=calibration_indices(replay,fraction)",
        "_,sel,cal=calibration_indices(replay,fraction,fold=fold)")
    add(ops, "MBPO_workspace/src/ensemble_tools.py",
        "def calibration_ready(replay, fraction, min_days=8):",
        "def calibration_ready(replay, fraction, min_days=8, fold=0):")
    add(ops, "MBPO_workspace/src/ensemble_tools.py",
        "counts=calibration_counts(replay,fraction)",
        "counts=calibration_counts(replay,fraction,fold=fold)")

    add(ops, "MBPO_workspace/src/ensemble_tools.py",
        """    return dict(
        gjs_selection_days=int(len(np.unique(replay.scenario_ids[sel]))) if len(sel) else 0,
        gjs_selection_rows=int(len(sel)),
        gjs_calibration_days=int(len(np.unique(replay.scenario_ids[cal]))) if len(cal) else 0,
        gjs_calibration_rows=int(len(cal)),
    )""",
        """    selection_days=int(len(np.unique(replay.scenario_ids[sel]))) if len(sel) else 0
    acceptance_days=int(len(np.unique(replay.scenario_ids[cal]))) if len(cal) else 0
    return dict(
        gjs_selection_days=selection_days,
        gjs_selection_rows=int(len(sel)),
        gjs_calibration_days=acceptance_days,  # legacy column name; now the independent acceptance split
        gjs_calibration_rows=int(len(cal)),
        model_acceptance_split_days=acceptance_days,
        model_acceptance_split_rows=int(len(cal)),
    )""")
    add(ops, "MBPO_workspace/src/ensemble_tools.py",
        """def fit_with_calibration(owner,replay,**kwargs):
    q=getattr(owner,'gjs_quantile',None)
    owner.gjs_threshold=None
    min_days=int(getattr(owner,'gjs_min_days',8))
    if q is None:
        stats=owner._fit_base(replay,**kwargs)
        stats.update(gjs_selection_days=0,gjs_selection_rows=0,
                     gjs_calibration_days=0,gjs_calibration_rows=0,
                     gjs_min_required_days=0)
        owner.last_metrics.update(stats)
        return stats
    frac=kwargs.get('holdout_fraction',.2)
    counts=calibration_counts(replay,frac)
    if not calibration_ready(replay,frac,min_days=min_days):
        raise ValueError('Insufficient independent GJS days: '
            f"selection={counts['gjs_selection_days']}, calibration={counts['gjs_calibration_days']}, required_each={min_days}")
    train,sel,cal=calibration_indices(replay,frac)
    stats=owner._fit_base(SelectionReplay(replay,train,sel),**kwargs)
    # Calibration uses only whole days disjoint from model selection; it is not
    # an untouched test and does not guarantee coverage under policy-action shift.
    scores,pred=score_and_mean(owner,replay.states[cal],replay.actions[cal])
    ids=replay.scenario_ids[cal]
    owner.gjs_threshold=weighted_day_quantile(scores,ids,q)
    accepted=scores<=owner.gjs_threshold
    error=pred[:,2]-replay.next_states[cal,2]
    interval_error=pred[:,3]-replay.interval_mean_power_norm[cal]
    all_holdout=np.concatenate((sel,cal))
    stats.update(
        model_selection_rows=int(len(sel)),
        model_selection_scenarios=int(len(np.unique(replay.scenario_ids[sel]))),
        model_holdout_rows=int(len(all_holdout)),
        model_holdout_scenarios=int(len(np.unique(replay.scenario_ids[all_holdout]))),
        **counts,
        gjs_min_required_days=min_days,
        gjs_threshold=owner.gjs_threshold,
        gjs_calibration_acceptance=float(accepted.mean()),
        gjs_calibration_power_rmse=float(np.sqrt(np.mean(error**2))),
        gjs_calibration_accepted_power_rmse=float(np.sqrt(np.mean(error[accepted]**2))),
        gjs_calibration_interval_rmse=float(np.sqrt(np.mean(interval_error**2))),
        gjs_calibration_accepted_interval_rmse=float(np.sqrt(np.mean(interval_error[accepted]**2))),
    )
    owner.last_metrics.update(stats)
    return stats""",
        """def _one_sided_day_lcb(values, confidence):
    \"\"\"One-sided Student-t lower bound over independent scenario-day clusters.

    This is a parametric day-clustered diagnostic, not a distribution-free
    guarantee. Rows and Monte Carlo draws within a day are never treated as
    independent inferential units.
    \"\"\"
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all():
        return float('nan')
    from scipy.stats import t as student_t
    return float(x.mean()-student_t.ppf(float(confidence),len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))


def independent_acceptance_metrics(owner,replay,indices,*,samples=16,max_per_day=32,
                                   min_fraction=.80,confidence=.95,gjs_scores=None):
    \"\"\"Evaluate the rollout acceptance rule on whole days disjoint from fitting.

    Each day contributes one paired MSE-improvement value. The baseline is
    persistence for endpoint power and interval-mean power. Motor cost cancels
    in the reward comparison because it is known and deterministic.
    \"\"\"
    from mbpo.geometry10 import POWER_NORM
    from mbpo.env.simulation_clock import CLOCK

    idx=day_balanced_indices(replay,np.asarray(indices,dtype=int),max_per_day=int(max_per_day))
    if not len(idx):
        raise ValueError('Empty independent model-acceptance split')
    states=np.asarray(replay.states[idx],dtype=np.float32)
    actions=np.asarray(replay.actions[idx],dtype=np.float32)
    next_states=np.asarray(replay.next_states[idx],dtype=float)
    interval_truth=np.asarray(replay.interval_mean_power_norm[idx],dtype=float)
    ids=np.asarray(replay.scenario_ids[idx])
    n=len(idx)
    samples=int(samples)
    if samples<2:
        raise ValueError('At least two stochastic draws are required for model acceptance')

    q=getattr(owner,'gjs_quantile',None)
    if q is not None:
        if gjs_scores is None:
            gjs_scores,_=score_and_mean(owner,states,actions)
        threshold=getattr(owner,'gjs_threshold',None)
        gjs_pass=(np.zeros(n,dtype=bool) if threshold is None
                  else np.asarray(gjs_scores,dtype=float)<=float(threshold))
    else:
        gjs_pass=np.ones(n,dtype=bool)

    # A dedicated diagnostic RNG prevents acceptance checks from advancing
    # the ensemble's training/rollout random stream.
    rng=np.random.default_rng(20260701+1009*int(getattr(owner,'fit_count',0)))
    sampled,_=owner.predict_outcome(
        np.tile(states,(samples,1)),np.tile(actions,(samples,1)),
        stochastic=True,rng=rng,record=False,clip_to_bounds=False)
    sampled=np.asarray(sampled,dtype=float).reshape(samples,n,4)
    raw_next=states[None,:,:3]+sampled[:,:,:3]
    raw_interval=sampled[:,:,3]
    support=(np.isfinite(sampled).all(axis=2)
             & np.isfinite(raw_next).all(axis=2)
             & np.isfinite(raw_interval)
             & ((raw_next>=0.)&(raw_next<=1.)).all(axis=2)
             & (raw_interval>=0.)&(raw_interval<=1.))
    accepted=support & gjs_pass[None,:]

    endpoint_model=[]; endpoint_base=[]
    interval_model=[]; interval_base=[]
    day_fractions=[]
    for sid in np.unique(ids):
        cols=np.flatnonzero(ids==sid)
        local=accepted[:,cols]
        day_fractions.append(float(local.mean()))
        if not local.any():
            continue
        truth_end=np.broadcast_to(next_states[cols,2],local.shape)[local]
        pred_end=raw_next[:,cols,2][local]
        base_end=np.broadcast_to(states[cols,2],local.shape)[local]
        truth_interval=np.broadcast_to(interval_truth[cols],local.shape)[local]
        pred_interval=raw_interval[:,cols][local]
        base_interval=np.broadcast_to(states[cols,2],local.shape)[local]
        endpoint_model.append(float(np.mean((pred_end-truth_end)**2)))
        endpoint_base.append(float(np.mean((base_end-truth_end)**2)))
        interval_model.append(float(np.mean((pred_interval-truth_interval)**2)))
        interval_base.append(float(np.mean((base_interval-truth_interval)**2)))

    endpoint_model=np.asarray(endpoint_model,dtype=float)
    endpoint_base=np.asarray(endpoint_base,dtype=float)
    interval_model=np.asarray(interval_model,dtype=float)
    interval_base=np.asarray(interval_base,dtype=float)
    endpoint_improvement=endpoint_base-endpoint_model
    interval_improvement=interval_base-interval_model
    kwh_per_norm=POWER_NORM*CLOCK.kwh_per_w

    def skill(base_mse,model_mse):
        if not len(base_mse):
            return float('nan')
        b=float(np.sqrt(np.mean(base_mse)))
        m=float(np.sqrt(np.mean(model_mse)))
        return float((b-m)/max(b,1e-12))

    return {
        'model_acceptance_days':int(len(endpoint_improvement)),
        'model_acceptance_expected_days':int(len(day_fractions)),
        'model_acceptance_rows':int(n),
        'model_acceptance_draws':int(samples),
        'model_acceptance_mean_day_fraction':float(np.mean(day_fractions)),
        'model_acceptance_min_day_fraction':float(np.min(day_fractions)),
        'model_acceptance_endpoint_power_skill_vs_persistence':skill(endpoint_base,endpoint_model),
        'model_acceptance_interval_power_skill_vs_persistence':skill(interval_base,interval_model),
        'model_acceptance_reward_skill_vs_persistence':skill(interval_base,interval_model),
        'model_acceptance_endpoint_mse_improvement_lcb_norm2':_one_sided_day_lcb(endpoint_improvement,confidence),
        'model_acceptance_interval_mse_improvement_lcb_norm2':_one_sided_day_lcb(interval_improvement,confidence),
        'model_acceptance_reward_mse_improvement_lcb_kwh2':_one_sided_day_lcb(interval_improvement*(kwh_per_norm**2),confidence),
        'model_acceptance_reward_rmse_kwh':float(np.sqrt(np.mean(interval_model))*kwh_per_norm) if len(interval_model) else float('nan'),
        'model_acceptance_persistence_reward_rmse_kwh':float(np.sqrt(np.mean(interval_base))*kwh_per_norm) if len(interval_base) else float('nan'),
        'model_acceptance_confidence':float(confidence),
        'model_acceptance_min_required_fraction':float(min_fraction),
    }


def fit_with_calibration(owner,replay,**kwargs):
    \"\"\"Fit on selection days; calibrate disagreement there; accept on untouched days.

    The empirical GJS threshold has no conformal guarantee. The acceptance fold
    is disjoint from that generation's network fitting, early stopping and threshold
    choice; the fold alternates across successful model generations. Its paired
    day-level skill bounds decide whether synthetic rollouts are allowed.
    \"\"\"
    q=getattr(owner,'gjs_quantile',None)
    owner.gjs_threshold=None
    min_days=int(getattr(owner,'gjs_min_days',8))
    frac=kwargs.get('holdout_fraction',.2)
    fold=int(getattr(owner,'fit_count',0))%2
    counts=calibration_counts(replay,frac,fold=fold)
    if not calibration_ready(replay,frac,min_days=min_days,fold=fold):
        raise ValueError('Insufficient independent model-selection/acceptance days: '
            f\"selection={counts['gjs_selection_days']}, acceptance={counts['gjs_calibration_days']}, required_each={min_days}\")
    train,sel,accept=calibration_indices(replay,frac,fold=fold)
    stats=owner._fit_base(SelectionReplay(replay,train,sel),**kwargs)

    if q is not None:
        scores_sel,_=score_and_mean(owner,replay.states[sel],replay.actions[sel])
        owner.gjs_threshold=weighted_day_quantile(scores_sel,replay.scenario_ids[sel],q)
        scores_accept,pred_accept=score_and_mean(owner,replay.states[accept],replay.actions[accept])
        gjs_pass=scores_accept<=owner.gjs_threshold
        error=pred_accept[:,2]-replay.next_states[accept,2]
        interval_error=pred_accept[:,3]-replay.interval_mean_power_norm[accept]
        gjs_power_rmse=float(np.sqrt(np.mean(error**2)))
        gjs_interval_rmse=float(np.sqrt(np.mean(interval_error**2)))
        gjs_accepted_power_rmse=float(np.sqrt(np.mean(error[gjs_pass]**2))) if gjs_pass.any() else float('nan')
        gjs_accepted_interval_rmse=float(np.sqrt(np.mean(interval_error[gjs_pass]**2))) if gjs_pass.any() else float('nan')
        gjs_acceptance=float(gjs_pass.mean())
    else:
        scores_accept=None
        gjs_power_rmse=gjs_interval_rmse=gjs_accepted_power_rmse=gjs_accepted_interval_rmse=float('nan')
        gjs_acceptance=1.0

    acceptance=independent_acceptance_metrics(
        owner,replay,accept,
        samples=int(getattr(owner,'acceptance_samples',16)),
        max_per_day=int(getattr(owner,'acceptance_rows_per_day',32)),
        min_fraction=float(getattr(owner,'acceptance_min_day_fraction',.80)),
        confidence=float(getattr(owner,'acceptance_confidence',.95)),
        gjs_scores=scores_accept)

    all_holdout=np.concatenate((sel,accept))
    stats.update(
        model_acceptance_fold=int(fold),
        model_selection_rows=int(len(sel)),
        model_selection_scenarios=int(len(np.unique(replay.scenario_ids[sel]))),
        model_holdout_rows=int(len(all_holdout)),
        model_holdout_scenarios=int(len(np.unique(replay.scenario_ids[all_holdout]))),
        **counts,
        **acceptance,
        gjs_min_required_days=min_days,
        gjs_threshold=owner.gjs_threshold if owner.gjs_threshold is not None else float('nan'),
        gjs_calibration_acceptance=float(gjs_acceptance),
        gjs_acceptance_fraction=float(gjs_acceptance),
        gjs_calibration_power_rmse=gjs_power_rmse,
        gjs_calibration_accepted_power_rmse=gjs_accepted_power_rmse,
        gjs_calibration_interval_rmse=gjs_interval_rmse,
        gjs_calibration_accepted_interval_rmse=gjs_accepted_interval_rmse,
    )
    owner.last_metrics.update(stats)
    return stats""")

    # ------------------------------------------------------------------
    # 4. Configure the acceptance gate and fit schedule without replacing SAC.
    # ------------------------------------------------------------------
    add(ops, "MBPO_workspace/src/trainer.py",
        """            self.dynamics.gjs_quantile = m.gjs_quantile
            self.dynamics.gjs_min_days = int(m.min_holdout_scenarios)
            self.fake_env = StructuredFakeEnv(self.dynamics, self.env)""",
        """            self.dynamics.gjs_quantile = m.gjs_quantile
            self.dynamics.gjs_min_days = int(m.min_holdout_scenarios)
            self.dynamics.acceptance_samples = int(m.model_acceptance_samples)
            self.dynamics.acceptance_rows_per_day = int(m.model_acceptance_rows_per_day)
            self.dynamics.acceptance_min_day_fraction = float(m.model_acceptance_min_day_fraction)
            self.dynamics.acceptance_confidence = float(m.model_acceptance_confidence)
            self.fake_env = StructuredFakeEnv(self.dynamics, self.env)""")
    add(ops, "MBPO_workspace/src/trainer.py",
        """        gjs_counts = dict(gjs_selection_days=0,gjs_selection_rows=0,
                          gjs_calibration_days=0,gjs_calibration_rows=0)
        gjs_ready=True
        if m.gjs_quantile is not None:
            gjs_counts=calibration_counts(self.real_pool,m.model_holdout_fraction)
            gjs_ready=calibration_ready(self.real_pool,m.model_holdout_fraction,
                                        min_days=m.min_holdout_scenarios)""",
        """        acceptance_fold=int(getattr(self.dynamics,'fit_count',0))%2
        gjs_counts=calibration_counts(self.real_pool,m.model_holdout_fraction,fold=acceptance_fold)
        # Independent acceptance is required even when the optional GJS filter is disabled.
        gjs_ready=calibration_ready(self.real_pool,m.model_holdout_fraction,
                                    min_days=m.min_holdout_scenarios,fold=acceptance_fold)""")
    add(ops, "MBPO_workspace/src/trainer.py",
        """                    f'holdout={holdout_scenarios}, GJS selection={gjs_counts["gjs_selection_days"]}, '
                    f'calibration={gjs_counts["gjs_calibration_days"]}, '
                    f'required_each={m.min_holdout_scenarios if m.gjs_quantile is not None else 0}'),""",
        """                    f'holdout={holdout_scenarios}, selection_days={gjs_counts["gjs_selection_days"]}, '
                    f'independent_acceptance_days={gjs_counts["gjs_calibration_days"]}, '
                    f'required_each={m.min_holdout_scenarios}'),""")
    add(ops, "MBPO_workspace/src/trainer.py",
        """                'gjs_min_required_days': int(m.min_holdout_scenarios) if m.gjs_quantile is not None else 0,""",
        """                'gjs_min_required_days': int(m.min_holdout_scenarios),""")
    add(ops, "MBPO_workspace/src/trainer.py",
        """        if m.require_model_skill and (
                stats['model_skill_power_vs_persistence'] <= 0
                or stats['model_skill_interval_mean_power_vs_persistence'] <= 0
                or stats['model_holdout_stochastic_acceptance'] <= 0
                or stats['model_skill_all_channels_vs_persistence'] <= 0
                or not np.isfinite(stats.get('model_holdout_stochastic_reward_skill_vs_persistence',np.nan))
                or stats['model_holdout_stochastic_reward_skill_vs_persistence'] <= 0
                or int(stats.get('model_holdout_accepted_days',0)) < int(stats.get('model_selection_scenarios',0))
                or int(stats.get('model_holdout_min_accepted_draws_per_day',0)) < 8):""",
        """        acceptance_days=int(stats.get('model_acceptance_days',0))
        acceptance_fraction=float(stats.get('model_acceptance_min_day_fraction',float('nan')))
        reward_lcb=float(stats.get('model_acceptance_reward_mse_improvement_lcb_kwh2',float('nan')))
        endpoint_lcb=float(stats.get('model_acceptance_endpoint_mse_improvement_lcb_norm2',float('nan')))
        acceptance_ok=(
            acceptance_days >= int(m.min_holdout_scenarios)
            and np.isfinite(acceptance_fraction)
            and acceptance_fraction >= float(m.model_acceptance_min_day_fraction)
            and np.isfinite(reward_lcb) and reward_lcb > 0
            and np.isfinite(endpoint_lcb) and endpoint_lcb > 0
        )
        self.latest_model_metrics['model_acceptance_gate_pass']=int(acceptance_ok)
        if m.require_model_skill and (
                stats['model_skill_power_vs_persistence'] <= 0
                or stats['model_skill_interval_mean_power_vs_persistence'] <= 0
                or stats['model_holdout_stochastic_acceptance'] <= 0
                or stats['model_skill_all_channels_vs_persistence'] <= 0
                or not np.isfinite(stats.get('model_holdout_stochastic_reward_skill_vs_persistence',np.nan))
                or stats['model_holdout_stochastic_reward_skill_vs_persistence'] <= 0
                or int(stats.get('model_holdout_accepted_days',0)) < int(stats.get('model_selection_scenarios',0))
                or int(stats.get('model_holdout_min_accepted_draws_per_day',0)) < 8
                or not acceptance_ok):""")
    add(ops, "MBPO_workspace/src/trainer.py",
        "'Model-selection gate failed: deterministic skill, accepted stochastic reward skill, or per-day support failed'",
        "'Model gate failed: selection skill, independent day-level reward/power LCB, or per-day acceptance fraction failed'")

    add(ops, "SB3_workspace/workflow.py",
        """MODEL_METRICS = ('model_val_nll','model_val_dni_rmse_norm','model_val_dhi_rmse_norm','model_val_power_rmse_norm','model_val_interval_mean_power_rmse_norm','model_persistence_interval_mean_power_rmse_norm','model_skill_interval_mean_power_vs_persistence','model_holdout_stochastic_acceptance','model_holdout_accepted_interval_rmse_norm','model_holdout_stochastic_reward_rmse_kwh','model_holdout_persistence_reward_rmse_kwh','model_holdout_stochastic_reward_skill_vs_persistence','model_holdout_stochastic_draws','model_holdout_stochastic_rows','model_holdout_accepted_draws','model_holdout_accepted_days','model_holdout_min_accepted_draws_per_day','model_selection_rows','model_selection_scenarios','model_holdout_rows','model_mean_epistemic_std_norm','model_persistence_power_rmse_norm','model_skill_power_vs_persistence','model_skill_all_channels_vs_persistence','model_holdout_scenarios','model_train_scenarios','gjs_threshold','gjs_selection_days','gjs_selection_rows','gjs_calibration_days','gjs_calibration_rows','gjs_min_required_days','gjs_calibration_acceptance','gjs_calibration_power_rmse','gjs_calibration_accepted_power_rmse','gjs_calibration_interval_rmse','gjs_calibration_accepted_interval_rmse','gjs_rejected','model_expired_transitions')""",
        """MODEL_METRICS = ('model_val_nll','model_val_dni_rmse_norm','model_val_dhi_rmse_norm','model_val_power_rmse_norm','model_val_interval_mean_power_rmse_norm','model_persistence_interval_mean_power_rmse_norm','model_skill_interval_mean_power_vs_persistence','model_holdout_stochastic_acceptance','model_holdout_accepted_interval_rmse_norm','model_holdout_stochastic_reward_rmse_kwh','model_holdout_persistence_reward_rmse_kwh','model_holdout_stochastic_reward_skill_vs_persistence','model_holdout_stochastic_draws','model_holdout_stochastic_rows','model_holdout_accepted_draws','model_holdout_accepted_days','model_holdout_min_accepted_draws_per_day','model_selection_rows','model_selection_scenarios','model_holdout_rows','model_mean_epistemic_std_norm','model_persistence_power_rmse_norm','model_skill_power_vs_persistence','model_skill_all_channels_vs_persistence','model_holdout_scenarios','model_train_scenarios','gjs_threshold','gjs_selection_days','gjs_selection_rows','gjs_calibration_days','gjs_calibration_rows','gjs_min_required_days','gjs_calibration_acceptance','gjs_acceptance_fraction','gjs_calibration_power_rmse','gjs_calibration_accepted_power_rmse','gjs_calibration_interval_rmse','gjs_calibration_accepted_interval_rmse','model_acceptance_split_days','model_acceptance_split_rows','model_acceptance_fold','model_acceptance_days','model_acceptance_expected_days','model_acceptance_rows','model_acceptance_draws','model_acceptance_mean_day_fraction','model_acceptance_min_day_fraction','model_acceptance_endpoint_power_skill_vs_persistence','model_acceptance_interval_power_skill_vs_persistence','model_acceptance_reward_skill_vs_persistence','model_acceptance_endpoint_mse_improvement_lcb_norm2','model_acceptance_interval_mse_improvement_lcb_norm2','model_acceptance_reward_mse_improvement_lcb_kwh2','model_acceptance_reward_rmse_kwh','model_acceptance_persistence_reward_rmse_kwh','model_acceptance_confidence','model_acceptance_min_required_fraction','model_acceptance_gate_pass','gjs_rejected','model_expired_transitions')""")
    add(ops, "SB3_workspace/workflow.py",
        """        if o.env_steps > a['start_steps'] and o.env_steps % m.model_train_freq == 0:
            rb = self.model.replay_buffer""",
        """        horizon=int(o.env.horizon)
        first_fit_step=((int(a['start_steps'])+horizon-1)//horizon)*horizon
        if (o.env_steps >= first_fit_step
                and (o.env_steps-first_fit_step) % m.model_train_freq == 0):
            rb = self.model.replay_buffer""")

    # ------------------------------------------------------------------
    # 4. Clock provenance and synchronized validation/reporting.
    # ------------------------------------------------------------------
    add(ops, "MBPO_workspace/workflows/09_monte_carlo_evaluate.py",
        """        'scenario_protocol_sha256':split['protocol_sha256'],
        'split_role':args.split_role""",
        """        'scenario_protocol_sha256':split['protocol_sha256'],
        'clock_contract':CLOCK.contract(),
        'split_role':args.split_role""")
    add(ops, "MBPO_workspace/workflows/06_model_validation.py",
        "from mbpo.geometry10 import TAU, PANEL_AZ, SOLAR, angular_rmse_deg, hold_action",
        "from mbpo.env.simulation_clock import CLOCK\nfrom mbpo.geometry10 import TAU, PANEL_AZ, SOLAR, angular_rmse_deg, hold_action")
    add(ops, "MBPO_workspace/workflows/06_model_validation.py",
        """    for key in ("model_train_scenarios", "model_holdout_scenarios", "model_selection_scenarios", "model_holdout_accepted_days", "model_holdout_min_accepted_draws_per_day", "gjs_selection_days", "gjs_calibration_days", "model_holdout_stochastic_acceptance", "model_holdout_stochastic_reward_skill_vs_persistence", "model_holdout_stochastic_reward_rmse_kwh", "model_holdout_persistence_reward_rmse_kwh", "model_holdout_accepted_interval_rmse_norm", "gjs_min_required_days"):""",
        """    for key in ("model_train_scenarios", "model_holdout_scenarios", "model_selection_scenarios", "model_holdout_accepted_days", "model_holdout_min_accepted_draws_per_day", "gjs_selection_days", "gjs_calibration_days", "model_holdout_stochastic_acceptance", "model_holdout_stochastic_reward_skill_vs_persistence", "model_holdout_stochastic_reward_rmse_kwh", "model_holdout_persistence_reward_rmse_kwh", "model_holdout_accepted_interval_rmse_norm", "gjs_min_required_days", "model_acceptance_split_days", "model_acceptance_fold", "model_acceptance_days", "model_acceptance_expected_days", "model_acceptance_mean_day_fraction", "model_acceptance_min_day_fraction", "model_acceptance_reward_skill_vs_persistence", "model_acceptance_endpoint_power_skill_vs_persistence", "model_acceptance_reward_mse_improvement_lcb_kwh2", "model_acceptance_endpoint_mse_improvement_lcb_norm2", "model_acceptance_gate_pass"):""")
    add(ops, "MBPO_workspace/workflows/06_model_validation.py",
        """                seed=seed,scenario_protocol_sha256=split['protocol_sha256'],validation_scenario_ids=scenario_ids,
                validation_realization_id=int(args.realization_id),weather_uncertainty=uncertainty_spec,""",
        """                seed=seed,scenario_protocol_sha256=split['protocol_sha256'],validation_scenario_ids=scenario_ids,
                clock_contract=CLOCK.contract(),
                validation_realization_id=int(args.realization_id),weather_uncertainty=uncertainty_spec,""")
    add(ops, "MBPO_workspace/workflows/06_model_validation.py",
        """            "scenario_protocol_sha256": split["protocol_sha256"],
            "validation_scenario_ids": scenario_ids,""",
        """            "scenario_protocol_sha256": split["protocol_sha256"],
            "clock_contract": CLOCK.contract(),
            "validation_scenario_ids": scenario_ids,""")
    add(ops, "MBPO_workspace/workflows/06_model_validation.py",
        """                "num_models": m.num_models, "num_elites": m.num_elites,
                "hidden_dim": m.hidden_dim, "rollout_length": m.rollout_length,
            },""",
        """                "num_models": m.num_models, "num_elites": m.num_elites,
                "hidden_dim": m.hidden_dim, "rollout_length": m.rollout_length,
                "gjs_quantile": m.gjs_quantile,
                "acceptance_samples": m.model_acceptance_samples,
                "acceptance_rows_per_day": m.model_acceptance_rows_per_day,
                "acceptance_min_day_fraction": m.model_acceptance_min_day_fraction,
                "acceptance_confidence": m.model_acceptance_confidence,
            },""")
    add(ops, "MBPO_workspace/workflows/06_model_validation.py",
        """                "Internal whole-day holdout rows are used for early stopping and elite selection (and optional GJS calibration); they are model-selection/calibration data, not an untouched final test.",
                "External on-policy metrics use the separate policy-validation day partition and are the primary independent one-step generalization check; final test days remain reserved for final policy evaluation.",""",
        """                "Model-selection days are used for early stopping and the empirical GJS disagreement threshold; the threshold is not conformal.",
                "The separate model-acceptance days are not used for network fitting, early stopping, or threshold selection. They provide day-clustered paired MSE improvements and one-sided Student-t lower confidence bounds; interpretation assumes independent scenario-day clusters.",
                "External on-policy metrics use the separate policy-validation day partition and remain an additional independent one-step generalization check; final test days remain reserved for final policy evaluation.",""")

    add(ops, "PV_experiments/evaluate.py",
        "from mbpo.audit_support import runtime_identity, dataset_identity",
        "from mbpo.audit_support import runtime_identity, dataset_identity\nfrom mbpo.env.simulation_clock import CLOCK")
    add(ops, "PV_experiments/evaluate.py",
        """      'schema':2,'experiment':cfg['name'],'seed':int(seed),'mode':mode,
      'runtime':runtime_identity(root,'model' if mode=='model' else 'evaluation'),""",
        """      'schema':2,'experiment':cfg['name'],'seed':int(seed),'mode':mode,
      'clock_contract':CLOCK.contract(),
      'runtime':runtime_identity(root,'model' if mode=='model' else 'evaluation'),""")
    add(ops, "PV_experiments/evaluate.py",
        """    if d.get('validation_schema')!=3: raise ValueError('Model diagnostic schema differs')""",
        """    if d.get('validation_schema')!=3: raise ValueError('Model diagnostic schema differs')
    if d.get('clock_contract') != CLOCK.contract():
        raise ValueError('Model-validation clock contract differs from the active simulator')""")
    add(ops, "PV_experiments/evaluate.py",
        """    role='validation' if mode in ('smoke','validation') else 'test'
    split=read_json(run_path(cfg,'sac',seed,root)/'scenario_split.json')""",
        """    if info.get('clock_contract') != CLOCK.contract():
        raise ValueError(f'Existing evaluation uses a different multirate clock: {report}')
    role='validation' if mode in ('smoke','validation') else 'test'
    split=read_json(run_path(cfg,'sac',seed,root)/'scenario_split.json')""")

    add(ops, "PV_experiments/core.py",
        "from mbpo.geometry10 import MODE, STATE_DIM",
        "from mbpo.geometry10 import MODE, STATE_DIM\nfrom mbpo.env.simulation_clock import CLOCK")
    add(ops, "PV_experiments/core.py",
        "    if cfg.get('dataset_identity') is not None and cfg['dataset_identity']!=dataset_identity(root):\n        raise ValueError('Current data differ from frozen experiment')\n    frozen=base_path(name,root)/'uncertainty_spec.json'",
        "    if cfg.get('dataset_identity') is not None and cfg['dataset_identity']!=dataset_identity(root):\n        raise ValueError('Current data differ from frozen experiment')\n    if cfg.get('clock_contract') != CLOCK.contract():\n        raise ValueError('Frozen experiment clock contract differs from the active simulator')\n    frozen=base_path(name,root)/'uncertainty_spec.json'")
    add(ops, "PV_experiments/core.py",
        "'observation_mode':MODE,'state_dim':STATE_DIM,\n        'seeds':seeds,",
        "'observation_mode':MODE,'state_dim':STATE_DIM,'clock_contract':CLOCK.contract(),\n        'seeds':seeds,")
    add(ops, "PV_experiments/core.py",
        """    if sac.get('horizon')!=195 or sac.get('state_dim')!=STATE_DIM or sac.get('observation_mode')!=MODE or sac.get('action_dim')!=2:
        raise ValueError('Training metadata incompatible with inspected 195-step geometry10, 2-action simulator')""",
        """    if sac.get('horizon')!=CLOCK.horizon or sac.get('state_dim')!=STATE_DIM or sac.get('observation_mode')!=MODE or sac.get('action_dim')!=2:
        raise ValueError('Training metadata incompatible with the active Geometry10 clock and 2-action simulator')""")

    add(ops, "PV_experiments/scientific_checks.py",
        "range(1,196)", "range(1,CLOCK.horizon+1)", expected=2)
    add(ops, "PV_experiments/scientific_checks.py",
        "reshape(len(days),4,195,4)", "reshape(len(days),4,CLOCK.horizon,4)")
    add(ops, "PV_experiments/scientific_checks.py",
        "reshape(len(days),4,195)", "reshape(len(days),4,CLOCK.horizon)")
    add(ops, "PV_experiments/scientific_checks.py",
        "pd.date_range(f'{sid} 08:45',periods=196,freq='5min',tz='UTC')[1:]",
        "pd.date_range(f'{sid} {CLOCK.episode_start_utc}',periods=CLOCK.periods,freq=CLOCK.freq,tz='UTC')[1:]")
    add(ops, "PV_experiments/scientific_checks.py",
        "'episode_steps']==195", "'episode_steps']==CLOCK.horizon", expected=2)
    add(ops, "PV_experiments/scientific_checks.py",
        "episode_steps==195", "episode_steps==CLOCK.horizon", expected=1)
    add(ops, "PV_experiments/scientific_checks.py",
        "[days,range(195)]", "[days,range(CLOCK.horizon)]")
    add(ops, "PV_experiments/scientific_checks.py",
        "np.linspace(0,194,num=min(int(summary['states_per_scenario']),195),dtype=int)",
        "np.linspace(0,CLOCK.horizon-1,num=min(int(summary['states_per_scenario']),CLOCK.horizon),dtype=int)")
    add(ops, "PV_experiments/scientific_checks.py",
        """    summary=json.loads((directory/'mc_summary.json').read_text())
    validate_daily_summary(x,days,summary)""",
        """    summary=json.loads((directory/'mc_summary.json').read_text())
    if summary.get('clock_contract') != CLOCK.contract():
        raise ValueError('Monte Carlo report clock contract differs from the active simulator')
    validate_daily_summary(x,days,summary)""")
    add(ops, "PV_experiments/scientific_checks.py",
        """    if summary.get('model_status')!='fitted':raise ValueError('Unknown model status')
    f=grid(read_csv(directory/'external_on_policy_predictions.csv')""",
        """    if summary.get('model_status')!='fitted':raise ValueError('Unknown model status')
    if summary.get('clock_contract') != CLOCK.contract():
        raise ValueError('Model-validation clock contract differs from the active simulator')
    f=grid(read_csv(directory/'external_on_policy_predictions.csv')""")
    add(ops, "PV_experiments/scientific_checks.py",
        "ev.episode_steps==195", "ev.episode_steps==CLOCK.horizon")

    add(ops, "PV_experiments/report.py",
        "from __future__ import annotations",
        "from __future__ import annotations\nfrom mbpo.env.simulation_clock import CLOCK")
    add(ops, "PV_experiments/report.py",
        "8.75+step/12", "CLOCK.episode_start_hour_utc+step*CLOCK.control_dt_h")
    add(ops, "PV_experiments/report.py",
        "!=195:", "!=CLOCK.horizon:", expected=1)
    add(ops, "MBPO_workspace/src/curve_statistics.py",
        "import numpy as np",
        "import numpy as np\nfrom mbpo.env.simulation_clock import CLOCK")
    add(ops, "MBPO_workspace/src/curve_statistics.py",
        "step>195", "step>CLOCK.horizon")
    add(ops, "MBPO_workspace/src/curve_statistics.py",
        "set(range(1,196))", "set(range(1,CLOCK.horizon+1))")
    add(ops, "MBPO_workspace/src/curve_statistics.py",
        "range(1,196)", "range(1,CLOCK.horizon+1)", expected=1)
    add(ops, "MBPO_workspace/src/curve_statistics.py",
        "round(8.75+step/12,8)", "round(CLOCK.episode_start_hour_utc+step*CLOCK.control_dt_h,8)")
    add(ops, "MBPO_workspace/src/curve_statistics.py",
        "len(records)!=195", "len(records)!=CLOCK.horizon")

    # Evaluation and representation consume the same clock contract.
    add(ops, "PV_experiments/representation/statistics.py",
        "return 8.75+(np.arange(horizon)+(0 if decision else 1))*CLOCK.control_dt_h",
        "return CLOCK.episode_start_hour_utc+(np.arange(horizon)+(0 if decision else 1))*CLOCK.control_dt_h")
    add(ops, "PV_experiments/representation/offline.py",
        """        summary=read_json(folder/'mc_summary.json'); m=int(summary['draws_per_day'])
        if M is not None and M!=m:raise ValueError('Different draw counts across seeds')""",
        """        summary=read_json(folder/'mc_summary.json'); m=int(summary['draws_per_day'])
        if summary.get('clock_contract') != CLOCK.contract():
            raise ValueError('Cached Monte Carlo report uses a different clock contract')
        if M is not None and M!=m:raise ValueError('Different draw counts across seeds')""")
    add(ops, "PV_experiments/representation/offline.py",
        "range(1,196)", "range(1,CLOCK.horizon+1)", expected=2)
    add(ops, "PV_experiments/representation/offline.py",
        "reshape(len(days),len(METHODS),195,2)", "reshape(len(days),len(METHODS),CLOCK.horizon,2)")
    add(ops, "PV_experiments/representation/offline.py",
        "reshape(len(days),len(METHODS),195)", "reshape(len(days),len(METHODS),CLOCK.horizon)")
    add(ops, "PV_experiments/representation/offline.py",
        "for i in range(195)", "for i in range(CLOCK.horizon)")
    add(ops, "PV_experiments/representation/offline.py",
        "episode_steps==195", "episode_steps==CLOCK.horizon")

    add(ops, "PV_experiments/representation/training.py",
        "import numpy as np",
        "import numpy as np\nfrom mbpo.env.simulation_clock import CLOCK")
    add(ops, "PV_experiments/representation/training.py",
        "fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True); rows=[]",
        "fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True); rows=[]; acceptance_rows=[]")
    add(ops, "PV_experiments/representation/training.py",
        """        rows.extend(dict(seed=seed,env_steps=int(t),cumulative_attempted=a,cumulative_accepted=b,cumulative_rejected=c,cumulative_synthetic_batch_draws=d,cumulative_real_batch_draws=e,synthetic_batch_fraction=g) for t,a,b,c,d,e,g in zip(f.env_steps,np.cumsum(attempt),np.cumsum(accepted),np.cumsum(rejected),np.cumsum(used),np.cumsum(real),frac))""",
        """        rows.extend(dict(seed=seed,env_steps=int(t),cumulative_attempted=a,cumulative_accepted=b,cumulative_rejected=c,cumulative_synthetic_batch_draws=d,cumulative_real_batch_draws=e,synthetic_batch_fraction=g) for t,a,b,c,d,e,g in zip(f.env_steps,np.cumsum(attempt),np.cumsum(accepted),np.cumsum(rejected),np.cumsum(used),np.cumsum(real),frac))
        for _, rec in f.iterrows():
            if (pd.notna(rec.get('model_acceptance_days',np.nan))
                    and pd.notna(rec.get('model_fit_completed',0))
                    and float(rec.get('model_fit_completed',0))>0):
                acceptance_rows.append(dict(
                    seed=seed,env_steps=int(rec.env_steps),
                    model_acceptance_fold=rec.get('model_acceptance_fold'),
                    model_acceptance_days=rec.get('model_acceptance_days'),
                    model_acceptance_expected_days=rec.get('model_acceptance_expected_days'),
                    model_acceptance_mean_day_fraction=rec.get('model_acceptance_mean_day_fraction'),
                    model_acceptance_min_day_fraction=rec.get('model_acceptance_min_day_fraction'),
                    model_acceptance_reward_skill_vs_persistence=rec.get('model_acceptance_reward_skill_vs_persistence'),
                    model_acceptance_reward_mse_improvement_lcb_kwh2=rec.get('model_acceptance_reward_mse_improvement_lcb_kwh2'),
                    model_acceptance_endpoint_mse_improvement_lcb_norm2=rec.get('model_acceptance_endpoint_mse_improvement_lcb_norm2'),
                    model_acceptance_gate_pass=rec.get('model_acceptance_gate_pass')))""")
    add(ops, "PV_experiments/representation/training.py",
        """    axes[0].set_ylabel('Cumulative count\\nsolid: accepted; dashed: sampled');axes[1].set(xlabel='Real simulator transitions',ylabel='Synthetic fraction of batch draws');axes[0].legend();style(axes[0]);style(axes[1]);save_csv(out,'synthetic_replay_usage.csv',rows);figs.save(fig,'T02_model_replay_use','Are imagined transitions actually used in actor/critic batches?','Per-seed cumulative counts; repeated replay draws are not unique transitions.','MBPO episodes.csv');figs.finish();return sources""",
        """    axes[0].set_ylabel('Cumulative count\\nsolid: accepted; dashed: sampled');axes[1].set(xlabel='Real simulator transitions',ylabel='Synthetic fraction of batch draws');axes[0].legend();style(axes[0]);style(axes[1]);save_csv(out,'synthetic_replay_usage.csv',rows)
    if acceptance_rows:
        save_csv(out,'model_acceptance_diagnostics.csv',acceptance_rows)
    figs.save(fig,'T02_model_replay_use','Are imagined transitions actually used in actor/critic batches?','Per-seed cumulative counts; repeated replay draws are not unique transitions.','MBPO episodes.csv');figs.finish();return sources""")
    add(ops, "PV_experiments/representation/training.py",
        "set(range(195))", "set(range(CLOCK.horizon))")

    add(ops, "PV_experiments/representation/trajectories.py",
        """plan=dict(schema=2,stage=stage,scope=scope,days=days,draws=M,seeds=data['seeds'],fields=list(FIELDS),weather_fields=list(WEATHER),oracle_fields=list(ORACLE_FIELDS),methods=list(METHODS),action_semantics=ACTION_SEMANTICS,sources=data['sources'],collector_sha256=sha(Path(__file__)))""",
        """plan=dict(schema=2,stage=stage,scope=scope,days=days,draws=M,seeds=data['seeds'],fields=list(FIELDS),weather_fields=list(WEATHER),oracle_fields=list(ORACLE_FIELDS),methods=list(METHODS),action_semantics=ACTION_SEMANTICS,clock_contract=CLOCK.contract(),sources=data['sources'],collector_sha256=sha(Path(__file__)))""")
    add(ops, "PV_experiments/representation/trajectories.py",
        "if env.horizon!=195 or env.unwrapped.randomize_initial_orientation",
        "if env.horizon!=CLOCK.horizon or env.unwrapped.randomize_initial_orientation")
    add(ops, "PV_experiments/representation/trajectories.py",
        "raw=np.empty((M,len(METHODS),195,len(FIELDS)),dtype=np.float64);weather=np.empty((M,195,len(WEATHER))); oracle=np.empty((M,195,len(ORACLE_FIELDS)))",
        "raw=np.empty((M,len(METHODS),CLOCK.horizon,len(FIELDS)),dtype=np.float64);weather=np.empty((M,CLOCK.horizon,len(WEATHER))); oracle=np.empty((M,CLOCK.horizon,len(ORACLE_FIELDS)))")
    add(ops, "PV_experiments/representation/trajectories.py",
        "arr.shape!=(195,len(FIELDS))", "arr.shape!=(CLOCK.horizon,len(FIELDS))")
    add(ops, "PV_experiments/representation/trajectories.py",
        "int(M*len(METHODS)*195)", "int(M*len(METHODS)*CLOCK.horizon)")
    add(ops, "PV_experiments/representation/trajectories.py",
        "raw.shape!=(M,4,195,len(FIELDS)) or w.shape!=(M,195,len(WEATHER)) or o.shape!=(M,195,len(ORACLE_FIELDS))",
        "raw.shape!=(M,len(METHODS),CLOCK.horizon,len(FIELDS)) or w.shape!=(M,CLOCK.horizon,len(WEATHER)) or o.shape!=(M,CLOCK.horizon,len(ORACLE_FIELDS))")
    add(ops, "PV_experiments/representation/trajectories.py",
        "clock=8.75+np.arange(1,196)/12",
        "clock=CLOCK.episode_start_hour_utc+np.arange(1,CLOCK.horizon+1)*CLOCK.control_dt_h")
    add(ops, "PV_experiments/representation/trajectories.py",
        "subclock=8.75+(np.arange(CLOCK.horizon*CLOCK.substeps)+.5)*CLOCK.integration_dt_s/3600.",
        "subclock=CLOCK.episode_start_hour_utc+(np.arange(CLOCK.horizon*CLOCK.substeps)+.5)*CLOCK.integration_dt_s/3600.")
    add(ops, "PV_experiments/representation/trajectories.py",
        "reshape(S*M,195)", "reshape(S*M,CLOCK.horizon)")
    add(ops, "PV_experiments/representation/trajectories.py",
        "for i in range(195)", "for i in range(CLOCK.horizon)", expected=2)
    add(ops, "PV_experiments/representation/trajectories.py",
        """'action_semantics':ACTION_SEMANTICS,'sources':data['sources']}""",
        """'action_semantics':ACTION_SEMANTICS,'clock_contract':CLOCK.contract(),'sources':data['sources']}""")
    add(ops, "PV_experiments/representation/trajectories.py",
        """dict(stage=stage,scope=scope,n_days=len(days),days=days,draws=M,seeds=data['seeds'],note='Representative scope is not full partition. Oracle is only instantaneous gross DC bound.')""",
        """dict(stage=stage,scope=scope,n_days=len(days),days=days,draws=M,seeds=data['seeds'],clock_contract=CLOCK.contract(),note='Representative scope is not full partition. Oracle is only instantaneous gross DC bound.')""")

    # The unified "all" report is valid for one seed; only the paired learning
    # comparison is skipped because seed-level SD/sample-complexity needs >=2.
    add(ops, "PV_experiments/represent.py",
        "from __future__ import annotations",
        "from __future__ import annotations\nfrom mbpo.env.simulation_clock import CLOCK")
    add(ops, "PV_experiments/represent.py",
        """    kinds=('dataset','training','learning','evaluation','model') if args.kind=='all' else (args.kind,)
    if args.kind=='all' and args.with_trajectories:kinds+=('trajectories',)
    if args.with_trajectories and args.kind!='all':raise ValueError('--with-trajectories is only used with --kind all')""",
        """    skipped={}
    if args.kind=='all':
        kinds=['dataset','training','evaluation','model']
        if len(seeds)>=2:
            kinds.insert(2,'learning')
        else:
            skipped['learning']='Requires at least two independent paired training seeds; all other reports remain available.'
    else:
        if args.kind=='learning' and len(seeds)<2:
            raise ValueError('--kind learning requires at least two independent paired training seeds')
        kinds=[args.kind]
    if args.kind=='all' and args.with_trajectories:kinds.append('trajectories')
    if args.with_trajectories and args.kind!='all':raise ValueError('--with-trajectories is only used with --kind all')
    kinds=tuple(kinds)""")
    add(ops, "PV_experiments/represent.py",
        "    if args.dry_run:\n        print('Experiment:',cfg['name'],'seeds:',seeds,'stage:',args.stage,'kinds:',kinds);print('Output:',target)",
        "    if args.dry_run:\n        print('Experiment:',cfg['name'],'seeds:',seeds,'stage:',args.stage,'kinds:',kinds)\n        if skipped: print('Skipped:',skipped)\n        print('Output:',target)")
    add(ops, "PV_experiments/represent.py",
        "dict(schema=1,kind='dataset',scenario_protocol_sha256=split['protocol_sha256'],sources=fingerprint,note=",
        "dict(schema=1,kind='dataset',scenario_protocol_sha256=split['protocol_sha256'],clock_contract=CLOCK.contract(),sources=fingerprint,note=")
    add(ops, "PV_experiments/represent.py",
        "dict(schema=1,experiment=cfg['name'],seeds=seeds,stage=args.stage,scope=args.scope,kind='collect',trajectory_manifest_sha256=",
        "dict(schema=1,experiment=cfg['name'],seeds=seeds,stage=args.stage,scope=args.scope,kind='collect',clock_contract=CLOCK.contract(),trajectory_manifest_sha256=")
    add(ops, "PV_experiments/represent.py",
        "scenario_protocol_sha256=split['protocol_sha256'],uncertainty_sha256=cfg['uncertainty_sha256'],sources=sources,",
        "scenario_protocol_sha256=split['protocol_sha256'],clock_contract=CLOCK.contract(),uncertainty_sha256=cfg['uncertainty_sha256'],skipped=skipped,sources=sources,")

    # Update the precomputed convergence contract to reflect the selected 15 s
    # integration resolution, while preserving all original benchmark rows.
    return ops


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def prepare_changes(root):
    ops=build_operations()
    changes={}
    for rel,items in ops.items():
        path=root/rel
        if not path.is_file():
            raise FileNotFoundError(f"Required source file not found: {rel}")
        before=path.read_text(encoding='utf-8')
        after=before
        for old,new,expected in items:
            if expected == 0:
                continue
            count=after.count(old)
            if after.count(new) >= expected:
                continue  # already applied (also handles old anchors contained in new text)
            if count == expected:
                after=after.replace(old,new)
            else:
                raise RuntimeError(
                    f"Source anchor mismatch in {rel}: expected {expected} old occurrence(s), "
                    f"found {count}; the repository may not be the inspected SB3-multirate-v1 base."
                )
        if after != before:
            changes[rel]=(before,after)

    # JSON audit artifact is transformed semantically, not by fragile text matching.
    rel="multirate_convergence.json"
    path=root/rel
    if not path.is_file():
        raise FileNotFoundError(f"Required audit artifact not found: {rel}")
    before=path.read_text(encoding='utf-8')
    data=json.loads(before)
    if data.get('clock',{}).get('integration_dt_s') == 15 and data.get('installed_resolution_pass') is True:
        pass
    elif data.get('clock',{}).get('integration_dt_s') == 30:
        passed=[r for r in data.get('results',[]) if int(r.get('step_seconds',-1))==15]
        if not passed or not all(bool(r.get('pass')) for r in passed):
            raise RuntimeError('Stored 15-second convergence rows do not all pass; refusing to mark the resolution accepted.')
        data['clock']['integration_dt_s']=15
        data['clock']['integration_substeps']=20
        data['installed_resolution_pass']=True
        data['note']=(
            '15 s passes the stored four-day, draw-0 engineering comparison against 1 s '
            'under the declared tolerances. This is a limited numerical benchmark, not a '
            'universal seasonal convergence claim or a controller-performance claim; '
            'extend the comparison across additional dates before making that broader claim.'
        )
    else:
        raise RuntimeError('Unexpected multirate_convergence.json clock state.')
    after=json.dumps(data,indent=2,ensure_ascii=False)+"\n"
    if after != before:
        changes[rel]=(before,after)
    return changes


def write_atomic(path, content):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",suffix=".tmp",dir=str(path.parent))
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='') as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='.',help='Repository root (default: current directory)')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check',action='store_true',help='Check source anchors without writing')
    group.add_argument('--apply',action='store_true',help='Apply V1.2 with timestamped backups')
    group.add_argument('--rollback',action='store_true',help='Restore the latest V1.2 backup')
    args=parser.parse_args()
    root=Path(args.root).resolve()
    required=('mbpo/env/simulation_clock.py','PV_experiments/train.py','SB3_workspace/workflow.py')
    for rel in required:
        if not (root/rel).is_file():
            raise SystemExit(f'Not a repository root: missing {rel}')

    if args.rollback:
        backup_root=PATCH_DIR/'backups'
        candidates=sorted(p for p in backup_root.iterdir() if p.is_dir()) if backup_root.exists() else []
        if not candidates:
            raise SystemExit('No V1.2 backup found.')
        latest=candidates[-1]
        restored=[]
        for src in latest.rglob('*'):
            if src.is_file():
                rel=src.relative_to(latest)
                shutil.copy2(src,root/rel)
                restored.append(rel.as_posix())
        print(f'V1.2 rollback restored {len(restored)} files from {latest.name}.')
        return

    changes=prepare_changes(root)
    if args.check:
        if not changes:
            print('V1.2 already installed; no source changes required.')
        else:
            print(f'V1.2 check passed: {len(changes)} files would change.')
            for rel in sorted(changes):
                print('  ',rel)
        return

    if not changes:
        print('V1.2 already installed; no changes written.')
        return

    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup_dir=PATCH_DIR/'backups'/stamp
    for rel,(before,after) in changes.items():
        target=root/rel
        backup=backup_dir/rel
        backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(target,backup)
    for rel,(before,after) in changes.items():
        write_atomic(root/rel,after)

    branch=None
    try:
        branch=subprocess.run(['git','-C',str(root),'rev-parse','--abbrev-ref','HEAD'],
                              check=True,capture_output=True,text=True).stdout.strip()
    except Exception:
        pass
    manifest={
        'patch_version':PATCH_VERSION,
        'base_repository':'hossein-omidi/mbpo_custom',
        'base_branch':'SB3-multirate-v1',
        'local_branch_at_apply':branch,
        'applied_utc':datetime.now(timezone.utc).isoformat(),
        'changed_files':sorted(changes),
        'before_sha256':{k:hashlib.sha256(v[0].encode()).hexdigest() for k,v in changes.items()},
        'after_sha256':{k:hashlib.sha256(v[1].encode()).hexdigest() for k,v in changes.items()},
    }
    write_atomic(PATCH_DIR/'applied_manifest.json',json.dumps(manifest,indent=2)+"\n")
    print(f"V1.2 applied: {len(changes)} files changed; weather/control remain 300 s, integration=15 s.")
    print("Model refit: every 5 complete episodes; independent day-level acceptance enabled.")
    print(f"Backups: {backup_dir}")
    if branch and branch!='SB3-multirate-v1':
        print(f"WARNING: local branch is {branch!r}, not 'SB3-multirate-v1'; inspect the diff before training.")


if __name__=='__main__':
    main()
