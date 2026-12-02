import copy
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from SAC_workspace.src.training.replay_buffer import ReplayBuffer
from MBPO_workspace.src.dynamics import DynamicsEnsemble,StructuredFakeEnv,gaussian_nll
from MBPO_workspace.src.replay import ScenarioReplayBuffer,mix_batches
from mbpo.geometry10 import build, TAU, POWER_NORM, azimuth, pose_transition, hold_action
from mbpo.env.simulation_clock import CLOCK


def mkstate(tau=1., tilt=.4, az=0.,p=.1):
    return build(800.,500.,p*POWER_NORM,tilt*90.,180.+135.*az,60.,150.,tau)


class FakePredictor:
    def predict_outcome(self, states, actions, stochastic=True, *, clip_to_bounds=True):
        deltas=np.zeros((len(states),4),dtype=np.float32)
        deltas[:,2]=.1
        deltas[:,3]=states[:,2]+.1
        return deltas,np.zeros(len(states),dtype=np.float32)


class FakeUnderlying:
    movement_penalty=0.;movement_cost_mode='geometry';actuator_power_w=30.
    slew_rate_tilt_deg_s=1.5;slew_rate_azimuth_deg_s=2.;interval_hours=CLOCK.control_dt_h
    num_action_steps=CLOCK.horizon;periods=CLOCK.periods

class ModelTests(unittest.TestCase):
    def test_gaussian_nll_is_exact(self):
        mu=torch.zeros(4,3);ls=torch.zeros(4,3);target=torch.zeros(4,3)
        self.assertAlmostEqual(gaussian_nll(mu,ls,target).item(),1.5*np.log(2*np.pi),places=5)

    def test_group_level_holdout(self):
        b=ScenarioReplayBuffer(500,seed=6,validation_fraction=.25)
        for group in ['2018-01-01','2018-01-02','2019-01-01','2019-01-02']:
            for t in range(60):
                b.add(mkstate(tau=(CLOCK.horizon-t)/CLOCK.horizon),hold_action(36.,180.),.01,
                      mkstate(tau=(CLOCK.horizon-t-1)/CLOCK.horizon),False,group,
                      interval_mean_power_norm=.1)
        a,c=b.scenario_split(.25,seed=4)
        self.assertFalse(set(b.scenario_ids[a]).intersection(set(b.scenario_ids[c])))
        self.assertEqual(len(a)+len(c),len(b))
        data=b.state_dict();b2=ScenarioReplayBuffer(500);b2.load_state_dict(data)
        self.assertEqual(len(b2),len(b));self.assertEqual(b2.scenario_names,b.scenario_names)

    def test_mix_never_promotes_model_data_to_real_pool(self):
        real=ScenarioReplayBuffer(100,seed=2)
        model=ReplayBuffer(100,seed=3)
        for t in range(80):
            s=mkstate(tau=(CLOCK.horizon-t)/CLOCK.horizon)
            sn=mkstate(tau=(CLOCK.horizon-t-1)/CLOCK.horizon)
            real.add(s,hold_action(36.,180.),.01,sn,False,'2019-01-01',interval_mean_power_norm=float(s[2]))
            model.add(s,hold_action(36.,180.),.02,sn,False)
        batch,nr,nm=mix_batches(real,model,20,.75,np.random.default_rng(4))
        self.assertEqual((nr,nm),(15,5))
        self.assertEqual(int(np.isclose(batch['rewards'],.02).sum()),5)

    def test_one_step_physical_projection_and_terminal_mask(self):
        # Only the exogenous ephemeris is mocked; use real pose and energy code.
        dummy=types.SimpleNamespace(unwrapped=FakeUnderlying(),horizon=CLOCK.horizon)
        fe=StructuredFakeEnv(FakePredictor(),dummy)
        fe.solar_context.next=lambda states, ids: states[:,6:9].copy()
        s=np.stack([mkstate(tau=1/CLOCK.horizon,tilt=.99,az=.99,p=.5),
                    mkstate(tau=1.,tilt=.1,az=-.99,p=.2)])
        a=np.array([[1,1],[-1,-1]],dtype=np.float32)
        ns,r,d,uncertainty,valid=fe.step(s,a,scenario_ids=['2019-01-01']*2)
        np.testing.assert_array_equal(d,[True,False])
        self.assertAlmostEqual(float(ns[0,TAU]),0,places=6)
        self.assertAlmostEqual(float(ns[1,TAU]),1-1/CLOCK.horizon,places=6)
        np.testing.assert_allclose(ns[:,3],[1.,0.],atol=1e-6)
        np.testing.assert_allclose(azimuth(ns[:,4:6]),[315.,45.],atol=1e-4)
        self.assertTrue(np.all(valid))
        self.assertAlmostEqual(float(r[0]),.6*POWER_NORM*CLOCK.kwh_per_w,places=6)

    def test_probabilistic_ensemble_fits_and_restores(self):
        b=ScenarioReplayBuffer(1000,seed=1)
        rng=np.random.default_rng(5)
        for i in range(400):
            s=mkstate(tau=(CLOCK.horizon-(i%100))/CLOCK.horizon,p=float(rng.uniform(.04,.2)))
            a=rng.uniform(-1,1,size=2).astype(np.float32)
            nxt=s.copy();nxt[:3]=np.clip(nxt[:3]+rng.normal(0,.01,3),0,1);
            tilt,az,tau,*_=pose_transition(s[None],a[None],CLOCK.horizon)
            nxt[3]=tilt[0];nxt[4:6]=az[0];nxt[TAU]=tau[0]
            mean=float((s[2]+nxt[2])/2)
            b.add(s,a,mean*POWER_NORM*CLOCK.kwh_per_w,nxt,False,
                  f'2019-06-{1+i%8:02d}',interval_mean_power_norm=mean)
        ens=DynamicsEnsemble(num_models=2,num_elites=2,hidden_dim=8,seed=5)
        metrics=ens.fit(b,epochs=2,patience=2,max_samples=240,batch_size=64)
        self.assertTrue(np.isfinite(metrics['model_val_nll']))
        delta,unc=ens.predict_delta(b.states[:9],b.actions[:9])
        self.assertEqual(delta.shape,(9,3));self.assertTrue(np.isfinite(delta).all())
        state=ens.state_dict()
        ens2=DynamicsEnsemble(num_models=2,num_elites=2,hidden_dim=8,seed=14)
        ens2.load_state_dict(state)
        np.testing.assert_allclose(ens2.predict_delta(b.states[:9],b.actions[:9])[0],
                                   ens.predict_delta(b.states[:9],b.actions[:9])[0])

if __name__=='__main__':unittest.main()
