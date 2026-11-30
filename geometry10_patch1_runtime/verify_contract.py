#!/usr/bin/env python3
"""Offline deterministic contract test, plus actual module import checks."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--root',default='.')
    args=parser.parse_args(); sys.path.insert(0,str(Path(args.root).resolve()))
    import numpy as np
    import torch
    from mbpo.geometry10 import POWER_NORM, build, hold_action
    from mbpo.env.simulation_clock import CLOCK, SimulationClock
    from MBPO_workspace.src import dynamics
    from PV_experiments.representation.statistics import trajectory_clock
    from PostProcessing_MC_patch.tools import verify_mc_environment
    assert dynamics.POWER_NORM == POWER_NORM and dynamics.CLOCK is CLOCK
    assert verify_mc_environment.CLOCK is CLOCK
    assert CLOCK.weather_dt_s==CLOCK.control_dt_s
    assert CLOCK.substeps*CLOCK.integration_dt_s==CLOCK.control_dt_s
    assert CLOCK.periods==CLOCK.horizon+1
    assert CLOCK.episode_duration_s==CLOCK.horizon*CLOCK.control_dt_s
    assert np.isclose(CLOCK.kwh_per_w, CLOCK.control_dt_h/1000, rtol=0, atol=1e-15)
    for dt in (15,30):
        clock=SimulationClock(integration_dt_s=dt)
        assert np.isclose(clock.kwh_per_w,CLOCK.kwh_per_w,rtol=0,atol=1e-15)
    decision,_=trajectory_clock('action_tilt'); response,_=trajectory_clock('power_w')
    assert len(decision)==len(response)==CLOCK.horizon
    np.testing.assert_allclose(response-decision,CLOCK.control_dt_h,rtol=0,atol=1e-12)
    class Ref:
        def __init__(self):
            self.unwrapped=self; self.horizon=CLOCK.horizon
            self.num_action_steps=CLOCK.horizon; self.periods=CLOCK.periods
            self.interval_hours=CLOCK.control_dt_h; self.movement_penalty=1.
            self.movement_cost_mode='geometry'; self.actuator_power_w=30.
            self.slew_rate_tilt_deg_s=1.5; self.slew_rate_azimuth_deg_s=2.
    class Ensemble:
        def predict_outcome(self,states,actions,**kw):
            return np.tile(np.array([0.,0.,0.,.5],np.float32),(len(states),1)),np.zeros(len(states),np.float32)
    ref=Ref(); fake=dynamics.StructuredFakeEnv(Ensemble(),ref)
    fake.solar_context=SimpleNamespace(next=lambda states,ids: states[:,6:9].copy())
    states=build(400.,100.,500.,45.,180.,45.,180.,1.)[None,:]
    action=np.asarray(hold_action(45.),np.float32)[None,:]
    nxt,reward,done,unc,valid=fake.step(states,action,stochastic=False,scenario_ids=['2023-06-02'])
    assert valid[0] and not done[0]
    np.testing.assert_allclose(reward,[.5*POWER_NORM*CLOCK.kwh_per_w],rtol=0,atol=1e-7)
    np.testing.assert_allclose(fake.last_movement_kwh,[0.],rtol=0,atol=1e-12)
    np.testing.assert_allclose(nxt[:,9],[1-1/CLOCK.horizon],rtol=0,atol=1e-7)
    ref.interval_hours *= .5
    try: dynamics.StructuredFakeEnv(Ensemble(),ref)
    except ValueError as exc: assert 'canonical Geometry10 clock' in str(exc)
    else: raise AssertionError('Mismatched control interval was not rejected')
    print('Active integration:',CLOCK.integration_dt_s,'s; substeps:',CLOCK.substeps)
    print('Control:',CLOCK.control_dt_s,'s; horizon:',CLOCK.horizon,'; factor:',POWER_NORM*CLOCK.kwh_per_w,'kWh')
    print('Torch:',torch.__version__,'CPU tensor:',torch.zeros(1,device='cpu').device)
    print('PATCH 1 CONTRACT: PASS')

if __name__=='__main__': main()
