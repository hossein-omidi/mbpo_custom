import numpy as np
from types import SimpleNamespace

from mbpo.env.simulation_clock import CLOCK, SimulationClock
from MBPO_workspace.src.ensemble_tools import independent_acceptance_metrics, calibration_indices


def test_v12_clock_contract():
    assert CLOCK.weather_dt_s == 300
    assert CLOCK.control_dt_s == 300
    assert CLOCK.integration_dt_s == 15
    assert CLOCK.substeps == 20
    assert CLOCK.horizon == 195
    assert CLOCK.periods == 196
    assert CLOCK.contract()["contract_version"] == "geometry10_multirate_v2"
    assert CLOCK.contract()["integration_substeps"] == 20


def test_clock_rejects_nondivisor_integration_step():
    try:
        SimulationClock(integration_dt_s=7)
    except ValueError:
        pass
    else:
        raise AssertionError("A non-divisor integration interval must be rejected")


class _Replay:
    def __init__(self):
        self.scenario_names=[f"day-{i}" for i in range(8)]
        self.scenario_ids=np.repeat(np.arange(8),16)
        n=len(self.scenario_ids)
        self.states=np.zeros((n,10),dtype=np.float32)
        self.states[:,0]=0.3
        self.states[:,1]=0.2
        self.states[:,2]=0.20
        self.states[:,3]=0.5
        self.states[:,5]=1.0
        self.states[:,8]=1.0
        self.states[:,9]=0.5
        self.actions=np.zeros((n,2),dtype=np.float32)
        self.next_states=self.states.copy()
        self.next_states[:,2]=0.25
        self.interval_mean_power_norm=np.full(n,0.40,dtype=float)


class _PerfectOneStepModel:
    gjs_quantile=None
    gjs_threshold=None
    fit_count=1

    def predict_outcome(self,states,actions,*,stochastic=True,rng=None,record=False,clip_to_bounds=False):
        x=np.asarray(states)
        out=np.zeros((len(x),4),dtype=np.float32)
        out[:,2]=0.05
        out[:,3]=0.40
        return out,np.zeros(len(x),dtype=np.float32)


class _PersistenceModel(_PerfectOneStepModel):
    def predict_outcome(self,states,actions,*,stochastic=True,rng=None,record=False,clip_to_bounds=False):
        x=np.asarray(states)
        out=np.zeros((len(x),4),dtype=np.float32)
        out[:,3]=x[:,2]
        return out,np.zeros(len(x),dtype=np.float32)


def test_independent_acceptance_uses_days_as_inferential_units():
    replay=_Replay()
    model=_PerfectOneStepModel()
    metrics=independent_acceptance_metrics(
        model,replay,np.arange(len(replay.states)),
        samples=8,max_per_day=16,min_fraction=.80,confidence=.95)
    assert metrics["model_acceptance_days"]==8
    assert metrics["model_acceptance_expected_days"]==8
    assert metrics["model_acceptance_min_day_fraction"]==1.0
    assert metrics["model_acceptance_reward_mse_improvement_lcb_kwh2"]>0
    assert metrics["model_acceptance_endpoint_mse_improvement_lcb_norm2"]>0


def test_independent_acceptance_does_not_claim_gain_for_persistence():
    replay=_Replay()
    model=_PersistenceModel()
    metrics=independent_acceptance_metrics(
        model,replay,np.arange(len(replay.states)),
        samples=8,max_per_day=16,min_fraction=.80,confidence=.95)
    assert metrics["model_acceptance_days"]==8
    assert abs(metrics["model_acceptance_reward_skill_vs_persistence"])<1e-12
    assert abs(metrics["model_acceptance_endpoint_power_skill_vs_persistence"])<1e-12
    assert abs(metrics["model_acceptance_reward_mse_improvement_lcb_kwh2"])<1e-12


class _RoleReplay:
    def __init__(self):
        self.scenario_names=[f"day-{i}" for i in range(16)]
        self.scenario_ids=np.repeat(np.arange(16),4)
    def scenario_split(self,fraction,seed=0):
        train_days=np.arange(8)
        holdout_days=np.arange(8,16)
        train=np.flatnonzero(np.isin(self.scenario_ids,train_days))
        holdout=np.flatnonzero(np.isin(self.scenario_ids,holdout_days))
        return train,holdout


def test_acceptance_fold_rotates_by_generation_without_overlap():
    replay=_RoleReplay()
    _,selection0,acceptance0=calibration_indices(replay,.2,fold=0)
    _,selection1,acceptance1=calibration_indices(replay,.2,fold=1)
    assert set(selection0).isdisjoint(set(acceptance0))
    assert set(selection1).isdisjoint(set(acceptance1))
    assert set(selection0)==set(acceptance1)
    assert set(acceptance0)==set(selection1)
