import hashlib
from types import SimpleNamespace
import numpy as np
from MBPO_workspace.src.ensemble_tools import (
    day_balanced_indices, stochastic_reward_metrics, calibration_ready, calibration_indices,
)


def test_day_balanced_indices_preserves_days_and_spreads_rows():
    replay=SimpleNamespace(scenario_ids=np.repeat([0,1],[50,10]))
    idx=day_balanced_indices(replay,np.arange(60),max_per_day=8)
    assert len(idx)==16
    assert set(replay.scenario_ids[idx])=={0,1}
    first=np.sort(idx[replay.scenario_ids[idx]==0])
    assert first[0]==0 and first[-1]==49
    assert len(np.unique(first))==8


def test_stochastic_reward_skill_is_day_weighted_and_detects_missing_day():
    states=np.zeros((4,10),float)
    states[:,2]=[.1,.1,.7,.7]
    truth=np.array([.2,.2,.8,.8])
    ids=np.array([0,0,1,1])
    pred=np.tile(truth+.01,(4,1))
    accepted=np.ones_like(pred,dtype=bool)
    metrics=stochastic_reward_metrics(states,truth,ids,pred,accepted,
        power_norm=2000.,kwh_per_w=300./3.6e6)
    assert metrics['model_holdout_accepted_days']==2
    assert metrics['model_holdout_stochastic_reward_skill_vs_persistence']>0
    accepted[:,2:]=False
    metrics=stochastic_reward_metrics(states,truth,ids,pred,accepted,
        power_norm=2000.,kwh_per_w=300./3.6e6)
    assert metrics['model_holdout_accepted_days']==1
    assert metrics['model_holdout_stochastic_acceptance']>0


class _WholeDayReplay:
    def __init__(self,n_days,active_days=None):
        buckets={0:[],1:[]}; i=0
        while min(map(len,buckets.values()))<n_days//2:
            name=f'day-{i}'
            parity=int.from_bytes(hashlib.sha256(('pv-gjs-cal-v1|'+name).encode()).digest()[:8],'big')%2
            if len(buckets[parity])<n_days//2:
                buckets[parity].append(name)
            i+=1
        self.scenario_names=buckets[0]+buckets[1]
        all_ids=np.repeat(np.arange(n_days),16)
        self.scenario_ids=(all_ids if active_days is None else
                           all_ids[np.isin(all_ids,np.asarray(active_days,dtype=int))])
    def scenario_split(self,fraction,seed=0):
        return np.array([],dtype=int),np.arange(len(self.scenario_ids),dtype=int)


def _calibration_role_map(replay):
    _train, selection, acceptance = calibration_indices(replay, .2)

    # calibration_indices returns transition-row indices, not one index per day.
    # Reduce to unique scenario IDs before checking day-level disjointness.
    selection_days = set(map(int, np.unique(replay.scenario_ids[selection])))
    acceptance_days = set(map(int, np.unique(replay.scenario_ids[acceptance])))
    active_days = set(map(int, np.unique(replay.scenario_ids)))

    assert selection_days.isdisjoint(acceptance_days)
    assert selection_days | acceptance_days == active_days

    roles = {sid: "selection" for sid in selection_days}
    roles.update({sid: "acceptance" for sid in acceptance_days})
    return roles



def test_gjs_calibration_requires_eight_independent_days_per_side():
    assert not calibration_ready(_WholeDayReplay(8),.2,min_days=8)
    assert calibration_ready(_WholeDayReplay(16),.2,min_days=8)


def test_model_selection_and_acceptance_membership_is_stable_when_active_days_change():
    full=_WholeDayReplay(16)
    full_roles=_calibration_role_map(full)
    active=[0,1,2,3,8,9,10,11,12,13,14,15]
    reduced=_WholeDayReplay(16,active_days=active)
    reduced_roles=_calibration_role_map(reduced)
    assert reduced_roles == {sid:role for sid,role in full_roles.items() if sid in set(active)}


def test_accepted_support_distribution_rejects_raw_out_of_bounds_draws():
    from mbpo.audit_support import accepted_support_distribution

    class ToyEnsemble:
        gjs_quantile = None
        def predict_outcome(self, states, actions, *, stochastic, rng, record, clip_to_bounds):
            assert stochastic is True and record is False and clip_to_bounds is False
            out=np.zeros((len(states),4),dtype=float)
            out[:,0]=np.where(np.arange(len(states))%2==0,.9,.1)
            out[:,3]=.4
            return out,np.zeros(len(states),dtype=float)

    states=np.full((2,10),.2,dtype=np.float32)
    actions=np.zeros((2,2),dtype=np.float32)
    result=accepted_support_distribution(ToyEnsemble(),states,actions,
        seed=7,samples=4,chunk=2,min_accepted=2)
    np.testing.assert_array_equal(result['accepted_counts'],[0,4])
    np.testing.assert_array_equal(result['valid'],[False,True])
    assert np.isnan(result['mean'][0]).all()
    np.testing.assert_allclose(result['mean'][1,:3],[.3,.2,.2])
    assert result['mean'][1,3]==.4

