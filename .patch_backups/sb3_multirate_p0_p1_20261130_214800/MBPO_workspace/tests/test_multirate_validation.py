import hashlib
from types import SimpleNamespace
import numpy as np
from MBPO_workspace.src.ensemble_tools import (
    day_balanced_indices, stochastic_reward_metrics, calibration_ready,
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
    def __init__(self,n_days):
        buckets={0:[],1:[]}; i=0
        while min(map(len,buckets.values()))<n_days//2:
            name=f'day-{i}'
            parity=int.from_bytes(hashlib.sha256(('pv-gjs-cal-v1|'+name).encode()).digest()[:8],'big')%2
            if len(buckets[parity])<n_days//2:
                buckets[parity].append(name)
            i+=1
        self.scenario_names=buckets[0]+buckets[1]
        self.scenario_ids=np.repeat(np.arange(n_days),16)
    def scenario_split(self,fraction,seed=0):
        return np.array([],dtype=int),np.arange(len(self.scenario_ids),dtype=int)


def test_gjs_calibration_requires_eight_independent_days_per_side():
    assert not calibration_ready(_WholeDayReplay(8),.2,min_days=8)
    assert calibration_ready(_WholeDayReplay(16),.2,min_days=8)
