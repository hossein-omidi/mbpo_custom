import numpy as np
import pytest
from MBPO_workspace.src.ensemble_tools import probabilistic_acceptance_metrics, model_acceptance_passes


def scores(p,y,base,ids):
    s=np.zeros((len(y),10));s[:,2]=base
    return probabilistic_acceptance_metrics(s,y,ids,p,power_norm=1.,kwh_per_w=1.,seed=77)


def test_fair_crps_matches_distinct_pair_definition():
    rng=np.random.default_rng(42);p=rng.uniform(-.1,1.1,(16,24));y=rng.uniform(0,1,24);ids=np.repeat(np.arange(8),3)
    r=scores(p,y,.3,ids);m=len(p)
    direct=np.abs(p-y).mean(axis=0)-np.abs(p[:,None]-p[None,:]).sum(axis=(0,1))/(2*m*(m-1))
    assert np.isclose(r['model_holdout_fair_crps_kwh'],direct.mean())
    assert np.isclose(r['model_holdout_mean_reward_rmse_kwh'],np.sqrt(np.mean((p.mean(0)-y)**2)))


def test_calibrated_distribution_can_beat_persistence_despite_sample_rmse():
    # Conditional truth and stochastic draws exactly balanced, independent pairs.
    y=np.tile([.3,.7],8*32);ids=np.repeat(np.arange(8),64);p=np.tile(np.r_[np.full(8,.3),np.full(8,.7)][:,None],(1,len(y)))
    # Persistence is close to the optimal mean. Individual draw RMSE is worse.
    r=scores(p,y,.52,ids)
    assert np.sqrt(np.mean((p-y)**2))>np.sqrt(np.mean((.52-y)**2))
    assert r['model_holdout_mean_reward_skill_lcb']>0
    assert r['model_holdout_crps_skill_lcb']>0


def test_nonfinite_raw_and_incomplete_day_scores_fail_closed():
    from MBPO_workspace.tests.test_stage2_acceptance import valid_stats
    stats=valid_stats();assert model_acceptance_passes(stats,8,.25)
    # Legacy single-draw loss is no longer a forecast quality gate.
    stats['model_holdout_stochastic_reward_skill_vs_persistence']=-1.
    assert model_acceptance_passes(stats,8,.25)
    p=np.full((16,16),.5);p[0,0]=np.nan;y=np.full(16,.5);ids=np.repeat(np.arange(8),2)
    stats.update(scores(p,y,.2,ids));assert not model_acceptance_passes(stats,8,.25)
    p[0,0]=.5;r=scores(p[:,:14],y[:14],.2,ids[:14]);assert np.isnan(r['model_holdout_crps_skill_lcb'])
    stats=valid_stats();stats['model_holdout_min_acceptance_fraction']=.24;assert not model_acceptance_passes(stats,8,.25)


def test_day_weights_not_row_weights():
    y=np.r_[np.full(100,.5),.5];p=np.tile(np.r_[np.full(100,.5),.9],(16,1));r=scores(p,y,.2,np.r_[np.zeros(100),1])
    assert np.isclose(r['model_holdout_mean_reward_rmse_kwh'],np.sqrt(.16/2))
    assert np.isclose(r['model_holdout_fair_crps_kwh'],.2)


def test_diagnostic_pairing_contract():
    from PV_experiments.single_day import assert_pair
    row=dict(draw=0,weather_sha256='same',initial_tilt_deg=30.,initial_azimuth_deg=180.)
    assert_pair([row,dict(row)])
    with pytest.raises(ValueError):assert_pair([row,dict(row,weather_sha256='different')])


def test_day_selection_scans_only_supplied_training_ids():
    from types import SimpleNamespace
    from PV_experiments.single_day import select_day
    class Env:
        def __init__(self):self.unwrapped=SimpleNamespace();self.seen=[]
        def reset(self,scenario_id,realization_id):
            assert realization_id==0;self.seen.append(scenario_id)
            ratio=.95 if scenario_id.endswith('02') else .1
            self.unwrapped.weather_profile=dict(ghi=[0,100,100,0],dhi=np.asarray([0,100,100,0])*ratio,dni=[0,80,40,0])
    e=Env();ids=['2020-01-01','2020-01-02'];sid,rows=select_day(e,ids,'overcast',4)
    assert sid=='2020-01-02' and set(e.seen)==set(ids) and len(rows)==2
