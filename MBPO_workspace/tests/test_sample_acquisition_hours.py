"""Known sample counts, censoring, parity target and clock conversion."""
import json
import numpy as np
import pandas as pd
import pytest
from PV_experiments.advanced_learning import compute, export_acquisition_hours
from mbpo.env.simulation_clock import CLOCK


def test_sample_acquisition_hours_and_astronomical_parity(tmp_path):
    steps=np.arange(1,5)*50*CLOCK.horizon
    curves={'sac': np.array([[.5,.8,.91,1.1],[.2,.3,.5,.7]]),
            'mbpo': np.array([[.91,.95,1.01,1.02],[.91,.95,1.1,1.2]])}
    # Two distinct paired seed trajectories and two fixed validation days.
    matrices={a:np.repeat(v[:,None,:],2,axis=1) for a,v in curves.items()}
    t=np.broadcast_to(np.arange(1,5)[None,:,None]*np.array([6.,4.,10.]),(2,4,3)).copy()
    d=dict(steps=steps,seeds=[0,1],days=['2020-01-01','2020-02-01'],
           target=.9,dual=1.,fixed=0.,fraction=.9,sustain=2,horizon=CLOCK.horizon,
           matrix=matrices,times={a:t.copy() for a in matrices})
    primary=compute(d)
    export_acquisition_hours(d,primary,tmp_path)
    rep=json.loads((tmp_path/'acquisition_hours_summary.json').read_text())
    r=rep['targets']['frozen_relative']; p=rep['targets']['astronomical_parity']
    assert r['confirmation_status_counts']==dict(both=1,sac_only=0,mbpo_only=1,neither=0)
    assert r['conditional_sample_reduction_percent']['mean']==pytest.approx(50.)
    assert r['conditional_acquisition_hours_saved']['mean']==pytest.approx(19500*CLOCK.control_dt_h)
    assert r['restricted_acquisition_hours_saved']['mean']==pytest.approx(19500*CLOCK.control_dt_h)
    assert p['conditional_acquisition_hours_saved'] is None
    assert p['confirmation_status_counts']==dict(both=0,sac_only=0,mbpo_only=2,neither=0)
    assert p['restricted_acquisition_hours_saved']['mean']==0.
    runs=pd.read_csv(tmp_path/'acquisition_hours_by_seed.csv')
    missing=runs[(runs.target=='frozen_relative') & (runs.algorithm=='sac') & (runs.seed==1)].iloc[0]
    assert pd.isna(missing.acquisition_hours_to_confirmation)
    assert missing.restricted_acquisition_hours==pytest.approx(39000*CLOCK.control_dt_h)
    assert rep['episode_acquisition_hours']==pytest.approx(16.25)
    assert d['target']==.9  # no mutation of primary target
