"""Read-only pytest regression checks for experiment/v3. See accompanying instructions.
Set PV_AUDIT_RUN to a completed managed experiment. No training or test-stage rollout.
"""
import os, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(os.environ.get('PV_AUDIT_RUN','outputs/paper_experiments/sac_v3_dueling_paired_5040_seed0'))
SEED = int(os.environ.get('PV_AUDIT_SEED','0'))
RUN = ROOT / 'runs' / f'sac_seed{SEED}'
EVAL = ROOT / 'evaluations' / 'validation' / f'seed{SEED}'
METHODS = {'sac','astronomical','fixed','horizontal'}
ROOT = (
    Path(os.environ["PV_AUDIT_RUN"]).expanduser().resolve()
    if os.environ.get("PV_AUDIT_RUN")
    else None
)

SEED = int(os.environ.get("PV_AUDIT_SEED", "0"))

RUN = ROOT / "runs" / f"sac_seed{SEED}" if ROOT else None

EVAL = (
    ROOT / "evaluations" / "validation" / f"seed{SEED}"
    if ROOT else None
)

METHODS = {"sac", "astronomical", "fixed", "horizontal"}


def require_file(directory, filename):
    if directory is None:
        pytest.fail(
            "PV_AUDIT_RUN must identify an existing "
            "managed experiment.",
            pytrace=False,
        )

    path = directory / filename

    if not path.is_file() or path.stat().st_size == 0:
        pytest.fail(
            f"Required scientific evidence is missing "
            f"or empty: {path}",
            pytrace=False,
        )

    return path


def read(path):
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def split():
    return read(require_file(RUN, "scenario_split.json"))


@pytest.fixture(scope="module")
def daily():
    return pd.read_csv(
        require_file(EVAL, "daily_by_draw.csv")
    )


@pytest.fixture(scope="module")
def trace():
    return pd.read_csv(
        require_file(EVAL, "trajectories_draw0.csv")
    )
def trace(): return pd.read_csv(EVAL/'trajectories_draw0.csv')
def close(a,b): np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-11)

def test_partition_disjoint(split):
    lists=[split[k] for k in ('train_ids','validation_ids','test_ids')]
    assert all(len(x)==len(set(x)) for x in lists)
    assert len(set().union(*map(set,lists)))==sum(map(len,lists))
    p=np.array(split['train_probabilities']); assert len(p)==len(lists[0]); assert np.isfinite(p).all() and (p>=0).all(); close(p.sum(),1)

def test_training_schedule(split):
    e=pd.read_csv(RUN/'episodes.csv'); assert len(e)>0
    assert set(e.scenario_id)<=set(split['train_ids']); assert not e.epoch.duplicated().any()
    close(e.return_kwh,e.gross_energy_kwh-e.movement_cost_kwh)

def test_partition_requested_counts(split):
    for month in range(1,13):
        for role in ('validation','test'):
            assert sum(int(s[5:7])==month for s in split[role+'_ids'])==split[role+'_days_per_month']

def test_partition_rejects_insufficient_dates():
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol_from_rows
    rows=[dict(scenario_id=f'2020-{m:02d}-{d:02d}',year=2020,month=m,day=d) for m in range(1,13) for d in range(1,4)]
    with pytest.raises(ValueError): build_scenario_protocol_from_rows(rows,manifest_sha256='0'*64,validation_days_per_month=1,test_days_per_month=2)

def test_matched_evaluation(daily,split):
    assert set(daily.scenario_id)==set(split['validation_ids']); assert set(daily.method)==METHODS
    assert not daily.duplicated(['scenario_id','draw','method']).any()
    assert np.isfinite(daily[['gross_kwh','movement_kwh','net_kwh']]).all().all()
    for _,g in daily.groupby(['scenario_id','draw']):
        assert set(g.method)==METHODS
        for c in ('weather_sha256','initial_tilt_deg','initial_azimuth_deg'): assert g[c].notna().all() and g[c].nunique()==1
    draws=[set(g.draw) for _,g in daily.groupby('scenario_id')]; assert all(x==draws[0] for x in draws)
    assert draws[0]==set(range(len(draws[0])))

def test_energy_and_motor(daily,trace):
    close(daily.net_kwh,daily.gross_kwh-daily.movement_kwh)
    close(trace.net_kwh,trace.gross_kwh-trace.movement_kwh)
    close(trace.gross_kwh,trace.interval_mean_power_w*300/3.6e6)
    # Frozen audited physical contract; fail rather than silently assume a changed contract.
    cfg=read(RUN/'config.json')['eval_env']; assert cfg['max_delta_tilt']==5 and cfg['max_delta_azimuth']==10
    assert cfg['movement_penalty']==1
    close(trace.movement_kwh,30*(trace.delta_tilt_deg.abs()/1.5+trace.delta_azimuth_deg.abs()/2)/3.6e6)
    assert trace.delta_tilt_deg.abs().max()<=5+1e-9 and trace.delta_azimuth_deg.abs().max()<=10+1e-9

def test_clock_cumulative_and_daily(trace,daily):
    assert not trace.duplicated(['scenario_id','draw','method','step']).any()
    assert set(trace.draw)=={0}
    for key,g in trace.groupby(['scenario_id','draw','method']):
        g=g.sort_values('step'); assert len(g)==195
        t=pd.to_datetime(g.timestamp_utc,utc=True); expected=pd.date_range(key[0]+' 08:50',periods=195,freq='5min',tz='UTC'); assert list(t)==list(expected)
        close(g.cumulative_net_kwh,g.net_kwh.cumsum())
        r=daily[(daily.scenario_id==key[0])&(daily.draw==key[1])&(daily.method==key[2])]; assert len(r)==1
        for c in ('gross_kwh','movement_kwh','net_kwh'): close(g[c].sum(),r[c].iloc[0])
    for _,g in trace.groupby(['scenario_id','step']):
        assert set(g.method)==METHODS
        for c in ('decision_dni_wm2','decision_dhi_wm2','decision_ghi_wm2'): assert g[c].nunique()==1

def independent_stats(x):
    d,m=x.shape; mu=x.mean(); dm=x.mean(1); b=np.mean((dm-mu)**2); w=np.mean((x-dm[:,None])**2); u=x.var(1,ddof=1).mean(); corr=b-(d-1)/(d*m)*u
    return dict(mean_net_kwh=mu,between_day_variance_kwh2=b,within_day_uncertainty_variance_kwh2=w,total_empirical_variance_kwh2=b+w,total_descriptive_sd_kwh=np.sqrt(b+w),within_day_unbiased_variance_kwh2=u,between_day_untruncated_correction_kwh2=corr,between_day_variance_corrected_kwh2=max(0,corr),mc_se_mean_fixed_days_kwh=np.sqrt(u/(d*m)))

def test_mc_reference(daily):
    s=read(EVAL/'summary.json'); p=daily.pivot(index=['scenario_id','draw'],columns='method',values='net_kwh'); assert not p.isna().any().any()
    for method in METHODS:
        for k,v in independent_stats(p[method].unstack().to_numpy()).items(): close(v,s['methods'][method][k])
    for method in METHODS-{'sac'}:
        expected=independent_stats((p.sac-p[method]).unstack().to_numpy()); pairs=s['paired_net_energy_differences']; key=next((k for k in (f'sac_minus_{method}',f'sac-{method}',method) if k in pairs),None); assert key is not None, list(pairs)
        for k,v in expected.items(): close(v,pairs[key][k])

def test_cumulative_covariance_and_singleton():
    from PV_experiments.representation.statistics import equal_mixture,seed_summary
    x=np.array([1.,3.,3.,1.]).reshape(1,1,2,2); s=equal_mixture(x.cumsum(-1)); close(s['sd_total'],[1,0]); assert np.isnan(s['sd_seed_means']).all(); assert seed_summary([1])==(1.,None)
    close(equal_mixture(np.array([1.,1.]).reshape(1,1,2))['sd_total'],0)

def test_circular():
    from PV_experiments.representation.statistics import circular_stats
    a,r=circular_stats([359,1]); assert min(abs(a),abs(a-360))<1e-9; assert r>.99
    a,r=circular_stats([0,180]); assert np.isnan(a) and r<1e-8

def test_oracle_geometry():
    from mbpo.env.baseline_contract import isotropic_max_poa_tilt
    grid=np.linspace(0,90,9001); rng=np.random.default_rng(42)
    cases=[(30,800,700,0,0),(60,0,500,500,.2),(110,500,100,50,.8),(90,0,0,0,0)]
    cases += [(rng.uniform(0,180),*rng.uniform(0,1500,3),rng.uniform(0,1)) for _ in range(100)]
    for z,dn,gh,dh,rho in cases:
        def poa(b):
            b=np.deg2rad(b); return dn*np.maximum(0,np.cos(np.deg2rad(z)-b))+dh*(1+np.cos(b))/2+rho*gh*(1-np.cos(b))/2
        b=isotropic_max_poa_tilt(z,dn,gh,dh,rho); assert 0<=b<=90; assert poa(b)>=poa(grid).max()-1e-8

def test_nominal_generator_identity():
    from mbpo.env.trajectory_uncertainty import generate_weather_profile
    f=pd.DataFrame(dict(dni=[0.,800.],dhi=[0.,100.],ghi=[0.,500.],temperature=[20.,21.],wind_speed=[1.,2.],surface_albedo=[.2,.2])); original=f.copy(deep=True)
    out,_=generate_weather_profile(f,[0,.5],{'enabled':False},seed=42); pd.testing.assert_frame_equal(out,original,check_exact=True); pd.testing.assert_frame_equal(f,original,check_exact=True)

def test_gru_no_persistent_state():
    import torch, gymnasium as gym
    from SB3_workspace.features import WeatherGRUExtractor,policy_input_bounds
    from SB3_workspace.env import THERMAL6_SOLAR_RELATIVE,policy_features
    mode=THERMAL6_SOLAR_RELATIVE; enc=dict(type='weather_gru',window_size=8,hidden_size=8,padding_type='reset'); lo,hi=policy_input_bounds(mode,enc)
    net=WeatherGRUExtractor(gym.spaces.Box(lo,hi,dtype=np.float32),policy_features(mode),8).eval()
    # Use finite, in-bounds inputs even for unbounded temperature features.
    bounded=np.isfinite(lo)&np.isfinite(hi)
    x_np=np.zeros_like(lo,dtype=np.float32)
    x_np[bounded]=lo[bounded]+0.5*(hi[bounded]-lo[bounded])
    x_np=np.clip(x_np,lo,hi)
    y_np=x_np.copy()
    y_np[bounded]=lo[bounded]+0.25*(hi[bounded]-lo[bounded])
    assert np.isfinite(x_np).all() and np.isfinite(y_np).all()
    x=torch.tensor(x_np[None],dtype=torch.float32)
    y=torch.tensor(y_np[None],dtype=torch.float32)
    with torch.no_grad():
        a=net(x).clone()
        b=net(y)
        c=net(x)
        assert torch.isfinite(a).all() and torch.isfinite(b).all() and torch.isfinite(c).all()
        torch.testing.assert_close(a,c,rtol=0,atol=0)

@pytest.mark.skip(reason='Requires real physical environment with controlled identical-prefix weather injection; not certified by GRU unit test')
def test_full_observation_causality(): pass
@pytest.mark.skip(reason='Requires actual PVEnv reset and frozen configuration; GRU statelessness alone is insufficient')
def test_full_history_reset(): pass
@pytest.mark.skip(reason='Nominal managed evaluation interface not implemented yet; requires checkpoint and seal integration test')
def test_nominal_checkpoint_provenance(): pass
@pytest.mark.skip(reason='Figure-level scope verification requires actual rendered figure and manifest contract')
def test_representation_scope(): pass
