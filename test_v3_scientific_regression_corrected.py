"""Read-only pytest regression checks for experiment/v3. See accompanying instructions.
Set PV_AUDIT_RUN to a completed managed experiment. No training or test-stage rollout.
"""
import os, json, csv
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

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
    return json.loads(path.read_text(encoding="utf-8"))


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
    from SAC_workspace.src.training.experiment_protocol import audit_block_history
    enabled = read(ROOT / "uncertainty_spec.json")["enabled"]
    assert e.weather_uncertainty_enabled.eq(enabled).all()
    if split.get("training_blocks"):
        with (RUN / "episodes.csv").open(newline="", encoding="utf-8") as stream:
            audit_block_history(split, SEED, csv.DictReader(stream), 195,
                                expected_epochs=read(ROOT / "experiment.json")["epochs"],
                                weather_enabled=enabled)
    algo = read(RUN / "config.json")["algo"]
    if algo.get("training_backend") == "geometry10_sb3_native_multirate_v1":
        expected = (e.env_steps - algo["start_steps"]).clip(lower=0) * algo["updates_per_step"]
        np.testing.assert_array_equal(e.updates, expected)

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
        np.testing.assert_array_equal(g.step, np.arange(1, 196))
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

def test_summary_reference(daily):
    summary = read(EVAL / "summary.json")
    enabled = read(ROOT / "uncertainty_spec.json")["enabled"]
    p = daily.pivot(index=["scenario_id", "draw"], columns="method", values="net_kwh")
    assert not p.isna().any().any()
    series = {m: p[m] for m in METHODS}
    series.update({"sac_minus_"+m: p.sac - p[m] for m in METHODS - {"sac"}})
    for name, values in series.items():
        stats = summary["methods" if name in METHODS else "paired_net_energy_differences"][name]
        table = values.unstack()
        x = table.to_numpy()
        if enabled:
            assert x.shape[1] >= 2
            for key, value in independent_stats(x).items():
                close(value, stats[key])
            continue
        assert list(table.columns) == [0] and stats["draws_per_day"] == 1
        assert stats["n_historical_days"] == len(x)
        close(x.mean(), stats["mean_net_kwh"])
        close(x.var(), stats["between_day_variance_kwh2"])
        close(x.std(), stats["total_descriptive_sd_kwh"])
        if len(x) > 1:
            close(x.std(ddof=1), stats["between_day_sample_sd_kwh"])
        else:
            assert stats["between_day_sample_sd_kwh"] is None
        for key in ("within_day_uncertainty_variance_kwh2", "within_day_unbiased_variance_kwh2",
                    "mc_se_mean_fixed_days_kwh"):
            assert stats[key] is None
        assert set(stats["each_day"]) == set(table.index)
        for sid, value in table[0].items():
            day = stats["each_day"][sid]
            close(value, day["mean"])
            assert day["sd_descriptive"] is None and day["mc_se_mean"] is None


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

def test_full_observation_causality_and_reset(split, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from SAC_workspace.src.environment.environment import SACEnvironment
    from SB3_workspace.features import TemporalEvaluationEnv
    from mbpo.audit_support import sha_file
    cfg = read(RUN / "config.json")
    algo = cfg["algo"]
    if not algo.get("policy_encoder"):
        pytest.skip("No temporal policy in this experiment")
    if cfg["eval_env"]["weather_uncertainty"]["enabled"]:
        pytest.skip("Controlled prefix check requires historical weather")
    manifest = Path("data/pv_weather/nsrdb/newyork_multiyear_manifest.json").resolve()
    for year, digest in read(RUN / "resolved_mdp.json")["nsrdb_year_file_sha256"].items():
        assert sha_file(manifest.parent / f"newyork_{year}_5min.csv") == digest
    # The archived catalogue contains the training machine's absolute data directory.
    assert sha_file(manifest) == split["manifest_sha256"]
    catalogue = read(manifest)
    catalogue["data_dir"] = str(manifest.parent)
    local = tmp_path / manifest.name
    local.write_text(json.dumps(catalogue), encoding="utf-8")
    physical = SACEnvironment(dict(cfg["eval_env"], scenario_manifest=str(local)))
    policy = SimpleNamespace(observation_mode=algo["policy_observation_mode"],
                             policy_encoder=algo["policy_encoder"])
    env = TemporalEvaluationEnv(physical, policy.observation_mode, policy.policy_encoder)
    sid = split["validation_ids"][0]

    def prefix():
        obs = env.reset(scenario_id=sid, realization_id=0)
        stack = env.observation_for(policy, obs)
        np.testing.assert_array_equal(stack, np.repeat(stack[:1], len(stack), axis=0))
        result = [stack]
        for _ in range(3):
            obs, _, _, _ = env.step(np.zeros(2, dtype=np.float32))
            result.append(env.observation_for(policy, obs))
            np.testing.assert_array_equal(result[-2][1:], result[-1][:-1])
        return np.stack(result)

    original = physical.env._build_weather_profile
    def changed(times):
        frame = original(times).copy(deep=True)
        frame.loc[frame.index[3:], ["ghi", "dhi"]] += 25.0
        return frame

    try:
        control = prefix()
        monkeypatch.setattr(physical.env, "_build_weather_profile", changed)
        altered = prefix()
        np.testing.assert_array_equal(control[:3], altered[:3])
        assert not np.array_equal(control[3], altered[3])
    finally:
        physical.close()


def test_nominal_checkpoint_provenance(split):
    from PV_experiments.scientific_checks import verify_completed_run
    from PV_experiments.standalone_sac import validate_tables
    from mbpo.audit_release import require_evaluation_seal
    meta = read(RUN / "run_metadata.json")
    verify_completed_run(RUN, meta)
    identity = read(EVAL / "manager_provenance.json")["identity"]
    assert identity["seed"] == SEED == meta["seed"]
    assert identity["checkpoint_sha256"] == meta["final_checkpoint_sha256"]
    assert identity["training_identity_sha256"] == meta["training_identity_sha256"]
    assert identity["protocol_sha256"] == split["protocol_sha256"] == meta["scenario_protocol_sha256"]
    assert identity["mode"] == "validation"
    require_evaluation_seal(EVAL, identity)
    validate_tables(EVAL, meta, split, "validation", identity["draws_per_day"], RUN)


def test_representation_scope(tmp_path):
    from PV_experiments.representation.standalone_statistics import render_multiseed_evaluation
    seeds = read(require_file(ROOT, "experiment.json"))["seeds"]
    if len(seeds) < 2:
        pytest.skip("Cross-seed report requires multiple seeds")
    folders = [EVAL.parent / f"seed{s}" for s in seeds]
    daily = [pd.read_csv(require_file(f, "daily_by_draw.csv")) for f in folders]
    traces = [pd.read_csv(require_file(f, "trajectories_draw0.csv")) for f in folders]
    render_multiseed_evaluation(daily, traces, seeds, "validation", tmp_path)
    manifest = read(tmp_path / "figure_manifest.json")
    assert len(manifest) == 3
    for entry in manifest:
        for ext in (".pdf", ".png"):
            require_file(tmp_path, entry["figure"] + ext)
    summary = pd.read_csv(tmp_path / "multi_seed_summary.csv")
    if daily[0].draw.nunique() == 1:
        assert "unavailable" in manifest[2]["estimand"]
        assert "within_day_rms_weather_sd_kwh" not in set(summary.metric)
    rows = summary[summary.metric == "mean_net_kwh"].set_index("method")
    assert rows.loc["astronomical", "n_training_seeds"] == 0
    assert pd.isna(rows.loc["astronomical", "sample_sd_across_training_seeds"])
    nets = [d.pivot(index=["scenario_id","draw"], columns="method", values="net_kwh") for d in daily]
    gains = [(p.sac - p.astronomical).mean() for p in nets]
    pair = rows.loc["sac_minus_astronomical"]
    close(pair.mean_across_training_seeds, np.mean(gains))
    close(pair.sample_sd_across_training_seeds, np.std(gains, ddof=1))
    # A mismatch on the last method must not be hidden by selecting the first.
    for field, value in (("initial_tilt_deg", -1), ("weather_sha256", "0"*64)):
        broken = daily[0].copy()
        broken.loc[broken.index[-1], field] = value
        with pytest.raises(ValueError, match="Unmatched weather or initial pose"):
            render_multiseed_evaluation([broken, *daily[1:]], traces, seeds, "validation", tmp_path)


def test_decision_sun_and_executed_motion(trace, daily):
    from pvlib.location import Location
    cfg = read(RUN / "config.json")["eval_env"]
    site = Location(cfg["latitude"], cfg["longitude"], tz="UTC", altitude=cfg["altitude"])
    ordered = trace.sort_values(["scenario_id", "method", "step"])
    stamps = pd.DatetimeIndex(pd.to_datetime(ordered.timestamp_utc, utc=True))
    sun = site.get_solarposition(stamps)
    close(ordered.solar_zenith_deg, sun.zenith)
    close(ordered.solar_azimuth_deg, sun.azimuth)
    decision = site.get_solarposition(stamps - pd.Timedelta(minutes=5))
    astro = ordered.method.eq("astronomical").to_numpy()
    keys = ["scenario_id", "method"]
    start = daily[daily.draw == 0].set_index(keys).reindex(pd.MultiIndex.from_frame(ordered[keys]))
    for axis, target, scale, low, high in [
            ("tilt", decision.zenith, 5, 0, 90), ("azimuth", decision.azimuth, 10, 45, 315)]:
        angle = axis + "_deg"
        before = ordered.groupby(keys)[angle].shift().to_numpy()
        initial = ordered.step.eq(1).to_numpy()
        before[initial] = start["initial_" + angle].to_numpy()[initial]
        move = ordered["delta_" + angle].to_numpy()
        close(before + move, ordered[angle])
        cmd = ordered["action_" + axis].to_numpy()
        assert np.isfinite(cmd).all() and (abs(cmd) <= 1).all()
        close(np.clip(before + scale * cmd, low, high), ordered[angle])
        expected = np.where(decision.zenith < 90, np.clip(target, low, high) - before, 0)
        close(move[astro], np.clip(expected[astro], -scale, scale))
