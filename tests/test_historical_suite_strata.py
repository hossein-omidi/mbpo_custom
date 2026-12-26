import numpy as np
import pandas as pd
import pytest
from PV_experiments.representation.historical_suite import stratified_tables


def fixture():
    days=['2020-01-01','2020-01-02','2020-07-01']
    frames=[]
    for seed in (0,1):
        rows=[]
        for i,day in enumerate(days):
            for m in ('sac','astronomical','fixed','horizontal'):
                gross=1+i+(.2+.1*seed if m=='sac' else 0)
                motor=.05 if m=='sac' else 0
                rows.append(dict(scenario_id=day,draw=0,method=m,weather_sha256=day,
                    initial_tilt_deg=30,initial_azimuth_deg=180,gross_kwh=gross,
                    movement_kwh=motor,net_kwh=gross-motor))
        frames.append(pd.DataFrame(rows))
    weather=pd.DataFrame(dict(scenario_id=days,month=[1,1,7],season=['DJF','DJF','JJA'],diffuse_fraction=[.1,.9,.5]))
    return frames,weather


def test_matched_strata():
    frames,w=fixture(); t,d=stratified_tables(frames,[0,1],w)
    r=t.query("axis=='month' and group=='1' and method=='sac_minus_astronomical' and metric=='net_kwh'").iloc[0]
    assert r.n_days==2 and r.n_training_seeds==2
    assert r.mean_kwh==pytest.approx(.2)
    assert r.sampled_total_kwh==pytest.approx(.4)
    assert r.seed_sd_kwh==pytest.approx(np.sqrt(.005))
    assert r.relative_gain_pct==pytest.approx(100*.2/1.5)
    assert r.win_fraction==1
    np.testing.assert_allclose(d.sac_minus_astronomical_net_kwh,.2)
    assert t[t.method=='fixed'].seed_sd_kwh.isna().all()


def test_single_seed_and_rejection():
    frames,w=fixture();t,_=stratified_tables(frames[:1],[0],w)
    assert t.seed_sd_kwh.isna().all()
    with pytest.raises(ValueError):stratified_tables([frames[0].iloc[:-1]],[0],w)
    with pytest.raises(ValueError):stratified_tables([frames[0].assign(draw=1)],[0],w)
    with pytest.raises(KeyError):stratified_tables(frames[:1],[0],w.iloc[:-1])


def test_calendar_metadata():
    frames,w=fixture()
    with pytest.raises(ValueError):stratified_tables(frames[:1],[0],w.assign(month=2))

def test_render(tmp_path):
    pytest.importorskip("gym")
    from PV_experiments.representation.historical_suite import stratified_report
    frames,w=fixture()
    stratified_report(frames[:1],[0],w,tmp_path)
    assert (tmp_path/'month_relative_gain.png').stat().st_size>0
    assert (tmp_path/'diffuse_fraction_paired_scatter.pdf').stat().st_size>0
    multi=tmp_path/'multi';multi.mkdir();stratified_report(frames,[0,1],w,multi)
    assert (multi/'month_sampled_total.png').stat().st_size>0
    with pytest.raises(ValueError):stratified_tables(frames[:1],[0],w.assign(month=2))


def test_seed_spread_units_and_duplicate_rejection():
    frames,w=fixture();t,_=stratified_tables(frames,[0,1],w)
    r=t.query("axis=='month' and group=='1' and method=='sac_minus_astronomical' and metric=='net_kwh'").iloc[0]
    assert r.sampled_total_seed_sd_kwh==pytest.approx(2*np.sqrt(.005))
    assert r.relative_gain_seed_sd_pct==pytest.approx(100*np.sqrt(.005)/1.5)
    assert r.win_fraction_seed_sd==0
    assert t[t.method=='fixed'].sampled_total_seed_sd_kwh.isna().all()
    with pytest.raises(ValueError):stratified_tables(frames,[0,0],w)
    t,_=stratified_tables(frames[:1],[0],w)
    assert t.sampled_total_seed_sd_kwh.isna().all()
    assert t.relative_gain_seed_sd_pct.isna().all()


def test_learning_recomputation():
    pytest.importorskip('gym')
    from PV_experiments.representation.training import validated_learning_means
    days=['2020-01-01','2020-01-02']
    daily=pd.DataFrame(dict(epoch=[1,1],scenario_id=days,seed=[0,0],algorithm=['sac','sac'],env_steps=[195,195],net_energy_kwh=[1.,2.],gross_energy_kwh=[1.1,2.1],movement_cost_kwh=[.1,.1]))
    frame=pd.DataFrame(dict(epoch=[1],env_steps=[195],n_scenarios=[2],mean_net_energy_kwh=[1.5],mean_gross_energy_kwh=[1.6],mean_movement_cost_kwh=[.1],median_net_energy_kwh=[1.5],sd_net_energy_kwh=[np.sqrt(.5)]))
    np.testing.assert_allclose(validated_learning_means(frame,daily,days,0),[1.5])
    with pytest.raises(ValueError):validated_learning_means(frame.assign(mean_net_energy_kwh=1.6),daily,days,0)
    with pytest.raises(ValueError):validated_learning_means(frame,daily.assign(scenario_id=days[0]),days,0)


def test_invalid_rollout_and_pose():
    frames,w=fixture()
    for bad in (frames[0].assign(draw=.5),frames[0].assign(initial_tilt_deg=np.nan),frames[0].assign(weather_sha256=None)):
        with pytest.raises(ValueError):stratified_tables([bad],[0],w)


@pytest.mark.parametrize("seeds,draws", [(1, 1), (3, 1), (3, 4)])
def test_paired_cumulative_moments_preserve_covariance(seeds, draws):
    from PV_experiments.representation.trajectories import (
        _paired_net_curve, _standalone_curve_stats, STANDALONE_METHODS, FIELDS)
    rng = np.random.default_rng(42)
    shared = rng.normal(size=(seeds, 5, draws, 6))
    # Correlated controllers, steps, and dates. The last two increments cancel.
    gain = rng.normal(size=(seeds, 1, draws, 1)) + rng.normal(size=shared.shape)
    gain[..., -1] = -gain[..., -2]
    daily = []
    for day in range(5):
        raw = np.zeros((seeds, draws, len(STANDALONE_METHODS), 6, len(FIELDS)))
        net = raw[..., FIELDS.index("net_kwh")]
        net[:, :, STANDALONE_METHODS.index("fixed")] = shared[:, day]
        net[:, :, STANDALONE_METHODS.index("sac")] = shared[:, day] + gain[:, day]
        daily.append(_paired_net_curve(raw, "fixed"))
    stats = _standalone_curve_stats(daily, draws)
    paths = gain.cumsum(axis=-1)
    np.testing.assert_allclose(stats["mean"], paths.mean((0, 1, 2)), atol=1e-12)
    np.testing.assert_allclose(stats["sd_total"], paths.std((0, 1, 2)), atol=1e-12)
    if seeds > 1:
        np.testing.assert_allclose(stats["sd_seed_means"], paths.mean((1, 2)).std(0, ddof=1))
    else:
        assert np.isnan(stats["sd_seed_means"]).all()
    variance = stats["var_seed"] + stats["var_day_given_seed"]
    if draws == 1:
        assert np.isnan(stats["var_draw_given_seed_day"]).all()
    else:
        np.testing.assert_allclose(stats["var_draw_given_seed_day"], paths.var(2).mean((0, 1)))
        variance += stats["var_draw_given_seed_day"]
    np.testing.assert_allclose(variance, stats["sd_total"]**2, atol=1e-12)
