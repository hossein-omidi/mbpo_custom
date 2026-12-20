"""Small offline integration fixtures: paired raw tables and existing plots."""
import hashlib
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from PV_experiments.standalone_sac import METHODS, validate_tables, render_evaluation
from mbpo.env.simulation_clock import CLOCK


def fixture(out):
    sid='2020-02-14';h=CLOCK.horizon
    meta=dict(seed=0,final_checkpoint_sha256='a',scenario_protocol_sha256='b',policy_observation_mode='thermal6_diffuse')
    split={'validation_ids':[sid]}
    daily=[];trace=[]
    for draw in range(2):
        for n,m in enumerate(METHODS):
            gross=(10+n+draw*(n+1))*CLOCK.kwh_per_w;cost=.0001;net=gross-cost
            daily.append(dict(scenario_id=sid,draw=draw,method=m,weather_sha256=hashlib.sha256(str(draw).encode()).hexdigest(),initial_tilt_deg=30.,initial_azimuth_deg=180.,gross_kwh=h*gross,movement_kwh=h*cost,net_kwh=h*net,tilt_travel_deg=0.,azimuth_travel_deg=0.,diffuse_steps=h,diffuse_tilt_travel_deg=0.,diffuse_azimuth_travel_deg=0.,diffuse_tilt_reversals=0,diffuse_azimuth_reversals=0))
            if draw==0:
                for t in range(1,h+1):
                    stamp=pd.Timestamp(sid+'T08:45:00Z')+pd.Timedelta(seconds=CLOCK.control_dt_s*t)
                    trace.append(dict(scenario_id=sid,draw=draw,method=m,step=t,timestamp_utc=stamp.isoformat(),interval_mean_power_w=10+n,gross_kwh=gross,movement_kwh=cost,net_kwh=net,cumulative_net_kwh=t*net,tilt_deg=30.,azimuth_deg=180.,decision_dni_wm2=5.,decision_dhi_wm2=100.,decision_ghi_wm2=100.,ghi_wm2=100.,delta_tilt_deg=0.,delta_azimuth_deg=0.))
    d=pd.DataFrame(daily);t=pd.DataFrame(trace);means=d.groupby('method').net_kwh.mean()
    # Closed-form two-draw moments. Each controller has its own draw response.
    def moments(mean, difference):
        var = float(difference**2/2)
        return dict(n_historical_days=1, draws_per_day=2, mean_net_kwh=float(mean),
            within_day_unbiased_variance_kwh2=var, between_day_variance_kwh2=0.,
            between_day_untruncated_correction_kwh2=0., within_day_uncertainty_variance_kwh2=var/2,
            total_descriptive_sd_kwh=abs(difference)/2, mc_se_mean_fixed_days_kwh=abs(difference)/2,
            each_day={sid:dict(mean=float(mean),sd_descriptive=var**0.5,mc_se_mean=abs(difference)/2)})
    unit = h*CLOCK.kwh_per_w
    summary=dict(stage='validation',seed=0,checkpoint_sha256='a',protocol_sha256='b',
        policy_observation_mode='thermal6_diffuse',
        methods={m:moments(means[m],(i+1)*unit) for i,m in enumerate(METHODS)},
        paired_net_energy_differences={'sac_minus_'+m:moments(means.sac-means[m],-i*unit)
            for i,m in enumerate(METHODS[1:],1)})
    (out/'summary.json').write_text(json.dumps(summary));d.to_csv(out/'daily_by_draw.csv',index=False);t.to_csv(out/'trajectories_draw0.csv',index=False)
    return meta,split


def test_standalone_table_grid_and_energy_checks(tmp_path):
    meta,split=fixture(tmp_path)
    daily,trace=validate_tables(tmp_path,meta,split,'validation',2)
    assert len(daily)==8 and len(trace)==4*CLOCK.horizon
    trace.loc[0,'decision_ghi_wm2']=150.
    trace.to_csv(tmp_path/'trajectories_draw0.csv',index=False)
    with pytest.raises(ValueError,match='weather/time mismatch|Decision/next-boundary GHI mismatch'):validate_tables(tmp_path,meta,split,'validation',2)


def test_standalone_representation_reuses_sac_plotter(tmp_path):
    meta,split=fixture(tmp_path);daily,trace=validate_tables(tmp_path,meta,split,'validation',2)
    out=tmp_path/'figures';out.mkdir();render_evaluation(daily,trace,out)
    for f in ('gross_energy_comparison.png','net_energy_comparison.png',
              'paired_net_energy_differences.png','matched_trajectory.png',
              'seasonal_net_energy.png','paired_scenario_net_energy_scatter.png',
              'seasonal_paired_net_gain.png','monthly_paired_net_gain.png',
              'diffuse_motion_by_day_draw.csv','trajectory_selection.json',
              'cloud_response_draw0.csv','cloud_response_definition.json'):
        assert (out/f).stat().st_size>0
    assert len(list((out/'representative_days').glob('*.png'))) == 1
    cloud=pd.read_csv(out/'cloud_response_draw0.csv')
    assert set(cloud.regime)=={'diffuse_dominant'} and set(cloud.draw)=={0}
    assert (cloud.n_steps==CLOCK.horizon).all()
    assert np.allclose(cloud.mean_decision_tilt_deg,30.) and np.allclose(cloud.mean_end_tilt_deg,30.)
    assert cloud.net_kwh.sum()==pytest.approx(daily.loc[daily.draw==0,'net_kwh'].sum())

def test_corrupted_paired_se_is_rejected(tmp_path):
    meta,split=fixture(tmp_path)
    path=tmp_path/'summary.json'
    report=json.loads(path.read_text())
    report['paired_net_energy_differences']['sac_minus_astronomical']['mc_se_mean_fixed_days_kwh'] += .01
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='Nested statistic mismatch'):
        validate_tables(tmp_path,meta,split,'validation',2)


def test_invalid_weather_hash_is_rejected_even_if_shared(tmp_path):
    meta,split=fixture(tmp_path)
    path=tmp_path/'daily_by_draw.csv'
    data=pd.read_csv(path)
    data.loc[data.draw==0,'weather_sha256']='invalid'
    data.to_csv(path,index=False)
    with pytest.raises(ValueError,match='weather fingerprint'):
        validate_tables(tmp_path,meta,split,'validation',2)
