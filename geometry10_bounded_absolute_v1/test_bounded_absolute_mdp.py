"""Regression tests for the new joint-position MDP, no NSRDB weather required."""
import numpy as np
import pytest
from mbpo.geometry10 import (
    ACTION_SEMANTICS, AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG,
    target_orientation_from_action, action_for_target_orientation, hold_action,
    validate_target_actuation, validate_daylight_azimuth,
    decode_panel_azimuth, pose_transition, build,
)
from mbpo.env.interval_physics import pose_at_time, recorded_midpoint_poses
from mbpo.env.simulation_clock import CLOCK


def test_domain_inverse_and_repeat_action():
    rng=np.random.default_rng(20261201)
    x=rng.uniform(-1,1,(4096,2)).astype(np.float32)
    x[:4]=[[-1,-1],[-1,1],[1,-1],[1,1]]
    b=rng.uniform(0,90,len(x)); g=rng.uniform(45,315,len(x))
    tb,tg,db,dg=target_orientation_from_action(b,g,x)
    np.testing.assert_array_equal(tb,45*(x[:,0].astype(float)+1))
    np.testing.assert_array_equal(tg,180+135*x[:,1].astype(float))
    np.testing.assert_allclose(action_for_target_orientation(b,g,tb,tg),x,rtol=0,atol=1e-14)
    np.testing.assert_allclose(db,tb-b,rtol=0,atol=1e-12)
    np.testing.assert_allclose(dg,tg-g,rtol=0,atol=1e-12)
    for _ in range(195):
        tb,tg,db,dg=target_orientation_from_action(tb,tg,x)
        assert not db.any() and not dg.any()
    for b,g in ((30.,180.),(0.,45.),(90.,315.),(42.123456,287.123456)):
        np.testing.assert_array_equal(target_orientation_from_action(b,g,hold_action(b,g)),[b,g,0.,0.])
    assert ACTION_SEMANTICS=='geometry10_bounded_absolute_tilt_0_90_azimuth_45_315_v1'
    for bad in ([1.00001,0],[0,-1.00001],[np.nan,0]):
        with pytest.raises(ValueError):target_orientation_from_action(30,180,bad)
    with pytest.raises(ValueError):target_orientation_from_action(30,359,[0,0])
    with pytest.raises(ValueError):action_for_target_orientation(30,180,30,0)


def test_mechanical_path_and_full_range_duration():
    assert validate_target_actuation('geometry',1.,30.,1.5,2.,CLOCK.control_dt_h)==195.
    start=np.array([[0.,45.],[90.,315.]])
    action=np.array([[1.,1.],[-1.,-1.]])
    b,g,db,dg=target_orientation_from_action(start[:,0],start[:,1],action)
    np.testing.assert_array_equal(dg,[270.,-270.])
    t=(np.arange(CLOCK.substeps)+.5)*CLOCK.integration_dt_s
    x,y=recorded_midpoint_poses(b,g,db,dg,1.5,2.)
    for i in range(2):
        beta,az=pose_at_time(*start[i],db[i],dg[i],t,1.5,2.)
        np.testing.assert_allclose(x[i],beta,atol=1e-12,rtol=0)
        np.testing.assert_allclose(y[i],az,atol=1e-12,rtol=0)
    assert y.min()>=45 and y.max()<=315
    assert (np.diff(y[0])>=0).all() and (np.diff(y[1])<=0).all()
    assert y[0,-1]==315 and y[1,-1]==45
    # The circular shortcut through north is physically prohibited.
    with pytest.raises(ValueError):pose_at_time(30,315,0,90,t,1.5,2.)
    with pytest.raises(ValueError):recorded_midpoint_poses(30,45,0,90,1.5,2.)
    with pytest.raises(ValueError):validate_target_actuation('geometry',1.,30.,1.5,1.,CLOCK.control_dt_h)


def test_real_fake_geometry_parity_at_edges():
    rng=np.random.default_rng(17)
    n=4096
    b=rng.uniform(0,90,n);g=rng.uniform(45,315,n)
    b[:4]=[0,90,0,90];g[:4]=[45,315,315,45]
    remaining=rng.integers(1,CLOCK.horizon+1,n)
    a=rng.uniform(-1,1,(n,2)).astype(np.float32)
    a[:4]=[[1,1],[-1,-1],[1,-1],[-1,1]]
    states=np.stack([build(120.,40.,20.,x,y,60.,100.,r/CLOCK.horizon) for x,y,r in zip(b,g,remaining)])
    tb,tg,db,dg=target_orientation_from_action(b,g,a)
    bn,gn,tau,dtn,dgn,done=pose_transition(states,a,CLOCK.horizon)
    np.testing.assert_allclose(bn*90,tb,rtol=0,atol=1e-10)
    np.testing.assert_allclose(decode_panel_azimuth(gn),tg,rtol=0,atol=1e-10)
    np.testing.assert_allclose(dtn,db,rtol=0,atol=5e-6)
    np.testing.assert_allclose(dgn,dg,rtol=0,atol=5e-6)
    np.testing.assert_array_equal(done,remaining==1)
    np.testing.assert_allclose(tau,(remaining-1)/CLOCK.horizon)
    # Real motor energy and decoded-observation synthetic motor energy agree
    # up to representation roundoff, not an arbitrary learned reward term.
    c=30*(np.abs(db)/1.5+np.abs(dg)/2)/3.6e6
    ch=30*(np.abs(dtn)/1.5+np.abs(dgn)/2)/3.6e6
    np.testing.assert_allclose(c,ch,atol=1e-10,rtol=0)


def test_bounded_telemetry_never_unwraps():
    from PV_experiments.representation.motion_diagnostics import bounded_azimuth_path
    path=np.array([45.,315.,180.,45.]);travel=np.diff(np.r_[180.,path])
    np.testing.assert_array_equal(bounded_azimuth_path(path,travel,180.),path)
    with pytest.raises(ValueError):bounded_azimuth_path(path,travel+360,180.)
    with pytest.raises(ValueError):bounded_azimuth_path(path+360,travel,180.)


def test_daylight_contract_is_not_an_action_filter():
    validate_daylight_azimuth([60,91,89],[180,0,58])
    with pytest.raises(ValueError):validate_daylight_azimuth([60],[350])
    # Every mechanically feasible target remains admissible; the true front
    # surface power model, rather than a hard-coded policy, determines reward.
    assert target_orientation_from_action(30,180,[1,-1])[1]==45


def test_pvlib_site_daylight_coverage_and_monofacial_beam():
    # Requires the project's existing pvlib dependency. No train/test weather
    # is accessed: deterministic ephemeris alone verifies the chosen sector.
    import pandas as pd
    import pvlib
    loc=pvlib.location.Location(40.72,-74.01,tz='UTC')
    ts=pd.date_range('2024-01-01','2025-01-01',freq='5min',tz='UTC',inclusive='left')
    sp=loc.get_solarposition(ts)
    validate_daylight_azimuth(sp.zenith,sp.azimuth)
    day=sp.loc[sp.zenith<90,'azimuth']
    assert day.size>0 and day.min()>AZIMUTH_MIN_DEG and day.max()<AZIMUTH_MAX_DEG
    # Correct azimuth convention, no direct-beam energy on the reverse side.
    # 90-degree tilt and sunrise-side sun have genuinely opposite normals.
    front=pvlib.irradiance.get_total_irradiance(90,90,80,90,800,250,100,albedo=.2,model='isotropic')
    rear=pvlib.irradiance.get_total_irradiance(90,270,80,90,800,250,100,albedo=.2,model='isotropic')
    assert front['poa_direct']==pytest.approx(800*np.sin(np.deg2rad(80)))
    assert rear['poa_direct']==0.
    assert front['poa_global']>rear['poa_global']>=0


def test_actual_counterfactual_catalog_and_astronomical_command():
    import importlib
    from types import SimpleNamespace
    from mbpo.env.baseline_contract import astronomical_action
    from PV_experiments.scientific_checks import ACTIONS
    from pvlib.irradiance import aoi_projection
    module=importlib.import_module('MBPO_workspace.workflows.06_model_validation')
    state=build(300,100,60,37.,251.,55.,247.,1.)
    probes=dict(module._counterfactual_actions(np.array([.1,.2],np.float32),state))
    assert tuple(probes)==ACTIONS
    for a in probes.values():assert np.shape(a)==(2,) and np.all(np.abs(a)<=1)
    hold=probes['hold'];b,g,db,dg=target_orientation_from_action(37.,251.,hold)
    np.testing.assert_allclose([b,g,db,dg],[37.,251.,0.,0.],atol=1e-5,rtol=0)
    for name in ('tilt_positive','tilt_negative'):
        assert probes[name][1]==hold[1]
    for name in ('azimuth_positive','azimuth_negative','azimuth_upper_bound','azimuth_lower_bound'):
        assert probes[name][0]==hold[0]
    assert probes['azimuth_upper_bound'][1]==1 and probes['azimuth_lower_bound'][1]==-1
    # Same controller for periodic and Monte Carlo evaluation; true pvlib
    # alignment, fixed mechanical path and exact darkness hold.
    for zen,az in ((89.,60.),(40.,180.),(89.,300.),(110.,15.)):
        env=SimpleNamespace(tilt=37.,azimuth=251.,current_time=None,
                            _solar_position=lambda _:SimpleNamespace(zenith=zen,azimuth=az))
        a=astronomical_action(env)
        t,g,dt,dg=target_orientation_from_action(env.tilt,env.azimuth,a)
        if zen>=90:np.testing.assert_array_equal([t,g,dt,dg],[37.,251.,0.,0.])
        else:
            np.testing.assert_allclose([t,g],[zen,az],atol=1e-10)
            assert aoi_projection(t,g,zen,az)==pytest.approx(1.,abs=1e-12)
