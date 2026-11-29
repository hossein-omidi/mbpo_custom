"""Run actual payload mathematics without Gymnasium/PVLib dependencies."""
from pathlib import Path
import sys, types, importlib, importlib.util
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
# Import payload as an isolated namespace, avoiding existing gym package registration.
package=types.ModuleType('_multirate_payload_math')
package.__path__=[str(ROOT/'payload/mbpo/env')]
sys.modules[package.__name__]=package
clock=importlib.import_module(package.__name__+'.simulation_clock')
physics=importlib.import_module(package.__name__+'.interval_physics')


def test_clock_contract():
    c=clock.CLOCK
    assert (c.horizon,c.periods,c.substeps)==(195,196,10)
    assert c.horizon*c.control_dt_s==58500
    assert c.kwh_per_w==pytest.approx(1/12000)
    for kw in ({'integration_dt_s':7},{'control_dt_s':60},{'episode_duration_s':3600}):
        with pytest.raises(ValueError):clock.SimulationClock(**kw)
    assert clock.SimulationClock(integration_dt_s=15).substeps==20


def test_midpoint_exact_linear_and_constant():
    for h in (60,30,15,10,5,1):
        c=clock.SimulationClock(integration_dt_s=h)
        t=(np.arange(c.substeps)+.5)*h
        assert physics.integrate_power(np.full_like(t,120.),h)==pytest.approx(.01)
        assert physics.integrate_power(20.+t*.4,h)==pytest.approx(80./12000.)
    with pytest.raises(ValueError):physics.integrate_power([1,-1],30)


def test_signed_azimuth_same_endpoint_different_energy():
    u=np.array([0.,15.,45.,90.,150.,300.])
    b,plus=physics.pose_at_time(30,0,0,180,u,1.5,2.)
    _,minus=physics.pose_at_time(30,0,0,-180,u,1.5,2.)
    np.testing.assert_array_equal(b,np.full_like(u,30.))
    assert plus[-1]==minus[-1]==180.
    assert plus[2]==90 and minus[2]==270
    t=(np.arange(10)+.5)*30
    _,p=physics.pose_at_time(30,0,0,180,t,1.5,2.)
    _,m=physics.pose_at_time(30,0,0,-180,t,1.5,2.)
    # Toy directional power law (not a PVLib claim), with same boundary power.
    ep=physics.integrate_power(80+40*np.sin(np.deg2rad(p)),30)
    em=physics.integrate_power(80+40*np.sin(np.deg2rad(m)),30)
    assert ep>em
    assert abs(180)/2==abs(-180)/2
    rb,ra=physics.recorded_midpoint_poses([30,30],[180,180],[0,0],[180,-180],1.5,2.)
    np.testing.assert_allclose(ra,[p,m]);np.testing.assert_allclose(rb,30.)


def test_sequential_maximum_hold_and_wrap():
    t=np.array([0.,30.,60.,105.,150.,300.]);b,g=physics.pose_at_time(0,359,90,180,t,1.5,2.)
    np.testing.assert_allclose(b,[0,45,90,90,90,90])
    np.testing.assert_allclose(g,[359,359,359,89,179,179])
    b,g=physics.pose_at_time(30,359,0,2,[0,1,300],1.5,2.)
    np.testing.assert_allclose(g,[359,1,1]);np.testing.assert_allclose(b,30)
    b,g=physics.pose_at_time(30,20,0,0,t,1.5,2.)
    np.testing.assert_allclose(b,30);np.testing.assert_allclose(g,20)
    with pytest.raises(ValueError):physics.pose_at_time(0,0,90,180,[0],.1,.1)


def test_weather_reconstruction_keeps_native_records():
    b=np.array([[400,310,100,10,2,.2],[600,430,120,14,4,.4],[0,30,30,8,1,.3]],float)
    original=b.copy();z=np.array([60.,60.,100.]);zz=np.array([[60,60],[70,95]])
    f=np.array([.25,.75]);w=physics.reconstruct_weather(b,z,zz,f)
    np.testing.assert_array_equal(b,original)
    assert w.shape==(2,2,6) and w[1,1,0]==0
    assert np.all(w[:,:,1]>=w[:,:,2]) and np.all((w[:,:,5]>=0)&(w[:,:,5]<=1))
    np.testing.assert_allclose(w[0,:,3],[11,13]);np.testing.assert_allclose(w[0,:,5],[.25,.35])
    r=b[:,1]-b[:,2]-b[:,0]*np.maximum(np.cos(np.deg2rad(z)),0.)
    np.testing.assert_allclose(w[0,:,1]-w[0,:,2]-w[0,:,0]*.5,r[0]*(1-f)+r[1]*f)


def test_installer_local_producer_adapts_signed_info():
    spec=importlib.util.spec_from_file_location('installer_test',ROOT/'install.py')
    ins=importlib.util.module_from_spec(spec);spec.loader.exec_module(ins)
    source='''def load_agent(): pass\ndef run_episode(path,info):\n    path['infos'].append({k:info[k] for k in ('energy_kwh',)})\n    path['delta_tilt_deg'].append(1.)\n    path['delta_azimuth_deg'].append(-180.)\n    return path\n'''
    ns={};exec(ins.adapt_local_evaluator(source),ns)
    d={k:[] for k in ('infos','delta_tilt_deg','delta_azimuth_deg')}
    i={'energy_kwh':.01,'delta_tilt_deg':0.,'delta_azimuth_deg':180.,'integration_weather_nodes':[[1.]]}
    ns['run_episode'](d,i)
    assert d['infos']==[i] and d['delta_azimuth_deg']==[180.]
    with pytest.raises(ValueError):ins.adapt_local_evaluator('def run_episode(): pass')
    assert ins.PINS['mbpo/geometry10.py']=='8786639eba69d7ee0ae94ecc80c0c14c6ea3d89b'
    assert all(len(h)==40 for h in ins.PINS.values())
    assert ins.blob(b'')=='e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'
