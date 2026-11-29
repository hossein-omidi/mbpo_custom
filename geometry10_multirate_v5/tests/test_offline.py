"""Numerical clock/kinematics/installer tests without SB3, gym or pvlib."""
import importlib
import sys
import types
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import pytest

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import install
pkg=types.ModuleType('_multirate_v5_fixture')
pkg.__path__=[str(HERE/'payload/mbpo/env')]
sys.modules[pkg.__name__]=pkg
c=importlib.import_module(pkg.__name__+'.simulation_clock')
p=importlib.import_module(pkg.__name__+'.interval_physics')


def test_clock_resolution_independent_of_control_horizon():
    assert c.HORIZON==195 and c.PERIODS==196 and c.DURATION_SECONDS==58500
    for n in (30,10,5,17):
        clock=c.Clock(integration_seconds=n)
        assert clock.step_seconds<=n
        assert np.isclose(clock.substeps*clock.step_seconds,300)
        assert np.isclose(p.midpoint_seconds(clock).mean(),150)
    with pytest.raises(ValueError):c.Clock(integration_seconds=0)


def test_sequential_motion_and_wrap():
    t=np.array([0,30,60,90,150,300])
    b,g=p.pose_at(0,350,90,180,1.5,2,t)
    np.testing.assert_allclose(b,[0,45,90,90,90,90])
    np.testing.assert_allclose(g,[350,350,350,50,170,170])
    b,g=p.pose_at(45,5,0,-20,1.5,2,[0,5,10,300])
    np.testing.assert_allclose(b,45);np.testing.assert_allclose(g,[5,355,345,345])
    b,g=p.pose_at([30,60],[1,359],[0,0],[0,0],1.5,2,[0,150,300])
    np.testing.assert_array_equal(b,[[30]*3,[60]*3]);np.testing.assert_array_equal(g,[[1]*3,[359]*3])


def test_motor_and_energy_units():
    assert p.motor_energy_kwh(0,0,1.5,2,30)==0
    assert p.motor_energy_kwh(90,180,1.5,2,30)==pytest.approx(.00125)
    assert p.energy_kwh(120,300)==pytest.approx(.01)
    assert p.motor_energy_kwh(90,-180,1.5,2,30)==pytest.approx(.00125)


def test_linear_weather_and_midpoint_quadrature():
    bounds=np.array([[0,100],[300,200],[600,300]],float)
    out=p.linear_midpoints(bounds,c.Clock())
    assert out.shape==(2,10,2)
    np.testing.assert_allclose(out.mean(1),[[150,150],[450,250]])
    np.testing.assert_array_equal(bounds,[[0,100],[300,200],[600,300]])


def test_grid_deterministic_cache_and_no_native_weather_mutation():
    class Location:
        latitude=40.;longitude=-74.;altitude=0.
        calls=0
        def get_solarposition(self,index):
            self.calls+=1
            return pd.DataFrame({'zenith':np.full(len(index),95.),'azimuth':np.full(len(index),180.)},index=index)
    class Env:
        interval_hours=1/12; weather_source='nsrdb_multiyear'
        location=Location()
        def _surface_albedo_at_current_time(self):pass
    e=Env();e.times=pd.date_range('2020-06-21 08:45',periods=3,freq='5min',tz='UTC')
    e.weather_profile=pd.DataFrame({'dni':[20.,40.,60.],'ghi':[30.,40.,50.],'dhi':[30.,40.,50.], 'temperature':[20.,22.,24.],'wind_speed':[1.,2.,3.],'surface_albedo':[.1,.2,.3]},index=e.times)
    old=e.weather_profile.copy(deep=True)
    a=p.build_grid(e);b=p.build_grid(e)
    assert e.location.calls==1 and a.nodes.shape==(2,10,8)
    np.testing.assert_array_equal(a.nodes,b.nodes)
    assert (a.nodes[:,:,2]==0).all()
    np.testing.assert_allclose(a.nodes[:,:,7].mean(1),[.15,.25])
    pd.testing.assert_frame_equal(e.weather_profile,old)
    assert not a.nodes.flags.writeable


def test_reward_integration_different_from_endpoint(monkeypatch):
    e=types.SimpleNamespace(slew_rate_tilt_deg_s=1.5,slew_rate_azimuth_deg_s=2.)
    clock=c.Clock();grid=p.IntervalGrid(clock,np.zeros((1,clock.substeps,8)))
    monkeypatch.setattr(p,'power_nodes',lambda env,b,g,n:(b*2,b*2))
    avg,gross,duration=p.integrate(e,grid,0,0,0,90,0)
    # 60 s ramp from 0 to 180 W, then hold for 240 s.
    assert avg==pytest.approx(162);assert duration==60
    assert gross==pytest.approx(.0135);assert gross!=p.energy_kwh(180,300)
    avg,gross,duration=p.integrate(e,grid,0,45,0,0,0)
    assert avg==90 and duration==0 and gross==pytest.approx(.0075)


def test_guarded_installer_roundtrip(tmp_path,monkeypatch):
    root=tmp_path/'repo';root.mkdir()
    def git(*args):return subprocess.check_output(['git','-C',str(root),*args],stderr=subprocess.STDOUT).decode().strip()
    git('init');git('config','user.email','fixture@example.test');git('config','user.name','fixture')
    path=root/'mbpo'/'fixture.py';path.parent.mkdir();path.write_text('x = 1\n')
    git('add','.');git('commit','-m','base');base=git('rev-parse','HEAD')
    monkeypatch.setattr(install,'BASE',base)
    monkeypatch.setattr(install,'TRANSFORMS',{'mbpo/fixture.py':lambda s:s.replace('1','2')})
    path.write_text('x = 9\n')
    with pytest.raises(ValueError,match='fingerprint mismatch'):install.make_plan(root,base)
    path.write_text('x = 1\n')
    before,after,unchanged=install.make_plan(root,base,10)
    assert path.read_text()=='x = 1\n'
    install.apply(root,before,after,unchanged,10)
    assert path.read_text()=='x = 2\n'
    import json
    receipt=json.loads((root/install.RECEIPT).read_text());install.verify(root,receipt)
    assert receipt['integration_seconds']==10
    assert 'INTEGRATION_SECONDS = 10\n' in (root/'mbpo/env/simulation_clock.py').read_text()
    path.write_text('x = 3\n')
    with pytest.raises(ValueError,match='fingerprint mismatch'):install.verify(root,receipt)
