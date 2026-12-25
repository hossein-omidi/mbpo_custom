"""Run against the actual installed project and pinned SB3/PVLib dependencies."""
import numpy as np
import pytest
from mbpo.geometry10 import build,target_orientation_from_action,hold_action,POWER_NORM
from mbpo.env.interval_physics import pose_at_time,integrate_power,recorded_midpoint_poses
from mbpo.env.simulation_clock import CLOCK
from mbpo.env.pv_power_backend import compute_pv_power,compute_pv_power_batch
from mbpo.env.pvlib_physics import actuator_movement_cost_kwh
from MBPO_workspace.src.dynamics import DynamicsEnsemble,StructuredFakeEnv


def test_bounded_full_slew_actual_geometry_and_pvlib_path_energy():
    # The longest mechanical move must pass through south, not wrap north.
    start=(0.,45.)
    # Explicit full-range scales exercise the physical integration stress case.
    scales=dict(max_delta_tilt_deg=90., max_delta_azimuth_deg=270.)
    p=target_orientation_from_action(*start,[1.,1.],**scales)
    m=target_orientation_from_action(p[0],p[1],[-1.,-1.],**scales)
    np.testing.assert_allclose(p,[90.,315.,90.,270.])
    np.testing.assert_allclose(m,[0.,45.,-90.,-270.])
    assert actuator_movement_cost_kwh(*p[2:])==pytest.approx(30*195/3.6e6)
    assert actuator_movement_cost_kwh(*p[2:])==actuator_movement_cost_kwh(*m[2:])
    t=(np.arange(CLOCK.substeps)+.5)*CLOCK.integration_dt_s
    bp,gp=pose_at_time(*start,*p[2:],t,1.5,2.)
    bm,gm=pose_at_time(p[0],p[1],*m[2:],t,1.5,2.)
    assert (np.diff(gp)>=0).all() and (np.diff(gm)<=0).all()
    assert gp.min()>=45 and gp.max()<=315 and gm.min()>=45 and gm.max()<=315
    rb,rg=recorded_midpoint_poses([p[0],m[0]],[p[1],m[1]],[p[2],m[2]],[270,-270],1.5,2.)
    np.testing.assert_allclose(rg,[gp,gm],atol=1e-10)
    np.testing.assert_allclose(rb,[bp,bm],atol=1e-10)
    kw=dict(area=1.,efficiency=.18,power_model='pvwatts_sapm',temp_air_c=20.,wind_speed_ms=2.,wind_reference_height_m=2.,gamma_pdc=-.004,sapm_mount='open_rack_glass_polymer',wind_powerlaw_exponent=.14,surface_albedo=.2)
    pp,*_=compute_pv_power_batch(bp,gp,60.,90.,800.,500.,100.,**kw)
    pm,*_=compute_pv_power_batch(bm,gm,60.,90.,800.,500.,100.,**kw)
    # Check integrated path energy against independent scalar pvlib backend.
    for betas, azimuths, powers in ((bp,gp,pp),(bm,gm,pm)):
        scalar=[compute_pv_power(b,g,60.,90.,800.,500.,100.,**kw).power_w for b,g in zip(betas,azimuths)]
        np.testing.assert_allclose(powers,scalar,atol=1e-9,rtol=0)
        assert integrate_power(powers,CLOCK.integration_dt_s)==pytest.approx(sum(scalar)*CLOCK.integration_dt_s/3.6e6)


def test_default_relative_action_and_end_stop_contract():
    np.testing.assert_allclose(target_orientation_from_action(0.,45.,[1.,1.]),
                               [5.,55.,5.,10.])
    np.testing.assert_allclose(target_orientation_from_action(5.,55.,[-1.,-1.]),
                               [0.,45.,-5.,-10.])
    np.testing.assert_allclose(target_orientation_from_action(88.,310.,[1.,1.]),
                               [90.,315.,2.,5.])
    np.testing.assert_allclose(target_orientation_from_action(90.,315.,[1.,1.]),
                               [90.,315.,0.,0.])
    np.testing.assert_allclose(target_orientation_from_action(0.,45.,[-1.,-1.]),
                               [0.,45.,0.,0.])
    assert actuator_movement_cost_kwh(5.,10.) == pytest.approx(
        30.*(5./1.5+10./2.)/3.6e6)


@pytest.mark.parametrize('model',['legacy','pvwatts_sapm'])
def test_vector_scalar_parity(model):
    b=np.array([0,30,90,60,30,0.]);g=np.array([0,180,359,90,270,180.]);z=np.array([20,60,89,90,95,120.]);sun=np.array([100,180,90,270,270,180.]);dn=np.array([900,600,100,0,0,0.]);dh=np.array([100,80,40,20,10,0.]);gh=dh+dn*np.maximum(np.cos(np.deg2rad(z)),0.)
    air=np.array([30,20,0,-10,5,0.]);wind=np.array([1,0,2,3,5,0.]);rho=np.array([.1,.2,.3,.4,.5,.2]);kw=dict(area=1.,efficiency=.18,power_model=model,wind_reference_height_m=2.,gamma_pdc=-.004,sapm_mount='open_rack_glass_polymer',wind_powerlaw_exponent=.14)
    power,poa,cell=compute_pv_power_batch(b,g,z,sun,dn,gh,dh,temp_air_c=air,wind_speed_ms=wind,surface_albedo=rho,**kw)
    for i in range(len(b)):
        s=compute_pv_power(b[i],g[i],z[i],sun[i],dn[i],gh[i],dh[i],temp_air_c=air[i],wind_speed_ms=wind[i],surface_albedo=rho[i],**kw)
        assert power[i]==pytest.approx(s.power_w,abs=1e-9);assert poa[i]==pytest.approx(s.poa_global_wm2,abs=1e-9)
        if model!='legacy':assert cell[i]==pytest.approx(s.cell_temperature_c,abs=1e-9)


class Ref:
    horizon=195;num_action_steps=195;periods=196
    movement_penalty=1.;movement_cost_mode='geometry';actuator_power_w=30.
    slew_rate_tilt_deg_s=1.5;slew_rate_azimuth_deg_s=2.;interval_hours=1/12
    def __init__(self):self.unwrapped=self


class Ephemeris:
    def next(self,states,scenario_ids):return states[:,6:9].copy()


class ExactOutcome:
    gjs_quantile=None
    def predict_outcome(self,states,actions,**kw):
        n=len(states);d=np.zeros((n,4),np.float32);d[:,2]=.02;d[:,3]=self.means
        return d,np.zeros(n,np.float32)


def test_fake_reward_depends_on_interval_not_endpoint_and_rejects_bad_support():
    e=ExactOutcome();e.means=[.03,.05,1.1];f=StructuredFakeEnv(e,Ref());f.solar_context=Ephemeris()
    s=np.repeat(build(100.,40.,20.,30.,180.,70.,100.,1.)[None],3,axis=0);a=np.repeat(hold_action(30.,180.)[None],3,axis=0)
    n,r,d,u,mask=f.step(s,a,scenario_ids=['a']*3,project_to_bounds=False)
    assert mask.tolist()==[True,True,False]
    np.testing.assert_allclose(n[:2,2],[.03,.03],atol=1e-7)
    np.testing.assert_allclose(r[:2],np.array([.03,.05])*POWER_NORM*CLOCK.kwh_per_w,atol=1e-8)
    assert np.isnan(r[2]) and np.isnan(n[2]).all()


def test_model_supervised_label_not_endpoint_and_schema():
    from types import SimpleNamespace
    s=build(100.,40.,20.,30.,180.,70.,100.,1.)[None];n=s.copy();n[:,2]=.04;n[:,-1]=194/195
    replay=SimpleNamespace(states=s,actions=hold_action(30.,180.)[None],next_states=n,interval_mean_power_norm=np.array([.07]))
    xw,yw,xp,yp=DynamicsEnsemble.make_xy(replay,np.array([0]))
    assert yp.shape==(1,2);np.testing.assert_allclose(yp,[ [.03,.07] ],atol=1e-7)
    m=DynamicsEnsemble(num_models=3,num_elites=2,hidden_dim=8,seed=8,device='cpu')
    assert m.power_ymean.shape==(2,)
    ck=m.state_dict();assert ck['schema']==7;ck['schema']=6
    with pytest.raises(ValueError):m.load_state_dict(ck)
