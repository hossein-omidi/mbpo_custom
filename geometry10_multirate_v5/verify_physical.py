#!/usr/bin/env python3
"""Local acceptance: native 195-step parity, motor/reward units and quadrature convergence."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='.')
    p.add_argument('--days',type=int,choices=(1,2,3,4),default=4)
    p.add_argument('--daily-atol-kwh',type=float,default=.001,help='Maximum daily integrated-energy difference versus 5 s; provisional tolerance')
    p.add_argument('--step-atol-kwh',type=float,default=.0001,help='Maximum absolute one-step quadrature error versus 5 s')
    p.add_argument('--uncertainty-spec',default='PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json')
    a=p.parse_args();root=Path(a.root).resolve();sys.path.insert(0,str(root))
    from SB3_workspace.env import PVEnv,validate_reference_grid
    from SAC_workspace.src.config.config import load_config
    from SAC_workspace.src.environment.environment import SACEnvironment
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
    from mbpo.env.simulation_clock import Clock,HORIZON,CONTROL_SECONDS
    from mbpo.env.interval_physics import build_grid,integrate,pose_at,midpoint_seconds,power_nodes,oracle_interval,motor_energy_kwh
    from mbpo.env.pv_power_backend import compute_pv_power
    from mbpo.geometry10 import POWER_NORM
    cfg=load_config(require_data=True,weather_uncertainty=json.loads((root/a.uncertainty_spec).read_text()))
    protocol=build_scenario_protocol(cfg.manifest,cfg.protocol)
    ids=sorted(protocol['train_ids'])
    groups=[[sid for sid in ids if (int(sid[5:7])%12)//3==j] for j in range(4)]
    chosen=[g[len(g)//2] for g in groups if g][:a.days]
    if len(chosen)!=a.days:raise ValueError('Not enough distinct seasonal training scenarios')
    direct=SACEnvironment(cfg.train_env); wrapped=SACEnvironment(cfg.train_env)
    failed=[]
    try:
        validate_reference_grid(direct);validate_reference_grid(wrapped)
        for sid in chosen:
            direct.seed(741);s=direct.reset(scenario_id=sid,realization_id=0)
            adapter=PVEnv(wrapped);t,_=adapter.reset(seed=741,options={'scenario_id':sid,'realization_id':0})
            np.testing.assert_array_equal(s,t)
            env=direct.env
            clock=Clock(); fine=build_grid(env,Clock(integration_seconds=5)); mid=build_grid(env,Clock(integration_seconds=10))
            rng=np.random.default_rng(744); raw=0.; integrated=[]; ref=[]; ref10=[]
            for i in range(HORIZON):
                # Same sequence at every resolution; includes hold commands and large movements.
                a_cmd=rng.uniform(-1,1,2).astype(np.float32)
                if i%7==0:
                    a_cmd=np.array([2*float(s[3])-1,0.],dtype=np.float32)
                s,r,d,info=direct.step(a_cmd);t,q,term,trunc,other=adapter.step(a_cmd)
                np.testing.assert_array_equal(s,t);np.testing.assert_allclose(r,q,rtol=0,atol=1e-12)
                assert bool(d)==bool(term)==(i+1==HORIZON) and not trunc
                for k in ('energy_kwh','movement_cost','boundary_power_w','interval_mean_power_w','movement_seconds'):
                    np.testing.assert_allclose(info[k],other[k],rtol=0,atol=1e-12)
                np.testing.assert_allclose(s[2]*POWER_NORM,info['boundary_power_w'],rtol=0,atol=2e-4)
                np.testing.assert_allclose(info['energy_kwh'],info['interval_mean_power_w']*CONTROL_SECONDS/3.6e6,rtol=0,atol=1e-10)
                np.testing.assert_allclose(r,info['energy_kwh']-info['movement_cost'],rtol=0,atol=1e-10)
                # Endpoint displacement and realized travel are authoritative.
                b0,g0=info['initial_tilt_deg'],info['initial_azimuth_deg']
                db, dg=info['delta_tilt_deg'],info['delta_azimuth_deg']
                rates=(env.slew_rate_tilt_deg_s,env.slew_rate_azimuth_deg_s)
                b,g=pose_at(b0,g0,db,dg,*rates,[CONTROL_SECONDS]);np.testing.assert_allclose(b[0],info['tilt'],atol=1e-7)
                np.testing.assert_allclose((g[0]-info['azimuth']+180)%360-180,0,atol=1e-7)
                cost=motor_energy_kwh(db,dg,*rates,env.actuator_power_w,env.movement_penalty)
                np.testing.assert_allclose(cost,info['movement_cost'],atol=1e-10)
                _,e5,_=integrate(env,fine,i,b0,g0,db,dg);_,e10,_=integrate(env,mid,i,b0,g0,db,dg)
                integrated.append(info['energy_kwh']);ref.append(e5);ref10.append(e10);raw+=r
                if i%32==0:
                    nodes=np.asarray(info['interval_weather_nodes']);b,g=pose_at(b0,g0,db,dg,*rates,midpoint_seconds(clock))
                    vec,_=power_nodes(env,b,g,nodes)
                    for j in (0,len(nodes)-1):
                        z,az,dn,gh,dh,air,wind,rho=nodes[j]
                        scalar=compute_pv_power(b[j],g[j],z,az,dn,gh,dh,area=env.area,efficiency=env.efficiency,
                           power_model=env.power_model,temp_air_c=air,wind_speed_ms=wind,
                           wind_reference_height_m=env.wind_reference_height_m,gamma_pdc=env.gamma_pdc,
                           sapm_mount=env.sapm_mount,wind_powerlaw_exponent=env.wind_powerlaw_exponent,surface_albedo=rho)
                        np.testing.assert_allclose(vec[j],scalar.power_w,rtol=1e-8,atol=1e-7)
                    oracle=oracle_interval(env,nodes,CONTROL_SECONDS)
                    assert oracle[1]+1e-9>=info['energy_kwh']
            x=np.asarray(integrated);y=np.asarray(ref);z=np.asarray(ref10)
            daily=abs(x.sum()-y.sum());worst=np.abs(x-y).max();fine_diff=abs(z.sum()-y.sum())
            print(f'PASS direct/Gymnasium parity {sid}: {HORIZON} transitions, net {raw:.10f} kWh')
            print(f'  quadrature {clock.step_seconds:g}s vs 5s: daily difference {daily:.9g} kWh; maximum step difference {worst:.9g} kWh; 10s vs 5s daily {fine_diff:.9g} kWh')
            if daily>a.daily_atol_kwh or worst>a.step_atol_kwh:failed.append(sid)
    finally:direct.close();wrapped.close()
    if failed:raise SystemExit(f'Convergence thresholds exceeded on {failed}. Use a finer integration resolution in a fresh V5 checkout; do not start production.')
    print('PASS: physical parity, scalar/vector pvlib, sampled oracle, clock/reward identities and provisional convergence thresholds.')

if __name__=='__main__':main()
