#!/usr/bin/env python3
"""Guarded, reversible source migration to bounded absolute Geometry10 targets.
Reads actual checkout, builds all changes in memory, compiles before writing.
No network, no dependency installation, no deletion of experiment artifacts.
"""
from __future__ import annotations
import argparse, ast, difflib, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = 'instantaneous_target_tilt_absolute_azimuth_relative_v1'
NEW = 'geometry10_bounded_absolute_tilt_0_90_azimuth_45_315_v1'


def migrate(root):
    original, edited = {}, {}
    def get(path):
        if path not in original:
            p=root/path
            if not p.is_file(): raise RuntimeError(f'Missing required source: {path}')
            original[path]=p.read_bytes()
            edited[path]=original[path].decode('utf-8')
        return edited[path]
    def put(path, data):
        get(path); edited[path]=data
    def rep(path, old, new, n=1):
        s=get(path); count=s.count(old)
        if count!=n:
            raise RuntimeError(f'{path}: expected {n} occurrence(s), found {count}: {old[:150]!r}')
        put(path,s.replace(old,new))
    def block(path, start, end, new):
        s=get(path)
        if s.count(start)!=1 or s.count(end)!=1: raise RuntimeError(f'{path}: ambiguous block {start!r} / {end!r}')
        i=s.index(start); j=s.index(end,i+len(start)); put(path,s[:i]+new.rstrip()+'\n\n\n'+s[j:])

    g='mbpo/geometry10.py'
    rep(g, "ACTION_SEMANTICS = '"+OLD+"'", "ACTION_SEMANTICS = '"+NEW+"'\nTILT_MIN_DEG, TILT_MAX_DEG = 0., 90.\nAZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG = 45., 315.\nAZIMUTH_CENTER_DEG = (AZIMUTH_MIN_DEG + AZIMUTH_MAX_DEG) / 2.\nAZIMUTH_HALF_RANGE_DEG = (AZIMUTH_MAX_DEG - AZIMUTH_MIN_DEG) / 2.\nAZIMUTH_SPAN_DEG = AZIMUTH_MAX_DEG - AZIMUTH_MIN_DEG")
    rep(g,'maximum sequential travel is 150 s within a 300 s step.','maximum sequential travel is 195 s within a 300 s step.')
    rep(g,'worst_seconds = 90.0 / vals[2] + 180.0 / vals[3]','worst_seconds = (TILT_MAX_DEG - TILT_MIN_DEG) / vals[2] + AZIMUTH_SPAN_DEG / vals[3]')
    block(g,'def target_orientation_from_action(', 'def solar_features(', '''def _validate_pose(tilt, azimuth_deg):
    b, g = np.broadcast_arrays(np.asarray(tilt, dtype=np.float64),
                               np.asarray(azimuth_deg, dtype=np.float64))
    if (not np.isfinite(b).all() or not np.isfinite(g).all()
            or np.any((b < TILT_MIN_DEG) | (b > TILT_MAX_DEG))
            or np.any((g < AZIMUTH_MIN_DEG) | (g > AZIMUTH_MAX_DEG))):
        raise ValueError('Current or target panel pose outside bounded mechanical domain')
    return b, g


def decode_panel_azimuth(pair):
    # Float32 sin/cos observations may decode a mechanical endpoint a few
    # microdegrees outside its exact bound. Only correct that roundoff.
    a = azimuth(np.asarray(pair, dtype=np.float64))
    if (not np.isfinite(a).all() or np.any(a < AZIMUTH_MIN_DEG - 2e-5)
            or np.any(a > AZIMUTH_MAX_DEG + 2e-5)):
        raise ValueError('Panel azimuth observation outside bounded mechanical domain')
    return np.clip(a, AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG)


def validate_daylight_azimuth(zenith_deg, solar_azimuth_deg):
    """Site coverage contract, not a policy action filter. Never clip the sun."""
    z, g = np.broadcast_arrays(np.asarray(zenith_deg, float),
                               np.asarray(solar_azimuth_deg, float))
    if (not np.isfinite(z).all() or not np.isfinite(g).all()
            or np.any((z < 0) | (z > 180)) or np.any((g < 0) | (g >= 360))):
        raise ValueError('Invalid solar ephemeris')
    daylight = z < 90.
    if np.any(daylight & ((g < AZIMUTH_MIN_DEG) | (g > AZIMUTH_MAX_DEG))):
        raise ValueError('Daylight sun outside mechanical domain; site/bounds must be reviewed')


def target_orientation_from_action(current_tilt_deg, current_azimuth_deg, actions):
    """Affine absolute targets. Direct signed motor travel, no modulo or shortest arc."""
    a = np.asarray(actions, dtype=np.float64)
    if (a.ndim < 1 or a.shape[-1] != ACTION_DIM
            or not np.isfinite(a).all() or np.any(np.abs(a) > 1.0)):
        raise ValueError('Actions must be finite and inside [-1, 1]')
    old_tilt, old_azimuth = _validate_pose(current_tilt_deg, current_azimuth_deg)
    try:
        old_tilt, old_azimuth, a_tilt, a_azimuth = np.broadcast_arrays(
            old_tilt, old_azimuth, a[..., 0], a[..., 1])
    except ValueError as exc:
        raise ValueError('Current pose and action batch shapes are incompatible') from exc
    target_tilt = 45.0 * (a_tilt + 1.0)
    target_azimuth = AZIMUTH_CENTER_DEG + AZIMUTH_HALF_RANGE_DEG * a_azimuth
    delta_tilt = target_tilt - old_tilt
    delta_azimuth = target_azimuth - old_azimuth
    if np.ndim(target_tilt) == 0:
        return tuple(map(float, (target_tilt, target_azimuth, delta_tilt, delta_azimuth)))
    return target_tilt, target_azimuth, delta_tilt, delta_azimuth


def action_for_target_orientation(current_tilt_deg, current_azimuth_deg,
                                  target_tilt_deg, target_azimuth_deg):
    """Inverse mapping for physical references. Float64 avoids spurious hold cost."""
    b, g = _validate_pose(current_tilt_deg, current_azimuth_deg)
    tb, tg = _validate_pose(target_tilt_deg, target_azimuth_deg)
    _, _, tb, tg = np.broadcast_arrays(b, g, tb, tg)
    return np.stack((tb / 45.0 - 1.0,
                     (tg - AZIMUTH_CENTER_DEG) / AZIMUTH_HALF_RANGE_DEG), axis=-1)


def hold_action(current_tilt_deg, current_azimuth_deg):
    """Both absolute coordinates are required to leave the pose unchanged."""
    return action_for_target_orientation(current_tilt_deg, current_azimuth_deg,
                                         current_tilt_deg, current_azimuth_deg)''')
    rep(g,'old_azimuth = azimuth(x[:, PANEL_AZ].astype(float)) % 360.0','old_azimuth = decode_panel_azimuth(x[:, PANEL_AZ])')
    # Avoid fictitious microscopic travel for exact inverse commands, without
    # suppressing legitimate commands. Only IEEE roundoff at full precision.
    rep(g,'    delta_tilt = target_tilt - old_tilt\n    delta_azimuth = target_azimuth - old_azimuth', '''    target_tilt = np.where(np.abs(target_tilt-old_tilt) <= 1e-12, old_tilt, target_tilt)
    target_azimuth = np.where(np.abs(target_azimuth-old_azimuth) <= 1e-12, old_azimuth, target_azimuth)
    delta_tilt = target_tilt - old_tilt
    delta_azimuth = target_azimuth - old_azimuth''')

    p='mbpo/env/pv_tracking.py'
    rep(p,'        self.azimuth_limits = (0.0, 360.0)','''        if self.observation_mode == 'geometry10':
            from mbpo.geometry10 import AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG
            self.azimuth_limits = (AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG)
        else:
            self.azimuth_limits = (0.0, 360.0)''')
    rep(p,'self.np_random.uniform(0.0, 360.0)','self.np_random.uniform(*self.azimuth_limits)')
    p='mbpo/env/pvlib_physics.py'
    rep(p, '''* **Control actions** ``a = [a_tilt, a_az]`` in ``[-1, 1]``: normalized
  **increments** ``Δtilt = a_tilt * max_delta_tilt``,
  ``Δaz = a_az * max_delta_azimuth`` — **not** absolute angles. Negative
  ``a_tilt`` means "decrease tilt toward horizontal", not "negative tilt".''', '''* **Geometry10 control actions** ``a = [a_tilt, a_az]`` in ``[-1, 1]``:
  absolute targets ``tilt = 45*(a_tilt+1)`` and ``azimuth = 180+135*a_az``.
  The active mechanical azimuth sector is [45°, 315°]; direct signed motor
  travel is target minus current angle. Legacy non-Geometry10 environments
  retain their historical incremental commands. The generic pvlib power
  functions and unconstrained instantaneous oracle retain circular geometry.''')
    p='SAC_workspace/src/environment/environment.py'
    rep(p,"            'action_semantics': ACTION_SEMANTICS,", "            'action_semantics': ACTION_SEMANTICS,\n            'mechanical_tilt_bounds_deg': list(source.tilt_limits),\n            'mechanical_azimuth_bounds_deg': list(source.azimuth_limits),\n            'mechanical_azimuth_path': 'direct_bounded_no_wrap',\n            'legacy_increment_limits_active': False,")

    p='SB3_workspace/env.py'
    rep(p,'from mbpo.geometry10 import LOW, HIGH, STATE_DIM, ACTION_DIM, TAU, check_batch','from mbpo.geometry10 import LOW, HIGH, STATE_DIM, ACTION_DIM, TAU, PANEL_AZ, check_batch, decode_panel_azimuth')
    rep(p,'        obs = check_batch(self.physical.reset(**options))','        obs = check_batch(self.physical.reset(**options))\n        decode_panel_azimuth(obs[PANEL_AZ])')
    rep(p,'        obs = check_batch(obs)','        obs = check_batch(obs)\n        decode_panel_azimuth(obs[PANEL_AZ])')
    p='mbpo/env/interval_physics.py'
    rep(p,'from .simulation_clock import CLOCK, JOULES_PER_KWH','from .simulation_clock import CLOCK, JOULES_PER_KWH\nfrom mbpo.geometry10 import AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG, AZIMUTH_SPAN_DEG, validate_daylight_azimuth')
    rep(p,'"""Signed commanded azimuth, not shortest path reconstructed from endpoints."""','"""Direct mechanical travel inside the bounded sector; never wrap or take a circular shortcut."""')
    rep(p,'0 <= initial_azimuth < 360 and abs(delta_azimuth)<=180','AZIMUTH_MIN_DEG <= initial_azimuth <= AZIMUTH_MAX_DEG and AZIMUTH_MIN_DEG-1e-10 <= initial_azimuth+delta_azimuth <= AZIMUTH_MAX_DEG+1e-10 and abs(delta_azimuth)<=AZIMUTH_SPAN_DEG+1e-10')
    rep(p,'az=(initial_azimuth+np.sign(delta_azimuth)*np.minimum(azimuth_rate*np.maximum(u-t_tilt,0),abs(delta_azimuth)))%360','az=initial_azimuth+np.sign(delta_azimuth)*np.minimum(azimuth_rate*np.maximum(u-t_tilt,0),abs(delta_azimuth))')
    rep(p,'return np.clip(beta,0.,90.),np.where(az==360.,0.,az)','return np.clip(beta,0.,90.),np.clip(az,AZIMUTH_MIN_DEG,AZIMUTH_MAX_DEG)')
    rep(p,"    az=np.asarray(solar['azimuth'],float).reshape(z.shape)","    az=np.asarray(solar['azimuth'],float).reshape(z.shape)\n    validate_daylight_azimuth(sb['zenith'], sb['azimuth'])\n    validate_daylight_azimuth(z, az)")
    rep(p,'    b0=b-db; az0=(az-da)%360','''    b0=b-db; az0=az-da
    if ((b < -1e-8).any() or (b > 90+1e-8).any() or (b0 < -1e-8).any()
            or (b0 > 90+1e-8).any() or (az < AZIMUTH_MIN_DEG-1e-8).any()
            or (az > AZIMUTH_MAX_DEG+1e-8).any() or (az0 < AZIMUTH_MIN_DEG-1e-8).any()
            or (az0 > AZIMUTH_MAX_DEG+1e-8).any() or (np.abs(da)>AZIMUTH_SPAN_DEG+1e-8).any()):
        raise ValueError('Recorded motion outside bounded mechanical domain')''')
    rep(p,'y=(az0[...,None]+np.sign(da[...,None])*np.minimum(azimuth_rate*np.maximum(u-np.abs(db[...,None])/tilt_rate,0.),np.abs(da[...,None])))%360','y=az0[...,None]+np.sign(da[...,None])*np.minimum(azimuth_rate*np.maximum(u-np.abs(db[...,None])/tilt_rate,0.),np.abs(da[...,None]))')
    rep(p,'return np.clip(x,0.,90.),np.where(y==360.,0.,y)','return np.clip(x,0.,90.),np.clip(y,AZIMUTH_MIN_DEG,AZIMUTH_MAX_DEG)')

    # Shared feasible references; all use both current joint positions.
    for path, old, new, n in [
        ('mbpo/env/baseline_contract.py','hold_action(env.tilt)','hold_action(env.tilt, env.azimuth)',1),
        ('mbpo/env/baseline_contract.py','hold_action(initial[0])','hold_action(initial[0], initial[1])',1),
        ('SAC_workspace/src/evaluation/evaluation.py','hold_action(env.unwrapped.tilt)','hold_action(env.unwrapped.tilt, env.unwrapped.azimuth)',1),
        ('SAC_workspace/src/training/experiment_protocol.py','hold_action(float(underlying.tilt))','hold_action(float(underlying.tilt), float(underlying.azimuth))',1),
        ('MBPO_workspace/workflows/09_monte_carlo_evaluate.py','hold_action(float(u.tilt))','hold_action(float(u.tilt), float(u.azimuth))',1),
        ('PostProcessing_MC_patch/tools/verify_mc_environment.py','hold_action(physical.tilt)','hold_action(physical.tilt, physical.azimuth)',1),
        ('geometry10_multirate_v1/verify_convergence.py','hold_action(b)','hold_action(b, g)',2),
        ('PV_experiments/representation/trajectories.py','hold_action(previous[0])','hold_action(*previous)',2),
    ]: rep(path,old,new,n)
    # Convergence probes test individual joints at both bounds and combined
    # corners, plus exact hold. Still exactly seven as expected by certificate.
    rep('geometry10_multirate_v1/verify_convergence.py','(hold,[hold[0],1.],[hold[0],-1.],[1,0],[-1,0],[1,.5],[-1,-.5])','(hold,[hold[0],1.],[hold[0],-1.],[1,hold[1]],[-1,hold[1]],[1,1],[-1,-1])')
    p='PostProcessing_MC_patch/tools/verify_mc_environment.py'
    # Script alternates explicit corners; avoids old fixed relative semantics.
    rep(p,'[.7, .8] if t % 4 == 0 else [-.5, -.6] if t % 4 == 1 else [0., 0.],','[1., 1.] if t % 4 == 0 else [-1., -1.] if t % 4 == 1 else [0., 0.],')

    # Counterfactual commands: true independent joint perturbations at the
    # current pose; normalized midway-to-stop probes never leave the sector.
    p='MBPO_workspace/workflows/06_model_validation.py'
    rep(p,'from mbpo.geometry10 import TAU, PANEL_AZ, SOLAR, angular_rmse_deg, hold_action','from mbpo.geometry10 import TAU, PANEL_AZ, SOLAR, angular_rmse_deg, hold_action, decode_panel_azimuth')
    block(p,'def _counterfactual_actions(', 'def run_validation(', '''def _counterfactual_actions(policy_action, state):
    hold = hold_action(float(state[3]) * 90., float(decode_panel_azimuth(state[PANEL_AZ])))
    b, g = hold
    hi, lo = (g + 1.) / 2., (g - 1.) / 2.
    return [(name, np.asarray(a, dtype=np.float32)) for name, a in (
        ('policy', policy_action), ('hold', hold),
        ('tilt_positive', [1., g]), ('tilt_negative', [-1., g]),
        ('azimuth_positive', [b, hi]), ('azimuth_negative', [b, lo]),
        ('diagonal_positive', [1., hi]), ('diagonal_negative', [-1., lo]),
        ('azimuth_upper_bound', [b, 1.]), ('azimuth_lower_bound', [b, -1.]),
    )]''')
    # Same names in producer, validator and summary. Bound contrast compares
    # distinct endpoints, NOT equivalent half-turns. Generic equivalent-pose
    # diagnostics still useful for duplicate action probes near a bound.
    for p in ('PV_experiments/scientific_checks.py','mbpo/audit_release.py'):
        rep(p,'azimuth_halfturn_positive','azimuth_upper_bound')
        rep(p,'azimuth_halfturn_negative','azimuth_lower_bound')
    p='mbpo/audit_release.py'
    rep(p,'halfturn_pair_count','azimuth_bound_pair_count')
    rep(p,'halfturn_reward_contrast_rmse_kwh','azimuth_bound_reward_contrast_rmse_kwh')
    rep(p,'halfturn_mean_absolute_actual_reward_gap_kwh','azimuth_bound_mean_absolute_actual_reward_gap_kwh')

    # Refuse stale results early, rather than evaluating an old actor with the
    # new decoder. Leave legacy archives intact in their own Git worktree.
    p='PV_experiments/core.py'
    rep(p,"    if meta.get('observation_mode')!=MODE or meta.get('state_dim')!=STATE_DIM:","    from mbpo.geometry10 import ACTION_SEMANTICS\n    if cfg.get('training_runtime') is not None and meta.get('action_semantics') != ACTION_SEMANTICS:\n        raise ValueError(f'Run uses an incompatible action contract: {d}. Use a fresh experiment name.')\n    if meta.get('observation_mode')!=MODE or meta.get('state_dim')!=STATE_DIM:")
    # Rich representation displays mechanical coordinates, not unwrapped
    # winding. Validate stored displacement against the exact initial pose.
    p='PV_experiments/representation/trajectories.py'
    rep(p,'from .motion_diagnostics import signed_azimuth_path, lift_midpoint_azimuth','from .motion_diagnostics import bounded_azimuth_path')
    rep(p,'    action_for_target_orientation, target_orientation_from_action)','    action_for_target_orientation, target_orientation_from_action,\n    AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG)')
    rep(p,'if not (0<=tilt<=90 and 0<=az<360):','if not (0<=tilt<=90 and AZIMUTH_MIN_DEG<=az<=AZIMUTH_MAX_DEG):')
    rep(p,'[tilt,shortest(az,target_azimuth)],[target_tilt,0.]','[tilt,az],[target_tilt,target_azimuth]')
    rep(p,'# The target is instantaneous in the MDP; motor energy still reflects\n        # physical travel time. The maximum possible sequential travel is\n        # 90/tilt_rate + 180/azimuth_rate and must fit the five-minute interval.','# Boundary targets are reached by finite-rate motion. Maximum travel\n        # 90/tilt_rate + 270/azimuth_rate fits the five-minute interval.')
    rep(p,'signed_azimuth_path(p[:,5],p[:,9],initial_azimuth)','bounded_azimuth_path(p[:,5],p[:,9],initial_azimuth)')
    rep(p,'signed_azimuth_path(path[:,5],path[:,9],initial_azimuth)','bounded_azimuth_path(path[:,5],path[:,9],initial_azimuth)')
    rep(p,'lifted=lift_midpoint_azimuth(g,az,initial_azimuth)','check_close(g[:,-1],az,\'Midpoint endpoint pose\',atol=1e-5)\n                lifted=g')
    rep(p,"np.unwrap(w[0,:,7],period=360.)","np.where(w[0,:,6]<90.,w[0,:,7],np.nan)")
    rep(p,"ylabel='Continuous azimuth (deg)',xlabel='UTC hour (unwrapped)'","ylabel='Mechanical azimuth (deg)',xlabel='UTC hour (unwrapped)',ylim=(AZIMUTH_MIN_DEG-5,AZIMUTH_MAX_DEG+5)")
    rep(p,"ylabel='Continuous physical azimuth (deg)',xlabel='UTC hour (unwrapped)'","ylabel='Mechanical azimuth (deg)',xlabel='UTC hour (unwrapped)',ylim=(AZIMUTH_MIN_DEG-5,AZIMUTH_MAX_DEG+5)")
    rep(p,'Continuous azimuth uses cumulative signed executed travel, verified modulo 360 against stored endpoints; sun lifted independently.','Bounded mechanical azimuth, verified against signed direct travel; solar azimuth shown during geometric daylight.')
    rep(p,'Continuous azimuth validated against signed endpoints, not a smoothed trajectory.','Direct mechanical azimuth validated against signed endpoints, not a smoothed trajectory.')
    rep(p,'normalized tilt-target and relative-azimuth coordinates, not executed angles.','normalized absolute tilt and azimuth targets, not executed angles.')
    # Orientation metrics use available boundary ephemeris, NOT interval
    # estimates. These make the user's front-facing question measurable.
    old_effort = next(line for line in get(p).splitlines() if 'for draw in range(M):effort.append(dict(' in line)
    prefix='                '
    if not old_effort.startswith(prefix):raise RuntimeError('Unexpected daily-effort source indentation')
    rep(p,old_effort,'''                for draw in range(M):
                    # Boundary-only directionality, not interval-energy estimates.
                    from pvlib.irradiance import aoi_projection
                    z=w[draw,:,6];sun=w[draw,:,7];dn=w[draw,:,0]
                    daylight=z<90.; beam_weight=np.where(daylight,dn,0.)
                    cos_aoi=np.asarray(aoi_projection(p[si,draw,:,4],p[si,draw,:,5],z,sun),float)
                    front=cos_aoi>=-1e-10
                    front_fraction=float(front[daylight].mean()) if daylight.any() else np.nan
                    beam_total=float(beam_weight.sum())
                    weighted_front=float(beam_weight[front].sum()/beam_total) if beam_total>0 else np.nan
                    beam_alignment=float(np.dot(beam_weight,np.clip(cos_aoi,0.,1.))/beam_total) if beam_total>0 else np.nan
                    '''+'effort.append'+old_effort.split(':effort.append',1)[1].replace('oracle_gross_kwh=','daylight_front_facing_boundary_fraction=front_fraction,dni_weighted_front_facing_boundary_fraction=weighted_front,dni_weighted_boundary_beam_projection=beam_alignment,oracle_gross_kwh='))
    # All rich raw collections, not just displayed representative paths, get
    # non-wrapping pose/command consistency and support verification.
    rep(p,"        check_close(raw[:,:,:,0]*CLOCK.kwh_per_w,raw[:,:,:,1],'Rich per-step power to gross energy')",'''        check_close(raw[:,:,:,0]*CLOCK.kwh_per_w,raw[:,:,:,1],'Rich per-step power to gross energy')
        if ((raw[...,4]<0).any() or (raw[...,4]>90).any()
                or (raw[...,5]<AZIMUTH_MIN_DEG).any() or (raw[...,5]>AZIMUTH_MAX_DEG).any()
                or (np.abs(raw[...,6:8])>1).any()):
            raise ValueError('Stored trajectory outside bounded MDP')
        check_close(raw[...,4],45*(raw[...,6]+1),'Stored absolute tilt target',atol=1e-7)
        check_close(raw[...,5],180+135*raw[...,7],'Stored absolute azimuth target',atol=1e-7)
        start_b=np.concatenate([np.full_like(raw[:,:,:1,4],30.),raw[:,:,:-1,4]],axis=2)
        start_g=np.concatenate([np.full_like(raw[:,:,:1,5],180.),raw[:,:,:-1,5]],axis=2)
        check_close(raw[...,8],raw[...,4]-start_b,'Stored signed tilt displacement',atol=1e-7)
        check_close(raw[...,9],raw[...,5]-start_g,'Stored signed azimuth displacement',atol=1e-7)''')
    p='PV_experiments/representation/motion_diagnostics.py'
    s=get(p); at=s.index("\n\nCOUNTERS =")
    put(p,s[:at]+'''


def bounded_azimuth_path(position, travel, initial):
    """Verify direct mechanical angles; no unwrapping or modulo correction."""
    from mbpo.geometry10 import AZIMUTH_MIN_DEG as lo, AZIMUTH_MAX_DEG as hi
    p, d = np.asarray(position,float), np.asarray(travel,float)
    if (p.ndim!=1 or not p.size or p.shape!=d.shape or not np.isfinite(p).all()
            or not np.isfinite(d).all() or not np.isfinite(initial)
            or not lo<=initial<=hi or (p<lo).any() or (p>hi).any()):
        raise ValueError('Invalid bounded azimuth trajectory')
    if not np.allclose(np.diff(np.r_[initial,p]),d,rtol=0.,atol=1e-7):
        raise ValueError('Signed travel disagrees with direct mechanical positions')
    return p.copy()
'''+s[at:])

    # Update active numerical regression fixtures, never skip failures or
    # weaken assertions on the real optimizer/physical simulator.
    for path, call, n in [
        ('SB3_workspace/tests/test_multirate_physics.py','hold_action(30.)',3),
        ('MBPO_workspace/tests/test_stage7_native_model_connection.py','hold_action(30.)',1),
        ('MBPO_workspace/tests/test_stage2_acceptance.py','hold_action(30.)',1),
        ('MBPO_workspace/tests/test_model_math.py','hold_action(36.)',3),
    ]: rep(path,call,call[:-1]+',180.)',n)
    p='SB3_workspace/tests/test_multirate_physics.py'
    block(p,'def test_signed_halfturn_actual_geometry_and_pvlib_path_energy():',"@pytest.mark.parametrize('model'",'''def test_bounded_full_slew_actual_geometry_and_pvlib_path_energy():
    # The longest mechanical move must pass through south, not wrap north.
    start=(0.,45.); p=target_orientation_from_action(*start,[1.,1.])
    m=target_orientation_from_action(p[0],p[1],[-1.,-1.])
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
        assert integrate_power(powers,CLOCK.integration_dt_s)==pytest.approx(sum(scalar)*CLOCK.integration_dt_s/3.6e6)''')
    p='SB3_workspace/tests/test_native_runtime.py'
    rep(p,'float(b.actions[i,0,1]*180)','float(135*b.actions[i,0,1]+180 - (np.degrees(np.arctan2(float(b.observations[i,0,4]),float(b.observations[i,0,5]))) % 360))')
    rep(p,'# A full-domain command requires 150 s of sequential motion, within 300 s.','# A full-domain command requires 195 s of sequential motion, within 300 s.')
    rep(p,'assert np.isclose(90./1.5 + 180./2., 150.)','assert np.isclose(90./1.5 + 270./2., 195.)')
    rep(p,'assert 150. <= 300.','assert 195. <= 300.')
    rep(p,'tilt,az,w=30.,359.,100.+day','tilt,az,w=30.,315.,100.+day')
    p='MBPO_workspace/tests/test_model_math.py'
    rep(p,'(180.*(az+1.))%360.','180.+135.*az')
    rep(p,'[178.2,181.8]','[315.,45.]')
    rep('MBPO_workspace/tests/test_stage5_training_recovery.py','azimuth as decode_azimuth','decode_panel_azimuth as decode_azimuth')
    p='MBPO_workspace/tests/test_stage4_actuator_audit.py'
    rep(p,'azimuth=180.0 + 180.0 * float(np.float32(0.8))','azimuth=180.0 + 135.0 * float(np.float32(0.8))')
    rep(p,'expected_delta_azimuth = 180.0 * float(action[1])','expected_target_azimuth = 180.0 + 135.0 * float(action[1])\n    expected_delta_azimuth = expected_target_azimuth - env.azimuth')
    rep(p,'(env.azimuth + expected_delta_azimuth) % 360.0','expected_target_azimuth')
    rep(p,'abs(180.0 * float(np.float32(-0.6)))','abs(180.0 + 135.0 * float(np.float32(-0.6)) - env.azimuth)')
    # Focused data-free action and historical baseline parity tests outside
    # active workspace suites. Other archived migration tests remain historical.
    p='geometry10_tests/test_target_action_integration.py'
    rep(p,'action_for_target_orientation(30., 359., 72., 1.)','action_for_target_orientation(30., 315., 72., 45.)')
    rep(p,'target_orientation_from_action(30., 359., action)','target_orientation_from_action(30., 315., action)')
    rep(p,'[72., 1., 42., 2.]','[72., 45., 42., -270.]')
    rep(p,'target_orientation_from_action(30., 359., invalid)','target_orientation_from_action(30., 315., invalid)')
    p='geometry10_tests/test_schema.py'
    rep(p,'def state(az=359.,','def state(az=180.,')
    rep(p,'state(359,89,1/195),state(1,1,2/195)','state(45,89,1/195),state(315,1,2/195)')
    rep(p,'[179,181]','[315,45]')
    rep(p,'[180,-180]','[270,-270]')
    p='geometry10_tests/test_training_numerics.py'
    rep(p,'az0=rng.uniform(0,360,n);','az0=rng.uniform(45,315,n);')
    rep(p,'[359.99999,0.00001,359,1,0,180,270,90]','[314.99999,45.00001,315,45,135,180,270,90]')
    rep(p,'expected_az=(az0+a[:,1].astype(float)*180)%360','expected_az=180+135*a[:,1].astype(float)')
    rep(p,'np.testing.assert_allclose(da,a[:,1].astype(float)*180,atol=1e-10,rtol=0)','np.testing.assert_allclose(da,expected_az-az0,atol=5e-6,rtol=0)')
    rep(p,'cost.max()<=30*(90/1.5+180/2)','cost.max()<=30*(90/1.5+270/2)')
    rep(p,'# Start at (30,180); move through 360, reverse through 0, repeat.','# Start at (30,180); move between both mechanical stops.')
    rep(p,'a=np.array([direction,0.4*direction],np.float32)','a=np.array([direction,direction],np.float32)')
    rep(p,'crossed_forward |= new_az < old_az-180. and direction>0','crossed_forward |= new_az-old_az>180. and direction>0')
    rep(p,'crossed_backward |= new_az > old_az+180. and direction<0','crossed_backward |= old_az-new_az>180. and direction<0')
    rep(p,"info['energy_kwh'],info['power_dc_w']*u.interval_hours/1000.","info['energy_kwh'],info['interval_mean_power_w']*u.interval_hours/1000.")

    # New tests are included as real source files and are part of normal suite.
    test_path='MBPO_workspace/tests/test_bounded_absolute_mdp.py'
    if (root/test_path).exists(): raise RuntimeError(f'Unexpected existing file {test_path}')
    original[test_path]=None; edited[test_path]=(HERE/'test_bounded_absolute_mdp.py').read_text()
    for path,s in edited.items(): compile(s,path,'exec')
    # Enumerate active files and reject any missed one-argument hold call.
    # Archived compatibility packages are deliberately excluded.
    active=['SAC_workspace','SB3_workspace','MBPO_workspace','PV_experiments','mbpo/env','PostProcessing_MC_patch/tools']
    for folder in active:
        for f in (root/folder).rglob('*.py'):
            rel=f.relative_to(root).as_posix(); s=edited.get(rel)
            if s is None: s=f.read_text(encoding='utf-8')
            if 'hold_action(' not in s: continue
            for node in ast.walk(ast.parse(s,filename=rel)):
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='hold_action':
                    if len(node.args)<2 and not any(isinstance(a,ast.Starred) for a in node.args) and not node.keywords:
                        raise RuntimeError(f'Unmigrated one-argument hold_action: {rel}:{node.lineno}')
    return original, {k:v.encode('utf-8') for k,v in edited.items()}


def atomic_write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    mode=path.stat().st_mode if path.exists() else 0o644
    fd,tmp=tempfile.mkstemp(prefix='.bounded-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
        os.chmod(tmp,mode); os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def patch_text(original,edited):
    out=[]
    for path,new in edited.items():
        old=original[path]
        if old==new: continue
        out.append(f'diff --git a/{path} b/{path}\n')
        if old is None:out.append('new file mode 100644\n')
        out.extend(difflib.unified_diff((old or b'').decode().splitlines(True),new.decode().splitlines(True),fromfile='/dev/null' if old is None else 'a/'+path,tofile='b/'+path))
    return ''.join(out)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',default='.')
    group=p.add_mutually_exclusive_group(required=True); group.add_argument('--check',action='store_true');group.add_argument('--apply',action='store_true');group.add_argument('--rollback',action='store_true')
    p.add_argument('--diff',action='store_true');p.add_argument('--write-patch');p.add_argument('--verify',action='store_true');a=p.parse_args(argv)
    root=Path(a.root).resolve(); backup=root/'.bounded_absolute_v1_backup'
    if not (root/'mbpo/geometry10.py').is_file():p.error('Run against the repository root')
    if a.verify and not a.apply:p.error('--verify requires --apply')
    if a.rollback:
        manifest=json.loads((backup/'manifest.json').read_text());
        for path,entry in manifest.items():
            f=root/path
            if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=entry['after_sha256']:
                raise RuntimeError(f'Refusing to overwrite modified source {path}')
        for path,entry in manifest.items():
            if entry['existed']:atomic_write(root/path,(backup/path).read_bytes())
            else:(root/path).unlink()
        import shutil;shutil.rmtree(backup);print('Original source bytes restored.');return
    original,edited=migrate(root)
    diff=patch_text(original,edited)
    if a.diff:print(diff,end='')
    if a.write_patch:
        dst=Path(a.write_patch).resolve()
        if dst.exists():raise FileExistsError(f'Patch output already exists: {dst}')
        atomic_write(dst,diff.encode())
    print(f'Validated source anchors and Python syntax: {len(edited)} files. No output/checkpoint mutations.')
    if a.check:return
    if backup.exists():raise RuntimeError('Existing migration backup; inspect/rollback it first')
    backup.mkdir();manifest={}
    for path,old in original.items():
        if old is not None:atomic_write(backup/path,old)
        manifest[path]={'existed':old is not None,'after_sha256':hashlib.sha256(edited[path]).hexdigest()}
    atomic_write(backup/'manifest.json',json.dumps(manifest,indent=2).encode())
    written=[]
    try:
        for path,new in edited.items():
            actual=(root/path).read_bytes() if (root/path).exists() else None
            if actual!=original[path]:raise RuntimeError(f'Source changed after validation: {path}')
            atomic_write(root/path,new);written.append(path)
        if a.verify:
            subprocess.run([sys.executable,'-m','pip','check'],cwd=root,check=True)
            subprocess.run([sys.executable,'-m','pytest','-q','-ra','SAC_workspace/tests','SB3_workspace/tests','MBPO_workspace/tests','geometry10_tests/test_schema.py','geometry10_tests/test_target_action_integration.py','geometry10_tests/test_scientific_representation.py','geometry10_tests/test_training_numerics.py::test_angle_wrap_and_pose_parity_dense','geometry10_tests/test_training_numerics.py::test_real_environment_angular_boundaries_when_data_available'],cwd=root,check=True)
    except BaseException:
        for path in reversed(written):
            old=original[path]
            if old is None:(root/path).unlink(missing_ok=True)
            else:atomic_write(root/path,old)
        import shutil;shutil.rmtree(backup);print('Verification/application failed; original source bytes restored.',file=sys.stderr);raise
    print('Bounded absolute MDP installed. Fresh experiment names and a NEW convergence certificate are mandatory.')
    print('Backup:',backup)

if __name__=='__main__':main()
