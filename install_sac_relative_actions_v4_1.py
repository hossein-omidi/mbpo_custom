#!/usr/bin/env python3
"""Install SAC relative actions while preserving unrelated local modifications.

The patch updates the shared physical action interface and SAC-facing adapters,
not the MBPO training workflow. Validation runs SAC/native-SB3 tests only; mixed
MBPO integration suites are deliberately excluded. All edited files are restored
byte-for-byte if compilation or a selected SAC regression test fails.
"""
from __future__ import annotations

import difflib
import os
from pathlib import Path
import subprocess
import sys

EXPECTED_HEAD = "06bfaf109cbbc620e2abc79ad5f4a192752f0626"
ROOT = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
os.chdir(ROOT)


def run(args: list[str]) -> None:
    subprocess.run(args, check=True, text=True)


def fail(message: str, code: int = 2) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(code)


head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
if head != EXPECTED_HEAD:
    fail(f"Wrong base revision. Expected {EXPECTED_HEAD}; found {head}.", 3)
# Most files are edited with unique, context-checked replacements against the
# current working copy. This preserves unrelated local edits in those files and
# permits unrelated dirty files elsewhere in the repository. Two regression
# test modules below are replaced wholesale, so refuse only if either of those
# exact files has staged or unstaged local edits.
WHOLE_FILE_REPLACEMENTS = (
    "SB3_workspace/tests/test_geometry10_action_slew.py",
    "tests/test_instantaneous_action_contract.py",
)
dirty_whole_files = []
for relative_path in WHOLE_FILE_REPLACEMENTS:
    result = subprocess.run(
        ["git", "diff", "HEAD", "--quiet", "--", relative_path]
    )
    if result.returncode == 1:
        dirty_whole_files.append(relative_path)
    elif result.returncode != 0:
        fail(f"Could not inspect local changes for {relative_path}.", 4)
if dirty_whole_files:
    fail(
        "These test files have local edits and v4.1 replaces them wholesale; "
        "nothing was changed: " + ", ".join(dirty_whole_files) +
        ". Save/commit those edits or send their diff for a safe merge.",
        4,
    )

print(f"Repository: {ROOT}")
print(f"Base commit: {head}")
print("Unrelated tracked changes will be preserved.")
print("SAC source edits use unique-match guards; whole-file test replacements are protected.")


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        fail(f"{label}: expected exactly one source match, found {count}. No files changed.")
    return source.replace(old, new, 1)


originals: dict[str, bytes] = {}
changes: dict[str, str] = {}


def load(path: str) -> str:
    p = ROOT / path
    if not p.is_file():
        fail(f"Required source file is missing: {path}")
    raw = p.read_bytes()
    originals[path] = raw
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        fail(f"Source file is not UTF-8: {path}")


# 1. Shared Geometry10 action contract.
path = "mbpo/geometry10.py"
s = load(path)
s = replace_once(
    s,
    "ACTION_SEMANTICS = 'geometry10_bounded_absolute_target_per_step_slew_limited_v2'\n",
    "ACTION_SEMANTICS = 'geometry10_normalized_relative_increment_bounded_v1'\n"
    "DEFAULT_ACTION_DELTA_TILT_DEG = 5.0\n"
    "DEFAULT_ACTION_DELTA_AZIMUTH_DEG = 10.0\n",
    f"{path}: action contract",
)
old = '''def validate_target_actuation(mode, penalty, power_w, tilt_rate, azimuth_rate, interval_hours):
    """Validate the complete Geometry10 target domain against one control interval.

    This is a physical configuration check, not a policy action limiter. At the
    reference rates, the maximum sequential travel is 195 s within a 300 s step.
    """
    if mode != 'geometry':
        raise ValueError('Geometry10 target actions require geometry movement cost')
    vals = np.asarray([penalty, power_w, tilt_rate, azimuth_rate, interval_hours], dtype=float)
    if not np.isfinite(vals).all() or vals[0] < 0 or np.any(vals[1:] <= 0):
        raise ValueError('Invalid Geometry10 actuator parameters')
    worst_seconds = (TILT_MAX_DEG - TILT_MIN_DEG) / vals[2] + AZIMUTH_SPAN_DEG / vals[3]
    if worst_seconds > 3600.0 * vals[4] + 1e-9:
        raise ValueError('Full Geometry10 target domain cannot fit the control interval')
    return float(worst_seconds)
'''
new = '''def validate_target_actuation(mode, penalty, power_w, tilt_rate, azimuth_rate, interval_hours,
                              *, max_delta_tilt_deg=None, max_delta_azimuth_deg=None):
    """Validate that the maximum normalized relative action is physically executable.

    Tilt and azimuth are moved sequentially, matching the actuator-energy model.
    The validated displacement is the per-step action scale, not the full
    mechanical travel from one end stop to the other.
    """
    if mode != 'geometry':
        raise ValueError('Geometry10 relative actions require geometry movement cost')
    vals = np.asarray([penalty, power_w, tilt_rate, azimuth_rate, interval_hours], dtype=float)
    if not np.isfinite(vals).all() or vals[0] < 0 or np.any(vals[1:] <= 0):
        raise ValueError('Invalid Geometry10 actuator parameters')
    tilt_scale = _validate_action_scale(
        max_delta_tilt_deg, 'max_delta_tilt_deg',
        TILT_MAX_DEG - TILT_MIN_DEG, DEFAULT_ACTION_DELTA_TILT_DEG)
    azimuth_scale = _validate_action_scale(
        max_delta_azimuth_deg, 'max_delta_azimuth_deg',
        AZIMUTH_MAX_DEG - AZIMUTH_MIN_DEG, DEFAULT_ACTION_DELTA_AZIMUTH_DEG)
    worst_seconds = tilt_scale / vals[2] + azimuth_scale / vals[3]
    if worst_seconds > 3600.0 * vals[4] + 1e-9:
        raise ValueError('Maximum Geometry10 relative action cannot fit the control interval')
    return float(worst_seconds)
'''
s = replace_once(s, old, new, f"{path}: actuator validation")
old = '''def _validate_target_step_limit(value, name, maximum):
    """Validate an optional per-control-step target movement limit in degrees."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a positive finite scalar or None')
    try:
        limit = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a positive finite scalar or None') from exc
    if not np.isfinite(limit) or not 0.0 < limit <= float(maximum):
        raise ValueError(f'{name} must be in (0, {maximum}] degrees')
    return limit


def target_orientation_from_action(current_tilt_deg, current_azimuth_deg, actions,
                                   *, max_delta_tilt_deg=None,
                                   max_delta_azimuth_deg=None):
    """Decode absolute targets, optionally limiting travel per control step.

    The policy/replay action remains the original absolute target in [-1, 1]^2.
    Slew limiting is a deterministic function of the current observed pose and
    command; it adds no hidden actuator state and uses no azimuth wrap-around.
    Returned deltas are the executed deltas.
    """
    a = np.asarray(actions, dtype=np.float64)
    if (a.ndim < 1 or a.shape[-1] != ACTION_DIM
            or not np.isfinite(a).all() or np.any(np.abs(a) > 1.0)):
        raise ValueError('Actions must be finite and inside [-1, 1]')
    tilt_limit = _validate_target_step_limit(
        max_delta_tilt_deg, 'max_delta_tilt_deg', TILT_MAX_DEG - TILT_MIN_DEG)
    azimuth_limit = _validate_target_step_limit(
        max_delta_azimuth_deg, 'max_delta_azimuth_deg', AZIMUTH_MAX_DEG - AZIMUTH_MIN_DEG)
    old_tilt, old_azimuth = _validate_pose(current_tilt_deg, current_azimuth_deg)
    try:
        old_tilt, old_azimuth, a_tilt, a_azimuth = np.broadcast_arrays(
            old_tilt, old_azimuth, a[..., 0], a[..., 1])
    except ValueError as exc:
        raise ValueError('Current pose and action batch shapes are incompatible') from exc
    requested_tilt = 45.0 * (a_tilt + 1.0)
    requested_azimuth = AZIMUTH_CENTER_DEG + AZIMUTH_HALF_RANGE_DEG * a_azimuth
    if tilt_limit is None:
        target_tilt = requested_tilt
    else:
        target_tilt = np.clip(
            old_tilt + np.clip(requested_tilt - old_tilt, -tilt_limit, tilt_limit),
            TILT_MIN_DEG, TILT_MAX_DEG)
    if azimuth_limit is None:
        target_azimuth = requested_azimuth
    else:
        # The mechanical azimuth path is direct and bounded; never wrap it.
        target_azimuth = np.clip(
            old_azimuth + np.clip(requested_azimuth - old_azimuth,
                                  -azimuth_limit, azimuth_limit),
            AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG)
    target_tilt = np.where(np.abs(target_tilt-old_tilt) <= 1e-12, old_tilt, target_tilt)
    target_azimuth = np.where(np.abs(target_azimuth-old_azimuth) <= 1e-12, old_azimuth, target_azimuth)
    delta_tilt = target_tilt - old_tilt
    delta_azimuth = target_azimuth - old_azimuth
    if np.ndim(target_tilt) == 0:
        return tuple(map(float, (target_tilt, target_azimuth, delta_tilt, delta_azimuth)))
    return target_tilt, target_azimuth, delta_tilt, delta_azimuth
'''
new = '''def _validate_action_scale(value, name, maximum, default):
    """Validate one normalized relative-action scale in degrees per step."""
    if value is None:
        value = default
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a positive finite scalar')
    try:
        scale = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a positive finite scalar') from exc
    if not np.isfinite(scale) or not 0.0 < scale <= float(maximum):
        raise ValueError(f'{name} must be in (0, {maximum}] degrees')
    return scale


def requested_delta_from_action(actions, *, max_delta_tilt_deg=None,
                                max_delta_azimuth_deg=None):
    """Convert normalized action coordinates into requested angular increments.

    These are the commanded increments before mechanical end-stop clipping.
    The action is dimensionless; each axis is scaled by its configured
    maximum movement per control step.
    """
    a = np.asarray(actions, dtype=np.float64)
    if (a.ndim < 1 or a.shape[-1] != ACTION_DIM
            or not np.isfinite(a).all() or np.any(np.abs(a) > 1.0)):
        raise ValueError('Actions must be finite and inside [-1, 1]')
    tilt_scale = _validate_action_scale(
        max_delta_tilt_deg, 'max_delta_tilt_deg',
        TILT_MAX_DEG - TILT_MIN_DEG, DEFAULT_ACTION_DELTA_TILT_DEG)
    azimuth_scale = _validate_action_scale(
        max_delta_azimuth_deg, 'max_delta_azimuth_deg',
        AZIMUTH_MAX_DEG - AZIMUTH_MIN_DEG, DEFAULT_ACTION_DELTA_AZIMUTH_DEG)
    return tilt_scale * a[..., 0], azimuth_scale * a[..., 1]


def target_orientation_from_action(current_tilt_deg, current_azimuth_deg, actions,
                                   *, max_delta_tilt_deg=None,
                                   max_delta_azimuth_deg=None):
    """Apply a normalized relative movement action to the current panel pose.

    Each coordinate requests a fraction of the configured maximum per-step
    angular displacement. Mechanical boundaries clip only infeasible outward
    motion; azimuth follows the direct bounded mechanical path and never wraps.
    Returned deltas are the physically executed displacements.
    """
    requested_tilt, requested_azimuth = requested_delta_from_action(
        actions, max_delta_tilt_deg=max_delta_tilt_deg,
        max_delta_azimuth_deg=max_delta_azimuth_deg)
    old_tilt, old_azimuth = _validate_pose(current_tilt_deg, current_azimuth_deg)
    try:
        old_tilt, old_azimuth, requested_tilt, requested_azimuth = np.broadcast_arrays(
            old_tilt, old_azimuth, requested_tilt, requested_azimuth)
    except ValueError as exc:
        raise ValueError('Current pose and action batch shapes are incompatible') from exc
    target_tilt = np.clip(old_tilt + requested_tilt, TILT_MIN_DEG, TILT_MAX_DEG)
    target_azimuth = np.clip(
        old_azimuth + requested_azimuth, AZIMUTH_MIN_DEG, AZIMUTH_MAX_DEG)
    target_tilt = np.where(np.abs(target_tilt-old_tilt) <= 1e-12, old_tilt, target_tilt)
    target_azimuth = np.where(np.abs(target_azimuth-old_azimuth) <= 1e-12, old_azimuth, target_azimuth)
    delta_tilt = target_tilt - old_tilt
    delta_azimuth = target_azimuth - old_azimuth
    if np.ndim(target_tilt) == 0:
        return tuple(map(float, (target_tilt, target_azimuth, delta_tilt, delta_azimuth)))
    return target_tilt, target_azimuth, delta_tilt, delta_azimuth
'''
s = replace_once(s, old, new, f"{path}: relative action decoder")
old = '''def action_for_target_orientation(current_tilt_deg, current_azimuth_deg,
                                  target_tilt_deg, target_azimuth_deg):
    """Inverse mapping for physical references. Float64 avoids spurious hold cost."""
    b, g = _validate_pose(current_tilt_deg, current_azimuth_deg)
    tb, tg = _validate_pose(target_tilt_deg, target_azimuth_deg)
    _, _, tb, tg = np.broadcast_arrays(b, g, tb, tg)
    return np.stack((tb / 45.0 - 1.0,
                     (tg - AZIMUTH_CENTER_DEG) / AZIMUTH_HALF_RANGE_DEG), axis=-1)
'''
new = '''def action_for_target_orientation(current_tilt_deg, current_azimuth_deg,
                                  target_tilt_deg, target_azimuth_deg,
                                  *, max_delta_tilt_deg=None,
                                  max_delta_azimuth_deg=None):
    """Encode the one-step reachable movement toward a physical target.

    A distant target is converted to the maximum feasible signed movement for
    the next control interval. This is the inverse of the relative action map
    on the reachable interior and yields zero for a hold command.
    """
    b, g = _validate_pose(current_tilt_deg, current_azimuth_deg)
    tb, tg = _validate_pose(target_tilt_deg, target_azimuth_deg)
    b, g, tb, tg = np.broadcast_arrays(b, g, tb, tg)
    tilt_scale = _validate_action_scale(
        max_delta_tilt_deg, 'max_delta_tilt_deg',
        TILT_MAX_DEG - TILT_MIN_DEG, DEFAULT_ACTION_DELTA_TILT_DEG)
    azimuth_scale = _validate_action_scale(
        max_delta_azimuth_deg, 'max_delta_azimuth_deg',
        AZIMUTH_MAX_DEG - AZIMUTH_MIN_DEG, DEFAULT_ACTION_DELTA_AZIMUTH_DEG)
    delta_tilt = np.clip(tb - b, -tilt_scale, tilt_scale)
    delta_azimuth = np.clip(tg - g, -azimuth_scale, azimuth_scale)
    return np.stack((delta_tilt / tilt_scale,
                     delta_azimuth / azimuth_scale), axis=-1)
'''
s = replace_once(s, old, new, f"{path}: target encoder")
s = replace_once(
    s,
    '    """Both absolute coordinates are required to leave the pose unchanged."""\n',
    '    """The zero relative action holds every valid panel orientation."""\n',
    f"{path}: hold action",
)
s = replace_once(
    s,
    "    # Exact boundary target pose after finite-rate travel within the control interval.\n",
    "    # Exact boundary pose after normalized relative movement and mechanical clipping.\n",
    f"{path}: pose transition comment",
)
# Reject mechanically impossible panel poses at the observation boundary.
# Unit-circle validity alone is insufficient: e.g. 359 degrees is a valid
# circular encoding but outside this simulator's bounded 45..315 degree axis.
s = replace_once(
    s,
    "    for block in (PANEL_AZ, slice(7,9)):\n"
    "        if not np.allclose(np.linalg.norm(x[...,block], axis=-1), 1., atol=2e-5, rtol=0):\n"
    "            raise ValueError('Invalid azimuth unit-circle encoding')\n"
    "    return x\n",
    "    for block in (PANEL_AZ, slice(7,9)):\n"
    "        if not np.allclose(np.linalg.norm(x[...,block], axis=-1), 1., atol=2e-5, rtol=0):\n"
    "            raise ValueError('Invalid azimuth unit-circle encoding')\n"
    "    decode_panel_azimuth(x[..., PANEL_AZ])\n"
    "    return x\n",
    f"{path}: panel azimuth domain validation",
)
s = replace_once(
    s,
    "    if not np.isfinite(raw).all():\n"
    "        raise ValueError('Nonfinite physical observation')\n",
    "    if not np.isfinite(raw).all():\n"
    "        raise ValueError('Nonfinite physical observation')\n"
    "    _validate_pose(tilt, panel_azimuth)\n",
    f"{path}: build pose validation",
)
changes[path] = s


# 2. Shared physical simulator interface.
path = "mbpo/env/pv_tracking.py"
s = load(path)
s = replace_once(
    s,
    "        # Legacy modes use these as incremental action scales. Geometry10 keeps\n"
    "        # absolute targets but applies them as per-step command-slew limits.\n",
    "        # Shared normalized relative-action scales, in degrees per control step.\n",
    f"{path}: action scale comment",
)
s = replace_once(
    s,
    "            validate_target_actuation(\n"
    "                self.movement_cost_mode, self.movement_penalty, self.actuator_power_w,\n"
    "                self.slew_rate_tilt_deg_s, self.slew_rate_azimuth_deg_s, self.interval_hours)\n",
    "            validate_target_actuation(\n"
    "                self.movement_cost_mode, self.movement_penalty, self.actuator_power_w,\n"
    "                self.slew_rate_tilt_deg_s, self.slew_rate_azimuth_deg_s, self.interval_hours,\n"
    "                max_delta_tilt_deg=self.max_delta_tilt,\n"
    "                max_delta_azimuth_deg=self.max_delta_azimuth)\n",
    f"{path}: actuator validation call",
)
old = '''        if self.observation_mode == 'geometry10':
            from mbpo.geometry10 import ACTION_SEMANTICS, target_orientation_from_action
            if np.shape(action) != (2,):
                raise ValueError("Expected one two-dimensional PV action")
            # Keep requested target displacement separate from executed travel.
            _, _, delta_tilt, delta_azimuth = target_orientation_from_action(
                self.tilt, self.azimuth, action)
            target_tilt, target_azimuth, executed_delta_tilt, executed_delta_azimuth = (
                target_orientation_from_action(
                    self.tilt, self.azimuth, action,
                    max_delta_tilt_deg=self.max_delta_tilt,
                    max_delta_azimuth_deg=self.max_delta_azimuth))
            if getattr(self, 'multirate_enabled', False):
                from mbpo.env.interval_physics import integrate_control_interval
                interval_result = integrate_control_interval(self, self.tilt, self.azimuth,
                    executed_delta_tilt, executed_delta_azimuth)
            self.tilt, self.azimuth = target_tilt, target_azimuth
            action_semantics = ACTION_SEMANTICS
'''
new = '''        if self.observation_mode == 'geometry10':
            from mbpo.geometry10 import (
                ACTION_SEMANTICS, requested_delta_from_action,
                target_orientation_from_action)
            if np.shape(action) != (2,):
                raise ValueError("Expected one two-dimensional PV action")
            # Preserve the actor's requested increment separately from the
            # mechanically executed increment at an end stop.
            requested_tilt, requested_azimuth = requested_delta_from_action(
                action, max_delta_tilt_deg=self.max_delta_tilt,
                max_delta_azimuth_deg=self.max_delta_azimuth)
            delta_tilt, delta_azimuth = float(requested_tilt), float(requested_azimuth)
            target_tilt, target_azimuth, executed_delta_tilt, executed_delta_azimuth = (
                target_orientation_from_action(
                    self.tilt, self.azimuth, action,
                    max_delta_tilt_deg=self.max_delta_tilt,
                    max_delta_azimuth_deg=self.max_delta_azimuth))
            if getattr(self, 'multirate_enabled', False):
                from mbpo.env.interval_physics import integrate_control_interval
                interval_result = integrate_control_interval(self, self.tilt, self.azimuth,
                    executed_delta_tilt, executed_delta_azimuth)
            self.tilt, self.azimuth = target_tilt, target_azimuth
            action_semantics = ACTION_SEMANTICS
'''
s = replace_once(s, old, new, f"{path}: Geometry10 step")
changes[path] = s


# 3. Shared astronomical baseline action encoder.
path = "mbpo/env/baseline_contract.py"
s = load(path)
s = replace_once(
    s,
    "    return action_for_target_orientation(env.tilt, env.azimuth, tilt, azimuth)\n",
    "    return action_for_target_orientation(\n"
    "        env.tilt, env.azimuth, tilt, azimuth,\n"
    "        max_delta_tilt_deg=env.max_delta_tilt,\n"
    "        max_delta_azimuth_deg=env.max_delta_azimuth)\n",
    f"{path}: astronomical action",
)
changes[path] = s


# 4. SAC resolved-MDP metadata.
path = "SAC_workspace/src/environment/environment.py"
s = load(path)
s = replace_once(
    s,
    "            'geometry10_command_slew_limits_active': source.observation_mode == 'geometry10',\n"
    "            'geometry10_command_slew_limits_deg_per_step': {\n"
    "                'tilt': float(value('max_delta_tilt')),\n"
    "                'azimuth': float(value('max_delta_azimuth')),\n"
    "            } if source.observation_mode == 'geometry10' else None,\n"
    "            'legacy_increment_limits_active': False,\n",
    "            'geometry10_relative_action_scales_active': source.observation_mode == 'geometry10',\n"
    "            'geometry10_relative_action_scales_deg_per_step': {\n"
    "                'tilt': float(value('max_delta_tilt')),\n"
    "                'azimuth': float(value('max_delta_azimuth')),\n"
    "            } if source.observation_mode == 'geometry10' else None,\n"
    "            'legacy_increment_limits_active': False,\n",
    f"{path}: resolved action metadata",
)
changes[path] = s


# 5. Native SB3 replay checkpoint compatibility.
# The agent checkpoint already carries ACTION_SEMANTICS, but the separately
# serialized SB3 replay buffer did not. Without this field, an old absolute-
# target replay could be loaded into a relative-increment policy silently.
path = "SB3_workspace/policy.py"
s = load(path)
s = replace_once(
    s,
    "        result = {'backend': BACKEND, 'native_pickle': archive.getvalue(), 'count': self.model.replay_buffer.size(), 'policy_observation_mode': self.observation_mode}\n",
    "        result = {'backend': BACKEND, 'action_semantics': ACTION_SEMANTICS,\n"
    "                  'native_pickle': archive.getvalue(), 'count': self.model.replay_buffer.size(),\n"
    "                  'policy_observation_mode': self.observation_mode}\n",
    f"{path}: replay action semantics metadata",
)
s = replace_once(
    s,
    "        if state.get('backend') != BACKEND or state.get('policy_observation_mode', 'geometry10') != self.observation_mode:\n",
    "        if (state.get('backend') != BACKEND or\n"
    "                state.get('action_semantics') != ACTION_SEMANTICS or\n"
    "                state.get('policy_observation_mode', 'geometry10') != self.observation_mode):\n",
    f"{path}: replay action semantics validation",
)
s = replace_once(
    s,
    "            raise ValueError('Incompatible native replay checkpoint or policy observation mode')\n",
    "            raise ValueError('Incompatible native replay action semantics or policy observation mode')\n",
    f"{path}: replay semantics error message",
)
changes[path] = s


# 6. Single-day diagnostics and critic action-surface reconstruction.
path = "PV_experiments/single_day.py"
s = load(path)
s = replace_once(
    s,
    "        elif method=='horizontal': a=action_for_target_orientation(u.tilt,u.azimuth,0.,pose[1])\n",
    "        elif method=='horizontal':\n"
    "            a=action_for_target_orientation(\n"
    "                u.tilt, u.azimuth, 0., pose[1],\n"
    "                max_delta_tilt_deg=u.max_delta_tilt,\n"
    "                max_delta_azimuth_deg=u.max_delta_azimuth)\n",
    f"{path}: horizontal baseline",
)
old = '''        if trace:
            state_for_q=policy_obs if method=='sac' else obs
            pair=(state_for_q.copy(),np.asarray(a).copy())
            if method=='sac' and getattr(agent,'observation_mode','geometry10')!='geometry10':
                states.append((*pair,float(obs[6])))
            else:
                states.append(pair)
'''
new = '''        if trace:
            state_for_q = policy_obs if method == 'sac' else obs
            states.append((
                state_for_q.copy(), np.asarray(a).copy(), float(obs[6]),
                float(u.tilt), float(u.azimuth),
                float(u.max_delta_tilt), float(u.max_delta_azimuth),
            ))
'''
s = replace_once(s, old, new, f"{path}: critic state capture")
old = '''def critic_grid(agent, states):
    """Native soft-Q action preference, not physical reward or optimality certificate."""
    import torch
    daylight=[i for i,row in enumerate(states) if (row[2] if len(row)==3 else row[0][6])<.5]
    if not daylight:return []
    indices=sorted(set(daylight[j] for j in np.linspace(0,len(daylight)-1,3,dtype=int)))
    vals=np.linspace(-1,1,25,dtype=np.float32)
    grid=np.stack(np.meshgrid(vals,vals,indexing='ij'),axis=-1).reshape(-1,2)
    rows=[]
    for i in indices:
        s,a=states[i][:2]; actions=np.vstack([grid,a]); obs=np.repeat(s[None,:],len(actions),axis=0)
        with torch.no_grad():
            q1,q2=agent.model.critic(torch.as_tensor(obs,device=agent.device),torch.as_tensor(actions,device=agent.device))
            q1=q1.cpu().numpy().ravel();q2=q2.cpu().numpy().ravel()
        if not np.isfinite(np.r_[q1,q2]).all():raise FloatingPointError('Nonfinite critic surface')
        for k,(b,g) in enumerate(actions):rows.append(dict(decision_step=i,actor_command=int(k==len(grid)),
            tilt_deg=float(45*(b+1)),azimuth_deg=float(180+135*g),q1=float(q1[k]),q2=float(q2[k]),min_q=float(min(q1[k],q2[k]))))
    return rows
'''
new = '''def critic_grid(agent, states):
    """Evaluate online twin-critic Q estimates on normalized actions and executed poses.

    This is min(Q1,Q2), not the entropy-adjusted SAC actor objective and not
    a physical optimality certificate.
    """
    import torch
    from mbpo.geometry10 import target_orientation_from_action

    daylight = [i for i, row in enumerate(states) if row[2] < 0.5]
    if not daylight:
        return []
    indices = sorted(set(daylight[j] for j in np.linspace(0, len(daylight)-1, 3, dtype=int)))
    vals = np.linspace(-1, 1, 25, dtype=np.float32)
    grid = np.stack(np.meshgrid(vals, vals, indexing='ij'), axis=-1).reshape(-1, 2)
    rows = []
    for i in indices:
        (state, actor_action, _solar_zenith_norm, current_tilt, current_azimuth,
         max_delta_tilt, max_delta_azimuth) = states[i]
        actions = np.vstack([grid, actor_action])
        observations = np.repeat(state[None, :], len(actions), axis=0)
        next_tilt, next_azimuth, delta_tilt, delta_azimuth = target_orientation_from_action(
            current_tilt, current_azimuth, actions,
            max_delta_tilt_deg=max_delta_tilt,
            max_delta_azimuth_deg=max_delta_azimuth)
        with torch.no_grad():
            q1, q2 = agent.model.critic(
                torch.as_tensor(observations, device=agent.device),
                torch.as_tensor(actions, device=agent.device))
            q1 = q1.cpu().numpy().ravel()
            q2 = q2.cpu().numpy().ravel()
        if not np.isfinite(np.r_[q1, q2]).all():
            raise FloatingPointError('Nonfinite critic surface')

        min_q = np.minimum(q1, q2)
        equivalence_groups = {}
        for k in range(len(actions)):
            key = (round(float(next_tilt[k]), 8), round(float(next_azimuth[k]), 8))
            equivalence_groups.setdefault(key, []).append(k)

        equivalence_metrics = {}
        for members in equivalence_groups.values():
            group_q = min_q[members]
            group_q1 = q1[members]
            group_q2 = q2[members]
            metrics = (
                len(members),
                float(group_q.max() - group_q.min()),
                float(group_q1.max() - group_q1.min()),
                float(group_q2.max() - group_q2.min()),
            )
            for k in members:
                equivalence_metrics[k] = metrics

        for k, (u_tilt, u_azimuth) in enumerate(actions):
            count, min_q_spread, q1_spread, q2_spread = equivalence_metrics[k]
            rows.append(dict(
                decision_step=i,
                actor_command=int(k == len(grid)),
                action_tilt=float(u_tilt),
                action_azimuth=float(u_azimuth),
                current_tilt_deg=float(current_tilt),
                current_azimuth_deg=float(current_azimuth),
                tilt_deg=float(next_tilt[k]),
                azimuth_deg=float(next_azimuth[k]),
                delta_tilt_deg=float(delta_tilt[k]),
                delta_azimuth_deg=float(delta_azimuth[k]),
                same_pose_command_count=int(count),
                same_pose_min_q_spread=min_q_spread,
                same_pose_q1_spread=q1_spread,
                same_pose_q2_spread=q2_spread,
                q1=float(q1[k]), q2=float(q2[k]), min_q=float(min_q[k]),
            ))
    return rows
'''
s = replace_once(s, old, new, f"{path}: critic grid")
changes[path] = s


# 6. Trajectory recorder: use the same normalized encoder/decoder.
path = "PV_experiments/representation/trajectories.py"
s = load(path)
s = replace_once(
    s,
    "                expected=action_for_target_orientation(\n"
    "                    previous[0],previous[1],float(target_tilt),float(target_azimuth))\n",
    "                expected=action_for_target_orientation(\n"
    "                    previous[0], previous[1], float(target_tilt), float(target_azimuth),\n"
    "                    max_delta_tilt_deg=u.max_delta_tilt,\n"
    "                    max_delta_azimuth_deg=u.max_delta_azimuth)\n",
    f"{path}: astronomical command",
)
s = replace_once(
    s,
    "        target_tilt,target_azimuth,expected_dt,expected_da=target_orientation_from_action(\n"
    "            previous[0],previous[1],a)\n",
    "        target_tilt,target_azimuth,expected_dt,expected_da=target_orientation_from_action(\n"
    "            previous[0], previous[1], a,\n"
    "            max_delta_tilt_deg=u.max_delta_tilt,\n"
    "            max_delta_azimuth_deg=u.max_delta_azimuth)\n",
    f"{path}: action decoder",
)
s = replace_once(
    s,
    "        # Boundary targets are reached by finite-rate motion. Maximum travel\n"
    "        # 90/tilt_rate + 270/azimuth_rate fits the five-minute interval.\n",
    "        # Relative actions are bounded by the configured per-step movement\n"
    "        # scales; their sequential actuator time must fit the control interval.\n",
    f"{path}: actuator comment",
)
changes[path] = s


# 7. Two-day critic heatmap: aggregate duplicate physical-pose bins at end stops.
path = "two_day_sac_test/two_day_sac_plot.py"
s = load(path)
s = replace_once(
    s,
    '            pivot = grid.pivot(index="tilt_deg", columns="azimuth_deg", values="min_q").sort_index()\n',
    '            pivot = grid.pivot_table(\n'
    '                index="tilt_deg", columns="azimuth_deg", values="min_q",\n'
    '                aggfunc="mean",\n'
    '            ).sort_index()\n',
    f"{path}: critic heatmap pivot",
)
changes[path] = s


# 8. Regression tests. These are whole-file replacements from the new contract,
#    rather than the malformed LCS hunks in the old patch.
path = "SB3_workspace/tests/test_geometry10_action_slew.py"
load(path)
changes[path] = '''import numpy as np
import pytest

from mbpo.geometry10 import (
    action_for_target_orientation,
    build,
    pose_transition,
    requested_delta_from_action,
    target_orientation_from_action,
)


def test_normalized_relative_action_maps_directly_to_physical_increment():
    pose = target_orientation_from_action(
        30.0, 180.0, np.array([0.5, -0.25], dtype=np.float32),
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    assert pose == pytest.approx((32.5, 177.5, 2.5, -2.5))


def test_zero_action_is_a_pose_independent_hold_command():
    for tilt, azimuth in ((30.0, 180.0), (89.0, 314.0), (1.0, 46.0), (45.0, 45.0)):
        pose = target_orientation_from_action(tilt, azimuth, np.zeros(2))
        assert pose == pytest.approx((tilt, azimuth, 0.0, 0.0))


def test_relative_action_clips_only_motion_blocked_by_mechanical_end_stops():
    pose = target_orientation_from_action(
        89.0, 314.0, np.array([1.0, 1.0]),
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    assert pose == pytest.approx((90.0, 315.0, 1.0, 1.0))

    pose = target_orientation_from_action(
        1.0, 46.0, np.array([-1.0, -1.0]),
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    assert pose == pytest.approx((0.0, 45.0, -1.0, -1.0))


def test_target_encoder_returns_normalized_reachable_movement():
    action = action_for_target_orientation(
        30.0, 180.0, 32.5, 185.0,
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    np.testing.assert_allclose(action, [0.5, 0.5], atol=1e-12)

    pose = target_orientation_from_action(
        30.0, 180.0, action,
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    assert pose == pytest.approx((32.5, 185.0, 2.5, 5.0))

    distant = action_for_target_orientation(
        30.0, 180.0, 72.0, 315.0,
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    np.testing.assert_allclose(distant, [1.0, 1.0], atol=1e-12)


def test_requested_increment_is_distinct_from_executed_increment_at_end_stop():
    requested = requested_delta_from_action(
        np.array([1.0, 1.0]),
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    np.testing.assert_allclose(requested, [5.0, 10.0], atol=1e-12)

    executed = target_orientation_from_action(
        89.0, 314.0, [1.0, 1.0],
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    assert executed == pytest.approx((90.0, 315.0, 1.0, 1.0))


def test_pose_transition_uses_the_same_relative_action_mapping():
    state = build(100.0, 40.0, 20.0, 30.0, 180.0, 60.0, 100.0, 1.0)
    result = pose_transition(
        state[None, :], np.array([[1.0, 1.0]], dtype=np.float32), 195,
        max_delta_tilt_deg=5.0, max_delta_azimuth_deg=10.0)
    new_tilt, new_azimuth, _tau, d_tilt, d_azimuth, _done = result
    assert float(new_tilt[0]) * 90.0 == pytest.approx(35.0)
    assert float(d_tilt[0]) == pytest.approx(5.0)
    assert float(d_azimuth[0]) == pytest.approx(10.0)
    decoded = np.rad2deg(np.arctan2(new_azimuth[0, 0], new_azimuth[0, 1])) % 360.0
    assert decoded == pytest.approx(190.0)


def test_relative_parameterization_preserves_the_old_reachable_pose_set():
    rng = np.random.default_rng(20261213)
    for current_tilt, current_azimuth in ((30.0, 180.0), (89.0, 314.0), (1.0, 46.0), (45.0, 315.0)):
        for old_action in rng.uniform(-1.0, 1.0, size=(100, 2)):
            old_requested_tilt = 45.0 * (old_action[0] + 1.0)
            old_requested_azimuth = 180.0 + 135.0 * old_action[1]
            old_next_tilt = np.clip(
                current_tilt + np.clip(old_requested_tilt - current_tilt, -5.0, 5.0),
                0.0, 90.0)
            old_next_azimuth = np.clip(
                current_azimuth + np.clip(old_requested_azimuth - current_azimuth, -10.0, 10.0),
                45.0, 315.0)
            relative_action = np.array([
                (old_next_tilt - current_tilt) / 5.0,
                (old_next_azimuth - current_azimuth) / 10.0,
            ])
            new_pose = target_orientation_from_action(
                current_tilt, current_azimuth, relative_action)
            np.testing.assert_allclose(
                new_pose[:2], [old_next_tilt, old_next_azimuth], atol=1e-10, rtol=0.0)


def test_interior_action_grid_has_no_redundant_executed_poses():
    values = np.linspace(-1.0, 1.0, 25)
    actions = np.stack(np.meshgrid(values, values, indexing="ij"), axis=-1).reshape(-1, 2)
    next_tilt, next_azimuth, _, _ = target_orientation_from_action(30.0, 180.0, actions)
    poses = np.column_stack((next_tilt, next_azimuth))
    assert np.unique(np.round(poses, decimals=8), axis=0).shape[0] == len(actions)


def test_invalid_command_scale_is_rejected():
    with pytest.raises(ValueError, match="max_delta_tilt_deg"):
        target_orientation_from_action(
            30.0, 180.0, [0.0, 0.0], max_delta_tilt_deg=0.0)


def test_reversal_diagnostic_ignores_subthreshold_steps_without_losing_direction():
    from mbpo.env.tracking_diagnostics import motion_diagnostics

    base = {
        "solar_zenith_deg": 45.0,
        "solar_azimuth_deg": 180.0,
        "tilt": 30.0,
        "azimuth": 180.0,
        "dni_wm2": 0.0,
        "delta_azimuth_deg": 0.0,
    }
    infos = [
        {**base, "delta_tilt_deg": 2.0},
        {**base, "delta_tilt_deg": 0.2},
        {**base, "delta_tilt_deg": -2.0},
    ]
    metrics = motion_diagnostics(infos, reversal_threshold_deg=1.0)
    assert metrics["tilt_direction_reversals"] == 1
    assert metrics["azimuth_direction_reversals"] == 0
    assert metrics["tilt_travel_deg"] == pytest.approx(4.2)
'''

# Extend the generated SB3 action-contract tests with the mechanical pose-domain
# and per-axis scale invariants. A circular 359-degree encoding is not a valid
# Geometry10 panel pose because the physical azimuth axis is bounded to 45..315.
_test_path = "SB3_workspace/tests/test_geometry10_action_slew.py"
_test = changes[_test_path]
_test = replace_once(
    _test,
    "    requested_delta_from_action,\n",
    "    requested_delta_from_action,\n    decode_panel_azimuth,\n",
    f"{_test_path}: decode helper import",
)
_test = replace_once(
    _test,
    "def test_invalid_command_scale_is_rejected():\n",
    "def test_custom_action_scales_are_respected():\n"
    "    action = action_for_target_orientation(30.0, 180.0, 32.0, 176.0,\n"
    "        max_delta_tilt_deg=4.0, max_delta_azimuth_deg=8.0)\n"
    "    np.testing.assert_allclose(action, [0.5, -0.5], atol=1e-12)\n"
    "    pose = target_orientation_from_action(30.0, 180.0, action,\n"
    "        max_delta_tilt_deg=4.0, max_delta_azimuth_deg=8.0)\n"
    "    assert pose == pytest.approx((32.0, 176.0, 2.0, -4.0))\n\n\n"
    "def test_geometry10_build_rejects_panel_azimuth_outside_mechanical_bounds():\n"
    "    with pytest.raises(ValueError, match='panel pose outside bounded mechanical domain'):\n"
    "        build(100.0, 40.0, 20.0, 30.0, 359.0, 60.0, 100.0, 1.0)\n"
    "    for panel_azimuth in (45.0, 315.0):\n"
    "        state = build(100.0, 40.0, 20.0, 30.0, panel_azimuth, 60.0, 100.0, 1.0)\n"
    "        assert float(decode_panel_azimuth(state[4:6])) == pytest.approx(panel_azimuth, abs=2e-5)\n\n\n"
    "def test_invalid_command_scale_is_rejected():\n",
    f"{_test_path}: generated action regression tests",
)
changes[_test_path] = _test

path = "geometry10_tests/test_target_action_integration.py"
s = load(path)
old = '''def test_inverse_and_domain():
    action = action_for_target_orientation(30., 315., 72., 45.)
    tilt, az, dt, da = target_orientation_from_action(30., 315., action)
    np.testing.assert_allclose([tilt, az, dt, da], [72., 45., 42., -270.], atol=2e-6)
    for invalid in ([0., np.nan], [1.001, 0.], [0.]):
        with pytest.raises(ValueError):
            target_orientation_from_action(30., 315., invalid)
'''
new = '''def test_relative_encoder_and_decoder_cover_only_the_next_step_reachable_pose():
    action = action_for_target_orientation(30., 315., 35., 305.)
    np.testing.assert_allclose(action, [1., -1.], atol=2e-6)
    tilt, az, dt, da = target_orientation_from_action(30., 315., action)
    np.testing.assert_allclose([tilt, az, dt, da], [35., 305., 5., -10.], atol=2e-6)

    # A distant physical target requests the maximum movement toward it,
    # rather than encoding an unreachable global target.
    distant = action_for_target_orientation(30., 315., 72., 45.)
    np.testing.assert_allclose(distant, [1., -1.], atol=2e-6)

    for invalid in ([0., np.nan], [1.001, 0.], [0.]):
        with pytest.raises(ValueError):
            target_orientation_from_action(30., 315., invalid)
'''
s = replace_once(s, old, new, f"{path}: inverse/domain test")
changes[path] = s

path = "tests/test_instantaneous_action_contract.py"
load(path)
changes[path] = '''from __future__ import annotations

import unittest
import numpy as np

from mbpo.geometry10 import (
    ACTION_SEMANTICS,
    action_for_target_orientation,
    build,
    hold_action,
    pose_transition,
    target_orientation_from_action,
)


class RelativeActionContractTests(unittest.TestCase):
    def test_action_contract_identifier(self):
        self.assertEqual(
            ACTION_SEMANTICS,
            "geometry10_normalized_relative_increment_bounded_v1",
        )

    def test_zero_action_is_a_hold_at_any_pose(self):
        for tilt, azimuth in ((30.0, 180.0), (89.0, 314.0), (1.0, 46.0)):
            next_tilt, next_azimuth, dtilt, dazimuth = target_orientation_from_action(
                tilt, azimuth, [0.0, 0.0]
            )
            self.assertAlmostEqual(next_tilt, tilt)
            self.assertAlmostEqual(next_azimuth, azimuth)
            self.assertAlmostEqual(dtilt, 0.0)
            self.assertAlmostEqual(dazimuth, 0.0)

    def test_hold_action_is_zero_and_pose_independent(self):
        np.testing.assert_allclose(hold_action(30.0, 180.0), [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(hold_action(89.0, 314.0), [0.0, 0.0], atol=1e-12)

    def test_signed_relative_movement_and_no_azimuth_wrap(self):
        pose = target_orientation_from_action(30.0, 180.0, [0.5, -0.25])
        self.assertAlmostEqual(pose[0], 32.5)
        self.assertAlmostEqual(pose[1], 177.5)
        self.assertAlmostEqual(pose[2], 2.5)
        self.assertAlmostEqual(pose[3], -2.5)

        upper = target_orientation_from_action(30.0, 314.0, [0.0, 1.0])
        self.assertAlmostEqual(upper[1], 315.0)
        self.assertAlmostEqual(upper[3], 1.0)

    def test_target_encoder_is_inverse_on_the_reachable_interior(self):
        action = action_for_target_orientation(30.0, 180.0, 32.5, 185.0)
        np.testing.assert_allclose(action, [0.5, 0.5], atol=1e-12)
        tilt, azimuth, dtilt, dazimuth = target_orientation_from_action(
            30.0, 180.0, action
        )
        self.assertAlmostEqual(tilt, 32.5)
        self.assertAlmostEqual(azimuth, 185.0)
        self.assertAlmostEqual(dtilt, 2.5)
        self.assertAlmostEqual(dazimuth, 5.0)

    def test_geometry10_pose_transition_uses_relative_mapping(self):
        state = build(500.0, 100.0, 100.0, 30.0, 180.0, 40.0, 100.0, 1.0)
        result = pose_transition(state[None, :], [[0.0, 0.0]], 195)
        self.assertAlmostEqual(float(result[0][0]), 30.0 / 90.0, places=6)
        self.assertAlmostEqual(float(result[2][0]), 194.0 / 195.0, places=8)
        self.assertFalse(bool(result[5][0]))

    def test_terminal_clock_is_unchanged(self):
        state = build(500.0, 100.0, 100.0, 30.0, 180.0, 40.0, 100.0, 1.0 / 195.0)
        result = pose_transition(state[None, :], [[-1.0, 1.0]], 195)
        self.assertTrue(bool(result[5][0]))
        self.assertAlmostEqual(float(result[2][0]), 0.0)

    def test_invalid_actions_are_rejected_not_clipped(self):
        for action in ([1.0001, 0.0], [0.0, float("nan")]):
            with self.assertRaises(ValueError):
                target_orientation_from_action(30.0, 180.0, action)

    def test_irradiance_normalization_is_unchanged(self):
        state = build(2001.0, 100.0, 100.0, 30.0, 180.0, 40.0, 100.0, 1.0)
        self.assertEqual(float(state[0]), 1.0)
        with self.assertRaises(ValueError):
            build(100.0, 100.0, 2001.0, 30.0, 180.0, 40.0, 100.0, 1.0)


if __name__ == "__main__":
    unittest.main()
'''

# Native SB3 regression assertions must use the new relative action contract.
# Keep this test module, but execute only its SAC tests below; MBPO tests in the
# same file are not part of this patch's validation scope.
path = "SB3_workspace/tests/test_native_runtime.py"
s = load(path)
old_reward_assert = "    assert np.allclose(b.rewards[:3,0], [100*(.01-actuator_movement_cost_kwh(float((b.next_observations[i,0,3]-b.observations[i,0,3])*90), float(135*b.actions[i,0,1]+180 - (np.degrees(np.arctan2(float(b.observations[i,0,4]),float(b.observations[i,0,5]))) % 360)))) for i in range(3)], atol=2e-6)\n"
new_reward_assert = (
    "    from mbpo.geometry10 import decode_panel_azimuth, PANEL_AZ\n"
    "    expected_rewards = []\n"
    "    for i in range(3):\n"
    "        delta_tilt = float((b.next_observations[i,0,3] - b.observations[i,0,3]) * 90.0)\n"
    "        old_azimuth = float(decode_panel_azimuth(b.observations[i,0,PANEL_AZ]))\n"
    "        new_azimuth = float(decode_panel_azimuth(b.next_observations[i,0,PANEL_AZ]))\n"
    "        delta_azimuth = new_azimuth - old_azimuth\n"
    "        expected_rewards.append(100 * (.01 - actuator_movement_cost_kwh(delta_tilt, delta_azimuth)))\n"
    "    assert np.allclose(b.rewards[:3,0], expected_rewards, atol=2e-6)\n"
)
s = replace_once(s, old_reward_assert, new_reward_assert,
                 f"{path}: relative-action movement-cost assertion")
s = replace_once(
    s,
    "    # A full-domain command requires 195 s of sequential motion, within 300 s.\n"
    "    assert np.isclose(90./1.5 + 270./2., 195.)\n"
    "    assert 195. <= 300.\n",
    "    # One normalized relative action is bounded to 5 degrees tilt and\n"
    "    # 10 degrees azimuth; sequential actuator time fits the 300 s interval.\n"
    "    max_relative_seconds = 5. / 1.5 + 10. / 2.\n"
    "    assert np.isclose(max_relative_seconds, 8.333333333333334)\n"
    "    assert max_relative_seconds <= 300.\n",
    f"{path}: relative action feasibility assertion",
)
s = replace_once(
    s,
    "    e2,b=make(start=4);b.load_state_dict(archive);b.load_replay_state(replay)\n",
    "    e2,b=make(start=4);b.load_state_dict(archive)\n"
    "    legacy_replay = dict(replay); legacy_replay.pop('action_semantics', None)\n"
    "    with pytest.raises(ValueError, match='action semantics'):\n"
    "        b.load_replay_state(legacy_replay)\n"
    "    b.load_replay_state(replay)\n",
    f"{path}: old replay rejection test",
)
changes[path] = s


# Ensure every planned source compiles before writing anything.
for path, updated in changes.items():
    if not updated.endswith("\n"):
        changes[path] = updated + "\n"
    if path.endswith(".py"):
        compile(changes[path], path, "exec")

# Generate a standard unified diff from exact local source files.
patch_parts: list[str] = []
for path in sorted(changes):
    before = originals[path].decode("utf-8")
    after = changes[path]
    diff = list(difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
        n=3,
    ))
    if diff:
        patch_parts.append(f"diff --git a/{path} b/{path}\n")
        patch_parts.extend(diff)

patch_text = "".join(patch_parts)
patch_path = ROOT / "sac_relative_actions_v4_1.patch"
patch_path.write_text(patch_text, encoding="utf-8", newline="\n")
print(f"Generated {patch_path.name}: {len(patch_text)} characters; {len(changes)} files.")

print("Checking regenerated patch against this exact working tree...")
run(["git", "apply", "--check", "--whitespace=error", str(patch_path)])
print("Applying regenerated patch...")
run(["git", "apply", "--whitespace=error", str(patch_path)])

try:
    print("Compiling changed Python modules...")
    run([
        sys.executable, "-m", "compileall", "-q",
        "mbpo/geometry10.py",
        "mbpo/env/pv_tracking.py",
        "mbpo/env/baseline_contract.py",
        "SAC_workspace/src/environment/environment.py",
        "SAC_workspace/tests/test_real_pv_parity.py",
        "SB3_workspace/policy.py",
        "PV_experiments/single_day.py",
        "PV_experiments/representation/trajectories.py",
        "two_day_sac_test/two_day_sac_plot.py",
        "SB3_workspace/tests/test_geometry10_action_slew.py",
        "geometry10_tests/test_target_action_integration.py",
        "SB3_workspace/tests/test_native_runtime.py",
        "tests/test_instantaneous_action_contract.py",
    ])
    print("Running focused regression tests...")
    run([
        sys.executable, "-m", "pytest", "-q",
        "SB3_workspace/tests/test_geometry10_action_slew.py",
        "tests/test_instantaneous_action_contract.py",
        "geometry10_tests/test_target_action_integration.py::test_relative_encoder_and_decoder_cover_only_the_next_step_reachable_pose",
        "geometry10_tests/test_target_action_integration.py::test_replay_rejects_checkpoint_without_action_semantics",
        "SB3_workspace/tests/test_native_runtime.py::test_gymnasium_contract_and_native_learning",
        "SB3_workspace/tests/test_native_runtime.py::test_native_target_update_and_gradient_isolation",
        "SB3_workspace/tests/test_native_runtime.py::test_training_diagnostics_are_read_only_and_finite",
        "SB3_workspace/tests/test_native_runtime.py::test_checkpoint_resume_replays_native_auto_reset",
        "SB3_workspace/tests/test_native_runtime.py::test_linear_angle_movement_cost_is_sample_time_invariant",
        "SB3_workspace/tests/test_weather_gru.py",
        "SB3_workspace/tests/test_thermal6_solar_relative_mode.py::test_native_actor_critic_terminal_replay_and_cross_mode_rejection",
        "SAC_workspace/tests/test_real_pv_parity.py",
    ])
except Exception:
    print("Validation failed; restoring every modified source file.", file=sys.stderr)
    for path, raw in originals.items():
        (ROOT / path).write_bytes(raw)
    raise

print()
print("SUCCESS: v4.1 patch applied and SAC-focused tests passed.")
print("Review with: git diff --stat && git diff")
print("Generated patch: sac_relative_actions_v4_1.patch")
print("No SAC training was started.")
print("Do not resume old checkpoints or replay buffers with the new action semantics.")
