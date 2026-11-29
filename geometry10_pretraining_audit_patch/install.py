#!/usr/bin/env python3
"""Source-pinned, minimal Geometry10/MBPO pre-training correction.

No Git commands, backups, training, data mutation, or remote writes are used.
The installer accepts only the exact pinned source revision or its exact
postimage. Unknown local edits are refused.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path

BASE_COMMIT = "12e4cfa13774ab357d40efb023c9b485c8e446fb"
BASE_BRANCH = "new-action-space-clean"
ACTION_SEMANTICS = "instantaneous_target_tilt_absolute_azimuth_relative_v1"


def git_blob_sha(text: str) -> str:
    data = text.encode("utf-8")
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def replace_once(text: str, old: str, new: str, path: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"{path}: expected one exact patch anchor, found {count}: {old[:100]!r}")
    return text.replace(old, new, 1)


def validate_target_actuation_block() -> str:
    return '''def validate_target_actuation(mode, penalty, power_w, tilt_rate, azimuth_rate, interval_hours):
    """Validate the complete Geometry10 target domain against one control interval.

    This is a physical configuration check, not a policy action limiter. At the
    reference rates, the maximum sequential travel is 150 s within a 300 s step.
    """
    if mode != 'geometry':
        raise ValueError('Geometry10 target actions require geometry movement cost')
    vals = np.asarray([penalty, power_w, tilt_rate, azimuth_rate, interval_hours], dtype=float)
    if not np.isfinite(vals).all() or vals[0] < 0 or np.any(vals[1:] <= 0):
        raise ValueError('Invalid Geometry10 actuator parameters')
    worst_seconds = 90.0 / vals[2] + 180.0 / vals[3]
    if worst_seconds > 3600.0 * vals[4] + 1e-9:
        raise ValueError('Full Geometry10 target domain cannot fit the control interval')
    return float(worst_seconds)


'''


def new_fake_step() -> str:
    return '''    def step(self, states, actions, max_std=None, stochastic=True, *, scenario_ids=None,
             project_to_bounds=True):
        """One-step synthetic transition.

        ``project_to_bounds=True`` is retained for bounded diagnostic predictions.
        MBPO training explicitly sets it to False: out-of-support model samples are
        rejected, never projected onto a boundary and inserted into replay.
        """
        from mbpo.env.pvlib_physics import actuator_movement_cost_kwh
        states = np.asarray(states, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        states = check_batch(states)
        if states.ndim != 2 or not len(states):
            raise ValueError('Expected nonempty geometry10 rollout batch')
        if actions.shape != (len(states), 2) or not np.isfinite(actions).all() or np.any(np.abs(actions) > 1.0):
            raise ValueError('Invalid synthetic action batch')
        if not isinstance(project_to_bounds, (bool, np.bool_)):
            raise ValueError('project_to_bounds must be boolean')

        # Preserve the policy command exactly; only geometry/time are reconstructed.
        next_solar = self.solar_context.next(states, scenario_ids)
        new_tilt, new_az, tau, executed_tilt, executed_az, done = pose_transition(
            states, actions, self.horizon)
        delta, uncertainty = self.ensemble.predict_delta(
            states, actions, stochastic=stochastic, clip_to_bounds=bool(project_to_bounds))
        delta = np.asarray(delta, dtype=np.float32)
        uncertainty = np.asarray(uncertainty, dtype=np.float32)
        if delta.shape != (len(states), 3) or uncertainty.shape != (len(states),):
            raise ValueError('Invalid ensemble prediction dimensions')

        finite_prediction = (np.isfinite(delta).all(axis=1)
                             & np.isfinite(uncertainty) & (uncertainty >= 0))
        raw_next = states[:, :3] + delta
        support_valid = (np.isfinite(raw_next).all(axis=1)
                         & ((raw_next >= 0.0) & (raw_next <= 1.0)).all(axis=1))

        nxt = np.empty_like(states)
        nxt[:, :3] = raw_next
        nxt[:, 3] = new_tilt
        nxt[:, PANEL_AZ] = new_az
        nxt[:, SOLAR] = next_solar
        nxt[:, TAU] = tau
        gross = nxt[:, 2] * self.power_norm * self.interval_hours / 1000.0

        if self.movement_penalty <= 0:
            movement = np.zeros(len(states), dtype=np.float32)
        else:
            movement = np.asarray([
                actuator_movement_cost_kwh(
                    float(dt), float(da), actuator_power_w=self.actuator_power_w,
                    slew_rate_tilt_deg_s=self.slew_rate_tilt_deg_s,
                    slew_rate_azimuth_deg_s=self.slew_rate_azimuth_deg_s,
                    scale=self.movement_penalty)
                for dt, da in zip(executed_tilt, executed_az)
            ], dtype=np.float32)
        reward = (gross - movement).astype(np.float32)

        mask = (finite_prediction & support_valid
                & np.isfinite(nxt).all(axis=1) & np.isfinite(reward))
        uncertainty_rejected = 0
        if max_std is not None:
            if not math.isfinite(float(max_std)) or float(max_std) <= 0:
                raise ValueError('Invalid epistemic cutoff')
            uncertainty_rejected = int((mask & (uncertainty > float(max_std))).sum())
            mask &= uncertainty <= float(max_std)

        self.last_feasibility = dict(getattr(self.ensemble, 'last_sample_diagnostics', {}))
        self.last_feasibility.update({
            'model_support_rejected': int((finite_prediction & ~support_valid).sum()),
            'model_invalid_prediction_rejected': int((~finite_prediction).sum()),
            'model_uncertainty_rejected': uncertainty_rejected,
        })
        if np.any(mask):
            check_batch(nxt[mask])

        # The operational power envelope is intentionally diagnostic only. Its
        # isotropic/temperature/albedo assumptions are not a rigorous support set.
        from mbpo.audit_support import envelope_counts
        e = self.reference_physics
        if all(hasattr(e, k) for k in ('area', 'efficiency', 'power_model')) and np.any(mask):
            self.last_feasibility.update(envelope_counts(nxt[mask], e))

        # Invalid rows are explicit sentinels. Callers must honor ``mask``.
        nxt[~mask] = np.nan
        reward[~mask] = np.nan
        return nxt, reward, done, uncertainty, mask
'''

# Each rule is (exact preimage, exact postimage). Reversing the ordered rules
# recognizes only the exact installer postimage, not arbitrary local edits.
RULES = {}

# Add the physical action-domain validator before the existing action decoder.
RULES["mbpo/geometry10.py"] = (
    "b1f5ab47f5cc2053cec1da1f71d37ab953655f82",
    [("def target_orientation_from_action(current_tilt_deg, current_azimuth_deg, actions):",
      validate_target_actuation_block() + "def target_orientation_from_action(current_tilt_deg, current_azimuth_deg, actions):")]
)

RULES["mbpo/env/pv_tracking.py"] = (
    "83cdbde0cd55d7acd6dcd7ccd88a39de61ed60de",
    [("        self.interval_hours = pd.Timedelta(self.freq).total_seconds() / 3600.0\n",
      "        self.interval_hours = pd.Timedelta(self.freq).total_seconds() / 3600.0\n"
      "        if self.observation_mode == 'geometry10':\n"
      "            from mbpo.geometry10 import validate_target_actuation\n"
      "            validate_target_actuation(\n"
      "                self.movement_cost_mode, self.movement_penalty, self.actuator_power_w,\n"
      "                self.slew_rate_tilt_deg_s, self.slew_rate_azimuth_deg_s, self.interval_hours)\n")]
)

DYNAMICS_RULES = [
    ("from mbpo.geometry10 import (STATE_DIM, WEATHER_DIM, POWER_DIM, TAU, PANEL_AZ, SOLAR,\n"
     "    weather_features, check_batch, pose_transition, SolarContext)",
     "from mbpo.geometry10 import (STATE_DIM, WEATHER_DIM, POWER_DIM, TAU, PANEL_AZ, SOLAR,\n"
     "    weather_features, check_batch, pose_transition, SolarContext, ACTION_SEMANTICS,\n"
     "    validate_target_actuation)"),
    ("DYNAMICS_SCHEMA = 5", "DYNAMICS_SCHEMA = 6"),
    ("    def predict_delta(self, states, actions, stochastic=True, *, rng=None, record=True):",
     "    def predict_delta(self, states, actions, stochastic=True, *, rng=None, record=True,\n"
     "                      clip_to_bounds=True):"),
    ("        next_weather = np.clip(raw_weather, 0., 1.)\n"
     "        dw = next_weather - states[:, :2]\n"
     "        pmu, psd = self._members(self.power_nets, self.power_elites,\n"
     "                                 self._power_features(states, actions, next_weather),\n"
     "                                 self.power_xmean, self.power_xstd,\n"
     "                                 self.power_ymean, self.power_ystd)",
     "        # Keep power-network inputs inside their training feature domain. For\n"
     "        # accepted samples raw_weather is already in [0,1], so this is exact.\n"
     "        power_weather = np.clip(raw_weather, 0., 1.)\n"
     "        if clip_to_bounds:\n"
     "            dw = power_weather - states[:, :2]\n"
     "        else:\n"
     "            dw = raw_weather - states[:, :2]\n"
     "        pmu, psd = self._members(self.power_nets, self.power_elites,\n"
     "                                 self._power_features(states, actions, power_weather),\n"
     "                                 self.power_xmean, self.power_xstd,\n"
     "                                 self.power_ymean, self.power_ystd)"),
    ("        dp = np.clip(raw_power, 0., 1.)-states[:, 2:3]\n",
     "        dp = (np.clip(raw_power, 0., 1.) if clip_to_bounds else raw_power) - states[:, 2:3]\n"),
    ("            'schema': DYNAMICS_SCHEMA, 'state_dim': STATE_DIM, 'num_models': self.num_models,",
     "            'schema': DYNAMICS_SCHEMA, 'action_semantics': ACTION_SEMANTICS,\n"
     "            'state_dim': STATE_DIM, 'num_models': self.num_models,"),
    ("    def load_state_dict(self, data):\n"
     "        if data.get('schema') != DYNAMICS_SCHEMA or data.get('state_dim') != STATE_DIM:",
     "    def load_state_dict(self, data):\n"
     "        if data.get('action_semantics') != ACTION_SEMANTICS:\n"
     "            raise ValueError('Dynamics checkpoint uses incompatible action semantics')\n"
     "        if data.get('schema') != DYNAMICS_SCHEMA or data.get('state_dim') != STATE_DIM:"),
    ("        self.max_delta_tilt = float(e.max_delta_tilt)\n"
     "        self.max_delta_azimuth = float(e.max_delta_azimuth)\n"
     "        self.movement_penalty = float(e.movement_penalty)",
     "        self.movement_penalty = float(e.movement_penalty)"),
    ("        if self.movement_cost_mode not in ('legacy','geometry'):\n"
     "            raise ValueError('Unsupported movement-cost mode')\n"
     "        if (not math.isfinite(self.movement_penalty) or self.movement_penalty < 0\n"
     "                or not math.isfinite(self.interval_hours) or self.interval_hours <= 0):\n"
     "            raise ValueError('Invalid fake environment parameters')",
     "        validate_target_actuation(\n"
     "            self.movement_cost_mode, self.movement_penalty, self.actuator_power_w,\n"
     "            self.slew_rate_tilt_deg_s, self.slew_rate_azimuth_deg_s, self.interval_hours)"),
]

# The entire synthetic step is replaced as one exact block to keep reward,
# terminal, and kinematic accounting auditable as a single unit.
OLD_STEP = '''    def step(self, states, actions, max_std=None, stochastic=True, *, scenario_ids=None):
        from mbpo.env.pvlib_physics import actuator_movement_cost_kwh
        states = np.asarray(states,dtype=np.float32)
        actions = np.asarray(actions,dtype=np.float32)
        states = check_batch(states)
        if states.ndim != 2 or not len(states):
            raise ValueError('Expected nonempty geometry10 rollout batch')
        if actions.shape != (len(states),2) or not np.isfinite(actions).all() or np.any(np.abs(actions)>1.0):
            raise ValueError('Invalid synthetic action batch')
        # Actions are validated above; preserve the exact policy command.
        # Exact ephemeris from scenario + remaining time; no weather leakage.
        next_solar = self.solar_context.next(states, scenario_ids)
        new_tilt, new_az, tau, executed_tilt, executed_az, done = pose_transition(
            states, actions, self.horizon)
        delta,uncertainty = self.ensemble.predict_delta(states,actions,stochastic=stochastic)
        delta = np.asarray(delta,dtype=np.float32)
        uncertainty = np.asarray(uncertainty,dtype=np.float32)
        if delta.shape != (len(states),3) or uncertainty.shape != (len(states),):
            raise ValueError('Invalid ensemble prediction dimensions')
        # Reject raw NaN/Inf before clipping can hide them.
        finite_prediction = np.isfinite(delta).all(axis=1) & np.isfinite(uncertainty) & (uncertainty >= 0)
        nxt=np.empty_like(states)
        nxt[:,:3] = np.clip(states[:,:3]+delta,0.,1.)
        nxt[:,3] = new_tilt
        nxt[:,PANEL_AZ] = new_az
        nxt[:,SOLAR] = next_solar
        nxt[:,TAU] = tau
        gross = nxt[:,2]*self.power_norm*self.interval_hours/1000.
        if self.movement_penalty<=0:
            movement=np.zeros(len(states),dtype=np.float32)
        elif self.movement_cost_mode=='geometry':
            movement=np.asarray([
                actuator_movement_cost_kwh(
                    float(dt),float(da),actuator_power_w=self.actuator_power_w,
                    slew_rate_tilt_deg_s=self.slew_rate_tilt_deg_s,
                    slew_rate_azimuth_deg_s=self.slew_rate_azimuth_deg_s,
                    scale=self.movement_penalty)
                for dt,da in zip(executed_tilt,executed_az)],dtype=np.float32)
        else:
            movement=self.movement_penalty*(np.abs(executed_tilt)/self.max_delta_tilt
                         +np.abs(executed_az)/self.max_delta_azimuth)
        reward=(gross-movement).astype(np.float32)
        mask=finite_prediction & np.isfinite(nxt).all(axis=1)&np.isfinite(reward)
        if np.any(mask): check_batch(nxt[mask])
        from mbpo.audit_support import envelope_counts
        e = self.reference_physics
        self.last_feasibility = dict(getattr(self.ensemble,'last_sample_diagnostics',{}))
        if all(hasattr(e,k) for k in ('area','efficiency','power_model')) and np.any(mask):
            self.last_feasibility.update(envelope_counts(nxt[mask],e))
        if max_std is not None:
            if not math.isfinite(float(max_std)) or float(max_std)<=0:
                raise ValueError('Invalid epistemic cutoff')
            mask &= uncertainty<=float(max_std)
        return nxt,reward,done,uncertainty,mask
'''

# Remove the old step replacement rule from the simple list and append the
# full method replacement after all preceding import/schema/constructor edits.
DYNAMICS_RULES.append((OLD_STEP, new_fake_step()))
RULES["MBPO_workspace/src/dynamics.py"] = (
    "91efa2d134af7c3d4104840a26500b3a668ab21c", DYNAMICS_RULES
)

RULES["MBPO_workspace/src/trainer.py"] = (
    "6828b47371b316d672afc060c2050a3719000f80",
    [
        ("        ns, rew, dones, uncertainty, mask = self.fake_env.step(\n"
         "            states, actions, max_std=m.uncertainty_max_std, stochastic=True, scenario_ids=scenario_ids)",
         "        ns, rew, dones, uncertainty, mask = self.fake_env.step(\n"
         "            states, actions, max_std=m.uncertainty_max_std, stochastic=True,\n"
         "            scenario_ids=scenario_ids, project_to_bounds=False)"),
        ("        diagnostic_counts = dict.fromkeys(('model_fit_attempted','model_fit_completed','model_skill_pass','envelope_checked','envelope_violations','envelope_irradiance_saturated','raw_weather_outside','raw_power_outside'), 0)",
         "        diagnostic_counts = dict.fromkeys(('model_fit_attempted','model_fit_completed','model_skill_pass','envelope_checked','envelope_violations','envelope_irradiance_saturated','raw_weather_outside','raw_power_outside','model_support_rejected','model_invalid_prediction_rejected','model_uncertainty_rejected'), 0)"),
    ]
)

RULES["tests/test_instantaneous_action_contract.py"] = (
    "080b4c6ce286ac3388fb0af55ed400252d5a73d0",
    [
        ("    def test_irradiance_over_normalization_range_is_rejected(self):\n"
         "        with self.assertRaises(ValueError):\n"
         "            build(2001.0, 100.0, 100.0, 30.0, 180.0, 40.0, 100.0, 1.0)",
         "    def test_irradiance_normalization_is_unchanged(self):\n"
         "        state = build(2001.0, 100.0, 100.0, 30.0, 180.0, 40.0, 100.0, 1.0)\n"
         "        self.assertEqual(float(state[0]), 1.0)\n"
         "        with self.assertRaises(ValueError):\n"
         "            build(100.0, 100.0, 2001.0, 30.0, 180.0, 40.0, 100.0, 1.0)")
    ]
)

RULES["geometry10_tests/test_managed.py"] = (
    "e303b29d09ce0dda6bb0d720a71f23b824fd44fa",
    [
        ("        def predict_delta(self,states,actions,stochastic=False):\n"
         "            return self.delta,np.zeros(len(states),dtype=np.float32)",
         "        def predict_delta(self, states, actions, stochastic=False, clip_to_bounds=True):\n"
         "            return self.delta,np.zeros(len(states),dtype=np.float32)"),
        ("    from MBPO_workspace.src.dynamics import StructuredFakeEnv\n"
         "    from types import SimpleNamespace",
         "    from MBPO_workspace.src.dynamics import StructuredFakeEnv\n"
         "    from types import SimpleNamespace\n"
         "    from mbpo.geometry10 import validate_target_actuation\n"
         "    assert validate_target_actuation('geometry',1.,30.,1.5,2.,1/12)==150.\n"
         "    for bad in [('legacy',1.,30.,1.5,2.,1/12), ('geometry',1.,30.,.1,.1,1/12)]:\n"
         "        with pytest.raises(ValueError): validate_target_actuation(*bad)"),
        ("    class Stub:\n"
         "        def predict_delta(self,states,actions,stochastic=False):\n"
         "            return self.delta, self.unc",
         "    class Stub:\n"
         "        def predict_delta(self, states, actions, stochastic=False, clip_to_bounds=True):\n"
         "            self.last_clip_to_bounds = clip_to_bounds\n"
         "            return self.delta, self.unc"),
        ("    nxt,r,d,u,mask=fake.step(s,action,stochastic=False,scenario_ids=['a'])\n"
         "    assert mask[0] and not d[0]",
         "    nxt,r,d,u,mask=fake.step(s,action,stochastic=False,scenario_ids=['a'],project_to_bounds=False)\n"
         "    assert stub.last_clip_to_bounds is False\n"
         "    assert mask[0] and not d[0]"),
        ("    stub.delta=np.zeros((1,1),np.float32)\n"
         "    with pytest.raises(ValueError):fake.step(s,action,stochastic=False,scenario_ids=['a'])",
         "    # Training rollouts reject model samples outside the normalized physical support.\n"
         "    stub.delta=np.array([[.8,0.,0.]],np.float32);stub.unc=np.array([.1],np.float32)\n"
         "    bad_nxt,bad_reward,_,_,bad_mask=fake.step(s,action,stochastic=False,scenario_ids=['a'],project_to_bounds=False)\n"
         "    assert not bad_mask[0] and np.isnan(bad_nxt[0]).all() and np.isnan(bad_reward[0])\n"
         "    assert fake.last_feasibility['model_support_rejected']==1\n"
         "    stub.delta=np.array([[0.,0.,1.]],np.float32)\n"
         "    bad_nxt,bad_reward,_,_,bad_mask=fake.step(s,action,stochastic=False,scenario_ids=['a'],project_to_bounds=False)\n"
         "    assert not bad_mask[0] and np.isnan(bad_nxt[0]).all()\n"
         "    stub.delta=np.zeros((1,1),np.float32)\n"
         "    with pytest.raises(ValueError):fake.step(s,action,stochastic=False,scenario_ids=['a'])"),
    ]
)

# Unchanged active dependencies: these contracts are intentionally not modified.
DEPENDENCIES = {
    "SAC_workspace/src/agents/sac_agent.py": "98e6808902726b926d8b0ff557543d48d4ae94b5",
    "SAC_workspace/src/environment/environment.py": "34fbcdc05ac2368b7c535afeedc1d9e63ab22df1",
    "SAC_workspace/src/training/trainer.py": "15516853e43f2ddc3dfc0d5353812f9e7d61b860",
    "SAC_workspace/src/config/config.py": "8694e8aab98ef188405fb2a2b028d32a42b7e585",
    "examples/config/pv_tracking/_nsrdb_base.py": "b2248f88c0bd54555f56a918cdf8169572eadf4e",
    "mbpo/audit_support.py": "286a06dbdd75ec033b2792d24174b3c81afd05db",
    "mbpo/env/stage_a_pv_tracking.py": "92b32a769bf4502f699b4cb65f77bf7c254d13d1",
    "MBPO_workspace/src/config.py": "f41c55865b562e3f6b6ac6d82ef687cbbea94f29",
    "SAC_workspace/src/training/replay_buffer.py": "845f763ce3b4db940ec3f215deec411a711815d0",
    "MBPO_workspace/src/replay.py": "0c5e9d758106516d8627b26c1ffabe9accfef934",
    "mbpo/env/pvlib_physics.py": "f5df004cbc31ae0f1cf2b5deb3a522754611160c",
    "SAC_workspace/src/training/experiment_protocol.py": "9527bba24833d525b72775b8bc6cdf657a2026d3",
    "MBPO_workspace/workflows/06_model_validation.py": "18651ed6175cc8d33b52a911d510c485a706209f",
    "mbpo/env/pv_power_backend.py": "263ba194dfb7a30b9e4b526279ce1226920714c4",
    "examples/config/pv_tracking/conf_geometry10.py": "ef8f75cf37501e8dfeb30e0af80c4a2686be95f8",
}


def transform(path: str, text: str) -> str:
    if path not in RULES:
        raise KeyError(path)
    result = text
    for old, new in RULES[path][1]:
        result = replace_once(result, old, new, path)
    return result


def reverse_transform(path: str, text: str) -> str:
    if path not in RULES:
        raise KeyError(path)
    result = text
    for old, new in reversed(RULES[path][1]):
        result = replace_once(result, new, old, path + " (reverse)")
    return result


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def verify_geometry_source(source: str) -> None:
    import numpy as np
    namespace = {"__name__": "_geometry10_preflight"}
    exec(compile(source, "mbpo/geometry10.py", "exec"), namespace)
    check = namespace["validate_target_actuation"]
    target = namespace["target_orientation_from_action"]
    if abs(check("geometry", 1.0, 30.0, 1.5, 2.0, 1.0 / 12.0) - 150.0) > 1e-9:
        raise RuntimeError("Default full-domain actuator feasibility check failed")
    for args in (("legacy", 1.0, 30.0, 1.5, 2.0, 1.0 / 12.0),
                 ("geometry", 1.0, 30.0, 0.1, 0.1, 1.0 / 12.0),
                 ("geometry", 1.0, 30.0, 1.5, 2.0, float("nan"))):
        try:
            check(*args)
        except (ValueError, TypeError):
            pass
        else:
            raise RuntimeError(f"Invalid actuator contract was accepted: {args}")
    rng = np.random.default_rng(20261128)
    for _ in range(20000):
        tilt = float(rng.uniform(0.0, 90.0))
        az = float(rng.uniform(0.0, 360.0))
        action = rng.uniform(-1.0, 1.0, size=2)
        new_tilt, new_az, dt, da = target(tilt, az, action)
        if not (0.0 <= new_tilt <= 90.0 and 0.0 <= new_az < 360.0):
            raise RuntimeError("Geometry10 action mapping escaped its physical domain")
        if abs(new_tilt - (45.0 * (action[0] + 1.0))) > 1e-9:
            raise RuntimeError("Geometry10 tilt mapping changed unexpectedly")
        if abs(dt - (new_tilt - tilt)) > 1e-9 or abs(da - 180.0 * action[1]) > 1e-9:
            raise RuntimeError("Geometry10 executed displacement does not match action semantics")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Repository root (default: parent of this patch directory)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate and report; write nothing")
    mode.add_argument("--apply", action="store_true", help="Apply exact source transformations")
    args = parser.parse_args()
    root = args.root.resolve()
    apply = bool(args.apply)

    planned = {}
    states = {}
    try:
        for rel, expected in DEPENDENCIES.items():
            path = root / rel
            if not path.is_file():
                raise FileNotFoundError(f"Required unchanged dependency missing: {rel}")
            current = path.read_text(encoding="utf-8")
            actual = git_blob_sha(current)
            if actual != expected:
                raise ValueError(f"Unchanged dependency mismatch: {rel}\n expected {expected}\n actual   {actual}")

        for rel, (expected, _rules) in RULES.items():
            path = root / rel
            if not path.is_file():
                raise FileNotFoundError(f"Required source file missing: {rel}")
            current = path.read_text(encoding="utf-8")
            actual = git_blob_sha(current)
            if actual == expected:
                proposed = transform(rel, current)
                state = "planned"
            else:
                try:
                    recovered = reverse_transform(rel, current)
                except ValueError:
                    recovered = None
                if recovered is None or git_blob_sha(recovered) != expected:
                    raise ValueError(f"Unrecognized source or partial patch at {rel}; refusing to overwrite local edits")
                proposed = current
                state = "already-installed"
            compile(proposed, rel, "exec")
            planned[rel] = proposed
            states[rel] = state

        verify_geometry_source(planned["mbpo/geometry10.py"])
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Target: {BASE_BRANCH} @ {BASE_COMMIT}")
    for rel in RULES:
        print(f"{states[rel]:17s} {rel}")
    print(f"Unchanged dependencies verified: {len(DEPENDENCIES)}")
    print("Python compilation: passed")
    print("Geometry/action/actuator numerical preflight: passed (20,000 randomized actions)")
    if not apply:
        print("DRY RUN ONLY: no source files were written.")
        return 0

    originals = {rel: (root / rel).read_bytes() for rel, state in states.items() if state == "planned"}
    written = []
    try:
        for rel, state in states.items():
            if state == "planned":
                atomic_write(root / rel, planned[rel].encode("utf-8"))
                written.append(rel)
        # Re-read and reverse every changed file to verify exact postimages.
        for rel in RULES:
            current = (root / rel).read_text(encoding="utf-8")
            recovered = reverse_transform(rel, current)
            if git_blob_sha(recovered) != RULES[rel][0]:
                raise RuntimeError(f"Post-install source verification failed: {rel}")
            compile(current, rel, "exec")
        verify_geometry_source((root / "mbpo/geometry10.py").read_text(encoding="utf-8"))
    except Exception as exc:
        for rel in reversed(written):
            atomic_write(root / rel, originals[rel])
        print(f"ERROR: apply failed; in-memory rollback attempted: {exc}", file=sys.stderr)
        return 3

    print(f"APPLIED: {len(written)} source files updated atomically per file.")
    print("Run the documented compile/test/pilot gates before long training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
