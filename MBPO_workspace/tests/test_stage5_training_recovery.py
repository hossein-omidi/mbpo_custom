"""Stage 5 CPU, native-SB3 recovery and mixed-replay integrity contracts."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import random

import gymnasium as gym
import numpy as np
import pytest
import torch

from mbpo.geometry10 import (
    build, decode_panel_azimuth as decode_azimuth, target_orientation_from_action,
    WEATHER_DIM, POWER_DIM,
)
from mbpo.env.pvlib_physics import actuator_movement_cost_kwh
from mbpo.env.simulation_clock import CLOCK
from PV_experiments.core import (
    DEFAULT_UNCERTAINTY,
    dependency_manifest_identity,
    resolve_uncertainty_input,
)
from SB3_workspace.env import PVEnv
from SB3_workspace.policy import NativePolicy, require_cpu_runtime
from SB3_workspace.workflow import (
    bind_replay,
    restore_exploration_rng,
    run_native_episode,
)
from MBPO_workspace.src.trainer import _assert_state_equal

torch.set_num_threads(1)


def test_managed_training_rejects_cuda_and_accepts_cpu():
    assert require_cpu_runtime("cpu") == torch.device("cpu")
    with pytest.raises(ValueError, match="CPU-only"):
        require_cpu_runtime("cuda")


def test_exploration_rng_is_rebound_to_the_loaded_action_space():
    space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
    space.seed(17)
    stale = np.random.default_rng(3)
    owner = SimpleNamespace(
        agent=SimpleNamespace(model=SimpleNamespace(action_space=space)),
        exploration_rng=stale,
    )
    expected = np.random.default_rng(2026).bit_generator.state

    restored = restore_exploration_rng(owner, expected)

    assert restored is space.np_random
    assert owner.exploration_rng is space.np_random
    assert space.np_random.bit_generator.state == expected
    assert stale is not restored


def test_replay_snapshot_comparison_detects_any_field_or_rng_mismatch():
    state = {
        "states": np.asarray([[1.0, np.nan]], dtype=np.float32),
        "metadata": {"roles": ["train", "holdout"], "seed": 12},
        "rng": np.random.default_rng(7).bit_generator.state,
    }
    _assert_state_equal(deepcopy(state), state, "test replay")

    corrupt = deepcopy(state)
    corrupt["states"][0, 0] = 2.0
    with pytest.raises(ValueError, match="test replay"):
        _assert_state_equal(corrupt, state, "test replay")

    corrupt = deepcopy(state)
    corrupt["metadata"]["roles"][0] = "holdout"
    with pytest.raises(ValueError, match="test replay"):
        _assert_state_equal(corrupt, state, "test replay")


def test_uncertainty_selection_requires_explicit_hypothetical_opt_in(tmp_path):
    with pytest.raises(ValueError, match="explicit"):
        resolve_uncertainty_input("new-paper-run", root=tmp_path)

    assert resolve_uncertainty_input(
        "new-paper-run", use_default_hypothetical=True, root=tmp_path
    ) == DEFAULT_UNCERTAINTY

    assert resolve_uncertainty_input(
        "new-paper-run", supplied="assumptions/my_uncertainty.json", root=tmp_path
    ) == "assumptions/my_uncertainty.json"

    with pytest.raises(ValueError, match="not both"):
        resolve_uncertainty_input(
            "new-paper-run", supplied="custom.json",
            use_default_hypothetical=True, root=tmp_path
        )

    existing = tmp_path / "outputs/paper_experiments/existing/experiment.json"
    existing.parent.mkdir(parents=True)
    existing.write_text("{}", encoding="utf-8")
    assert resolve_uncertainty_input("existing", root=tmp_path) is None


def test_dependency_manifest_identity_tracks_all_modern_environment_inputs(tmp_path):
    for relative in (
        "environment/pv-experiment.yml",
        "SAC_workspace/requirements-sac.txt",
        "MBPO_workspace/requirements-mbpo.txt",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")

    before = dependency_manifest_identity(tmp_path)
    assert set(before) == {
        "environment/pv-experiment.yml",
        "SAC_workspace/requirements-sac.txt",
        "MBPO_workspace/requirements-mbpo.txt",
    }
    (tmp_path / "SAC_workspace/requirements-sac.txt").write_text(
        "changed dependency pin", encoding="utf-8"
    )
    after = dependency_manifest_identity(tmp_path)
    assert before != after


def test_recovery_replaces_impossible_training_timer_with_logged_lower_bound():
    from PV_experiments.recover_sac_finalization import _reconciled_training_time

    history = [
        {"episode_seconds": "4.5"},
        {"episode_seconds": "5.5"},
    ]
    evaluations = [{"evaluation_seconds": "2.0"}]
    duration, source, original, reconciliation = _reconciled_training_time(
        {"training_loop_seconds": 8.686195731},
        history,
        evaluations,
    )

    assert duration == pytest.approx(12.0)
    assert original == pytest.approx(8.686195731)
    assert "lower bound" in source
    assert "shorter than the committed-duration lower bound" in source
    assert reconciliation["missing_evaluation_duration_rows"] == 0


def test_recovery_keeps_consistent_original_training_timer():
    from PV_experiments.recover_sac_finalization import _reconciled_training_time

    duration, source, original, _ = _reconciled_training_time(
        {
            "training_loop_seconds": 20.0,
            "training_timing_source": "sum_of_measured_training_sessions",
            "training_timing_complete": True,
            "cumulative_training_seconds": 20.0, "final_epoch": 2,
            "training_sessions": [dict(starting_epoch=0, final_epoch=2,
                                       training_session_seconds=20.0, status="completed")],
        },
        [{"episode_seconds": "4.5"}, {"episode_seconds": "5.5"}],
        [{"evaluation_seconds": "2.0"}],
    )

    assert duration == 20.0
    assert original == 20.0
    assert source == "complete_measured_training_session_sum_meets_logged_duration_lower_bound"


def test_recovery_does_not_trust_large_unverified_legacy_timer():
    from PV_experiments.recover_sac_finalization import _reconciled_training_time

    duration, source, original, _ = _reconciled_training_time(
        {"training_loop_seconds": 500.0},
        [{"episode_seconds": "4.5"}, {"episode_seconds": "5.5"}],
        [{"evaluation_seconds": "2.0"}],
    )

    assert duration == pytest.approx(12.0)
    assert original == 500.0
    assert "unverified legacy timer" in source


def test_recovery_rejects_missing_or_invalid_episode_timing():
    from PV_experiments.recover_sac_finalization import _reconciled_training_time

    with pytest.raises(RuntimeError, match="training-time lower bound"):
        _reconciled_training_time(
            {"training_loop_seconds": 20.0},
            [{"episode_seconds": ""}],
            [],
        )


def test_recovery_labels_missing_evaluation_durations_and_keeps_lower_bound():
    from PV_experiments.recover_sac_finalization import _reconciled_training_time

    duration, source, _, reconciliation = _reconciled_training_time(
        {"training_loop_seconds": 20.0},
        [{"episode_seconds": "4.0"}],
        [{"evaluation_seconds": ""}, {"evaluation_seconds": "2.0"}],
    )

    assert duration == pytest.approx(6.0)
    assert "omits 1 missing evaluation durations" in source
    assert reconciliation["missing_evaluation_duration_rows"] == 1


def test_recovery_preserves_reconstructed_timing_provenance():
    from PV_experiments.recover_sac_finalization import _reconciled_training_time

    source = (
        "sum_of_committed_episode_and_periodic_evaluation_seconds; "
        "excludes unlogged orchestration/checkpoint overhead; "
        "original timer inconsistent with logged-duration lower bound"
    )
    duration, recovered_source, original, reconciliation = _reconciled_training_time(
        {
            "training_loop_seconds": 12.0,
            "training_loop_seconds_source": source,
            "original_training_loop_seconds_before_recovery": 8.686,
        },
        [{"episode_seconds": "4.5"}, {"episode_seconds": "5.5"}],
        [{"evaluation_seconds": "2.0"}],
    )

    assert duration == 12.0
    assert recovered_source == source
    assert original == 8.686
    assert reconciliation["recovered_seconds_preserved"] == 12.0


def test_training_metadata_accumulates_measured_sessions(tmp_path):
    import json
    from SAC_workspace.src.training.experiment_protocol import (
        finish_run_metadata,
        start_training_session,
    )

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    metadata_path = run_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps({"training_status": "in_progress"}))

    start_training_session(run_dir, starting_epoch=0)
    finish_run_metadata(
        run_dir, final_epoch=10, env_steps=100, training_seconds=5.0, status="paused"
    )
    start_training_session(run_dir, starting_epoch=10)
    finish_run_metadata(
        run_dir, final_epoch=20, env_steps=200, training_seconds=2.5, status="completed"
    )

    metadata = json.loads(metadata_path.read_text())
    assert metadata["training_session_seconds"] == 2.5
    assert metadata["cumulative_training_seconds"] == 7.5
    assert metadata["training_loop_seconds"] == 7.5
    assert metadata["training_timing_source"] == "sum_of_measured_training_sessions"
    assert metadata["training_timing_complete"] is True
    assert [row["starting_epoch"] for row in metadata["training_sessions"]] == [0, 10]


def test_legacy_resume_marks_cumulative_timing_incomplete(tmp_path):
    import json
    from SAC_workspace.src.training.experiment_protocol import (
        finish_run_metadata,
        start_training_session,
    )

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    metadata_path = run_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps({
        "training_status": "failed",
        "final_epoch": 10,
        "training_loop_seconds": 8.6,
    }))

    start_training_session(run_dir, starting_epoch=10)
    finish_run_metadata(
        run_dir, final_epoch=20, env_steps=200, training_seconds=5.0, status="paused"
    )

    metadata = json.loads(metadata_path.read_text())
    assert metadata["legacy_training_loop_seconds_before_session_ledger"] == 8.6
    assert metadata["cumulative_training_seconds"] == 5.0
    assert metadata["training_timing_complete"] is False


def test_unclosed_training_session_marks_timing_incomplete(tmp_path):
    import json
    from SAC_workspace.src.training.experiment_protocol import (
        finish_run_metadata,
        start_training_session,
    )

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    metadata_path = run_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps({"training_status": "in_progress"}))

    start_training_session(run_dir, starting_epoch=0)
    start_training_session(run_dir, starting_epoch=0)
    finish_run_metadata(
        run_dir, final_epoch=1, env_steps=10, training_seconds=2.0, status="failed"
    )

    metadata = json.loads(metadata_path.read_text())
    assert metadata["unaccounted_training_sessions"] == 1
    assert metadata["training_timing_complete"] is False


def test_recovery_does_not_record_reconstructed_time_as_a_measured_session(tmp_path):
    import json
    from SAC_workspace.src.training.experiment_protocol import (
        finish_run_metadata,
        start_training_session,
    )

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    metadata_path = run_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps({"training_status": "in_progress"}))
    start_training_session(run_dir, starting_epoch=0)

    finish_run_metadata(
        run_dir,
        final_epoch=10,
        env_steps=100,
        training_seconds=12.0,
        status="completed",
        record_training_session=False,
    )

    metadata = json.loads(metadata_path.read_text())
    assert "training_sessions" not in metadata
    assert metadata["training_loop_seconds"] == 12.0
    assert metadata["unaccounted_training_sessions"] == 1
    assert metadata["training_timing_complete"] is False


def test_dynamics_ensemble_checkpoint_restores_networks_optimizers_and_rng():
    from MBPO_workspace.src.dynamics import DynamicsEnsemble

    torch.manual_seed(101)
    model = DynamicsEnsemble(
        num_models=3, num_elites=2, hidden_dim=8, lr=1e-3, device="cpu", seed=19
    )
    # Populate Adam moments so this checks optimizer recovery, not just weights.
    for nets, optimizers, input_dim in (
        (model.weather_nets, model.weather_optimizers, WEATHER_DIM),
        (model.power_nets, model.power_optimizers, POWER_DIM),
    ):
        x = torch.randn(6, input_dim)
        for net, optimizer in zip(nets, optimizers):
            mean, log_std = net(x)
            loss = (mean.square() + log_std.square()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.fitted = True
    model.fit_count = 3
    model.last_metrics = {"model_val_nll": 0.125, "model_skill_power_vs_persistence": 0.2}
    model.gjs_quantile = 0.95
    model.gjs_threshold = 0.08
    model.gjs_min_days = 8
    model.weather_elites = [2, 0]
    model.power_elites = [1, 2]
    checkpoint = deepcopy(model.state_dict())

    restored = DynamicsEnsemble(
        num_models=3, num_elites=2, hidden_dim=8, lr=1e-3, device="cpu", seed=999
    )
    restored.load_state_dict(checkpoint)

    assert restored.fitted and restored.fit_count == 3
    assert restored.last_metrics == model.last_metrics
    assert restored.weather_elites == [2, 0] and restored.power_elites == [1, 2]
    assert restored.gjs_quantile == 0.95 and restored.gjs_threshold == 0.08

    for left_nets, right_nets in (
        (model.weather_nets, restored.weather_nets),
        (model.power_nets, restored.power_nets),
    ):
        for left_net, right_net in zip(left_nets, right_nets):
            for key, value in left_net.state_dict().items():
                torch.testing.assert_close(right_net.state_dict()[key], value, rtol=0, atol=0)

    for left_optimizers, right_optimizers in (
        (model.weather_optimizers, restored.weather_optimizers),
        (model.power_optimizers, restored.power_optimizers),
    ):
        for left_opt, right_opt in zip(left_optimizers, right_optimizers):
            left_state, right_state = left_opt.state_dict(), right_opt.state_dict()
            assert left_state["param_groups"] == right_state["param_groups"]
            assert left_state["state"].keys() == right_state["state"].keys()
            for parameter_id in left_state["state"]:
                for key, value in left_state["state"][parameter_id].items():
                    other = right_state["state"][parameter_id][key]
                    if torch.is_tensor(value):
                        torch.testing.assert_close(other, value, rtol=0, atol=0)
                    else:
                        assert other == value

    weather_x = np.zeros((3, WEATHER_DIM), dtype=np.float32)
    power_x = np.zeros((3, POWER_DIM), dtype=np.float32)
    left_mean, left_std = model._members(
        model.weather_nets, model.weather_elites, weather_x,
        model.weather_xmean, model.weather_xstd, model.weather_ymean, model.weather_ystd
    )
    right_mean, right_std = restored._members(
        restored.weather_nets, restored.weather_elites, weather_x,
        restored.weather_xmean, restored.weather_xstd, restored.weather_ymean, restored.weather_ystd
    )
    np.testing.assert_array_equal(left_mean, right_mean)
    np.testing.assert_array_equal(left_std, right_std)
    left_power, left_power_std = model._members(
        model.power_nets, model.power_elites, power_x,
        model.power_xmean, model.power_xstd, model.power_ymean, model.power_ystd
    )
    right_power, right_power_std = restored._members(
        restored.power_nets, restored.power_elites, power_x,
        restored.power_xmean, restored.power_xstd, restored.power_ymean, restored.power_ystd
    )
    np.testing.assert_array_equal(left_power, right_power)
    np.testing.assert_array_equal(left_power_std, right_power_std)
    assert model.rng.integers(0, 2**31) == restored.rng.integers(0, 2**31)


class TinyPhysical:
    """Five-step numerical fixture; not a solar-physics or NSRDB substitute."""
    horizon = 5
    observation_space = gym.spaces.Box(
        np.asarray([0, 0, 0, 0, -1, -1, 0, -1, -1, 0], dtype=np.float32),
        np.ones(10, dtype=np.float32),
        dtype=np.float32,
    )
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
    weather_uncertainty = {"enabled": True}

    def __init__(self):
        self.unwrapped = self
        self.seed(0)

    def seed(self, seed):
        self.np_random = np.random.RandomState(seed)

    def reset(self, scenario_id=None, realization_id=None):
        self.stepn = 0
        self.scenario_id = scenario_id or "day-a"
        self._weather_realization_seed = int(self.np_random.randint(2**30))
        tilt = float(self.np_random.uniform(0.0, 90.0))
        self.state = build(100.0, 40.0, 20.0, tilt, 180.0, 70.0, 100.0, 1.0)
        return self.state.copy()

    def step(self, action):
        tilt, target_azimuth, delta_tilt, delta_azimuth = target_orientation_from_action(
            float(self.state[3] * 90.0),
            float(decode_azimuth(self.state[4:6])),
            action,
        )
        self.stepn += 1
        tau = (self.horizon - self.stepn) / self.horizon
        self.state = build(100.0, 40.0, 20.0, tilt, target_azimuth, 70.0, 100.0, tau)
        gross = 0.01
        movement = actuator_movement_cost_kwh(delta_tilt, delta_azimuth)
        done = self.stepn == self.horizon
        return self.state.copy(), gross - movement, done, {
            "scenario_id": self.scenario_id,
            "energy_kwh": gross,
            "interval_mean_power_w": gross / CLOCK.kwh_per_w,
            "movement_cost": movement,
            "dni_wm2": 100.0,
            "dhi_wm2": 40.0,
        }


def _make_managed_owner(tmp_path, *, mbpo, seed=31):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    physical = TinyPhysical()
    physical.seed(seed)
    scenario_rng = np.random.default_rng(seed + 17)
    protocol = {
        "train_ids": ["day-a", "day-b", "day-c"],
        "train_probabilities": [0.2, 0.3, 0.5],
    }
    native_env = PVEnv(physical, protocol, scenario_rng)
    algo = {
        "start_steps": 7,
        "updates_per_step": 1,
        "batch_size": 2,
    }
    mbpo_kwargs = None
    if mbpo:
        mbpo_kwargs = {
            "real_ratio": 0.5,
            "model_capacity": 12,
            "reward_scale": 100.0,
            "scenario_seed": seed + 1,
            "model_seed": seed + 2,
            "validation_fraction": 0.2,
            "max_model_reuse_per_episode": 8.0,
            "updates_per_episode": physical.horizon,
        }
    agent = NativePolicy(
        env=native_env,
        hidden_sizes=(8, 8),
        replay_size=32,
        start_steps=algo["start_steps"],
        batch_size=algo["batch_size"],
        updates_per_step=algo["updates_per_step"],
        mbpo_kwargs=mbpo_kwargs,
    )
    agent.model.action_space.seed(seed + 29)

    if mbpo:
        cfg = SimpleNamespace(
            sac=SimpleNamespace(algo=algo),
            model=SimpleNamespace(model_train_freq=3 * physical.horizon),
        )
    else:
        cfg = SimpleNamespace(algo=algo)

    owner = SimpleNamespace(
        cfg=cfg,
        env=physical,
        native_env=native_env,
        scenario_rng=scenario_rng,
        agent=agent,
        exploration_rng=agent.model.action_space.np_random,
        epoch=0,
        env_steps=0,
        seed=seed,
        _episode_path=tmp_path / "episodes.csv",
        history_path=tmp_path / "episodes.csv",
    )
    if mbpo:
        bind_replay(owner, True)
        owner.dynamics = SimpleNamespace(fit_count=0)
        owner.latest_model_metrics = {}
    else:
        bind_replay(owner, False)
    return owner


def _capture_native_boundary(owner, mbpo):
    scenario_state, physical_state = owner.native_env.checkpoint_rng()
    state = {
        "agent": owner.agent.state_dict(),
        "replay": owner.agent.replay_state(),
        "scenario_rng": deepcopy(scenario_state),
        "physical_rng": deepcopy(physical_state),
        "exploration_rng": deepcopy(
            owner.agent.model.action_space.np_random.bit_generator.state
        ),
        "torch_rng": torch.get_rng_state().clone(),
        "numpy_rng": deepcopy(np.random.get_state()),
        "python_rng": deepcopy(random.getstate()),
        "epoch": owner.epoch,
        "env_steps": owner.env_steps,
    }
    if mbpo:
        state["real_pool"] = owner.real_pool.state_dict()
        state["model_pool"] = owner.model_pool.state_dict()
    return state


def _restore_native_boundary(owner, state, mbpo):
    owner.agent.load_state_dict(state["agent"])
    owner.agent.load_replay_state(state["replay"])
    owner.epoch = state["epoch"]
    owner.env_steps = state["env_steps"]
    owner.scenario_rng.bit_generator.state = state["scenario_rng"]
    owner.env.unwrapped.np_random.set_state(state["physical_rng"])
    restore_exploration_rng(owner, state["exploration_rng"])
    torch.set_rng_state(state["torch_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    if mbpo:
        bind_replay(owner, True)
        _assert_state_equal(owner.real_pool.state_dict(), state["real_pool"], "real replay")
        _assert_state_equal(owner.model_pool.state_dict(), state["model_pool"], "synthetic replay")
    else:
        bind_replay(owner, False)


def _assert_rows_equal(left, right):
    assert left.keys() == right.keys()
    for key in left:
        if key == "episode_seconds":
            continue
        a, b = left[key], right[key]
        if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
            assert np.isclose(float(a), float(b), rtol=1e-7, atol=1e-8, equal_nan=True), key
        else:
            assert a == b, key


@pytest.mark.parametrize("mbpo", [False, True], ids=["native-sac", "mbpo-mixed-replay"])
def test_episode_boundary_checkpoint_resume_reproduces_native_training(
    tmp_path, monkeypatch, mbpo
):
    if mbpo:
        monkeypatch.setattr(
            "SB3_workspace.workflow.envelope_counts",
            lambda states, env: {
                "envelope_checked": 0,
                "envelope_violations": 0,
                "envelope_irradiance_saturated": 0,
            },
        )

    original = _make_managed_owner(tmp_path / "original", mbpo=mbpo)
    (tmp_path / "original").mkdir(parents=True)
    first = run_native_episode(original, mbpo=mbpo)
    assert first["env_steps"] == original.env.horizon
    assert original.agent.updates == 0  # warm-up remains active through the first day

    if mbpo:
        rb = original.agent.model.replay_buffer
        state = rb.observations[0, 0].copy()
        next_state = rb.next_observations[0, 0].copy()
        action = rb.actions[0, 0].copy()
        rb.model_pool.add(state, action, 0.02, next_state, False, generation=1)

    boundary = _capture_native_boundary(original, mbpo)
    expected = run_native_episode(original, mbpo=mbpo)
    if mbpo:
        assert expected["synthetic_samples_used"] > 0

    resume_dir = tmp_path / "resumed"
    resume_dir.mkdir(parents=True)
    resumed = _make_managed_owner(resume_dir, mbpo=mbpo)
    _restore_native_boundary(resumed, boundary, mbpo)
    actual = run_native_episode(resumed, mbpo=mbpo)

    _assert_rows_equal(expected, actual)
    assert resumed.agent.updates == original.agent.updates
    assert resumed.agent.model.num_timesteps == original.agent.model.num_timesteps
    for key, value in original.agent.model.policy.state_dict().items():
        torch.testing.assert_close(
            resumed.agent.model.policy.state_dict()[key], value, rtol=1e-6, atol=1e-7
        )

    left = original.agent.model.replay_buffer
    right = resumed.agent.model.replay_buffer
    for field in ("observations", "next_observations", "actions", "rewards", "dones", "timeouts"):
        np.testing.assert_array_equal(getattr(left, field), getattr(right, field))
    if mbpo:
        _assert_state_equal(
            original.model_pool.state_dict(), resumed.model_pool.state_dict(), "synthetic replay"
        )
        _assert_state_equal(
            original.real_pool.state_dict(), resumed.real_pool.state_dict(), "real replay"
        )
