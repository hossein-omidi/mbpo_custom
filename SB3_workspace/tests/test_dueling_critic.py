"""Dueling critic invariants on native SB3, with no NSRDB dependency."""

import numpy as np
import pytest
import torch

from SB3_workspace.policy import DuelingMotionCritic, NativePolicy
from SB3_workspace.tests.test_weather_gru import (
    MODE,
    ENCODER,
    PhysicalSolar,
    PVEnv,
    make_agent,
)
from mbpo.geometry10 import target_orientation_from_action


def agent(architecture="dueling"):
    return make_agent(
        PVEnv(PhysicalSolar(), observation_mode=MODE), critic_architecture=architecture
    )


def observations():
    # Both stops, nearby stops, and interior. Older pose frames are deliberately different.
    x = torch.zeros(5, 8, 10)
    x[:, :-1, 3:5] = 0.5
    x[:, -1, 3] = torch.tensor([0.0, 1.0, 1.0 / 90.0, 89.0 / 90.0, 0.5])
    x[:, -1, 4] = torch.tensor([-1.0, 1.0, -134.0 / 135.0, 134.0 / 135.0, 0.0])
    return x


def test_q_decomposition_and_feasible_quadrature():
    a = agent()
    x = observations()
    u = torch.tensor([[-0.8, -0.7], [0.8, 0.7], [-0.9, -0.9], [0.9, 0.9], [0.2, -0.3]])
    for critic in (a.model.critic, a.model.critic_target):
        assert type(critic) is DuelingMotionCritic
        nodes = critic.anchors(x)
        assert nodes.shape == (5, 9, 2)
        w = critic.quadrature_weights
        assert w.shape == (9,) and (w > 0).all()
        torch.testing.assert_close(w.sum(), torch.tensor(1.0))
        lower, upper = critic.motion_bounds(x)
        assert (nodes >= lower[:, None, :]).all() and (nodes <= upper[:, None, :]).all()
        assert (nodes.abs() <= 1).all()
        torch.testing.assert_close(
            (nodes * w[None, :, None]).sum(1),
            (lower.clamp(min=-1) + upper.clamp(max=1)) / 2,
        )
        g = critic.executed(x, u)
        _, _, dt, da = target_orientation_from_action(
            x[:, -1, 3].numpy() * 90, x[:, -1, 4].numpy() * 135 + 180, u.numpy()
        )
        np.testing.assert_allclose(g, np.column_stack((dt / 5, da / 10)), atol=3e-6)
        states = x.repeat_interleave(9, dim=0)
        for (v, adv), (v2, adv2), q in zip(
            critic.components(x, u),
            critic.components(states, nodes.reshape(-1, 2)),
            critic(x, u),
        ):
            assert q.shape == v.shape == adv.shape == (5, 1)
            torch.testing.assert_close(q, v + adv)
            torch.testing.assert_close(v2.reshape(5, 9), v.expand(-1, 9))
            torch.testing.assert_close(
                (adv2.reshape(5, 9) * w).sum(1), torch.zeros(5), atol=2e-7, rtol=0
            )
        torch.testing.assert_close(critic.q1_forward(x, u), critic(x, u)[0])
        # No state-dependent reference value changes for two alias commands.
        torch.testing.assert_close(
            critic(x[:1], u[:1])[0], critic(x[:1], torch.zeros(1, 2))[0]
        )


def test_action_derivatives_and_trainable_parameters():
    torch.manual_seed(19)
    a = agent()
    c = a.model.critic
    x = observations()
    u = torch.tensor(
        [[-0.8, -0.7], [0.8, 0.7], [-0.9, -0.9], [0.9, 0.9], [0.2, -0.3]],
        requires_grad=True,
    )
    original = u.detach().clone()
    q = c(x, u)[0]
    v, adv = c.components(x, u)[0]
    (dq,) = torch.autograd.grad(q.sum(), u, retain_graph=True)
    (da,) = torch.autograd.grad(adv.sum(), u, retain_graph=True)
    torch.testing.assert_close(dq, da, atol=1e-8, rtol=1e-6)
    assert torch.count_nonzero(dq[:4]) == 0
    assert torch.count_nonzero(dq[4]) > 0
    with torch.no_grad():
        perturb = torch.zeros_like(u)
        perturb[-1, 0] = 1e-3
        fd = (c(x, u + perturb)[0] - c(x, u - perturb)[0])[-1, 0] / 0.002
    torch.testing.assert_close(dq[-1, 0], fd, rtol=0.02, atol=2e-5)
    torch.testing.assert_close(u, original)
    # Every registered critic parameter belongs to exactly one optimizer group.
    ids = [id(p) for group in c.optimizer.param_groups for p in group["params"]]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in c.parameters()}
    assert not set(ids) & {id(p) for p in a.model.actor.parameters()}
    assert not set(ids) & {id(p) for p in a.model.critic_target.parameters()}
    loss = sum((z - 1).square().mean() for z in c(x, u.detach()))
    c.optimizer.zero_grad()
    loss.backward()
    for net in c.q_networks:
        for head in (net.state, net.value, net.adv_state, net.adv_action, net.adv_out):
            assert all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in head.parameters()
            )
            assert any(torch.count_nonzero(p.grad) > 0 for p in head.parameters())
    assert all(p.grad is None for p in a.model.critic_target.parameters())


def test_native_archive_and_configuration_guard():
    torch.manual_seed(19)
    original = agent(None)
    torch.manual_seed(19)
    a = agent()
    for k, v in original.actor.state_dict().items():
        torch.testing.assert_close(v, a.actor.state_dict()[k], atol=0, rtol=0)
    a.model.learn(9)
    ckpt = a.state_dict()
    assert ckpt["spec"]["critic_architecture"] == "dueling"
    b = make_agent(critic_architecture="dueling")
    b.load_state_dict(ckpt)
    assert a.updates == b.updates > 0
    for k, v in a.model.policy.state_dict().items():
        torch.testing.assert_close(v, b.model.policy.state_dict()[k], atol=0, rtol=0)
    with pytest.raises(ValueError, match="Incompatible"):
        original.load_state_dict(ckpt)
    with pytest.raises(ValueError, match="Incompatible"):
        b.load_state_dict(original.state_dict())
    with pytest.raises(ValueError, match="Dueling requires"):
        NativePolicy(critic_architecture="dueling")
    with pytest.raises(ValueError, match="Dueling requires"):
        NativePolicy(
            critic_architecture="dueling",
            observation_mode=MODE,
            policy_encoder=ENCODER,
            mbpo_kwargs={},
        )


@pytest.mark.parametrize("variant", [None, "paired", "both"])
def test_manager_and_reporting_config(monkeypatch, tmp_path, variant):
    from SAC_workspace.src.config import config
    from MBPO_workspace.src import config as mbpo_config
    from SAC_workspace.src.training.trainer import config_hash
    from PV_experiments import core
    from PV_experiments.representation.trajectories import load_physics_config

    monkeypatch.setattr(config, "POLICY_OBSERVATION_MODE", MODE)
    monkeypatch.setattr(config, "POLICY_ENCODER", "weather_gru")
    monkeypatch.setattr(core, "require_repo", lambda root: None)
    monkeypatch.setattr(core, "dependency_manifest_identity", lambda root: "test")
    spec = tmp_path / "spec.json"
    spec.write_text('{"enabled":true}')
    args = dict(
        root=tmp_path,
        dry_run=True,
        uncertainty_file=str(spec),
        critic_architecture="dueling", sac_variant=variant,
    )
    with pytest.raises(ValueError, match="Dueling requires"):
        core.initialize_experiment("bad", **args)
    cfg = core.initialize_experiment("duel", algorithms=["sac"], **args)
    assert cfg["critic_architecture"] == "dueling"
    path = core.config_path("duel", tmp_path)
    path.parent.mkdir(parents=True)
    core.atomic_json(path, cfg)
    core.atomic_json(path.parent / "uncertainty_spec.json", {"enabled": True})
    assert core.load_experiment("duel", tmp_path) == cfg
    if variant:
        core.atomic_json(path, dict(cfg, variant_settings={"weight": 0.0}))
        with pytest.raises(ValueError, match="variant settings"):
            core.load_experiment("duel", tmp_path)
        core.atomic_json(path, cfg)
    if variant:
        with pytest.raises(ValueError, match="Frozen SAC variant"):
            core.initialize_experiment("duel", algorithms=["sac"], root=tmp_path,
                                       critic_architecture="dueling", dry_run=True)
    with pytest.raises(ValueError, match="Frozen critic|Frozen SAC variant"):
        core.initialize_experiment(
            "duel", algorithms=["sac"], root=tmp_path, dry_run=True
        )
    # Use no external weather dataset in this configuration reconstruction fixture.
    core.uncertainty_path(cfg, tmp_path).write_text("null")
    loader = mbpo_config.load_config
    monkeypatch.setattr(
        mbpo_config, "load_config", lambda **kw: loader(require_data=False, **kw)
    )
    phys = load_physics_config(cfg, tmp_path)
    expected = loader(require_data=False)
    raw = config_hash(expected.sac)
    expected.sac.algo["critic_architecture"] = "dueling"
    if variant:
        expected.sac.algo["sac_variant"] = variant
    assert config_hash(phys.sac) == config_hash(expected.sac) != raw
    assert (
        phys.sac.train_env == expected.sac.train_env
        and phys.sac.eval_env == expected.sac.eval_env
    )


def test_paired_soft_return_probe():
    from PV_experiments.diagnostics.advantage_probe import (
        contrasts,
        prefix_states,
        continuation,
    )
    from SB3_workspace.features import evaluation_environment

    class Paired(PhysicalSolar):
        def reset(self, scenario_id=None, realization_id=None):
            self.seed(123)
            self._weather_profile_sha256 = "same"
            return super().reset(scenario_id, realization_id)

        def step(self, a):
            x, r, d, info = super().step(a)
            return (
                x,
                r,
                d,
                dict(info, weather_profile_sha256="same", weather_realization_id=0),
            )

    a = agent()
    env = evaluation_environment(a, Paired())
    signature, prefix, states = prefix_states(a, env, "a", {0, 2})
    action = np.array([0.2, 0.1], dtype=np.float32)
    first = continuation(a, env, "a", signature, prefix, 0, states[0], action, 99)
    second = continuation(a, env, "a", signature, prefix, 0, states[0], action, 99)
    assert first == second
    final = continuation(a, env, "a", signature, prefix, 2, states[2], action, 99)
    assert final[0] == pytest.approx(100 * final[1])
    rows = list(contrasts(a, env, "a", np.random.default_rng(42), 3, 2, 2))
    assert len(rows) == 6
    assert all(
        np.isfinite(
            [r["measured_soft_delta"], r["measured_soft_delta_se"], r["min_q_delta"]]
        ).all()
        for r in rows
    )
    assert all(
        r["measured_soft_delta"] == pytest.approx(100 * r["measured_net_delta_kwh"])
        for r in rows
        if r["decision_step"] == 2
    )


def test_representation_head_accounting():
    from PV_experiments.representation.training import q_diagnostics

    a = agent()
    x = observations()
    u = torch.zeros(len(x), 2)
    result = q_diagnostics(a.model.critic, x, u)
    for i in (1, 2):
        assert result[f"q{i}_mean"] == pytest.approx(
            result[f"q{i}_state_value_mean"] + result[f"q{i}_advantage_mean"], abs=1e-6
        )
    control = q_diagnostics(agent(None).model.critic, x, u)
    assert set(control) == {"mean_abs_q_disagreement", "q1_mean", "q2_mean"}


@pytest.mark.parametrize("variant", [None,"paired","temporal","both"])
def test_native_managed_collection_preserves_physical_rewards(tmp_path, variant):
    from types import SimpleNamespace
    from stable_baselines3.common.buffers import ReplayBuffer
    from SB3_workspace.workflow import run_native_episode
    from SB3_workspace.tests.test_weather_gru import base, settings
    from SAC_workspace.src.training.experiment_protocol import configure_training_blocks

    class Fixture(PhysicalSolar):
        randomize_initial_orientation = True

    protocol = configure_training_blocks(
        base(5), settings(focus=1, rehearsal=0, draw=None, pose=False)
    )

    def make(mode):
        p = Fixture()
        e = PVEnv(
            p,
            protocol,
            np.random.default_rng(17),
            schedule_seed=7,
            observation_mode=MODE,
        )
        opts = dict(start_steps=4, updates_per_step=1, batch_size=2)
        a = NativePolicy(
            env=e,
            observation_mode=MODE,
            policy_encoder=ENCODER,
            hidden_sizes=(8, 8),
            replay_size=32,
            critic_architecture=mode, sac_variant=variant if mode else None,
            **opts,
        )
        a.model.action_space.seed(36)
        return SimpleNamespace(
            agent=a,
            native_env=e,
            env=p,
            epoch=0,
            env_steps=0,
            cfg=SimpleNamespace(algo=opts),
            _episode_path=tmp_path / f"{mode}.csv",
        )

    torch.manual_seed(9)
    raw = make(None)
    torch.manual_seed(9)
    duel = make("dueling")
    x, y = run_native_episode(raw, False), run_native_episode(duel, False)
    assert x["return_kwh"] == y["return_kwh"]
    b, c = raw.agent.model.replay_buffer, duel.agent.model.replay_buffer
    from SB3_workspace.replay import PairedReplay
    assert type(b) is ReplayBuffer
    assert type(c) is (PairedReplay if variant in ("paired","both") else ReplayBuffer)
    for k in (
        "observations",
        "next_observations",
        "actions",
        "rewards",
        "dones",
        "timeouts",
    ):
        np.testing.assert_array_equal(getattr(b, k)[:3], getattr(c, k)[:3])
    row = run_native_episode(duel, False)
    if variant in ("paired", "both"):
        assert row["paired_branches"] == c.branches
        assert row["paired_updates"] == c.pair_updates
    assert duel.agent.updates == 2 and duel.env_steps == 6
    assert row["return_kwh"] == pytest.approx(
        row["gross_energy_kwh"] - row["movement_cost_kwh"]
    )
    assert row["return_kwh"] == pytest.approx(
        float(c.rewards[3:6].sum()) / 100, abs=1e-8
    )


def test_no_silent_broadcast_and_matched_sampling_stream():
    torch.manual_seed(112)
    control = agent(None)
    expected = torch.get_rng_state()
    torch.manual_seed(112)
    duel = agent()
    assert torch.equal(torch.get_rng_state(), expected)
    c = duel.model.critic
    x = observations()
    for shape in ((1, 2), (5, 1), (2,), (5, 1, 2)):
        with pytest.raises(ValueError, match="two-axis"):
            c(x, torch.zeros(shape))
    assert not any("quadrature" in key for key in c.state_dict())
    for policy in (control, duel):
        torch.set_rng_state(expected)
        sample = policy.model.actor(x)
        if policy is control:
            first = sample.detach()
        else:
            torch.testing.assert_close(sample, first, atol=0, rtol=0)


def test_evaluation_rejects_movement_and_report_mismatches(tmp_path):
    from SB3_workspace.features import evaluation_environment
    from SAC_workspace.tests.test_standalone_sac_reporting import fixture, validate_tables
    from PV_experiments.core import atomic_json

    policy = make_agent(critic_architecture="dueling")
    policy.load_state_dict(agent().state_dict())
    physical = PhysicalSolar()
    evaluation_environment(policy, physical)
    physical.unwrapped.max_delta_tilt = 3.0
    with pytest.raises(ValueError, match="movement scales"):
        evaluation_environment(policy, physical)
    meta, split = fixture(tmp_path)
    atomic_json(tmp_path / "config.json", {"algo": {"critic_architecture": "dueling"}})
    with pytest.raises(ValueError, match="critic architecture"):
        validate_tables(tmp_path, meta, split, "validation", 2, run_dir=tmp_path)


def test_native_sac_can_learn_opposite_action_rankings():
    """Terminal toy problem. A state-only critic cannot fit this balanced grid."""
    # Use the production optimizer and native SAC loss, with no simulator reward changes.
    with torch.random.fork_rng(devices=[]):
        saved = np.random.get_state()
        try:
            np.random.seed(103)
            torch.manual_seed(103)
            model = NativePolicy(
                env=PVEnv(PhysicalSolar(), observation_mode=MODE),
                observation_mode=MODE, policy_encoder=ENCODER,
                hidden_sizes=(32, 32), critic_architecture="dueling",
                lr=0.003, replay_size=64, batch_size=64,
            ).model
            model._current_progress_remaining = 1.0
            x = observations()[-1:].repeat(4, 1, 1)
            x[:2, :, 0] = 0.1
            x[2:, :, 0] = 0.9
            u = torch.tensor([[-0.8, 0.0], [0.8, 0.0]] * 2)
            y = torch.tensor([1.1, 0.9, 0.9, 1.1])
            for obs, action, reward in zip(x, u, y):
                model.replay_buffer.add(obs.numpy(), obs.numpy(), action.numpy(),
                                        reward.numpy(), np.array([True]), [{}])
            model.train(gradient_steps=200, batch_size=64)
            with torch.no_grad():
                for q in model.critic(x, u):
                    torch.testing.assert_close(q[:, 0], y, atol=0.04, rtol=0)
        finally:
            np.random.set_state(saved)


@pytest.mark.parametrize("variant", [None, "paired","temporal","both"])
def test_cuda_manager_keeps_architecture_and_evaluation_device(monkeypatch, tmp_path, variant):
    """Check argv routing without requiring a GPU on the test host."""
    from types import SimpleNamespace
    from PV_experiments import core, standalone_sac, train
    from SAC_workspace.src.config import config

    monkeypatch.setattr(config, "POLICY_OBSERVATION_MODE", MODE)
    monkeypatch.setattr(config, "POLICY_ENCODER", "weather_gru")
    monkeypatch.setattr(core, "require_repo", lambda root: None)
    monkeypatch.setattr(core, "dependency_manifest_identity", lambda root: {})
    spec = tmp_path / "weather.json"
    spec.write_text('{"enabled":true}')
    calls = []
    def record(cfg, kind, cmd, **kwargs):
        calls.append((cfg, cmd))
    monkeypatch.setattr(train, "execute", record)
    args = train.build_parser().parse_args([
        "--name", "duel", "--algorithm", "sac", "--device", "cuda", "--seeds", "0",
        "--epochs", "5040", "--critic-architecture", "dueling", "--dry-run",
        "--uncertainty-spec", str(spec)] + (["--sac-variant",variant] if variant else []))
    train._run_locked(args, tmp_path)
    cfg, cmd = calls.pop()
    assert cfg.get("sac_variant") == variant
    if variant: assert cmd[cmd.index("--sac-variant")+1] == variant
    assert cmd[cmd.index("--device")+1] == "cuda"
    assert cmd[cmd.index("--critic-architecture")+1] == "dueling"
    monkeypatch.setattr(standalone_sac, "execute", record)
    monkeypatch.setattr(standalone_sac, "verify_seed", lambda *a: (tmp_path, {}, {}))
    monkeypatch.setattr(standalone_sac, "identity", lambda *a: {})
    # Training dry-run writes nothing. Evaluation reads the frozen spec.
    frozen = core.uncertainty_path(cfg, tmp_path)
    assert not frozen.exists()
    frozen.parent.mkdir(parents=True, exist_ok=True)
    frozen.write_bytes(spec.read_bytes())
    opts = SimpleNamespace(mode="smoke", draws=2, dry_run=True)
    standalone_sac.evaluate_managed(opts, cfg, [0], tmp_path)
    _, cmd = calls.pop()
    assert cmd[cmd.index("--device")+1] == "cuda"
