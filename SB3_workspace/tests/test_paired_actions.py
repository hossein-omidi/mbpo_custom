"""Numerical checks using actual SB3 SAC, plus a full clear-sky PV day."""

from contextlib import nullcontext
from copy import deepcopy

import numpy as np
import pytest
import torch

from SB3_workspace.policy import instrument_sac_training
from SB3_workspace.variants import (
    branch_step,
    contrast_loss,
    paired_target,
)
from SB3_workspace.tests.test_weather_gru import MODE, PhysicalSolar, PVEnv, make_agent


def build(variant):
    torch.manual_seed(56)
    np.random.seed(56)
    agent = make_agent(
        PVEnv(PhysicalSolar(), observation_mode=MODE),
        critic_architecture="dueling",
        sac_variant=variant,
    )
    agent.model.action_space.seed(55)
    return agent


def test_clear_sky_forks():
    from SAC_workspace.src.environment.environment import SACEnvironment

    p = SACEnvironment(
        dict(
            observation_mode="geometry10",
            movement_cost_mode="geometry",
            power_model="pvwatts_sapm",
            wind_reference_height_m=10.0,
            randomize_day=False,
            randomize_initial_orientation=False,
        )
    )
    env = PVEnv(p, observation_mode=MODE)
    try:
        env.reset()
        rng = np.random.default_rng(47)
        for step in range(p.horizon):
            command = rng.uniform(-1, 1, 2).astype(np.float32)
            if step % 19 == 0 or step == p.horizon - 1:
                branch_step(env, -command)
                _, frame, r, done, data = branch_step(env, command)
                assert env.steps == p.steps == p.env.step_index == step
                obs, reward, terminal, _, info = env.step(command)
                np.testing.assert_array_equal(frame, obs)
                assert (r, done) == (reward, terminal)
                assert all(info.get(k) == v for k, v in data.items())
            else:
                env.step(command)
    finally:
        p.close()


def test_target_and_gradient_against_explicit_twin_difference():
    model = build("paired").model
    model.learn(12)
    rb = model.replay_buffer
    rb._get_samples(np.arange(12))
    batch = rb.pair_batch()
    assert batch is not None
    x, a, b, following, gap, done, eps = batch
    alpha = torch.tensor(0.13)
    actual = paired_target(model, following, gap, done, eps, alpha)
    with torch.no_grad():

        def soft(s):
            mu, ls, _ = model.actor.get_action_dist_params(s)
            raw = mu + ls.exp() * eps
            u = raw.tanh()
            logp = (
                torch.distributions.Normal(mu, ls.exp()).log_prob(raw)
                - torch.log(1 - u.square() + 1e-6)
            ).sum(1, keepdim=True)
            return torch.minimum(*model.critic_target(s, u)) - alpha * logp

        left, right = following.chunk(2)
        expected = gap + (1 - done) * (soft(left) - soft(right))
    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad
    torch.testing.assert_close(
        paired_target(model, following, gap, torch.ones_like(done), eps, alpha), gap
    )
    torch.testing.assert_close(
        paired_target(model, torch.cat([left, left]), gap, done, eps, alpha), gap
    )
    loss, _ = contrast_loss(model, batch, alpha)
    brute = (
        sum(
            (qa - qb - expected).square().mean()
            for qa, qb in zip(model.critic(x, a), model.critic(x, b))
        )
        * 0.5
    )
    torch.testing.assert_close(loss, brute)
    params = list(model.critic.parameters())
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    reference = torch.autograd.grad(brute, params)
    for g, ref in zip(grads, reference):
        torch.testing.assert_close(
            torch.zeros_like(ref) if g is None else g, ref, atol=2e-6, rtol=1e-4
        )
    assert any(g is not None and g.abs().sum() > 0 for g in grads)


def test_logger_and_optimizer_invariants():
    def run(logging, variant):
        m = build(variant).model
        with instrument_sac_training(m) if logging else nullcontext():
            m.learn(39)
        assert m._n_updates == 37 and m.replay_buffer.size() == 32
        if variant:
            rb = m.replay_buffer
            assert rb.full and 0 < rb.pair_updates <= 37 and rb.branches > 0
            assert all(p.grad is None for p in m.critic_target.parameters())
        return m

    a, b = run(False, "paired"), run(True, "paired")
    for k, value in a.policy.state_dict().items():
        torch.testing.assert_close(value, b.policy.state_dict()[k], atol=0, rtol=0)
    ctrl = run(False, None)
    assert any(
        not torch.equal(p, q)
        for p, q in zip(a.critic.parameters(), ctrl.critic.parameters())
    )
    with pytest.raises(ValueError, match="variant"):
        # Mismatched replay must fail even though observation tensors match.
        build("both").load_replay_state(build("paired").replay_state())


def test_temporal_noise_reset_and_lag():
    m = build("temporal").model
    env = m.env.envs[0].unwrapped
    m._last_obs = m.env.reset()
    env.steps = 1
    seq = []
    for _ in range(500):
        m._sample_action(0)
        seq.append(m._behavior_noise.copy())
    z = np.asarray(seq)[:, 0, 0]
    assert 0.65 < np.corrcoef(z[1:], z[:-1])[0, 1] < 0.92
    env.steps = 0
    state = torch.get_rng_state()
    m._sample_action(0)
    torch.set_rng_state(state)
    np.testing.assert_array_equal(m._behavior_noise, torch.randn(1, 2).numpy())


def test_weather_mismatch_rejected():
    m = build("paired").model
    m._last_obs = m.env.reset()
    rb = m.replay_buffer
    a = np.zeros((1, 2), np.float32)
    rb.pending = branch_step(m.env.envs[0].unwrapped, a[0])
    obs, r, done, infos = m.env.step(a)
    bad = deepcopy(infos)
    bad[0]["scenario_id"] = "wrong"
    with pytest.raises(RuntimeError, match="weather"):
        rb.add(m._last_obs, obs, a, r, done, bad)
    assert rb.size() == 0


@pytest.mark.parametrize("variant", ["paired", "temporal", "both"])
def test_eval_only_and_variant_guards(variant):
    source = build(variant)
    source.model.learn(12)
    obs = source.model._last_obs[0]
    archive = source.state_dict()
    loaded = make_agent(critic_architecture="dueling", sac_variant=variant)
    loaded.load_state_dict(archive)
    np.testing.assert_array_equal(loaded.act(obs, True), source.act(obs, True))
    with pytest.raises(ValueError, match="Incompatible"):
        build(None).load_state_dict(archive)
    with pytest.raises(ValueError, match="variant"):
        make_agent(sac_variant=variant)


def test_paired_reporting(tmp_path, monkeypatch):
    import pandas as pd
    from PV_experiments.representation import training
    from PV_experiments.representation.common import Figures

    table = pd.DataFrame(
        dict(
            epoch=[1, 2],
            env_steps=[195, 390],
            paired_branches=[42, 91],
            paired_updates=[1, 3],
            paired_mse=[0.4, 0.2],
            paired_zero_mse=[0.5, 0.1],
        )
    )
    q = pd.DataFrame(
        dict(seed=[0], scenario_id=["fixture"], mean_abs_q_disagreement=[0.5])
    )
    monkeypatch.setattr(training, "_final_checkpoint_q_disagreement", lambda *args: q)
    training.render_sac_optimizer_health(
        {"sac_variant": "paired"},
        {("sac", 0): table},
        [0],
        tmp_path,
        Figures(tmp_path),
        tmp_path,
    )
    result = pd.read_csv(tmp_path / "paired_td_diagnostics.csv")
    np.testing.assert_allclose(result.paired_gain, [0.1, -0.1])


def test_actual_adam_gradient_matches_native_plus_weighted_gap():
    """Compare the gradient Adam receives against a native-only SB3 step."""
    from stable_baselines3 import SAC

    def prepare():
        m = build("paired").model
        m.learn(12)
        return m

    native, paired = prepare(), prepare()
    grads = []

    def capture(optimizer, *_):
        grads.append([p.grad.detach().clone() for group in optimizer.param_groups
                      for p in group["params"]])

    state, rng = torch.get_rng_state(), np.random.get_state()
    with native.critic.optimizer.register_step_post_hook(capture):
        SAC.train(native, gradient_steps=1, batch_size=64)
    # Native SAC sampled the same replay ring, leaving its side data untouched.
    batch = native.replay_buffer.pair_batch()
    assert batch is not None
    alpha = paired.log_ent_coef.detach().exp()
    loss, _ = contrast_loss(paired, batch, alpha)
    params = [p for group in paired.critic.optimizer.param_groups for p in group["params"]]
    extra = torch.autograd.grad(0.5 * loss, params, allow_unused=True)
    assert any(g is not None and g.abs().max() > 1e-6 for g in extra)

    torch.set_rng_state(state)
    np.random.set_state(rng)
    with paired.critic.optimizer.register_step_post_hook(capture):
        paired.train(gradient_steps=1, batch_size=64)
    assert len(grads) == 2
    for base, actual, delta in zip(*grads, extra, strict=True):
        # The two captured lists are native and combined, respectively.
        torch.testing.assert_close(actual, base if delta is None else base + delta,
                                   rtol=2e-5, atol=1e-7)


def test_paired_restore_rejects_lost_flags_and_wrong_cursor():
    m = build("paired").model
    m.learn(12)
    rb = m.replay_buffer
    rb.check_pairs(12, m._n_updates)
    rb.pos -= 1
    with pytest.raises(ValueError, match="Invalid paired"):
        rb.check_pairs(12, m._n_updates)
    rb.pos += 1
    rb.paired[:] = False
    with pytest.raises(ValueError, match="Invalid paired"):
        rb.check_pairs(12, m._n_updates)
