"""CPU numerical fixture for experiment/v2 and SB3 2.7.1. Run with PYTHONPATH=."""

import random
from contextlib import nullcontext
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from SB3_workspace.tests.test_weather_gru import PhysicalSolar, MODE, ENCODER, PVEnv
from SB3_workspace.policy import NativePolicy, instrument_sac_training


def run(logging, critic_architecture=None, variant=None):
    random.seed(36)
    np.random.seed(36)
    torch.manual_seed(36)
    agent = NativePolicy(
        env=PVEnv(PhysicalSolar(), observation_mode=MODE),
        observation_mode=MODE,
        policy_encoder=ENCODER,
        critic_architecture=critic_architecture, sac_variant=variant,
        hidden_sizes=(128, 128),
        replay_size=64,
        start_steps=3,
        batch_size=256,
        updates_per_step=2,
    )
    m = agent.model
    m.action_space.seed(36)
    rb = m.replay_buffer
    sample, logp, mse = rb.sample, m.actor.action_log_prob, F.mse_loss
    records = []

    def sampled(*a, **kw):
        batch = sample(*a, **kw)
        records.append(
            dict(batch=batch, alpha=m.log_ent_coef.detach().exp().clone(), lp=[], ys=[])
        )
        return batch

    def action(*a, **kw):
        act, lp = logp(*a, **kw)
        records[-1]["lp"].append(lp.detach().reshape(-1, 1))
        return act, lp

    def target(mod, inp, out):
        # Native target runs first, then the optional auxiliary target.
        if "q" not in records[-1]:
            records[-1]["q"] = torch.minimum(*out).detach()

    def loss(pred, y, *a, **kw):
        records[-1]["ys"].append(y.detach().clone())
        return mse(pred, y, *a, **kw)

    hook = m.critic_target.register_forward_hook(target)
    with (
        patch.object(rb, "sample", sampled),
        patch.object(m.actor, "action_log_prob", action),
        patch.object(F, "mse_loss", loss),
    ):
        with instrument_sac_training(m) if logging else nullcontext():
            m.learn(total_timesteps=9, reset_num_timesteps=False)
    hook.remove()
    assert m.gamma == 1 and len(records) == 12 and rb.pos == 9
    np.testing.assert_array_equal(rb.dones[:9, 0], [0, 0, 1] * 3)
    assert not rb.timeouts[:9].any()
    np.testing.assert_array_equal(
        rb.next_observations[:9, 0, :-1], rb.observations[:9, 0, 1:]
    )
    for i in (0, 1, 3, 4, 6, 7):
        np.testing.assert_array_equal(rb.next_observations[i], rb.observations[i + 1])
    terminal = 0
    errors = []
    for r in records:
        b = r["batch"]
        terminal += int(b.dones.sum())
        assert len(r["lp"]) == len(r["ys"]) == 2
        y = b.rewards + (1 - b.dones) * (r["q"] - r["alpha"] * r["lp"][1])
        for v in r["ys"]:
            torch.testing.assert_close(v, y, atol=1e-6, rtol=1e-6)
            errors.append(float((v - y).abs().max()))
    assert 0 < terminal < 3072
    print(
        "logging",
        logging,
        "updates",
        len(records),
        "draws",
        3072,
        "terminal",
        terminal,
        "max absolute target error",
        max(errors),
    )
    return dict(m.policy.state_dict(), log_alpha=m.log_ent_coef.detach())


if __name__ == "__main__":
    torch.set_num_threads(1)
    for architecture, variant in ((None, None), ("dueling", None),
                                  ("dueling","paired"), ("dueling","temporal"), ("dueling","both")):
        print("critic architecture", architecture, "variant", variant)
        a, b = run(False, architecture, variant), run(True, architecture, variant)
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
        print("identical policy, target and log-alpha tensors", len(a))
