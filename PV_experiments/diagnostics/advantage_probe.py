"""Read-only soft-Q action contrast probe on completed standalone SAC runs.

Compare two independently sampled feasible actions at identical policy states.
Replay the remaining day with a frozen stochastic actor, paired weather and
matched random draws. Only validation dates are used. No gradients or training.
"""

import argparse
import csv
import importlib
from pathlib import Path

import numpy as np
import torch

from SB3_workspace.env import observation_for_policy
from SB3_workspace.features import evaluation_environment
from SB3_workspace.policy import ExecutedMotionCritic


def verify_step(env, sid, signature, t, done, info):
    if (
        str(info["scenario_id"]) != sid
        or info["weather_profile_sha256"] != signature
        or int(info["weather_realization_id"]) != 0
        or bool(done) != (t == env.horizon - 1)
    ):
        raise RuntimeError("Counterfactual weather or horizon differs")


@torch.no_grad()
def prefix_states(agent, env, sid, indices):
    obs = env.reset(scenario_id=sid, realization_id=0)
    signature = env.unwrapped._weather_profile_sha256
    actions, states = [], {}
    for t in range(env.horizon):
        x = observation_for_policy(agent, env, obs)
        if t in indices:
            states[t] = np.array(x, copy=True)
        a = agent.act(x, deterministic=True)
        actions.append(a.copy())
        obs, _, done, info = env.step(a)
        verify_step(env, sid, signature, t, done, info)
    return signature, actions, states


@torch.no_grad()
def continuation(agent, env, sid, signature, prefix, start, expected, first, seed):
    """Exact finite-horizon soft return, excluding entropy of the forced action."""
    obs = env.reset(scenario_id=sid, realization_id=0)
    if env.unwrapped._weather_profile_sha256 != signature:
        raise RuntimeError("Counterfactual reset did not reproduce weather")
    for t, a in enumerate(prefix[:start]):
        obs, _, done, info = env.step(a)
        verify_step(env, sid, signature, t, done, info)
    np.testing.assert_array_equal(observation_for_policy(agent, env, obs), expected)
    net = soft = 0.0
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for t in range(start, env.horizon):
            if t == start:
                a, entropy_term = first, 0.0
            else:
                x = observation_for_policy(agent, env, obs)
                command, logp = agent.actor.action_log_prob(torch.as_tensor(x[None]))
                a = command[0].cpu().numpy()
                entropy_term = -agent.alpha * float(logp.item())
            obs, reward, done, info = env.step(a)
            verify_step(env, sid, signature, t, done, info)
            net += float(reward)
            soft += float(reward) * agent.spec["reward_scale"] + entropy_term
    if not np.isfinite([net, soft]).all():
        raise FloatingPointError("Nonfinite continuation return")
    return soft, net


@torch.no_grad()
def contrasts(agent, env, sid, rng, states_per_day, pairs_per_state, rollouts):
    critic = agent.model.critic
    if not isinstance(critic, ExecutedMotionCritic) or agent.spec["gamma"] != 1.0:
        raise ValueError("Probe requires executed-motion SAC with gamma=1")
    chosen = rng.choice(
        env.horizon, size=min(states_per_day, env.horizon), replace=False
    )
    signature, prefix, states = prefix_states(agent, env, sid, set(chosen))
    for t, x in states.items():
        s = torch.as_tensor(x[None])
        lo, hi = critic.motion_bounds(s)
        lo, hi = lo.clamp(min=-1)[0].numpy(), hi.clamp(max=1)[0].numpy()
        for j in range(pairs_per_state):
            actions = rng.uniform(lo, hi, size=(2, len(lo))).astype(np.float32)
            q = (
                torch.cat(
                    critic(s.expand(2, *s.shape[1:]), torch.as_tensor(actions)), dim=1
                )
                .cpu()
                .numpy()
            )
            if q.shape != (2, 2) or not np.isfinite(q).all():
                raise ValueError("Expected finite twin Q-values")
            values = []
            for _ in range(rollouts):
                seed = int(rng.integers(2**31))
                one, two = [
                    continuation(agent, env, sid, signature, prefix, t, x, a, seed)
                    for a in actions
                ]
                values.append(np.subtract(one, two))
            values = np.asarray(values)
            # Differences always use A minus B. No action is picked using its outcome.
            yield dict(
                date=sid,
                decision_step=t,
                pair=j,
                weather_sha256=signature,
                action_a_tilt=float(actions[0, 0]),
                action_a_azimuth=float(actions[0, 1]),
                action_b_tilt=float(actions[1, 0]),
                action_b_azimuth=float(actions[1, 1]),
                rollouts=rollouts,
                alpha=agent.alpha,
                q1_delta=float(q[0, 0] - q[1, 0]),
                q2_delta=float(q[0, 1] - q[1, 1]),
                min_q_delta=float(q.min(axis=1)[0] - q.min(axis=1)[1]),
                measured_soft_delta=float(values[:, 0].mean()),
                measured_soft_delta_se=float(
                    values[:, 0].std(ddof=1) / np.sqrt(rollouts)
                ),
                measured_net_delta_kwh=float(values[:, 1].mean()),
            )


def main(argv=None):
    from PV_experiments.core import PROJECT_ROOT, load_experiment
    from PV_experiments.standalone_sac import verify_seed
    from PV_experiments.representation.trajectories import load_physics_config
    from SAC_workspace.src.environment.environment import SACEnvironment

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--states-per-day", type=int, default=2)
    p.add_argument("--pairs-per-state", type=int, default=1)
    p.add_argument("--rollouts", type=int, default=2)
    p.add_argument("--probe-seed", type=int, default=2026)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if min(args.states_per_day, args.pairs_per_state) < 1 or args.rollouts < 2:
        p.error("Positive state/pair counts and at least two paired rollouts required")
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Choose a new CSV path in an existing directory")
    torch.set_num_threads(1)
    cfg = load_experiment(args.name)
    run, meta, split = verify_seed(cfg, args.seed, PROJECT_ROOT)
    phys = load_physics_config(cfg, PROJECT_ROOT)
    mc = importlib.import_module("MBPO_workspace.workflows.09_monte_carlo_evaluate")
    agent = mc.load_policy(
        phys,
        "sac",
        run / "latest.pt",
        "cpu",
        expected_seed=args.seed,
        expected_epoch=meta["final_epoch"],
        expected_sha=meta["final_checkpoint_sha256"],
        expected_protocol_sha256=split["protocol_sha256"],
    )
    agent.model.policy.set_training_mode(False)
    physical = SACEnvironment(phys.sac.eval_env)
    env = evaluation_environment(agent, physical)
    rng = np.random.default_rng(args.probe_seed)
    rows = []
    try:
        for sid in sorted(split["validation_ids"]):
            for row in contrasts(
                agent,
                env,
                sid,
                rng,
                args.states_per_day,
                args.pairs_per_state,
                args.rollouts,
            ):
                row.update(
                    training_seed=args.seed,
                    epoch=meta["final_epoch"],
                    checkpoint_sha256=meta["final_checkpoint_sha256"],
                    probe_seed=args.probe_seed,
                    critic_architecture=agent.critic_architecture or "motion",
                    sac_variant=agent.sac_variant or "control",
                )
                rows.append(row)
            print("Probed", sid, flush=True)
    finally:
        physical.close()
    with args.out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    predicted = np.array([r["min_q_delta"] for r in rows])
    measured = np.array([r["measured_soft_delta"] for r in rows])
    print("Paired states/actions:", len(rows))
    print(
        "Mean absolute difference error (scaled soft units):",
        np.mean(abs(predicted - measured)),
    )
    print(
        "Sign agreement (descriptive, including ties):",
        np.mean(np.sign(predicted) == np.sign(measured)),
    )
    # Same pairs, same units. State-only Q always predicts a zero difference.
    print("Zero-difference baseline MAE:", np.mean(abs(measured)))
    for key in ("q1_delta", "q2_delta", "min_q_delta"):
        delta = np.array([r[key] for r in rows])
        print(key, "mean absolute predicted contrast", np.mean(abs(delta)),
              "MAE improvement over zero", np.mean(abs(measured) - abs(delta - measured)))
    print("Output", args.out)


if __name__ == "__main__":
    main()
