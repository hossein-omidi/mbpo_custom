"""Tests for Geometry10 SAC standard-update patch v2."""
from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from SAC_workspace.src.agents.sac_agent import SACAgent
from SAC_workspace.src.config.config import load_config


def _synthetic_batch(batch_size: int = 16):
    rng = np.random.default_rng(20261128)
    states = np.zeros((batch_size, 10), dtype=np.float32)
    states[:, 0] = 0.20
    states[:, 1] = 0.05
    states[:, 2] = 0.02
    states[:, 3] = rng.uniform(0.1, 0.9, batch_size)
    panel_angle = rng.uniform(-math.pi, math.pi, batch_size)
    states[:, 4] = np.sin(panel_angle)
    states[:, 5] = np.cos(panel_angle)
    states[:, 6] = rng.uniform(0.1, 0.8, batch_size)
    solar_angle = rng.uniform(-math.pi, math.pi, batch_size)
    states[:, 7] = np.sin(solar_angle)
    states[:, 8] = np.cos(solar_angle)
    states[:, 9] = rng.uniform(0.1, 1.0, batch_size)

    next_states = states.copy()
    next_states[:, 9] = np.maximum(states[:, 9] - 1.0 / 195.0, 0.0)
    actions = rng.uniform(-0.7, 0.7, (batch_size, 2)).astype(np.float32)
    rewards = rng.uniform(-0.001, 0.01, (batch_size, 1)).astype(np.float32)
    dones = np.zeros((batch_size, 1), dtype=np.float32)
    dones[-1, 0] = 1.0
    return {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "next_states": next_states,
        "dones": dones,
    }


def test_critic_loss_uses_standard_half_sum_mse_and_reports_gradients():
    torch.manual_seed(7)
    agent = SACAgent(hidden_sizes=(16, 16), device="cpu")
    batch_np = _synthetic_batch()
    batch_t = {
        key: torch.as_tensor(value, dtype=torch.float32)
        for key, value in batch_np.items()
    }
    fixed_target = torch.linspace(-1.0, 1.0, len(batch_np["states"])).reshape(-1, 1)
    agent.compute_target = lambda _batch: fixed_target

    with torch.no_grad():
        q1, q2 = agent.critic(batch_t["states"], batch_t["actions"])
        expected = 0.5 * (
            F.mse_loss(q1, fixed_target) + F.mse_loss(q2, fixed_target)
        )

    metrics = agent.update(batch_np)

    assert math.isclose(metrics["critic_loss"], float(expected.item()), rel_tol=1e-6, abs_tol=1e-7)
    assert np.isfinite(metrics["critic_grad_norm"]) and metrics["critic_grad_norm"] > 0
    assert np.isfinite(metrics["actor_grad_norm"]) and metrics["actor_grad_norm"] > 0


def test_sac_update_does_not_apply_global_gradient_clipping():
    source = inspect.getsource(SACAgent.update)
    assert "clip_grad_norm_" not in source
    assert "_global_grad_norm(self.critic)" in source
    assert "_global_grad_norm(self.actor)" in source


def test_reference_entropy_and_update_ratio_are_not_changed():
    cfg = load_config(require_data=False)
    assert float(cfg.algo["target_entropy"]) == -2.0
    assert int(cfg.algo["updates_per_step"]) == 2
    assert float(cfg.algo["reward_scale"]) == 100.0


def test_both_trainers_persist_gradient_norm_metrics():
    root = Path(__file__).resolve().parents[2]
    sac_source = (root / "SAC_workspace/src/training/trainer.py").read_text(encoding="utf-8")
    mbpo_source = (root / "MBPO_workspace/src/trainer.py").read_text(encoding="utf-8")
    assert "'critic_grad_norm'" in sac_source and "'actor_grad_norm'" in sac_source
    assert "'critic_grad_norm'" in mbpo_source and "'actor_grad_norm'" in mbpo_source
