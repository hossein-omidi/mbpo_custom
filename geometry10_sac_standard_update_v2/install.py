#!/usr/bin/env python3
"""Safely align the Geometry10 SAC critic update with Janner MBPO / SB3.

This patch:
  * uses 0.5 * (MSE(Q1, y) + MSE(Q2, y));
  * removes always-on global gradient clipping from actor and critic;
  * records pre-step actor/critic global gradient norms in episode histories.

It intentionally does NOT change target entropy, update-to-data ratio, reward,
state/action contract, MBPO model, synthetic ratio, or physical environment.
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

HELPER_MARKER = "# SAC_GRADIENT_DIAGNOSTICS_V2"
HELPER = """# SAC_GRADIENT_DIAGNOSTICS_V2
def _global_grad_norm(module: nn.Module) -> float:
    \"\"\"Return the pre-optimizer global L2 gradient norm without modifying grads.\"\"\"
    total = None
    for parameter in module.parameters():
        if parameter.grad is not None:
            term = parameter.grad.detach().double().square().sum()
            total = term if total is None else total + term
    if total is None:
        return 0.0
    return float(total.sqrt().item())
"""

REPLACEMENTS = {
    "SAC_workspace/src/agents/sac_agent.py": [
        (
            "critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)",
            "critic_loss = 0.5 * (F.mse_loss(q1, target) + F.mse_loss(q2, target))",
            "standard twin-critic loss scaling",
        ),
        (
            "nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=10.)",
            "critic_grad_norm = _global_grad_norm(self.critic)",
            "remove critic clipping and record its gradient norm",
        ),
        (
            "nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.)",
            "actor_grad_norm = _global_grad_norm(self.actor)",
            "remove actor clipping and record its gradient norm",
        ),
        (
            """metrics = {'critic_loss': critic_loss.item(), 'actor_loss': actor_loss.item(),
                   'alpha_loss': alpha_loss.item(), 'alpha': self.alpha,
                   'entropy': -logp.detach().mean().item(),
                   'q_mean': torch.minimum(q1, q2).detach().mean().item(),
                   'target_mean': target.detach().mean().item()}""",
            """metrics = {'critic_loss': critic_loss.item(), 'actor_loss': actor_loss.item(),
                   'alpha_loss': alpha_loss.item(), 'alpha': self.alpha,
                   'entropy': -logp.detach().mean().item(),
                   'q_mean': torch.minimum(q1, q2).detach().mean().item(),
                   'target_mean': target.detach().mean().item(),
                   'critic_grad_norm': critic_grad_norm,
                   'actor_grad_norm': actor_grad_norm}""",
            "persist actor/critic gradient diagnostics",
        ),
    ],
    "SAC_workspace/src/training/trainer.py": [
        (
            "for k in ('critic_loss', 'actor_loss', 'alpha_loss', 'entropy', 'q_mean', 'target_mean'):",
            "for k in ('critic_loss', 'actor_loss', 'alpha_loss', 'entropy', 'q_mean', 'target_mean', 'critic_grad_norm', 'actor_grad_norm'):",
            "write SAC gradient diagnostics to episodes.csv",
        ),
    ],
    "MBPO_workspace/src/trainer.py": [
        (
            "for name in ('critic_loss', 'actor_loss', 'alpha_loss', 'entropy', 'q_mean', 'target_mean'):",
            "for name in ('critic_loss', 'actor_loss', 'alpha_loss', 'entropy', 'q_mean', 'target_mean', 'critic_grad_norm', 'actor_grad_norm'):",
            "write MBPO gradient diagnostics to episodes.csv",
        ),
    ],
}

def replace_exact(text: str, old: str, new: str, label: str, rel: str):
    old_n, new_n = text.count(old), text.count(new)
    if old_n == 1 and new_n == 0:
        return text.replace(old, new, 1), "planned"
    if old_n == 0 and new_n == 1:
        return text, "already-installed"
    raise RuntimeError(
        f"{label} in {rel}: expected one old or one new occurrence; "
        f"found old={old_n}, new={new_n}. No files have been written."
    )

def atomic_write(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)

def build_plan(root: Path):
    required = [
        "SAC_workspace/src/agents/sac_agent.py",
        "SAC_workspace/src/config/config.py",
        "SAC_workspace/src/training/trainer.py",
        "MBPO_workspace/src/trainer.py",
        "examples/config/pv_tracking/conf_geometry10.py",
    ]
    for rel in required:
        if not (root / rel).is_file():
            raise FileNotFoundError(f"Not the expected repository root; missing {rel}")

    # Strict guard: this patch is for the audited pilot configuration.
    config_text = (root / "SAC_workspace/src/config/config.py").read_text(encoding="utf-8")
    if config_text.count("'target_entropy': -2.0") != 1:
        raise RuntimeError("Expected target_entropy=-2.0 exactly once; refusing to overwrite another configuration.")
    geometry_config = (root / "examples/config/pv_tracking/conf_geometry10.py").read_text(encoding="utf-8")
    if geometry_config.count("'n_train_repeat': 2,") != 1:
        raise RuntimeError("Expected n_train_repeat=2 exactly once; refusing to overwrite another configuration.")

    plans = []
    for rel, operations in REPLACEMENTS.items():
        path = root / rel
        original = path.read_text(encoding="utf-8")
        updated = original
        statuses = []
        if rel == "SAC_workspace/src/agents/sac_agent.py":
            if HELPER_MARKER in updated:
                if HELPER not in updated:
                    raise RuntimeError("Gradient helper marker exists but helper body differs; refusing to patch.")
                statuses.append(("global gradient norm helper", "already-installed"))
            else:
                anchor = "LOG_2 = math.log(2.0)\n"
                if updated.count(anchor) != 1:
                    raise RuntimeError("Could not uniquely locate SACAgent helper insertion point.")
                updated = updated.replace(anchor, anchor + "\n\n" + HELPER + "\n", 1)
                statuses.append(("global gradient norm helper", "planned"))
        for old, new, label in operations:
            updated, status = replace_exact(updated, old, new, label, rel)
            statuses.append((label, status))
        plans.append((path, updated, statuses))
    return plans

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="Repository root")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    plans = build_plan(root)

    print("Geometry10 SAC standard-update patch v2")
    print(f"Repository: {root}")
    for path, content, statuses in plans:
        for label, status in statuses:
            print(f"{status:18s} {path.relative_to(root)} :: {label}")
    print("Preserved configuration: target_entropy=-2.0; n_train_repeat=2; reward_scale=100.")
    print("Preserved: 10D state, 2D actions, physical reward, finite horizon, MBPO dynamics and 85/15 replay mix.")
    print("Changed optimization: critic loss is half-sum MSE; no global actor/critic gradient clipping.")
    print("Added episode metrics: critic_grad_norm and actor_grad_norm.")

    if args.dry_run:
        print("DRY RUN ONLY: no source files were written.")
        return

    for path, content, statuses in plans:
        if any(status == "planned" for _, status in statuses):
            atomic_write(path, content)
    print("APPLIED. Use a fresh managed experiment name; do not resume old checkpoints.")

if __name__ == "__main__":
    main()
