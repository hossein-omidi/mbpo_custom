#!/usr/bin/env python3
"""Source-guarded V4.1 corrective patch; preserves the native V4 SAC/MBPO algorithms."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V4_RECEIPT = ".geometry10_sb3_native_v4.json"
V41_RECEIPT = ".geometry10_sb3_native_v41.json"
BACKEND = "geometry10_sb3_native_learn_v4"
POLICY = "SB3_workspace/policy.py"
WORKFLOW = "SB3_workspace/workflow.py"
DYNAMICS = "MBPO_workspace/src/dynamics.py"
RUNTIME_TEST = "SB3_workspace/tests/test_native_runtime.py"
TARGETS = (POLICY, WORKFLOW, DYNAMICS, RUNTIME_TEST)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe(root: Path, rel: str) -> Path:
    path = root / rel
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Unsafe source path: {rel}")
    return path


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"{label}: expected exactly one source anchor, found {count}")
    return source.replace(old, new, 1)


def patch_policy(source: str) -> str:
    # SB3 2.7.1 uses log_std_init only for gSDE. With use_sde=False,
    # SACActor creates a standard Linear log_std head with default PyTorch
    # initialization. V4's zero-bias assertion was therefore invalid.
    source = replace_once(
        source, "mbpo_kwargs=None, log_std_init=0.0):",
        "mbpo_kwargs=None):", "NativePolicy signature")
    source = replace_once(
        source,
        "or not all(np.isfinite([lr,gamma,tau,reward_scale,alpha_init,target_entropy,log_std_init]))",
        "or not all(np.isfinite([lr,gamma,tau,reward_scale,alpha_init,target_entropy]))",
        "NativePolicy finite configuration validation")
    source = replace_once(
        source, "                or not -20.0 <= float(log_std_init) <= 2.0):",
        "):", "NativePolicy non-gSDE log_std_init validation")
    source = replace_once(
        source,
        "self.spec = dict(hidden_sizes=list(hidden_sizes), lr=float(lr), gamma=float(gamma), tau=float(tau), reward_scale=float(reward_scale), alpha_init=float(alpha_init), target_entropy=float(target_entropy), min_alpha=None, log_std_init=float(log_std_init))",
        "self.spec = dict(hidden_sizes=list(hidden_sizes), lr=float(lr), gamma=float(gamma), tau=float(tau), reward_scale=float(reward_scale), alpha_init=float(alpha_init), target_entropy=float(target_entropy), min_alpha=None, log_std_init=None, use_sde=False)",
        "NativePolicy checkpoint specification")
    source = replace_once(
        source,
        "policy_kwargs={'net_arch':{'pi':list(hidden_sizes),'qf':list(hidden_sizes)}, 'activation_fn':torch.nn.ReLU, 'n_critics':2, 'log_std_init':float(log_std_init)},",
        "policy_kwargs={'net_arch':{'pi':list(hidden_sizes),'qf':list(hidden_sizes)}, 'activation_fn':torch.nn.ReLU, 'n_critics':2},",
        "NativePolicy SB3 policy kwargs")
    ast.parse(source)
    if "float(log_std_init)" in source or "log_std_init=0.0" in source:
        raise ValueError("Ignored non-gSDE log_std_init argument remains in NativePolicy")
    return source


def patch_workflow(source: str) -> str:
    source = replace_once(
        source, ", log_std_init=0.0)", ")",
        "attach_native NativePolicy call")
    ast.parse(source)
    return source


def patch_dynamics(source: str) -> str:
    old = """        self.weather_nets = [GaussianDeltaNet(hidden_dim, WEATHER_DIM, 2).to(self.device)
                             for _ in range(self.num_models)]
        self.power_nets = [GaussianDeltaNet(hidden_dim, POWER_DIM, 1).to(self.device)
                           for _ in range(self.num_models)]"""
    new = """        # GaussianDeltaNet builds nn.Linear layers on CPU, then moves them to
        # self.device. Give ensemble initialization a private deterministic CPU
        # RNG scope so it cannot advance SAC's global PyTorch initialization /
        # training stream. The ensemble's NumPy bootstrap RNG remains self.rng.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.weather_nets = [GaussianDeltaNet(hidden_dim, WEATHER_DIM, 2).to(self.device)
                                 for _ in range(self.num_models)]
            self.power_nets = [GaussianDeltaNet(hidden_dim, POWER_DIM, 1).to(self.device)
                               for _ in range(self.num_models)]"""
    source = replace_once(source, old, new, "DynamicsEnsemble network initialization")
    ast.parse(source)
    return source


def patch_runtime_test(source: str) -> str:
    old = "    torch.testing.assert_close(m.actor.log_std.bias.detach(), torch.zeros_like(m.actor.log_std.bias))"
    new = """    # In SB3 2.7.1, log_std_init is only used by gSDE. Standard SAC
    # (use_sde=False) uses its ordinary Linear log_std head initialization.
    # Validate the actual distribution parameters, not an inapplicable bias.
    assert a.spec['log_std_init'] is None and a.spec['use_sde'] is False
    assert m.use_sde is False
    probe = torch.zeros((2, m.observation_space.shape[0]), dtype=torch.float32, device=m.device)
    with torch.no_grad():
        mean, log_std, _ = m.actor.get_action_dist_params(probe)
    assert torch.isfinite(mean).all() and torch.isfinite(log_std).all()
    assert ((log_std >= -20.0) & (log_std <= 2.0)).all()
    assert torch.isfinite(log_std.exp()).all() and (log_std.exp() > 0).all()"""
    source = replace_once(source, old, new, "invalid non-gSDE log_std bias assertion")
    addition = """

def test_ensemble_initialization_is_rng_isolated_and_actor_paired():
    from MBPO_workspace.src.dynamics import DynamicsEnsemble

    # The ensemble seed controls its weights, while construction preserves the
    # process-wide CPU RNG stream that native SB3 SAC uses.
    torch.manual_seed(71)
    before = torch.get_rng_state().clone()
    first = DynamicsEnsemble(num_models=5, num_elites=3, hidden_dim=16,
                             seed=171, device='cpu')
    assert torch.equal(before, torch.get_rng_state())
    first_state = [
        [p.detach().clone() for p in net.parameters()]
        for net in first.weather_nets + first.power_nets
    ]

    # The same ensemble seed gives identical weights even after a different
    # caller RNG state has been established.
    torch.manual_seed(999)
    second = DynamicsEnsemble(num_models=5, num_elites=3, hidden_dim=16,
                              seed=171, device='cpu')
    second_state = [
        [p.detach().clone() for p in net.parameters()]
        for net in second.weather_nets + second.power_nets
    ]
    for left_net, right_net in zip(first_state, second_state):
        for left, right in zip(left_net, right_net):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    # Reproduce the actual MBPO construction order: the ensemble exists before
    # attach_native constructs SAC. Paired SAC and MBPO runs must start with
    # identical native actor parameters for the same experiment seed.
    torch.manual_seed(73)
    np.random.seed(73)
    _, sac = make(seed=73, start=2, mbpo=False)
    sac_actor = {k: v.detach().clone() for k, v in sac.model.actor.state_dict().items()}

    torch.manual_seed(73)
    np.random.seed(73)
    _ = DynamicsEnsemble(num_models=5, num_elites=3, hidden_dim=16,
                         seed=173, device='cpu')
    _, mbpo = make(seed=73, start=2, mbpo=True)
    for key, value in mbpo.model.actor.state_dict().items():
        torch.testing.assert_close(value, sac_actor[key], rtol=0, atol=0)
"""
    if "def test_ensemble_initialization_is_rng_isolated_and_actor_paired" in source:
        raise ValueError("V4.1 RNG regression test already exists unexpectedly")
    source = source.rstrip() + addition + "\n"
    ast.parse(source)
    return source


def verify_v4_receipt(root: Path):
    path = safe(root, V4_RECEIPT)
    if not path.is_file():
        raise ValueError("V4 receipt is missing. V4.1 applies only over a verified V4 installation.")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("schema") != 1 or receipt.get("backend") != BACKEND:
        raise ValueError("The installed receipt is not the canonical Geometry10 native V4 receipt.")
    for group in ("postimages", "unchanged"):
        entries = receipt.get(group)
        if not isinstance(entries, dict):
            raise ValueError(f"Malformed V4 receipt section: {group}")
        for rel, expected in entries.items():
            current = safe(root, rel)
            if not current.is_file():
                raise ValueError(f"V4-managed source is missing: {rel}")
            if sha(current.read_bytes()) != expected:
                raise ValueError(f"V4-managed source changed since installation: {rel}")
    return receipt, path.read_bytes()


def update_v4_receipt(receipt: dict, patched: dict[str, bytes]) -> dict:
    updated = json.loads(json.dumps(receipt))
    for rel, data in patched.items():
        matches = [group for group in ("postimages", "unchanged") if rel in updated.get(group, {})]
        if len(matches) != 1:
            raise ValueError(f"V4 receipt must own exactly one fingerprint for {rel}")
        updated[matches[0]][rel] = sha(data)
    updated["patch_level"] = "4.1"
    updated["patch_description"] = "Correct non-gSDE log_std metadata/test and isolate seeded ensemble initialization"
    return updated


def verify_v41(root: Path):
    v4, v4_bytes = verify_v4_receipt(root)
    path = safe(root, V41_RECEIPT)
    if not path.is_file():
        raise ValueError("V4.1 receipt is missing.")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("schema") != 1 or receipt.get("patch_level") != "4.1":
        raise ValueError("Invalid V4.1 receipt.")
    if receipt.get("v4_receipt_sha256") != sha(v4_bytes):
        raise ValueError("V4.1 parent receipt fingerprint mismatch.")
    for rel, expected in receipt.get("files", {}).items():
        if sha(safe(root, rel).read_bytes()) != expected:
            raise ValueError(f"V4.1 patched source changed: {rel}")
    return receipt


def plan(root: Path):
    v41_path = safe(root, V41_RECEIPT)
    if v41_path.exists():
        verify_v41(root)
        return {}, {}, {}, True

    v4, v4_bytes = verify_v4_receipt(root)
    raw = {}
    for rel in TARGETS:
        path = safe(root, rel)
        if not path.is_file():
            raise ValueError(f"Required V4 source is missing: {rel}")
        raw[rel] = path.read_bytes()
        owned = [v4.get(group, {}).get(rel) for group in ("postimages", "unchanged")]
        owned = [x for x in owned if x is not None]
        if len(owned) != 1 or sha(raw[rel]) != owned[0]:
            raise ValueError(f"V4 source fingerprint mismatch for corrective target: {rel}")

    patched = {
        POLICY: patch_policy(raw[POLICY].decode("utf-8")).encode(),
        WORKFLOW: patch_workflow(raw[WORKFLOW].decode("utf-8")).encode(),
        DYNAMICS: patch_dynamics(raw[DYNAMICS].decode("utf-8")).encode(),
        RUNTIME_TEST: patch_runtime_test(raw[RUNTIME_TEST].decode("utf-8")).encode(),
    }
    for rel, data in patched.items():
        compile(data.decode("utf-8"), rel, "exec")

    updated_v4 = update_v4_receipt(v4, patched)
    updated_v4_bytes = (json.dumps(updated_v4, indent=2, sort_keys=True) + "\n").encode()
    v41 = {
        "schema": 1,
        "backend": BACKEND,
        "patch_level": "4.1",
        "base_commit": v4.get("base_commit"),
        "files": {rel: sha(data) for rel, data in patched.items()},
        "v4_receipt_sha256": sha(updated_v4_bytes),
    }
    v41_bytes = (json.dumps(v41, indent=2, sort_keys=True) + "\n").encode()
    return patched, raw, {
        V4_RECEIPT: (v4_bytes, updated_v4_bytes),
        V41_RECEIPT: (None, v41_bytes),
    }, False


def atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".geometry10-v41-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            os.chmod(temp, path.stat().st_mode & 0o777)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        patched, raw, receipt_updates, installed = plan(root)
        if installed:
            print("Already installed: V4.1 receipt and all managed source fingerprints match.")
            return 0
        print("Verified the installed V4 receipt. Proposed V4.1-only changes:")
        for rel, data in patched.items():
            print(f"  update {rel}: {sha(data)[:16]}")
        print("  update .geometry10_sb3_native_v4.json (managed fingerprints + patch level)")
        print("  create .geometry10_sb3_native_v41.json")
        print("No SAC loss, optimizer, target update, replay algorithm, reward, action, state, or ensemble architecture changes.")
        if args.dry_run:
            print("DRY RUN ONLY.")
            return 0

        for rel, before in raw.items():
            if safe(root, rel).read_bytes() != before:
                raise ValueError(f"Concurrent source change detected: {rel}")

        old_files = {rel: data for rel, data in raw.items()}
        old_files[V4_RECEIPT] = receipt_updates[V4_RECEIPT][0]
        written = []
        try:
            for rel, data in patched.items():
                atomic(safe(root, rel), data)
                written.append(rel)
            atomic(safe(root, V4_RECEIPT), receipt_updates[V4_RECEIPT][1])
            written.append(V4_RECEIPT)
            atomic(safe(root, V41_RECEIPT), receipt_updates[V41_RECEIPT][1])
            written.append(V41_RECEIPT)
        except BaseException:
            for rel in reversed(written):
                path = safe(root, rel)
                if rel in old_files:
                    atomic(path, old_files[rel])
                else:
                    path.unlink(missing_ok=True)
            raise
        print("APPLIED. V4 core algorithm preserved; use a new experiment ID for the V4.1 pilot.")
        return 0
    except (OSError, ValueError, KeyError, SyntaxError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
