"""Offline V4.1 patch-contract tests; no SB3 runtime or NSRDB data required."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

P = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v41_installer", P / "install.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


def fixture_text(name):
    return (P / "fixtures" / name).read_text(encoding="utf-8")


def test_policy_patch_removes_ineffective_non_sde_setting():
    out = installer.patch_policy(fixture_text("policy.py"))
    assert "log_std_init=None, use_sde=False" in out
    assert "'log_std_init':float(log_std_init)" not in out
    assert "log_std_init=0.0" not in out
    compile(out, "policy.py", "exec")


def test_workflow_no_longer_passes_ignored_argument():
    out = installer.patch_workflow(fixture_text("workflow.py"))
    assert "log_std_init=0.0" not in out
    compile(out, "workflow.py", "exec")


def test_dynamics_patch_uses_private_seeded_cpu_rng():
    out = installer.patch_dynamics(fixture_text("dynamics.py"))
    assert "torch.random.fork_rng(devices=[])" in out
    assert "torch.random.default_generator.manual_seed(int(seed))" in out
    compile(out, "dynamics.py", "exec")


def test_runtime_gate_checks_distribution_not_linear_bias():
    out = installer.patch_runtime_test(fixture_text("test_native_runtime.py"))
    assert "torch.zeros_like(m.actor.log_std.bias)" not in out
    assert "m.actor.get_action_dist_params(probe)" in out
    assert "test_ensemble_initialization_is_rng_isolated_and_actor_paired" in out
    compile(out, "test_native_runtime.py", "exec")


def test_seeded_ensemble_initialization_preserves_cpu_rng_and_is_repeatable():
    out = installer.patch_dynamics(fixture_text("dynamics.py"))
    namespace = {}
    exec(compile(out, "dynamics.py", "exec"), namespace)
    DynamicsEnsemble = namespace["DynamicsEnsemble"]

    torch.manual_seed(1234)
    before = torch.get_rng_state().clone()
    first = DynamicsEnsemble(seed=91)
    assert torch.equal(before, torch.get_rng_state())

    torch.manual_seed(9876)
    second = DynamicsEnsemble(seed=91)
    for left, right in zip(first.weather_nets + first.power_nets,
                           second.weather_nets + second.power_nets):
        for p1, p2 in zip(left.parameters(), right.parameters()):
            torch.testing.assert_close(p1, p2, rtol=0, atol=0)


def make_fixture_root(tmp_path):
    files = {
        installer.POLICY: "policy.py",
        installer.WORKFLOW: "workflow.py",
        installer.DYNAMICS: "dynamics.py",
        installer.RUNTIME_TEST: "test_native_runtime.py",
    }
    postimages = {}
    unchanged = {}
    for rel, fixture in files.items():
        data = (P / "fixtures" / fixture).read_bytes()
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        if rel == installer.DYNAMICS:
            unchanged[rel] = digest
        else:
            postimages[rel] = digest
    receipt = {
        "schema": 1,
        "backend": installer.BACKEND,
        "base_commit": "65cfd5da23c6ef6c54c02829aca0f5eb8ae1d07b",
        "postimages": postimages,
        "unchanged": unchanged,
    }
    (tmp_path / installer.V4_RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")
    return files


def test_installer_dry_run_apply_and_idempotence(tmp_path):
    make_fixture_root(tmp_path)
    before = {rel: (tmp_path / rel).read_bytes() for rel in installer.TARGETS}

    assert installer.main(["--root", str(tmp_path), "--dry-run"]) == 0
    assert all((tmp_path / rel).read_bytes() == data for rel, data in before.items())
    assert not (tmp_path / installer.V41_RECEIPT).exists()

    assert installer.main(["--root", str(tmp_path), "--apply"]) == 0
    assert installer.verify_v41(tmp_path)["patch_level"] == "4.1"
    assert installer.main(["--root", str(tmp_path), "--dry-run"]) == 0


def test_installer_fails_closed_on_local_source_drift(tmp_path):
    make_fixture_root(tmp_path)
    path = tmp_path / installer.DYNAMICS
    path.write_text(path.read_text() + "\n# local edit\n", encoding="utf-8")
    assert installer.main(["--root", str(tmp_path), "--dry-run"]) == 1
