from __future__ import annotations
from pathlib import Path
from mbpo.audit_support import runtime_identity, sha_file

PATCH_ID = "pv_rnn_pipeline_fix_20261217"
PATCHED_RUNTIME_FILES = (
    "SB3_workspace/policy.py",
    "PV_experiments/core.py",
    "PV_experiments/train.py",
    "SAC_workspace/src/training/experiment_protocol.py",
)


def legacy_file_sha(root, relative_path):
    backup = Path(root)/".pv_pipeline_patch_backups"/PATCH_ID/relative_path
    if not backup.is_file():
        return None
    return sha_file(backup)


def legacy_runtime_identity(root, kind="training"):
    identity = runtime_identity(root, kind)
    sources = identity.get("sources", {})
    for relative_path in PATCHED_RUNTIME_FILES:
        if relative_path in sources:
            digest = legacy_file_sha(root, relative_path)
            if digest is not None:
                sources[relative_path] = digest
    return identity


def runtime_identity_matches(saved, root, kind="training"):
    current = runtime_identity(root, kind)
    if saved == current:
        return "current"
    legacy = legacy_runtime_identity(root, kind)
    if saved == legacy:
        return "legacy"
    raise ValueError(f"Frozen {kind} runtime differs from both current and backed-up pre-patch sources")


def selected_runtime_identity(saved_training_runtime, root, kind="evaluation"):
    current_training = runtime_identity(root, "training")
    if saved_training_runtime == current_training:
        return runtime_identity(root, kind)
    legacy_training = legacy_runtime_identity(root, "training")
    if saved_training_runtime == legacy_training:
        return legacy_runtime_identity(root, kind)
    raise ValueError("Cannot select evaluation runtime for an unrecognized frozen training source")
