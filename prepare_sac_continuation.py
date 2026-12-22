#!/usr/bin/env python3
"""
Prepare a safe, managed SAC continuation from a verified completed run.

This script DOES NOT start training. It:
  1. Verifies the source experiment and completed checkpoint.
  2. Creates a new immutable experiment with a higher absolute episode budget.
  3. Copies the entire run directory (checkpoint, replay, history, RNG state,
     scenario split, periodic evaluations and policy snapshots).
  4. Marks only the copied run as paused so PV_experiments.train --resume
     continues it. The original experiment is left unchanged.
Run from the repository root with the original conda environment and policy
environment variables activated.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PV_experiments.core import (
    PROJECT_ROOT,
    atomic_json,
    base_path,
    convergence_path,
    experiment_dir,
    initialize_experiment,
    inspect_training_run,
    load_experiment,
    read_json,
    run_path,
)
from mbpo.audit_support import sha_file, runtime_identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="sac_multiday_relact_v4_1_2cycles_seed0")
    parser.add_argument("--target", default="sac_multiday_relact_v4_1_extend_7560_seed0")
    parser.add_argument("--epochs", type=int, default=7560,
                        help="Absolute final episode count, not additional episodes.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = PROJECT_ROOT
    if args.epochs <= 0 or args.seed < 0:
        raise SystemExit("ERROR: epochs must be positive and seed nonnegative.")
    if base_path(args.target, root).exists():
        raise SystemExit(
            f"ERROR: target experiment already exists: {base_path(args.target, root)}\n"
            "Choose a new --target name; this script never overwrites an experiment."
        )

    # Check that the source tree includes the schedule-restoration repair needed
    # when SB3 reconstructs DummyVecEnv during checkpoint loading.
    env_source = (root / "SB3_workspace/env.py").read_text(encoding="utf-8")
    start = env_source.find("def restore_schedule_index")
    end = env_source.find("def checkpoint_rng", start)
    section = env_source[start:end] if start >= 0 and end > start else ""
    if ("self.before_reset = None" not in section
            or "self.scenario_id = None" not in section
            or "self.terminal = True" not in section):
        raise SystemExit(
            "ERROR: SB3_workspace/env.py does not contain the verified schedule-resume "
            "state reset. Do not patch source after training blindly; send this file "
            "and your local git commit for review."
        )

    old_cfg = load_experiment(args.source, root)
    if old_cfg.get("algorithms") != ["sac"]:
        raise SystemExit("ERROR: source experiment is not standalone SAC.")
    if args.seed not in old_cfg["seeds"]:
        raise SystemExit(f"ERROR: seed {args.seed} is not in the source experiment.")

    state, old_meta = inspect_training_run(old_cfg, "sac", args.seed, root)
    if state != "completed":
        raise SystemExit(f"ERROR: source run is not verified completed (state={state!r}).")
    old_epoch = int(old_meta["final_epoch"])
    if old_epoch != int(old_cfg["epochs"]):
        raise SystemExit("ERROR: source final epoch differs from its frozen experiment budget.")
    if int(old_meta["final_env_steps"]) != old_epoch * int(old_meta["horizon"]):
        raise SystemExit("ERROR: source checkpoint episode/transition accounting is inconsistent.")
    if args.epochs <= old_epoch:
        raise SystemExit(
            f"ERROR: target epochs ({args.epochs}) must exceed source epoch ({old_epoch})."
        )

    old_run = run_path(old_cfg, "sac", args.seed, root)
    checkpoint = old_run / "latest.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"ERROR: checkpoint missing: {checkpoint}")

    # Reuse the exact frozen uncertainty assumptions from the source experiment.
    frozen_spec = (experiment_dir(old_cfg, root) / "uncertainty_spec.json")
    spec_relative = frozen_spec.relative_to(root).as_posix()

    if runtime_identity(root) != old_cfg["training_runtime"]:
        raise ValueError("Restore the original training source and dependencies before extending")
    architecture = old_cfg.get("critic_architecture")
    new_cfg = initialize_experiment(
        args.target,
        seeds=[args.seed],
        epochs=args.epochs,
        uncertainty_file=spec_relative,
        device=old_cfg["device"],
        critic_architecture=architecture,
        sac_variant=old_cfg.get("sac_variant"),
        root=root,
        algorithms=["sac"],
        policy_observation_mode=old_cfg["policy_observation_mode"],
    )

    # Refuse continuation if any source/data/policy contract differs.
    for field in (
        "training_runtime",
        "dataset_identity",
        "uncertainty_sha256",
        "policy_observation_mode",
        "policy_encoder",
        "device",
        "critic_architecture",
        "sac_variant",
        "policy_observation_shape",
    ):
        if new_cfg.get(field) != old_cfg.get(field):
            raise SystemExit(
                f"ERROR: continuation contract differs in {field}; "
                "the original checkpoint must not be resumed under changed sources/settings."
            )

    if old_cfg["device"] == "cuda":
        # CUDA certificates are per experiment and bound to the run identity.
        report = convergence_path(new_cfg, root)
        shutil.copyfile(convergence_path(old_cfg, root), report)
        if sha_file(report) != old_meta["convergence_report_sha256"]:
            raise ValueError("Copied CUDA certificate differs from the original run")

    new_run = run_path(new_cfg, "sac", args.seed, root)
    if new_run.exists():
        raise SystemExit(f"ERROR: destination run already exists: {new_run}")
    new_run.parent.mkdir(parents=True, exist_ok=True)

    # Copy the COMPLETE run, not only latest.pt. The resume/evaluator protocol
    # also needs episodes.csv, config/provenance, split, replay and old snapshots.
    shutil.copytree(old_run, new_run)

    copied_meta_path = new_run / "run_metadata.json"
    copied_meta = read_json(copied_meta_path)
    if copied_meta.get("training_status") != "completed":
        raise SystemExit("ERROR: copied source metadata unexpectedly changed.")
    if int(copied_meta.get("final_epoch", -1)) != old_epoch:
        raise SystemExit("ERROR: copied source run metadata has the wrong final epoch.")

    # The checkpoint remains at old_epoch. Mark only this COPY resumable.
    copied_meta["training_status"] = "paused"
    # A parent final such as 5040 is off the child's 50-episode grid.
    # The trainer verifies its snapshot and marker before archiving the rows.
    if old_epoch % int(old_meta["evaluation_interval_episodes"]):
        copied_meta["former_final_epochs"] = sorted(
            set(old_meta.get("former_final_epochs", [])) | {old_epoch}
        )
    for key in (
        "finished_utc",
        "training_loop_seconds",
        "training_output_sha256",
        "final_checkpoint_sha256",
        "training_identity_sha256",
    ):
        copied_meta.pop(key, None)
    atomic_json(copied_meta_path, copied_meta)

    atomic_json(
        experiment_dir(new_cfg, root) / "continuation_parent.json",
        {
            "source_experiment": args.source,
            "source_seed": args.seed,
            "source_final_epoch": old_epoch,
            "source_checkpoint_sha256": sha_file(checkpoint),
            "target_final_epoch": args.epochs,
            "continuation_type": "resume_from_verified_native_sac_checkpoint",
            "copied_entire_run_directory": True,
        },
    )

    print("\nCONTINUATION PREPARED — TRAINING HAS NOT STARTED")
    print(f"Source experiment : {args.source}")
    print(f"Source checkpoint: {checkpoint}")
    print(f"Resume epoch      : {old_epoch}")
    print(f"Target experiment : {args.target}")
    print(f"Target final epoch: {args.epochs}")
    print(f"Additional episodes: {args.epochs - old_epoch}")
    print(f"New run directory : {new_run}")
    flag = f"--critic-architecture {architecture} " if architecture else ""
    if old_cfg.get('sac_variant'):
        flag += f"--sac-variant {old_cfg['sac_variant']} "
    print("\nNext, run the manager dry-run, then remove --dry-run to start training:")
    print(
        f"python -m PV_experiments.train --algorithm sac --name {args.target} "
        f"--seeds {args.seed} --epochs {args.epochs} --device {new_cfg['device']} {flag}"
        f"--uncertainty-spec outputs/paper_experiments/{args.target}/uncertainty_spec.json "
        f"--resume-only --dry-run"
    )


if __name__ == "__main__":
    main()
