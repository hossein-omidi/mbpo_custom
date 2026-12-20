#!/usr/bin/env python3
"""Stage a verified native SAC continuation, or resume an already staged target.

Only use trusted local runs. Preparation exercises the real trainer load without
learning. --resume-only never initializes a missing experiment or run.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

from PV_experiments.core import (
    PROJECT_ROOT, atomic_json, base_path, initialize_experiment,
    inspect_training_run, load_experiment, read_json, run_path,
)
from mbpo.audit_support import exclusive_lock, runtime_identity, sha_file


def _budget(args, split, epoch):
    if args.cycles is None:
        return args.epochs
    from SAC_workspace.src.training.experiment_protocol import DayBlockSchedule
    if not split.get("training_blocks"):
        raise ValueError("No frozen day cycle. Use an explicit absolute --epochs.")
    schedule = DayBlockSchedule(split, args.seed)
    width = len(schedule.anchor_ids) * schedule.width
    if epoch % width:
        raise ValueError("Source is mid-cycle. Use an explicit absolute --epochs.")
    target = epoch + args.cycles * width
    if args.epochs is not None and args.epochs != target:
        raise ValueError(f"Frozen cycle length {width} implies {target} episodes, not {args.epochs}")
    return target


def _verify_copy(run, meta):
    if sha_file(run / "latest.pt") != meta["final_checkpoint_sha256"]:
        raise ValueError("Copied checkpoint differs from the completed source")
    for name, digest in meta["training_output_sha256"].items():
        if sha_file(run / name) != digest:
            raise ValueError(f"Copied training artifact differs: {name}")


def _probe(run, spec, meta):
    """Use the production loader on the private copy, before publishing it."""
    import torch
    from mbpo.audit_release import check_final_checkpoint
    from mbpo.env.trajectory_uncertainty import normalized_spec
    from SAC_workspace.src.config.config import load_config
    from SAC_workspace.src.training.trainer import SACTrainer

    check_final_checkpoint(run, meta)
    config = load_config(weather_uncertainty=normalized_spec(read_json(spec)))
    convergence = sha_file(PROJECT_ROOT / "multirate_convergence.json")
    os.environ["PV_AUDIT_EXPECTED_CONVERGENCE"] = convergence
    trainer = SACTrainer(config, run, seed=meta["seed"], device="cpu", resume=run / "latest.pt")
    try:
        model = trainer.agent.model
        epoch, steps = meta["final_epoch"], meta["final_env_steps"]
        if (trainer.epoch != epoch or trainer.env_steps != steps or model.num_timesteps != steps
                or trainer.agent.updates <= 0):
            raise ValueError("Native SAC counters differ from the parent")
        rb = model.replay_buffer
        if rb.size() != min(steps, rb.buffer_size) or rb.pos != steps % rb.buffer_size:
            raise ValueError("Unexpected replay size or write position")
        for module in (model.actor, model.critic, model.critic_target):
            if not all(torch.isfinite(p).all() for p in module.parameters()):
                raise ValueError("Nonfinite SAC parameters")
        if not torch.isfinite(model.log_ent_coef).all():
            raise ValueError("Invalid entropy coefficient")
        for opt in (model.actor.optimizer, model.critic.optimizer, model.ent_coef_optimizer):
            if not opt.state or not any(float(s.get("step", 0)) > 0 for s in opt.state.values()):
                raise ValueError("Missing trained SAC optimizer state")
        adapter = trainer.native_env
        if adapter.block_schedule is not None and adapter.completed_episodes != epoch:
            raise ValueError("Day scheduler restarted")
        print(f"Native load verified: epoch={epoch}, steps={steps}, "
              f"updates={trainer.agent.updates}, replay={rb.size()}, pos={rb.pos}")
        # The old endpoint is a one-off validation, not a training step to undo.
        # Reconcile ONLY the copied periodic files. Never truncate episodes.csv.
        interval = int(meta["evaluation_interval_episodes"])
        if interval != trainer.evaluator.protocol["evaluation_interval_episodes"]:
            raise ValueError("Evaluation interval changed")
        if epoch % interval:
            trainer.evaluator.reconcile(epoch - 1, meta["horizon"])
            print(f"Excluded parent-only evaluation {epoch} from the child schedule")
        if sha_file(run / "episodes.csv") != meta["training_output_sha256"]["episodes.csv"]:
            raise ValueError("History changed during native resume")
    finally:
        trainer.env.close()
        trainer.eval_env.close()


def _prepare(args, target):
    from PV_experiments.standalone_sac import verify_seed
    root = PROJECT_ROOT
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Target already exists: {target}. Never overwrite it.")
    source = load_experiment(args.source, root)
    if source["training_runtime"] != runtime_identity(root):
        raise ValueError("Restore the exact training runtime. Do not edit frozen hashes.")
    old_run, meta, split = verify_seed(source, args.seed, root)
    epoch = int(meta["final_epoch"])
    end = _budget(args, split, epoch)
    if not end or end <= epoch:
        raise ValueError("The absolute training budget must exceed the parent epoch")
    spec = old_run.parent.parent / "uncertainty_spec.json"
    # Same filesystem, private staging. A failed check cannot leave a target
    # manifest without its checkpoint (the manager treats a missing run as new).
    with tempfile.TemporaryDirectory(prefix="stage_", dir=target.parent) as tmp:
        stage = Path(tmp)
        cfg = initialize_experiment(
            stage.name, seeds=[args.seed], epochs=end, device="cpu", root=root,
            uncertainty_file=spec.relative_to(root).as_posix(), algorithms=["sac"],
            policy_observation_mode=source["policy_observation_mode"])
        for field in ("training_runtime", "dataset_identity", "uncertainty_sha256",
                      "policy_observation_mode", "policy_encoder", "policy_observation_shape"):
            if cfg.get(field) != source.get(field):
                raise ValueError(f"Continuation contract differs in {field}")
        run = run_path(cfg, "sac", args.seed, root)
        shutil.copytree(old_run, run)
        if read_json(run / "run_metadata.json") != meta:
            raise ValueError("Source metadata changed during preparation")
        _verify_copy(run, meta)
        _probe(run, stage / "uncertainty_spec.json", meta)
        child = dict(meta, training_status="paused")
        for key in list(child):
            if key.startswith(("finalization_recover", "quarantined_off_schedule_")) or key in (
                "finished_utc", "training_loop_seconds", "training_output_sha256",
                "final_checkpoint_sha256", "training_identity_sha256"):
                child.pop(key)
        atomic_json(run / "run_metadata.json", child)
        atomic_json(stage / "continuation_parent.json", dict(
            source_experiment=args.source, source_seed=args.seed, source_final_epoch=epoch,
            source_checkpoint_sha256=meta["final_checkpoint_sha256"], target_final_epoch=end,
            continuation_type="resume_from_verified_native_sac_checkpoint",
            copied_entire_run_directory=True,
            history_bytes=(run / "episodes.csv").stat().st_size,
            history_sha256=meta["training_output_sha256"]["episodes.csv"],
            excluded_parent_evaluation=epoch if epoch % meta["evaluation_interval_episodes"] else None))
        cfg["name"] = args.target
        atomic_json(stage / "experiment.json", cfg)
        if target.exists():
            raise FileExistsError(target)
        stage.rename(target)
    print(f"Prepared {args.target}: next episode {epoch+1}, final {end}. Training has not started.")


def _resume(args, target):
    from PV_experiments import train
    from SB3_workspace.policy import require_cpu_runtime
    require_cpu_runtime("cpu")
    cfg = load_experiment(args.target, PROJECT_ROOT)
    parent = read_json(target / "continuation_parent.json")
    if (cfg.get("algorithms") != ["sac"] or cfg["seeds"] != [args.seed]
            or parent["source_seed"] != args.seed or parent["target_final_epoch"] != cfg["epochs"]
            or parent["source_experiment"] != args.source or args.epochs != cfg["epochs"]):
        raise ValueError("Wrong continuation parent, seed or target budget")
    run = run_path(cfg, "sac", args.seed, PROJECT_ROOT)
    state, meta = inspect_training_run(cfg, "sac", args.seed, PROJECT_ROOT)
    if state == "completed":
        print("Already completed and verified")
        return
    if not meta or not (run / "latest.pt").is_file() or not (run / "episodes.csv").is_file():
        raise ValueError("Missing continuation state. Refusing fresh training.")
    with (run / "episodes.csv").open("rb") as stream:
        if hashlib.sha256(stream.read(parent["history_bytes"])).hexdigest() != parent["history_sha256"]:
            raise ValueError("Child no longer contains the verified parent history")
    import torch
    ck = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    start = parent["source_final_epoch"]
    if ck["episode_commit"]["size"] < parent["history_bytes"]:
        raise ValueError("Checkpoint does not commit the entire parent history")
    if not start <= ck["epoch"] < cfg["epochs"]:
        raise ValueError("Checkpoint outside resume range. Diagnose finalization if at target.")
    if ck["epoch"] == start and sha_file(run / "latest.pt") != parent["source_checkpoint_sha256"]:
        raise ValueError("Starting checkpoint is not the verified parent")
    print(f"Resuming {args.target} at episode {ck['epoch']+1}", flush=True)
    del ck
    # main() already holds the same training lock used by train.run().
    cli = train.build_parser().parse_args([
        "--algorithm", "sac", "--name", args.target, "--seeds", str(args.seed),
        "--device", "cpu", "--epochs", str(cfg["epochs"]), "--resume"])
    train._run_locked(cli, PROJECT_ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, help="Absolute final episode budget")
    parser.add_argument("--cycles", type=int, help="Additional complete frozen day cycles")
    parser.add_argument("--resume-only", action="store_true", help="Run an already prepared target")
    args = parser.parse_args()
    if args.source == args.target or args.seed < 0:
        parser.error("Use distinct names and a nonnegative seed")
    if args.cycles is None and args.epochs is None:
        parser.error("Provide --epochs or --cycles")
    if args.resume_only and (args.epochs is None or args.cycles is not None):
        parser.error("--resume-only requires --epochs and no --cycles")
    if args.cycles is not None and args.cycles < 1:
        parser.error("--cycles must be positive")
    if Path.cwd().resolve() != PROJECT_ROOT:
        parser.error("Run from repository root")
    target = base_path(args.target, PROJECT_ROOT)
    source = base_path(args.source, PROJECT_ROOT)
    with ExitStack() as locks:
        for folder in ([target] if args.resume_only else sorted([source, target])):
            locks.enter_context(exclusive_lock(folder.parent / f".{folder.name}.training.lock"))
        if args.resume_only:
            _resume(args, target)
        else:
            _prepare(args, target)


if __name__ == "__main__":
    main()
