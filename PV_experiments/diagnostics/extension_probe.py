"""Tiny controlled regression run. Call inside repo, with the uncertainty file as argument.
Never reads an external checkpoint. Uses a disposable training directory."""

import sys, json, tempfile, torch
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from SAC_workspace.src.training.trainer import SACTrainer
from SAC_workspace.src.config.config import load_config
from mbpo.audit_release import check_final_checkpoint, completed_training_files

if __name__ == "__main__":
    torch.set_num_threads(1)
    cfg = load_config(weather_uncertainty=json.loads(Path(sys.argv[1]).read_text()))
    cfg.algo.update(replay_size=2000, start_steps=190)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for n in (1, 2):
            trainer = SACTrainer(
                cfg,
                root,
                seed=0,
                device="cpu",
                resume=root / "latest.pt" if n == 2 else None,
            )
            print("Requested", n, "restored", trainer.epoch, flush=True)
            try:
                trainer.train(epochs=n)
            finally:
                meta = json.loads((root / "run_metadata.json").read_text())
                print(
                    "Metadata",
                    meta.get("training_status"),
                    meta.get("final_epoch"),
                    "active",
                    meta.get("active_training_session"),
                    flush=True,
                )
            check_final_checkpoint(root, meta)
            if completed_training_files(root, meta) != meta["training_output_sha256"]:
                raise ValueError("artifact mismatch")
            print("Final checks passed", n, flush=True)
