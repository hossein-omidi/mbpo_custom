"""Timing, failed sealing and standalone extension regressions without NSRDB data."""

import csv
import json
from types import SimpleNamespace
import pytest
from PV_experiments.recover_sac_finalization import _reconciled_training_time
from SAC_workspace.src.training.experiment_protocol import (
    PeriodicEvaluator,
    finish_run_metadata,
    start_training_session,
)
from SAC_workspace.src.training.trainer import SACTrainer


@pytest.mark.parametrize(
    "defect", ["absent", "wrong_sum", "gap", "negative", "wrong_endpoint", "overlap"]
)
def test_untrustworthy_measured_ledger_uses_logged_lower_bound(defect):
    rows = [
        dict(
            starting_epoch=i,
            final_epoch=i + 1,
            training_session_seconds=10.0,
            status="completed",
        )
        for i in range(2)
    ]
    meta = dict(
        training_sessions=rows,
        training_timing_source="sum_of_measured_training_sessions",
        training_timing_complete=True,
        final_epoch=2,
        cumulative_training_seconds=20.0,
        training_loop_seconds=20.0,
    )
    if defect == "absent":
        del meta["training_sessions"]
    if defect == "wrong_sum":
        meta["training_loop_seconds"] = 999.0
    if defect == "gap":
        rows[0]["final_epoch"] = 0
    if defect == "negative":
        rows[0]["training_session_seconds"] = -1.0
        rows[1]["training_session_seconds"] = 21.0
    if defect == "wrong_endpoint":
        rows[1]["final_epoch"] = 3
    if defect == "overlap":
        rows[1]["starting_epoch"] = 0
    seconds, source, *_ = _reconciled_training_time(
        meta, [dict(episode_seconds=5)] * 2, [dict(evaluation_seconds=2)]
    )
    assert seconds == 12 and "sum_of_committed" in source


def test_failed_seal_records_elapsed_without_claiming_success(tmp_path, monkeypatch):
    path = tmp_path / "run_metadata.json"
    path.write_text("{}")
    (tmp_path / "training_identity.json").write_text("{}")
    start_training_session(tmp_path, starting_epoch=0)

    def reject(*args):
        raise ValueError("broken marker")

    monkeypatch.setattr("mbpo.audit_release.check_final_checkpoint", reject)
    with pytest.raises(ValueError, match="broken marker"):
        finish_run_metadata(
            tmp_path, final_epoch=1, env_steps=195, training_seconds=3.0
        )
    meta = json.loads(path.read_text())
    assert meta["training_status"] == meta["training_sessions"][0]["status"] == "failed"
    assert meta["training_loop_seconds"] == 3 and "active_training_session" not in meta


@pytest.mark.parametrize("defect", [None, "marker", "unknown", "updates"])
def test_standalone_extension_preserves_only_verified_parent(tmp_path, defect):
    owner = SACTrainer.__new__(SACTrainer)
    owner.outdir = tmp_path
    owner.env = SimpleNamespace(horizon=195)
    owner._episode_path = tmp_path / "episodes.csv"
    owner._episode_path.write_text("epoch,updates\n1,2\n2,4\n")
    path = tmp_path / "run_metadata.json"
    path.write_text("{}")
    start_training_session(tmp_path, starting_epoch=0)
    finish_run_metadata(tmp_path, final_epoch=1, env_steps=195, training_seconds=2.0)
    start_training_session(tmp_path, starting_epoch=1)
    if defect == "unknown":
        path.write_text("{}")
    ev = owner.evaluator = PeriodicEvaluator.__new__(PeriodicEvaluator)
    ev.algorithm = "sac"
    ev.seed = 0
    ev.validation_ids = ["D"]
    ev.eval_dir = tmp_path / "periodic_evaluation"
    ev.snapshot_dir = tmp_path / "policy_snapshots"
    ev.eval_dir.mkdir()
    ev.snapshot_dir.mkdir()
    base = "epoch,env_steps,algorithm,seed,updates,"
    paths = [ev.eval_dir / "evaluations.csv", ev.eval_dir / "evaluation_days.csv"]
    paths[0].write_text(
        base + "mean_net_energy_kwh\n1,195,sac,0,2,1\n2,390,sac,0,4,1\n"
    )
    paths[1].write_text(
        base + "scenario_id,net_energy_kwh\n1,195,sac,0,2,D,1\n2,390,sac,0,4,D,1\n"
    )
    for epoch in (1, 2):
        (ev.snapshot_dir / f"sac_seed0_epoch{epoch:05d}.pt").write_bytes(b"fixture")
        (ev.eval_dir / f"complete_{epoch:05d}.json").write_text(
            json.dumps(ev._evaluation_manifest(epoch, epoch * 195))
        )
    original = [p.read_bytes() for p in paths]
    if defect == "marker":
        (ev.eval_dir / "complete_00001.json").write_text("{}")
    if defect == "updates":
        owner._episode_path.write_text("epoch,updates\n1,3\n2,4\n")
    if defect:
        with pytest.raises(ValueError):
            owner._archive_inherited_evaluations(2, 50)
        assert original == [p.read_bytes() for p in paths]
        return
    owner._archive_inherited_evaluations(2, 50)
    owner._archive_inherited_evaluations(2, 50)
    (backup,) = ev.eval_dir.glob("former_finals_*")
    assert original == [(backup / p.name).read_bytes() for p in paths]
    assert ev.has_evaluation(epoch=2, env_steps=390)
    for p in paths:
        with p.open() as stream:
            assert [r["epoch"] for r in csv.DictReader(stream)] == ["2"]
