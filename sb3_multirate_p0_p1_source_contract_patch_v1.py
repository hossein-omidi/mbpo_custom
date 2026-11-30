#!/usr/bin/env python3
"""Source-contract installer for the SB3-multirate P0/P1 corrections.

This installer deliberately does not inspect Git HEAD, commit IDs, or branch names.
It locates the repository by its active source-file layout, validates semantic
contracts, prepares every change in memory, parses changed Python files, then
writes atomically with timestamped backups.

Usage from the repository root:
    python sb3_multirate_p0_p1_source_contract_patch_v1.py --check
    python sb3_multirate_p0_p1_source_contract_patch_v1.py --apply
    python sb3_multirate_p0_p1_source_contract_patch_v1.py --verify

The installer is intentionally conservative: if a required source contract is
missing or ambiguous, it stops without writing any file.
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

PATCH_ID = "SB3_MULTIRATE_P0_P1_SOURCE_CONTRACT_V1"


class PatchError(RuntimeError):
    pass


def _find_root(explicit: str | None) -> Path:
    required = (
        "MBPO_workspace/src/dynamics.py",
        "MBPO_workspace/src/ensemble_tools.py",
        "SB3_workspace/workflow.py",
        "PostProcessing_MC_patch/tools/verify_mc_environment.py",
        "mbpo/audit_support.py",
    )
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser().resolve())
    else:
        here = Path.cwd().resolve()
        candidates.extend((here, *here.parents))
    for root in candidates:
        if all((root / rel).is_file() for rel in required):
            return root
    raise PatchError(
        "Could not locate the repository root. Supply --root pointing to the "
        "checkout containing MBPO_workspace/src/dynamics.py, "
        "SB3_workspace/workflow.py and mbpo/audit_support.py."
    )


def _read(root: Path, rel: str) -> str:
    path = root / rel
    if not path.is_file():
        raise PatchError(f"Required source file is missing: {rel}")
    return path.read_text(encoding="utf-8")


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count == 1:
        return text.replace(old, new, 1)
    if count == 0 and new in text:
        return text
    raise PatchError(f"Source contract '{label}' expected one anchor; found {count}.")


def _transform_dynamics(text: str) -> str:
    # Add POWER_NORM to the existing Geometry10 import without relying on lines.
    pattern = re.compile(r"from mbpo\.geometry10 import \((.*?)\)", re.S)
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        if "from mbpo.geometry10 import" in text and "POWER_NORM" in text:
            geometry_ok = True
        else:
            raise PatchError("dynamics.py: expected one Geometry10 parenthesized import contract")
    else:
        m = matches[0]
        body = m.group(1)
        names = {part.strip() for part in body.replace("\n", " ").split(",") if part.strip()}
        if "POWER_NORM" not in names:
            replacement = "from mbpo.geometry10 import (" + body.rstrip() + ", POWER_NORM)"
            text = text[:m.start()] + replacement + text[m.end():]
    if not re.search(r"(?m)^from mbpo\.env\.simulation_clock import CLOCK\s*$", text):
        m = re.search(r"(?m)^from mbpo\.geometry10 import \(.*?\)\s*$", text, re.S)
        if not m:
            raise PatchError("dynamics.py: cannot locate Geometry10 import for CLOCK insertion")
        end = m.end()
        text = text[:end] + "\nfrom mbpo.env.simulation_clock import CLOCK" + text[end:]
    if "POWER_NORM" not in text or "from mbpo.env.simulation_clock import CLOCK" not in text:
        raise PatchError("dynamics.py: required shared constants were not installed")
    return text


def _transform_physical_verifier(text: str) -> str:
    if re.search(r"(?m)^from mbpo\.env\.simulation_clock import CLOCK\s*$", text):
        return text
    anchor = "from mbpo.geometry10 import MODE, STATE_DIM"
    addition = anchor + "\nfrom mbpo.env.simulation_clock import CLOCK"
    return _replace_once(
        text, anchor, addition,
        "module-level SimulationClock import in verify_mc_environment.py",
    )


_CALIBRATION_FUNCTION = '''def calibration_indices(replay, fraction):
    """Return a deterministic whole-day 80/10/10 model partition.

    The replay's persistent train/holdout assignment supplies the first split.
    Each holdout day is then assigned to selection or acceptance by a stable
    hash of its scenario name (with calendar-season salting for ISO dates).
    Membership therefore cannot change when new days enter replay, old rows
    are evicted, or the active day order changes.
    The fixed salt is part of the model-validation protocol; do not change it
    within an experiment.
    """
    import hashlib
    import re
    train, holdout = replay.scenario_split(fraction, seed=0)
    by_sid = {}
    for idx in holdout:
        sid = int(replay.scenario_ids[int(idx)])
        by_sid.setdefault(sid, []).append(int(idx))

    selection, acceptance = [], []
    for sid in sorted(by_sid):
        if sid < 0 or sid >= len(replay.scenario_names):
            raise ValueError("Invalid scenario index in model-validation replay")
        name = str(replay.scenario_names[sid])
        date_match = re.fullmatch(r"\\d{4}-(\\d{2})-\\d{2}", name)
        if date_match:
            month = int(date_match.group(1))
            season = (0 if month in (12, 1, 2) else
                      1 if month in (3, 4, 5) else
                      2 if month in (6, 7, 8) else 3)
            role_key = f"pv-gjs-cal-v1|season-{season}|{name}"
        else:
            # Non-ISO fixture/identifier names remain valid stable scenario keys.
            role_key = "pv-gjs-cal-v1|" + name
        digest = hashlib.sha256(role_key.encode("utf-8")).digest()
        role = "acceptance" if (int.from_bytes(digest[:8], "big") & 1) else "selection"
        (acceptance if role == "acceptance" else selection).extend(by_sid[sid])

    return (np.asarray(train, dtype=np.int64),
            np.asarray(selection, dtype=np.int64),
            np.asarray(acceptance, dtype=np.int64))

'''


def _transform_ensemble_tools(text: str) -> str:
    if "pv-gjs-cal-v1|" in text and "Membership therefore cannot change" in text:
        return text
    pattern = re.compile(
        r"(?ms)^def calibration_indices\(replay, fraction\):\n.*?(?=^def calibration_counts\()"
    )
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise PatchError("ensemble_tools.py: expected one calibration_indices function before calibration_counts")
    m = matches[0]
    return text[:m.start()] + _CALIBRATION_FUNCTION + text[m.end():]


_ACCEPTED_SUPPORT_FUNCTION = '''def accepted_support_distribution(ensemble, states, actions, *, seed,
                                  samples=128, chunk=32, min_accepted=8,
                                  max_std=None):
    """Summarize raw stochastic predictions after the production support gate.

    Unlike ``hierarchical`` (a clipped descriptive diagnostic), this samples
    ``clip_to_bounds=False`` and rejects out-of-support draws. It mirrors the
    learned-channel, epistemic-cutoff and optional GJS rejection rules used by
    ``StructuredFakeEnv.step(project_to_bounds=False)``. It never projects a
    rejected draw onto a physical boundary.

    Returned means/quantiles are NaN for rows with fewer than min_accepted
    retained draws; callers must use the returned ``valid`` mask.
    """
    s = np.asarray(states, dtype=np.float32)
    a = np.asarray(actions, dtype=np.float32)
    samples, chunk, min_accepted = int(samples), int(chunk), int(min_accepted)
    if (s.ndim != 2 or not len(s) or a.shape != (len(s), 2)
            or samples < 1 or chunk < 1 or min_accepted < 1
            or min_accepted > samples):
        raise ValueError("Invalid accepted-support prediction grid")
    if max_std is not None and (not np.isfinite(float(max_std)) or float(max_std) <= 0):
        raise ValueError("max_std must be finite and positive")

    gjs_valid = np.ones(len(s), dtype=bool)
    if getattr(ensemble, "gjs_quantile", None) is not None:
        from MBPO_workspace.src.ensemble_tools import score_and_mean
        scores, _ = score_and_mean(ensemble, s, a)
        threshold = getattr(ensemble, "gjs_threshold", None)
        gjs_valid = (np.zeros(len(s), dtype=bool) if threshold is None
                     else np.asarray(scores, dtype=float) <= float(threshold))

    means = np.full((len(s), 4), np.nan, dtype=np.float64)
    quantiles = np.full((4, len(s), 4), np.nan, dtype=np.float64)
    accepted_counts = np.zeros(len(s), dtype=np.int64)
    rng = np.random.default_rng(int(seed))

    for start in range(0, len(s), chunk):
        stop = min(start + chunk, len(s))
        x = s[start:stop]
        act = a[start:stop]
        n = len(x)
        outcome, uncertainty = ensemble.predict_outcome(
            np.tile(x, (samples, 1)), np.tile(act, (samples, 1)),
            stochastic=True, rng=rng, record=False, clip_to_bounds=False)
        outcome = np.asarray(outcome, dtype=np.float64).reshape(samples, n, 4)
        uncertainty = np.asarray(uncertainty, dtype=np.float64).reshape(samples, n)
        raw_next = x[None, :, :3].astype(np.float64) + outcome[:, :, :3]
        interval_mean = outcome[:, :, 3]
        valid = (np.isfinite(outcome).all(axis=2)
                 & np.isfinite(uncertainty) & (uncertainty >= 0)
                 & np.isfinite(raw_next).all(axis=2)
                 & ((raw_next >= 0.0) & (raw_next <= 1.0)).all(axis=2)
                 & np.isfinite(interval_mean)
                 & (interval_mean >= 0.0) & (interval_mean <= 1.0))
        if max_std is not None:
            valid &= uncertainty <= float(max_std)
        valid &= gjs_valid[start:stop][None, :]

        for j in range(n):
            values = np.column_stack((raw_next[:, j, :], interval_mean[:, j]))[valid[:, j]]
            accepted_counts[start + j] = len(values)
            if len(values) >= min_accepted:
                means[start + j] = values.mean(axis=0)
                quantiles[:, start + j, :] = np.quantile(
                    values, [0.025, 0.05, 0.95, 0.975], axis=0)

    return {
        "mean": means,
        "quantiles": quantiles,
        "accepted_counts": accepted_counts,
        "acceptance_fraction": accepted_counts.astype(np.float64) / float(samples),
        "valid": accepted_counts >= min_accepted,
        "samples_per_transition": samples,
        "min_accepted_draws": min_accepted,
    }


'''


def _transform_audit_support(text: str) -> str:
    if "def accepted_support_distribution(" in text:
        return text
    anchor = "def conditional_power_rmse(ensemble, states, actions, next_states):"
    if text.count(anchor) != 1:
        raise PatchError("audit_support.py: expected one conditional_power_rmse insertion contract")
    return text.replace(anchor, _ACCEPTED_SUPPORT_FUNCTION + anchor, 1)


_NUMERIC_METRICS = (
    "model_val_nll", "model_val_dni_rmse_norm", "model_val_dhi_rmse_norm",
    "model_val_power_rmse_norm", "model_val_interval_mean_power_rmse_norm",
    "model_persistence_interval_mean_power_rmse_norm",
    "model_skill_interval_mean_power_vs_persistence",
    "model_holdout_stochastic_acceptance", "model_holdout_accepted_interval_rmse_norm",
    "model_holdout_stochastic_reward_rmse_kwh", "model_holdout_persistence_reward_rmse_kwh",
    "model_holdout_stochastic_reward_skill_vs_persistence",
    "model_holdout_min_acceptance_fraction", "model_holdout_acceptance_day_fraction",
    "model_holdout_stochastic_reward_skill_bootstrap_lcb",
    "model_holdout_stochastic_reward_skill_bootstrap_ucb",
    "model_holdout_bootstrap_days", "model_holdout_bootstrap_replicates",
    "model_holdout_bootstrap_confidence", "model_selection_rows",
    "model_selection_scenarios", "model_acceptance_rows", "model_acceptance_scenarios",
    "model_acceptance_split_enabled", "model_acceptance_min_required_days",
    "model_holdout_stochastic_draws", "model_holdout_stochastic_rows",
    "model_holdout_accepted_draws", "model_holdout_accepted_days",
    "model_holdout_min_accepted_draws_per_day", "model_holdout_rows",
    "model_mean_epistemic_std_norm", "model_persistence_power_rmse_norm",
    "model_skill_power_vs_persistence", "model_skill_all_channels_vs_persistence",
    "model_holdout_scenarios", "model_train_scenarios", "gjs_threshold",
    "gjs_selection_days", "gjs_selection_rows", "gjs_calibration_days",
    "gjs_calibration_rows", "gjs_min_required_days", "gjs_calibration_acceptance",
    "gjs_calibration_power_rmse", "gjs_calibration_accepted_power_rmse",
    "gjs_calibration_interval_rmse", "gjs_calibration_accepted_interval_rmse",
    "gjs_rejected", "model_expired_transitions",
)

_WORKFLOW_METRIC_HELPER = '''MODEL_TEXT_METRICS = (
    "model_holdout_bootstrap_role", "model_metrics_role", "model_skipped",
)


def _append_model_metrics(row, metrics):
    """Append typed model diagnostics without overwriting replay-owned fields."""
    for key in MODEL_METRICS:
        value = metrics.get(key, float("nan"))
        if value is None:
            row[key] = float("nan")
        elif isinstance(value, (str, bytes)) or not np.isscalar(value):
            raise TypeError(f"Model metric {key!r} must be numeric, got {type(value).__name__}")
        else:
            row[key] = float(value)
    # Keep a stable CSV schema while preserving descriptive metadata as text.
    for key in MODEL_TEXT_METRICS:
        value = metrics.get(key)
        row[key] = "" if value is None else str(value)
    return row


'''


def _transform_workflow(text: str) -> str:
    # Rebuild the numeric registry from the current source tuple, preserving
    # all existing numeric diagnostics while removing text/replay-owned keys.
    line_matches = list(re.finditer(r"(?m)^MODEL_METRICS[ \t]*=[ \t]*(\([^\n]*\))[ \t]*$", text))
    if len(line_matches) != 1:
        if "MODEL_TEXT_METRICS" in text and "def _append_model_metrics" in text:
            metric_match = re.search(r"(?m)^MODEL_METRICS[ \t]*=[ \t]*(\([^\n]*\))[ \t]*$", text)
            if not metric_match:
                raise PatchError("workflow.py: MODEL_METRICS assignment missing")
            current = ast.literal_eval(metric_match.group(1))
            forbidden = {"model_holdout_bootstrap_role", "model_sample_draws_per_pool_item", "model_reuse_cap_per_episode"}
            if any(k in current for k in forbidden) or len(current) != len(set(current)):
                raise PatchError("workflow.py: partially patched metric registry is inconsistent")
        else:
            raise PatchError("workflow.py: expected one one-line MODEL_METRICS tuple")
    else:
        m = line_matches[0]
        old_items = ast.literal_eval(m.group(1))
        forbidden = {"model_holdout_bootstrap_role", "model_sample_draws_per_pool_item", "model_reuse_cap_per_episode"}
        items = tuple(dict.fromkeys(k for k in old_items if k not in forbidden))
        replacement = "MODEL_METRICS = " + repr(items)
        text = text[:m.start()] + replacement + text[m.end():]

    if "MODEL_TEXT_METRICS =" not in text:
        anchor = re.search(r"(?m)^MODEL_METRICS[ \t]*=[ \t]*\([^\n]*\)[ \t]*$", text)
        if not anchor:
            raise PatchError("workflow.py: cannot place typed model metric metadata")
        text = text[:anchor.end()] + "\n\n" + _WORKFLOW_METRIC_HELPER + text[anchor.end():]
    elif "def _append_model_metrics(" not in text:
        raise PatchError("workflow.py: text metric registry exists without its serializer")

    old_loop = re.compile(
        r"(?m)^(?P<indent>[ \t]*)for k in MODEL_METRICS:\n"
        r"(?P=indent)    row\[k\] = float\(owner\.latest_model_metrics\.get\(k,float\('nan'\)\)\)\n"
        r"(?P=indent)rb\.batch_counts\.clear\(\)"
    )
    if "_append_model_metrics(row, owner.latest_model_metrics)" not in text:
        matches = list(old_loop.finditer(text))
        if len(matches) != 1:
            raise PatchError("workflow.py: expected one numeric model-metric serialization loop")
        m = matches[0]
        indent = m.group("indent")
        replacement = indent + "_append_model_metrics(row, owner.latest_model_metrics)\n" + indent + "rb.batch_counts.clear()"
        text = text[:m.start()] + replacement + text[m.end():]

    # Preserve the actual per-episode model exposure in the CSV, independently
    # of the ensemble's model-metric registry.
    old_exposure = "synthetic_samples_used=int(sum(nm)),real_samples_used=int(sum(nr)),"
    new_exposure = (
        old_exposure
        + "actual_synthetic_minibatch_fraction=float(sum(nm)/max(sum(nm)+sum(nr),1)),"
        + "synthetic_updates=int(sum(n > 0 for n in nm)),"
    )
    if "actual_synthetic_minibatch_fraction=float(sum(nm)/max(sum(nm)+sum(nr),1))" not in text:
        text = _replace_once(text, old_exposure, new_exposure, "per-episode synthetic replay exposure")
    return text


def _transform_native_test(text: str) -> str:
    start = text.find("def test_reference_time_grid_is_strictly_five_minutes():")
    if start < 0:
        raise PatchError("test_native_runtime.py: reference-grid test function not found")
    end = text.find("\n\nclass Inject", start)
    if end < 0:
        raise PatchError("test_native_runtime.py: cannot locate reference-grid test boundary")
    block = text[start:end]
    if "self.multirate_enabled=True" not in block:
        block = _replace_once(
            block, "            self.unwrapped=self\n",
            "            self.unwrapped=self\n            self.multirate_enabled=True\n",
            "multirate-enabled reference-grid test fixture",
        )
    if "non_multirate.multirate_enabled=False" not in block:
        anchor = "    assert validate_reference_grid(PhysicalGrid())['interval_seconds']==300\n"
        addition = anchor + (
            "    non_multirate=PhysicalGrid()\n"
            "    non_multirate.multirate_enabled=False\n"
            "    with pytest.raises(ValueError, match='multirate'):\n"
            "        validate_reference_grid(non_multirate)\n"
        )
        block = _replace_once(block, anchor, addition, "negative multirate reference-grid test")
    text = text[:start] + block + text[end:]

    if "def test_model_metric_schema_separates_numeric_text_and_replay_fields():" not in text:
        anchor = "\n\nclass Inject"
        test = '''


def test_model_metric_schema_separates_numeric_text_and_replay_fields():
    from SB3_workspace.workflow import MODEL_METRICS, MODEL_TEXT_METRICS, _append_model_metrics

    assert len(MODEL_METRICS) == len(set(MODEL_METRICS))
    assert "model_holdout_bootstrap_role" not in MODEL_METRICS
    assert "model_sample_draws_per_pool_item" not in MODEL_METRICS
    assert "model_reuse_cap_per_episode" not in MODEL_METRICS
    assert "model_holdout_bootstrap_role" in MODEL_TEXT_METRICS

    row = {"model_sample_draws_per_pool_item": 2.5,
           "model_reuse_cap_per_episode": 8.0}
    _append_model_metrics(row, {
        "model_val_nll": 0.25,
        "model_holdout_bootstrap_role": "independent_model_acceptance_days; stability diagnostic only",
        "model_metrics_role": "selection_diagnostics_plus_independent_acceptance_gate",
        "model_skipped": "",
    })
    assert row["model_val_nll"] == 0.25
    assert row["model_holdout_bootstrap_role"].startswith("independent_model_acceptance_days")
    assert row["model_sample_draws_per_pool_item"] == 2.5
    assert row["model_reuse_cap_per_episode"] == 8.0
    assert row["model_skipped"] == ""
    with pytest.raises(TypeError, match="must be numeric"):
        _append_model_metrics({}, {"model_val_nll": "not-a-number"})
'''
        if text.count(anchor) != 1:
            raise PatchError("test_native_runtime.py: cannot insert metric serialization regression test")
        text = text.replace(anchor, test + anchor, 1)
    return text


_ACCEPTED_SUPPORT_TEST = '''


def test_accepted_support_distribution_rejects_raw_out_of_bounds_draws():
    from mbpo.audit_support import accepted_support_distribution

    class ToyEnsemble:
        gjs_quantile = None
        def predict_outcome(self, states, actions, *, stochastic, rng, record, clip_to_bounds):
            assert stochastic is True and record is False and clip_to_bounds is False
            out = np.zeros((len(states), 4), dtype=float)
            # Inputs are tiled sample-major: every draw for state 0 is out of
            # support; every draw for state 1 is supported.
            out[:, 0] = np.where(np.arange(len(states)) % 2 == 0, 0.9, 0.1)
            out[:, 3] = 0.4
            return out, np.zeros(len(states), dtype=float)

    states = np.full((2, 10), 0.2, dtype=np.float32)
    actions = np.zeros((2, 2), dtype=np.float32)
    result = accepted_support_distribution(
        ToyEnsemble(), states, actions, seed=7, samples=4, chunk=2, min_accepted=2)
    np.testing.assert_array_equal(result["accepted_counts"], [0, 4])
    np.testing.assert_array_equal(result["valid"], [False, True])
    assert np.isnan(result["mean"][0]).all()
    np.testing.assert_allclose(result["mean"][1, :3], [0.3, 0.2, 0.2])
    assert result["mean"][1, 3] == 0.4
'''


def _transform_mbpo_validation_test(text: str) -> str:
    anchor = "from MBPO_workspace.src.ensemble_tools import (\n    day_balanced_indices, stochastic_reward_metrics, calibration_ready,\n)"
    addition = "from MBPO_workspace.src.ensemble_tools import (\n    day_balanced_indices, stochastic_reward_metrics, calibration_ready, calibration_indices,\n)"
    text = _replace_once(text, anchor, addition, "calibration_indices test import")

    pattern = re.compile(r"(?ms)^class _WholeDayReplay:\n.*\Z")
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise PatchError("test_multirate_validation.py: expected one terminal _WholeDayReplay fixture/test block")
    replacement = '''class _WholeDayReplay:
    def __init__(self,n_days,active_days=None):
        buckets={0:[],1:[]}; i=0
        while min(map(len,buckets.values()))<n_days//2:
            name=f'day-{i}'
            parity=int.from_bytes(hashlib.sha256(('pv-gjs-cal-v1|'+name).encode()).digest()[:8],'big')%2
            if len(buckets[parity])<n_days//2:
                buckets[parity].append(name)
            i+=1
        self.scenario_names=buckets[0]+buckets[1]
        all_ids=np.repeat(np.arange(n_days),16)
        self.scenario_ids=(all_ids if active_days is None else
                           all_ids[np.isin(all_ids,np.asarray(active_days,dtype=int))])
    def scenario_split(self,fraction,seed=0):
        return np.array([],dtype=int),np.arange(len(self.scenario_ids),dtype=int)


def _calibration_role_map(replay):
    _train,selection,acceptance=calibration_indices(replay,.2)
    roles={}
    for idx in selection:
        roles[int(replay.scenario_ids[idx])]="selection"
    for idx in acceptance:
        sid=int(replay.scenario_ids[idx])
        assert sid not in roles
        roles[sid]="acceptance"
    return roles


def test_gjs_calibration_requires_eight_independent_days_per_side():
    assert not calibration_ready(_WholeDayReplay(8),.2,min_days=8)
    assert calibration_ready(_WholeDayReplay(16),.2,min_days=8)


def test_model_selection_and_acceptance_membership_is_stable_when_active_days_change():
    full=_WholeDayReplay(16)
    full_roles=_calibration_role_map(full)
    active=[0,1,2,3,8,9,10,11,12,13,14,15]
    reduced=_WholeDayReplay(16,active_days=active)
    reduced_roles=_calibration_role_map(reduced)
    assert reduced_roles == {sid:role for sid,role in full_roles.items() if sid in set(active)}


def test_accepted_support_distribution_rejects_raw_out_of_bounds_draws():
    from mbpo.audit_support import accepted_support_distribution

    class ToyEnsemble:
        gjs_quantile = None
        def predict_outcome(self, states, actions, *, stochastic, rng, record, clip_to_bounds):
            assert stochastic is True and record is False and clip_to_bounds is False
            out=np.zeros((len(states),4),dtype=float)
            out[:,0]=np.where(np.arange(len(states))%2==0,.9,.1)
            out[:,3]=.4
            return out,np.zeros(len(states),dtype=float)

    states=np.full((2,10),.2,dtype=np.float32)
    actions=np.zeros((2,2),dtype=np.float32)
    result=accepted_support_distribution(ToyEnsemble(),states,actions,
        seed=7,samples=4,chunk=2,min_accepted=2)
    np.testing.assert_array_equal(result['accepted_counts'],[0,4])
    np.testing.assert_array_equal(result['valid'],[False,True])
    assert np.isnan(result['mean'][0]).all()
    np.testing.assert_allclose(result['mean'][1,:3],[.3,.2,.2])
    assert result['mean'][1,3]==.4
'''
    m = matches[0]
    return text[:m.start()] + replacement + "\n" + text[m.end():]


def _transform_model_validation(text: str) -> str:
    import_anchor = (
        "from mbpo.audit_support import hierarchical, diagnostic_seed, conditional_power_rmse, "
        "counterfactual_metrics as action_metrics, envelope_counts"
    )
    import_new = import_anchor + ", accepted_support_distribution"
    if "accepted_support_distribution" not in import_anchor and import_new not in text:
        text = _replace_once(text, import_anchor, import_new, "accepted-support validation import")

    # A new additive diagnostic changes the model-validation report schema.
    text = text.replace('validation_schema=4,', 'validation_schema=5,')
    text = text.replace('"validation_schema": 4,', '"validation_schema": 5,')
    # Include the new replay-use counter in the existing episode aggregation.
    if '"synthetic_updates"' not in text:
        text = _replace_once(
            text, '"real_samples_used", "model_fit_attempted"',
            '"real_samples_used", "synthetic_updates", "model_fit_attempted"',
            "synthetic update count in model-validation accounting",
        )

    anchor = "        external_metrics['conditional_power_rmse_norm_actual_next_weather']=conditional_power_rmse(ensemble,states,actions,next_states)\n"
    if 'external_metrics["accepted_support_stochastic_distribution"]' not in text:
        block = '''        accepted_support = accepted_support_distribution(
            ensemble, states, actions,
            seed=diagnostic_seed(seed, 'external-accepted-support', args.realization_id),
            samples=128, chunk=32, min_accepted=8,
            max_std=m.uncertainty_max_std)
        accepted_counts = accepted_support["accepted_counts"]
        accepted_fraction = accepted_support["acceptance_fraction"]
        accepted_valid = accepted_support["valid"]
        accepted_metrics = {
            "semantics": "raw_stochastic_draws_conditioned_on_production_support_and_uncertainty_gates",
            "channel_error_scale": "next_minus_current_state",
            "samples_per_transition": int(accepted_support["samples_per_transition"]),
            "min_accepted_draws_per_transition": int(accepted_support["min_accepted_draws"]),
            "n_transitions": int(len(states)),
            "n_transitions_with_minimum_accepted_draws": int(accepted_valid.sum()),
            "n_transitions_without_accepted_draws": int((accepted_counts == 0).sum()),
            "mean_acceptance_fraction": float(np.mean(accepted_fraction)),
            "p05_acceptance_fraction": float(np.quantile(accepted_fraction, 0.05)),
            "conditional_channel_metrics": None,
            "conditional_reward_metrics": None,
        }
        if np.any(accepted_valid):
            actual_channels = np.column_stack((next_states[:, :3], interval_power))
            predicted_channels = accepted_support["mean"][accepted_valid]
            accepted_q = accepted_support["quantiles"][:, accepted_valid, :]
            baseline_channels = np.column_stack((states[:, :3], states[:, 2]))[accepted_valid]
            actual_channel_delta = actual_channels[accepted_valid] - baseline_channels
            predicted_channel_delta = predicted_channels - baseline_channels
            accepted_q_delta = accepted_q - baseline_channels[None, :, :]
            channel_metrics = _channel_metrics(
                actual_channel_delta, predicted_channel_delta)
            for j, channel in enumerate(CHANNELS):
                channel_metrics[channel]["coverage_90"] = float(np.mean(
                    (actual_channel_delta[:, j] >= accepted_q_delta[1, :, j])
                    & (actual_channel_delta[:, j] <= accepted_q_delta[2, :, j])))
                channel_metrics[channel]["coverage_95"] = float(np.mean(
                    (actual_channel_delta[:, j] >= accepted_q_delta[0, :, j])
                    & (actual_channel_delta[:, j] <= accepted_q_delta[3, :, j])))
            energy_factor = fake_env.power_norm * fake_env.interval_hours / 1000.0
            actual_gross = interval_power[accepted_valid] * energy_factor
            movement_cost = actual_gross - rewards[accepted_valid]
            predicted_reward = predicted_channels[:, 3] * energy_factor - movement_cost
            reward_error = predicted_reward - rewards[accepted_valid]
            reward_quantiles = accepted_q[:, :, 3] * energy_factor - movement_cost[None, :]
            accepted_metrics["conditional_channel_metrics"] = channel_metrics
            accepted_metrics["conditional_reward_metrics"] = {
                "rmse_kwh": _rmse(reward_error),
                "mae_kwh": float(np.mean(np.abs(reward_error))),
                "bias_kwh": float(np.mean(reward_error)),
                "coverage_90": float(np.mean(
                    (rewards[accepted_valid] >= reward_quantiles[1])
                    & (rewards[accepted_valid] <= reward_quantiles[2]))),
                "coverage_95": float(np.mean(
                    (rewards[accepted_valid] >= reward_quantiles[0])
                    & (rewards[accepted_valid] <= reward_quantiles[3]))),
            }
        external_metrics["accepted_support_stochastic_distribution"] = accepted_metrics
'''
        text = _replace_once(text, anchor, anchor + block, "external accepted-support stochastic validation")

    old_interpretation = (
        '                "Predictive coverage uses empirical quantiles of hierarchical clipped weather and power samples; total SD is not epistemic uncertainty. Ensemble disagreement remains the deterministic plug-in diagnostic.",'
    )
    new_interpretation = (
        '                "Hierarchical predictive intervals are clipped descriptive diagnostics; accepted_support_stochastic_distribution separately evaluates raw draws after the production support/uncertainty rejection rules. Neither is a formal probabilistic guarantee. Ensemble disagreement remains the deterministic plug-in diagnostic.",'
    )
    if new_interpretation not in text:
        text = _replace_once(text, old_interpretation, new_interpretation,
                             "explicit clipped-versus-accepted predictive semantics")
    return text


def _transform_evaluate_schema(text: str) -> str:
    old = "if d.get('validation_schema')!=4 or d.get('clock_contract')!=CLOCK.contract():"
    new = "if d.get('validation_schema')!=5 or d.get('clock_contract')!=CLOCK.contract():"
    return _replace_once(text, old, new, "model-validation schema-5 consumer")


def _transform_requirements(text: str) -> str:
    additions = []
    if not re.search(r"(?m)^stable-baselines3\s*==\s*2\.7\.1\s*$", text):
        additions.append("stable-baselines3==2.7.1")
    if not re.search(r"(?m)^gymnasium\s*==\s*1\.2\.2\s*$", text):
        additions.append("gymnasium==1.2.2")
    if additions:
        if "gym==0.26.2" not in text:
            raise PatchError("requirements-sac.txt: expected the existing legacy Gym physical dependency")
        text = text.rstrip() + (
            "\n\n# Native SB3/Gymnasium adapter; legacy Gym remains for the physical simulator.\n"
            + "\n".join(additions) + "\n"
        )
    return text


def _transform_all(root: Path) -> dict[str, str]:
    transforms = {
        "MBPO_workspace/src/dynamics.py": _transform_dynamics,
        "PostProcessing_MC_patch/tools/verify_mc_environment.py": _transform_physical_verifier,
        "MBPO_workspace/src/ensemble_tools.py": _transform_ensemble_tools,
        "SB3_workspace/workflow.py": _transform_workflow,
        "SB3_workspace/tests/test_native_runtime.py": _transform_native_test,
        "MBPO_workspace/tests/test_multirate_validation.py": _transform_mbpo_validation_test,
        "mbpo/audit_support.py": _transform_audit_support,
        "MBPO_workspace/workflows/06_model_validation.py": _transform_model_validation,
        "PV_experiments/evaluate.py": _transform_evaluate_schema,
        "SAC_workspace/requirements-sac.txt": _transform_requirements,
    }
    result = {}
    for rel, transform in transforms.items():
        before = _read(root, rel)
        after = transform(before)
        if rel.endswith(".py"):
            try:
                ast.parse(after, filename=rel)
            except SyntaxError as exc:
                raise PatchError(f"Transformed Python source does not parse: {rel}: {exc}") from exc
        result[rel] = after
    _postconditions(result)
    return result


def _postconditions(files: dict[str, str]) -> None:
    dynamics = files["MBPO_workspace/src/dynamics.py"]
    verifier = files["PostProcessing_MC_patch/tools/verify_mc_environment.py"]
    tools = files["MBPO_workspace/src/ensemble_tools.py"]
    workflow = files["SB3_workspace/workflow.py"]
    support = files["mbpo/audit_support.py"]
    model_validation = files["MBPO_workspace/workflows/06_model_validation.py"]
    evaluate = files["PV_experiments/evaluate.py"]
    requirements = files["SAC_workspace/requirements-sac.txt"]

    metric_tree = ast.parse(workflow)
    metric_assignment = next((node for node in metric_tree.body
                              if isinstance(node, ast.Assign)
                              and any(isinstance(target, ast.Name) and target.id == "MODEL_METRICS"
                                      for target in node.targets)), None)
    numeric_metrics = ast.literal_eval(metric_assignment.value) if metric_assignment else ()
    forbidden_metrics = {"model_holdout_bootstrap_role", "model_sample_draws_per_pool_item",
                         "model_reuse_cap_per_episode"}
    required = (
        ("dynamics shared constants", "from mbpo.env.simulation_clock import CLOCK" in dynamics and "POWER_NORM" in dynamics),
        ("physical verifier shared clock", bool(re.search(r"(?m)^from mbpo\.env\.simulation_clock import CLOCK\s*$", verifier))),
        ("stable calibration hash", "pv-gjs-cal-v1|" in tools and "Membership therefore cannot change" in tools),
        ("typed workflow metrics", "def _append_model_metrics(" in workflow and "MODEL_TEXT_METRICS" in workflow),
        ("numeric metric registry", bool(numeric_metrics) and len(numeric_metrics) == len(set(numeric_metrics)) and not (set(numeric_metrics) & forbidden_metrics)),
        ("accepted support helper", "def accepted_support_distribution(" in support),
        ("model validation accepted distribution", 'external_metrics["accepted_support_stochastic_distribution"]' in model_validation),
        ("model validation schema-5 producers", 'validation_schema=5,' in model_validation and '"validation_schema": 5,' in model_validation),
        ("model validation schema consumer", "validation_schema')!=5" in evaluate),
        ("SB3 requirement", "stable-baselines3==2.7.1" in requirements),
        ("Gymnasium requirement", "gymnasium==1.2.2" in requirements),
    )
    failed = [name for name, ok in required if not ok]
    if failed:
        raise PatchError("Postcondition failure: " + ", ".join(failed))


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None, help="Repository root; auto-detected from the current directory if omitted")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validate contracts and report pending changes without writing")
    mode.add_argument("--apply", action="store_true", help="Apply all corrections after full preflight")
    mode.add_argument("--verify", action="store_true", help="Verify the patch is already applied and Python sources parse")
    args = parser.parse_args(argv)

    root = _find_root(args.root)
    print(f"Repository root: {root}")
    print(f"Patch: {PATCH_ID}")
    print("Git HEAD/branch/commit checks: not used")

    transformed = _transform_all(root)
    changed = [rel for rel, content in transformed.items() if _read(root, rel) != content]

    if args.check:
        if changed:
            print("Source-contract preflight: PASS; changes are ready:")
            for rel in changed:
                print(f"  NEEDS PATCH  {rel}")
        else:
            print("Source-contract preflight: PASS; patch is already applied.")
        return 0

    if args.verify:
        if changed:
            print("Verification failed; these source contracts still need correction:")
            for rel in changed:
                print(f"  NOT APPLIED  {rel}")
            return 2
        for rel, content in transformed.items():
            if rel.endswith(".py"):
                ast.parse(content, filename=rel)
        print(f"PASS: {len(transformed)} source files satisfy the patched contracts and parse successfully.")
        return 0

    if not changed:
        print("No changes needed; patch is already applied.")
        return 0

    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_root = root / ".patch_backups" / f"sb3_multirate_p0_p1_{stamp}"
    originals = {rel: _read(root, rel) for rel in changed}
    for rel, content in originals.items():
        backup = backup_root / rel
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_text(content, encoding="utf-8")

    written = []
    try:
        for rel in changed:
            _write_atomic(root / rel, transformed[rel])
            written.append(rel)
        # Re-read and verify idempotence after the complete write transaction.
        verified = _transform_all(root)
        still_changed = [rel for rel, content in verified.items() if _read(root, rel) != content]
        if still_changed:
            raise PatchError("Post-write verification is not idempotent: " + ", ".join(still_changed))
    except Exception:
        for rel in reversed(written):
            _write_atomic(root / rel, originals[rel])
        raise

    print(f"PASS: applied {len(changed)} source-contract corrections.")
    print(f"Backups: {backup_root}")
    for rel in changed:
        print(f"  UPDATED  {rel}")
    print("\nNext: run the Ruff and pytest commands in the accompanying README.")
    print("Regenerate the multirate convergence receipt only after these source changes are final; do not edit the receipt manually.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PatchError as exc:
        print(f"PATCH REFUSED: {exc}", file=sys.stderr)
        raise SystemExit(2)
