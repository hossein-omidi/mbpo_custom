"""Pure regression tests for the fail-closed multirate certificate contract."""
from __future__ import annotations

from copy import deepcopy
from datetime import date
import pytest

from mbpo.audit_support import (
    MULTIRATE_CONVERGENCE_SCHEMA,
    MULTIRATE_CONVERGENCE_TOLERANCES,
    MULTIRATE_REFERENCE_SECONDS,
    MULTIRATE_WEATHER_SAMPLING_SEMANTICS,
    digest,
)
from mbpo.env.simulation_clock import CLOCK
from PostProcessing_MC_patch.tools.verify_mc_environment import validate_convergence_certificate


def _days():
    # Six dates in each meteorological season, spanning six distinct years.
    return [
        date(year, month, 1).isoformat()
        for month in (1, 4, 7, 10)
        for year in range(2018, 2024)
    ]


def _season(month):
    if month in (12, 1, 2):
        return 0
    if month in (3, 4, 5):
        return 1
    if month in (6, 7, 8):
        return 2
    return 3


def _certificate():
    scenario_ids = _days()
    draw_ids = [0, 1]
    steps = [60, 30, 15, 10, 5, MULTIRATE_REFERENCE_SECONDS]
    results = []
    for sid in scenario_ids:
        for draw_id in draw_ids:
            for step in steps:
                failed_coarse = step in (60, 30) and sid == scenario_ids[0] and draw_id == 0
                daily = 0.002 if failed_coarse else (0.0 if step == 1 else 0.0002)
                p95 = 0.08 if failed_coarse else (0.0 if step == 1 else 0.01)
                wrong = 0
                row = {
                    "scenario_id": sid,
                    "draw_id": draw_id,
                    "step_seconds": step,
                    "reference_seconds": 1,
                    "cpu_seconds": 0.1,
                    "max_daily_relative_gross_error": daily,
                    "max_daily_net_error_wh": 0.02 if step != 1 else 0.0,
                    "step_p95_abs_error_wh": p95,
                    "step_max_abs_error_wh": p95 * 1.5,
                    "action_gap_rmse_wh": 0.01 if step != 1 else 0.0,
                    "meaningful_pairs": 20,
                    "wrong_order_pairs": wrong,
                }
                row["pass"] = bool(
                    daily <= MULTIRATE_CONVERGENCE_TOLERANCES["daily_relative"]
                    and p95 <= MULTIRATE_CONVERGENCE_TOLERANCES["step_p95_wh"]
                    and wrong == 0
                )
                results.append(row)

    season_counts = {str(q): sum(_season(date.fromisoformat(s).month) == q for s in scenario_ids)
                     for q in range(4)}
    years = sorted({date.fromisoformat(s).year for s in scenario_ids})
    report = {
        "convergence_schema": MULTIRATE_CONVERGENCE_SCHEMA,
        "clock": CLOCK.contract(),
        "weather_reconstruction": CLOCK.contract()["weather_reconstruction"],
        "weather_sampling_semantics": MULTIRATE_WEATHER_SAMPLING_SEMANTICS,
        "source_identity": {"sources": {"physical.py": "source-digest"}},
        "dataset_identity": {"dataset": "dataset-digest"},
        "uncertainty_spec_sha256": "u" * 64,
        "convergence_script_sha256": "c" * 64,
        "audit_support_sha256": "a" * 64,
        "scenario_ids": scenario_ids,
        "scenario_coverage": {
            "n_scenarios": len(scenario_ids),
            "season_counts": season_counts,
            "years": years,
            "n_years": len(years),
            "diffuse_fraction_min": 0.1,
            "diffuse_fraction_max": 0.9,
            "diffuse_fraction_range": 0.8,
            "n_draws": len(draw_ids),
        },
        "draw_ids": draw_ids,
        "tolerances": dict(MULTIRATE_CONVERGENCE_TOLERANCES),
        "reference_seconds": MULTIRATE_REFERENCE_SECONDS,
        "recommended_seconds": 15,
        "installed_resolution_pass": True,
        "results": results,
        "note": "Test fixture only; not a physical certificate.",
    }
    report["certificate_sha256"] = digest(report)
    return report


def _validate(report, **overrides):
    args = dict(
        clock_contract=CLOCK.contract(),
        train_ids=set(report["scenario_ids"]),
        uncertainty_spec_sha256="u" * 64,
        source_identity={"sources": {"physical.py": "source-digest"}},
        dataset_identity={"dataset": "dataset-digest"},
        convergence_script_sha256="c" * 64,
        audit_support_sha256="a" * 64,
    )
    args.update(overrides)
    return validate_convergence_certificate(report, **args)


def test_complete_two_draw_certificate_is_accepted():
    report = _certificate()
    result = _validate(report)
    assert result["installed_resolution_pass"] is True
    assert result["recommended_seconds"] == 15
    assert result["scenario_count"] == 24
    assert result["draw_count"] == 2


def test_stale_clock_certificate_is_rejected():
    report = _certificate()
    report["clock"]["integration_dt_s"] = 30
    report["certificate_sha256"] = digest({k: v for k, v in report.items() if k != "certificate_sha256"})
    with pytest.raises(ValueError, match="clock differs"):
        _validate(report)


def test_incomplete_scenario_draw_resolution_grid_is_rejected():
    report = _certificate()
    report["results"].pop()
    report["certificate_sha256"] = digest({k: v for k, v in report.items() if k != "certificate_sha256"})
    with pytest.raises(ValueError, match="incomplete"):
        _validate(report)


def test_forged_row_pass_flag_is_rejected():
    report = _certificate()
    coarse = next(x for x in report["results"] if x["step_seconds"] == 30 and x["max_daily_relative_gross_error"] > 0.001)
    coarse["pass"] = True
    report["certificate_sha256"] = digest({k: v for k, v in report.items() if k != "certificate_sha256"})
    with pytest.raises(ValueError, match="pass flag"):
        _validate(report)


def test_single_draw_certificate_is_rejected():
    report = _certificate()
    report["draw_ids"] = [0]
    report["scenario_coverage"]["n_draws"] = 1
    report["results"] = [x for x in report["results"] if x["draw_id"] == 0]
    report["certificate_sha256"] = digest({k: v for k, v in report.items() if k != "certificate_sha256"})
    with pytest.raises(ValueError, match="draw"):
        _validate(report)


def test_training_partition_leak_is_rejected():
    report = _certificate()
    with pytest.raises(ValueError, match="TRAIN"):
        _validate(report, train_ids=set(report["scenario_ids"][1:]))


def test_certificate_digest_tampering_is_rejected():
    report = _certificate()
    report["note"] = "tampered after certification"
    with pytest.raises(ValueError, match="digest"):
        _validate(report)
