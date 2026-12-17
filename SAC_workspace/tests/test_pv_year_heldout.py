
"""Regression tests for the optional year-held-out NSRDB protocol."""
from SAC_workspace.src.training.experiment_protocol import (
    build_year_heldout_protocol_from_rows,
    canonical_json_sha256,
)


def make_rows(years=(2019, 2020, 2021)):
    rows = []
    for year in years:
        for month in range(1, 13):
            for day in (1, 8, 15, 22):
                rows.append({
                    "scenario_id": f"custom-{year}-{month:02d}-{day:02d}",
                    "source_year": year,
                    "year": year,
                    "month": month,
                    "day": day,
                })
    return rows


def test_year_heldout_uses_all_heldout_rows_and_preserves_source_years():
    rows = make_rows()
    protocol = build_year_heldout_protocol_from_rows(
        rows, manifest_sha256="a" * 64, heldout_year=2021,
        split_seed=17, validation_days_per_month=1)
    heldout = {row["scenario_id"] for row in rows if row["source_year"] == 2021}
    assert protocol["split_strategy"] == "year_heldout"
    assert protocol["heldout_year"] == 2021
    assert set(protocol["test_ids"]) == heldout
    assert len(protocol["train_ids"]) == len(protocol["train_source_years"])
    assert len(protocol["validation_ids"]) == len(protocol["validation_source_years"])
    assert len(protocol["test_ids"]) == len(protocol["test_source_years"])
    assert set(protocol["train_source_years"]).isdisjoint({2021})
    assert set(protocol["validation_source_years"]).isdisjoint({2021})
    assert set(protocol["test_source_years"]) == {2021}
    assert set(protocol["train_ids"]).isdisjoint(protocol["validation_ids"])
    assert set(protocol["train_ids"]).isdisjoint(protocol["test_ids"])
    assert set(protocol["validation_ids"]).isdisjoint(protocol["test_ids"])
    assert abs(sum(protocol["train_probabilities"]) - 1.0) < 1e-12
    assert all(protocol["month_counts"][str(m)]["train"] > 0 for m in range(1, 13))
    body = dict(protocol)
    digest = body.pop("protocol_sha256")
    assert canonical_json_sha256(body) == digest
    assert protocol == build_year_heldout_protocol_from_rows(
        rows, manifest_sha256="a" * 64, heldout_year=2021,
        split_seed=17, validation_days_per_month=1)


def test_year_heldout_rejects_missing_calendar_month():
    rows = [row for row in make_rows() if not (row["source_year"] == 2021 and row["month"] == 2)]
    try:
        build_year_heldout_protocol_from_rows(
            rows, manifest_sha256="b" * 64, heldout_year=2021,
            split_seed=17, validation_days_per_month=1)
    except ValueError as exc:
        assert "calendar-month coverage" in str(exc)
    else:
        raise AssertionError("Expected missing held-out month to be rejected")
