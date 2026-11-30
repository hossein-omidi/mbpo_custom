"""Regression contracts for the current Geometry10 workflow.

The former tests called superseded 117-step evaluation/reporting code with
incomplete mocks. Those paths are now explicitly retired; active reporting is
owned by PV_experiments.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _run_retired_module(module: str, expected: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", module],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert expected in output, output


def test_legacy_evaluation_cli_is_retired():
    _run_retired_module(
        "MBPO_workspace.workflows.03_evaluate",
        "unsupported for Geometry10",
    )


def test_legacy_117_step_scientific_audit_cli_is_retired():
    _run_retired_module(
        "MBPO_workspace.workflows.07_audit_scientific_results",
        "incompatible with current Geometry10",
    )
