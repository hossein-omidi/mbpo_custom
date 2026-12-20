"""Usage python paired.py PATH_TO_VALIDATION_SEED0"""

import numpy as np
import sys
from pathlib import Path
import json
from PV_experiments.standalone_sac import validate_tables


def analyze(p):
    # Check internal agreement. Only the manager can verify an external checkpoint identity.
    summary = json.loads((p / "summary.json").read_text())
    meta = dict(
        summary,
        final_checkpoint_sha256=summary["checkpoint_sha256"],
        scenario_protocol_sha256=summary["protocol_sha256"],
    )
    ref = summary["methods"]["sac"]
    days = list(ref["each_day"])
    n, m = len(days), ref["draws_per_day"]
    d, t = validate_tables(
        p, meta, dict(validation_ids=days, test_ids=days), summary["stage"], m
    )
    print("paired dates, draws per date", n, m)
    for col in ["gross_kwh", "movement_kwh", "net_kwh"]:
        a = d.pivot(index=["scenario_id", "draw"], columns="method", values=col) * 1000
        diff = (a.sac - a.astronomical).unstack()
        print(
            col,
            "Wh",
            a.mean().to_dict(),
            "paired mean",
            diff.mean(axis=1).mean(),
            "date SD",
            diff.mean(axis=1).std(),
            "conditional SE",
            np.sqrt(diff.var(axis=1).sum() / m) / n,
        )
    print("date means Wh", diff.mean(axis=1).to_dict())
    t = t.sort_values(["scenario_id", "step"])
    q = (
        t.pivot(index=["scenario_id", "step"], columns="method", values="net_kwh")
        * 1000
    )
    for label, v in [
        ("raw", q.sac),
        ("minus fixed", q.sac - q.fixed),
        ("minus horizontal", q.sac - q.horizontal),
    ]:
        rtg = v.iloc[::-1].groupby(level=0).cumsum()
        print(
            label,
            "step SD Wh",
            v.std(),
            "remaining return SD Wh",
            rtg.std(),
            "RMS within-step across-date SD Wh",
            np.sqrt(rtg.groupby(level=1).var().mean()),
        )


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
