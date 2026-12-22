"""Read-only preview of one completed periodic SAC validation. Run from repo root."""
import argparse, csv, hashlib, json, tempfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("run", type=Path, help="Path to runs/sac_seed0")
p.add_argument("--epoch", type=int, default=50)
p.add_argument("--out", type=Path, default=Path("outputs/periodic_previews"))
args = p.parse_args()
run, epoch = args.run.resolve(), args.epoch
d = run / "periodic_evaluation"
if args.out.resolve().is_relative_to(run.parent.parent):
    p.error("Choose a preview destination outside the managed experiment")
marker = json.loads((d / f"complete_{epoch:05d}.json").read_text())
ids = json.loads((run / "scenario_split.json").read_text())["validation_ids"]

def rows(filename, key):
    with (d / filename).open(newline="", encoding="utf-8") as f:
        data = [r for r in csv.DictReader(f) if r["epoch"] == str(epoch)]
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(raw.encode()).hexdigest() != marker[key]:
        raise ValueError(f"{filename} rows do not match the completion marker")
    return pd.DataFrame(data)

a = rows("evaluations.csv", "aggregate")
s = rows("evaluation_days.csv", "days").set_index("scenario_id", verify_integrity=True)
b = pd.read_csv(d / "evaluation_references.csv", dtype={"scenario_id":str}).set_index(
    "scenario_id", verify_integrity=True)
if (len(a) != 1 or len(ids) != len(s) or set(ids) != set(s.index)
        or set(ids) != set(b.index) or marker["epoch"] != epoch
        or int(a.iloc[0].n_scenarios) != len(ids)):
    raise ValueError("Incomplete or inconsistent validation set")
for t in (s, a):
    if not ((t.env_steps.astype(int) == marker["env_steps"]) &
            (t.algorithm == "sac") & (t.seed == a.iloc[0].seed)).all():
        raise ValueError("Mixed run identity or step count")
x = pd.DataFrame({"SAC":s.net_energy_kwh, "Astronomical":b.dual_axis_net_energy_kwh,
                  "Fixed":b.fixed_net_energy_kwh}).astype(float).sort_index()
if not np.isfinite(x.values).all() or not np.isclose(
        x.SAC.mean(), float(a.iloc[0].mean_net_energy_kwh), atol=1e-10, rtol=1e-8):
    raise ValueError("Nonfinite energy or inconsistent aggregate")
delta = 1000 * (x.SAC - x.Astronomical)
args.out.mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(prefix=f"{run.parent.parent.name}_{run.name}_ep{epoch}_", dir=args.out))
print(a[["epoch","env_steps","updates","n_scenarios"]].to_string(index=False))
print("Daily net kWh, fixed validation dates, draw 0")
print(x.agg(["mean","std"]).round(6).to_string())
print(f"SAC minus astronomical: {delta.mean():+.3f} Wh/day, date sample SD {delta.std():.3f} Wh, wins {(delta>0).sum()}/{len(x)}")
x.assign(delta_Wh=delta).to_csv(out / "paired_daily.csv")
a.to_csv(out / "aggregate.csv", index=False)
fig, (left, right) = plt.subplots(1,2,figsize=(11, max(5,0.38*len(x))),sharey=True,layout="constrained")
y = np.arange(len(x))
for col, style in zip(x, ["o","x","+"]):
    left.plot(x[col], y, style, label=col, markersize=7)
left.set_yticks(y, x.index)
left.invert_yaxis()
left.set_xlabel("Daily net energy (kWh)")
left.legend(loc="lower center", bbox_to_anchor=(.5,1), ncol=3, fontsize=9)
right.barh(y,delta,color=np.where(delta>=0,"#147967","#ae4930"))
right.axvline(0,color="black",linewidth=.8)
right.set_xlabel("SAC minus astronomical (Wh/day)")
right.set_title(f"Mean difference {delta.mean():+.2f} Wh/day")
fig.suptitle(f"Episode {epoch}   |   Seed {a.iloc[0].seed}   |   Periodic validation, draw 0")
fig.savefig(out / "validation.png",dpi=160)
print("Saved preview in",out.resolve())
