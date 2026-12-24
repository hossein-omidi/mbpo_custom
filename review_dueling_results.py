
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("evaluation_dir", type=Path)
args = parser.parse_args()

root = args.evaluation_dir

daily = pd.read_csv(root / "daily_by_draw.csv")
traj = pd.read_csv(root / "trajectories_draw0.csv")

out = root / "architecture_diagnostics"
out.mkdir(exist_ok=True)

# 1. Verify paired weather realizations.
hash_count = daily.groupby(
    ["scenario_id", "draw"]
)["weather_sha256"].nunique()

assert hash_count.max() == 1, "Weather pairing mismatch"

# 2. Daily energy accounting.
energy_cols = [
    "gross_kwh",
    "movement_kwh",
    "net_kwh",
]

assert np.allclose(
    daily["gross_kwh"] - daily["movement_kwh"],
    daily["net_kwh"],
    atol=1e-9,
    rtol=0,
)

summary = daily.groupby("method")[energy_cols].mean() * 1000

print("\nMean daily energy [Wh]")
print(summary)
summary.to_csv(out / "energy_summary_wh.csv")

# 3. Paired date-level performance.
paired = (
    daily.groupby(["scenario_id", "method"])
    ["net_kwh"].mean()
    .unstack() * 1000
)

paired["sac_minus_astro_wh"] = (
    paired["sac"] - paired["astronomical"]
)

print("\nPaired daily performance")
print(paired)

paired.to_csv(out / "paired_dates_wh.csv")

# 4. Weather composition.
ghi = traj["decision_ghi_wm2"].to_numpy()
dhi = traj["decision_dhi_wm2"].to_numpy()

traj["diffuse_fraction"] = np.divide(
    dhi,
    ghi,
    out=np.zeros_like(dhi, dtype=float),
    where=ghi > 1.0,
)

traj["weather_regime"] = pd.cut(
    traj["diffuse_fraction"],
    bins=[-np.inf, 0.25, 0.60, 0.85, np.inf],
    labels=[
        "direct",
        "mixed",
        "diffuse",
        "strongly_diffuse",
    ],
)

# 5. Incidence geometry.
# This uses the logged pose and solar geometry.
# It is not a substep-integrated beam-loss estimate.

beta = np.deg2rad(traj["tilt_deg"])
phi = np.deg2rad(traj["azimuth_deg"])
zen = np.deg2rad(traj["solar_zenith_deg"])
sun_az = np.deg2rad(traj["solar_azimuth_deg"])

cos_aoi = (
    np.cos(beta) * np.cos(zen)
    + np.sin(beta) * np.sin(zen)
    * np.cos(sun_az - phi)
)

traj["aoi_deg"] = np.rad2deg(
    np.arccos(np.clip(cos_aoi, -1, 1))
)

traj["beam_projection_loss"] = (
    1 - np.clip(cos_aoi, 0, 1)
)

traj["weighted_beam_loss"] = (
    traj["decision_dni_wm2"]
    * traj["beam_projection_loss"]
)

# 6. Conditional weather performance.
daylight = traj[
    traj["decision_ghi_wm2"] > 50
].copy()

conditional = daylight.groupby(
    ["method", "weather_regime"],
    observed=True,
).agg(
    steps=("step", "size"),
    mean_tilt_deg=("tilt_deg", "mean"),
    mean_aoi_deg=("aoi_deg", "mean"),
    gross_kwh=("gross_kwh", "sum"),
    movement_kwh=("movement_kwh", "sum"),
    net_kwh=("net_kwh", "sum"),
)

print("\nWeather-conditioned performance")
print(conditional)

conditional.to_csv(
    out / "weather_conditioned.csv"
)

# 7. SAC command saturation.
sac = traj[traj["method"] == "sac"].copy()

# Existing experiment limits.
tilt_scale = 5.0
azimuth_scale = 10.0

sac["tilt_command_deg"] = (
    tilt_scale * sac["action_tilt"]
)

sac["azimuth_command_deg"] = (
    azimuth_scale * sac["action_azimuth"]
)

sac["tilt_saturated"] = (
    np.abs(
        sac["tilt_command_deg"]
        - sac["delta_tilt_deg"]
    ) > 1e-4
)

sac["azimuth_saturated"] = (
    np.abs(
        sac["azimuth_command_deg"]
        - sac["delta_azimuth_deg"]
    ) > 1e-4
)

print("\nAction saturation")
print(
    sac[[
        "tilt_saturated",
        "azimuth_saturated",
    ]].mean() * 100
)

# 8. High-DNI geometry.
high = traj[
    traj["decision_dni_wm2"] >= 600
]

geometry = high.groupby("method").agg(
    steps=("step", "size"),
    mean_aoi_deg=("aoi_deg", "mean"),
    dni_sum=("decision_dni_wm2", "sum"),
    weighted_loss=("weighted_beam_loss", "sum"),
    net_kwh=("net_kwh", "sum"),
)

geometry["dni_weighted_projection_loss"] = (
    geometry["weighted_loss"]
    / geometry["dni_sum"]
)

print("\nHigh-DNI geometry")
print(geometry)

geometry.to_csv(out / "high_dni_geometry.csv")

# 9. Dark-period movement.
dark = traj[
    traj["decision_ghi_wm2"] < 1
]

dark_motor = (
    dark.groupby("method")["movement_kwh"]
    .sum() * 1000
)

print("\nDark-period movement [Wh]")
print(dark_motor)

dark_motor.to_csv(out / "dark_motor_wh.csv")

# 10. Save enriched SAC trajectories.
sac.to_csv(
    out / "sac_enriched_trajectories.csv",
    index=False,
)

print("\nDiagnostics saved to:", out)
