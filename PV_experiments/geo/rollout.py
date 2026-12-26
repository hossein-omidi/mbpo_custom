"""Consume the existing single-day evaluator with additional physical and pairing checks."""

import numpy as np
import pandas as pd
from PV_experiments.single_day import evaluate, assert_pair
from SB3_workspace.env import solar_relative_components
from .frozen import require
from .profiles import FIELDS, check_trace, save_profiles

METHODS = ("astronomical", "fixed", "horizontal", "sac")
ENERGY = ["gross_kwh", "movement_kwh", "net_kwh"]


def check_commands(raw, applied, quantum):
    # Test the saved command against the requested physical resolution,
    # independently of the environment's normalized action conversion.
    scale = np.array([5., 10.])
    target = raw * scale
    if quantum:
        target = np.rint(raw * np.rint(scale / quantum)) * quantum
    require(np.allclose(applied * scale, target, atol=1e-10, rtol=0),
            "Controller command differs from common resolution")


def one(env, sid, method, agent):
    row, trace, states = evaluate(env, agent, sid, 0, method, trace=True)
    t = pd.DataFrame(trace)
    check_trace(t)
    u = env.unwrapped
    require(
        len(t) == 195
        and list(t.step) == list(range(1, 196))
        and pd.DatetimeIndex(t.timestamp_utc).equals(u.times[1:])
        and row["initial_tilt_deg"] == 30
        and row["initial_azimuth_deg"] == 180,
        "Time or initial condition mismatch",
    )
    cmd = np.stack(env.commands)
    check_commands(t[["action_tilt", "action_azimuth"]].to_numpy(), cmd, env.quantum)
    t["quantum_deg"] = env.quantum
    t["command_tilt"], t["command_azimuth"] = cmd.T
    t["decision_time_utc"] = u.times[:-1]
    t["decision_zenith_deg"] = env.sun.zenith.values[:-1]
    t["decision_solar_azimuth_deg"] = env.sun.azimuth.values[:-1]
    old = np.vstack(([30.0, 180.0], t[["tilt_deg", "azimuth_deg"]].values[:-1]))
    end = np.clip(old + cmd * [5.0, 10.0], [0.0, 45.0], [90.0, 315.0])
    require(
        np.allclose(end, t[["tilt_deg", "azimuth_deg"]], atol=1e-8, rtol=0),
        "Requested and executed motions disagree",
    )
    require(np.allclose(end - old, t[["delta_tilt_deg", "delta_azimuth_deg"]],
                        atol=1e-8, rtol=0), "Logged travel differs from executed pose")
    movement = np.abs(end - old) @ np.array(
        [1 / u.slew_rate_tilt_deg_s, 1 / u.slew_rate_azimuth_deg_s]
    )
    require(
        np.allclose(t.movement_kwh, movement * u.actuator_power_w / 3600000, atol=1e-12, rtol=0)
        and np.allclose(t[ENERGY].sum(), [row[k] for k in ENERGY], atol=1e-10, rtol=0)
        and np.isfinite(t.select_dtypes("number")).all().all(),
        "Energy accounting failure",
    )
    if method == "astronomical":
        # Independently check the original command, before optional hardware rounding.
        target = t[["decision_zenith_deg", "decision_solar_azimuth_deg"]].to_numpy()
        expected = np.clip((target - old) / [5.0, 10.0], -1, 1)
        expected[target[:, 0] >= 90] = 0.0
        require(
            np.allclose(t[["action_tilt", "action_azimuth"]], expected, rtol=0, atol=1e-8),
            "Astronomical command does not follow the decision-time sun",
        )
    if agent is not None:
        solar = np.stack(
            [
                solar_relative_components(z, a, b)
                for z, a, b in zip(t.decision_zenith_deg, t.decision_solar_azimuth_deg, old[:, 1])
            ]
        )
        features = np.stack([s[0][-1, -3:] for s in states])
        require(np.allclose(features, solar, atol=3e-6, rtol=0), "Wrong sun in GRU decision frame")
    frame = u.weather_profile
    irr = np.trapz(frame[["ghi", "dhi", "dni"]].values, axis=0, dx=1 / 12) / 1000
    row.update(
        scenario_id=sid,
        ghi_kwh_m2=irr[0],
        dhi_kwh_m2=irr[1],
        dni_kwh_m2=irr[2],
        temperature_c=frame.temperature.mean(),
        albedo_mean=frame.albedo.mean(),
        daylight_hours=float((env.grid[:, :, 0] < 90).sum() / 240),
    )
    return row, t


def collect(env, agents, days, label, out, records=None):
    rows, errors = [], []
    sums = {}

    def add(key, trace):
        values = trace[FIELDS].to_numpy(dtype=float)
        sums.setdefault(key, np.zeros_like(values))[:] += values

    for i, sid in enumerate(days):
        base = {}
        for method in METHODS[:-1]:
            row, t = one(env, sid, method, None)
            base[method] = row
            if method == "astronomical":
                add((None, method), t)
            if i == 0:
                t.to_csv(out / f"{label}_{sid}_{method}.csv", index=False)
        for seed, agent in agents.items():
            row, t = one(env, sid, "sac", agent)
            if i == 0:
                t.to_csv(out / f"{label}_{sid}_sac{seed}.csv", index=False)
            add((seed, "sac"), t)
            paired = [*base.values(), row]
            assert_pair(paired)
            for record in paired:
                rows.append(dict(site=label, seed=seed, **record))
                if records is not None:
                    m = record["method"]
                    reference = records[seed][2].loc[(sid, m)]
                    require(
                        reference.weather_sha256 == record["weather_sha256"]
                        and reference.initial_tilt_deg == record["initial_tilt_deg"]
                        and reference.initial_azimuth_deg == record["initial_azimuth_deg"],
                        "Reference weather or initial orientation mismatch",
                    )
                    errors.append(
                        dict(
                            seed=seed,
                            scenario_id=sid,
                            method=m,
                            **{k: abs(record[k] - reference[k]) for k in ENERGY},
                        )
                    )
        print(label, i + 1, "/", len(days), sid, flush=True)
    reference = sums.pop((None, "astronomical"))
    for seed in agents:
        sums[seed, "astronomical"] = reference
    save_profiles(out, label, sums, len(days))
    return pd.DataFrame(rows), pd.DataFrame(errors)
