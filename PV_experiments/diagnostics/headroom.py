"""Quantify instantaneous DC ceiling and replay a fixed causal comparator on paired validation.
No training, checkpoint loading, or inputs to the deployed actor. Run at the repository root.
"""

import numpy as np, pandas as pd, json, sys
from pathlib import Path
from multiprocessing import Pool

sys.path.insert(0, str(Path.cwd()))
from SAC_workspace.src.config.config import load_config
from SAC_workspace.src.environment.environment import SACEnvironment
from mbpo.env.interval_physics import (
    prepare_grid,
    evaluate_nodes,
    recorded_midpoint_poses,
    reference_interval,
)
from mbpo.env.baseline_contract import isotropic_max_poa_tilt


def check(x, msg):
    if not x:
        raise ValueError(msg)


def day_work(task):
    sid, frame, spec = task
    env = SACEnvironment(load_config(weather_uncertainty=spec).eval_env)
    result = []
    try:
        for r in frame.itertuples():
            env.reset(scenario_id=sid, realization_id=r.draw)
            u = env.unwrapped
            check(u._weather_profile_sha256 == r.weather_sha256, "realization mismatch")
            nodes = prepare_grid(u)
            flat = nodes.reshape(-1, 8)
            z, az, dn, gh, dh, air, wind, rho = flat.T
            best = np.array(
                [isotropic_max_poa_tilt(*args) for args in zip(z, dn, gh, dh, rho)]
            )
            dc, poa, cell = evaluate_nodes(u, flat, best, az)
            check(
                (cell >= air - 1e-8).all()
                and (
                    1 + u.gamma_pdc * (air - 25) + 2 * u.gamma_pdc * (cell - air)
                    >= -1e-9
                ).all(),
                "monotonicity",
            )
            if r.draw == 0:
                ref = [
                    reference_interval(
                        u, dict(integration_weather_nodes=n, integration_dt_s=15)
                    )
                    for n in nodes
                ]
                np.testing.assert_allclose(
                    dc.reshape(195, 20).mean(axis=1), ref, atol=1e-8
                )
            sun = u.location.get_solarposition(u.times)
            w = u.weather_profile

            def replay(alternate):
                b, a = u.tilt, u.azimuth
                path = []
                for zz, aa, d, g, h in zip(
                    sun.zenith.iloc[:-1], sun.azimuth, w.dni, w.ghi, w.dhi
                ):
                    db = da = 0.0
                    if zz < 90:
                        check(45 <= aa <= 315, "bounds")
                        target = (
                            isotropic_max_poa_tilt(zz, d, g, h, 0.2)
                            if alternate
                            else zz
                        )
                        db = min(u.max_delta_tilt, max(-u.max_delta_tilt, target - b))
                        da = min(u.max_delta_azimuth, max(-u.max_delta_azimuth, aa - a))
                    b += db
                    a += da
                    path.append((b, a, db, da))
                b, a, db, da = np.array(path).T
                rt, ra = u.slew_rate_tilt_deg_s, u.slew_rate_azimuth_deg_s
                x, y = recorded_midpoint_poses(b, a, db, da, rt, ra)
                power = evaluate_nodes(u, flat, x.ravel(), y.ravel())[0]
                check((power <= dc + 1e-7).all(), "oracle violation")
                gross = power.sum() * 15 / 3600
                motor = (
                    u.actuator_power_w
                    * u.movement_penalty
                    * (abs(db).sum() / rt + abs(da).sum() / ra)
                    / 3600
                )
                return gross, motor, gross - motor

            astro = replay(False)
            np.testing.assert_allclose(
                astro,
                np.array([r.gross_kwh, r.movement_kwh, r.net_kwh]) * 1000,
                atol=1e-7,
                rtol=0,
            )
            result.append(
                [
                    sid,
                    r.draw,
                    dc.sum() * 15 / 3600,
                    astro[2],
                    replay(True)[2],
                    astro[2] - 1000 * r.net_kwh,
                ]
            )
    finally:
        env.close()
    return result


if __name__ == "__main__":
    data = Path(sys.argv[1])
    mc = pd.read_csv(data / "evaluations/validation/seed0/daily_by_draw.csv")
    spec = json.loads((data / "uncertainty_spec.json").read_text())
    tasks = [
        (d, g, spec) for d, g in mc[mc.method == "astronomical"].groupby("scenario_id")
    ]
    with Pool(4) as pool:
        rows = []
        for chunk in pool.imap(day_work, tasks):
            rows += chunk
            print(len(rows), flush=True)
    out = pd.DataFrame(
        rows,
        columns=[
            "date",
            "draw",
            "gross_ceiling_Wh",
            "astro_net_Wh",
            "causal_net_Wh",
            "replay_error_Wh",
        ],
    )
    check(
        len(out) == len(mc[mc.method == "astronomical"])
        and not out.duplicated(["date", "draw"]).any(),
        "grid",
    )
    out.to_csv(sys.argv[2], index=False)
    for df in [out[out.draw == 0], out]:
        print(df.mean(numeric_only=True))
