"""Decision-time beam geometry from the 10,080 validation trace. Does not load a policy."""

import numpy as np, pandas as pd, sys
from pathlib import Path
from mbpo.env.simulation_clock import CLOCK
from mbpo.geometry10 import (
    DEFAULT_ACTION_DELTA_TILT_DEG as db,
    DEFAULT_ACTION_DELTA_AZIMUTH_DEG as da,
)


def analyze(src, out):
    out.mkdir(exist_ok=True, parents=True)
    t = pd.read_csv(src).sort_values(["scenario_id", "method", "step"])
    assert set(t.draw) == {0}
    assert not t.duplicated(["scenario_id", "method", "step"]).any()
    assert (
        t.groupby("scenario_id")
        .method.apply(lambda x: {"sac", "astronomical"} <= set(x))
        .all()
    )
    rows = []
    for (date, m), s in t.groupby(["scenario_id", "method"]):
        assert np.array_equal(s.step, np.arange(1, CLOCK.horizon + 1))
        if m not in ("astronomical", "sac"):
            continue
        b = s.tilt_deg.to_numpy()
        a = s.azimuth_deg.to_numpy()
        b0 = np.r_[30, b[:-1]]
        a0 = np.r_[180, a[:-1]]
        bt = b0 + db * s.action_tilt.to_numpy()
        at = a0 + da * s.action_azimuth.to_numpy()
        np.testing.assert_allclose(b, bt.clip(0, 90), atol=1e-7)
        np.testing.assert_allclose(a, at.clip(45, 315), atol=1e-7)
        dni = s.decision_dni_wm2.to_numpy()
        # Solar values in trace are response boundaries. First step has no stored prior.
        z = np.r_[np.nan, s.solar_zenith_deg.to_numpy()[:-1]]
        sun = np.r_[np.nan, s.solar_azimuth_deg.to_numpy()[:-1]]
        day = z < 90
        assert not ((dni > 400) & ~day).any()

        def cos(x, y):
            return np.maximum(
                0,
                np.cos(np.radians(z)) * np.cos(np.radians(x))
                + np.sin(np.radians(z))
                * np.sin(np.radians(x))
                * np.cos(np.radians(sun - y)),
            )

        # Maximize instantaneous front beam within the reachable pose rectangle, ignoring motion cost.
        lo = np.maximum(45, a0 - da)
        hi = np.minimum(315, a0 + da)
        options = np.stack((lo, hi, np.clip(sun, lo, hi)))
        opt_a = options[
            np.cos(np.radians(sun - options)).argmax(axis=0), np.arange(len(b))
        ]
        opt_b = np.degrees(
            np.arctan2(
                np.sin(np.radians(z)) * np.cos(np.radians(sun - opt_a)),
                np.cos(np.radians(z)),
            )
        )
        opt_b = np.clip(opt_b, np.maximum(0, b0 - db), np.minimum(90, b0 + db))
        c0 = cos(b0, a0)
        ca = cos(b, a)
        best = cos(opt_b, opt_a)
        assert np.min((best - ca)[day]) >= -1e-10 and np.min((best - c0)[day]) >= -1e-10
        if m == "astronomical":
            np.testing.assert_allclose(
                b[day], np.clip(z, b0 - db, b0 + db)[day], atol=1e-7
            )
            np.testing.assert_allclose(a[day], opt_a[day], atol=1e-7)
        for k in range(len(b)):
            rows.append(
                (
                    date,
                    m,
                    k + 1,
                    dni[k],
                    z[k],
                    b[k],
                    a[k],
                    c0[k],
                    ca[k],
                    best[k],
                    abs(bt[k] - b[k]) > 1e-6,
                    abs(at[k] - a[k]) > 1e-6,
                    s.net_kwh.iloc[k] * 1000,
                    s.movement_kwh.iloc[k] * 1000,
                    s.gross_kwh.iloc[k] * 1000,
                    cos(z, a)[k],
                    cos(b, sun)[k],
                )
            )
    r = pd.DataFrame(
        rows,
        columns="date method step dni z tilt az start end best tilt_clip az_clip net motor gross ideal_tilt ideal_az".split(),
    )
    tab = []
    for (m, day), d in r.groupby(["method", "date"]):
        h = d[d.dni > 600]
        # Projection columns are unnormalized DNI-weighted sums.
        reset = (
            (abs(d.tilt.iloc[-1] - 30) / 1.5 + abs(d.az.iloc[-1] - 180) / 2) * 30 / 3600
        )
        tab.append(
            [
                m,
                day,
                len(h),
                h.dni.sum(),
                np.sum(h.dni * (1 - h.end)),
                np.sum(h.dni * (1 - h.best)),
                np.sum(h.dni * (h.best - h.end)),
                (h.end < h.start - 1e-8).sum(),
                h.tilt_clip.sum(),
                h.net.sum(),
                d[d.z >= 90].motor.sum(),
                reset,
                d.net.sum(),
            ]
        )
    v = pd.DataFrame(
        tab,
        columns="method date N sum_DNI beam_loss inherited_loss correctable_loss worse_than_hold tilt_clips high_net_Wh dark_motor_Wh reset_Wh net_Wh".split(),
    )
    v.to_csv(out / "geometry_by_day.csv", index=False)
    for m, d in v.groupby("method"):
        w = d.sum(numeric_only=True)
        print(m, w.to_dict())
        if not w.sum_DNI:
            continue
        print(
            "DNI-weighted 1-cos, inherited, correctable, inherited share",
            w.beam_loss / w.sum_DNI,
            w.inherited_loss / w.sum_DNI,
            w.correctable_loss / w.sum_DNI,
            w.inherited_loss / w.beam_loss if w.beam_loss > 1e-8 else None,
        )
        print(
            "night motor, hypothetical reset, net with reset",
            d.dark_motor_Wh.mean(),
            d.reset_Wh.mean(),
            (d.net_Wh - d.reset_Wh).mean(),
        )
        s = r[(r.method == m) & (r.dni > 600)]
        print(
            "high DNI max tilt counts, low tilt counts, az clip",
            sum(s.tilt >= 89.999),
            sum(s.tilt <= 0.001),
            sum(s.az_clip),
        )
        for k in [True, False]:
            h = s[s.tilt_clip == k]
            if h.empty:
                continue
            print(
                k,
                len(h),
                "mean z, tilt, DNI-weighted beam loss sum",
                (h.z.mean(), h.tilt.mean(), (h.dni * (1 - h.end)).sum()),
            )
    # Allocate loss to axes by averaging both orders of replacing endpoints by solar angles.
    # Ignores travel and mechanical reach. Off-axis, solar tilt need not maximize beam.
    for threshold in (400, 600, 800):
        h = r[(r.method == "sac") & (r.dni > threshold)]
        g = r[(r.method == "astronomical") & (r.dni > threshold)]
        np.testing.assert_array_equal(h.dni, g.dni)
        loss = h.dni * (1 - h.end)
        if not loss.sum():
            continue
        tilt = h.dni * (h.ideal_tilt - h.end + 1 - h.ideal_az) / 2
        print(
            "threshold, N, net gap Wh summed, beam loss, inherited share, tilt share, tilt clip share of loss",
            threshold,
            len(h),
            g.net.sum() - h.net.sum(),
            loss.sum() / h.dni.sum(),
            (h.dni * (1 - h.best)).sum() / loss.sum(),
            tilt.sum() / loss.sum(),
            loss[h.tilt_clip].sum() / loss.sum(),
        )


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), Path(sys.argv[2]))
