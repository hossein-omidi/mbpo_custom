"""Small deterministic tests. No checkpoint, local data or network access required."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from .__main__ import seal, check
from .report import pairs, summarize, METHODS
from .site import quantize, window


class TestPairedStudy(unittest.TestCase):
    def setUp(self):
        self.days = ["2024-01-03", "2024-02-02"]
        rows = []
        for i, day in enumerate(self.days):
            for seed in (0, 1):
                for m in METHODS:
                    net = [1.0, 9.0][i]
                    if m == "sac":
                        net += [[1.0, -2.0], [1.0, 0.0]][seed][i]
                    rows.append(
                        dict(
                            site="test",
                            seed=seed,
                            scenario_id=day,
                            method=m,
                            weather_sha256="e" * 64,
                            draw=0,
                            initial_tilt_deg=30.0,
                            initial_azimuth_deg=180.0,
                            gross_kwh=net + 0.01,
                            movement_kwh=0.01,
                            net_kwh=net,
                            tilt_travel_deg=0,
                            azimuth_travel_deg=0,
                            ghi_kwh_m2=1.0,
                            dhi_kwh_m2=[0.2, 0.8][i],
                            dni_kwh_m2=1.0,
                            temperature_c=20,
                            albedo_mean=0.2,
                            daylight_hours=10,
                        )
                    )
        self.data = pd.DataFrame(rows)

    def paired(self):
        return pairs(self.data, ["test"], self.days, [0, 1])

    def test_ratio_of_sums_and_day_count(self):
        p = self.paired()
        self.assertEqual(set(p.regime), {"low", "high"})
        a = summarize(p, ["site"]).iloc[0]
        self.assertEqual(a.days, 2)
        self.assertEqual(a.win_fraction, 0.5)
        self.assertEqual(a.loss_fraction, 0.5)
        self.assertEqual(a.gain_pct, 0.0)
        self.assertAlmostEqual(a.seed_sd_pp, np.sqrt(200))
        self.assertEqual(list(summarize(p, ["seed"]).gain_pct), [-10, 10])

    def test_missing(self):
        self.data = self.data.iloc[:-1]
        self.assertRaises(ValueError, self.paired)

    def test_duplicate(self):
        self.data = pd.concat([self.data, self.data.iloc[:1]])
        self.assertRaises(ValueError, self.paired)

    def test_cross_seed_drift(self):
        self.data.loc[0, ["gross_kwh", "net_kwh"]] += 1.0
        self.assertRaises(ValueError, self.paired)

    def test_weather_mismatch(self):
        self.data.loc[1, "weather_sha256"] = "f" * 64
        self.assertRaises(ValueError, self.paired)

    def test_conservation(self):
        self.data.loc[3, "movement_kwh"] = 1.0
        self.assertRaises(ValueError, self.paired)

    def test_denominator(self):
        self.data.loc[self.data.method == "astronomical", ["gross_kwh", "net_kwh"]] = [0.01, 0.0]
        self.assertTrue(np.isnan(summarize(self.paired(), ["site"]).gain_pct.iloc[0]))

    def test_grid(self):
        np.testing.assert_allclose(quantize([0.274, -0.137], 0.1) * [5, 10], [1.4, -1.4])
        np.testing.assert_allclose(quantize([0.274, -0.137], 0), [0.274, -0.137])
        np.testing.assert_allclose(quantize([1, -1], 0.1), [1, -1])
        self.assertRaises(ValueError, quantize, [1.0, 0.0], 0.3)
        self.assertRaises(ValueError, quantize, [np.nan, 0.0], 0.1)

    def test_window_across_midnight(self):
        ix = pd.date_range("2024-06-21 12:20", "2024-06-22 04:05", freq="5min", tz="UTC")
        self.assertEqual(window(pd.DataFrame({"zenith": 45.0}, index=ix)), "12:05")
        ix = pd.date_range("2024-06-21 10:00", periods=210, freq="5min", tz="UTC")
        self.assertRaises(ValueError, window, pd.DataFrame({"zenith": 45.0}, index=ix))

    def test_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            p = folder / "result.csv"
            p.write_text("a")
            seal(folder)
            check(folder)
            p.write_text("b")
            self.assertRaises(ValueError, check, folder)

    def test_duplicate_seed_contract(self):
        self.assertRaises(ValueError, pairs, self.data, ["test"], self.days, [0, 0, 1])

    def test_profile_weighting_and_integrity(self):
        from .profiles import combine, checked_profiles
        rows = []
        for seed in (0, 1):
            for method in ("astronomical", "sac"):
                for step in range(1, 196):
                    rows.append(dict(site="test", seed=seed, method=method, step=step,
                                     interval_mean_power_w=0., tilt_deg=30., azimuth_deg=180.,
                                     days=1, net_kwh=0.))
        first = pd.DataFrame(rows)
        second = first.assign(days=2, net_kwh=3.)
        self.assertTrue((combine([first, second]).net_kwh == 2.).all())
        p = self.paired()
        part = first.assign(days=2)
        for (seed, method), g in part.groupby(["seed", "method"]):
            part.loc[g.index, "net_kwh"] = p[p.seed == seed][method].mean() / 195
        args = (p, ["test"], [0, 1], self.days)
        checked_profiles(part, *args)
        self.assertRaises(ValueError, checked_profiles, part.iloc[1:], *args)
        part.loc[0, "net_kwh"] += .01
        self.assertRaises(ValueError, checked_profiles, part, *args)

    def test_interval_energy(self):
        from .profiles import check_trace
        t = pd.DataFrame(dict(interval_mean_power_w=np.full(195, 120.),
                              gross_kwh=.01, movement_kwh=.001, net_kwh=.009,
                              cumulative_net_kwh=np.arange(1, 196) * .009))
        check_trace(t)
        t.loc[1, "cumulative_net_kwh"] = 0.
        self.assertRaises(ValueError, check_trace, t)

    def test_site_calendar(self):
        from .profiles import site_calendar
        days = ["2024-02-29", "2024-06-21", "2024-12-31"]
        for site, start in [("phoenix_az", "11:20"), ("denver_co", "10:55"),
                            ("seattle_wa", "12:05"), ("miami_fl", "09:15")]:
            c = site_calendar(site, start, days)
            self.assertEqual(c.end_utc.iloc[-1].year, 2025)
            self.assertEqual(list(c.start_local.str[:10]), days)
            self.assertTrue(((c.end_utc - c.start_utc) == pd.Timedelta(minutes=975)).all())
            self.assertEqual(c.start_local.iloc[0][-6:] == c.start_local.iloc[1][-6:],
                             site == "phoenix_az")

    def test_shared_resolution(self):
        from .rollout import check_commands
        raw = np.array([[.1, .15], [-.1, -.15], [1., -1.]])
        for q in (0., .1, .5, 1., 2.5):
            applied = np.stack([quantize(a, q) for a in raw])
            check_commands(raw, applied, q)
        self.assertRaises(ValueError, check_commands, raw, raw, 1.)
