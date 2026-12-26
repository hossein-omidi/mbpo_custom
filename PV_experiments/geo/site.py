"""One real UTC SAM catalogue per site. The original training clock is immutable."""

import csv
from types import SimpleNamespace
import numpy as np
import pandas as pd
from pvlib.location import Location

from mbpo.audit_support import sha_file
from mbpo.env.nsrdb_weather import load_nsrdb_year_csv, write_manifest
from mbpo.env.interval_physics import prepare_grid
from mbpo.env.simulation_clock import CLOCK
from mbpo.geometry10 import validate_daylight_azimuth
from SAC_workspace.src.environment.environment import SACEnvironment
from .frozen import require


def header(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        h = dict(zip(next(rows), next(rows)))
        fields = next(rows)
        year = int(next(rows)[fields.index("Year")])
    require(
        h["Source"] == "NSRDB" and float(h["Time Zone"]) == 0, f"{path}: use native UTC SAM files"
    )
    for key, unit in [
        ("GHI", "w/m2"),
        ("DNI", "w/m2"),
        ("DHI", "w/m2"),
        ("Temperature", "c"),
        ("Wind Speed", "m/s"),
        ("Solar Zenith Angle", "degree"),
    ]:
        require(h[key + " Units"].lower() == unit, f"{path}: unexpected {key} units")
    site = dict(
        latitude=float(h["Latitude"]),
        longitude=float(h["Longitude"]),
        altitude=float(h["Elevation"]),
        location_id=h["Location ID"],
    )
    require(
        site["location_id"]
        and np.isfinite(site["altitude"])
        and 24 <= site["latitude"] <= 50
        and -126 <= site["longitude"] <= -66,
        f"{path}: expected contiguous US site",
    )
    return year, site


def audit_year(path, year, loc):
    frame = load_nsrdb_year_csv(path)
    expected = pd.date_range(
        f"{year}-01-01", f"{year+1}-01-01", freq="5min", tz="UTC", inclusive="left"
    )
    require(
        frame.index.equals(expected),
        f"{path}: expected unique complete UTC year including leap day",
    )
    columns = ["ghi", "dni", "dhi", "temperature", "wind_speed", "albedo", "solar_zenith_angle"]
    require(
        np.isfinite(frame[columns].values).all()
        and frame.albedo.between(0, 1).all()
        and frame.wind_speed.min() >= 0,
        f"{path}: invalid meteorology",
    )
    sun = loc.get_solarposition(expected)
    err = float((sun.zenith - frame.solar_zenith_angle).abs().max())
    require(err <= 1, f"{path}: zenith disagreement {err:.3f} degrees")
    validate_daylight_azimuth(sun.zenith, sun.azimuth)
    return frame, sun, err


def window(sun):
    # Represent each US solar day on a continuous 06:00 to 06:00 UTC axis.
    day = sun.index[sun.zenith < 90]
    ticks = ((day.hour * 60 + day.minute - 360) % 1440) // 5
    first, last = int(ticks.min()), int(ticks.max())
    start = (first + last - CLOCK.horizon) // 2
    require(
        0 <= start < first and start + CLOCK.horizon > last,
        "No fixed 195-interval window with dark boundaries. Do not truncate daylight.",
    )
    return (pd.Timestamp("2000-01-01 06:00") + pd.Timedelta(minutes=start * 5)).strftime("%H:%M")


def catalogue(folder, label, years, days, target, center=None):
    files, site, audits = {}, None, {}
    for p in sorted(folder.rglob("*.csv") if center else folder.glob("newyork_*_5min.csv")):
        y, meta = header(p)
        if y not in years:
            continue
        require(
            y not in files and (site is None or site == meta),
            f"{label}: duplicate year or mixed sites",
        )
        files[y], site = p.resolve(), meta
    require(
        set(files) == set(years),
        f"{label}: missing complete annual SAM files {set(years)-set(files)}",
    )
    if center:
        require(
            max(abs(site[k] - v) for k, v in zip(("latitude", "longitude"), center)) <= 0.25,
            f"{label}: header does not match expected coordinates",
        )
    else:
        require(
            site == dict(latitude=40.72, longitude=-74.01, altitude=12.0, location_id="2733340"),
            "Wrong New York reference",
        )
    loc = Location(site["latitude"], site["longitude"], tz="UTC", altitude=site["altitude"])
    start = "08:45"
    for y, p in sorted(files.items()):
        frame, sun, err = audit_year(p, y, loc)
        if center and y == min(years):
            start = window(sun)
        audits[str(y)] = dict(
            file=p.name,
            sha256=sha_file(p),
            max_zenith_error_deg=err,
            rows=len(frame),
            nonzero_fill_flags=(
                int((frame["Fill Flag"] != 0).sum()) if "Fill Flag" in frame else None
            ),
        )
    # Include the adjacent year as a cache/fingerprint source even when it is never scored.
    ids = sorted(set(days) | {f"{y}-01-01" for y in years})
    rows = []
    for sid in ids:
        d = pd.Timestamp(sid)
        rows.append(
            dict(
                scenario_id=sid,
                year=d.year,
                source_year=d.year,
                month=d.month,
                day=d.day,
                date=sid,
                start_time=start,
                file_path=str(files[d.year]),
            )
        )
    write_manifest(
        target,
        rows,
        folder,
        latitude=site["latitude"],
        longitude=site["longitude"],
        start_time=start,
        extra_meta=site,
    )
    return dict(site=label, **site, start_time=start, files=audits)


def quantize(action, quantum):
    a = np.asarray(action, dtype=np.float64)
    require(a.shape == (2,) and np.isfinite(a).all() and (abs(a) <= 1).all(), "Bad command")
    if quantum == 0:
        return a
    levels = np.array([5.0, 10.0]) / quantum
    require(
        np.isfinite(levels).all()
        and quantum >= 0.0001
        and quantum <= 5
        and np.allclose(levels, np.rint(levels), atol=1e-9, rtol=0),
        "Resolution must divide both 5 and 10 degrees",
    )
    return np.rint(a * np.rint(levels)) / np.rint(levels)


class SiteEnv(SACEnvironment):
    def __init__(self, saved, physics, site, manifest, quantum):
        self.quantum = quantum
        options = saved["eval_env"].copy()
        years = sorted(map(int, site["files"]))
        options.update({k: site[k] for k in ("latitude", "longitude", "altitude", "start_time")})
        options.update(
            scenario_manifest=str(manifest.resolve()),
            start_date=f"{years[0]}-01-01",
            end_date=f"{years[-1]}-12-31",
        )
        super().__init__(options)
        expected = physics.copy()
        expected.update(
            site_latitude=site["latitude"],
            site_longitude=site["longitude"],
            site_altitude=site["altitude"],
            start_time=site["start_time"],
            nsrdb_year_count=len(years),
            nsrdb_manifest_sha256=sha_file(manifest),
            nsrdb_year_file_sha256={y: a["sha256"] for y, a in site["files"].items()},
        )
        require(
            expected == self.resolved_mdp
            and self.env.max_delta_tilt == 5
            and self.env.max_delta_azimuth == 10,
            "Unexpected physical or data change: "
            + str([k for k in expected if expected[k] != self.resolved_mdp.get(k)]),
        )
        contract = dict(CLOCK.contract(), episode_start_utc=site["start_time"])
        self.resolved_mdp["interval_physics"] = contract
        self.resolved_mdp["increment_quantum_deg"] = quantum
        self.clock = SimpleNamespace(
            **contract, substeps=CLOCK.substeps, control_dt_h=CLOCK.control_dt_h
        )
        self.cache_key = None

    def reset(self, scenario_id=None, realization_id=None):
        u = self.env
        # Restore the native scalar method before the next date is selected.
        u.__dict__.pop("_solar_position", None)
        obs = super().reset(scenario_id, realization_id)
        require(
            str(u.current_time.date()) == scenario_id
            and u.current_time.strftime("%H:%M") == self.clock.episode_start_utc,
            "Unexpected episode start",
        )
        key = (scenario_id, u._weather_profile_sha256)
        if key != self.cache_key:
            self.grid = prepare_grid(u, self.clock)
            self.sun = u.location.get_solarposition(u.times)
            require(self.sun.zenith.iloc[[0, -1]].min() >= 90, "Daylight cutoff")
            self.cache_key = key
        u._interval_grid = self.grid
        # Only this instance, only this reset. Exact timestamp lookup, no interpolation.
        u._solar_position = dict(zip(u.times, self.sun.itertuples())).__getitem__
        self.commands = []
        self.check_sun(obs)
        return obs

    def check_sun(self, obs):
        row = self.sun.iloc[self.steps]
        a = np.deg2rad(row.azimuth)
        require(
            np.allclose(obs[6:9], [row.zenith / 180.0, np.sin(a), np.cos(a)], atol=2e-6, rtol=0),
            "Physical observation solar geometry mismatch",
        )

    def step(self, action):
        command = quantize(action, self.quantum)
        self.commands.append(command.copy())
        obs, reward, done, info = super().step(command)
        require(
            self.env._interval_grid is self.grid, "Unexpected replacement of site integration grid"
        )
        self.check_sun(obs)
        if self.quantum:
            delta = np.array([info["delta_tilt_deg"], info["delta_azimuth_deg"]])
            require(
                np.allclose(delta / self.quantum, np.rint(delta / self.quantum), rtol=0, atol=1e-6),
                "Executed movement off hardware grid",
            )
        return obs, reward, done, info
