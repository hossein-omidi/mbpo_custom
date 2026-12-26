import numpy as np
import pytest
from PV_experiments.representation.scientific_suite import crossed


def test_common_weather_not_independent_seeds():
    x=np.broadcast_to(np.array([[1.,3.],[5.,7.]]),(3,2,2)).copy()
    s=crossed(x)
    assert s['mean']==4
    assert s['sd_seed_means']==0
    assert s['var_day_given_seed']==4
    assert s['var_draw_given_seed_day']==1
    assert s['mc_se_common_weather']==pytest.approx(np.sqrt(.5))
    assert s['sd_total']**2==pytest.approx(5)


def test_seed_variance_and_missing():
    x=np.arange(12.).reshape(3,2,2)
    s=crossed(x)
    assert s['sd_seed_means']==4
    assert s['var_seed']==pytest.approx(32/3)
    with pytest.raises(ValueError):crossed(x[:1])
    x[0,0,0]=np.nan
    with pytest.raises(ValueError):crossed(x)


def test_shared_baseline_and_paired_gain(tmp_path):
    import pandas as pd
    from PV_experiments.representation.common import Figures
    from PV_experiments.representation.scientific_suite import final_energy
    from PV_experiments.representation.standalone_statistics import METHODS
    frames = []
    for seed in range(3):
        rows = []
        for day in ("2020-01-01", "2020-02-01"):
            for draw in range(2):
                for method in METHODS:
                    net = 1 + draw + (seed * .01 if method == "sac" else 0)
                    rows.append(dict(scenario_id=day, draw=draw, method=method, net_kwh=net,
                                     gross_kwh=net, movement_kwh=0, initial_tilt_deg=30,
                                     initial_azimuth_deg=180, weather_sha256=f"{day}-{draw}"))
        frames.append(pd.DataFrame(rows))
    figs = Figures(tmp_path)
    final_energy(frames, [0, 1, 2], tmp_path, figs)
    stats = pd.read_csv(tmp_path / "crossed_uncertainty.csv")
    net = stats[stats.quantity == "net_wh"].set_index("method")
    assert pd.isna(net.loc["astronomical", "sd_seed_means"])
    gain = net.loc["sac_minus_astronomical"]
    assert gain["mean"] == pytest.approx(10)
    assert gain.sd_seed_means == pytest.approx(10)
    assert gain.mc_se_common_weather == pytest.approx(0)
    frames[1]["weather_sha256"] = "different"
    with pytest.raises(ValueError, match="differs across seeds"):
        final_energy(frames, [0, 1, 2], tmp_path, figs)


def test_rich_reader_rejects_shifted_utc(tmp_path):
    from PV_experiments.representation import trajectories as tr
    sid = "2020-02-29"
    path = tmp_path / "seed0" / (sid + ".npz")
    path.parent.mkdir()
    stamps = [t.isoformat() for t in tr.clock_grid(sid)]
    n = len(stamps)
    np.savez(path, raw=np.zeros((1, len(tr.STANDALONE_METHODS), n, len(tr.FIELDS))),
             weather=np.zeros((1, n, len(tr.WEATHER))), oracle=np.zeros((1, n, len(tr.ORACLE_FIELDS))),
             profile_sha256=["a"*64], timestamps=stamps[1:] + stamps[:1])
    manifest = dict(draws=1, files={f"seed0/{sid}.npz": tr.sha(path)})
    with pytest.raises(ValueError, match="response UTC grid mismatch"):
        tr.load_standalone_rich_day(tmp_path, manifest, 0, sid)
