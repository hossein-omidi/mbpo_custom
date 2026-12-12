"""Physical motion diagnostics shared by SAC training and evaluation."""
from __future__ import annotations

import numpy as np


def motion_diagnostics(infos, reversal_threshold_deg: float = 1.0) -> dict:
    """Summarize executed travel, direction reversals, and solar misalignment."""
    tilt_deltas = [float(row.get('delta_tilt_deg', 0.0) or 0.0) for row in infos]
    azimuth_deltas = [float(row.get('delta_azimuth_deg', 0.0) or 0.0) for row in infos]

    def reversals(values):
        # Ignore sub-threshold motion, but retain the last meaningful direction
        # so a small deadband step does not hide a genuine reversal.
        last_direction = 0
        count = 0
        for value in values:
            if not np.isfinite(value) or abs(value) < reversal_threshold_deg:
                continue
            direction = 1 if value > 0.0 else -1
            if last_direction and direction != last_direction:
                count += 1
            last_direction = direction
        return count

    misalignment = []
    weighted_sum = 0.0
    weight_sum = 0.0
    for row in infos:
        try:
            zenith = float(row['solar_zenith_deg'])
            solar_azimuth = float(row['solar_azimuth_deg'])
            tilt = float(row['tilt'])
            panel_azimuth = float(row['azimuth'])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite([zenith, solar_azimuth, tilt, panel_azimuth]).all() or zenith >= 90.0:
            continue
        beta, z = np.deg2rad(tilt), np.deg2rad(zenith)
        delta_azimuth = np.deg2rad(panel_azimuth - solar_azimuth)
        cosine = (np.cos(beta) * np.cos(z)
                  + np.sin(beta) * np.sin(z) * np.cos(delta_azimuth))
        angle = float(np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0))))
        misalignment.append(angle)
        try:
            dni = max(0.0, float(row.get('dni_wm2', 0.0) or 0.0))
        except (TypeError, ValueError):
            dni = 0.0
        weighted_sum += dni * angle
        weight_sum += dni

    return {
        'tilt_travel_deg': float(sum(abs(x) for x in tilt_deltas)),
        'azimuth_travel_deg': float(sum(abs(x) for x in azimuth_deltas)),
        'tilt_direction_reversals': int(reversals(tilt_deltas)),
        'azimuth_direction_reversals': int(reversals(azimuth_deltas)),
        'total_direction_reversals': int(reversals(tilt_deltas) + reversals(azimuth_deltas)),
        'mean_daylight_solar_misalignment_deg': (
            float(np.mean(misalignment)) if misalignment else float('nan')),
        'dni_weighted_solar_misalignment_deg': (
            float(weighted_sum / weight_sum) if weight_sum > 0.0 else float('nan')),
        'daylight_misalignment_samples': int(len(misalignment)),
    }
