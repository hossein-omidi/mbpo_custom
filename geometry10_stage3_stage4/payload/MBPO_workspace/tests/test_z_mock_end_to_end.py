"""Current Geometry10 contracts replacing the obsolete 117-step mock trainer."""
from __future__ import annotations

import inspect
import numpy as np
import pytest

from mbpo.env.simulation_clock import CLOCK, SimulationClock
from mbpo.geometry10 import ACTION_DIM, STATE_DIM
from SAC_workspace.src.config.config import SACConfig
from SB3_workspace.env import validate_reference_grid
from MBPO_workspace.src.trainer import validate_model_fit_frequency


def test_clock_default_is_the_active_production_clock():
    assert SimulationClock().contract() == CLOCK.contract()
    assert CLOCK.weather_dt_s == CLOCK.control_dt_s == 300
    assert CLOCK.control_dt_s % CLOCK.integration_dt_s == 0
    assert CLOCK.substeps * CLOCK.integration_dt_s == CLOCK.control_dt_s
    assert CLOCK.horizon * CLOCK.control_dt_s == CLOCK.episode_duration_s
    assert CLOCK.periods == CLOCK.horizon + 1
    assert CLOCK.horizon == 195
    assert STATE_DIM == 10
    assert ACTION_DIM == 2


def test_native_adapter_rejects_the_obsolete_117_step_physical_fixture():
    class LegacyPhysical:
        def __init__(self):
            self.unwrapped = self
            self.horizon = 117
            self.num_action_steps = 117
            self.periods = 118
            self.multirate_enabled = True
            self.interval_hours = CLOCK.control_dt_h
            self.times = (
                np.datetime64("2025-01-01T08:45")
                + np.arange(self.periods) * np.timedelta64(CLOCK.control_dt_s, "s")
            )

    with pytest.raises(ValueError, match="Expected 195 physical transitions"):
        validate_reference_grid(LegacyPhysical())


def test_model_refits_must_land_on_complete_geometry10_day_boundaries():
    assert validate_model_fit_frequency(2 * CLOCK.horizon, CLOCK.horizon) == 2 * CLOCK.horizon
    with pytest.raises(ValueError, match="episode horizon"):
        validate_model_fit_frequency(117, CLOCK.horizon)


def test_sac_configuration_requires_the_scenario_protocol():
    parameters = inspect.signature(SACConfig).parameters
    assert "protocol" in parameters
    assert parameters["protocol"].default is inspect.Parameter.empty
