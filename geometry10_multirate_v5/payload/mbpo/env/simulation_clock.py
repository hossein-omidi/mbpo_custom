"""One fixed NSRDB/control grid; independent numerical quadrature resolution."""
from dataclasses import dataclass
import math

START_UTC = '08:45'
FREQUENCY = '5min'
WEATHER_SECONDS = 300
CONTROL_SECONDS = WEATHER_SECONDS
HORIZON = 195
PERIODS = HORIZON + 1
DURATION_SECONDS = HORIZON * CONTROL_SECONDS
# The only numerical integration tuning parameter. Changing it changes the MDP
# fingerprint, not the number of RL decisions or optimization steps.
INTEGRATION_SECONDS = 30
JOULES_PER_KWH = 3600000.0
CONTROL_HOURS = CONTROL_SECONDS / 3600.0
W_TO_KWH = CONTROL_SECONDS / JOULES_PER_KWH
REVISION = 'geometry10_multirate_sequential_midpoint_v1'

@dataclass(frozen=True)
class Clock:
    control_seconds: float = CONTROL_SECONDS
    integration_seconds: float = INTEGRATION_SECONDS

    def __post_init__(self):
        if not (math.isfinite(self.control_seconds) and math.isfinite(self.integration_seconds)
                and 0 < self.integration_seconds <= self.control_seconds):
            raise ValueError('Invalid physical clock')

    @property
    def substeps(self):
        return math.ceil(self.control_seconds / self.integration_seconds)

    @property
    def step_seconds(self):
        return self.control_seconds / self.substeps

    def metadata(self):
        return dict(revision=REVISION, weather_seconds=WEATHER_SECONDS,
                    control_seconds=self.control_seconds, integration_max_seconds=self.integration_seconds,
                    integration_actual_seconds=self.step_seconds, integration_nodes=self.substeps,
                    quadrature='uniform_composite_midpoint', weather_reconstruction='linear_native_samples_dni_zero_below_horizon',
                    motion='sequential_tilt_then_azimuth_then_hold', boundary_power='instantaneous',
                    reward_power='interval_mean', timezone='UTC')
