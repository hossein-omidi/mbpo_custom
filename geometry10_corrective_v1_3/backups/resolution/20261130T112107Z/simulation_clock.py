"""One fixed native-weather/control grid; only quadrature resolution is tunable."""
from dataclasses import dataclass

JOULES_PER_KWH = 3_600_000.0

@dataclass(frozen=True)
class SimulationClock:
    weather_dt_s: int = 300
    control_dt_s: int = 300
    integration_dt_s: int = 30
    episode_duration_s: int = 58_500
    episode_start_utc: str = '08:45'

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in (self.weather_dt_s, self.control_dt_s, self.integration_dt_s, self.episode_duration_s)):
            raise ValueError('Clock intervals must be positive integer seconds')
        if (self.weather_dt_s, self.control_dt_s, self.episode_duration_s, self.episode_start_utc) != (300, 300, 58500, '08:45'):
            raise ValueError('This protocol fixes the native weather/control/day grid; only quadrature can change')
        if self.control_dt_s % self.integration_dt_s:
            raise ValueError('Integration step must divide the control interval')

    @property
    def horizon(self): return self.episode_duration_s // self.control_dt_s
    @property
    def periods(self): return self.horizon + 1
    @property
    def substeps(self): return self.control_dt_s // self.integration_dt_s
    @property
    def control_dt_h(self): return self.control_dt_s / 3600.0
    @property
    def freq(self): return f'{self.control_dt_s // 60}min'
    @property
    def kwh_per_w(self): return self.control_dt_s / JOULES_PER_KWH
    def contract(self):
        return dict(weather_dt_s=self.weather_dt_s, control_dt_s=self.control_dt_s,
                    integration_dt_s=self.integration_dt_s, episode_duration_s=self.episode_duration_s,
                    episode_start_utc=self.episode_start_utc, horizon=self.horizon, periods=self.periods,
                    quadrature='common_composite_midpoint', weather_reconstruction='point_linear_closure_residual_v1',
                    actuator='sequential_tilt_first_constant_rate_signed_azimuth_v1',
                    reward='integrated_gross_minus_analytic_motor_v1')

# Change only this numerical parameter, after the convergence gate. New run required.
CLOCK = SimulationClock(integration_dt_s=30)
