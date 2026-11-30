# Focused tests for geometry10_corrective_v1_3.
import numpy as np

from mbpo.env.simulation_clock import CLOCK, SimulationClock
from MBPO_workspace.src.ensemble_tools import (
    stochastic_reward_metrics, calibration_indices, calibration_ready)
from SB3_workspace.replay import _bounded_model_batch
from PV_experiments.representation.dataset import integrate_boundary_samples


def test_shared_clock_contract_preserves_five_minute_decisions():
    assert CLOCK.weather_dt_s == 300
    assert CLOCK.control_dt_s == 300
    assert CLOCK.control_dt_s % CLOCK.integration_dt_s == 0
    assert CLOCK.substeps * CLOCK.integration_dt_s == CLOCK.control_dt_s
    assert CLOCK.horizon == 195
    assert CLOCK.periods == 196
    assert SimulationClock(integration_dt_s=30).substeps == 10
    assert SimulationClock(integration_dt_s=15).substeps == 20
    assert CLOCK.contract()["weather_reconstruction"]


def test_boundary_weather_integration_covers_a_complete_interval():
    value = integrate_boundary_samples([0.0, 300.0], 1.0 / 12.0)
    assert np.isclose(value, 0.0125, rtol=0, atol=1e-12)


def test_reward_gate_bootstraps_independent_days_not_rows():
    n_days, rows_per_day, draws = 12, 16, 4
    n = n_days * rows_per_day
    states = np.zeros((n, 10), dtype=float)
    states[:, 2] = 0.10
    truth = np.full(n, 0.50)
    scenario_ids = np.repeat(np.arange(n_days), rows_per_day)
    sampled = np.tile((truth + 0.01)[None, :], (draws, 1))
    accepted = np.ones_like(sampled, dtype=bool)

    metrics = stochastic_reward_metrics(
        states, truth, scenario_ids, sampled, accepted,
        power_norm=2000.0, kwh_per_w=300.0 / 3_600_000.0,
        min_acceptance_fraction=0.25, bootstrap_replicates=500,
        confidence=0.95, seed=17)

    assert metrics["model_holdout_accepted_days"] == n_days
    assert metrics["model_holdout_bootstrap_days"] == n_days
    assert metrics["model_holdout_min_acceptance_fraction"] == 1.0
    assert metrics["model_holdout_stochastic_reward_skill_bootstrap_lcb"] > 0.0

    sparse = np.zeros_like(accepted)
    for day in range(n_days):
        cols = np.flatnonzero(scenario_ids == day)
        sparse[0, cols[:8]] = True
    sparse_metrics = stochastic_reward_metrics(
        states, truth, scenario_ids, sampled, sparse,
        power_norm=2000.0, kwh_per_w=300.0 / 3_600_000.0,
        min_acceptance_fraction=0.25, bootstrap_replicates=500,
        confidence=0.95, seed=17)
    assert sparse_metrics["model_holdout_accepted_days"] == 0
    assert sparse_metrics["model_holdout_min_acceptance_fraction"] < 0.25
    assert np.isnan(sparse_metrics["model_holdout_stochastic_reward_skill_bootstrap_lcb"])


def test_synthetic_replay_budget_is_capped_by_pool_reuse():
    used = 0
    batches = []
    for remaining_updates in (4, 3, 2, 1):
        n = _bounded_model_batch(
            desired=100, pool_size=100, draws_used=used,
            updates_remaining=remaining_updates, max_reuse=2.0)
        batches.append(n)
        used += n
    assert batches == [50, 50, 50, 50]
    assert used == 200


class _SplitReplay:
    def __init__(self, n_days):
        self.scenario_names = [f"day-{i}" for i in range(n_days)]
        self.scenario_ids = np.repeat(np.arange(n_days), 16)

    def scenario_split(self, fraction, seed=0):
        return np.array([], dtype=int), np.arange(len(self.scenario_ids), dtype=int)


def test_independent_day_gate_is_balanced_and_disjoint():
    replay = _SplitReplay(16)
    train, selection, acceptance = calibration_indices(replay, 0.2)
    assert len(train) == 0
    assert len(np.unique(replay.scenario_ids[selection])) == 8
    assert len(np.unique(replay.scenario_ids[acceptance])) == 8
    assert set(np.unique(replay.scenario_ids[selection])).isdisjoint(
        set(np.unique(replay.scenario_ids[acceptance])))
    assert not calibration_ready(_SplitReplay(8), 0.2, min_days=8)
    assert calibration_ready(_SplitReplay(16), 0.2, min_days=8)


def test_managed_representation_uses_canonical_decision_and_response_clocks():
    from PV_experiments.representation.statistics import (
        clock_grid, trajectory_clock, cumulative_plot_series)
    import pandas as pd
    sid='2024-12-31'
    grid=clock_grid(sid)
    expected=pd.date_range(f'{sid} {CLOCK.episode_start_utc}',periods=CLOCK.periods,freq=CLOCK.freq,tz='UTC')
    assert grid.equals(expected[1:])
    assert grid[-1].date()>grid[0].date()
    decision,role_a=trajectory_clock('action_tilt')
    response,role_p=trajectory_clock('power_w')
    assert (role_a,role_p)==('decision','response')
    np.testing.assert_allclose(response-decision,CLOCK.control_dt_h,rtol=0,atol=1e-12)
    np.testing.assert_allclose(np.diff(response),CLOCK.control_dt_h,rtol=0,atol=1e-12)
    gross=np.cumsum(np.full(CLOCK.horizon,1000.*CLOCK.kwh_per_w))
    clock,curve,sd=cumulative_plot_series(response,gross,np.zeros(CLOCK.horizon))
    assert len(clock)==CLOCK.periods and curve[0]==sd[0]==0
    assert np.isclose(clock[0],decision[0]) and np.isclose(curve[-1],gross[-1])
    irradiance=np.full(CLOCK.periods,1000.)
    assert np.isclose(integrate_boundary_samples(irradiance,CLOCK.control_dt_h),CLOCK.horizon*CLOCK.control_dt_h)

