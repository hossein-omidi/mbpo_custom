"""Stage 2 regression tests: partition permanence, model gate and native handoff."""
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from MBPO_workspace.src.ensemble_tools import (
    calibration_indices, calibration_ready, day_balanced_indices,
    model_acceptance_passes, stochastic_reward_metrics,
)


class HistoricalReplay:
    """Numerical fixture with the same append-only metadata as ScenarioView."""
    def __init__(self):
        start = date(2020, 1, 1)
        self.scenario_names = [(start + timedelta(days=19*i)).isoformat() for i in range(24)]
        self._validation_roles = {name: ('train' if i < 8 else 'holdout')
                                  for i, name in enumerate(self.scenario_names)}
        self.active = list(range(24))
        self.refresh()

    def refresh(self):
        self.scenario_ids = np.repeat(self.active, 16).astype(np.int32)

    def scenario_split(self, fraction, seed=0):
        train = np.array([self._validation_roles[self.scenario_names[i]] == 'train'
                          for i in self.scenario_ids])
        return np.flatnonzero(train), np.flatnonzero(~train)

    def __len__(self):
        return len(self.scenario_ids)


def memberships(replay):
    train, selection, acceptance = calibration_indices(replay, .2)
    groups = [set(replay.scenario_ids[x]) for x in (train, selection, acceptance)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert sum(map(len, groups)) == len(set(replay.scenario_ids))
    return groups


def test_stage2_balanced_persistent_roles_after_append_and_eviction():
    r = HistoricalReplay()
    t, s, a = memberships(r)
    assert len(t) == len(s) == len(a) == 8
    assert calibration_ready(r, .2, min_days=8)
    # Add a new holdout day, change physical row order and evict one selection day.
    extra = '2024-12-01'
    r.scenario_names.append(extra); r._validation_roles[extra] = 'holdout'
    evicted = min(s)
    r.active = [i for i in reversed(r.active) if i != evicted] + [24]
    r.refresh()
    t2, s2, a2 = memberships(r)
    assert s2 & set(range(24)) == s - {evicted}
    assert a2 & set(range(24)) == a
    # Restoring the previous day and reconstructing from persisted metadata
    # must recover exactly its original role.
    r.active.append(evicted); r.refresh()
    _, s3, a3 = memberships(r)
    assert s3 & set(range(24)) == s
    assert a3 & set(range(24)) == a
    assert abs(len(s3)-len(a3)) == 1
    # Readiness is computed from active rows, not accumulated history.
    r.active = sorted(t | (s - {evicted}) | a); r.refresh()
    assert not calibration_ready(r, .2, min_days=8)


def test_stage2_split_cannot_hide_outer_leakage():
    r = HistoricalReplay()
    orig = r.scenario_split
    def corrupt(*args, **kwargs):
        train, holdout = orig(*args, **kwargs)
        return np.r_[train, holdout[:1]], holdout
    r.scenario_split = corrupt
    with pytest.raises(RuntimeError, match='outer scenario roles'):
        calibration_indices(r, .2)


def test_stage2_day_balancing_preserves_fifo_chronology():
    r = SimpleNamespace(scenario_ids=np.zeros(10, dtype=int), capacity=10, count=10, head=6)
    np.testing.assert_array_equal(day_balanced_indices(r, np.arange(10), 3), [6, 0, 5])


def valid_stats():
    return dict(model_skill_power_vs_persistence=.25,
                model_skill_interval_mean_power_vs_persistence=.30,
                model_skill_all_channels_vs_persistence=.20,
                model_holdout_stochastic_reward_skill_vs_persistence=.20,
                model_holdout_stochastic_reward_skill_bootstrap_lcb=.05,
                model_holdout_mean_reward_skill=.20,
                model_holdout_mean_reward_skill_lcb=.05,
                model_holdout_crps_skill=.20,
                model_holdout_crps_skill_lcb=.05,
                model_holdout_probabilistic_score_days=8,
                model_holdout_stochastic_draws=16,
                model_acceptance_split_enabled=1, model_selection_scenarios=8,
                model_acceptance_scenarios=8, model_holdout_accepted_days=8,
                model_holdout_bootstrap_days=8,
                model_holdout_min_accepted_draws_per_day=16,
                model_holdout_stochastic_acceptance=.6,
                model_holdout_min_acceptance_fraction=.4,
                model_holdout_acceptance_day_fraction=1.)


@pytest.mark.parametrize('key,value', [
    ('model_skill_power_vs_persistence', np.nan),
    ('model_skill_interval_mean_power_vs_persistence', np.inf),
    ('model_skill_all_channels_vs_persistence', 0.),
    ('model_holdout_mean_reward_skill', -.01),
    ('model_holdout_mean_reward_skill_lcb', 0.),
    ('model_holdout_crps_skill', -.01),
    ('model_holdout_crps_skill_lcb', 0.),
    ('model_holdout_probabilistic_score_days', 7),
    ('model_holdout_stochastic_draws', 15),
    ('model_holdout_stochastic_acceptance', np.nan),
    ('model_acceptance_split_enabled', 0),
    ('model_selection_scenarios', 7),
    ('model_acceptance_scenarios', 0),
    ('model_holdout_accepted_days', 7),
    ('model_holdout_bootstrap_days', 7),
    ('model_holdout_min_accepted_draws_per_day', 7),
    ('model_holdout_min_acceptance_fraction', .24),
    ('model_holdout_min_acceptance_fraction', np.nan),
    ('model_holdout_acceptance_day_fraction', .875),
])
def test_stage2_gate_fails_closed(key, value):
    stats = valid_stats()
    assert model_acceptance_passes(stats, 8, .25)
    stats[key] = value
    assert not model_acceptance_passes(stats, 8, .25)
    del stats[key]
    assert not model_acceptance_passes(stats, 8, .25)


def test_stage2_day_cluster_reward_metrics_and_support():
    from mbpo.geometry10 import POWER_NORM
    from mbpo.env.simulation_clock import CLOCK
    n = 8*16
    states = np.zeros((n, 10)); states[:, 2] = .2
    truth = np.full(n, .5); ids = np.repeat(np.arange(8), 16)
    pred = np.tile(truth + .01, (4, 1)); mask = np.ones_like(pred, bool)
    def metric():
        return stochastic_reward_metrics(states, truth, ids, pred, mask,
            power_norm=POWER_NORM, kwh_per_w=CLOCK.kwh_per_w, seed=12)
    good = metric()
    assert good['model_holdout_bootstrap_days'] == 8
    assert good['model_holdout_stochastic_reward_skill_bootstrap_lcb'] > 0
    assert np.isclose(good['model_holdout_stochastic_reward_rmse_kwh'], .01*POWER_NORM*CLOCK.kwh_per_w)
    mask[:, :16] = False
    assert metric()['model_holdout_accepted_days'] == 7
    assert np.isnan(metric()['model_holdout_stochastic_reward_skill_bootstrap_lcb'])
    pred[0, 16] = np.nan
    with pytest.raises(ValueError, match='draw/support'):
        metric()
    mask[0, 16] = False  # Invalid rejected draws are allowed, never scored.
    assert metric()['model_holdout_accepted_days'] == 7


def test_stage2_real_torch_fit_uses_separate_days_and_uncertainty_cutoff(monkeypatch):
    """Fit actual weather/power networks; don't force stochastic skill to pass."""
    from MBPO_workspace.src.dynamics import DynamicsEnsemble
    from mbpo.geometry10 import build, target_orientation_from_action
    r = HistoricalReplay(); n = len(r)
    rng = np.random.default_rng(42)
    r.actions = rng.uniform(-.3, .3, (n, 2)).astype(np.float32)
    states, next_states, means = [], [], []
    from mbpo.geometry10 import POWER_NORM
    from mbpo.env.simulation_clock import CLOCK
    for i, sid in enumerate(r.scenario_ids):
        t = i % 16; dni = 400. + 2*t + 3*sid; dhi = 80. + sid
        power = 200. + 5*t + 2*sid
        a = r.actions[i]
        nt, na, _, _ = target_orientation_from_action(30., 180., a)
        states.append(build(dni, dhi, power, 30., 180., 60., 170., (CLOCK.horizon-t)/CLOCK.horizon))
        next_states.append(build(dni+2, dhi+1, power+5, nt, na, 59.9, 170.2, (CLOCK.horizon-t-1)/CLOCK.horizon))
        means.append((power+2.5)/POWER_NORM)
    r.states = np.asarray(states, np.float32); r.next_states = np.asarray(next_states, np.float32)
    r.interval_mean_power_norm = np.asarray(means, float)
    model = DynamicsEnsemble(num_models=2, num_elites=2, hidden_dim=8, device='cpu', seed=9)
    model.require_independent_acceptance = True
    original_make = model.make_xy; used = []
    def audited_make(replay, indices):
        used.append(set(replay.scenario_ids[indices]))
        return original_make(replay, indices)
    monkeypatch.setattr(model, 'make_xy', audited_make)
    original_predict = model.predict_outcome; scored = []
    def audited_predict(states, actions, *args, **kwargs):
        outcome, uncertainty = original_predict(states, actions, *args, **kwargs)
        scored.append(len(states))
        # A controlled test of the configured production cutoff. Not a claim
        # that the learned model is good or bad.
        return outcome, np.full_like(uncertainty, 2.)
    monkeypatch.setattr(model, 'predict_outcome', audited_predict)
    stats = model.fit(r, epochs=1, patience=1, batch_size=16, max_samples=64,
                      acceptance_max_std=1.)
    train, selection, acceptance = memberships(r)
    assert len(used) == 2 and used[0] <= train and used[1] == selection
    assert not (used[0] & acceptance or used[1] & acceptance)
    assert stats['model_selection_scenarios'] == 8
    assert stats['model_selection_rows'] == 64  # actual rows, not raw partition length
    assert stats['model_acceptance_scenarios'] == 8
    assert stats['model_acceptance_split_enabled'] == 1
    assert stats['model_holdout_stochastic_acceptance'] == 0.
    assert len(scored) == 16 and set(scored) == {128}
    assert model.fitted and model.fit_count == 1 and np.isfinite(stats['model_val_nll'])
    assert not model_acceptance_passes(stats, 8, .25)


def test_stage2_rejected_refit_clears_synthetic_pool(monkeypatch):
    from MBPO_workspace.src import trainer
    class Pool:
        def __init__(self, capacity, seed=0): self.capacity = capacity; self.rows = []
    monkeypatch.setattr(trainer, 'ReplayBuffer', Pool)
    real = HistoricalReplay()
    real.active_holdout_scenario_count = 16; real.active_train_scenario_count = 8
    m = SimpleNamespace(model_holdout_fraction=.2, min_holdout_scenarios=8,
        require_model_skill=True, gjs_quantile=None, model_max_train_samples=64,
        model_epochs=1, model_patience=1, model_batch_size=16,
        model_min_acceptance_fraction=.25, model_acceptance_bootstrap_replicates=200,
        model_acceptance_confidence=.95, uncertainty_max_std=.1)
    calls = []
    def fit(*args, **kwargs):
        calls.append(kwargs)
        return dict(valid_stats(), model_skill_power_vs_persistence=np.nan)
    def forbidden(*args, **kwargs): raise AssertionError('Rejected model must not roll out')
    real.rollout_states = forbidden
    old = Pool(100); old.rows.append('old synthetic row')
    owner = SimpleNamespace(cfg=SimpleNamespace(model=m), real_pool=real,
        model_pool=old, seed=3, dynamics=SimpleNamespace(fit=fit, fit_count=1),
        fake_env=SimpleNamespace(step=forbidden), env_steps=1234)
    ac, rj, unc = trainer.MBPOTrainer._fit_and_rollout(owner)
    assert (ac, rj) == (0, 0) and np.isnan(unc)
    assert owner.model_pool is not old and not owner.model_pool.rows
    assert owner.latest_model_metrics['model_skill_pass'] == 0
    assert owner.last_model_step == owner.env_steps
    assert calls[0]['acceptance_max_std'] == m.uncertainty_max_std


def test_stage2_history_keeps_text_and_numeric_metrics():
    from SB3_workspace.workflow import _model_history_fields
    fields = _model_history_fields(dict(model_holdout_bootstrap_role='independent acceptance',
                                       model_holdout_bootstrap_days=8))
    assert fields['model_holdout_bootstrap_role'] == 'independent acceptance'
    assert fields['model_holdout_bootstrap_days'] == 8.
    assert np.isnan(fields['model_val_nll'])


def test_stage2_native_replay_history_survives_eviction_and_checkpoint():
    # This is a true native-replay regression, distinct from the numerical
    # fixture. No NSRDB files or physical simulation are required.
    pytest.importorskip('stable_baselines3')
    import pickle
    import gymnasium as gym
    from SB3_workspace.replay import MixedReplay
    from mbpo.geometry10 import LOW, HIGH, build, hold_action, POWER_NORM
    from mbpo.env.simulation_clock import CLOCK
    rb = MixedReplay(128, gym.spaces.Box(LOW, HIGH, dtype=np.float32),
        gym.spaces.Box(-1., 1., (2,), dtype=np.float32), device='cpu', n_envs=1,
        optimize_memory_usage=False, handle_timeout_termination=True,
        real_ratio=.85, model_capacity=16, reward_scale=100., scenario_seed=17,
        model_seed=8, validation_fraction=.2)
    s = build(400., 80., 200., 30., 180., 60., 170., 1.)
    sn = build(402., 81., 200., 30., 180., 59.9, 170.2,
               (CLOCK.horizon-1)/CLOCK.horizon)
    action = np.asarray(hold_action(30.,180.), np.float32)
    gross = 200.*CLOCK.kwh_per_w
    start = date(2020, 1, 1)
    def add(i):
        sid = (start+timedelta(days=i)).isoformat()
        rb.add(s[None], sn[None], action[None], np.array([100.*gross],np.float32),
            np.array([False]), [{'scenario_id':sid,'physical_reward_kwh':gross,
                'energy_kwh':gross,'movement_cost':0.,'interval_mean_power_w':200.,
                'TimeLimit.truncated':False}])
    def roles(view):
        t, sel, acc = calibration_indices(view, .2)
        return {view.scenario_names[int(i)]: role
                for role, rows in zip(('train','selection','acceptance'), (t,sel,acc))
                for i in np.unique(view.scenario_ids[rows])}
    for i in range(110): add(i)
    original=roles(rb.real_view())
    assert 'selection' in original.values() and 'acceptance' in original.values()
    for i in range(110, 180): add(i)
    current=roles(rb.real_view())
    assert len(rb.scenario_names)==180 and rb.size()==128
    assert set(original)-set(current)  # eviction actually happened
    assert all(original[name]==current[name] for name in set(original)&set(current))
    restored=pickle.loads(pickle.dumps(rb)); view=restored.real_view()
    assert roles(view)==current
    assert restored.scenario_names==rb.scenario_names
    assert restored._validation_roles==rb._validation_roles
    _, origins=view.rollout_states(100, seed=3, with_scenarios=True)
    assert origins and all(current[sid]=='train' for sid in origins)


def test_stage2_accepted_refit_admits_only_supported_rows():
    from MBPO_workspace.src import trainer
    class Pool:
        capacity = 100
        def __init__(self): self.rows = []; self.pruned = None
        def prune_before_generation(self, minimum): self.pruned = minimum; return 0
        def add(self, *args, **kwargs): self.rows.append((args, kwargs))
    real = HistoricalReplay()
    real.active_holdout_scenario_count = 16; real.active_train_scenario_count = 8
    states = np.zeros((3, 10), dtype=np.float32)
    actions = np.zeros((3, 2), dtype=np.float32)
    origins = real.scenario_names[:3]
    def rollout(n, with_scenarios):
        assert n == 3 and with_scenarios
        return states, origins
    real.rollout_states = rollout
    def act(s, deterministic):
        assert s is states and deterministic is False
        return actions
    def step(s, a, **kwargs):
        assert kwargs['stochastic'] is True and kwargs['project_to_bounds'] is False
        assert kwargs['scenario_ids'] == origins and kwargs['max_std'] == .1
        return (states.copy(), np.array([.01, np.nan, .02]),
                np.zeros(3, dtype=bool), np.array([.01, .5, .02]),
                np.array([True, False, True]))
    m = SimpleNamespace(model_holdout_fraction=.2, min_holdout_scenarios=8,
        require_model_skill=True, gjs_quantile=None, model_max_train_samples=64,
        model_epochs=1, model_patience=1, model_batch_size=16,
        model_min_acceptance_fraction=.25, model_acceptance_bootstrap_replicates=200,
        model_acceptance_confidence=.95, uncertainty_max_std=.1,
        model_retain_epochs=4, rollout_batch_size=3)
    pool = Pool()
    owner = SimpleNamespace(cfg=SimpleNamespace(model=m), real_pool=real,
        model_pool=pool, seed=3, dynamics=SimpleNamespace(fit=lambda *a, **k:valid_stats(), fit_count=7),
        fake_env=SimpleNamespace(step=step,last_feasibility={}),
        agent=SimpleNamespace(act=act), env_steps=1234)
    accepted, rejected, mean_std = trainer.MBPOTrainer._fit_and_rollout(owner)
    assert (accepted,rejected)==(2,1) and np.isclose(mean_std,.015)
    assert owner.model_pool is pool and pool.pruned==4
    assert [row[0][2] for row in pool.rows]==[.01,.02]
    assert all(row[1]['generation']==7 for row in pool.rows)
    assert owner.latest_model_metrics['model_skill_pass']==1
    assert owner.latest_model_metrics['model_attempted']==3
    assert owner.last_model_step==owner.env_steps
