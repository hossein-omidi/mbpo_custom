"""Deterministic block ordering, frozen roles, and native SB3 recovery."""
from copy import deepcopy
import numpy as np
import pytest
from SAC_workspace.src.training.experiment_protocol import (
    configure_training_blocks, DayBlockSchedule, canonical_json_sha256,
)


def base(n=200):
    from datetime import date, timedelta
    p = dict(train_ids=[(date(2018,1,1)+timedelta(days=i)).isoformat() for i in range(n)],
             train_probabilities=[1/n]*n, split_seed=2026,
             validation_ids=['held-validation'], test_ids=['held-test'])
    p['protocol_sha256'] = canonical_json_sha256(p)
    return p


def settings(focus=100, rehearsal=150, draw=0, pose=True, focus_ids=None):
    return dict(focus_episodes=focus, rehearsal_episodes=rehearsal,
                fixed_draw=draw, fixed_initial_orientation=pose, focus_ids=focus_ids)


def test_frozen_protocol_and_validation():
    old = base(); original = deepcopy(old)
    assert configure_training_blocks(old, None) is old
    p = configure_training_blocks(old, settings())
    assert old == original
    assert p['train_ids'] == old['train_ids'] and p['validation_ids'] == old['validation_ids'] and p['test_ids'] == old['test_ids']
    copy = dict(p); digest = copy.pop('protocol_sha256')
    assert digest == canonical_json_sha256(copy)
    assert digest != configure_training_blocks(old, settings(draw=None))['protocol_sha256']
    for kw in (dict(focus=0), dict(rehearsal=200), dict(draw=-1), dict(pose=1)):
        with pytest.raises(ValueError): configure_training_blocks(old, settings(**kw))
    old['train_probabilities'][0] *= 2
    with pytest.raises(ValueError): configure_training_blocks(old, settings())
    p['test_ids'].append(p['train_ids'][0])
    with pytest.raises(ValueError, match='leaked'): DayBlockSchedule(p, 0)


def test_strict_blocks_and_complete_anchor_pass():
    p = configure_training_blocks(base(5), settings(rehearsal=0))
    s = DayBlockSchedule(p, 11)
    anchors = [s.at(i*100)[0] for i in range(6)]
    assert len(set(anchors[:5])) == 5 and anchors[5] != anchors[4]
    for b in range(6):
        assert all(s.at(b*100+j) == (anchors[b], 'focus', b, anchors[b]) for j in range(100))
    assert s.at(99)[0] != s.at(100)[0]


def test_hybrid_diversity_and_random_access_resume():
    p = configure_training_blocks(base(), settings())
    s = DayBlockSchedule(p, 3)
    plan = [s.at(i) for i in range(1000)]
    for b in range(4):
        part = plan[b*250:(b+1)*250]; anchor = part[-1][3]
        assert len({x[0] for x in part[:150]}) == 150
        assert all(x[0] != anchor and x[1] == 'rehearsal' for x in part[:150])
        assert all(x == (anchor, 'focus', b, anchor) for x in part[150:])
        assert len({x[0] for x in part}) == 151
    assert len({plan[i][3] for i in range(0,1000,250)}) == 4
    fresh = DayBlockSchedule(p, 3)
    for i in [999, 149, 150, 249, 250, 1, 551, 0]:
        assert fresh.at(i) == plan[i]
    assert DayBlockSchedule(p, 4).at(0) != plan[0]
    # Full 50k ring at every completed focus block contains all its preceding rehearsal days.
    for end in (250,500,750,1000):
        assert len({x[0] for x in plan[max(0,end-256):end]}) >= 151


def test_adapter_fixed_draw_and_no_mid_episode_reset():
    from SB3_workspace.env import PVEnv
    from SB3_workspace.tests.test_native_runtime import Physical
    class Fixture(Physical):
        randomize_initial_orientation = False
        def reset(self, scenario_id=None, realization_id=None):
            self._weather_realization_id = realization_id
            return super().reset(scenario_id, realization_id)
    p = configure_training_blocks(base(5), settings(focus=2, rehearsal=0))
    e = PVEnv(Fixture(), p, np.random.default_rng(42), schedule_seed=1)
    expected = DayBlockSchedule(p, 1)
    for i in range(5):
        _, info = e.reset()
        assert info['scenario_id'] == expected.at(i)[0]
        assert e.physical._weather_realization_id == 0
        for j in range(e.physical.horizon):
            _, _, done, _, _ = e.step(np.zeros(2, dtype=np.float32))
            if j == 0:
                with pytest.raises(RuntimeError, match='incomplete'): e.reset()
        assert done and e.completed_episodes == i+1


@pytest.mark.parametrize('mbpo', [False, True])
def test_native_resume_across_focus_switch(mbpo):
    """Use actual SB3 native replay/optimizer and the existing numerical PV fixture."""
    import torch
    from types import SimpleNamespace
    from SB3_workspace.env import PVEnv
    from SB3_workspace.policy import NativePolicy
    from SB3_workspace.workflow import restore_replay
    from SB3_workspace.tests.test_native_runtime import Physical
    class Fixture(Physical):
        randomize_initial_orientation = True
    p = configure_training_blocks(base(5), settings(focus=2, rehearsal=1, draw=None, pose=False))
    def make():
        e = PVEnv(Fixture(), p, np.random.default_rng(17), schedule_seed=7)
        kw = dict(real_ratio=.5,model_capacity=12,reward_scale=100.,scenario_seed=8,model_seed=9,validation_fraction=.2) if mbpo else None
        a = NativePolicy(env=e,hidden_sizes=(8,8),replay_size=32,start_steps=4,batch_size=2,updates_per_step=1,mbpo_kwargs=kw)
        a.model.action_space.seed(36)
        return e,a
    torch.manual_seed(71); np.random.seed(71)
    e,a = make()
    # At episode 3, the next auto-reset enters block 1. Pause at episode 2,
    # continue over the switch and compare exact replay plus network parameters.
    def learn(agent):
        if mbpo:
            rb=agent.model.replay_buffer
            before=agent.model.num_timesteps
            rb.begin_episode(max(0,before+3-max(before,4)))
        agent.model.learn(3,reset_num_timesteps=False,progress_bar=False)
    learn(a); learn(a)
    archive=a.state_dict(); replay=a.replay_state()
    sr,pr=e.checkpoint_rng(); explore=deepcopy(a.model.action_space.np_random.bit_generator.state)
    torch_rng=torch.get_rng_state(); numpy_rng=np.random.get_state()
    learn(a); learn(a)
    expected={k:v.clone() for k,v in a.model.policy.state_dict().items()}
    real=a.model.replay_buffer
    e2,b=make(); b.load_state_dict(archive)
    owner=SimpleNamespace(agent=b,native_env=e2,env=e2.physical)
    restore_replay(owner,replay,mbpo)
    assert e2.completed_episodes==2
    e2.scenario_rng.bit_generator.state=sr; e2.physical.np_random.set_state(pr)
    b.model.action_space.np_random.bit_generator.state=explore
    torch.set_rng_state(torch_rng); np.random.set_state(numpy_rng)
    learn(b); learn(b)
    assert b.updates==a.updates==8 and b.model.num_timesteps==a.model.num_timesteps==12
    assert e2.completed_episodes==e.completed_episodes==4
    assert e2.scenario_id==e.scenario_id==DayBlockSchedule(p,7).at(4)[0]
    restored=b.model.replay_buffer
    for k in ('observations','next_observations','actions','rewards','dones','timeouts'):
        np.testing.assert_array_equal(getattr(real,k)[:12],getattr(restored,k)[:12])
    for k,v in b.model.policy.state_dict().items():torch.testing.assert_close(v,expected[k],atol=1e-7,rtol=1e-6)


def test_readiness_audit_detects_wrong_day_and_fixed_seed():
    from PV_experiments.readiness import audit_history
    p = configure_training_blocks(base(5), settings(focus=2, rehearsal=1))
    plan = DayBlockSchedule(p, 0)
    rows=[]
    for i in range(6):
        sid=plan.at(i)[0]
        rows.append(dict(epoch=i+1,env_steps=(i+1)*195,updates=(i+1)*195*2,
                         scenario_id=sid,weather_realization_seed=p['train_ids'].index(sid),
                         gross_energy_kwh=1.,movement_cost_kwh=.1,return_kwh=.9,
                         alpha=.1,episode_seconds=1.,actor_loss=0.,critic_loss=0.,alpha_loss=0.))
    sac=dict(start_steps=0,updates_per_step=2,batch_size=256,replay_size=50000)
    assert audit_history(rows,'sac',sac,None,p,6,195,seed=0)['updates']==2340
    bad=deepcopy(rows);bad[1]['scenario_id']=next(x for x in p['train_ids'] if x!=bad[1]['scenario_id'])
    with pytest.raises(ValueError,match='frozen block'):audit_history(bad,'sac',sac,None,p,6,195,seed=0)
    bad=deepcopy(rows);bad[2]['weather_realization_seed']=999
    with pytest.raises(ValueError,match='weather draw'):audit_history(bad,'sac',sac,None,p,6,195,seed=0)


def test_explicit_anchor_cohort_is_training_only():
    old=base(); chosen=old['train_ids'][::50]
    p=configure_training_blocks(old,settings(focus_ids=chosen))
    s=DayBlockSchedule(p,2)
    assert {s.at(i*250+150)[0] for i in range(len(chosen))}==set(chosen)
    assert set(s.at(i)[0] for i in range(150))-set(chosen)
    with pytest.raises(ValueError):configure_training_blocks(old,settings(focus_ids=[chosen[0],old['test_ids'][0]]))
    with pytest.raises(ValueError):configure_training_blocks(old,settings(focus_ids=[chosen[0],chosen[0]]))


def test_multiple_passes_no_boundary_merge_and_random_access():
    for n in (2,3,5,17):
        p=configure_training_blocks(base(n), settings(focus=2,rehearsal=0))
        s=DayBlockSchedule(p, 31)
        plan=[s.at(i*2)[0] for i in range(20*n)]
        assert all(a!=b for a,b in zip(plan,plan[1:]))
        assert all(set(plan[i:i+n])==set(p['train_ids']) for i in range(0,len(plan),n))
        other=DayBlockSchedule(p,31)
        for i in reversed(range(len(plan))):assert other.at(2*i)[0]==plan[i]
        if n>2:assert len({tuple(plan[i:i+n]) for i in range(0,len(plan),n)})>1


def test_exact_strict_bound_and_required_days():
    from types import SimpleNamespace
    from SAC_workspace.src.training.experiment_protocol import strict_block_max_days, required_model_days
    s=DayBlockSchedule(configure_training_blocks(base(),settings(rehearsal=0)),1)
    assert strict_block_max_days(s,50000,195)==4
    assert strict_block_max_days(s,200000,195)==12
    assert strict_block_max_days(s,200000,195,epochs=900)==9
    assert required_model_days(SimpleNamespace(min_holdout_scenarios=8,require_model_skill=True,gjs_quantile=None))==24
    assert required_model_days(SimpleNamespace(min_holdout_scenarios=4,require_model_skill=True,gjs_quantile=None))==20
    # Exhaustive small integer window geometry: exact maximum intersected blocks.
    for length in range(1,12):
        for size in range(1,30):
            exact=max((offset+size-1)//length+1 for offset in range(length))
            assert exact==1+(size+length-2)//length


def test_paired_history_audit_and_no_partial_history():
    from SAC_workspace.src.training.experiment_protocol import audit_block_history
    p=configure_training_blocks(base(5),settings(focus=2,rehearsal=0));s=DayBlockSchedule(p,2)
    rows=[dict(epoch=i+1,env_steps=(i+1)*195,scenario_id=s.at(i)[0],weather_realization_seed=str(p['train_ids'].index(s.at(i)[0]))) for i in range(30)]
    assert len(audit_block_history(p,2,rows,195,expected_epochs=30))==5
    with pytest.raises(ValueError,match='Incomplete'):audit_block_history(p,2,rows[:-1],195,expected_epochs=30)
    rows[1]['weather_realization_seed']='999'
    with pytest.raises(ValueError,match='weather draw'):audit_block_history(p,2,rows,195)


def test_no_completed_fit_representation_is_explicit(tmp_path):
    import json
    import pandas as pd
    from PV_experiments.representation.motion_diagnostics import render_probabilistic_gate
    keys=('model_holdout_mean_reward_skill','model_holdout_mean_reward_skill_lcb',
          'model_holdout_crps_skill','model_holdout_crps_skill_lcb',
          'model_holdout_mean_reward_rmse_kwh','model_holdout_mean_persistence_rmse_kwh',
          'model_holdout_fair_crps_kwh','model_holdout_persistence_crps_kwh',
          'model_holdout_probabilistic_score_days')
    frame=pd.DataFrame(dict(model_fit_completed=[0],env_steps=[195],model_skill_pass=[0],**{k:[float('nan')] for k in keys}))
    class NoFigure:
        def save(self,*args):raise AssertionError('No fit means no skill figure')
    render_probabilistic_gate({('mbpo',0):frame},[0],NoFigure(),tmp_path)
    assert json.loads((tmp_path/'probabilistic_gate_status.json').read_text())['status']=='unavailable_no_completed_fits'
    assert not (tmp_path/'probabilistic_gate_history.csv').exists()

def test_thermal6_final_full_catalogue_permutation_and_audit():
    from SAC_workspace.src.training.experiment_protocol import audit_block_history
    p = configure_training_blocks(base(17), settings(focus=1, rehearsal=0))
    assert p['training_blocks']['mode'] == 'uniform_day_cycles_v3'
    s = DayBlockSchedule(p, 31)
    plan = [s.at(i)[0] for i in range(17*4)]
    for c in range(4):
        assert plan[c*17:(c+1)*17] == [s.anchor_ids[int(j)] for j in s._raw_order(c)]
    fresh = DayBlockSchedule(p, 31)
    assert all(fresh.at(i)[0] == plan[i] for i in reversed(range(len(plan))))
    rows = [dict(epoch=i+1,env_steps=(i+1)*195,scenario_id=day,
                 weather_uncertainty_enabled='False',weather_realization_seed='') for i,day in enumerate(plan)]
    assert audit_block_history(p,31,rows,195,expected_epochs=len(rows)) == {}
    for row in rows:
        row.update(weather_uncertainty_enabled='True',weather_realization_seed=str(p['train_ids'].index(row['scenario_id'])))
    assert len(audit_block_history(p,31,rows,195)) == 17
    rows[-1]['weather_realization_seed'] = '99999'
    with pytest.raises(ValueError,match='weather draw'):
        audit_block_history(p,31,rows,195)
    # Historical V2 protocol still reconstructs its old ordering.
    old = deepcopy(p); old['training_blocks']['mode'] = 'focused_day_blocks_v2'
    legacy = DayBlockSchedule(old,31)
    for c in range(4):
        expected = legacy._raw_order(c)
        if c and expected[0] == legacy._raw_order(c-1)[-1]:
            expected[0],expected[1] = expected[1],expected[0]
        assert [legacy.at(c*17+i)[0] for i in range(17)] == [legacy.anchor_ids[int(j)] for j in expected]

