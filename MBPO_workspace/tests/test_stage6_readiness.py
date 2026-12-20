# THERMAL6_MODE_V2
"""Stage 6/7 software acceptance tests; no fabricated NSRDB skill evidence."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
from PV_experiments.readiness import audit_history


def history(algorithm='sac'):
    sac=dict(start_steps=2, updates_per_step=2, batch_size=4, replay_size=10)
    model=dict(model_train_freq=2, real_ratio=.5, require_model_skill=True,
               min_holdout_scenarios=8, model_min_acceptance_fraction=.25,
               model_pool_capacity=10, model_retain_epochs=2, rollout_batch_size=4,
               rollout_length=1, model_max_reuse_per_episode=8.)
    rows=[]
    for i in range(1,4):
        steps=2*i; updates=max(0,steps-2)*2
        row=dict(epoch=i,env_steps=steps,updates=updates,scenario_id='train-day',
                 gross_energy_kwh=.1,movement_cost_kwh=.01,return_kwh=.09,
                 alpha=.9,episode_seconds=.1,actor_loss=.5,critic_loss=.5,alpha_loss=.5)
        if algorithm=='mbpo':
            row.update(model_fit_attempted=int(i>1),model_fit_completed=0,
                       model_skill_pass=0,synthetic_attempted=0,synthetic_accepted=0,
                       synthetic_rejected=0,synthetic_samples_used=0,
                       real_samples_used=0 if i==1 else 16,real_replay_size=steps,
                       model_replay_size=0, model_fits=0, synthetic_generated=0,
                       model_peak_sampling_pool_size=0, model_reuse_cap_per_episode=8.,
                       model_sample_draws_per_pool_item=0.)
        rows.append(row)
    return rows,sac,model,{'train_ids':['train-day']}


def test_stage6_audit_rejects_bad_optimizer_and_physics_history():
    rows,sac,model,protocol=history()
    assert audit_history(rows,'sac',sac,model,protocol,3,2)['updates']==8
    for key,value in [('updates',9),('return_kwh',.12),('scenario_id','test-day'),('actor_loss',float('nan'))]:
        corrupt=deepcopy(rows);corrupt[-1][key]=value
        with pytest.raises(ValueError):
            audit_history(corrupt,'sac',sac,model,protocol,3,2)


def test_stage6_audit_rejects_wrong_mixed_replay_budget_and_gate():
    rows,sac,model,protocol=history('mbpo')
    good=audit_history(rows,'mbpo',sac,model,protocol,3,2)
    assert good['real_samples_used']==32 and good['synthetic_samples_used']==0
    for key,value in [('real_samples_used',15),('synthetic_accepted',1),('model_fit_attempted',0),('real_replay_size',7)]:
        corrupt=deepcopy(rows);corrupt[-1][key]=value
        with pytest.raises(ValueError):
            audit_history(corrupt,'mbpo',sac,model,protocol,3,2)


@pytest.mark.parametrize('algorithm',['sac','mbpo'])
def test_stage6_pause_is_not_a_completed_or_shortened_experiment(monkeypatch,tmp_path,algorithm):
    if algorithm=='sac':
        from SAC_workspace.src.training import trainer as module
        cls=module.SACTrainer
    else:
        from MBPO_workspace.src import trainer as module
        cls=module.MBPOTrainer
    events=[]
    (tmp_path / "run_metadata.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module,'finish_run_metadata',lambda *a,**kw: events.append(('finish',kw['final_epoch'],kw['status'])))
    reference=SimpleNamespace(algo={'epochs':4,'checkpoint_interval':2,'batch_size':4},protocol={'evaluation_interval_episodes':2})
    owner=SimpleNamespace(cfg=reference if algorithm=='sac' else SimpleNamespace(sac=reference),
                          epoch=0,env_steps=0,outdir=tmp_path,
                          agent=SimpleNamespace(updates=0),
                          env=SimpleNamespace(close=lambda:None),eval_env=None)
    # Use the real trainer's methods alongside the numerical loop fixture.
    if algorithm == 'sac':
        trainer = cls.__new__(cls)
        trainer.__dict__.update(vars(owner))
        owner = trainer
    completed_evaluations=set()
    def evaluate(agent,*,epoch,env_steps,updates):
        completed_evaluations.add(epoch);events.append(('evaluate',epoch))
        return dict(mean_net_energy_kwh=.09,n_scenarios=1,evaluation_seconds=.1)
    owner.evaluator=SimpleNamespace(eval_dir=tmp_path/"periodic_evaluation",evaluate=evaluate,has_evaluation=lambda *,epoch,env_steps:epoch in completed_evaluations)
    def train_episode():
        owner.epoch+=1;owner.env_steps+=2;owner.agent.updates+=2
        events.append(('train',owner.epoch))
        return dict(epoch=owner.epoch,env_steps=owner.env_steps,scenario_id='train-day',return_kwh=.09,alpha=.9,model_fits=0,
                    synthetic_accepted=0,mean_model_batch=0.)
    owner.train_episode=train_episode
    owner.save=lambda: events.append(('save',owner.epoch))
    with pytest.raises(ValueError,match='Pause must'):
        cls.train(owner,epochs=4,pause_after=1)
    cls.train(owner,epochs=4,pause_after=2)
    assert owner.epoch==2 and events[-1]==('finish',2,'paused')
    assert completed_evaluations=={2}
    # Numerical loop fixture; full native model restoration is tested separately in Stage 5.
    cls.train(owner,epochs=4)
    assert owner.epoch==4 and events[-1]==('finish',4,'completed')
    assert completed_evaluations=={2,4}
    assert [e for e in events if e[0]=='evaluate']==[('evaluate',2),('evaluate',4)]
