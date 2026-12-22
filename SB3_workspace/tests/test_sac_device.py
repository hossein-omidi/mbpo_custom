"""Small real SAC update, checkpoint transfer and fail-closed checks."""
import pytest
import torch
from SB3_workspace.tests.test_weather_gru import make_agent, PhysicalSolar, PVEnv, MODE


def test_resume_only_requires_existing_plan(tmp_path):
    from PV_experiments.train import build_parser, _run_locked
    args = build_parser().parse_args(['--algorithm','sac','--name','missing','--resume-only'])
    with pytest.raises(FileNotFoundError, match='Resume-only'):
        _run_locked(args, tmp_path)
    assert not list(tmp_path.iterdir())


def test_no_fallback(monkeypatch):
    from SB3_workspace.policy import sac_device
    monkeypatch.setattr(torch.cuda,'is_available',lambda: False)
    with pytest.raises(RuntimeError, match='CUDA requested'):
        sac_device('cuda')
    assert sac_device('cpu').type == 'cpu'


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('architecture,variant', [(None, None), ('dueling', None), ('dueling', 'both')])
def test_sac_transfer_and_resume(device, architecture, variant):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires a CUDA GPU')
    def build(target):
        return make_agent(PVEnv(PhysicalSolar(), observation_mode=MODE), device=target,
                          critic_architecture=architecture, sac_variant=variant)
    agent = build('cpu')
    agent.model.learn(6)
    for _ in range(2):
        restored = build(device)
        restored.load_state_dict(agent.state_dict())
        restored.load_replay_state(agent.replay_state())
        model = restored.model
        for module in (model.actor, model.critic, model.critic_target):
            assert all(p.device.type == device for p in module.parameters())
        assert model.log_ent_coef.device.type == device
        assert model.replay_buffer.sample(2).observations.device.type == device
        assert model.num_timesteps == agent.model.num_timesteps
        assert model.replay_buffer.pos == agent.model.replay_buffer.pos
        for optimizer in (model.actor.optimizer, model.critic.optimizer, model.ent_coef_optimizer):
            assert optimizer.state
            for state in optimizer.state.values():
                for key in ('exp_avg','exp_avg_sq'):
                    assert state[key].device.type == device
        model.learn(3, reset_num_timesteps=False)
        assert restored.updates == agent.updates + 3
        assert torch.isfinite(model.log_ent_coef).all()
        agent = restored


def test_separate_certificates_and_strict_missing_run(tmp_path, monkeypatch):
    from PV_experiments import train
    from PV_experiments.core import config_path, convergence_path, base_path
    cfg = dict(name='child',device='cuda',algorithms=['sac'],seeds=[0])
    assert convergence_path(cfg,tmp_path) == base_path('child',tmp_path)/'multirate_convergence.json'
    assert convergence_path(dict(cfg,device='cpu'),tmp_path) == tmp_path/'multirate_convergence.json'
    path = config_path('child',tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text('{}')
    monkeypatch.setattr(train,'train_plan',lambda *a, **k:(cfg,[0]))
    args = train.build_parser().parse_args(['--algorithm','sac','--device','cuda','--name','child','--resume-only'])
    with pytest.raises(FileNotFoundError, match='existing checkpoint'):
        train._run_locked(args,tmp_path)
    assert not (path.parent/'runs').exists()
