"""Run from the repository root with pytest against SB3 2.7.1."""
import numpy as np
import torch
from SB3_workspace.tests.test_native_runtime import make
from SB3_workspace.policy import instrument_sac_training


def test_metrics_match_sb3_operands(monkeypatch):
    torch.manual_seed(17)
    np.random.seed(17)
    _, agent = make(start=2, batch=16)
    model = agent.model
    actor = model.actor
    log_prob = actor.action_log_prob
    mse = torch.nn.functional.mse_loss
    current, targets = [], []

    def observe_log_prob(obs):
        action, lp = log_prob(obs)
        if torch.is_grad_enabled():
            with torch.no_grad():
                _, log_std, _ = actor.get_action_dist_params(obs)
                current.append((-lp.mean().item(), log_std.exp().mean().item()))
        return action, lp

    def observe_loss(prediction, target, *args, **kwargs):
        targets.append(target.detach().mean().item())
        return mse(prediction, target, *args, **kwargs)

    monkeypatch.setattr(actor, 'action_log_prob', observe_log_prob)
    monkeypatch.setattr(torch.nn.functional, 'mse_loss', observe_loss)
    with instrument_sac_training(model):
        model.learn(total_timesteps=3, reset_num_timesteps=False)
    assert len(current) == 1 and len(targets) == 2
    actual = agent.logger.means()
    np.testing.assert_allclose(
        [actual['entropy'], actual['actor_std'], actual['target_mean']],
        [*current[0], targets[0]], rtol=1e-6, atol=1e-7)
