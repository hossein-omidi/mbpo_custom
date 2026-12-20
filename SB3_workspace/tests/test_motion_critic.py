"""Physical action equivalence, gradient and archive tests on real SB3 SAC."""

import numpy as np
import pytest
import torch
from mbpo.geometry10 import target_orientation_from_action
from SB3_workspace.tests.test_weather_gru import PhysicalSolar, PVEnv, MODE, make_agent
from SB3_workspace.policy import ExecutedMotionCritic


def agent_with_steps(db, da):
    physical = PhysicalSolar()
    physical.unwrapped.max_delta_tilt = db
    physical.unwrapped.max_delta_azimuth = da
    return make_agent(PVEnv(physical, observation_mode=MODE))


@pytest.mark.parametrize("db,da", [(5.0, 10.0), (3.0, 17.0)])
def test_matches_plant_and_latest_frame(db, da):
    model = agent_with_steps(db, da).model
    rng = np.random.default_rng(4)
    b = np.r_[0.0, 90.0, 1.0, 89.0, rng.uniform(0.0, 90.0, 4096)]
    az = np.r_[45.0, 315.0, 46.0, 314.0, rng.uniform(45.0, 315.0, 4096)]
    a = rng.uniform(-1.0, 1.0, size=(len(b), 2)).astype(np.float32)
    a[:4] = [[-1, -1], [1, 1], [-1, -1], [1, 1]]
    obs = torch.zeros(len(b), 8, 10)
    obs[:, -1, 3] = torch.tensor(b / 90.0)
    obs[:, -1, 4] = torch.tensor((az - 180.0) / 135.0)
    _, _, tb, ta = target_orientation_from_action(
        b, az, a, max_delta_tilt_deg=db, max_delta_azimuth_deg=da
    )
    for critic in (model.critic, model.critic_target):
        assert isinstance(critic, ExecutedMotionCritic)
        actual = critic.executed(obs, torch.tensor(a)).numpy()
        np.testing.assert_allclose(
            actual, np.column_stack((tb / db, ta / da)), rtol=0, atol=3e-6
        )


def test_stop_equivalence_after_training_and_reload():
    agent = agent_with_steps(5.0, 10.0)
    agent.model.learn(total_timesteps=6)
    archive = agent.state_dict()
    restored = agent_with_steps(5.0, 10.0)
    restored.load_state_dict(archive)
    assert restored.updates == agent.updates > 0
    for model in (agent.model, restored.model):
        obs = torch.zeros(3, 8, 10)
        obs[:, -1, 4] = (148.478 - 180.0) / 135.0
        a = torch.tensor([[-0.474745, -0.31203], [-1.0, -0.31203], [0.0, -0.31203]])
        for critic in (model.critic, model.critic_target):
            for q in (*critic(obs, a), critic.q1_forward(obs, a)):
                torch.testing.assert_close(q, q[:1].expand_as(q), atol=1e-6, rtol=0)
    with pytest.raises(ValueError, match="movement scales"):
        agent_with_steps(4.0, 10.0).load_state_dict(archive)


def test_clip_gradients_and_no_replay_mutation():
    critic = agent_with_steps(5.0, 10.0).model.critic
    obs = torch.zeros(2, 8, 10)
    obs[1, -1, 3] = 0.5
    obs[1, -1, 4] = 1.0
    a = torch.tensor([[-0.75, 0.3], [0.4, 0.9]], requires_grad=True)
    original = a.detach().clone()
    critic.executed(obs, a).sum().backward()
    torch.testing.assert_close(a.grad, torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
    torch.testing.assert_close(a, original)


@pytest.mark.parametrize("endpoint,cycle_count", [(10080, 4), (20160, 8), (251, 1)])
def test_evidence_schedule_uses_frozen_run(endpoint, cycle_count):
    import pandas as pd
    from pv20160 import cycle_statistics
    from SB3_workspace.tests.test_day_block_schedule_v2 import base, settings
    from SAC_workspace.src.training.experiment_protocol import configure_training_blocks

    split = configure_training_blocks(base(2520), settings(1, 0))
    split["evaluation_interval_episodes"] = 50
    meta = dict(
        seed=2, horizon=195, final_epoch=endpoint, evaluation_interval_episodes=50
    )
    epochs = np.array(sorted(set(range(50, endpoint + 1, 50)) | {endpoint}))
    data = pd.DataFrame(
        dict(
            epoch=epochs,
            env_steps=epochs * 195,
            seed=2,
            algorithm="sac",
            mean_net_energy_kwh=0.95,
        )
    )
    result = cycle_statistics(data, meta, split)
    assert len(result) == cycle_count and result["size"].sum() == len(epochs)
    for bad in (data.iloc[:-1], pd.concat([data, data.tail(1)])):
        with pytest.raises(ValueError, match="grid"):
            cycle_statistics(bad, meta, split)


def test_loader_only_preserves_both_critics():
    agent = agent_with_steps(5.0, 10.0)
    agent.model.learn(total_timesteps=6)
    saved = agent.state_dict()
    reader = make_agent()
    reader.load_state_dict(saved)
    assert reader.train_env is None
    for attr in ("critic", "critic_target"):
        before, after = getattr(agent.model, attr), getattr(reader.model, attr)
        assert isinstance(after, ExecutedMotionCritic)
        assert after.action_scales == before.action_scales
        for key, value in before.state_dict().items():
            torch.testing.assert_close(value, after.state_dict()[key], rtol=0, atol=0)
