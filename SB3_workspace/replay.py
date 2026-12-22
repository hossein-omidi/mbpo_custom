"""Native replay extensions for separate MBPO and paired SAC experiments."""
import numpy as np
import torch
from stable_baselines3.common.buffers import ReplayBuffer as NativeReplay
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from SAC_workspace.src.training.replay_buffer import ReplayBuffer as ModelStorage
from MBPO_workspace.src.replay import ScenarioReplayBuffer
from mbpo.geometry10 import TAU, POWER_NORM


def _bounded_model_batch(desired, pool_size, draws_used, updates_remaining, max_reuse):
    # Allocate the synthetic draw budget across the remaining episode updates.
    desired, pool_size, draws_used = int(desired), int(pool_size), int(draws_used)
    updates_remaining, max_reuse = int(updates_remaining), float(max_reuse)
    if (desired < 0 or pool_size < 0 or draws_used < 0 or updates_remaining < 1
            or not np.isfinite(max_reuse) or max_reuse <= 0):
        raise ValueError("Invalid synthetic replay budget")
    budget = max(0, int(np.floor(max_reuse * pool_size + 1e-9)) - draws_used)
    return min(desired, pool_size, budget // updates_remaining)


class ScenarioView(ScenarioReplayBuffer):
    """Zero-copy model-side view of native real storage; never samples SAC batches.

    Reuses the existing persistent scenario-role and rollout-origin methods.
    Raw rewards are exported only for the existing external model validator.
    """
    def __init__(self, parent):
        self._storage = parent
        self.capacity = parent.buffer_size
        self.state_dim = parent.observation_space.shape[0]
        self.states = parent.observations[:, 0, :]
        self.next_states = parent.next_observations[:, 0, :]
        self.actions = parent.actions[:, 0, :]
        self.dones = parent.dones
        self.generations = parent.real_generations
        self.interval_mean_power_norm = parent.interval_mean_power_norm
        self.scenario_ids = parent.scenario_ids
        self.scenario_names = parent.scenario_names
        self._scenario_index = parent._scenario_index
        self._validation_roles = parent._validation_roles
        self.validation_fraction = parent.validation_fraction
        self.validation_seed = parent.validation_seed
        self.rng = parent.origin_rng

    @property
    def rewards(self):
        return self._storage.rewards / self._storage.reward_scale

    def add(self, *args, **kwargs):
        raise RuntimeError('Only native SB3 collection may insert real transitions')

    def sample(self, *args, **kwargs):
        raise RuntimeError('Only native SB3 replay may supply SAC batches')

    def load_state_dict(self, *args, **kwargs):
        raise RuntimeError('Restore native replay, not an exported view')


class MixedReplay(NativeReplay):
    """Native real storage plus separate native-backed synthetic storage.

    Real rewards in SB3 storage are scaled exactly once by the training wrapper.
    Synthetic storage retains physical kWh; scaling occurs on native sample.
    """
    def __init__(self, *args, real_ratio, model_capacity, reward_scale, scenario_seed, model_seed, validation_fraction, max_model_reuse_per_episode=8.0, updates_per_episode=None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.n_envs != 1 or self.optimize_memory_usage or not self.handle_timeout_termination:
            raise ValueError('PV MBPO requires one env, separate next observations and timeout tracking')
        self.real_ratio = float(real_ratio)
        self.reward_scale = float(reward_scale)
        if not 0 < self.real_ratio < 1 or not self.reward_scale > 0:
            raise ValueError('Invalid MBPO sampling configuration')
        self.model_pool = ModelStorage(int(model_capacity), seed=int(model_seed))
        self.validation_fraction = float(validation_fraction)
        if not 0 < self.validation_fraction < .5:
            raise ValueError('Invalid model holdout fraction')
        self.validation_seed = int(scenario_seed)
        self.max_model_reuse_per_episode = float(max_model_reuse_per_episode)
        if not np.isfinite(self.max_model_reuse_per_episode) or self.max_model_reuse_per_episode <= 0:
            raise ValueError('Invalid maximum synthetic replay reuse')
        self.updates_per_episode = (None if updates_per_episode is None else int(updates_per_episode))
        if self.updates_per_episode is not None and self.updates_per_episode <= 0:
            raise ValueError('updates_per_episode must be positive')
        self.origin_rng = np.random.default_rng(scenario_seed)
        self.scenario_ids = np.full(self.buffer_size, -1, dtype=np.int32)
        self.real_generations = np.full(self.buffer_size, -1, dtype=np.int64)
        self.interval_mean_power_norm = np.full(self.buffer_size, np.nan, dtype=np.float64)
        self.scenario_names = []
        self._scenario_index = {}
        self._validation_roles = {}
        self.batch_counts = []
        self.sampling_pool_sizes = []

    def begin_episode(self, expected_updates):
        """Use the actual native update budget, including partial warm-up days."""
        updates = int(expected_updates)
        if updates < 0 or updates != expected_updates:
            raise ValueError('Invalid native episode update budget')
        self.updates_per_episode = updates
        self.batch_counts.clear()
        self.sampling_pool_sizes.clear()

    def __getstate__(self):
        # NumPy views in the existing ModelStorage object do not retain their
        # alias relationship with native arrays when pickled. Serialize the
        # model pool through its explicit state export, then reconstruct it.
        state = self.__dict__.copy()
        pool = state.pop('model_pool')
        state['_model_pool_state'] = pool.state_dict()
        return state

    def __setstate__(self, state):
        pool_state = state.pop('_model_pool_state')
        self.__dict__.update(state)
        if 'interval_mean_power_norm' not in state:
            raise ValueError('Endpoint replay cannot resume multirate training')
        self.model_pool = ModelStorage(pool_state['capacity'])
        self.model_pool.load_state_dict(pool_state)

    def real_view(self):
        return ScenarioView(self)

    def add(self, obs, next_obs, action, reward, done, infos):
        if len(infos) != 1 or not infos[0].get('scenario_id'):
            raise ValueError('Missing real transition scenario ID')
        sid = str(infos[0]['scenario_id'])
        if infos[0].get('TimeLimit.truncated', False):
            raise ValueError('PV day is a true termination, not a time-limit truncation')
        if bool(done[0]) != bool(np.isclose(next_obs[0, TAU], 0., atol=1e-7)) or obs[0, TAU] <= 0:
            raise ValueError('Native collector stored wrong terminal observation')
        raw = float(infos[0]['physical_reward_kwh'])
        from mbpo.env.simulation_clock import CLOCK
        mean = float(infos[0]['interval_mean_power_w']) / POWER_NORM
        gross = float(infos[0]['energy_kwh'])
        cost = float(infos[0]['movement_cost'])
        if not np.isfinite([mean,gross,cost]).all() or not 0 <= mean <= 1 or cost < 0 or not np.isclose(gross, mean*POWER_NORM*CLOCK.kwh_per_w, rtol=0, atol=1e-10) or not np.isclose(raw,gross-cost,rtol=0,atol=1e-9):
            raise ValueError('Real interval energy label or reward mismatch')
        if not np.isclose(float(reward[0]), self.reward_scale*raw, rtol=2e-6, atol=1e-7):
            raise ValueError('Real replay reward scale mismatch')
        if sid not in self._scenario_index:
            self._scenario_index[sid] = len(self.scenario_names)
            self.scenario_names.append(sid)
            ScenarioReplayBuffer._assign_role(self, sid)
        slot = self.pos
        super().add(obs, next_obs, action, reward, done, infos)
        self.scenario_ids[slot] = self._scenario_index[sid]
        self.interval_mean_power_norm[slot] = mean

    def sample(self, batch_size, env=None):
        if env is not None:
            raise ValueError('No VecNormalize: rewards and geometry already have defined units')
        if self.size() < batch_size:
            raise ValueError('Insufficient real experience for MBPO')
        desired = batch_size - max(1, int(batch_size*self.real_ratio))
        pool_size = len(self.model_pool)
        nmodel = min(desired, pool_size)
        if nmodel and self.updates_per_episode is not None:
            draws_used = sum(int(nm) for _, nm in self.batch_counts)
            updates_remaining = max(1, self.updates_per_episode-len(self.batch_counts))
            nmodel = _bounded_model_batch(
                desired, pool_size, draws_used, updates_remaining,
                self.max_model_reuse_per_episode)
        nreal = batch_size-nmodel
        real = super().sample(nreal, env=None)
        if not nmodel:
            self.batch_counts.append((nreal, 0))
            self.sampling_pool_sizes.append(pool_size)
            return real
        fake = self.model_pool._storage.sample(nmodel, env=None)
        if real.discounts is not None or fake.discounts is not None:
            raise ValueError('PV MBPO is one-step replay')
        order = torch.as_tensor(np.random.permutation(batch_size), device=self.device, dtype=torch.long)
        fields = []
        for name in ('observations', 'actions', 'next_observations', 'dones', 'rewards'):
            v = getattr(fake, name).to(self.device)
            if name == 'rewards':
                v = v*self.reward_scale
            fields.append(torch.cat((getattr(real, name), v), dim=0)[order])
        batch = ReplayBufferSamples(*fields)
        self.batch_counts.append((nreal, nmodel))
        self.sampling_pool_sizes.append(pool_size)
        return batch


class PairedReplay(NativeReplay):
    """One optional alternative per real slot. SB3 samples the real ring unchanged."""

    def __init__(self, *args, reward_scale, **kwargs):
        super().__init__(*args, **kwargs)
        if self.n_envs != 1 or self.optimize_memory_usage or len(self.obs_shape) != 2:
            raise ValueError("Paired replay requires one explicit temporal PV stream")
        self.reward_scale = float(reward_scale)
        self.paired = np.zeros(self.buffer_size, dtype=bool)
        self.alternative = np.zeros_like(self.actions[:, 0])
        self.frame = np.zeros_like(self.observations[:, 0, -1])
        self.other_reward = np.zeros_like(self.rewards[:, 0])
        streams = np.random.SeedSequence([torch.initial_seed(), 7919]).spawn(2)
        self.branch_rng, self.noise_rng = map(np.random.default_rng, streams)
        self.pending = None
        self.indices = None
        self.branches = self.pair_updates = 0

    def add(self, obs, next_obs, action, reward, done, infos):
        j = self.pos
        self.paired[j] = False
        if self.pending is not None:
            alt, frame, r, terminal, meta = self.pending
            real = infos[0]
            if (bool(done[0]) != terminal or real.get("TimeLimit.truncated", False)
                    or any(real.get(k) != v for k, v in meta.items())
                    or not np.array_equal(obs[0, 1:], next_obs[0, :-1])
                    or not np.isclose(reward[0], self.reward_scale * real["physical_reward_kwh"],
                                      rtol=2e-6, atol=1e-7)):
                raise RuntimeError("Paired weather, reward scale, history or horizon mismatch")
            self.alternative[j], self.frame[j] = alt, frame
            self.other_reward[j] = self.reward_scale * r
            self.paired[j] = True
            self.pending = None
            self.branches += 1
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
        if env is not None:
            raise ValueError("Paired targets require unnormalized replay")
        self.indices = batch_inds[self.paired[batch_inds]]
        return super()._get_samples(batch_inds, env)

    def check_pairs(self, steps, updates):
        """Check the side arrays and counters at a managed checkpoint boundary."""
        n = self.buffer_size
        # Before the first wrap, every branch must still have a live flag.
        # After wrap, at most one pair per overwritten slot can be missing.
        if (self.pending is not None or self.pos != steps % n or self.full != (steps >= n)
                or self.paired.shape != (n,) or self.paired.dtype != np.bool_
                or self.n_envs != 1 or self.action_dim != 2
                or not isinstance(self.branch_rng, np.random.Generator)
                or not isinstance(self.noise_rng, np.random.Generator)
                or self.branch_rng is self.noise_rng
                or self.alternative.shape != self.actions[:, 0].shape
                or self.frame.shape != self.observations[:, 0, -1].shape
                or self.other_reward.shape != (n,) or self.paired[self.size():].any()
                or not 0 <= self.branches - int(self.paired.sum()) <= max(0, steps - n)
                or self.timeouts[self.paired].any()
                or not 0 <= self.pair_updates <= updates
                or any(not np.isfinite(x[self.paired]).all()
                       for x in (self.alternative, self.frame, self.other_reward))
                or (np.abs(self.alternative[self.paired]) > 1).any()):
            raise ValueError("Invalid paired replay contents")

    def pair_batch(self):
        j, self.indices = self.indices, None
        if j is None:
            raise RuntimeError("Expected a fresh native replay sample")
        if not len(j):
            return None
        following = self.next_observations[j, 0]
        other = following.copy()
        other[:, -1] = self.frame[j]
        noise = self.noise_rng.standard_normal((len(j), self.action_dim), dtype=np.float32)
        return tuple(self.to_torch(x) for x in (
            self.observations[j, 0], self.actions[j, 0], self.alternative[j],
            np.concatenate((following, other)), self.rewards[j] - self.other_reward[j, None],
            self.dones[j], noise))
