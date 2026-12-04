# The block scheduler is an optional TRAIN collection protocol, not a new MDP.
BLOCK_SCHEDULE_MODE = 'focused_day_blocks_v2'


def validate_block_settings(settings):
    keys = {'focus_episodes', 'rehearsal_episodes', 'fixed_draw', 'fixed_initial_orientation'}
    if not isinstance(settings, dict) or not keys <= set(settings) or set(settings)-keys-{'focus_ids'}:
        raise ValueError(f'Training blocks require {sorted(keys)}; optional focus_ids')
    f, r, draw, pose = (settings[k] for k in ('focus_episodes', 'rehearsal_episodes', 'fixed_draw', 'fixed_initial_orientation'))
    if type(f) is not int or f < 1 or type(r) is not int or r < 0:
        raise ValueError('focus_episodes must be positive; rehearsal_episodes must be nonnegative')
    if draw is not None and (type(draw) is not int or draw < 0):
        raise ValueError('fixed_draw must be a nonnegative integer or None')
    if type(pose) is not bool:
        raise ValueError('fixed_initial_orientation must be boolean')
    chosen = settings.get('focus_ids')
    if chosen is not None:
        if (not isinstance(chosen, (list, tuple)) or len(chosen)<2
                or any(not isinstance(sid, str) or not sid for sid in chosen)
                or len(set(chosen))!=len(chosen)):
            raise ValueError('focus_ids must be None or at least two unique TRAIN scenario IDs')
        chosen = list(chosen)
    return dict(settings, focus_ids=chosen)


def configure_training_blocks(protocol, settings):
    if settings is None:
        return protocol
    spec = validate_block_settings(settings)
    ids = list(protocol['train_ids'])
    if len(set(ids)) != len(ids) or set(ids) & (set(protocol['validation_ids']) | set(protocol['test_ids'])):
        raise ValueError('Invalid or overlapping TRAIN IDs')
    if spec['focus_ids'] is not None and not set(spec['focus_ids']) <= set(ids):
        raise ValueError('focus_ids contain nontraining historical days')
    if len(ids) < 2 or spec['rehearsal_episodes'] > len(ids)-1:
        raise ValueError('Not enough independent TRAIN days for requested rehearsal block')
    weights = np.asarray(protocol['train_probabilities'], dtype=float)
    if weights.shape != (len(ids),) or not np.allclose(weights, 1./len(ids), rtol=0., atol=1e-12):
        raise ValueError('Block scheduling requires uniform original scenario weights; weighted IID remains available')
    body = dict(protocol)
    body['training_blocks'] = dict(mode=BLOCK_SCHEDULE_MODE, **spec)
    body.pop('protocol_sha256', None)
    body['protocol_sha256'] = canonical_json_sha256(body)
    return body


class DayBlockSchedule:
    """Pure episode-indexed day selection; no state from policy or evaluation.

    Focus days are a seeded permutation of eligible TRAIN days, repeated only
    after a full pass. Each block begins with unique randomly chosen rehearsal
    days excluding its focus day, then repeats the focus day. Only the cached
    plan is mutable; any index can be reconstructed without replaying RNG calls.
    """
    def __init__(self, protocol, seed):
        raw = dict(protocol['training_blocks'])
        if raw.pop('mode', None) != BLOCK_SCHEDULE_MODE:
            raise ValueError('Unknown training block mode')
        self.spec = validate_block_settings(raw)
        self.ids = tuple(protocol['train_ids'])
        self.seed = int(seed)
        self.split_seed = int(protocol['split_seed'])
        if self.seed < 0 or self.split_seed < 0 or len(self.ids) < 2 or len(set(self.ids)) != len(self.ids):
            raise ValueError('Invalid block scheduler seed or TRAIN IDs')
        if set(self.ids) & (set(protocol['validation_ids']) | set(protocol['test_ids'])):
            raise ValueError('Evaluation scenario leaked into block scheduler')
        self.anchor_ids = tuple(self.spec['focus_ids'] or self.ids)
        if not set(self.anchor_ids) <= set(self.ids):
            raise ValueError('Nontraining focus day')
        self._id_index = {sid: i for i, sid in enumerate(self.ids)}
        self.focus = self.spec['focus_episodes']
        self.rehearsal = self.spec['rehearsal_episodes']
        if self.rehearsal > len(self.ids)-1:
            raise ValueError('Insufficient distinct rehearsal days')
        weights = np.asarray(protocol['train_probabilities'], dtype=float)
        if weights.shape != (len(self.ids),) or not np.allclose(weights, 1./len(self.ids), rtol=0., atol=1e-12):
            raise ValueError('Nonuniform weights are incompatible with this block scheduler')
        self.width = self.focus + self.rehearsal
        # Independent streams for anchor order and each rehearsal set.
        self.order = None
        self._cycle = -1
        self._block = None
        self._rehearsal = ()

    def _raw_order(self, cycle):
        return np.random.default_rng(np.random.SeedSequence(
            [self.seed, self.split_seed, 0, cycle])).permutation(len(self.anchor_ids))

    def _anchor_order(self, cycle):
        if cycle != self._cycle:
            n = len(self.anchor_ids)
            # With exactly two days, alternating is the only order that
            # avoids merging blocks at every pass boundary. For n>=3 the
            # swap never changes the last entry, enabling random access.
            order = self._raw_order(0 if n <= 2 else cycle)
            if n >= 3 and cycle and order[0] == self._raw_order(cycle-1)[-1]:
                order[0], order[1] = order[1], order[0]
            self.order, self._cycle = order, cycle
        return self.order

    def at(self, completed_episodes):
        if type(completed_episodes) is not int or completed_episodes < 0:
            raise ValueError('Episode index must be a nonnegative integer')
        block, offset = divmod(completed_episodes, self.width)
        cycle, position = divmod(block, len(self.anchor_ids))
        anchor = self.anchor_ids[int(self._anchor_order(cycle)[position])]
        anchor_index = self._id_index[anchor]
        if offset < self.rehearsal:
            if self._block != block:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.split_seed, 1, block]))
                # Sample the indices of N-1 non-anchor days without replacement.
                selected = rng.choice(len(self.ids)-1, size=self.rehearsal, replace=False)
                self._rehearsal = tuple(self.ids[int(i)+(int(i)>=anchor_index)] for i in selected)
                self._block = block
            return self._rehearsal[offset], 'rehearsal', block, anchor
        return anchor, 'focus', block, anchor


def strict_block_max_days(schedule, replay_size, horizon, epochs=None):
    """Necessary upper bound at arbitrary replay offsets, not a gate guarantee."""
    if schedule.rehearsal != 0:
        raise ValueError('Strict-block bound requires zero rehearsal episodes')
    if type(replay_size) is not int or replay_size < 1 or type(horizon) is not int or horizon < 1:
        raise ValueError('Invalid replay capacity or horizon')
    length = horizon * schedule.focus
    bound = min(len(schedule.anchor_ids), 1 + (replay_size + length - 2)//length)
    if epochs is not None:
        if type(epochs) is not int or epochs < 1:
            raise ValueError('Invalid episode budget')
        bound = min(bound, (epochs + schedule.focus - 1)//schedule.focus)
    return bound


def required_model_days(model):
    """Necessary count; persistent role assignments can require many more."""
    m = int(model.min_holdout_scenarios)
    if model.require_model_skill:
        return m + 2*max(8, m)
    return 3*m if model.gjs_quantile is not None else 2*m


def audit_block_history(protocol, seed, rows, horizon, *, expected_epochs=None):
    """Check actual collected days and fixed draw consistency, not return values."""
    schedule = DayBlockSchedule(protocol, seed)
    fixed = {}
    count = 0
    for count, row in enumerate(rows, 1):
        sid = row['scenario_id']
        if (int(row['epoch']) != count or int(row['env_steps']) != count*horizon
                or sid != schedule.at(count-1)[0]):
            raise ValueError(f'Real collection differs from frozen block schedule at episode {count}')
        if schedule.spec['fixed_draw'] is not None:
            # Managed runs require enabled uncertainty. CSV stores exact decimal seeds.
            v = row['weather_realization_seed']
            if v is None or int(v)<0 or str(v)!=str(int(v)):
                raise ValueError('Missing or invalid fixed weather seed')
            if sid in fixed and fixed[sid] != int(v):
                raise ValueError('Fixed weather draw changed for a repeated historical day')
            fixed[sid] = int(v)
    if expected_epochs is not None and count != expected_epochs:
        raise ValueError('Incomplete block history')
    return fixed


