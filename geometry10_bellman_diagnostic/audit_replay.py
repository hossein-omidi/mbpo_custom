#!/usr/bin/env python3
"""Read-only audit of a trusted local Geometry10 native SAC/MBPO checkpoint.
Run from the repo root. No optimizer, no physical rollout, no writes.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys
import pickle
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit_arrays(rb, rows, *, steps, horizon, tau_index, scale, capacity, start_steps, updates_per_step):
    """Audit chronological active storage, including partially evicted episodes."""
    require(steps > 0 and steps == len(rows)*horizon, 'Incomplete episode history')
    require(capacity > 0 and scale > 0 and np.isfinite(scale), 'Invalid replay settings')
    require(rb.buffer_size == capacity and rb.n_envs == 1 and not rb.optimize_memory_usage
            and rb.handle_timeout_termination, 'Native replay configuration mismatch')
    n = min(steps, capacity)
    require(rb.size() == n and rb.pos == steps % capacity and bool(rb.full) == (steps >= capacity), 'FIFO count/position/full mismatch')
    for i, row in enumerate(rows, 1):
        require(int(row['epoch']) == i and int(row['env_steps']) == i*horizon, 'Nonchronological episode history')
        require(int(row['updates']) == max(0, i*horizon-start_steps)*updates_per_step, 'Optimizer count differs from configured budget')
    g = np.arange(steps-n, steps, dtype=np.int64)
    slots = g % capacity
    s = np.asarray(rb.observations[slots, 0])
    sn = np.asarray(rb.next_observations[slots, 0])
    a = np.asarray(rb.actions[slots, 0])
    r = np.asarray(rb.rewards[slots, 0], dtype=np.float64)
    d = np.asarray(rb.dones[slots, 0])
    timeouts = np.asarray(rb.timeouts[slots, 0])
    require(s.shape == sn.shape == (n, 10) and a.shape == (n, 2), 'Geometry10 replay dimensions differ')
    require(all(np.isfinite(v).all() for v in (s,sn,a,r,d,timeouts)), 'Nonfinite real replay')
    require((np.abs(a)<=1).all(), 'Out-of-bound replay action')
    terminal = g % horizon == horizon-1
    np.testing.assert_array_equal(d, terminal.astype(d.dtype), err_msg='Incorrect physical terminal flags')
    require(not timeouts.any(), 'Unexpected timeout in finite-horizon episode')
    np.testing.assert_allclose(s[:,tau_index], 1-(g%horizon)/horizon, atol=1e-6, rtol=0, err_msg='Current observation clock')
    np.testing.assert_allclose(sn[:,tau_index], 1-((g%horizon)+1)/horizon, atol=1e-6, rtol=0, err_msg='Next observation clock')
    # Across terminal boundaries, continuity is intentionally NOT required.
    within = ~terminal[:-1]
    np.testing.assert_allclose(sn[:-1][within], s[1:][within], atol=1e-6, rtol=0, err_msg='Within-episode observation continuity')
    # The mask used by native ReplayBuffer._get_samples, not a new loss.
    effective_done = d*(1-timeouts)
    np.testing.assert_array_equal(effective_done, terminal.astype(d.dtype), err_msg='Effective Bellman terminal mask')
    ep = g//horizon
    dates = np.array([row['scenario_id'] for row in rows])[ep]
    if hasattr(rb, 'scenario_ids'):
        ids = rb.scenario_ids[slots]
        require(((ids>=0)&(ids<len(rb.scenario_names))).all(), 'Invalid replay scenario index')
        np.testing.assert_array_equal(np.array(rb.scenario_names)[ids], dates, err_msg='Model-side historical scenario IDs')
        mean = rb.interval_mean_power_norm[slots]
        require(np.isfinite(mean).all() and ((mean>=0)&(mean<=1)).all(), 'Invalid interval-power label')
    # Use vectorized aggregation, not O(episodes * buffer_size) masks.
    totals = np.bincount(ep, weights=r/scale, minlength=len(rows))
    counts = np.bincount(ep, minlength=len(rows))
    complete = np.flatnonzero(counts==horizon)
    np.testing.assert_allclose(totals[complete], [float(rows[i]['return_kwh']) for i in complete], atol=2e-6, rtol=1e-6, err_msg='Replay versus logged net energy')
    warm = Counter()
    for i, row in enumerate(rows):
        count = max(0, min(horizon, start_steps-i*horizon))
        if count:
            warm[row['scenario_id']] += count
    day_counts = Counter(dates.tolist())
    return dict(status='replay_integrity_pass', checkpoint_episode=len(rows), collected_transitions=steps,
                replay_capacity=capacity, retained_transitions=n, evicted_transitions=steps-n,
                complete_episode_rewards_checked=len(complete), terminal_rows_checked=int(terminal.sum()),
                within_episode_links_checked=int(within.sum()), historical_days_in_replay=len(day_counts),
                warmup_transitions_by_day=dict(warm),
                replay_by_day={day:dict(transitions=count, share=count/n) for day,count in day_counts.most_common()},
                optimizer_iterations=int(rows[-1]['updates']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--trusted-local-checkpoint', action='store_true', required=True,
                   help='Acknowledge pickle execution risk; use only your own checkpoint')
    args=p.parse_args()
    sys.path.insert(0,str(Path.cwd()))
    import torch
    from mbpo.geometry10 import TAU
    from mbpo.env.simulation_clock import CLOCK
    from SAC_workspace.src.training.experiment_protocol import canonical_json_sha256, audit_block_history
    root=args.run
    ck=torch.load(root/'latest.pt', map_location='cpu', weights_only=False)
    require(ck['schema']==2 and ck['algorithm'] in ('sac','mbpo'), 'Unsupported checkpoint')
    saved=json.loads((root/'config.json').read_text())
    cfg=saved.get('sac',saved)['algo']
    config_hash=hashlib.sha256(json.dumps(saved,sort_keys=True).encode()).hexdigest()
    require(ck.get('hash',ck.get('config_hash'))==config_hash, 'Saved configuration fingerprint mismatch')
    identity=(root/'training_identity.json').read_bytes()
    require(hashlib.sha256(identity).hexdigest()==ck['training_identity_sha256'], 'Training identity mismatch')
    protocol=json.loads((root/'scenario_split.json').read_text())
    body=dict(protocol); digest=body.pop('protocol_sha256')
    require(digest==canonical_json_sha256(body)==ck['scenario_protocol_sha256'], 'Frozen protocol mismatch')
    raw=(root/'episodes.csv').read_bytes()
    commit=ck['episode_commit']; size=int(commit['size']); prefix=raw[:size]
    require(size>0 and len(prefix)==size and prefix.endswith(b'\n') and hashlib.sha256(prefix).hexdigest()==commit['sha256'], 'Invalid committed history prefix')
    rows=list(csv.DictReader(prefix.decode('utf-8').splitlines()))
    require(len(rows)==ck['epoch'] and int(rows[-1]['updates'])==ck['agent']['updates'], 'Checkpoint history/update mismatch')
    eligible=set(protocol['train_ids'])
    require(not eligible & (set(protocol['validation_ids']) | set(protocol['test_ids'])), 'Overlapping historical partitions')
    require(all(row['scenario_id'] in eligible for row in rows), 'Nontraining historical date')
    if protocol.get('training_blocks') is not None:
        audit_block_history(protocol,int(ck['seed']),rows,CLOCK.horizon,expected_epochs=len(rows))
    key='sb3_replay' if ck['algorithm']=='mbpo' else 'replay'
    rb=pickle.loads(ck[key]['native_pickle'])
    require(ck[key]['count']==rb.size(), 'Checkpoint replay count mismatch')
    result=audit_arrays(rb,rows,steps=int(ck['env_steps']),horizon=CLOCK.horizon,tau_index=TAU,
                        scale=float(cfg['reward_scale']),capacity=int(cfg['replay_size']),
                        start_steps=int(cfg['start_steps']),updates_per_step=int(cfg['updates_per_step']))
    result.update(algorithm=ck['algorithm'],seed=ck['seed'],training_blocks=protocol.get('training_blocks'),
                  uncommitted_csv_tail_bytes=len(raw)-size, gamma=cfg['gamma'],
                  limitation='Verifies stored transitions and effective terminal masks, not learned Q accuracy or physical reset independence.')
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':
    main()
