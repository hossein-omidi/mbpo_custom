#!/usr/bin/env python3
"""Apply the focused Geometry10 Multirate V1.1 corrections to an installed V1 tree.

This patch deliberately does not change the physical integration interval.
It requires a valid .geometry10_multirate_v1.json receipt and updates that
receipt after all source edits have passed their exact-anchor checks.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import tempfile
from pathlib import Path

BASE = "e0392b65540d6e500bf4dace2239e8913e3c52a3"
V1_RECEIPT = ".geometry10_multirate_v1.json"
V1_1_RECEIPT = ".geometry10_multirate_v1_1.json"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe(root: Path, rel: str) -> Path:
    p = root / rel
    if p.is_symlink() or not p.resolve().is_relative_to(root):
        raise ValueError(f"Unsafe path: {rel}")
    return p


class Patch:
    def __init__(self, root: Path):
        self.root = root
        self.original: dict[str, str] = {}
        self.changed: dict[str, str] = {}

    def read(self, rel: str) -> str:
        if rel not in self.original:
            self.original[rel] = safe(self.root, rel).read_text(encoding="utf-8")
        return self.changed.get(rel, self.original[rel])

    def write(self, rel: str, text: str) -> None:
        self.changed[rel] = text

    def create(self, rel: str, text: str) -> None:
        target=safe(self.root,rel)
        if target.exists():
            raise ValueError(f'{rel}: new test file already exists; inspect before patching')
        self.changed[rel]=text

    def replace(self, rel: str, old: str, new: str, count: int = 1) -> None:
        text = self.read(rel)
        n = text.count(old)
        if n != count:
            raise ValueError(f"{rel}: expected {count} exact anchor(s), found {n}: {old[:100]!r}")
        self.write(rel, text.replace(old, new))

    def replace_between(self, rel: str, start: str, end: str, new: str) -> None:
        text = self.read(rel)
        if text.count(start) != 1 or text.count(end) != 1:
            raise ValueError(f"{rel}: expected unique block boundaries {start!r} / {end!r}")
        i = text.index(start)
        j = text.index(end, i + len(start))
        if j <= i:
            raise ValueError(f"{rel}: reversed block boundaries")
        self.write(rel, text[:i] + new + text[j:])


def apply_edits(p: Patch) -> None:
    # 1. Correct the test fixture; the production elite-count invariant is right.
    for rel in (
        "SB3_workspace/tests/test_multirate_physics.py",
        "geometry10_multirate_v1/payload/SB3_workspace/tests/test_multirate_physics.py",
    ):
        p.replace(rel,
            "DynamicsEnsemble(num_models=2,num_elites=1,hidden_dim=8,seed=8,device='cpu')",
            "DynamicsEnsemble(num_models=3,num_elites=2,hidden_dim=8,seed=8,device='cpu')")

    # 1b. Bring retained unit tests onto the active Geometry10/native-SB3 contract.
    rel = "SAC_workspace/tests/test_sac_math.py"
    p.replace(rel, "torch.randn(32, 6)", "torch.randn(32, 10)")
    p.replace(rel, "torch.randn(64,6)", "torch.randn(64,10)")
    p.replace(rel,
        "from SAC_workspace.src.training.replay_buffer import ReplayBuffer\n\nclass SACMathTests(unittest.TestCase):",
        "from SAC_workspace.src.training.replay_buffer import ReplayBuffer\n\ndef valid_state(tau):\n    return np.asarray([.1,.2,.05,.3,0.,1.,.5,0.,1.,tau],dtype=np.float32)\n\nclass SACMathTests(unittest.TestCase):")
    p.replace_between(rel,
        "    def test_terminal_mask_and_exact_reward_scaling(self):",
        "    def test_entropy_temperature_respects_reference_minimum(self):",
        "")
    p.replace_between(rel,
        "    def test_entropy_temperature_respects_reference_minimum(self):",
        "    def test_ring_buffer_restores_identical_sampling_state(self):",
        """    def test_native_policy_rejects_legacy_min_alpha(self):
        with self.assertRaisesRegex(ValueError, 'no minimum-alpha projection'):
            SACAgent(min_alpha=0.001)

""")
    p.replace_between(rel,
        "    def test_ring_buffer_restores_identical_sampling_state(self):",
        "    def test_buffer_requires_collected_size(self):",
        """    def test_ring_buffer_restores_identical_sampling_state(self):
        a = ReplayBuffer(5, seed=88)
        for i in range(9):
            s = valid_state((117-(i+1))/117.)
            done = bool(i % 4 == 0)
            sn = s.copy()
            sn[-1] = 0. if done else max(float(s[-1])-1./117.,1./117.)
            a.add(s, np.zeros(2,dtype=np.float32), i/2000., sn, done)
        b = ReplayBuffer(5, seed=999)
        b.load_state_dict(a.state_dict())
        self.assertEqual((a.count,a.head),(b.count,b.head))
        for key in ('states','actions','rewards','next_states','dones'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        for i in range(4):
            x,y=a.sample(3),b.sample(3)
            for key in x:
                np.testing.assert_array_equal(x[key],y[key])

""")

    rel = "geometry10_tests/test_target_action_integration.py"
    p.replace_between(rel,
        "def test_old_agent_and_replay_are_rejected():",
        "\n\ndef test_mc_periodic_and_recorder_share_baselines():",
        """def test_replay_rejects_checkpoint_without_action_semantics():
    from SAC_workspace.src.training.replay_buffer import ReplayBuffer
    component=ReplayBuffer(8)
    saved=component.state_dict()
    component.load_state_dict(saved)
    del saved['action_semantics']
    with pytest.raises(ValueError):
        component.load_state_dict(saved)
""")

    rel = "MBPO_workspace/tests/test_replay_isolation_and_mixing.py"
    p.replace(rel,
        "from SAC_workspace.src.training.replay_buffer import ReplayBuffer\n\n\nclass ModelReplayIsolation(unittest.TestCase):",
        "from SAC_workspace.src.training.replay_buffer import ReplayBuffer\n\n\ndef valid_state(dni,tau):\n    return np.asarray([dni,.4,.4,.5,0.,1.,.5,0.,1.,tau],dtype=np.float32)\n\n\nclass ModelReplayIsolation(unittest.TestCase):")
    p.replace_between(rel,
        "    def test_holdout_days_are_not_synthetic_start_states(self):",
        "    def test_partial_synthetic_batch_is_used_without_changing_size(self):",
        """    def test_holdout_days_are_not_synthetic_start_states(self):
        pool=ScenarioReplayBuffer(capacity=512,seed=5,validation_fraction=.2)
        for d in range(12):
            for t in range(12):
                state=valid_state(d/20.,1.-(t+1)/24.)
                next_state=state.copy();next_state[-1]-=1./24.
                pool.add(state,np.zeros(2,dtype=np.float32),0.0,next_state,False,f'2024-01-{d+1:02d}')
        train,hold=pool.scenario_split(.2,seed=17)
        heldout={int(round(float(v)*20)) for v in pool.states[hold,0]}
        start=pool.rollout_states(100,seed=18)
        assert len(start)==100
        sampled={int(round(float(v)*20)) for v in start[:,0]}
        self.assertFalse(heldout.intersection(sampled))
        self.assertGreater(pool.active_train_scenario_count,0)
        self.assertGreater(pool.active_holdout_scenario_count,0)
        restored=ScenarioReplayBuffer(capacity=512,seed=5,validation_fraction=.2)
        restored.load_state_dict(pool.state_dict())
        np.testing.assert_array_equal(restored.rollout_states(30,seed=11),pool.rollout_states(30,seed=11))

""")
    p.replace_between(rel,
        "    def test_partial_synthetic_batch_is_used_without_changing_size(self):",
        "\n\nif __name__=='__main__':unittest.main()",
        """    def test_partial_synthetic_batch_is_used_without_changing_size(self):
        real=ReplayBuffer(capacity=128,seed=1)
        model=ReplayBuffer(capacity=16,seed=2)
        for t in range(64):
            state=valid_state(t/100.,.5); next_state=state.copy();next_state[-1]=.49
            real.add(state,np.zeros(2,dtype=np.float32),0.0,next_state,False)
        for t in range(5):
            state=valid_state(.25,.5); next_state=state.copy();next_state[-1]=.49
            model.add(state,np.zeros(2,dtype=np.float32),0.0,next_state,False)
        batch,n_real,n_model=mix_batches(real,model,32,.75,np.random.default_rng(5))
        self.assertEqual((n_real,n_model),(27,5))
        self.assertEqual(batch['states'].shape,(32,10))
""")

    # 2. Make the physical verifier independent of the caller's working directory.
    rel = "PostProcessing_MC_patch/tools/verify_mc_environment.py"
    p.replace(rel,
        "from __future__ import annotations\nfrom mbpo.geometry10 import MODE, STATE_DIM\nimport argparse,hashlib,json\nfrom pathlib import Path\n",
        "from __future__ import annotations\nimport argparse,hashlib,json,sys\nfrom pathlib import Path\n\nREPO_ROOT=Path(__file__).resolve().parents[2]\nif str(REPO_ROOT) not in sys.path:\n    sys.path.insert(0,str(REPO_ROOT))\n\nfrom mbpo.geometry10 import MODE, STATE_DIM\n")

    # 3. Correct the representation commands and distinguish one-seed diagnostics
    #    from multi-seed sample-complexity comparisons.
    rel = "geometry10_multirate_v1/README.md"
    p.replace(rel,
        'python -m PV_experiments.represent --name "$NAME" --kind collect --stage validation --scope representative --tag multirate\n'
        'python -m PV_experiments.represent --name "$NAME" --kind all --stage validation --with-trajectories --scope representative --trajectory-tag multirate --tag multirate',
        '# One-seed pilot: collection uses --trajectory-tag (not --tag).\n'
        '# Do not call --kind all with one seed: it includes paired learning/sample-complexity analysis.\n'
        'python -m PV_experiments.represent --name "$NAME" --kind collect --stage validation --scope representative --trajectory-tag multirate --tag pilot\n'
        'python -m PV_experiments.represent --name "$NAME" --kind trajectories --stage validation --scope representative --trajectory-tag multirate --tag pilot\n'
        'python -m PV_experiments.represent --name "$NAME" --kind training --stage validation --tag pilot\n'
        'python -m PV_experiments.represent --name "$NAME" --kind evaluation --stage validation --tag pilot\n'
        'python -m PV_experiments.represent --name "$NAME" --kind model --stage validation --tag pilot\n'
        '# After a matched multi-seed run (at least two paired seeds), the complete suite is valid:\n'
        'python -m PV_experiments.represent --name "$NAME" --kind all --stage validation --with-trajectories --scope representative --trajectory-tag multirate --tag final')

    # 4. Dry-run must check the same frozen source/data identity as a real run.
    rel = "PV_experiments/core.py"
    p.replace(rel,
        "        if not dry_run and (cfg.get('training_runtime')!=runtime_identity(root) or cfg.get('dataset_identity')!=dataset_identity(root)):\n"
        "            raise ValueError('Experiment source/dataset changed or predates audit patch; use a new experiment name')",
        "        if cfg.get('training_runtime') is None or cfg.get('dataset_identity') is None:\n"
        "            raise ValueError('Existing experiment predates source/data provenance; use a new experiment name')\n"
        "        if cfg.get('training_runtime')!=runtime_identity(root) or cfg.get('dataset_identity')!=dataset_identity(root):\n"
        "            raise ValueError('Experiment source/dataset changed; use a new experiment name')")

    # 5. Add compact, day-balanced stochastic validation primitives.
    rel = "MBPO_workspace/src/ensemble_tools.py"
    p.replace(rel,
        '"""Mean pairwise geometric Jensen-Shannon divergence of diagonal Gaussians.\n'
        '    Inputs E x B x D in a common coordinate system. Standard deviations > 0.\n'
        '    For equal covariance, divergence = 1/8 Mahalanobis distance squared.\n'
        '    """',
        '"""Mean pairwise Bhattacharyya distance for diagonal Gaussian members.\n'
        '    Inputs E x B x D share a coordinate system; standard deviations are positive.\n'
        '    This is the geometric-mean/Bhattacharyya form, not ordinary mixture-JSD.\n'
        '    """')
    # Insert helpers immediately before calibration_indices.
    p.replace(rel,
        "def calibration_indices(replay, fraction):",
        '''def day_balanced_indices(replay, indices, max_per_day=32):
    """Select at most max_per_day chronologically spread rows from each day."""
    idx=np.asarray(indices,dtype=np.int64)
    if idx.ndim!=1 or not len(idx) or int(max_per_day)<1:
        raise ValueError('Invalid day-balanced validation indices')
    ids=np.asarray(replay.scenario_ids[idx])
    selected=[]
    for sid in np.unique(ids):
        rows=np.sort(idx[ids==sid])
        if len(rows)>int(max_per_day):
            rows=rows[np.linspace(0,len(rows)-1,num=int(max_per_day),dtype=int)]
        selected.append(rows)
    return np.concatenate(selected).astype(np.int64,copy=False)


def stochastic_reward_metrics(states,true_interval,scenario_ids,sampled_interval,accepted,*,power_norm,kwh_per_w):
    """Day-equal-weighted stochastic reward-equivalent error on raw supported draws.

    The actuator cost is deterministic and reconstructed identically in real and
    synthetic transitions. It therefore cancels in prediction error; gross-energy
    error is exactly the corresponding net-reward error.
    """
    s=np.asarray(states,float); y=np.asarray(true_interval,float); ids=np.asarray(scenario_ids)
    pred=np.asarray(sampled_interval,float); mask=np.asarray(accepted,bool)
    if s.ndim!=2 or s.shape[1]<3 or y.shape!=(len(s),) or ids.shape!=(len(s),):
        raise ValueError('Invalid stochastic reward validation inputs')
    if pred.ndim!=2 or pred.shape[1]!=len(s) or mask.shape!=pred.shape or not np.isfinite(y).all():
        raise ValueError('Invalid stochastic draw/support arrays')
    factor=float(power_norm)*float(kwh_per_w)
    if not np.isfinite(factor) or factor<=0:
        raise ValueError('Invalid reward energy conversion')
    model_mse=[]; persist_mse=[]; interval_mse=[]; accepted_per_day=[]
    for sid in np.unique(ids):
        cols=(ids==sid); local=mask[:,cols]
        accepted_count=int(local.sum()); accepted_per_day.append(accepted_count)
        if accepted_count < 8:
            continue
        truth=np.broadcast_to(y[cols],pred[:,cols].shape)
        persistence=np.broadcast_to(s[cols,2],pred[:,cols].shape)
        model_error=(pred[:,cols]-truth)[local]
        persistence_error=(persistence-truth)[local]
        model_mse.append(float(np.mean((model_error*factor)**2)))
        persist_mse.append(float(np.mean((persistence_error*factor)**2)))
        interval_mse.append(float(np.mean(model_error**2)))
    if model_mse:
        model_rmse=float(np.sqrt(np.mean(model_mse)))
        persist_rmse=float(np.sqrt(np.mean(persist_mse)))
        interval_rmse=float(np.sqrt(np.mean(interval_mse)))
        skill=(persist_rmse-model_rmse)/max(persist_rmse,1e-12)
    else:
        model_rmse=persist_rmse=interval_rmse=skill=float('nan')
    return {
        'model_holdout_stochastic_acceptance':float(mask.mean()),
        'model_holdout_accepted_interval_rmse_norm':interval_rmse,
        'model_holdout_stochastic_reward_rmse_kwh':model_rmse,
        'model_holdout_persistence_reward_rmse_kwh':persist_rmse,
        'model_holdout_stochastic_reward_skill_vs_persistence':float(skill),
        'model_holdout_stochastic_draws':int(pred.shape[0]),
        'model_holdout_stochastic_rows':int(len(s)),
        'model_holdout_accepted_draws':int(mask.sum()),
        'model_holdout_accepted_days':int(len(model_mse)),
        'model_holdout_min_accepted_draws_per_day':int(min(accepted_per_day)) if accepted_per_day else 0,
    }


def calibration_indices(replay, fraction):''')

    # 6. GJS calibration must have enough independent days on BOTH sides.
    p.replace_between(rel,
        "def calibration_ready(replay, fraction):",
        "\n\nclass SelectionReplay:",
        '''def calibration_counts(replay, fraction):
    try:
        _,sel,cal=calibration_indices(replay,fraction)
    except ValueError:
        return dict(gjs_selection_days=0,gjs_selection_rows=0,
                    gjs_calibration_days=0,gjs_calibration_rows=0)
    return dict(
        gjs_selection_days=int(len(np.unique(replay.scenario_ids[sel]))) if len(sel) else 0,
        gjs_selection_rows=int(len(sel)),
        gjs_calibration_days=int(len(np.unique(replay.scenario_ids[cal]))) if len(cal) else 0,
        gjs_calibration_rows=int(len(cal)),
    )


def calibration_ready(replay, fraction, min_days=8):
    counts=calibration_counts(replay,fraction)
    return (counts['gjs_selection_days']>=int(min_days)
            and counts['gjs_calibration_days']>=int(min_days)
            and counts['gjs_selection_rows']>=16
            and counts['gjs_calibration_rows']>=16)
''')

    p.replace(rel,
        "def weighted_day_quantile(scores,ids,q):\n    scores=np.asarray(scores,float); ids=np.asarray(ids)",
        "def weighted_day_quantile(scores,ids,q):\n    \"\"\"Equal-day-weighted empirical quantile; descriptive, not conformal.\"\"\"\n    scores=np.asarray(scores,float); ids=np.asarray(ids)")

    p.replace_between(rel,
        "def fit_with_calibration(owner,replay,**kwargs):",
        "\n\ndef apply_gjs_gate(owner,states,actions,result):",
        '''def fit_with_calibration(owner,replay,**kwargs):
    q=getattr(owner,'gjs_quantile',None)
    owner.gjs_threshold=None
    min_days=int(getattr(owner,'gjs_min_days',8))
    if q is None:
        stats=owner._fit_base(replay,**kwargs)
        stats.update(gjs_selection_days=0,gjs_selection_rows=0,
                     gjs_calibration_days=0,gjs_calibration_rows=0,
                     gjs_min_required_days=0)
        owner.last_metrics.update(stats)
        return stats
    frac=kwargs.get('holdout_fraction',.2)
    counts=calibration_counts(replay,frac)
    if not calibration_ready(replay,frac,min_days=min_days):
        raise ValueError('Insufficient independent GJS days: '
            f"selection={counts['gjs_selection_days']}, calibration={counts['gjs_calibration_days']}, required_each={min_days}")
    train,sel,cal=calibration_indices(replay,frac)
    stats=owner._fit_base(SelectionReplay(replay,train,sel),**kwargs)
    # Calibration uses only whole days disjoint from model selection; it is not
    # an untouched test and does not guarantee coverage under policy-action shift.
    scores,pred=score_and_mean(owner,replay.states[cal],replay.actions[cal])
    ids=replay.scenario_ids[cal]
    owner.gjs_threshold=weighted_day_quantile(scores,ids,q)
    accepted=scores<=owner.gjs_threshold
    error=pred[:,2]-replay.next_states[cal,2]
    interval_error=pred[:,3]-replay.interval_mean_power_norm[cal]
    all_holdout=np.concatenate((sel,cal))
    stats.update(
        model_selection_rows=int(len(sel)),
        model_selection_scenarios=int(len(np.unique(replay.scenario_ids[sel]))),
        model_holdout_rows=int(len(all_holdout)),
        model_holdout_scenarios=int(len(np.unique(replay.scenario_ids[all_holdout]))),
        **counts,
        gjs_min_required_days=min_days,
        gjs_threshold=owner.gjs_threshold,
        gjs_calibration_acceptance=float(accepted.mean()),
        gjs_calibration_power_rmse=float(np.sqrt(np.mean(error**2))),
        gjs_calibration_accepted_power_rmse=float(np.sqrt(np.mean(error[accepted]**2))),
        gjs_calibration_interval_rmse=float(np.sqrt(np.mean(interval_error**2))),
        gjs_calibration_accepted_interval_rmse=float(np.sqrt(np.mean(interval_error[accepted]**2))),
    )
    owner.last_metrics.update(stats)
    return stats
''')

    # 7. Ensemble validation uses four stochastic draws on a day-balanced subset.
    rel = "MBPO_workspace/src/dynamics.py"
    p.replace(rel,
        "from MBPO_workspace.src.ensemble_tools import mlp, gaussian_nll as standard_gaussian_nll, fit_group, fit_with_calibration, apply_gjs_gate",
        "from MBPO_workspace.src.ensemble_tools import (mlp, gaussian_nll as standard_gaussian_nll, fit_group, fit_with_calibration, apply_gjs_gate, day_balanced_indices, stochastic_reward_metrics)")
    p.replace(rel,
        "        self.last_metrics = {}\n",
        "        self.last_metrics = {}\n        self.gjs_min_days = 8\n")
    p.replace(rel,
        "            'model_holdout_scenarios': int(len(np.unique(replay.scenario_ids[holdout]))),",
        "            'model_holdout_scenarios': int(len(np.unique(replay.scenario_ids[holdout]))),\n"
        "            'model_selection_scenarios': int(len(np.unique(replay.scenario_ids[holdout]))),\n"
        "            'model_selection_rows': int(len(holdout)),")
    p.replace_between(rel,
        "        # Assess the raw stochastic distribution on reserved selection days.",
        "        return dict(self.last_metrics)",
        '''        # Evaluate the exact stochastic distribution used by MBPO. A single
        # draw over all rows is too noisy; use four draws on <=32 chronological
        # rows per independent selection day. This is a model-selection gate,
        # not an independent generalization estimate.
        stoch_idx=day_balanced_indices(replay,holdout,max_per_day=32)
        stoch_states=np.asarray(replay.states[stoch_idx],np.float32)
        stoch_actions=np.asarray(replay.actions[stoch_idx],np.float32)
        sampled=[]; support=[]
        for draw_id in range(4):
            outcome,_=self.predict_outcome(stoch_states,stoch_actions,stochastic=True,
                rng=np.random.default_rng(12801+self.fit_count*100+draw_id),
                record=False,clip_to_bounds=False)
            raw=np.column_stack((stoch_states[:,:3]+outcome[:,:3],outcome[:,3]))
            sampled.append(outcome[:,3])
            support.append(np.isfinite(raw).all(1)&((raw>=0.)&(raw<=1.)).all(1))
        self.last_metrics.update(stochastic_reward_metrics(
            stoch_states,
            np.asarray(replay.interval_mean_power_norm[stoch_idx],float),
            np.asarray(replay.scenario_ids[stoch_idx]),
            np.stack(sampled),np.stack(support),
            power_norm=POWER_NORM,kwh_per_w=CLOCK.kwh_per_w))
''')

    # Persist the independent-day requirement with the model checkpoint.
    p.replace(rel,
        "        data['gjs_quantile'] = getattr(self, 'gjs_quantile', None)\n        data['gjs_threshold'] = getattr(self, 'gjs_threshold', None)",
        "        data['gjs_quantile'] = getattr(self, 'gjs_quantile', None)\n        data['gjs_threshold'] = getattr(self, 'gjs_threshold', None)\n        data['gjs_min_days'] = int(getattr(self,'gjs_min_days',8))")
    p.replace(rel,
        "        self._load_state_dict_base(data)\n        self.gjs_quantile = data.get('gjs_quantile')",
        "        saved_min_days=int(data.get('gjs_min_days',8))\n        if int(getattr(self,'gjs_min_days',8))!=saved_min_days:\n            raise ValueError('GJS independent-day minimum changed')\n        self._load_state_dict_base(data)\n        self.gjs_min_days=saved_min_days\n        self.gjs_quantile = data.get('gjs_quantile')")

    # 8. Keep the GJS minimum aligned with the configured whole-day holdout floor.
    rel = "MBPO_workspace/src/config.py"
    p.replace(rel,
        "        if self.gjs_quantile is not None and not 0 < self.gjs_quantile < 1:\n            raise ValueError(\"Invalid GJS calibration quantile\")",
        "        if self.gjs_quantile is not None and not 0 < self.gjs_quantile < 1:\n            raise ValueError(\"Invalid GJS calibration quantile\")\n"
        "        if self.gjs_quantile is not None and self.min_holdout_scenarios < 8:\n"
        "            raise ValueError('GJS requires at least eight independent days in each split')")

    rel = "MBPO_workspace/src/trainer.py"
    p.replace(rel,
        "from MBPO_workspace.src.ensemble_tools import calibration_ready",
        "from MBPO_workspace.src.ensemble_tools import calibration_ready, calibration_counts")
    p.replace(rel,
        "            self.dynamics.gjs_quantile = m.gjs_quantile\n",
        "            self.dynamics.gjs_quantile = m.gjs_quantile\n            self.dynamics.gjs_min_days = int(m.min_holdout_scenarios)\n")
    p.replace_between(rel,
        "        holdout_scenarios = int(self.real_pool.active_holdout_scenario_count)",
        "        fit_started = time.perf_counter()",
        '''        holdout_scenarios = int(self.real_pool.active_holdout_scenario_count)
        train_scenarios = int(self.real_pool.active_train_scenario_count)
        gjs_counts = dict(gjs_selection_days=0,gjs_selection_rows=0,
                          gjs_calibration_days=0,gjs_calibration_rows=0)
        gjs_ready=True
        if m.gjs_quantile is not None:
            gjs_counts=calibration_counts(self.real_pool,m.model_holdout_fraction)
            gjs_ready=calibration_ready(self.real_pool,m.model_holdout_fraction,
                                        min_days=m.min_holdout_scenarios)
        if (holdout_scenarios < m.min_holdout_scenarios
                or train_scenarios < m.min_holdout_scenarios or not gjs_ready):
            self.model_pool = ReplayBuffer(capacity=self.model_pool.capacity,
                                           seed=self.seed + 2 + self.dynamics.fit_count)
            self.latest_model_metrics = {
                'model_skipped': (
                    f'Insufficient independent-day split: train={train_scenarios}, '
                    f'holdout={holdout_scenarios}, GJS selection={gjs_counts["gjs_selection_days"]}, '
                    f'calibration={gjs_counts["gjs_calibration_days"]}, '
                    f'required_each={m.min_holdout_scenarios if m.gjs_quantile is not None else 0}'),
                'model_train_scenarios': train_scenarios,
                'model_holdout_scenarios': holdout_scenarios,
                **gjs_counts,
                'gjs_min_required_days': int(m.min_holdout_scenarios) if m.gjs_quantile is not None else 0,
                'model_fit_seconds': 0.0, 'model_rollout_seconds': 0.0,
                'model_attempted': 0, 'model_accepted': 0, 'model_rejected': 0,
            }
            return 0, 0, float('nan')

''')
    p.replace(rel,
        "                or stats['model_holdout_stochastic_acceptance'] <= 0\n                or stats['model_skill_all_channels_vs_persistence'] <= 0):",
        "                or stats['model_holdout_stochastic_acceptance'] <= 0\n"
        "                or stats['model_skill_all_channels_vs_persistence'] <= 0\n"
        "                or not np.isfinite(stats.get('model_holdout_stochastic_reward_skill_vs_persistence',np.nan))\n"
        "                or stats['model_holdout_stochastic_reward_skill_vs_persistence'] <= 0\n"
        "                or int(stats.get('model_holdout_accepted_days',0)) < int(stats.get('model_selection_scenarios',0))\n"
        "                or int(stats.get('model_holdout_min_accepted_draws_per_day',0)) < 8):")
    p.replace(rel,
        "'model_skipped': 'Held-out prediction did not beat persistence',",
        "'model_skipped': 'Model-selection gate failed: deterministic skill, accepted stochastic reward skill, or per-day support failed',")

    # 9. Include every new model-selection and calibration diagnostic in episodes.csv.
    rel = "SB3_workspace/workflow.py"
    old = "MODEL_METRICS = ('model_val_nll','model_val_dni_rmse_norm','model_val_dhi_rmse_norm','model_val_power_rmse_norm','model_val_interval_mean_power_rmse_norm','model_persistence_interval_mean_power_rmse_norm','model_skill_interval_mean_power_vs_persistence','model_holdout_stochastic_acceptance','model_holdout_accepted_interval_rmse_norm','model_mean_epistemic_std_norm','model_persistence_power_rmse_norm','model_skill_power_vs_persistence','model_skill_all_channels_vs_persistence','model_holdout_scenarios','model_train_scenarios','gjs_threshold','gjs_calibration_days','gjs_calibration_rows','gjs_calibration_acceptance','gjs_calibration_power_rmse','gjs_calibration_accepted_power_rmse','gjs_calibration_interval_rmse','gjs_calibration_accepted_interval_rmse','gjs_rejected','model_expired_transitions')"
    new = "MODEL_METRICS = ('model_val_nll','model_val_dni_rmse_norm','model_val_dhi_rmse_norm','model_val_power_rmse_norm','model_val_interval_mean_power_rmse_norm','model_persistence_interval_mean_power_rmse_norm','model_skill_interval_mean_power_vs_persistence','model_holdout_stochastic_acceptance','model_holdout_accepted_interval_rmse_norm','model_holdout_stochastic_reward_rmse_kwh','model_holdout_persistence_reward_rmse_kwh','model_holdout_stochastic_reward_skill_vs_persistence','model_holdout_stochastic_draws','model_holdout_stochastic_rows','model_holdout_accepted_draws','model_holdout_accepted_days','model_holdout_min_accepted_draws_per_day','model_selection_rows','model_selection_scenarios','model_holdout_rows','model_mean_epistemic_std_norm','model_persistence_power_rmse_norm','model_skill_power_vs_persistence','model_skill_all_channels_vs_persistence','model_holdout_scenarios','model_train_scenarios','gjs_threshold','gjs_selection_days','gjs_selection_rows','gjs_calibration_days','gjs_calibration_rows','gjs_min_required_days','gjs_calibration_acceptance','gjs_calibration_power_rmse','gjs_calibration_accepted_power_rmse','gjs_calibration_interval_rmse','gjs_calibration_accepted_interval_rmse','gjs_rejected','model_expired_transitions')"
    p.replace(rel, old, new)

    # 10. Report independent-day counts and label internal holdout correctly.
    rel = "MBPO_workspace/workflows/06_model_validation.py"
    p.replace(rel,
        '    for key in ("model_train_scenarios", "model_holdout_scenarios"):',
        '    for key in ("model_train_scenarios", "model_holdout_scenarios", "model_selection_scenarios", "model_holdout_accepted_days", "model_holdout_min_accepted_draws_per_day", "gjs_selection_days", "gjs_calibration_days", "model_holdout_stochastic_acceptance", "model_holdout_stochastic_reward_skill_vs_persistence", "model_holdout_stochastic_reward_rmse_kwh", "model_holdout_persistence_reward_rmse_kwh", "model_holdout_accepted_interval_rmse_norm", "gjs_min_required_days"):')
    p.replace(rel,
        '        internal_metrics = _channel_metrics(holdout_actual_delta, holdout_mean, holdout_total, holdout_quantiles)\n',
        '        internal_metrics = _channel_metrics(holdout_actual_delta, holdout_mean, holdout_total, holdout_quantiles)\n'
        '        internal_metrics["n_independent_days"] = int(len(np.unique(real_pool.scenario_ids[holdout_idx])))\n'
        '        internal_metrics["n_transitions"] = int(len(holdout_idx))\n')
    p.replace(rel,
        "        external_metrics = _channel_metrics(actual_delta, predicted_delta, total_std, quantiles)\n",
        "        external_metrics = _channel_metrics(actual_delta, predicted_delta, total_std, quantiles)\n"
        "        external_metrics['n_independent_days'] = int(len(set(scenario_ids)))\n"
        "        external_metrics['n_transitions'] = int(len(states))\n")
    p.replace(rel,
        '            "n_counterfactual_transitions": len(counterfactual_rows),',
        '            "n_counterfactual_transitions": len(counterfactual_rows),\n'
        '            "n_independent_days": int(len(set(scenario_ids))),')
    p.replace(rel,
        '                "Internal holdout metrics use whole NSRDB days reserved by ScenarioReplayBuffer and never used for ensemble fitting.",',
        '                "Internal whole-day holdout rows are used for early stopping and elite selection (and optional GJS calibration); they are model-selection/calibration data, not an untouched final test.",')
    p.replace(rel,
        '                "External on-policy metrics use the separate policy-validation scenario partition.",',
        '                "External on-policy metrics use the separate policy-validation day partition and are the primary independent one-step generalization check; final test days remain reserved for final policy evaluation.",')

    # 11. Keep the model-validation constructor aligned with the saved GJS day floor.
    p.replace("MBPO_workspace/workflows/06_model_validation.py",
        "    ensemble = DynamicsEnsemble(num_models=m.num_models, num_elites=m.num_elites,\n                                hidden_dim=m.hidden_dim, lr=m.model_lr,\n                                device=args.device, seed=seed + 100)\n    ensemble.load_state_dict(ckpt[\"dynamics\"])",
        "    ensemble = DynamicsEnsemble(num_models=m.num_models, num_elites=m.num_elites,\n                                hidden_dim=m.hidden_dim, lr=m.model_lr,\n                                device=args.device, seed=seed + 100)\n    ensemble.gjs_min_days = int(m.min_holdout_scenarios)\n    ensemble.load_state_dict(ckpt[\"dynamics\"])")

    # 12. Make the GJS interpretation explicit in the technical specification.
    rel = "geometry10_multirate_v1/TECHNICAL_SPEC.md"
    p.replace(rel,
        "The NLL summary is per-channel average of group NLLs. Selection gate uses raw predicted means and positive endpoint/mean/combined RMSE skill; raw stochastic support accepted fraction and accepted stochastic mean-power RMSE recorded. Optional GJS score normalized over four channels; independently recalibrated from existing calibration split. Bounded external diagnostic predictions are separate from accepted raw training samples, and no diagnostic projection is inserted into replay. Real-only fallback and model expiry remain. Model-selection metrics are not independent generalization evidence, and support rejection can bias the accepted distribution.",
        "The NLL summary is per-channel average of group NLLs. The selection gate uses raw predicted means and positive endpoint/mean/combined RMSE skill. V1.1 additionally evaluates four raw stochastic draws on up to 32 chronological transitions per selection day, reports day-equal-weighted reward-equivalent RMSE against persistence, and requires positive stochastic reward skill plus accepted support on every selection day. This is a model-selection filter, not a statistical guarantee. The optional Gaussian ensemble-disagreement score uses the Bhattacharyya/geometric-mean distance expression (not ordinary arithmetic-mixture Jensen-Shannon divergence); it screens epistemic disagreement, not aleatoric uncertainty or reward accuracy. GJS calibration uses a fixed whole-day split, requires at least eight independent selection days and eight calibration days, and reports both counts. Its equal-day-weighted empirical threshold is not split-conformal and has no finite-sample coverage guarantee, especially under policy-action distribution shift. Bounded external diagnostic predictions are separate from accepted raw training samples, and no diagnostic projection is inserted into replay. Real-only fallback and model expiry remain. Internal holdout days are used for early stopping/elite selection; only the separate policy-validation days provide independent one-step generalization evidence.")

    test_rel = "MBPO_workspace/tests/test_multirate_validation.py"
    p.create(test_rel, r'''import hashlib
from types import SimpleNamespace
import numpy as np
from MBPO_workspace.src.ensemble_tools import (
    day_balanced_indices, stochastic_reward_metrics, calibration_ready,
)


def test_day_balanced_indices_preserves_days_and_spreads_rows():
    replay=SimpleNamespace(scenario_ids=np.repeat([0,1],[50,10]))
    idx=day_balanced_indices(replay,np.arange(60),max_per_day=8)
    assert len(idx)==16
    assert set(replay.scenario_ids[idx])=={0,1}
    first=np.sort(idx[replay.scenario_ids[idx]==0])
    assert first[0]==0 and first[-1]==49
    assert len(np.unique(first))==8


def test_stochastic_reward_skill_is_day_weighted_and_detects_missing_day():
    states=np.zeros((4,10),float)
    states[:,2]=[.1,.1,.7,.7]
    truth=np.array([.2,.2,.8,.8])
    ids=np.array([0,0,1,1])
    pred=np.tile(truth+.01,(4,1))
    accepted=np.ones_like(pred,dtype=bool)
    metrics=stochastic_reward_metrics(states,truth,ids,pred,accepted,
        power_norm=2000.,kwh_per_w=300./3.6e6)
    assert metrics['model_holdout_accepted_days']==2
    assert metrics['model_holdout_stochastic_reward_skill_vs_persistence']>0
    accepted[:,2:]=False
    metrics=stochastic_reward_metrics(states,truth,ids,pred,accepted,
        power_norm=2000.,kwh_per_w=300./3.6e6)
    assert metrics['model_holdout_accepted_days']==1
    assert metrics['model_holdout_stochastic_acceptance']>0


class _WholeDayReplay:
    def __init__(self,n_days):
        buckets={0:[],1:[]}; i=0
        while min(map(len,buckets.values()))<n_days//2:
            name=f'day-{i}'
            parity=int.from_bytes(hashlib.sha256(('pv-gjs-cal-v1|'+name).encode()).digest()[:8],'big')%2
            if len(buckets[parity])<n_days//2:
                buckets[parity].append(name)
            i+=1
        self.scenario_names=buckets[0]+buckets[1]
        self.scenario_ids=np.repeat(np.arange(n_days),16)
    def scenario_split(self,fraction,seed=0):
        return np.array([],dtype=int),np.arange(len(self.scenario_ids),dtype=int)


def test_gjs_calibration_requires_eight_independent_days_per_side():
    assert not calibration_ready(_WholeDayReplay(8),.2,min_days=8)
    assert calibration_ready(_WholeDayReplay(16),.2,min_days=8)
''')

    rel = "geometry10_multirate_v1/README.md"
    p.replace(rel,
        "* MBPO stores real interval-average power as a slot-aligned scalar label. Conditional power models have two Gaussian outputs (boundary delta and absolute interval mean), weather has two deltas as before. Synthetic reward uses the interval mean and exact movement cost. Keep one-step rollout, 85/15 desired mixing, existing support and optional GJS gates, sticky whole-day selection roles, and native SB3 SAC. Gate requires positive endpoint, interval and combined model skill plus nonzero held-out raw stochastic support acceptance when model skill gating is enabled. Report accepted stochastic errors separately. These are selection diagnostics, not independent final-model estimates or a statistical guarantee.",
        "* MBPO stores real interval-average power as a slot-aligned scalar label. Conditional power models have two Gaussian outputs (boundary delta and absolute interval mean), weather has two deltas as before. Synthetic reward uses the interval mean and exact movement cost. Keep one-step rollout, 85/15 desired mixing, sticky whole-day selection roles, and native SB3 SAC. The raw stochastic support-acceptance fraction is only a physical-domain feasibility diagnostic, not a reward-accuracy gate. V1.1 evaluates four stochastic draws on up to 32 chronological rows per selection day, compares accepted reward-equivalent RMSE with persistence, and requires positive stochastic reward skill plus at least eight accepted draws on every selection day. These remain model-selection diagnostics, not independent final-model estimates or a statistical guarantee. Optional GJS disagreement screening is disabled by default; when enabled it requires at least eight whole days for both selection and calibration.")

    # 13. Explain the committed 30 s convergence failure and safe fresh-worktree route.
    rel = "geometry10_multirate_v1/README.md"
    p.replace(rel,
        "The 1 s reference is itself a numerical approximation. No production training until physical and numerical gates pass. If a different resolution is warranted, install on a fresh audited source branch with `--integration-step 15` (or another candidate), using the same flag for dry-run and apply. Never edit installed hashes or continue a run with changed quadrature.",
        """The 1 s reference is itself a numerical approximation. The committed `multirate_convergence.json` is only a four-day, one-draw pilot: it fails the installed 30 s setting and provisionally selects 15 s. It is not enough to certify 15 s. Re-run with explicit training-only scenario IDs spanning months, years, and clear/partly-cloudy/overcast conditions before production. If a different resolution is warranted, use a clean worktree at the audited base commit `e0392b65540d6e500bf4dace2239e8913e3c52a3`, not the already-installed `SB3-multirate-v1` branch. Copy the V1 and V1.1 patch folders into that worktree, restore the ORIGINAL pre-V1 local-only `SAC_workspace/src/evaluation/evaluation.py` from backup, then run the V1 installer with `--integration-step 15` for both dry-run and apply, followed by the V1.1 patch. Do not copy a post-V1 evaluator blindly. Never edit installed hashes or continue a run with changed quadrature.

Example (run from the existing repository after extracting both patch folders):

```bash
BASE=e0392b65540d6e500bf4dace2239e8913e3c52a3
git worktree add ../mbpo_custom_h15 -b SB3-multirate-v1-h15 "$BASE"
cp -a geometry10_multirate_v1 ../mbpo_custom_h15/
cp -a geometry10_multirate_v1_1 ../mbpo_custom_h15/
# Restore the ORIGINAL pre-V1 local evaluator from your backup; do not copy the patched postimage.
mkdir -p ../mbpo_custom_h15/SAC_workspace/src/evaluation
cp /path/to/original/evaluation.py ../mbpo_custom_h15/SAC_workspace/src/evaluation/evaluation.py
cd ../mbpo_custom_h15
P=geometry10_multirate_v1
python "$P/install.py" --root . --integration-step 15 --dry-run
python "$P/install.py" --root . --integration-step 15 --apply
python geometry10_multirate_v1_1/apply.py --root . --check
python geometry10_multirate_v1_1/apply.py --root . --apply
```

If the original local evaluator is unavailable, stop and recover it before using this route.""")
    p.replace(rel,
        "Use a new name. The manager runs its own physical audit and native training. Do not use `--skip-verification` to hide failures.",
        "Use a new experiment name whenever source identity or integration resolution changes. A completed run is immutable. `--dry-run` only plans/skips work; it does not execute the physical preflight or training. Run the physical verifier explicitly. The manager runs its own physical audit during a real run. Do not use `--skip-verification` to hide failures.")
    p.replace(rel,
        "python -m pytest -q SB3_workspace/tests/test_multirate_physics.py\npython check_geometry10_components.py",
        "python -m pytest -q SB3_workspace/tests/test_multirate_physics.py\npython -m pytest -q MBPO_workspace/tests/test_multirate_validation.py\npython -m pytest -q SAC_workspace/tests/test_sac_math.py geometry10_tests/test_target_action_integration.py MBPO_workspace/tests/test_replay_isolation_and_mixing.py\npython check_geometry10_components.py")
    p.replace(rel,
        "Retain the installed compatible SB3 2.7.1/Gymnasium 1.2.2/PyTorch/PVLib dependencies. No new package is required.",
        "Retain the installed compatible SB3 2.7.1/Gymnasium 1.2.2/PyTorch/PVLib dependencies. No new package is required. Do not install the repository-root legacy `requirements.txt` into the SB3 environment: it pins TensorFlow 1.13, Gym 0.12, NumPy 1.15 and Matplotlib 3.0. If `pip check` reports `simple-worm` requiring newer NumPy/Matplotlib, inspect `python -m pip show simple-worm` first; it is not the V1 package (`setup.py` defines `mbpo`). Do not blindly upgrade NumPy in the legacy mixed environment.")


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check',action='store_true')
    group.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    root=args.root.resolve()
    try:
        receipt_path=safe(root,V1_RECEIPT)
        receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
        if receipt.get('schema')!=1 or receipt.get('base')!=BASE:
            raise ValueError('Expected the audited Geometry10 Multirate V1 receipt (base e0392b65...)')
        if receipt.get('integration_step') not in (60,30,15,10,5,1):
            raise ValueError('Unexpected integration step in V1 receipt')
        if safe(root,V1_1_RECEIPT).exists():
            raise ValueError('V1.1 receipt already exists; inspect the installed patch instead of reapplying')
        # Verify every V1 postimage, including the local-only evaluator, before editing.
        for rel,digest in receipt.get('sha256',{}).items():
            target=safe(root,rel)
            if not target.is_file() or sha(target.read_bytes())!=digest:
                raise ValueError(f'V1 receipt mismatch at {rel}; restore the exact V1 postimage before applying V1.1')
        patch=Patch(root)
        apply_edits(patch)
        # Every changed Python file must compile before any write occurs.
        for rel,text in patch.changed.items():
            if rel.endswith('.py'):
                compile(text,rel,'exec')
        # Update the V1 source receipt for every changed tracked runtime/test file.
        new_receipt=dict(receipt)
        new_sha=dict(receipt['sha256'])
        missing=[]
        for rel,text in patch.changed.items():
            if rel in new_sha:
                new_sha[rel]=sha(text.encode('utf-8'))
            elif rel not in (
                'geometry10_multirate_v1/README.md',
                'geometry10_multirate_v1/TECHNICAL_SPEC.md',
                'geometry10_multirate_v1/payload/SB3_workspace/tests/test_multirate_physics.py',
                'PV_experiments/core.py',
                'MBPO_workspace/src/config.py',
                'MBPO_workspace/tests/test_multirate_validation.py',
                'SAC_workspace/tests/test_sac_math.py',
                'geometry10_tests/test_target_action_integration.py',
                'MBPO_workspace/tests/test_replay_isolation_and_mixing.py',
            ):
                missing.append(rel)
        if missing:
            raise ValueError('Changed runtime files absent from V1 receipt: '+', '.join(missing))
        new_receipt['sha256']=new_sha
        # Ensure the patch can be rolled back and audited.
        audit={
            'schema':1,'base':BASE,'parent_integration_step':receipt['integration_step'],
            'parent_v1_sha256':sha(receipt_path.read_bytes()),
            'original_sha256':{rel:sha(text.encode('utf-8')) for rel,text in patch.original.items()},
            'patched_sha256':{rel:sha(text.encode('utf-8')) for rel,text in patch.changed.items()},
            'changed_files':sorted(patch.changed),
        }
        if args.check:
            print(f'V1.1 check passed: {len(patch.changed)} files staged; all anchors unique; all Python files compile.')
            print(f'Integration resolution preserved: {receipt["integration_step"]} s')
            print('No files changed.')
            return 0
        # All preconditions and compiles have passed. Write each file atomically.
        written=[]
        original_receipt_bytes=receipt_path.read_bytes()
        audit_path=safe(root,V1_1_RECEIPT)
        try:
            for rel,text in patch.changed.items():
                target=safe(root,rel); target.parent.mkdir(parents=True,exist_ok=True)
                fd,tmp=tempfile.mkstemp(prefix='.v1_1_',dir=target.parent)
                try:
                    with os.fdopen(fd,'w',encoding='utf-8',newline='') as stream:
                        stream.write(text); stream.flush(); os.fsync(stream.fileno())
                    if target.exists(): os.chmod(tmp,target.stat().st_mode & 0o777)
                    os.replace(tmp,target)
                finally:
                    if os.path.exists(tmp): os.unlink(tmp)
                written.append(rel)
            # Update V1 receipt only after source files are installed.
            tmp_receipt=receipt_path.with_suffix('.json.tmp')
            tmp_receipt.write_text(json.dumps(new_receipt,indent=2)+'\n',encoding='utf-8')
            os.replace(tmp_receipt,receipt_path)
            audit_path.write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
        except BaseException:
            # Do not silently leave a partially patched tree. Restore original text.
            for rel in reversed(written):
                target=safe(root,rel)
                if rel in patch.original:
                    target.write_text(patch.original[rel],encoding='utf-8')
                else:
                    target.unlink(missing_ok=True)
            receipt_path.write_bytes(original_receipt_bytes)
            audit_path.unlink(missing_ok=True)
            raise
        print(f'V1.1 applied: {len(patch.changed)} files changed; integration remains {receipt["integration_step"]} s.')
        print('Use a NEW experiment name. Run the full acceptance sequence before training.')
        return 0
    except (OSError,ValueError,SyntaxError,KeyError) as exc:
        print('V1.1 ERROR:',exc)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
