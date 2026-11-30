# POSTPROCESSING_TRAJECTORY_UNCERTAINTY_V1
"""Validate the saved one-step MBPO ensemble on internal and external held-out days.

The external checks use the original PV simulator. Counterfactual action checks
replay the same policy prefix to reconstruct each observed state, then compare
several alternative actions against the real next transition.
"""
from __future__ import annotations
from mbpo.geometry10 import TAU, PANEL_AZ, SOLAR, angular_rmse_deg, hold_action
from mbpo.env.simulation_clock import CLOCK

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from MBPO_workspace.src.config import load_config, config_digest
from MBPO_workspace.src.dynamics import DynamicsEnsemble, StructuredFakeEnv
from MBPO_workspace.src.replay import ScenarioReplayBuffer
from SB3_workspace.policy import NativePolicy as SACAgent
from SAC_workspace.src.environment.environment import SACEnvironment
from SAC_workspace.src.training.experiment_protocol import canonical_json_sha256

CHANNELS = ("dni_norm", "dhi_norm", "power_norm", "interval_mean_power_norm")


def _csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def _rmse(x):
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=float)))))


def _channel_metrics(actual, predicted, total_std=None, quantiles=None):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    residual = predicted - actual
    if actual.ndim != 2 or actual.shape[1] != len(CHANNELS) or predicted.shape != actual.shape:
        raise ValueError("Model-validation arrays must have shape [n, 4]")
    out = {"n_transitions": int(len(actual))}
    for j, name in enumerate(CHANNELS):
        y = actual[:, j]
        err = residual[:, j]
        persistence_rmse = _rmse(y)
        rmse = _rmse(err)
        out[name] = {
            "rmse": rmse,
            "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(err)),
            "persistence_rmse": persistence_rmse,
            # Same sign-preserving regularized RMSE improvement as the training gate.
            "skill_vs_persistence": float((persistence_rmse - rmse) / max(persistence_rmse, 1e-8)),
        }
        if total_std is not None:
            sd = np.asarray(total_std, dtype=float)[:, j]
            if not np.isfinite(sd).all() or np.any(sd<0): raise ValueError('Invalid predictive standard deviation')
            out[name]["mean_predictive_sd"] = float(np.mean(sd))
            out[name]["rmse_to_mean_predictive_sd"] = float(rmse / max(float(np.mean(sd)), 1e-12))
            if quantiles is None: raise ValueError('Empirical intervals required with diagnostic SD')
            q=np.asarray(quantiles)
            if q.shape!=(4,len(actual),len(CHANNELS)) or not np.isfinite(q).all(): raise ValueError('Invalid predictive quantiles')
            out[name]["coverage_90"] = float(np.mean((y>=q[1,:,j])&(y<=q[2,:,j])))
            out[name]["coverage_95"] = float(np.mean((y>=q[0,:,j])&(y<=q[3,:,j])))
    return out


def _prediction_rows(actual, predicted, uncertainty, metadata, quantiles=None, predictive_sd=None):
    rows = []
    for i in range(len(actual)):
        row = dict(metadata[i])
        row["normalized_epistemic_disagreement"] = float(uncertainty[i])
        for j, name in enumerate(CHANNELS):
            row[f"actual_delta_{name}"] = float(actual[i, j])
            row[f"predicted_delta_{name}"] = float(predicted[i, j])
            row[f"error_delta_{name}"] = float(predicted[i, j] - actual[i, j])
            if predictive_sd is not None:
                row[f'predictive_sd_{name}']=float(predictive_sd[i,j])
            if quantiles is not None:
                for k,label in enumerate(('q025','q05','q95','q975')):
                    row[f'{label}_delta_{name}']=float(quantiles[k,i,j])
        rows.append(row)
    return rows


def _load_training_stats(path: Path) -> dict:
    if not path.is_file():
        return {"available": False}
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    result = {"available": bool(rows), "episodes": len(rows)}
    for key in ("model_fit_seconds", "model_rollout_seconds", "synthetic_attempted",
                "synthetic_accepted", "synthetic_rejected", "synthetic_samples_used",
                "real_samples_used", "synthetic_updates", "model_fit_attempted", "model_fit_completed", "model_skill_pass", "envelope_checked", "envelope_violations", "envelope_irradiance_saturated", "raw_weather_outside", "raw_power_outside", "real_envelope_checked", "real_envelope_violations", "real_irradiance_saturated"):
        vals = []
        for row in rows:
            try:
                value = float(row.get(key, "nan"))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                vals.append(value)
        result[key] = float(sum(vals)) if vals else None
    for key in ("model_train_scenarios", "model_holdout_scenarios", "model_selection_scenarios", "model_holdout_accepted_days", "model_holdout_min_accepted_draws_per_day", "gjs_selection_days", "gjs_calibration_days", "model_holdout_stochastic_acceptance", "model_holdout_min_acceptance_fraction", "model_holdout_stochastic_reward_skill_vs_persistence", "model_holdout_stochastic_reward_skill_bootstrap_lcb", "model_holdout_bootstrap_days", "model_selection_rows", "model_selection_scenarios", "model_acceptance_rows", "model_acceptance_scenarios", "model_acceptance_split_enabled", "model_acceptance_min_required_days", "model_sample_draws_per_pool_item", "model_reuse_cap_per_episode", "model_holdout_stochastic_reward_rmse_kwh", "model_holdout_persistence_reward_rmse_kwh", "model_holdout_accepted_interval_rmse_norm", "gjs_min_required_days"):
        observed = []
        for row in rows:
            try:
                value = float(row.get(key, "nan"))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                observed.append(value)
        result[f"last_{key}"] = observed[-1] if observed else None
        result[f"max_{key}"] = max(observed) if observed else None
    attempted = result.get("synthetic_attempted")
    accepted = result.get("synthetic_accepted")
    result["synthetic_acceptance_rate"] = (
        float(accepted / attempted) if attempted is not None and attempted > 0 and accepted is not None else None)
    fit=result.get('model_fit_completed'); passed=result.get('model_skill_pass')
    result['skill_gate_pass_fraction']=passed/fit if fit and passed is not None else None
    real=result.get('real_samples_used'); synthetic=result.get('synthetic_samples_used')
    result['actual_synthetic_minibatch_fraction']=synthetic/(real+synthetic) if real is not None and synthetic is not None and real+synthetic>0 else None
    return result


def _run_policy_trajectory(env, agent, scenario_id, realization_id=0):
    obs = env.reset(scenario_id=scenario_id, realization_id=realization_id)
    states, actions, next_states, rewards, interval_power = [], [], [], [], []
    for _ in range(env.horizon):
        action = agent.act(obs, deterministic=True)
        nxt, reward, done, _info = env.step(action)
        states.append(np.asarray(obs, dtype=np.float32).copy())
        actions.append(np.asarray(action, dtype=np.float32).copy())
        next_states.append(np.asarray(nxt, dtype=np.float32).copy())
        rewards.append(float(reward))
        interval_power.append(float(_info["interval_mean_power_w"])/2000.)
        obs = nxt
        if done:
            break
    if len(states) != env.horizon:
        raise RuntimeError(f"Incomplete policy trajectory for {scenario_id}")
    return (np.asarray(states), np.asarray(actions), np.asarray(next_states),
            np.asarray(rewards, dtype=np.float64),np.asarray(interval_power,dtype=np.float64))


def _counterfactual_actions(policy_action, state):
    # Action probes with independent tilt/azimuth effects under target semantics.
    hold = hold_action(float(state[3]) * 90.0)
    return [
        ("policy", np.asarray(policy_action, dtype=np.float32)),
        ("hold", hold),
        ("tilt_positive", np.asarray([1.0, 0.0], dtype=np.float32)),
        ("tilt_negative", np.asarray([-1.0, 0.0], dtype=np.float32)),
        ("azimuth_positive", np.asarray([hold[0], 0.5], dtype=np.float32)),
        ("azimuth_negative", np.asarray([hold[0], -0.5], dtype=np.float32)),
        ("diagonal_positive", np.asarray([1.0, 0.5], dtype=np.float32)),
        ("diagonal_negative", np.asarray([-1.0, -0.5], dtype=np.float32)),
        ("azimuth_halfturn_positive", np.asarray([hold[0], 1.0],dtype=np.float32)),
        ("azimuth_halfturn_negative", np.asarray([hold[0],-1.0],dtype=np.float32)),
    ]


def run_validation(args):
    run_dir = Path(args.run_dir).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    outdir = Path(args.outdir).resolve()
    model_overrides = {}
    if args.model_epochs is not None:
        model_overrides["model_epochs"] = args.model_epochs
    if args.model_max_train_samples is not None:
        model_overrides["model_max_train_samples"] = args.model_max_train_samples
    uncertainty_spec = None
    if args.uncertainty_spec is not None:
        from mbpo.env.trajectory_uncertainty import normalized_spec
        uncertainty_spec = normalized_spec(json.loads(
            Path(args.uncertainty_spec).read_text(encoding='utf-8')))
    cfg = load_config(
        weather_uncertainty=uncertainty_spec,
        model_overrides=model_overrides,
        power_model=args.power_model,
        wind_reference_height_m=args.wind_reference_height_m,
        gamma_pdc=args.gamma_pdc,
        sapm_mount=args.sapm_mount,
        wind_powerlaw_exponent=args.wind_powerlaw_exponent,
    )
    saved_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    requested_cfg = json.loads(json.dumps(cfg.to_dict()))
    if saved_cfg != requested_cfg:
        raise ValueError("Current MBPO configuration differs from the selected run config.json")
    from PV_experiments.scientific_checks import verify_completed_run
    verify_completed_run(run_dir,json.loads((run_dir/'run_metadata.json').read_text()))
    from mbpo.audit_release import load_verified_checkpoint, equivalent_pose_metrics
    ckpt,loaded_sha=load_verified_checkpoint(checkpoint_path,'mbpo',run_dir=run_dir,expected_seed=getattr(args,'expected_seed',None),expected_epoch=getattr(args,'expected_epoch',None),expected_sha=getattr(args,'expected_sha',None))
    if ckpt.get("schema") != 2 or ckpt.get("config_hash") != config_digest(cfg):
        raise ValueError("Checkpoint schema/configuration mismatch; use a checkpoint from the verified patch")
    seed = int(ckpt["seed"])
    split = json.loads((run_dir / "scenario_split.json").read_text(encoding="utf-8"))
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
    expected_split = build_scenario_protocol(cfg.sac.manifest, cfg.sac.protocol)
    if split != expected_split or split.get("protocol_sha256") != ckpt.get("scenario_protocol_sha256"):
        raise ValueError("Checkpoint/scenario_split.json does not match the current manifest and experiment protocol")
    scenario_ids = list(split["validation_ids"])
    if args.max_scenarios is not None:
        scenario_ids = scenario_ids[:int(args.max_scenarios)]
    if not scenario_ids:
        raise ValueError("No validation scenarios selected")

    a = cfg.sac.algo
    agent = SACAgent(hidden_sizes=a["hidden_sizes"], lr=a["lr"], gamma=a["gamma"],
                     tau=a["tau"], reward_scale=a["reward_scale"],
                     alpha_init=a["alpha_init"], target_entropy=a["target_entropy"],
                     min_alpha=a["min_alpha"], device=args.device)
    agent.load_state_dict(ckpt["agent"])
    agent.actor.eval()

    m = cfg.model
    ensemble = DynamicsEnsemble(num_models=m.num_models, num_elites=m.num_elites,
                                hidden_dim=m.hidden_dim, lr=m.model_lr,
                                device=args.device, seed=seed + 100)
    ensemble.gjs_min_days = int(m.min_holdout_scenarios)
    ensemble.load_state_dict(ckpt["dynamics"])

    env = SACEnvironment(cfg.sac.eval_env)
    if env.resolved_mdp != ckpt.get("resolved_mdp"):
        env.close()
        raise ValueError("Evaluation simulator fingerprint differs from the MBPO checkpoint")
    fake_env = StructuredFakeEnv(ensemble, env)

    try:
        if not ensemble.fitted:
            accounting=_load_training_stats(run_dir / "episodes.csv")
            if accounting.get('synthetic_samples_used')!=0:
                raise ValueError('Unfitted ensemble has nonzero or missing synthetic exposure')
            summary=dict(validation_schema=5,clock_contract=CLOCK.contract(),model_status='unfitted',states_per_scenario=int(args.states_per_scenario),
                checkpoint=str(checkpoint_path),loaded_policies={'mbpo':{'sha256':loaded_sha,'seed':seed,'epoch':int(ckpt['epoch'])}},
                seed=seed,scenario_protocol_sha256=split['protocol_sha256'],validation_scenario_ids=scenario_ids,
                validation_realization_id=int(args.realization_id),weather_uncertainty=uncertainty_spec,
                internal_whole_day_holdout=None,external_on_policy_one_step=None,counterfactual_action_test=None,
                training_synthetic_data_accounting=accounting,interpretation=['No fitted dynamics; no predictive diagnostics. Physical policy results remain valid.'])
            outdir.mkdir(parents=True,exist_ok=True)
            (outdir/'model_validation_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
            return summary
        # Internal held-out transitions: whole NSRDB days reserved by the MBPO replay.
        real_pool = ScenarioReplayBuffer(capacity=a["replay_size"], seed=seed + 1,
                                         validation_fraction=m.model_holdout_fraction)
        real_pool.load_state_dict(ckpt["real_pool"])
        _train_idx, holdout_idx = real_pool.scenario_split(
            m.model_holdout_fraction, seed=seed)
        holdout_states = real_pool.states[holdout_idx]
        holdout_actions = real_pool.actions[holdout_idx]
        holdout_actual_delta = (real_pool.next_states[holdout_idx, :3]
                                - holdout_states[:, :3])
        holdout_actual_delta=np.column_stack((holdout_actual_delta,real_pool.interval_mean_power_norm[holdout_idx]-holdout_states[:,2]))
        from mbpo.audit_support import hierarchical, diagnostic_seed, conditional_power_rmse, counterfactual_metrics as action_metrics, envelope_counts, accepted_support_distribution
        _m, _a, _e, _t, holdout_score = ensemble.predict_distribution(holdout_states, holdout_actions)
        holdout_mean,holdout_total,holdout_quantiles=hierarchical(ensemble,holdout_states,holdout_actions,seed=diagnostic_seed(seed,'internal'),include_interval=True)
        internal_metrics = _channel_metrics(holdout_actual_delta, holdout_mean, holdout_total, holdout_quantiles)
        internal_metrics["n_independent_days"] = int(len(np.unique(real_pool.scenario_ids[holdout_idx])))
        internal_metrics["n_transitions"] = int(len(holdout_idx))
        internal_meta = [{"scenario_id": real_pool.scenario_names[int(real_pool.scenario_ids[i])],
                          "transition_index": int(i)} for i in holdout_idx]
        internal_rows = _prediction_rows(holdout_actual_delta, holdout_mean,
                                         holdout_score, internal_meta, holdout_quantiles, holdout_total)

        # External validation on held-out days not used by the policy or dynamics fit.
        external_states, external_actions, external_next, external_rewards = [], [], [], []
        external_pred_next, external_pred_rewards, external_total_std = [], [], []
        external_meta = []
        external_interval=[]; external_pred_interval=[]
        counterfactual_rows = []
        external_means=[]; external_quantiles=[]; external_disagreement=[]
        external_sample_envelope={}
        for sid in scenario_ids:
            states, actions, next_states, rewards, interval_power = _run_policy_trajectory(
                env, agent, sid, realization_id=args.realization_id)
            pred_next, pred_rewards, _done, disagreement, _mask = fake_env.step(
                states, actions, max_std=None, stochastic=False, scenario_ids=[sid]*len(states))
            if not np.all(_mask):
                raise FloatingPointError('Rejected synthetic prediction in on-policy validation')
            if not np.array_equal(_done, next_states[:, TAU] <= 1e-7):
                raise RuntimeError('Synthetic and physical terminal signals differ')
            mean_delta,total_std,quantiles=hierarchical(ensemble,states,actions,seed=diagnostic_seed(seed,sid,'external',args.realization_id),
                envelope_template=pred_next,env=env.unwrapped,envelope_totals=external_sample_envelope,include_interval=True)
            # Exact reward is affine in clipped power, with fixed movement cost.
            mean_next=states[:,:3]+mean_delta[:,:3]
            mean_interval=states[:,2]+mean_delta[:,3]
            pred_rewards=mean_interval.astype(np.float64)*fake_env.power_norm*fake_env.interval_hours/1000.-fake_env.last_movement_kwh
            external_interval.append(interval_power)
            external_pred_interval.append(mean_interval)
            pred_next[:,:3]=mean_next
            external_means.append(mean_delta); external_quantiles.append(quantiles); external_disagreement.append(disagreement)
            actual_delta = next_states[:, :3] - states[:, :3]
            external_states.append(states)
            external_actions.append(actions)
            external_next.append(next_states)
            external_rewards.append(rewards)
            external_pred_next.append(pred_next)
            external_pred_rewards.append(pred_rewards)
            external_total_std.append(total_std)
            external_meta.extend([{"scenario_id": sid, "step": int(t)} for t in range(len(states))])

            selected_steps = np.unique(np.linspace(
                0, env.horizon - 1, num=min(int(args.states_per_scenario), env.horizon), dtype=int))
            for t in selected_steps:
                for action_name, candidate in _counterfactual_actions(actions[t], states[t]):
                    replay_obs = env.reset(
                        scenario_id=sid, realization_id=args.realization_id)
                    for prefix_action in actions[:int(t)]:
                        replay_obs, _r, _d, _i = env.step(prefix_action)
                    if not np.allclose(replay_obs, states[t], rtol=0, atol=1e-6):
                        raise RuntimeError(
                            f"Deterministic replay failed for {sid} step {t}; "
                            "counterfactual state reconstruction is not exact")
                    actual_nxt, actual_reward, actual_done, _info = env.step(candidate)
                    pred_nxt, pred_reward, pred_done, unc, accepted = fake_env.step(
                        replay_obs[None, :], candidate[None, :], max_std=None, stochastic=False, scenario_ids=[sid])
                    if not bool(accepted[0]) or bool(pred_done[0]) != bool(actual_done):
                        raise RuntimeError('Invalid synthetic counterfactual or terminal mismatch')
                    # Same diagnostic seed and identical shape for each action at this state.
                    cf_mean,_,_=hierarchical(ensemble,replay_obs[None,:],candidate[None,:],
                        seed=diagnostic_seed(seed,sid,int(t),args.realization_id,'counterfactual'),include_interval=True)
                    mean_next=replay_obs[:3]+cf_mean[0,:3]
                    cf_interval=float(replay_obs[2]+cf_mean[0,3])
                    pred_reward=cf_interval*fake_env.power_norm*fake_env.interval_hours/1000.-fake_env.last_movement_kwh
                    pred_nxt[0,:3]=mean_next
                    pnext = pred_nxt[0]
                    # Compute residuals from the exact float64 operands exported to CSV.
                    counterfactual_rows.append({
                        "scenario_id": sid, "step": int(t), "action_type": action_name,
                        "action_tilt": float(candidate[0]), "action_azimuth": float(candidate[1]),
                        "actual_reward_kwh": float(actual_reward),
                        "predicted_reward_kwh": float(pred_reward[0]),
                        "reward_error_kwh": float(pred_reward[0]) - float(actual_reward),
                        "actual_done": bool(actual_done), "predicted_done": bool(pred_done[0]),
                        "accepted_by_finite_mask": bool(accepted[0]),
                        "normalized_epistemic_disagreement": float(unc[0]),
                        "next_tilt_norm":float(actual_nxt[3]),
                        "next_azimuth_sin":float(actual_nxt[4]),
                        "next_azimuth_cos":float(actual_nxt[5]),
                        "actual_interval_mean_power_norm": float(_info['interval_mean_power_w'])/2000.,
                        "predicted_interval_mean_power_norm": cf_interval,
                        "actual_next_power_norm": float(actual_nxt[2]),
                        "predicted_next_power_norm": float(pnext[2]),
                        "power_error_norm": float(pnext[2]) - float(actual_nxt[2]),
                        "actual_next_dni_norm": float(actual_nxt[0]),
                        "predicted_next_dni_norm": float(pnext[0]),
                        "dni_error_norm": float(pnext[0]) - float(actual_nxt[0]),
                        "actual_next_dhi_norm": float(actual_nxt[1]),
                        "predicted_next_dhi_norm": float(pnext[1]),
                        "dhi_error_norm": float(pnext[1]) - float(actual_nxt[1]),
                    })

        states = np.concatenate(external_states, axis=0)
        actions = np.concatenate(external_actions, axis=0)
        next_states = np.concatenate(external_next, axis=0)
        pred_next = np.concatenate(external_pred_next, axis=0)
        rewards = np.concatenate(external_rewards, axis=0)
        pred_rewards = np.concatenate(external_pred_rewards, axis=0)
        total_std = np.concatenate(external_total_std, axis=0)
        actual_delta = next_states[:, :3] - states[:, :3]
        interval_power=np.concatenate(external_interval)
        pred_interval=np.concatenate(external_pred_interval)
        actual_delta=np.column_stack((actual_delta,interval_power-states[:,2]))
        predicted_delta=np.concatenate(external_means,axis=0)
        quantiles=np.concatenate(external_quantiles,axis=1)
        disagreement=np.concatenate(external_disagreement,axis=0)
        external_metrics = _channel_metrics(actual_delta, predicted_delta, total_std, quantiles)
        external_metrics['n_independent_days'] = int(len(set(scenario_ids)))
        external_metrics['n_transitions'] = int(len(states))
        from mbpo.audit_release import stratified_coverage
        external_metrics['coverage_by_day_and_irradiance']=stratified_coverage(actual_delta,quantiles,next_states,external_meta)
        external_metrics['conditional_power_rmse_norm_actual_next_weather']=conditional_power_rmse(ensemble,states,actions,next_states)
        accepted_support = accepted_support_distribution(
            ensemble, states, actions,
            seed=diagnostic_seed(seed, 'external-accepted-support', args.realization_id),
            samples=128, chunk=32, min_accepted=8,
            max_std=m.uncertainty_max_std)
        accepted_counts = accepted_support["accepted_counts"]
        accepted_fraction = accepted_support["acceptance_fraction"]
        accepted_valid = accepted_support["valid"]
        accepted_metrics = {
            "semantics": "raw_stochastic_draws_conditioned_on_production_support_and_uncertainty_gates",
            "channel_error_scale": "next_minus_current_state",
            "samples_per_transition": int(accepted_support["samples_per_transition"]),
            "min_accepted_draws_per_transition": int(accepted_support["min_accepted_draws"]),
            "n_transitions": int(len(states)),
            "n_transitions_with_minimum_accepted_draws": int(accepted_valid.sum()),
            "n_transitions_without_accepted_draws": int((accepted_counts == 0).sum()),
            "mean_acceptance_fraction": float(np.mean(accepted_fraction)),
            "p05_acceptance_fraction": float(np.quantile(accepted_fraction, 0.05)),
            "conditional_channel_metrics": None,
            "conditional_reward_metrics": None,
        }
        if np.any(accepted_valid):
            actual_channels = np.column_stack((next_states[:, :3], interval_power))
            predicted_channels = accepted_support["mean"][accepted_valid]
            accepted_q = accepted_support["quantiles"][:, accepted_valid, :]
            baseline_channels = np.column_stack((states[:, :3], states[:, 2]))[accepted_valid]
            actual_channel_delta = actual_channels[accepted_valid] - baseline_channels
            predicted_channel_delta = predicted_channels - baseline_channels
            accepted_q_delta = accepted_q - baseline_channels[None, :, :]
            channel_metrics = _channel_metrics(
                actual_channel_delta, predicted_channel_delta)
            for j, channel in enumerate(CHANNELS):
                channel_metrics[channel]["coverage_90"] = float(np.mean(
                    (actual_channel_delta[:, j] >= accepted_q_delta[1, :, j])
                    & (actual_channel_delta[:, j] <= accepted_q_delta[2, :, j])))
                channel_metrics[channel]["coverage_95"] = float(np.mean(
                    (actual_channel_delta[:, j] >= accepted_q_delta[0, :, j])
                    & (actual_channel_delta[:, j] <= accepted_q_delta[3, :, j])))
            energy_factor = fake_env.power_norm * fake_env.interval_hours / 1000.0
            actual_gross = interval_power[accepted_valid] * energy_factor
            movement_cost = actual_gross - rewards[accepted_valid]
            predicted_reward = predicted_channels[:, 3] * energy_factor - movement_cost
            reward_error = predicted_reward - rewards[accepted_valid]
            reward_quantiles = accepted_q[:, :, 3] * energy_factor - movement_cost[None, :]
            accepted_metrics["conditional_channel_metrics"] = channel_metrics
            accepted_metrics["conditional_reward_metrics"] = {
                "rmse_kwh": _rmse(reward_error),
                "mae_kwh": float(np.mean(np.abs(reward_error))),
                "bias_kwh": float(np.mean(reward_error)),
                "coverage_90": float(np.mean(
                    (rewards[accepted_valid] >= reward_quantiles[1])
                    & (rewards[accepted_valid] <= reward_quantiles[2]))),
                "coverage_95": float(np.mean(
                    (rewards[accepted_valid] >= reward_quantiles[0])
                    & (rewards[accepted_valid] <= reward_quantiles[3]))),
            }
        external_metrics["accepted_support_stochastic_distribution"] = accepted_metrics
        external_metrics['real_operational_envelope']=envelope_counts(next_states,env.unwrapped)
        external_metrics['predicted_mean_operational_envelope']=envelope_counts(pred_next,env.unwrapped)
        external_metrics['hierarchical_sample_operational_envelope']=external_sample_envelope
        reward_error = pred_rewards - rewards
        external_metrics["reward"] = {
            "rmse_kwh": _rmse(reward_error),
            "mae_kwh": float(np.mean(np.abs(reward_error))),
            "bias_kwh": float(np.mean(reward_error)),
        }
        external_metrics["known_kinematics"] = {
            "tilt_rmse_norm": _rmse(pred_next[:, 3] - next_states[:, 3]),
            "azimuth_rmse_norm": angular_rmse_deg(pred_next[:,PANEL_AZ], next_states[:,PANEL_AZ])/180.,
            "azimuth_rmse_deg": angular_rmse_deg(pred_next[:,PANEL_AZ], next_states[:,PANEL_AZ]),
            "solar_geometry_rmse": _rmse(pred_next[:,SOLAR]-next_states[:,SOLAR]),
            "tau_rmse": _rmse(pred_next[:, TAU] - next_states[:, TAU]),
        }
        external_metrics["ensemble_disagreement"] = {
            "mean_normalized_epistemic_std": float(np.mean(disagreement)),
            "p95_normalized_epistemic_std": float(np.quantile(disagreement, 0.95)),
        }
        cf_reward_error = np.asarray([r["reward_error_kwh"] for r in counterfactual_rows], dtype=float)
        cf_power_error = np.asarray([r["power_error_norm"] for r in counterfactual_rows], dtype=float)
        counterfactual_metrics = {
            "n_counterfactual_transitions": len(counterfactual_rows),
            "n_independent_days": int(len(set(scenario_ids))),
            "reward_rmse_kwh": _rmse(cf_reward_error),
            "reward_mae_kwh": float(np.mean(np.abs(cf_reward_error))),
            "reward_bias_kwh": float(np.mean(cf_reward_error)),
            "power_rmse_norm": _rmse(cf_power_error),
            "power_mae_norm": float(np.mean(np.abs(cf_power_error))),
            "mean_normalized_epistemic_disagreement": float(np.mean([
                r["normalized_epistemic_disagreement"] for r in counterfactual_rows])),
        }

        counterfactual_metrics.update(action_metrics(counterfactual_rows))
        counterfactual_metrics.update(equivalent_pose_metrics(counterfactual_rows))
        training_generation = _load_training_stats(run_dir / "episodes.csv")
        outdir.mkdir(parents=True, exist_ok=True)
        _csv(outdir / "internal_holdout_predictions.csv", internal_rows)
        _csv(outdir / "counterfactual_predictions.csv", counterfactual_rows)
        external_rows = _prediction_rows(
            actual_delta, predicted_delta, disagreement,
            [{"scenario_id": m["scenario_id"], "step": m["step"]}
             for m in external_meta], quantiles, total_std)
        for i,row in enumerate(external_rows):
            row.update(actual_next_power_norm=float(next_states[i,2]),actual_interval_mean_power_norm=float(interval_power[i]),predicted_interval_mean_power_norm=float(pred_interval[i]),actual_reward_kwh=float(rewards[i]),predicted_reward_kwh=float(pred_rewards[i]))
        _csv(outdir / "external_on_policy_predictions.csv", external_rows)
        summary = {
            "validation_schema": 5,
            "clock_contract": CLOCK.contract(),
            "model_status":"fitted",
            "states_per_scenario":int(args.states_per_scenario),
            "hierarchical_diagnostic_samples":128,
            "feasibility_policy":"diagnostic only; cell_min=-60 C, GHI residual allowance=200 W/m2, rho_max=1; not guaranteed support bounds",
            "checkpoint": str(checkpoint_path),
            "loaded_policies":{"mbpo":{"sha256":loaded_sha,"seed":seed,"epoch":int(ckpt["epoch"])}},
            "seed": seed,
            "scenario_protocol_sha256": split["protocol_sha256"],
            "validation_scenario_ids": scenario_ids,
            "validation_realization_id": int(args.realization_id),
            "weather_uncertainty": uncertainty_spec,
            "model_architecture": {
                "num_models": m.num_models, "num_elites": m.num_elites,
                "hidden_dim": m.hidden_dim, "rollout_length": m.rollout_length,
            },
            "internal_whole_day_holdout": internal_metrics,
            "external_on_policy_one_step": external_metrics,
            "counterfactual_action_test": counterfactual_metrics,
            "training_synthetic_data_accounting": training_generation,
            "interpretation": [
                "Internal whole-day holdout rows are used for early stopping and elite selection (and optional GJS calibration); they are model-selection/calibration data, not an untouched final test.",
                "External on-policy metrics use the separate policy-validation day partition and are the primary independent one-step generalization check; final test days remain reserved for final policy evaluation.",
                "Counterfactual tests replay the same policy prefix under an identical fixed weather realization, then execute alternative actions in the real simulator.",
                "The model predicts normalized DNI, DHI, and boundary PV-power deltas plus interval-average power; orientation, solar ephemeris and remaining horizon are reconstructed by the structured fake environment.",
                "Hierarchical predictive intervals are clipped descriptive diagnostics; accepted_support_stochastic_distribution separately evaluates raw draws after the production support/uncertainty rejection rules. Neither is a formal probabilistic guarantee. Ensemble disagreement remains the deterministic plug-in diagnostic.",
                "This validates one-step prediction and action-conditioned reward reconstruction, not long-horizon free-running model accuracy.",
            ],
        }
        (outdir / "model_validation_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        _render_plots(outdir, external_rows, counterfactual_rows)
        return summary
    finally:
        env.close()


def _render_plots(outdir: Path, external_rows: list[dict], counterfactual_rows: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for channel, actual_key, predicted_key, label in (
        ("dni", "actual_delta_dni_norm", "predicted_delta_dni_norm", "DNI normalized delta"),
        ("dhi", "actual_delta_dhi_norm", "predicted_delta_dhi_norm", "DHI normalized delta"),
        ("power", "actual_delta_power_norm", "predicted_delta_power_norm", "Boundary power normalized delta"),
        ("interval_power", "actual_delta_interval_mean_power_norm", "predicted_delta_interval_mean_power_norm", "Interval mean power minus initial power (normalized)"),
    ):
        actual = np.asarray([float(r[actual_key]) for r in external_rows])
        predicted = np.asarray([float(r[predicted_key]) for r in external_rows])
        fig, ax = plt.subplots(figsize=(5.5, 5.0))
        ax.scatter(actual, predicted, s=9, alpha=0.35)
        lim = max(float(np.max(np.abs(actual))), float(np.max(np.abs(predicted))), 1e-6)
        ax.plot([-lim, lim], [-lim, lim], linestyle="--", linewidth=1)
        ax.set(xlabel=f"Actual {label}", ylabel=f"Predicted {label}",
               title=f"External held-out {channel.upper()} prediction")
        ax.grid(alpha=0.2); fig.tight_layout()
        fig.savefig(outdir / f"external_{channel}_predicted_vs_actual.png", dpi=170)
        plt.close(fig)
    if counterfactual_rows:
        errors = np.asarray([float(r["power_error_norm"]) for r in counterfactual_rows])
        uncertainty = np.asarray([float(r["normalized_epistemic_disagreement"]) for r in counterfactual_rows])
        fig, ax = plt.subplots(figsize=(7, 4.8))
        ax.scatter(uncertainty, np.abs(errors), s=18, alpha=0.45)
        ax.set(xlabel="Normalized ensemble disagreement", ylabel="Absolute counterfactual power error",
               title="Counterfactual error versus ensemble disagreement")
        ax.grid(alpha=0.2); fig.tight_layout()
        fig.savefig(outdir / "counterfactual_error_vs_disagreement.png", dpi=170)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--expected-seed", type=int)
    parser.add_argument("--expected-epoch", type=int)
    parser.add_argument("--expected-sha")
    parser.add_argument("--checkpoint", default=None,
                        help="Trusted checkpoint; defaults to RUN_DIR/latest.pt")
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-scenarios", type=int, default=None)
    parser.add_argument("--states-per-scenario", type=int, default=6)
    parser.add_argument("--uncertainty-spec", default=None,
                        help="Use the same uncertainty assumptions as MC-trained MBPO")
    parser.add_argument("--realization-id", type=int, default=0,
                        help="Frozen weather realization for exact counterfactual replay")
    parser.add_argument("--model-epochs", type=int, default=None)
    parser.add_argument("--model-max-train-samples", type=int, default=None)
    parser.add_argument("--power-model", choices=("legacy", "pvwatts_sapm"), default="pvwatts_sapm")
    parser.add_argument("--wind-reference-height-m", type=float, default=2.0)
    parser.add_argument("--gamma-pdc", type=float, default=-0.004)
    parser.add_argument("--sapm-mount", default="open_rack_glass_polymer")
    parser.add_argument("--wind-powerlaw-exponent", type=float, default=0.14)
    args = parser.parse_args()
    if args.realization_id < 0:
        parser.error("realization-id must be nonnegative")
    if args.states_per_scenario < 1:
        parser.error("--states-per-scenario must be positive")
    run_dir = Path(args.run_dir)
    if args.checkpoint is None:
        args.checkpoint = str(run_dir / "latest.pt")
    if args.outdir is None:
        args.outdir = str(run_dir / "model_validation")
    summary = run_validation(args)
    print("Model validation written to:", args.outdir)
    if summary["model_status"]=="unfitted":
        print("Model diagnostics unavailable: unfitted ensemble; physical policy retained.")
        return
    print("External on-policy power RMSE:",
          summary["external_on_policy_one_step"]["power_norm"]["rmse"])
    print("Counterfactual power RMSE:", summary["counterfactual_action_test"]["power_rmse_norm"])


if __name__ == "__main__":
    main()
