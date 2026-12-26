"""Diagnostics separated from fixed-validation sample efficiency."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .common import Figures,save_csv,style,line,sha,read_json,plt
from .statistics import check_close,finite
from .motion_diagnostics import render_fit_history, render_probabilistic_gate



def q_diagnostics(critic, observations, actions):
    """Describe complete Q values and, when present, their two learned heads."""
    import torch
    from SB3_workspace.policy import DuelingMotionCritic

    result = {}
    with torch.no_grad():
        if isinstance(critic, DuelingMotionCritic):
            components = critic.components(observations, actions)
            estimates = []
            for i, (value, advantage) in enumerate(components, 1):
                if not torch.isfinite(value).all() or not torch.isfinite(advantage).all():
                    raise FloatingPointError("Nonfinite dueling critic component")
                estimates.append(value + advantage)
                result.update({
                    f"q{i}_state_value_mean": float(value.mean()),
                    f"q{i}_advantage_mean": float(advantage.mean()),
                    f"q{i}_mean_abs_advantage": float(advantage.abs().mean()),
                })
            q1, q2 = estimates
            result["advantage_reference"] = "weighted quadrature mean over feasible executed motions"
        else:
            q1, q2 = critic(observations, actions)
        if not torch.isfinite(q1).all() or not torch.isfinite(q2).all():
            raise FloatingPointError("Nonfinite final-checkpoint twin-Q diagnostic")
        result.update(mean_abs_q_disagreement=float((q1-q2).abs().mean()),
                      q1_mean=float(q1.mean()),q2_mean=float(q2.mean()))
    return result


def _final_checkpoint_q_disagreement(cfg, seeds, root):
    """Measure Q1−Q2 disagreement on frozen validation policy states.

    This is a final-checkpoint diagnostic, not a historical training-time trace.
    It avoids changing the immutable SB3 training/runtime source.
    """
    import importlib
    import torch
    from PV_experiments.core import run_path, read_json
    from PV_experiments.representation.trajectories import load_physics_config
    from SAC_workspace.src.environment.environment import SACEnvironment
    mc = importlib.import_module("MBPO_workspace.workflows.09_monte_carlo_evaluate")
    from PV_experiments.single_day import evaluate
    phys = load_physics_config(cfg, root)
    rows = []
    for seed in seeds:
        run = run_path(cfg, "sac", seed, root)
        meta = read_json(run/"run_metadata.json")
        split = read_json(run/"scenario_split.json")
        agent = mc.load_policy(
            phys, "sac", run/"latest.pt", cfg["device"],
            expected_protocol_sha256=split["protocol_sha256"],
            expected_seed=seed, expected_epoch=cfg["epochs"],
            expected_sha=meta["final_checkpoint_sha256"])
        env = SACEnvironment(phys.sac.eval_env)
        try:
            for sid in split["validation_ids"]:
                _, _, states = evaluate(env, agent, sid, 0, "sac", trace=True)
                if len(states) != env.horizon:
                    raise ValueError(f"{sid}: incomplete final-checkpoint Q diagnostic states")
                observations = np.stack([row[0] for row in states]).astype(np.float32)
                actions = np.stack([row[1] for row in states]).astype(np.float32)
                diagnostics = q_diagnostics(
                    agent.model.critic,
                    torch.as_tensor(observations, dtype=torch.float32, device=agent.model.device),
                    torch.as_tensor(actions, dtype=torch.float32, device=agent.model.device))
                rows.append(dict(seed=int(seed),scenario_id=str(sid),
                    **diagnostics, n_policy_steps=int(len(actions)),
                    units="SB3 scaled reward units; final checkpoint on deterministic validation states"))
        finally:
            env.close()
    return pd.DataFrame(rows)


def render_sac_optimizer_health(cfg,frames,seeds,root,figs,out):
    metrics = (
        ("entropy", "Policy entropy (nats)"),
        ("actor_std", "Mean pre-tanh actor standard deviation"),
        ("q_disagreement", "Mean absolute twin-Q disagreement"),
        ("actor_grad_norm", "Actor global gradient L2 norm"),
        ("critic_grad_norm", "Critic global gradient L2 norm"),
        ("q_mean", "Mean minimum twin-Q value"),
        ("target_mean", "Mean entropy-adjusted Bellman target"),
    )
    paired = cfg.get("sac_variant") in ("paired", "both")
    if paired:
        metrics += (("paired_gain", "TD contrast MSE gain over zero"),)
        records = []
        frames = dict(frames)
        for seed in seeds:
            f = frames["sac", seed].copy()
            f["paired_gain"] = f.paired_zero_mse - f.paired_mse
            frames["sac", seed] = f
            records.append(f[["epoch", "env_steps", "paired_branches", "paired_updates",
                              "paired_mse", "paired_zero_mse", "paired_gain"]].assign(seed=seed))
        save_csv(out, "paired_td_diagnostics.csv", pd.concat(records, ignore_index=True))
    fig, axes = plt.subplots(4, 2, figsize=(11, 12), sharex=True)
    rows = []
    for ax, (field, label) in zip(axes.flat, metrics):
        curves, steps = [], None
        for seed in seeds:
            frame = frames["sac", seed]
            raw = pd.to_numeric(frame[field], errors="raise") if field in frame else pd.Series(np.nan,index=frame.index)
            values = raw.rolling(25, min_periods=1).mean().where(raw.notna()).to_numpy(float)
            x = finite(frame.env_steps)
            if steps is None:
                steps = x
            elif not np.array_equal(steps, x):
                raise ValueError("SAC diagnostic step grids differ across seeds")
            curves.append(values)
            rows.extend(dict(seed=int(seed), env_steps=int(t), metric=field,
                             trailing_mean=float(v) if np.isfinite(v) else np.nan)
                        for t, v in zip(x, values))
        if curves and np.isfinite(np.stack(curves)).all(axis=0).any():
            matrix = np.stack(curves)
            valid = np.isfinite(matrix).all(axis=0)
            mean = matrix[:, valid].mean(axis=0)
            sd = matrix[:, valid].std(axis=0, ddof=1) if matrix.shape[0] > 1 else None
            full_mean = np.full(len(steps), np.nan)
            full_mean[valid] = mean
            line(ax, steps, full_mean, "sac")
            if sd is not None:
                full_sd = np.full(len(steps), np.nan)
                full_sd[valid] = sd
                ax.fill_between(steps, full_mean-full_sd, full_mean+full_sd, alpha=.12, color="#0072B2")
            ax.legend(fontsize=7)
        else:
            message = ("See final-checkpoint Q diagnostic" if field == "q_disagreement"
                       else "No common finite observations across all seeds")
            ax.text(.5, .5, message,
                    transform=ax.transAxes, ha="center", va="center")
        ax.set_ylabel(label)
        style(ax)
    axes[-1, 0].set_xlabel("Real simulator transitions")
    if paired:
        axes[-1, 1].axhline(0, color="gray", linewidth=.8)
        axes[-1, 1].set_xlabel("Real simulator transitions")
    else:
        axes[-1, 1].set_visible(False)
    save_csv(out, "training_optimizer_health.csv", rows or [
        dict(seed=int(seed), env_steps=np.nan, metric="unavailable", trailing_mean=np.nan)
        for seed in seeds])
    figs.save(fig, "T03_sac_optimizer_health",
              "Are entropy, actor scale, twin critics and optimization gradients healthy?",
              "25-episode trailing means within seed, then mean ± sample SD across training seeds. Where present, contrast gain uses training TD targets. Positive values beat the zero-gap predictor.",
              "episodes.csv")

    qframe = _final_checkpoint_q_disagreement(cfg,seeds,root)
    save_csv(out,"final_checkpoint_q_disagreement.csv",qframe)
    fig, ax = plt.subplots(figsize=(9,4.8))
    for seed, block in qframe.groupby("seed"):
        block = block.sort_values("scenario_id")
        ax.plot(np.arange(len(block)),block.mean_abs_q_disagreement,marker="o",
                label=f"Seed {seed}")
    ax.set(xlabel="Frozen validation day index",
           ylabel="Mean |Q1 − Q2| (SB3 scaled reward units)")
    style(ax);ax.legend()
    figs.save(fig,"T04_final_checkpoint_q_disagreement",
        "How far apart are the twin critics on final-checkpoint validation trajectories?",
        "Per-day mean absolute Q1−Q2 over deterministic policy states. This is explicitly a final-checkpoint diagnostic, not a reconstructed training-time curve.",
        "final_checkpoint_q_disagreement.csv")


def raw_training_report(frames,seeds,fields,figs,out):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Need distinct training seeds")
    grid = finite(frames["sac", seeds[0]].env_steps)
    if np.any(np.diff(grid) <= 0) or any(not np.array_equal(grid, finite(frames["sac", seed].env_steps)) for seed in seeds):
        raise ValueError("Raw diagnostic step grids differ or are nonmonotone")
    rows=[]; summaries=[]
    for field in fields:
        fig,ax=plt.subplots(figsize=(9,4.5)); curves=[]
        for seed in seeds:
            f=frames['sac',seed]; x=finite(f.env_steps)
            v=pd.to_numeric(f[field],errors='raise').to_numpy(float) if field in f else np.full(len(x),np.nan)
            if np.isinf(v).any():raise ValueError('Infinite raw training diagnostic')
            curves.append(v);ax.plot(x,v,lw=.6,alpha=.35,label=f'Seed {seed}')
            rows.extend(dict(seed=seed,env_steps=int(t),metric=field,value=y) for t,y in zip(x,v))
        a=np.stack(curves); valid=np.isfinite(a).all(0); mu=np.full(len(x),np.nan); sd=mu.copy()
        mu[valid]=a[:,valid].mean(0)
        if len(seeds)>1:sd[valid]=a[:,valid].std(0,ddof=1)
        ax.plot(x,mu,color='black',lw=1,label='All-seed mean')
        if len(seeds)>1:ax.fill_between(x,mu-sd,mu+sd,color='black',alpha=.15,label='± sample seed SD')
        summaries.extend(dict(env_steps=int(t),metric=field,mean=m,seed_sd=d,n_available=int(n),n_planned=len(seeds)) for t,m,d,n in zip(x,mu,sd,np.isfinite(a).sum(0)))
        labels = {'return_kwh':'Episode net energy (kWh)', 'entropy':'Policy entropy (nats)', 'actor_std':'Pre-tanh actor SD', 'q_disagreement':'Mean absolute twin-Q difference (scaled reward units)', 'q_mean':'Mean minimum Q (scaled reward units)', 'target_mean':'Mean Bellman target (scaled reward units)', 'actor_grad_norm':'Actor gradient L2 norm', 'critic_grad_norm':'Critic gradient L2 norm'}
        if not np.isfinite(a).any():
            ax.text(.5,.5,'Not logged or no optimizer observations',transform=ax.transAxes,ha='center')
        ax.set(xlabel='Real simulator transitions',ylabel=labels.get(field,field.replace('_',' ')));style(ax);ax.legend(fontsize=7)
        figs.save(fig,'raw_'+field,'Unsmoothed episode-level training diagnostic','Individual seeds and all-seed mean ± sample SD; gaps retained; different training dates, not controlled evaluation.','raw_training_by_seed.csv')
    save_csv(out,'raw_training_by_seed.csv',rows);save_csv(out,'raw_training_summary.csv',summaries)


def render_training(cfg,seeds,root,out):
    from PV_experiments.core import run_path
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Need distinct training seeds')
    figs=Figures(out); frames={}; sources={}; warmups=set()
    algorithms=cfg.get('algorithms',['sac','mbpo'])
    for alg in algorithms:
        for seed in seeds:
            p=run_path(cfg,alg,seed,root)/'episodes.csv'; f=pd.read_csv(p); steps=finite(f.env_steps); meta=read_json(p.parent/'run_metadata.json')
            if len(f)!=cfg['epochs'] or not np.array_equal(steps,np.arange(1,len(f)+1)*meta['horizon']) or steps[-1]!=meta['final_env_steps']:raise ValueError(f'Incomplete training history: {p}')
            check_close(f.gross_energy_kwh-f.movement_cost_kwh,f.return_kwh,'Training episode energy accounting')
            u=finite(f.updates); changed=np.diff(np.r_[0,u])>0
            if np.any(np.diff(np.r_[0,u])<0):raise ValueError('Decreasing optimizer update counter')
            finite(f.alpha)
            if changed.any():finite(f.loc[changed,['critic_loss','actor_loss']])
            config_path=p.parent/'config.json'; saved=read_json(config_path); shared=saved if alg=='sac' else saved['sac']; warmups.add(int(shared['algo']['start_steps']))
            frames[alg,seed]=f; sources[f'{alg}_seed{seed}/episodes.csv']=sha(p);sources[f'{alg}_seed{seed}/config.json']=sha(config_path)
    if len(warmups)!=1 or min(warmups)<0:raise ValueError('Inconsistent warm-up configuration')
    warmup=next(iter(warmups))
    from .common import write_json
    statuses=[dict(algorithm=a,seed=int(s),real_transitions=int(f.env_steps.iloc[-1]),
                   optimizer_updates=int(f.updates.iloc[-1]),warmup_steps=warmup,
                   status='optimized' if f.updates.iloc[-1]>0 else 'warmup_only')
              for (a,s),f in frames.items()]
    write_json(out/'optimizer_status.json',dict(runs=statuses, note='Training logs report entropy, pre-tanh actor SD and gradient norms. Twin-Q disagreement on validation states is a separate final-checkpoint diagnostic. Critic loss is the native SAC loss. Paired TD loss, when used, is reported separately.'))
    no_updates=all(r['optimizer_updates']==0 for r in statuses)
    # Training trajectories can use different days: diagnostic, never controlled performance curve.
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True); stats=[]
    for ax,field in zip(axes.flat,('return_kwh','critic_loss','actor_loss','alpha')):
        for alg in algorithms:
            a=np.stack([frames[alg,s][field].rolling(25,min_periods=1).mean().to_numpy() for s in seeds]); valid=np.isfinite(a).all(axis=0);steps=frames[alg,seeds[0]].env_steps.to_numpy(); mu=a[:,valid].mean(axis=0);sd=a[:,valid].std(axis=0,ddof=1) if len(seeds)>1 else None
            full_mu=np.full(len(steps),np.nan); full_mu[valid]=mu
            line(ax,steps,full_mu,alg)
            if sd is not None:
                full_sd=np.full(len(steps),np.nan); full_sd[valid]=sd
                ax.fill_between(steps,full_mu-full_sd,full_mu+full_sd,alpha=.12)
            stats.extend(dict(algorithm=alg,field=field,env_steps=int(t),mean=v,sd_seed_means=(sd[i] if sd is not None else np.nan)) for i,(t,v) in enumerate(zip(steps[valid],mu)))
        if 0<warmup<=steps[-1]:ax.axvline(warmup,color='k',ls=':',lw=.9,label=f'Warm-up end ({warmup:,})' if field=='return_kwh' else '_nolegend_')
        ax.set_ylabel(field.replace('_',' '));style(ax)
        if no_updates and field in ('critic_loss','actor_loss'):
            ax.text(.5,.5,'No optimizer updates — warm-up only',transform=ax.transAxes,ha='center',va='center')
        if no_updates and field=='alpha':
            ax.set_title('Initial entropy coefficient (not optimized)')
    axes[0,0].legend();axes[-1,0].set_xlabel('Real simulator transitions');axes[-1,1].set_xlabel('Real simulator transitions');save_csv(out,'training_diagnostics.csv',stats);fig.suptitle(('Warm-up only: ' if no_updates else '')+'25-episode trailing means' + (' ± sample seed SD' if len(seeds)>1 else ' — one seed'));figs.save(fig,'T01_optimizer_diagnostics','Are optimization and exploratory returns behaving plausibly?','25-episode rolling means within seed, then sample SD across seed curves; only common finite points. Warm-up boundary from saved configuration; loss smoothing is an episode-level average, not update-weighted. Different sampled days; not policy evaluation. Missing losses before optimization are not zero.','episodes.csv')
    if algorithms==['sac']:
        raw_fields=['return_kwh','critic_loss','actor_loss','alpha','entropy','actor_std','q_disagreement','actor_grad_norm','critic_grad_norm','q_mean','target_mean']
        if all('q_disagreement' not in frames['sac', s] for s in seeds):
            raw_fields.remove('q_disagreement')
        raw_training_report(frames,seeds,raw_fields,figs,out)
        render_sac_optimizer_health(cfg, frames, seeds, root, figs, out)
        figs.finish();return sources
    fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True); rows=[]
    for seed in seeds:
        f=frames['mbpo',seed]; attempt=finite(f.synthetic_attempted);accepted=finite(f.synthetic_accepted);rejected=finite(f.synthetic_rejected);used=finite(f.synthetic_samples_used);real=finite(f.real_samples_used)
        check_close(attempt,accepted+rejected,'Synthetic attempted = accepted + rejected')
        if min(attempt.min(),accepted.min(),rejected.min(),used.min(),real.min())<0:raise ValueError('Negative replay accounting')
        den=np.cumsum(used+real); frac=np.divide(np.cumsum(used),den,out=np.full_like(den,np.nan,dtype=float),where=den>0)
        axes[0].plot(f.env_steps,np.cumsum(accepted),label=f'Seed {seed}');axes[0].plot(f.env_steps,np.cumsum(used),ls='--',color=axes[0].lines[-1].get_color());axes[1].plot(f.env_steps,frac,label=f'Seed {seed}')
        rows.extend(dict(seed=seed,env_steps=int(t),cumulative_attempted=a,cumulative_accepted=b,cumulative_rejected=c,cumulative_synthetic_batch_draws=d,cumulative_real_batch_draws=e,synthetic_batch_fraction=g) for t,a,b,c,d,e,g in zip(f.env_steps,np.cumsum(attempt),np.cumsum(accepted),np.cumsum(rejected),np.cumsum(used),np.cumsum(real),frac))
    if no_updates:axes[1].text(.5,.5,'No optimizer batches — fraction undefined',transform=axes[1].transAxes,ha='center',va='center')
    axes[0].set_ylabel('Cumulative count\nsolid: accepted; dashed: sampled');axes[1].set(xlabel='Real simulator transitions',ylabel='Synthetic fraction of batch draws');axes[0].legend();style(axes[0]);style(axes[1]);save_csv(out,'synthetic_replay_usage.csv',rows);figs.save(fig,'T02_model_replay_use','Are imagined transitions actually used in actor/critic batches?','Per-seed cumulative counts; repeated replay draws are not unique transitions.','MBPO episodes.csv')
    render_fit_history(frames,seeds,figs,out)
    render_probabilistic_gate(frames,seeds,figs,out)
    figs.finish();return sources


def render_learning(cfg,seeds,root,out):
    from PV_experiments.core import run_path
    if cfg.get('algorithms')==['sac']:
        return render_sac_learning(cfg,seeds,root,out)
    from MBPO_workspace.src.sample_complexity import analyze_sample_complexity
    import tempfile,shutil
    from pathlib import Path
    if len(seeds)<2:raise ValueError('Learning comparison requires at least two paired training seeds')
    # Reuse the audited estimator; retain its numerical outputs, not its duplicate figures.
    with tempfile.TemporaryDirectory(prefix='pv_estimator_') as tmp:
        result=analyze_sample_complexity([run_path(cfg,'sac',s,root) for s in seeds],[run_path(cfg,'mbpo',s,root) for s in seeds],tmp)
        for p in Path(tmp).iterdir():
            if p.suffix in ('.csv','.json'):shutil.copyfile(p,out/p.name)
    figs=Figures(out)
    d=pd.read_csv(out/'learning_curve_descriptive_sd.csv'); diff=pd.read_csv(out/'paired_difference_descriptive_sd.csv');target=result['target_kwh_per_episode']
    fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
    for alg in ('sac','mbpo'):
        g=d[d.algorithm==alg].sort_values('env_steps');line(axes[0],g.env_steps.to_numpy(),g.mean_net_energy_kwh.to_numpy(),alg,g.sd_across_training_seed_means_kwh.to_numpy())
    axes[0].axhline(target,color='k',ls='--',lw=.9,label='Predefined target');axes[0].legend();axes[0].set_ylabel('Mean validation net energy (kWh/episode)')
    diff=diff.sort_values('env_steps');x=diff.env_steps.to_numpy();y=diff.mean_difference_net_energy_kwh.to_numpy();sd=diff.sd_across_paired_training_seed_means_kwh.to_numpy();axes[1].plot(x,y,color='#009E73');axes[1].fill_between(x,y-sd,y+sd,color='#009E73',alpha=.15);axes[1].axhline(0,color='k',ls='--',lw=.8);axes[1].set(xlabel='Real PV simulator transitions',ylabel='MBPO − SAC (kWh/day)')
    for ax in axes:style(ax)
    figs.save(fig,'L01_learning_efficiency','Which method learns a useful policy after fewer simulator interactions?','Mean ± sample SD of training-seed means on the same frozen validation days and realization 0. Paired difference formed before averaging.','learning_curve_descriptive_sd.csv and paired_difference_descriptive_sd.csv')
    df=pd.read_csv(out/'sample_complexity_by_seed.csv');fig,ax=plt.subplots(figsize=(8,4.5))
    for alg,marker,offset in [('sac','o',-.08),('mbpo','s',.08)]:
        g=df[df.algorithm==alg];hit=g.reached_target.astype(str).str.lower()=='true';ax.scatter(g.loc[hit,'seed']+offset,g.loc[hit,'real_env_steps_to_target'],marker=marker,label=alg.upper()+' reached');ax.scatter(g.loc[~hit,'seed']+offset,g.loc[~hit,'last_evaluated_env_steps'],marker='^',facecolors='none',edgecolors='k',label=alg.upper()+' not reached (budget)')
    ax.set(xlabel='Training seed',ylabel='Real transitions',xticks=seeds);ax.legend(fontsize=8);style(ax);figs.save(fig,'L02_target_with_censoring','How many real simulator steps are required, including runs that never reach target?','Confirmed attainment (end of sustained sequence); open triangles mark last evaluated budget, not reaching time.','sample_complexity_by_seed.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4.4)); compute=pd.read_csv(out/'computational_cost_by_seed.csv')
    for ax,table,field,label in [(axes[0],df,'auc_mean_net_kwh_per_episode','Mean learning-curve AUC (kWh/day)'),(axes[1],compute,'measured_training_plus_evaluation_seconds','Logged training + evaluation time (s)')]:
        q=table.pivot(index='seed',columns='algorithm',values=field).loc[seeds,['sac','mbpo']];finite(q.to_numpy())
        for seed,row in q.iterrows():ax.plot([0,1],row.to_numpy(),marker='o',alpha=.55,label=f'Seed {seed}')
        ax.set(xticks=[0,1],xticklabels=['SAC','MBPO'],ylabel=label);style(ax)
    axes[1].legend(fontsize=7);figs.save(fig,'L03_auc_and_computational_cost','Is improved sample efficiency accompanied by greater computational cost?','Paired seed values; normalized AUC over common measured interaction range. Time excludes unlogged startup and reference construction.','sample_complexity_by_seed.csv and computational_cost_by_seed.csv')
    figs.finish()
    from .common import write_json
    write_json(out/'learning_report_notes.json',dict(note='Original estimator CSVs and report.json retained unchanged; its legacy figure paths in report.json are not exported. Canonical plots are listed in figure_manifest.json. Bootstrap intervals are retained as numerical sensitivity intervals, not presented as calibrated confidence bands.'))
    sources={}
    for alg in ('sac','mbpo'):
        for seed in seeds:
            p=run_path(cfg,alg,seed,root)
            for file in ('run_metadata.json','scenario_split.json','episodes.csv','periodic_evaluation/evaluations.csv','periodic_evaluation/evaluation_days.csv','periodic_evaluation/evaluation_references.csv'):sources[f'{alg}_seed{seed}/{file}']=sha(p/file)
    return sources


def validated_learning_means(frame,daily,days,seed):
    """Recompute checkpoint means from the already sealed per-date records."""
    if len(set(days))!=len(days) or not days or frame.epoch.duplicated().any() or set(frame.epoch)!=set(daily.epoch):
        raise ValueError('Invalid validation checkpoint/date grid')
    result=[]
    blocks = dict(tuple(daily.groupby('epoch', sort=False)))
    for row in frame.itertuples(index=False):
        block=blocks[row.epoch]
        if sorted(block.scenario_id)!=days or not (block.seed==seed).all() or not (block.algorithm=='sac').all() or not (block.env_steps==row.env_steps).all():
            raise ValueError('Validation checkpoint day/identity mismatch')
        v=finite(block.net_energy_kwh); g=finite(block.gross_energy_kwh); m=finite(block.movement_cost_kwh)
        check_close(g-m,v,'Checkpoint energy accounting')
        if row.n_scenarios!=len(days):raise ValueError('Checkpoint scenario count mismatch')
        for actual,recorded in ((v.mean(),row.mean_net_energy_kwh),(g.mean(),row.mean_gross_energy_kwh),(m.mean(),row.mean_movement_cost_kwh),(np.median(v),row.median_net_energy_kwh),(v.std(ddof=1) if len(v)>1 else 0.,row.sd_net_energy_kwh)):
            if not np.isclose(actual,recorded,rtol=1e-8,atol=1e-10):raise ValueError('Checkpoint aggregate mismatch')
        result.append(v.mean())
    return np.asarray(result)


def render_sac_learning(cfg,seeds,root,out):
    """Frozen validation draw-zero learning curves, no paired MBPO assumption."""
    from PV_experiments.core import run_path
    if not seeds or len(set(seeds))!=len(seeds):raise ValueError('Need distinct training seeds')
    figs=Figures(out);frames=[];refs=[];sources={};grid=None; reference_days=None; reference_values=None; by_seed=[]
    for seed in seeds:
        run=run_path(cfg,'sac',seed,root);p=run/'periodic_evaluation'
        frame=pd.read_csv(p/'evaluations.csv');ref=pd.read_csv(p/'evaluation_references.csv')
        meta=read_json(run/'run_metadata.json')
        if frame.empty or frame.env_steps.iloc[-1]!=meta['final_env_steps'] or not (frame.seed==seed).all() or not (frame.algorithm=='sac').all() or frame.env_steps.duplicated().any():raise ValueError('Invalid sealed validation curve')
        x=finite(frame.env_steps);values=finite(frame.mean_net_energy_kwh)
        if np.any(np.diff(x)<=0):raise ValueError('Non-monotone validation step grid')
        if grid is None:grid=x
        elif not np.array_equal(grid,x):raise ValueError('Training seeds use different validation grids')
        if set(ref.scenario_id)!=set(meta['validation_scenario_ids']) or ref.scenario_id.duplicated().any():raise ValueError('Reference validation days differ')
        days=sorted(meta['validation_scenario_ids'])
        ref=ref.set_index('scenario_id').loc[days]
        fields=[f'{prefix}_{field}' for prefix in ('fixed','dual_axis') for field in ('gross_energy_kwh','movement_cost_kwh','net_energy_kwh')]
        rv=finite(ref[fields].to_numpy())
        check_close(rv[:,0]-rv[:,1],rv[:,2],'Fixed reference energy accounting')
        check_close(rv[:,3]-rv[:,4],rv[:,5],'Astronomical reference energy accounting')
        if reference_days is None:reference_days=days;reference_values=rv
        elif days!=reference_days or not np.allclose(rv,reference_values,rtol=0,atol=1e-9):raise ValueError('Per-date validation references differ across seeds')
        daily=pd.read_csv(p/'evaluation_days.csv')
        values=validated_learning_means(frame,daily,days,seed)
        refs.append([rv[:,2].mean(),rv[:,5].mean()]);frames.append(values)
        by_seed.extend(dict(seed=seed,env_steps=int(t),mean_net_energy_kwh=v) for t,v in zip(x,values))
        for f in ('evaluations.csv','evaluation_references.csv','evaluation_days.csv'):sources[f'sac_seed{seed}/{f}']=sha(p/f)
    ref=np.asarray(refs)
    if not np.allclose(ref,ref[0],rtol=0,atol=1e-9):raise ValueError('Fixed validation references differ across training seeds')
    a=np.stack(frames);mean=a.mean(axis=0);sd=a.std(axis=0,ddof=1) if len(seeds)>1 else None
    fig,ax=plt.subplots(figsize=(8,4.8))
    for seed,values in zip(seeds,a):ax.plot(grid,values,alpha=.35,lw=.7,label=f'Seed {seed}')
    line(ax,grid,mean,'sac',sd)
    save_csv(out,'sac_validation_learning_by_seed.csv',by_seed)
    ax.axhline(ref[0,0],label='Fixed (draw 0)',ls=':',color='0.4');ax.axhline(ref[0,1],label='Astronomical (draw 0)',ls='--',color='0.2')
    ax.set(xlabel='Real simulator transitions',ylabel='Mean validation net energy (kWh/episode)');style(ax);ax.legend()
    save_csv(out,'sac_validation_learning.csv',dict(env_steps=grid,mean_net_energy_kwh=mean,sd_seed_means_kwh=sd if sd is not None else np.full_like(mean,np.nan),fixed_net_kwh=np.full_like(mean,ref[0,0]),astronomical_net_kwh=np.full_like(mean,ref[0,1])))
    figs.save(fig,'L01_sac_validation_learning','Does the deterministic policy improve on the same held-out days?','Equal fixed validation days, realization zero; mean across training seeds, sample SD if multiple seeds. No test tuning or MBPO comparison.','periodic_evaluation/evaluations.csv and evaluation_references.csv');figs.finish();return sources


def render_model(cfg,seeds,root,out,realization=0):
    from PV_experiments.evaluate import evaluation_output,_provenance,_require_matching_provenance,_verify_model_validation_summary
    from PV_experiments.core import run_path
    figs=Figures(out); rows=[];cf=[];sources={}; control_rows=[]; status=[]
    for seed in seeds:
        path=evaluation_output(cfg,'model',seed,root)/f'realization{realization}';identity=_provenance(cfg,'model',seed,root,realization_id=realization);_require_matching_provenance(path,identity);_verify_model_validation_summary(path/'model_validation_summary.json',cfg,seed,realization,identity['scenario_protocol_sha256'],root)
        d=read_json(path/'model_validation_summary.json')
        status.append(dict(seed=seed,model_status=d['model_status'],synthetic_samples_used=d['training_synthetic_data_accounting']['synthetic_samples_used']))
        if d['model_status']=='unfitted':
            for fn in ('model_validation_summary.json','manager_provenance.json'):sources[f'seed{seed}/{fn}']=sha(path/fn)
            continue
        p=path/'external_on_policy_predictions.csv';f=pd.read_csv(p,float_precision='round_trip')
        control_rows.append(dict(seed=seed,**d['counterfactual_action_test'],**{'train_'+k:v for k,v in d['training_synthetic_data_accounting'].items() if isinstance(v,(int,float)) or v is None}))
        if set(d['validation_scenario_ids'])!=set(read_json(run_path(cfg,'mbpo',seed,root)/'scenario_split.json')['validation_ids']):raise ValueError('Model diagnostics do not cover the frozen validation partition')
        if set(f.scenario_id.astype(str))!=set(d['validation_scenario_ids']) or f.duplicated(['scenario_id','step']).any() or not (f.groupby('scenario_id').step.apply(lambda x:set(x)==set(range(195)))).all():raise ValueError('Incomplete model validation trajectories')
        for ch in ('dni_norm','dhi_norm','power_norm','interval_mean_power_norm'):
            a=finite(f[f'actual_delta_{ch}']); b=finite(f[f'predicted_delta_{ch}']);rmse=float(np.sqrt(np.mean((b-a)**2)));base=float(np.sqrt(np.mean(a*a))); m=d['external_on_policy_one_step'][ch];check_close([rmse,base],[m['rmse'],m['persistence_rmse']],'Model prediction RMSE')
            rows.append(dict(seed=seed,channel=ch,rmse=rmse,persistence_rmse=base,bias=m['bias'],coverage90=m['coverage_90'],coverage95=m['coverage_95']))
        p2=path/'counterfactual_predictions.csv';ff=pd.read_csv(p2);
        if set(ff.scenario_id.astype(str))!=set(d['validation_scenario_ids']) or ff.duplicated(['scenario_id','step','action_type']).any() or len(ff)!=d['counterfactual_action_test']['n_counterfactual_transitions']:raise ValueError('Incomplete counterfactual validation grid')
        err=finite(ff.reward_error_kwh);check_close([np.sqrt(np.mean(err**2))],[d['counterfactual_action_test']['reward_rmse_kwh']],'Counterfactual reward RMSE');ff['seed']=seed;cf.append(ff)
        for fn in ('model_validation_summary.json','external_on_policy_predictions.csv','counterfactual_predictions.csv','manager_provenance.json'):sources[f'seed{seed}/{fn}']=sha(path/fn)
    save_csv(out,'model_status_by_seed.csv',status)
    if not rows:
        figs.finish();return sources
    table=pd.DataFrame(rows);save_csv(out,'model_quality_by_seed.csv',table);cf=pd.concat(cf);save_csv(out,'counterfactual_results.csv',cf)
    save_csv(out,'model_control_diagnostics_by_seed.csv',control_rows)
    fig,axes=plt.subplots(1,2,figsize=(10,4.5)); channels=['dni_norm','dhi_norm','power_norm','interval_mean_power_norm'];x=np.arange(len(channels))
    for field,off,label in [('rmse',-.15,'Ensemble'),('persistence_rmse',.15,'Persistence')]:
        t=table.groupby('channel')[field].agg(['mean','std']).loc[channels];axes[0].bar(x+off,t['mean'],.28,label=label); 
        if len(table.seed.unique())>1:axes[0].errorbar(x+off,t['mean'],yerr=t['std'],fmt='none',color='k',capsize=3)
    axes[0].set(xticks=x,xticklabels=['DNI','DHI','Endpoint P','Mean P'],ylabel='Mean per-fitted-seed delta RMSE (normalized)' );axes[0].legend();axes[0].set_title(f'Fitted models: {table.seed.nunique()}/{len(seeds)} selected seeds' + ('; ± seed SD' if table.seed.nunique()>1 else '; no seed SD'));
    for seed,g in cf.groupby('seed'):axes[1].scatter(g.normalized_epistemic_disagreement,np.abs(g.reward_error_kwh),s=5,alpha=.22,label=f'Seed {seed}')
    axes[1].set(xlabel='Normalized ensemble disagreement',ylabel='Absolute counterfactual reward error (kWh)');axes[1].legend(fontsize=7);style(axes[0]);style(axes[1]);figs.save(fig,'M01_model_skill_and_counterfactual_error','Does the learned model outperform persistence and predict alternative action effects?','One fixed validation weather realization per historical day; seed SD for RMSE, counterfactual scatter descriptive.','model validation CSVs and JSON');figs.finish();return sources
