def render_probabilistic_gate(frames,seeds,figs,out):
    """New score history; keep legacy stochastic discrepancy diagnostics intact."""
    import pandas as pd
    from .common import plt, style, save_csv, write_json
    fields=('model_holdout_mean_reward_skill','model_holdout_mean_reward_skill_lcb',
            'model_holdout_crps_skill','model_holdout_crps_skill_lcb',
            'model_holdout_mean_reward_rmse_kwh','model_holdout_mean_persistence_rmse_kwh',
            'model_holdout_fair_crps_kwh','model_holdout_persistence_crps_kwh',
            'model_holdout_probabilistic_score_days')
    present=[all(k in frames['mbpo',s] for k in fields) for s in seeds]
    if not all(present):
        write_json(out/'probabilistic_gate_status.json',dict(status='unavailable_old_schema',note='No new scores invented for old runs'));return
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True);tables=[]
    for seed in seeds:
        f=frames['mbpo',seed];t=f.loc[f.model_fit_completed==1,['env_steps','model_skill_pass',*fields]].copy();t.insert(0,'seed',seed);tables.append(t)
        for ax,keys in zip(axes,(fields[:2],fields[2:4])):
            for k,ls in zip(keys,('-', '--')):
                x=t.env_steps.to_numpy();y=t[k].to_numpy(dtype=float);mask=np.isfinite(y);ax.plot(x[mask],y[mask],ls=ls,label=f'{seed}: '+('LCB' if k.endswith('lcb') else 'skill'))
    for ax,label in zip(axes,('Forecast-mean RMSE skill','Fair CRPS skill')):
        ax.axhline(0,color='k',lw=.8);ax.set_ylabel(label);style(ax);ax.legend(fontsize=7,ncol=2)
    axes[-1].set_xlabel('Real simulator transitions');save_csv(out,'probabilistic_gate_history.csv',pd.concat(tables,ignore_index=True))
    write_json(out/'probabilistic_gate_status.json',dict(status='available',note='Raw forecasts, all acceptance rows, equal historical-day weighting; day bootstrap is a repeated-fit stability screen, not a simultaneous confidence guarantee.'))
    figs.save(fig,'T04_probabilistic_gate','Do the raw forecast mean and distribution outperform persistence?','Solid: skill, dashed: one-sided day-bootstrap lower bound. No filtering by accepted draws. Physical feasibility remains a separate gate.','probabilistic_gate_history.csv')
