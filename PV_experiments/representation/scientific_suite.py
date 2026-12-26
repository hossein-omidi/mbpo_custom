"""Standalone SAC scientific report; fixed days and common weather draws."""
import numpy as np
import pandas as pd
from .common import Figures, save_csv, style, plt, sha, read_json
from .statistics import equal_mixture, finite


def crossed(x):
    x = finite(x)
    if x.ndim != 3 or min(x.shape) < 2:
        raise ValueError('Need complete seed/day/draw cube with >=2 units per axis')
    result = equal_mixture(x)
    z = x.mean(axis=0)
    result['mc_se_common_weather'] = np.sqrt(z.var(axis=1, ddof=1).sum()/ (z.shape[0]**2*z.shape[1]))
    return {k: float(v) for k,v in result.items()}


def curve(ax, x, a, seeds):
    a = finite(a)
    if a.shape != (len(seeds), len(x)):
        raise ValueError('Curve shape mismatch')
    for seed, y in zip(seeds,a):
        ax.plot(x,y,alpha=.35,lw=.7,label=f'Seed {seed}')
    mu, sd = a.mean(0), a.std(0,ddof=1)
    ax.plot(x,mu,color='black',label='Seed mean')
    ax.fill_between(x,mu-sd,mu+sd,color='black',alpha=.12,label='± seed SD')
    style(ax)
    return mu,sd


def learning(verified, seeds, out, figs):
    import csv
    from mbpo.audit_support import digest
    rows=[]; sources={}; grids=[]; scores=[]; refs=[]
    for seed in seeds:
        run,meta,split=verified[seed]; p=run/'periodic_evaluation'
        def read(name):
            path=p/name; sources[f'{seed}/{name}']=sha(path)
            with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
        ag=read('evaluations.csv'); daily=read('evaluation_days.csv'); ref=pd.DataFrame(read('evaluation_references.csv'))
        days=sorted(split['validation_ids']); ref=ref.set_index('scenario_id',verify_integrity=True)
        if sorted(ref.index)!=days:raise ValueError('Reference dates mismatch')
        baseline=finite(ref.loc[days,'dual_axis_net_energy_kwh'].astype(float)); refs.append(baseline)
        grouped={}
        for r in daily:grouped.setdefault(int(r['epoch']),[]).append(r)
        epochs=[int(r['epoch']) for r in ag]; x=np.array([int(r['env_steps']) for r in ag]); y=[]
        if not len(x) or len(set(epochs))!=len(epochs) or set(epochs)!=set(grouped) or np.any(np.diff(x)<=0) or epochs[-1]!=int(meta['final_epoch']) or x[-1]!=int(meta['final_env_steps']):raise ValueError('Invalid checkpoint grid')
        for r,e,t in zip(ag,epochs,x):
            block=grouped[e]; marker=p/f'complete_{e:05d}.json'; snapshot=run/'policy_snapshots'/f'sac_seed{seed}_epoch{e:05d}.pt'
            if read_json(marker)!=dict(epoch=e,env_steps=int(t),days=digest(block),aggregate=digest([r]),snapshot_sha256=sha(snapshot)):raise ValueError('Checkpoint marker mismatch')
            sources[f'{seed}/{marker.name}']=sha(marker)
            if sorted(b['scenario_id'] for b in block)!=days:raise ValueError('Checkpoint date coverage mismatch')
            if any(int(b['seed'])!=seed or b['algorithm']!='sac' or int(b['env_steps'])!=t for b in [r,*block]):raise ValueError('Checkpoint identity mismatch')
            v=finite([float(b['net_energy_kwh']) for b in block]); gross=finite([float(b['gross_energy_kwh']) for b in block]); motor=finite([float(b['movement_cost_kwh']) for b in block])
            if not np.allclose(gross-motor,v,atol=1e-9,rtol=0) or not np.isclose(v.mean(),float(r['mean_net_energy_kwh']),atol=1e-10,rtol=1e-8):raise ValueError('Checkpoint energy mismatch')
            y.append(v.mean()*1000); rows.append(dict(seed=seed,epoch=e,env_steps=t,net_wh=v.mean()*1000,astro_wh=baseline.mean()*1000))
        grids.append(x);scores.append(y)
    if any(not np.array_equal(grids[0],x) for x in grids) or not np.allclose(refs,refs[0],rtol=0,atol=1e-9):raise ValueError('Cross-seed checkpoint/reference mismatch')
    x=grids[0]; a=np.array(scores); base=np.mean(refs[0])*1000
    save_csv(out,'learning_by_seed.csv',rows)
    fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
    mu,sd=curve(axes[0],x,a,seeds); axes[0].axhline(base,ls='--',label='Astronomical');axes[0].set_ylabel('Net Wh/day');axes[0].legend(ncol=3,fontsize=8)
    dm,ds=curve(axes[1],x,a-base,seeds);axes[1].axhline(0,ls='--');axes[1].set(xlabel='Real simulator transitions',ylabel='Gain vs astronomical (Wh/day)')
    save_csv(out,'learning_summary.csv',dict(env_steps=x,mean_wh=mu,seed_sd_wh=sd,gain_wh=dm,gain_seed_sd_wh=ds,n_seeds=np.full(len(x),len(seeds))))
    figs.save(fig,'01_learning','Learning and matched astronomical gain','Fixed validation dates, weather draw zero; sample seed SD, no smoothing.','learning_by_seed.csv')
    return sources


def final_energy(daily, seeds, out, figs):
    from .standalone_statistics import _matrices, _validate_pairing, METHODS, BASELINES
    days=sorted(daily[0].scenario_id.unique()); draws=sorted(daily[0].draw.unique())
    _validate_pairing(daily, seeds, draws)
    cubes = {}
    for field in ('net_kwh', 'gross_kwh', 'movement_kwh'):
        matrices = [_matrices(d, days, draws, field) for d in daily]
        cubes[field] = {m: np.stack([a[m] for a in matrices])*1000 for m in METHODS}
    net=cubes['net_kwh']; rows=[]; metrics=[]
    for m in METHODS:
        for field,values in cubes.items():
            stats = crossed(values[m])
            if m in BASELINES:
                if not np.allclose(values[m], values[m][:1], atol=1e-7, rtol=0):
                    raise ValueError("Deterministic baseline changed across seeds")
                # Retain the zero empirical variance component for the total identity.
                stats["sd_seed_means"] = None
            metrics.append(dict(method=m,quantity=field.replace('kwh','wh'),**stats))
    for b in BASELINES:
        delta=net['sac']-net[b];metrics.append(dict(method='sac_minus_'+b,quantity='net_wh',**crossed(delta)))
        for i,seed in enumerate(seeds):
            den=net[b][i].mean(); diff=delta[i]
            rows.append(dict(seed=seed,baseline=b,gain_wh=diff.mean(),relative_gain_pct=100*diff.mean()/den if den>0 else None,win_fraction=np.mean(diff>1e-6),tie_fraction=np.mean(np.abs(diff)<=1e-6),gross_gain_wh=(cubes['gross_kwh']['sac'][i]-cubes['gross_kwh'][b][i]).mean(),extra_motor_wh=(cubes['movement_kwh']['sac'][i]-cubes['movement_kwh'][b][i]).mean()))
    save_csv(out,'crossed_uncertainty.csv',metrics);save_csv(out,'comparison_by_seed.csv',rows)
    table=pd.DataFrame(rows); summary=[]
    for b,g in table.groupby('baseline'):
        for field in table.columns.difference(['seed','baseline']):
            v=g[field].to_numpy(float); valid=np.isfinite(v).all()
            summary.append(dict(baseline=b,metric=field,mean=v.mean() if valid else None,seed_sd=v.std(ddof=1) if valid else None,n_seeds=len(seeds),status='ok' if valid else 'undefined denominator'))
    save_csv(out,'comparison_summary.csv',summary)
    fig,ax=plt.subplots(figsize=(8,4.5)); points=[]
    for j,m in enumerate(METHODS):
        v=net[m].mean(axis=(1,2))
        if m in BASELINES:
            ax.scatter(j, v[0], marker='D', color='black')
        else:
            ax.scatter(np.full(len(v),j),v,alpha=.6)
            ax.errorbar(j,v.mean(),yerr=v.std(ddof=1),fmt='k_',capsize=5)
        points.extend(dict(seed=s,method=m,net_wh=y) for s,y in zip(seeds,v))
    ax.set(xticks=range(len(METHODS)),xticklabels=METHODS,ylabel='Net Wh/day');style(ax)
    save_csv(out,'final_by_seed.csv',points);figs.save(fig,'02_final_energy','Final energy and reproducibility','SAC seed means and sample SD. Each diamond shows one shared baseline mean.','final_by_seed.csv')


def weather_report(directory, verified, seeds, daily, out, figs):
    from .trajectories import load_standalone_rich_day, WEATHER, STANDALONE_METHODS
    manifest=read_json(directory/'trajectory_manifest.json'); days=sorted(verified[seeds[0]][2][manifest['stage']+'_ids'])
    if manifest['scope']!='full' or sorted(manifest['days'])!=days or manifest['seeds']!=list(seeds):raise ValueError('Full trajectory grid required')
    rows=[]; draws=manifest['draw_ids']; methods=list(STANDALONE_METHODS)
    for sid in days:
        ref=None; base=None
        for seed,frame in zip(seeds,daily):
            raw,w,_=load_standalone_rich_day(directory,manifest,seed,sid)
            if ref is None:ref=w; base=raw[:,1:]
            elif not np.allclose(w,ref,rtol=0,atol=1e-8) or not np.allclose(raw[:,1:],base,rtol=0,atol=1e-7):raise ValueError('Cross-seed rich weather/baseline mismatch')
            idx=frame.set_index(['scenario_id','draw','method'],verify_integrity=True)
            dni,ghi,dhi=(w[:,:,WEATHER.index(k)] for k in ('dni_wm2','ghi_wm2','dhi_wm2'))
            if np.any(np.stack([dni,ghi,dhi])<0):raise ValueError('Negative irradiance')
            masks={'high_DNI':dni>=600,'strong_diffuse':(ghi>50)&(dhi>.85*ghi)}
            for j,draw in enumerate(draws):
                for i,m in enumerate(methods):
                    if not np.allclose(raw[j,i,:,1:4].sum(0),idx.loc[(sid,draw,m),['gross_kwh','movement_kwh','net_kwh']].to_numpy(float),rtol=1e-8,atol=1e-7):raise ValueError('Rich daily energy mismatch')
                    for regime,mask in masks.items():
                        v=raw[j,i,mask[j],1:4].sum(0)*1000
                        rows.append(dict(seed=seed,scenario_id=sid,draw=draw,method=m,regime=regime,n_steps=int(mask[j].sum()),gross_wh=v[0],motor_wh=v[1],net_wh=v[2]))
    table=pd.DataFrame(rows);save_csv(out,'weather_by_day_draw.csv',table)
    summary=[]
    for regime,g in table.groupby('regime'):
        for m in methods:
            a=g[g.method==m].set_index(['seed','scenario_id','draw']).sort_index(); b=g[g.method=='astronomical'].set_index(['seed','scenario_id','draw']).sort_index()
            if not a.index.equals(b.index) or not a.n_steps.equals(b.n_steps):raise ValueError('Weather regime pairing mismatch')
            for seed in seeds:
                aa=a.loc[seed];bb=b.loc[seed]; n=aa.n_steps.sum(); delta=(aa.net_wh-bb.net_wh).sum()
                summary.append(dict(seed=seed,regime=regime,method=m,n_steps=n,gain_wh_per_day=delta/len(aa),gain_wh_per_interval=delta/n if n else None,net_wh_per_day=aa.net_wh.mean()))
    s=pd.DataFrame(summary);save_csv(out,'weather_by_seed.csv',s); agg=[]
    for (regime,m),g in s.groupby(['regime','method']):
        for field in ('gain_wh_per_day','gain_wh_per_interval','net_wh_per_day'):
            v = g[field].to_numpy(float)
            ok = np.isfinite(v).all()
            agg.append(dict(regime=regime, method=m, metric=field,
                            mean=v.mean() if ok else None,
                            seed_sd=v.std(ddof=1) if ok and m == 'sac' else None,
                            n_seeds=len(seeds) if m == 'sac' else 0,
                            status='ok' if ok else 'no qualifying intervals'))
    save_csv(out,'weather_summary.csv',agg)
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,field in zip(axes,['gain_wh_per_day','gain_wh_per_interval']):
        for j,(regime,g) in enumerate(s[s.method=='sac'].groupby('regime')):
            v=g[field].to_numpy(float)
            if np.isfinite(v).all():ax.scatter(np.full(len(v),j),v);ax.errorbar(j,v.mean(),yerr=v.std(ddof=1),fmt='k_',capsize=4)
            else:ax.text(j,0,'No intervals',ha='center')
        ax.set(xticks=[0,1],xticklabels=['High DNI','Strong diffuse'],ylabel=field.replace('_',' '));ax.axhline(0,color='gray');style(ax)
    figs.save(fig,'03_weather','Weather-conditioned gain over astronomical','Response-boundary irradiance (not decision-time weather); overlapping subsets, all days/draws/seeds; zero contribution for absent regime, conditional mean undefined.','weather_by_seed.csv')


def optimizer(verified,seeds,cfg,out,figs):
    fields=['critic_loss','actor_loss','entropy','actor_std','alpha']; paired=cfg.get('sac_variant') in ('paired','both')
    if paired:fields+=['paired_mse','paired_zero_mse']
    frames=[];sources={}
    for seed in seeds:
        p=verified[seed][0]/'episodes.csv';sources[f'{seed}/episodes.csv']=sha(p);f=pd.read_csv(p)
        if not {'env_steps',*fields}.issubset(f.columns):raise ValueError(f'Seed {seed}: missing optimizer fields {set(fields)-set(f.columns)}')
        if f.env_steps.duplicated().any() or np.any(np.diff(f.env_steps)<=0) or f.env_steps.iloc[-1]!=verified[seed][1]['final_env_steps']:raise ValueError('Optimizer step grid mismatch')
        frames.append(f)
    x=frames[0].env_steps.to_numpy();rows=[];aggregates=[]
    if any(not np.array_equal(x,f.env_steps) for f in frames):raise ValueError('Optimizer grids differ')
    fig,axes=plt.subplots(len(fields),1,figsize=(9,2.5*len(fields)),sharex=True)
    for ax,field in zip(axes,fields):
        a=np.stack([pd.to_numeric(f[field],errors='raise').to_numpy(float) for f in frames]); valid=np.isfinite(a)
        if np.isinf(a).any() or not valid.any():raise ValueError(f'Invalid or unavailable optimizer metric {field}')
        for seed,v in zip(seeds,a):rows.extend(dict(seed=seed,env_steps=t,metric=field,value=y) for t,y in zip(x,v))
        common=valid.all(0)
        if not common.any():raise ValueError(f'No common optimizer records for {field}')
        for seed,v in zip(seeds,a):ax.plot(x,v,alpha=.3,lw=.6,label=f'Seed {seed}')
        mu=np.full(len(x),np.nan);sd=mu.copy();mu[common]=a[:,common].mean(0);sd[common]=a[:,common].std(0,ddof=1)
        ax.plot(x,mu,color='black',label='Seed mean');ax.fill_between(x,mu-sd,mu+sd,color='black',alpha=.12);style(ax);ax.set_ylabel(field)
        for j,(t,n) in enumerate(zip(x,valid.sum(0))):aggregates.append(dict(env_steps=t,metric=field,n_seeds=n,mean=a[:,j].mean() if n==len(seeds) else None,seed_sd=a[:,j].std(ddof=1) if n==len(seeds) else None))
    axes[0].legend(ncol=3,fontsize=8);axes[-1].set_xlabel('Real simulator transitions');save_csv(out,'optimizer_by_seed.csv',rows);save_csv(out,'optimizer_summary.csv',aggregates)
    figs.save(fig,'04_optimizer','Logged optimization and exploration','Raw episode diagnostics; common finite seed grid only, missing counts retained; no pooled update-weighted paired skill inferred.','optimizer_by_seed.csv')
    return sources
