"""Descriptive, matched historical energy strata; no synthetic weather or inference."""
import numpy as np
import pandas as pd


def stratified_tables(daily, seeds, weather):
    from ..standalone_calendar_report import _validate_daily_frames, METHODS, BASELINES
    days, draws, arrays = _validate_daily_frames(daily, seeds)
    if draws != [0]:
        raise ValueError('Historical strata require exactly rollout zero')
    w = weather.set_index('scenario_id', verify_integrity=True).loc[days].copy()
    fraction = w.diffuse_fraction.to_numpy(float)
    if np.isinf(fraction).any() or np.any(fraction[np.isfinite(fraction)] < 0):
        raise ValueError('Invalid integrated diffuse fraction')
    dates = pd.to_datetime(w.index, errors='raise')
    # Meteorological seasons, matching representation.statistics.season.
    season_by_month = ("DJF","DJF","MAM","MAM","MAM","JJA","JJA","JJA","SON","SON","SON","DJF")
    if not np.array_equal(w.month.to_numpy(), dates.month) or not np.array_equal(w.season.to_numpy(), [season_by_month[m-1] for m in dates.month]):
        raise ValueError('Weather calendar metadata disagrees with scenario dates')
    w['regime'] = np.select([~np.isfinite(fraction), fraction <= .2, fraction >= .8],
                            ['undefined', 'low_diffuse', 'high_diffuse'], default='mixed')
    w['all'] = 'all dates'
    rows=[]
    for field, methods in arrays.items():
        values={m:methods[m][:,:,0] for m in METHODS}
        values.update({'sac_minus_'+b:values['sac']-values[b] for b in BASELINES})
        for method, x in values.items():
            for axis in ('all','month','season','regime'):
                for group in sorted(w[axis].unique()):
                    mask=w[axis].to_numpy()==group
                    a=x[:,mask]; per_seed=a.mean(1); per_day=a.mean(0)
                    baseline=method in BASELINES
                    rows.append(dict(axis=axis,group=str(group),method=method,metric=field,
                        n_days=int(mask.sum()),n_training_seeds=0 if baseline else len(seeds),
                        mean_kwh=float(a.mean()),sampled_total_kwh=float(per_day.sum()),
                        day_sd_kwh=float(per_day.std(ddof=1)) if len(per_day)>1 else np.nan,
                        seed_sd_kwh=float(per_seed.std(ddof=1)) if len(seeds)>1 and not baseline else np.nan,
                        sampled_total_seed_sd_kwh=float(a.sum(1).std(ddof=1)) if len(seeds)>1 and not baseline else np.nan))
                    if method.startswith('sac_minus_') and field=='net_kwh':
                        reference=values[method.removeprefix('sac_minus_')][:,mask].mean(1)
                        rows[-1]['relative_gain_pct']=float(np.mean(100*per_seed/reference)) if np.all(reference>0) else np.nan
                        relative=100*per_seed/reference if np.all(reference>0) else np.full(len(seeds),np.nan)
                        rows[-1]['relative_gain_seed_sd_pct']=float(relative.std(ddof=1)) if len(seeds)>1 and np.isfinite(relative).all() else np.nan
                        rows[-1]['win_fraction']=float(np.mean(a>1e-9))
                        rows[-1]['win_fraction_seed_sd']=float((a>1e-9).mean(1).std(ddof=1)) if len(seeds)>1 else np.nan
                        rows[-1]['tie_fraction']=float(np.mean(np.abs(a)<=1e-9))
    day_table=pd.DataFrame({'scenario_id':days,'month':w.month.to_numpy(),
        'season':w.season.to_numpy(),'regime':w.regime.to_numpy(),'diffuse_fraction':fraction})
    for field, methods in arrays.items():
        for m in METHODS:day_table[f'{m}_{field}']=methods[m][:,:,0].mean(0)
        for b in BASELINES:day_table[f'sac_minus_{b}_{field}']=(methods['sac']-methods[b])[:,:,0].mean(0)
    return pd.DataFrame(rows),day_table


def stratified_report(daily,seeds,weather,out):
    from .common import Figures, save_csv, plt, style
    table, days=stratified_tables(daily,seeds,weather)
    save_csv(out,'historical_strata.csv',table);save_csv(out,'historical_daily_energy.csv',days)
    figs=Figures(out)
    order={'month':[str(i) for i in range(1,13)],'season':['DJF','MAM','JJA','SON'],
           'regime':['low_diffuse','mixed','high_diffuse','undefined']}
    def bars(block,axis,field,ylabel,name,question,estimand):
        pivot=block.pivot(index='group',columns='method',values=field).reindex(order[axis])
        sd_field={'mean_kwh':'seed_sd_kwh','sampled_total_kwh':'sampled_total_seed_sd_kwh',
                  'relative_gain_pct':'relative_gain_seed_sd_pct','win_fraction':'win_fraction_seed_sd'}[field]
        spread=block.pivot(index='group',columns='method',values=sd_field).reindex(index=pivot.index,columns=pivot.columns)
        counts=block.groupby('group').n_days.first().reindex(pivot.index,fill_value=0)
        fig,ax=plt.subplots(figsize=(11,4.8)); x=np.arange(len(pivot)); width=.8/len(pivot.columns)
        for j,method in enumerate(pivot.columns):
            y=pivot[method].to_numpy(float); valid=np.isfinite(y)
            pos=x+(j-(len(pivot.columns)-1)/2)*width
            ax.bar(pos[valid],y[valid],width,label=method.replace('sac_minus_','SAC − '))
            sd=spread[method].to_numpy(float); ok=valid & np.isfinite(sd)
            if ok.any():ax.errorbar(pos[ok],y[ok],yerr=sd[ok],fmt='none',ecolor='black',capsize=3,lw=.8)
        ax.set_title('Mean ± sample training-seed SD' if len(seeds)>1 else 'One training seed; seed SD not estimable')
        ax.set(xticks=x,xticklabels=[f'{g}\n(n={n})' for g,n in zip(pivot.index,counts)],ylabel=ylabel,xlabel=axis.capitalize())
        ax.axhline(0,color='gray',lw=.7);ax.legend(fontsize=8);style(ax)
        figs.save(fig,name,question,estimand+' Error bars: sample SD across seed-level estimates, not confidence intervals; absent for baselines and singleton seeds.','historical_strata.csv')
    for axis in ('month','season','regime'):
        block=table[(table.axis==axis)&(table.metric=='net_kwh')]
        for paired in (False,True):
            b=block[block.method.str.startswith('sac_minus_')==paired]
            bars(b,axis,'mean_kwh','Mean paired net gain (kWh/day)' if paired else 'Mean net energy (kWh/day)',axis+('_paired' if paired else '_energy'),'Historical net energy by '+axis,'Equal days and policies; paired differences before averaging. Missing strata blank.')
        paired=block[block.method.str.startswith('sac_minus_')]
        bars(paired,axis,'relative_gain_pct','Relative net gain (%)',axis+'_relative_gain','Relative net improvement','Ratio of summed paired gain to summed baseline energy; undefined for nonpositive denominator.')
        bars(paired,axis,'win_fraction','Policy-date win fraction (0–1)',axis+'_win_fraction','How frequently does SAC outperform the baseline?','Fraction of matched policy-date gains above 1e-9 kWh; descriptive, not independent Bernoulli trials.')
    fig,ax=plt.subplots(figsize=(10,4.5))
    for method in ('sac','astronomical','fixed','horizontal'):
        ax.plot(pd.to_datetime(days.scenario_id),days[f'{method}_net_kwh'],'.',label=method)
    ax.set(ylabel='Net kWh / sampled day',xlabel='Historical date');ax.legend();style(ax)
    figs.save(fig,'daily_net_energy','Daily net energy','Equal policy means on observed dates; no interpolation.','historical_daily_energy.csv')
    for axis in ('month','season'):
        b=table[(table.axis==axis)&(table.metric=='net_kwh')&~table.method.str.startswith('sac_minus_')]
        bars(b,axis,'sampled_total_kwh','Net energy over sampled dates (kWh)',axis+'_sampled_total','Sampled energy totals','Sum of equal-policy daily means; unequal date counts; not full calendar totals.')
    matrix=days.pivot_table(index='regime',columns='month',values='sac_minus_astronomical_net_kwh',aggfunc='mean').reindex(index=order['regime'],columns=range(1,13))
    a=matrix.to_numpy(float); bound=max(float(np.nanmax(np.abs(a))),1e-12)
    fig,ax=plt.subplots(figsize=(10,4));im=ax.imshow(a,aspect='auto',cmap='RdBu_r',vmin=-bound,vmax=bound,interpolation='nearest')
    ax.set(xticks=range(12),xticklabels=range(1,13),yticks=range(len(matrix)),yticklabels=matrix.index,xlabel='Month',ylabel='Integrated diffuse regime')
    fig.colorbar(im,ax=ax,label='SAC − astronomical (kWh/day)')
    figs.save(fig,'month_weather_paired_heatmap','Where does SAC improve net energy?','Matched historical daily gains; DHI/GHI integrated over episode, not cloud truth; missing cells blank.','historical_daily_energy.csv')
    counts=days.groupby(['regime','month']).size().unstack().reindex(index=matrix.index,columns=range(1,13))
    save_csv(out,'month_weather_counts.csv',counts.reset_index())
    fig,ax=plt.subplots(figsize=(10,4));im=ax.imshow(counts.to_numpy(float),aspect='auto',interpolation='nearest',vmin=0)
    ax.set(xticks=range(12),xticklabels=range(1,13),yticks=range(len(counts)),yticklabels=counts.index,xlabel='Month',ylabel='Integrated diffuse regime')
    fig.colorbar(im,ax=ax,label='Historical dates')
    figs.save(fig,'month_weather_counts','How many dates support each cell?','Counts of actual historical dates; empty cells blank.','month_weather_counts.csv')
    fig,ax=plt.subplots(figsize=(8,5))
    for baseline in ('astronomical','fixed','horizontal'):
        ax.scatter(days.diffuse_fraction,days[f'sac_minus_{baseline}_net_kwh'],s=15,alpha=.65,label=baseline)
    ax.axhline(0,color='gray',lw=.8);ax.set(xlabel='Integrated DHI / GHI (dimensionless)',ylabel='SAC − baseline net energy (kWh/day)');ax.legend();style(ax)
    figs.save(fig,'diffuse_fraction_paired_scatter','Does paired net gain vary with diffuse fraction?','One equal-policy mean per observed date; no fitted trend or interpolation.','historical_daily_energy.csv')
    figs.finish()
