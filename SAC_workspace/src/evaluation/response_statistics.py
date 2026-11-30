"""PostProcessing scenario-level empirical response statistics on native UTC grids.

Weather inputs are always the original NSRDB observations. Statistics are
computed *after* each scenario has been simulated; no synthetic weather
values or altered PVLib inputs are produced. Replicate seeds of a scenario are
first collapsed. SD describes the selected historical-day distribution, and
is never presented as the standard error or a confidence interval.
"""
from __future__ import annotations
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
import csv
import json
import numpy as np

START_HOUR=8+45/60
FIVE_MIN=timedelta(minutes=5)
HORIZON=195
METRICS={
    'power_w':('power',None),
    'gross_step_energy_kwh':('energy',None),
    'dni_wm2':('infos','dni_wm2'),
    'dhi_wm2':('infos','dhi_wm2'),
    'ghi_wm2':('infos','ghi_wm2'),
    'poa_wm2':('infos','poa_global'),
    'ambient_temperature_c':('infos','ambient_temperature_c'),
    'cell_temperature_c':('infos','cell_temperature_c'),
    'wind_speed_m_s':('infos','wind_speed_m_s'),
}

def _utc_dt(ts):
    dt=datetime.fromisoformat(str(ts).replace('Z','+00:00'))
    if dt.tzinfo is None or dt.utcoffset()!=timedelta(0):
        raise ValueError(f'Timestamp requires an explicit zero UTC offset: {ts!r}')
    return dt

def _validate_grid(path):
    sid=str(path['scenario_id'])
    day=date.fromisoformat(sid)
    infos=path['infos']
    if len(infos)!=HORIZON:
        raise ValueError(f'{sid}: expected {HORIZON} post-action readings, got {len(infos)}')
    begin=datetime.combine(day,time(8,45),tzinfo=timezone.utc)
    for index,item in enumerate(infos,1):
        got=_utc_dt(item['timestamp_utc_iso'])
        expected=begin+index*FIVE_MIN
        if got!=expected:
            raise ValueError(f'{sid}: UTC mismatch at step {index}: {got}, expected {expected}')
    return begin

def _metric(path, field):
    group,key=METRICS[field]
    values=path.get(group) if key is None else [i.get(key) for i in path['infos']]
    if values is None or len(values)!=HORIZON or any(x is None for x in values):
        return None
    arr=np.asarray(values,dtype=float)
    return arr if np.isfinite(arr).all() else None

def _weights(plan, observed):
    if plan is None:
        return {s:1.0 for s in observed}, 'unweighted_historical_scenarios'
    rows=plan.get('strata',[])
    if not rows:raise ValueError('Sampling plan is missing its strata list')
    mapping={str(r['selected_scenario_id']):float(r['population_days']) for r in rows}
    if (len(mapping)!=len(rows) or set(mapping)!=set(observed)
            or not all(np.isfinite(x) and x>0 for x in mapping.values())):
        raise ValueError('Sampling plan weights do not match the evaluated scenario set')
    return mapping,'design_weighted_selected_scenarios_descriptive'

def _role(scenario_ids, split):
    if split is None:
        return 'unverified_no_partition_metadata'
    groups={name:set(map(str,split[f'{name}_ids'])) for name in ('train','validation','test')}
    if any(groups[a]&groups[b] for a,b in (('train','validation'),('train','test'),('validation','test'))):
        raise ValueError('Frozen scenario split contains overlapping roles')
    roles={name for name,ids in groups.items() if set(scenario_ids)&ids}
    if len(roles)!=1 or not set(scenario_ids).issubset(groups[next(iter(roles))]):
        raise ValueError('Evaluation scenarios mix or fall outside frozen split roles')
    return next(iter(roles))

def rows_from_paths(paths, plan=None, split=None):
    paths=list(paths)
    if not paths:raise ValueError('No evaluation trajectories supplied')
    records=defaultdict(dict)
    for path in paths:
        sid=str(path['scenario_id']);seed=int(path['seed']);method=str(path['method'])
        key=(method,sid)
        if seed in records[key]:raise ValueError(f'Duplicate evaluated seed for {method}/{sid}/{seed}')
        _validate_grid(path)
        records[key][seed]=path
    scenario_ids={sid for _,sid in records}
    methods={m for m,_ in records}
    for m in methods:
        if {sid for mm,sid in records if mm==m} != scenario_ids:
            raise ValueError('Different methods cover different historical days')
    weighting,weighting_label=_weights(plan,scenario_ids)
    partition_role=_role(scenario_ids,split)
    result=[]
    for method in sorted(methods):
        for name in METRICS:
            daily={}
            missing=False
            for sid in sorted(scenario_ids):
                values=[_metric(path,name) for path in records[(method,sid)].values()]
                if any(v is None for v in values):
                    missing=True;break
                daily[sid]=np.mean(np.stack(values),axis=0)
            if missing:continue
            w=np.asarray([weighting[sid] for sid in sorted(daily)],float)
            stack=np.stack([daily[sid] for sid in sorted(daily)])
            mu=np.average(stack,axis=0,weights=w)
            sd=np.sqrt(np.average(np.square(stack-mu),axis=0,weights=w))
            for i in range(HORIZON):
                result.append({
                    'partition_role':partition_role,'method':method,'metric':name,
                    'post_action_step':i+1,'unwrapped_utc_hour':round(START_HOUR+(i+1)/12,8),
                    'n_historical_days':len(daily),'sum_scenario_weights':float(w.sum()),
                    'mean':float(mu[i]),'descriptive_population_sd':float(sd[i]),
                    'weighting':weighting_label,
                })
    return result

def write_outputs(paths, outdir, plan=None, split=None):
    rows=rows_from_paths(paths,plan,split)
    if not rows:raise ValueError('No finite physical response metrics are available')
    output=Path(outdir);output.mkdir(parents=True,exist_ok=True)
    target=output/'response_mean_std_by_utc_step.csv'
    with target.open('w',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return target
