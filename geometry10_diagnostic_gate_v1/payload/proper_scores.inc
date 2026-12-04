def probabilistic_acceptance_metrics(states, true_interval, scenario_ids, sampled_interval, *,
                                     power_norm, kwh_per_w, bootstrap_replicates=1000,
                                     confidence=.95, seed=0):
    """Independent-day scores of the RAW predictive distribution, not retained draws.

    Forecast mean RMSE and fair ensemble CRPS compare against point persistence.
    Score every row (including physically rejected draws) to avoid selective
    scoring. Nonfinite raw interval predictions fail closed. Physical feasibility
    and acceptance coverage remain separate gates in stochastic_reward_metrics.
    """
    s, y, ids, p = (np.asarray(states, float), np.asarray(true_interval, float),
                     np.asarray(scenario_ids), np.asarray(sampled_interval, float))
    factor = float(power_norm) * float(kwh_per_w)
    if (s.ndim != 2 or s.shape[1] < 3 or y.shape != (len(s),)
            or ids.shape != y.shape or p.ndim != 2 or p.shape[1] != len(y)
            or p.shape[0] < 2 or not len(y) or not np.isfinite(y).all()
            or not np.isfinite(s[:,2]).all() or np.any((y<0)|(y>1))
            or np.any((s[:,2]<0)|(s[:,2]>1)) or not np.isfinite(factor)
            or factor <= 0 or int(bootstrap_replicates)<1 or not .5<float(confidence)<1):
        raise ValueError('Invalid probabilistic acceptance inputs')
    names = ('model_holdout_mean_reward_rmse_kwh', 'model_holdout_mean_persistence_rmse_kwh',
             'model_holdout_mean_reward_skill', 'model_holdout_mean_reward_skill_lcb',
             'model_holdout_fair_crps_kwh', 'model_holdout_persistence_crps_kwh',
             'model_holdout_crps_skill', 'model_holdout_crps_skill_lcb')
    result = dict.fromkeys(names, float('nan'))
    result['model_holdout_probabilistic_score_days'] = 0
    if not np.isfinite(p).all():
        return result
    # Fair CRPS = E|X-y| - 1/2 E|X-X'|, estimated using distinct iid pairs.
    # Sorted identity avoids constructing a draws x draws x rows tensor.
    m = p.shape[0]
    ordered = np.sort(p, axis=0)
    coeff = (2*np.arange(m, dtype=float)-m+1)[:,None]
    crps = np.abs(p-y).mean(axis=0) - (coeff*ordered).sum(axis=0)/(m*(m-1))
    # Only floating roundoff can make the univariate fair score negative.
    crps = np.maximum(crps, 0.) * factor
    pred_mse = ((p.mean(axis=0)-y)*factor)**2
    base_error = (s[:,2]-y)*factor
    raw = np.column_stack((pred_mse, base_error**2, crps, np.abs(base_error)))
    if not np.isfinite(raw).all():
        return result
    days = np.unique(ids)
    a = np.stack([raw[ids==day].mean(axis=0) for day in days])
    means = a.mean(axis=0)
    rm, rp = np.sqrt(means[:2]); cm, cp = means[2:]
    def skill(model, base):
        return (base-model)/np.maximum(base,1e-12)
    result.update(zip(names, (float(rm),float(rp),float(skill(rm,rp)),float('nan'),
                              float(cm),float(cp),float(skill(cm,cp)),float('nan'))))
    result['model_holdout_probabilistic_score_days'] = int(len(days))
    if len(days)>=8:
        rng=np.random.default_rng(int(seed))
        ix=rng.integers(0,len(days),size=(int(bootstrap_replicates),len(days)))
        b=a[ix].mean(axis=1)
        result[names[3]]=float(np.quantile(skill(np.sqrt(b[:,0]),np.sqrt(b[:,1])),1-float(confidence)))
        result[names[7]]=float(np.quantile(skill(b[:,2],b[:,3]),1-float(confidence)))
    return result


