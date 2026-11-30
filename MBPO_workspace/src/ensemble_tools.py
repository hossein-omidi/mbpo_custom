"""Independent probabilistic model primitives; no dependence on policy code."""
from __future__ import annotations
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.utils.data import RandomSampler, BatchSampler


def mlp(in_dim,out_dim,sizes):
    dims=(in_dim,*sizes,out_dim)
    layers=[]
    for i,(a,b) in enumerate(zip(dims[:-1],dims[1:])):
        layers.append(nn.Linear(a,b))
        if i<len(dims)-2: layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def gaussian_nll(mean,log_std,target):
    # Full diagonal Gaussian likelihood, per-row sum then batch mean.
    return nn.functional.gaussian_nll_loss(mean,target,torch.exp(2*log_std),full=True,eps=1e-20,reduction='none').sum(-1).mean()


def fit_group(owner,nets,optimizers,xtrain,ytrain,xvalid,yvalid,xmean,xstd,ymean,ystd,epochs,patience,batch_size):
    def tensors(x,y):
        return (torch.as_tensor((x-xmean)/xstd,dtype=torch.float32,device=owner.device),torch.as_tensor((y-ymean)/ystd,dtype=torch.float32,device=owner.device))
    xtr,ytr=tensors(xtrain,ytrain); xva,yva=tensors(xvalid,yvalid)
    if min(len(xtr),len(xva))<16 or min(epochs,patience,batch_size)<1: raise ValueError('Insufficient model fit data/configuration')
    scores=[]
    for net,opt in zip(nets,optimizers):
        # Fixed independent bootstrap per member per refit, shuffled each epoch.
        gen=torch.Generator(device='cpu').manual_seed(int(owner.rng.integers(0,2**63-1)))
        bootstrap=list(RandomSampler(range(len(xtr)),replacement=True,num_samples=len(xtr),generator=gen))
        ix=torch.as_tensor(bootstrap,device=owner.device)
        loader=BatchSampler(RandomSampler(range(len(ix)),generator=gen),batch_size=int(batch_size),drop_last=False)
        best=float('inf'); stale=0; best_state=None; best_opt=None
        # Retain exact per-member best weights AND matching optimizer state.
        for _ in range(int(epochs)):
            net.train()
            for positions in loader:
                rows=ix[torch.as_tensor(positions,device=owner.device)]
                mu,ls=net(xtr[rows]); loss=gaussian_nll(mu,ls,ytr[rows])
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite Gaussian model training loss')
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),10.,error_if_nonfinite=True); opt.step()
            net.eval()
            with torch.no_grad():
                mu,ls=net(xva); score=float(gaussian_nll(mu,ls,yva))
            if not math.isfinite(score): raise FloatingPointError('Nonfinite model selection score')
            if score<best-1e-5:
                best,stale=score,0; best_state=copy.deepcopy(net.state_dict()); best_opt=copy.deepcopy(opt.state_dict())
            else:
                stale+=1
                if stale>=patience: break
        if best_state is None: raise RuntimeError('No valid ensemble epoch')
        net.load_state_dict(best_state); opt.load_state_dict(best_opt); net.eval(); scores.append(best)
    return list(np.argsort(scores)[:owner.num_elites].astype(int)),scores


def geometric_js(means,stds):
    """Mean pairwise Bhattacharyya distance for diagonal Gaussian members.
    Inputs E x B x D share a coordinate system; standard deviations are positive.
    This is the geometric-mean/Bhattacharyya form, not ordinary mixture-JSD.
    """
    m=np.asarray(means,np.float64); sd=np.asarray(stds,np.float64)
    if m.ndim!=3 or m.shape!=sd.shape or m.shape[0]<2 or not np.isfinite(m).all() or not np.isfinite(sd).all() or (sd<=0).any():
        raise ValueError('Invalid Gaussian ensemble parameters')
    v=np.maximum(sd**2,1e-24); scores=[]
    for i in range(len(m)):
        for j in range(i):
            vi,vj=v[i],v[j]; vv=(vi+vj)/2
            # Equivalent to MACURA calc_uncertainty_score_genShen at alpha=.5:
            # reverse KL to the normalized geometric mean (Bhattacharyya).
            d=.125*(m[i]-m[j])**2/vv+.5*(np.log(vv)-.5*(np.log(vi)+np.log(vj)))
            scores.append(np.maximum(d.sum(-1),0.))
    return np.mean(scores,axis=0)


def day_balanced_indices(replay, indices, max_per_day=32):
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


def stochastic_reward_metrics(
        states, true_interval, scenario_ids, sampled_interval, accepted, *,
        power_norm, kwh_per_w, min_acceptance_fraction=0.25,
        bootstrap_replicates=1000, confidence=0.95, seed=0):
    # Equal weight per independent historical day. Draws/time points within a
    # day are not treated as independent bootstrap units.
    # The lower percentile is a model-acceptance stability diagnostic, not a
    # final policy-generalization confidence interval.
    s = np.asarray(states, dtype=float)
    y = np.asarray(true_interval, dtype=float)
    ids = np.asarray(scenario_ids)
    pred = np.asarray(sampled_interval, dtype=float)
    mask = np.asarray(accepted, dtype=bool)

    if (s.ndim != 2 or s.shape[1] < 3 or y.shape != (len(s),)
            or ids.shape != (len(s),)):
        raise ValueError("Invalid stochastic reward validation inputs")
    if (pred.ndim != 2 or pred.shape[1] != len(s) or mask.shape != pred.shape
            or not np.isfinite(y).all()):
        raise ValueError("Invalid stochastic draw/support arrays")
    factor = float(power_norm) * float(kwh_per_w)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Invalid reward energy conversion")
    if (not np.isfinite(min_acceptance_fraction)
            or not 0 < float(min_acceptance_fraction) <= 1):
        raise ValueError("min_acceptance_fraction must be in (0, 1]")
    if int(bootstrap_replicates) < 1:
        raise ValueError("bootstrap_replicates must be positive")
    if not 0.5 < float(confidence) < 1:
        raise ValueError("confidence must be in (0.5, 1)")

    model_mse, persist_mse, interval_mse = [], [], []
    accepted_per_day, acceptance_fractions = [], []
    day_ids = np.unique(ids)

    for sid in day_ids:
        cols = (ids == sid)
        local = mask[:, cols]
        possible = int(local.size)
        accepted_count = int(local.sum())
        fraction = accepted_count / max(possible, 1)
        accepted_per_day.append(accepted_count)
        acceptance_fractions.append(fraction)
        if accepted_count < 8 or fraction < float(min_acceptance_fraction):
            continue

        truth = np.broadcast_to(y[cols], pred[:, cols].shape)
        persistence = np.broadcast_to(s[cols, 2], pred[:, cols].shape)
        model_error = (pred[:, cols] - truth)[local]
        persistence_error = (persistence - truth)[local]
        model_mse.append(float(np.mean((model_error * factor) ** 2)))
        persist_mse.append(float(np.mean((persistence_error * factor) ** 2)))
        interval_mse.append(float(np.mean(model_error ** 2)))

    if model_mse:
        model_mse_a = np.asarray(model_mse, dtype=float)
        persist_mse_a = np.asarray(persist_mse, dtype=float)
        model_rmse = float(np.sqrt(model_mse_a.mean()))
        persist_rmse = float(np.sqrt(persist_mse_a.mean()))
        interval_rmse = float(np.sqrt(np.mean(interval_mse)))
        skill = (persist_rmse - model_rmse) / max(persist_rmse, 1e-12)
    else:
        model_mse_a = np.asarray([], dtype=float)
        persist_mse_a = np.asarray([], dtype=float)
        model_rmse = persist_rmse = interval_rmse = skill = float("nan")

    bootstrap_lcb = float("nan")
    bootstrap_ucb = float("nan")
    n_boot_days = int(len(model_mse_a))
    if n_boot_days >= 8:
        rng = np.random.default_rng(int(seed))
        draw = rng.integers(0, n_boot_days,
                            size=(int(bootstrap_replicates), n_boot_days))
        boot_model = np.sqrt(model_mse_a[draw].mean(axis=1))
        boot_persist = np.sqrt(persist_mse_a[draw].mean(axis=1))
        boot_skill = (boot_persist - boot_model) / np.maximum(boot_persist, 1e-12)
        bootstrap_lcb = float(np.quantile(boot_skill, 1.0 - float(confidence)))
        bootstrap_ucb = float(np.quantile(boot_skill, float(confidence)))

    return {
        "model_holdout_stochastic_acceptance": float(mask.mean()),
        "model_holdout_min_acceptance_fraction": (
            float(min(acceptance_fractions)) if acceptance_fractions else 0.0),
        "model_holdout_acceptance_day_fraction": (
            float(len(model_mse) / len(day_ids)) if len(day_ids) else 0.0),
        "model_holdout_accepted_interval_rmse_norm": interval_rmse,
        "model_holdout_stochastic_reward_rmse_kwh": model_rmse,
        "model_holdout_persistence_reward_rmse_kwh": persist_rmse,
        "model_holdout_stochastic_reward_skill_vs_persistence": float(skill),
        "model_holdout_stochastic_reward_skill_bootstrap_lcb": bootstrap_lcb,
        "model_holdout_stochastic_reward_skill_bootstrap_ucb": bootstrap_ucb,
        "model_holdout_bootstrap_days": n_boot_days,
        "model_holdout_bootstrap_replicates": int(bootstrap_replicates),
        "model_holdout_bootstrap_confidence": float(confidence),
        "model_holdout_bootstrap_role": (
            "independent_model_acceptance_days; stability diagnostic only"),
        "model_holdout_stochastic_draws": int(pred.shape[0]),
        "model_holdout_stochastic_rows": int(len(s)),
        "model_holdout_accepted_draws": int(mask.sum()),
        "model_holdout_accepted_days": int(len(model_mse)),
        "model_holdout_min_accepted_draws_per_day": (
            int(min(accepted_per_day)) if accepted_per_day else 0),
    }

def calibration_indices(replay, fraction):
    """Return a deterministic whole-day 80/10/10 model partition.

    The replay's persistent train/holdout assignment supplies the first split.
    Each holdout day is then assigned to selection or acceptance by a stable
    hash of its scenario name (with calendar-season salting for ISO dates).
    Membership therefore cannot change when new days enter replay, old rows
    are evicted, or the active day order changes.
    The fixed salt is part of the model-validation protocol; do not change it
    within an experiment.
    """
    import hashlib
    import re
    train, holdout = replay.scenario_split(fraction, seed=0)
    by_sid = {}
    for idx in holdout:
        sid = int(replay.scenario_ids[int(idx)])
        by_sid.setdefault(sid, []).append(int(idx))

    selection, acceptance = [], []
    for sid in sorted(by_sid):
        if sid < 0 or sid >= len(replay.scenario_names):
            raise ValueError("Invalid scenario index in model-validation replay")
        name = str(replay.scenario_names[sid])
        date_match = re.fullmatch(r"\d{4}-(\d{2})-\d{2}", name)
        if date_match:
            month = int(date_match.group(1))
            season = (0 if month in (12, 1, 2) else
                      1 if month in (3, 4, 5) else
                      2 if month in (6, 7, 8) else 3)
            role_key = f"pv-gjs-cal-v1|season-{season}|{name}"
        else:
            # Non-ISO fixture/identifier names remain valid stable scenario keys.
            role_key = "pv-gjs-cal-v1|" + name
        digest = hashlib.sha256(role_key.encode("utf-8")).digest()
        role = "acceptance" if (int.from_bytes(digest[:8], "big") & 1) else "selection"
        (acceptance if role == "acceptance" else selection).extend(by_sid[sid])

    return (np.asarray(train, dtype=np.int64),
            np.asarray(selection, dtype=np.int64),
            np.asarray(acceptance, dtype=np.int64))

def calibration_counts(replay, fraction):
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


class SelectionReplay:
    def __init__(self,replay,train,selection):
        self.replay,self.train,self.selection=replay,train,selection
    def __len__(self): return len(self.replay)
    def __getattr__(self,key): return getattr(self.replay,key)
    def scenario_split(self,*args,**kwargs): return self.train.copy(),self.selection.copy()


def score_and_mean(owner,states,actions):
    states,actions=owner._check(states,actions)
    wmu,wsd=owner._members(owner.weather_nets,owner.weather_elites,owner._weather_features(states),owner.weather_xmean,owner.weather_xstd,owner.weather_ymean,owner.weather_ystd)
    weather=np.clip(states[:,:2]+wmu.mean(0),0.,1.)
    pmu,psd=owner._members(owner.power_nets,owner.power_elites,owner._power_features(states,actions,weather),owner.power_xmean,owner.power_xstd,owner.power_ymean,owner.power_ystd)
    score=(geometric_js(wmu,wsd)+geometric_js(pmu,psd))/4.
    prediction=np.column_stack((weather,np.clip(states[:,2]+pmu.mean(0)[:,0],0.,1.),np.clip(pmu.mean(0)[:,1],0.,1.)))
    if not np.isfinite(score).all(): raise FloatingPointError('Nonfinite GJS score')
    return score,prediction


def weighted_day_quantile(scores,ids,q):
    """Equal-day-weighted empirical quantile; descriptive, not conformal."""
    scores=np.asarray(scores,float); ids=np.asarray(ids)
    if scores.ndim!=1 or scores.shape!=ids.shape or not len(scores) or not np.isfinite(scores).all() or not 0<q<1:
        raise ValueError('Invalid day-weighted calibration')
    _,inv,counts=np.unique(ids,return_inverse=True,return_counts=True)
    weights=1./counts[inv]; order=np.argsort(scores,kind='stable')
    cum=np.cumsum(weights[order]); k=min(len(order)-1,int(np.searchsorted(cum,q*cum[-1],side='left')))
    return float(scores[order[k]])


def fit_with_calibration(owner, replay, **kwargs):
    q = getattr(owner, "gjs_quantile", None)
    independent_gate = bool(getattr(owner, "require_independent_acceptance", False))
    owner.gjs_threshold = None
    min_days = int(getattr(owner, "gjs_min_days", 8))
    fraction = kwargs.get("holdout_fraction", 0.2)

    # GJS threshold calibration and the independent reward-acceptance set
    # must not reuse the same days. Keep GJS out of the production gate until
    # a separate third calibration partition is configured.
    if q is not None and independent_gate:
        raise ValueError(
            "GJS cannot share the independent MBPO reward-acceptance days; "
            "set gjs_quantile=None for production training")

    if q is None and not independent_gate:
        stats = owner._fit_base(replay, **kwargs)
        stats.update(
            model_acceptance_split_enabled=0,
            model_selection_rows=0, model_selection_scenarios=0,
            model_acceptance_rows=0, model_acceptance_scenarios=0,
            model_acceptance_min_required_days=0,
            gjs_selection_days=0, gjs_selection_rows=0,
            gjs_calibration_days=0, gjs_calibration_rows=0,
            gjs_min_required_days=0,
        )
        owner.last_metrics.update(stats)
        return stats

    counts = calibration_counts(replay, fraction)
    if not calibration_ready(replay, fraction, min_days=min_days):
        raise ValueError(
            "Insufficient independent whole-day model-selection/acceptance split: "
            f"selection={counts['gjs_selection_days']}, "
            f"acceptance={counts['gjs_calibration_days']}, required_each={min_days}")

    train, selection, acceptance = calibration_indices(replay, fraction)
    selection_replay = SelectionReplay(replay, train, selection)

    if independent_gate:
        stats = owner._fit_base(
            selection_replay,
            stochastic_validation_indices=acceptance,
            **kwargs)
        selection_days = int(len(np.unique(replay.scenario_ids[selection])))
        acceptance_days = int(len(np.unique(replay.scenario_ids[acceptance])))
        holdout_days = int(len(np.unique(
            replay.scenario_ids[np.concatenate((selection, acceptance))])))
        stats.update(
            model_selection_rows=int(len(selection)),
            model_selection_scenarios=selection_days,
            model_acceptance_rows=int(len(acceptance)),
            model_acceptance_scenarios=acceptance_days,
            model_holdout_rows=int(len(selection) + len(acceptance)),
            model_holdout_scenarios=holdout_days,
            model_acceptance_split_enabled=1,
            model_acceptance_min_required_days=min_days,
            # GJS is disabled; do not report its partition as active.
            gjs_selection_days=0, gjs_selection_rows=0,
            gjs_calibration_days=0, gjs_calibration_rows=0,
            gjs_min_required_days=0,
        )
        owner.last_metrics.update(stats)
        return stats

    # Existing optional GJS-only diagnostic path. It is not the production
    # reward-acceptance gate and is intentionally kept separate.
    stats = owner._fit_base(selection_replay, **kwargs)
    scores, pred = score_and_mean(owner, replay.states[acceptance],
                                  replay.actions[acceptance])
    ids = replay.scenario_ids[acceptance]
    owner.gjs_threshold = weighted_day_quantile(scores, ids, q)
    accepted = scores <= owner.gjs_threshold
    error = pred[:, 2] - replay.next_states[acceptance, 2]
    interval_error = pred[:, 3] - replay.interval_mean_power_norm[acceptance]
    stats.update(
        model_selection_rows=int(len(selection)),
        model_selection_scenarios=int(len(np.unique(replay.scenario_ids[selection]))),
        model_holdout_rows=int(len(selection) + len(acceptance)),
        model_holdout_scenarios=int(len(np.unique(
            replay.scenario_ids[np.concatenate((selection, acceptance))]))),
        **counts,
        gjs_min_required_days=min_days,
        gjs_threshold=owner.gjs_threshold,
        gjs_calibration_acceptance=float(accepted.mean()),
        gjs_calibration_power_rmse=float(np.sqrt(np.mean(error ** 2))),
        gjs_calibration_accepted_power_rmse=float(np.sqrt(np.mean(error[accepted] ** 2))),
        gjs_calibration_interval_rmse=float(np.sqrt(np.mean(interval_error ** 2))),
        gjs_calibration_accepted_interval_rmse=float(np.sqrt(np.mean(interval_error[accepted] ** 2))),
    )
    owner.last_metrics.update(stats)
    return stats

def apply_gjs_gate(owner,states,actions,result):
    if getattr(owner.ensemble,'gjs_quantile',None) is None: return result
    ns,r,d,u,mask=result
    mask=np.asarray(mask,dtype=bool).copy()
    valid=np.flatnonzero(mask)
    threshold=getattr(owner.ensemble,'gjs_threshold',None)
    if threshold is None:
        mask[:]=False
    elif len(valid):
        scores,_=score_and_mean(owner.ensemble,np.asarray(states)[valid],np.asarray(actions)[valid])
        mask[valid]=scores<=threshold
    rejected=int(len(valid)-int(mask.sum()))
    owner.last_feasibility['model_uncertainty_rejected']=int(owner.last_feasibility.get('model_uncertainty_rejected',0))+rejected
    owner.last_feasibility['gjs_rejected']=rejected
    return ns,r,d,u,mask
