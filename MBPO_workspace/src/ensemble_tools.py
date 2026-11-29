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
    """Mean pairwise geometric Jensen-Shannon divergence of diagonal Gaussians.
    Inputs E x B x D in a common coordinate system. Standard deviations > 0.
    For equal covariance, divergence = 1/8 Mahalanobis distance squared.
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


def calibration_indices(replay, fraction):
    """Fixed, scenario-level partition *inside* the existing model holdout.
    Membership does not change when other days enter or leave the buffer.
    """
    import hashlib
    train,holdout=replay.scenario_split(fraction,seed=0)
    ids=np.asarray(replay.scenario_ids[holdout])
    is_cal=np.array([int.from_bytes(hashlib.sha256(('pv-gjs-cal-v1|'+str(replay.scenario_names[int(i)])).encode()).digest()[:8],'big')%2==0 for i in ids],bool)
    return train,holdout[~is_cal],holdout[is_cal]


def calibration_ready(replay, fraction):
    try:
        _,sel,cal=calibration_indices(replay,fraction)
    except ValueError:
        return False
    return min(len(sel),len(cal))>=16 and min(len(np.unique(replay.scenario_ids[sel])),len(np.unique(replay.scenario_ids[cal])))>=2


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
    scores=np.asarray(scores,float); ids=np.asarray(ids)
    if scores.ndim!=1 or scores.shape!=ids.shape or not len(scores) or not np.isfinite(scores).all() or not 0<q<1:
        raise ValueError('Invalid day-weighted calibration')
    _,inv,counts=np.unique(ids,return_inverse=True,return_counts=True)
    weights=1./counts[inv]; order=np.argsort(scores,kind='stable')
    cum=np.cumsum(weights[order]); k=min(len(order)-1,int(np.searchsorted(cum,q*cum[-1],side='left')))
    return float(scores[order[k]])


def fit_with_calibration(owner,replay,**kwargs):
    q=getattr(owner,'gjs_quantile',None)
    owner.gjs_threshold=None
    if q is None:
        return owner._fit_base(replay,**kwargs)
    frac=kwargs.get('holdout_fraction',.2)
    if not calibration_ready(replay,frac): raise ValueError('Insufficient independent GJS calibration days')
    train,sel,cal=calibration_indices(replay,frac)
    stats=owner._fit_base(SelectionReplay(replay,train,sel),**kwargs)
    # Use real behavior actions, not future data or final policy validation/test days.
    scores,pred=score_and_mean(owner,replay.states[cal],replay.actions[cal])
    ids=replay.scenario_ids[cal]
    owner.gjs_threshold=weighted_day_quantile(scores,ids,q)
    accepted=scores<=owner.gjs_threshold
    error=pred[:,2]-replay.next_states[cal,2]
    interval_error=pred[:,3]-replay.interval_mean_power_norm[cal]
    stats.update(gjs_threshold=owner.gjs_threshold,gjs_calibration_days=int(len(np.unique(ids))),
                 gjs_calibration_rows=int(len(cal)),gjs_calibration_acceptance=float(accepted.mean()),
                 gjs_calibration_power_rmse=float(np.sqrt(np.mean(error**2))),
                 gjs_calibration_interval_rmse=float(np.sqrt(np.mean(interval_error**2))),
                 gjs_calibration_accepted_interval_rmse=float(np.sqrt(np.mean(interval_error[accepted]**2))),
                 gjs_calibration_accepted_power_rmse=float(np.sqrt(np.mean(error[accepted]**2))))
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
