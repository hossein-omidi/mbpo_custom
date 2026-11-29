import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('ensemble_tools',ROOT/'payload/ensemble_tools.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_gaussian_nll_matches_closed_form_and_gradient():
    mu=torch.tensor([[.2,-.4],[.7,1.]],requires_grad=True)
    ls=torch.tensor([[-2.,.5],[.4,-.7]],requires_grad=True)
    y=torch.tensor([[.3,.1],[.6,1.1]])
    want=(.5*((mu-y)/ls.exp()).square()+ls+.5*np.log(2*np.pi)).sum(-1).mean()
    got=m.gaussian_nll(mu,ls,y)
    torch.testing.assert_close(got,want)
    for a,b in zip(torch.autograd.grad(got,(mu,ls),retain_graph=True),torch.autograd.grad(want,(mu,ls))): torch.testing.assert_close(a,b)


def test_gjs_matches_macura_closed_form():
    rng=np.random.default_rng(42); mu=rng.normal(size=(4,9,3)); v=np.exp(rng.normal(size=mu.shape))
    refs=[]
    for i in range(len(mu)):
        for j in range(i):
            vi,vj=v[i],v[j]; mg=(mu[i]/vi+mu[j]/vj)/(1/vi+1/vj); vg=2/(1/vi+1/vj)
            ref=.5*(.5*mu[i]**2/vi+.5*mu[j]**2/vj-mg**2/vg+.5*np.log(vi)+.5*np.log(vj)-np.log(vg))
            refs.append(ref.sum(-1))
    got=m.geometric_js(mu,np.sqrt(v)); np.testing.assert_allclose(got,np.mean(refs,axis=0),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(got,m.geometric_js(mu[::-1],np.sqrt(v[::-1])))
    np.testing.assert_allclose(got,m.geometric_js(mu*7+3,np.sqrt(v)*7))
    np.testing.assert_allclose(m.geometric_js(np.zeros((2,3,1)),np.ones((2,3,1))),0.)
    np.testing.assert_allclose(m.geometric_js(np.array([[[0.]],[[2.]]]),np.ones((2,1,1))),.5)


def test_day_weighted_quantile():
    # One day has 100 identical rows; the other day must receive equal total mass.
    s=np.r_[np.zeros(100),10.]; ids=np.r_[np.zeros(100),1.]
    assert m.weighted_day_quantile(s,ids,.75)==10.
    assert m.weighted_day_quantile(s,ids,.25)==0.


def test_split_is_day_disjoint_and_stable():
    class Replay:
        scenario_names=[f'day-{i}' for i in range(40)]
        scenario_ids=np.repeat(np.arange(40),20)
        def scenario_split(self,*a,**k): return np.arange(100),np.arange(100,len(self.scenario_ids))
    r=Replay(); train,sel,cal=m.calibration_indices(r,.2)
    assert m.calibration_ready(r,.2)
    assert not set(r.scenario_ids[sel])&set(r.scenario_ids[cal])
    assert len(sel)+len(cal)==len(r.scenario_ids)-len(train)
    np.testing.assert_array_equal(sel,m.calibration_indices(r,.2)[1])


def test_model_training_and_elite_selection():
    torch.manual_seed(4); rng=np.random.default_rng(4)
    class Gaussian(torch.nn.Module):
        def __init__(self): super().__init__();self.net=m.mlp(2,2,(8,))
        def forward(self,x):
            a,b=self.net(x).chunk(2,dim=-1);return a,b.clamp(-10,2)
    owner=SimpleNamespace(device='cpu',rng=rng,num_elites=2)
    nets=[Gaussian() for _ in range(3)]; opts=[torch.optim.Adam(n.parameters(),lr=.01) for n in nets]
    x=rng.normal(size=(100,2)).astype('float32');y=(x[:,:1]*.2+x[:,1:]*.1).astype('float32')
    elite,scores=m.fit_group(owner,nets,opts,x[:80],y[:80],x[80:],y[80:],0.,1.,0.,1.,3,2,16)
    assert len(elite)==2 and len(scores)==3 and np.isfinite(scores).all()
    assert elite==list(np.argsort(scores)[:2]);assert all(not n.training for n in nets)


def test_gate_rejects_without_threshold_and_keeps_terminal_flags():
    owner=SimpleNamespace(ensemble=SimpleNamespace(gjs_quantile=.95,gjs_threshold=None),last_feasibility={})
    states=np.zeros((3,10));actions=np.zeros((3,2));done=np.array([False,True,False]);mask=np.array([True,True,False])
    out=m.apply_gjs_gate(owner,states,actions,(states,np.zeros(3),done,np.zeros(3),mask))
    assert not out[-1].any() and np.array_equal(out[2],done) and owner.last_feasibility['model_uncertainty_rejected']==2
