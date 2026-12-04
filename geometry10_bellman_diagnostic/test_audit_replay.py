"""Synthetic storage fixture; no SB3 or dataset needed."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
import numpy as np
from audit_replay import audit_arrays


def fixture(capacity):
    H=3; T=9; scale=100.; warmup=4; updates=2
    rb=SimpleNamespace(buffer_size=capacity,n_envs=1,optimize_memory_usage=False,
                       handle_timeout_termination=True,pos=T%capacity,full=T>=capacity,
                       observations=np.zeros((capacity,1,10),np.float32),
                       next_observations=np.zeros((capacity,1,10),np.float32),
                       actions=np.zeros((capacity,1,2),np.float32),
                       rewards=np.zeros((capacity,1),np.float32),
                       dones=np.zeros((capacity,1),np.float32),timeouts=np.zeros((capacity,1),np.float32))
    rb.size=lambda: min(capacity,T)
    rb.scenario_ids=np.full(capacity,-1,dtype=np.int32)
    rb.scenario_names=['A','B','C']; rb.interval_mean_power_norm=np.full(capacity,.1)
    for t in range(T):
        i=t%capacity; e,j=divmod(t,H)
        rb.observations[i,0,0]=e/4+j/100
        rb.next_observations[i,0,0]=e/4+(j+1)/100
        rb.observations[i,0,9]=1-j/H
        rb.next_observations[i,0,9]=1-(j+1)/H
        rb.dones[i,0]=j==H-1
        rb.rewards[i,0]=e+1
        rb.scenario_ids[i]=e
    rows=[dict(epoch=e+1,env_steps=(e+1)*H,updates=max(0,(e+1)*H-warmup)*updates,
               scenario_id=rb.scenario_names[e],return_kwh=(e+1)*H/scale) for e in range(3)]
    return rb, rows, dict(steps=T,horizon=H,tau_index=9,scale=scale,capacity=capacity,start_steps=warmup,updates_per_step=updates)


class TestAudit(unittest.TestCase):
    def test_unfilled_and_cross_day_discontinuity_allowed(self):
        rb,rows,kw=fixture(12)
        out=audit_arrays(rb,rows,**kw)
        self.assertEqual(out['warmup_transitions_by_day'],{'A':3,'B':1})
        self.assertEqual(out['complete_episode_rewards_checked'],3)
        self.assertEqual(out['evicted_transitions'],0)
    def test_wrapped_partial_episode(self):
        rb,rows,kw=fixture(7)
        out=audit_arrays(rb,rows,**kw)
        self.assertEqual(out['complete_episode_rewards_checked'],2)
        self.assertEqual(out['evicted_transitions'],2)
        self.assertEqual(out['replay_by_day']['A']['transitions'],1)
    def test_corruption(self):
        for field,index,value in [('dones',(2,0),0),('timeouts',(2,0),1),
                                  ('next_observations',(2,0,9),1),
                                  ('next_observations',(0,0,0),.9),
                                  ('rewards',(0,0),99),('scenario_ids',(0,),2),
                                  ('actions',(0,0,0),1.01)]:
            with self.subTest(field=field,index=index):
                rb,rows,kw=fixture(12)
                getattr(rb,field)[index]=value
                with self.assertRaises((ValueError,AssertionError)):
                    audit_arrays(rb,rows,**kw)
    def test_optimizer_count(self):
        rb,rows,kw=fixture(12); rows[-1]['updates']-=1
        with self.assertRaises(ValueError):audit_arrays(rb,rows,**kw)

if __name__=='__main__': unittest.main()
