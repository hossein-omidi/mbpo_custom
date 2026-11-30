import unittest
import numpy as np
import torch
from SAC_workspace.src.agents.sac_agent import SACAgent, SquashedGaussianActor
from SAC_workspace.src.training.replay_buffer import ReplayBuffer

def valid_state(tau):
    return np.asarray([.1,.2,.05,.3,0.,1.,.5,0.,1.,tau],dtype=np.float32)

class SACMathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
    def test_tanh_log_probability_gradient(self):
        actor = SquashedGaussianActor()
        s = torch.randn(32, 10)
        a, logp = actor(s)
        self.assertTrue(torch.isfinite(logp).all())
        self.assertTrue((a.abs() < 1.).all())
        (-logp.mean()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in actor.parameters()))
    def test_log_density_matches_transformed_distribution(self):
        from torch.distributions import Normal, TransformedDistribution, TanhTransform
        actor = SquashedGaussianActor()
        s = torch.randn(64,10) * .2
        a, lp = actor(s)
        m, ls = actor.net(s).chunk(2,dim=-1)
        dist = TransformedDistribution(Normal(m,ls.clamp(-20,2).exp()), [TanhTransform(cache_size=1)])
        expected = dist.log_prob(a).sum(-1,keepdim=True)
        torch.testing.assert_close(lp,expected,atol=1e-4,rtol=1e-4)

    def test_native_policy_rejects_legacy_min_alpha(self):
        with self.assertRaisesRegex(ValueError, 'no minimum-alpha projection'):
            SACAgent(min_alpha=0.001)

    def test_ring_buffer_restores_identical_sampling_state(self):
        a = ReplayBuffer(5, seed=88)
        for i in range(9):
            s = valid_state((117-(i+1))/117.)
            done = bool(i % 4 == 0)
            sn = s.copy()
            sn[-1] = 0. if done else max(float(s[-1])-1./117.,1./117.)
            a.add(s, np.zeros(2,dtype=np.float32), i/2000., sn, done)
        b = ReplayBuffer(5, seed=999)
        b.load_state_dict(a.state_dict())
        self.assertEqual((a.count,a.head),(b.count,b.head))
        for key in ('states','actions','rewards','next_states','dones'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        for i in range(4):
            x,y=a.sample(3),b.sample(3)
            for key in x:
                np.testing.assert_array_equal(x[key],y[key])

    def test_buffer_requires_collected_size(self):
        b=ReplayBuffer(1000)
        with self.assertRaises(ValueError):b.sample(256)

if __name__=='__main__':unittest.main()
