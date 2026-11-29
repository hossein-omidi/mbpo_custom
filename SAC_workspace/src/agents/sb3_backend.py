"""SB3 2.7.1 SAC core, externally scheduled by the audited PV episode runner.
No handwritten training loss. All optimizer updates run in SAC.train().
"""
from __future__ import annotations
import math
import numpy as np
import torch as th
from torch import nn
import gymnasium as gym
import stable_baselines3 as sb3
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from mbpo.geometry10 import ACTION_SEMANTICS, STATE_DIM, ACTION_DIM, LOW, HIGH, check_batch

SB3_VERSION = '2.7.1'
BACKEND = 'sb3_sac_external_scheduler_v1'


def require_version():
    if sb3.__version__ != SB3_VERSION:
        raise RuntimeError(f'Expected stable-baselines3=={SB3_VERSION}, found {sb3.__version__}')


class PVGymnasiumAdapter(gym.Env):
    """Existing PV environment, not a second simulator. No action/reward rescaling."""
    metadata = {'render_modes': []}
    def __init__(self, physical=None):
        super().__init__()
        self.physical = physical
        self.observation_space = gym.spaces.Box(LOW.astype(np.float32), HIGH.astype(np.float32), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (ACTION_DIM,), dtype=np.float32)
        if physical is not None:
            for ours, theirs in ((self.observation_space, physical.observation_space), (self.action_space, physical.action_space)):
                if ours.shape != theirs.shape or not np.allclose(ours.low, theirs.low) or not np.allclose(ours.high, theirs.high):
                    raise ValueError('PV/Gymnasium space mismatch')
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.physical is None:
            raise RuntimeError('Policy-only space adapter cannot collect transitions')
        if seed is not None:
            self.physical.seed(seed)
        options = dict(options or {})
        if set(options) - {'scenario_id', 'realization_id'}:
            raise ValueError('Unsupported reset options')
        obs = check_batch(self.physical.reset(**options))
        return obs, {}
    def step(self, action):
        if self.physical is None:
            raise RuntimeError('Policy-only space adapter cannot collect transitions')
        a = np.asarray(action, np.float32)
        if not self.action_space.contains(a):
            raise ValueError('Invalid normalized action')
        obs, reward, done, info = self.physical.step(a)
        obs = check_batch(obs)
        if bool(done) != bool(np.isclose(obs[-1], 0., atol=1e-7)):
            raise ValueError('Physical terminal flag disagrees with remaining horizon')
        return obs, float(reward), bool(done), False, info
    def close(self):
        # Ownership belongs to the existing audited episode runner.
        pass


class SuppliedBatchReplay(ReplayBuffer):
    """One-use bridge. Scenario replay owns data; SB3 owns sampling consumption.
    No synthetic transition is ever inserted into the real environment replay.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending = None
    def supply(self, batch, reward_scale):
        if self.pending is not None:
            raise RuntimeError('Unconsumed replay batch')
        s, a, r, sn, d = (np.asarray(batch[k], dtype=np.float32) for k in ('states','actions','rewards','next_states','dones'))
        n = len(s)
        if n == 0 or s.shape != (n,STATE_DIM) or sn.shape != s.shape or a.shape != (n,ACTION_DIM) or r.shape != (n,1) or d.shape != (n,1):
            raise ValueError('Invalid SAC replay batch dimensions')
        check_batch(s); check_batch(sn)
        if not all(np.isfinite(v).all() for v in (a,r,d)) or (np.abs(a)>1.).any() or not np.isin(d,[0.,1.]).all():
            raise ValueError('Invalid SAC replay transition')
        if not np.array_equal(d[:,0].astype(bool), np.isclose(sn[:,-1],0.,atol=1e-7)):
            raise ValueError('Terminal mask must represent physical end of day')
        if (s[:,-1]<=0.).any():
            raise ValueError('Terminal observation used as transition start')
        self.pending = ReplayBufferSamples(*(self.to_torch(v) for v in (s,a,sn,d,r*float(reward_scale))))
    def sample(self, batch_size, env=None):
        if env is not None or self.pending is None or len(self.pending.observations) != batch_size:
            raise RuntimeError('Unexpected SB3 replay request')
        b, self.pending = self.pending, None
        return b
    def add(self, *args, **kwargs):
        raise RuntimeError('Use the PV scenario replay; native collection is not enabled for this backend')


class ClippedAdam(th.optim.Adam):
    """Standard Adam with the legacy global-norm bound, not a new SAC objective."""
    def step(self, closure=None):
        if closure is not None:
            raise ValueError('Closure-based steps unsupported')
        params = [p for g in self.param_groups for p in g['params'] if p.grad is not None]
        self.last_grad_norm = float(nn.utils.clip_grad_norm_(params, 10., error_if_nonfinite=True))
        return super().step()


class ProjectedAdam(th.optim.Adam):
    def __init__(self, params, *, floor, **kwargs):
        super().__init__(params, **kwargs)
        self.log_floor = math.log(float(floor))
    @th.no_grad()
    def project(self):
        for g in self.param_groups:
            for p in g['params']:
                if not th.isfinite(p).all():
                    raise FloatingPointError('Nonfinite entropy temperature')
                if bool((p < self.log_floor).any()):
                    p.clamp_(min=self.log_floor)
                    if 'exp_avg' in self.state[p]:
                        self.state[p]['exp_avg'].zero_()
    def step(self, closure=None):
        result = super().step(closure)
        self.project()
        return result


class ActorView:
    """Compatibility with PV rollout, evaluator and snapshot interfaces."""
    def __init__(self, actor): self.native = actor
    def __call__(self, obs, deterministic=False, with_logprob=True):
        if with_logprob and not deterministic:
            action, lp = self.native.action_log_prob(obs)
            return action, lp.reshape(-1,1)
        if with_logprob:
            mean,log_std,kw=self.native.get_action_dist_params(obs)
            dist=self.native.action_dist.proba_distribution(mean,log_std,**kw)
            action=dist.get_actions(deterministic=True)
            return action,dist.log_prob(action).reshape(-1,1)
        return self.native(obs, deterministic=deterministic), None
    def __getattr__(self, key): return getattr(self.native, key)


class SB3SACAgent:
    """Legacy agent protocol; official SB3 SAC performs every gradient update."""
    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_sizes=(64,64),
                 lr=3e-4, gamma=1., tau=.005, reward_scale=100., alpha_init=1.,
                 target_entropy=-2., min_alpha=.001, device='cpu', env=None):
        require_version()
        if (state_dim,action_dim)!=(STATE_DIM,ACTION_DIM) or not all(np.isfinite([lr,gamma,tau,reward_scale,alpha_init,target_entropy,min_alpha])) or not (lr>0 and 0<=gamma<=1 and 0<tau<=1 and reward_scale>0 and alpha_init>=min_alpha>0):
            raise ValueError('Invalid Geometry10 SAC specification')
        self.state_dim = STATE_DIM
        self.gamma,self.tau,self.reward_scale = map(float,(gamma,tau,reward_scale))
        self.target_entropy,self.min_alpha = map(float,(target_entropy,min_alpha))
        self.spec = dict(hidden_sizes=list(hidden_sizes), lr=float(lr), gamma=self.gamma, tau=self.tau, reward_scale=self.reward_scale, alpha_init=float(alpha_init), target_entropy=self.target_entropy, min_alpha=self.min_alpha)
        self.model = SAC('MlpPolicy', PVGymnasiumAdapter(env), learning_rate=float(lr),
            buffer_size=1, learning_starts=0, batch_size=256, tau=self.tau, gamma=self.gamma,
            train_freq=(1,'step'), gradient_steps=1, ent_coef=f'auto_{alpha_init}',
            target_entropy=self.target_entropy, target_update_interval=1, use_sde=False,
            replay_buffer_class=SuppliedBatchReplay, optimize_memory_usage=False,
            policy_kwargs={'net_arch':{'pi':list(hidden_sizes),'qf':list(hidden_sizes)},
                           'activation_fn':nn.ReLU,'n_critics':2,'optimizer_class':ClippedAdam},
            seed=None, device=device, verbose=0)
        self.model.set_logger(Logger(folder=None, output_formats=[]))
        self.model.ent_coef_optimizer = ProjectedAdam([self.model.log_ent_coef], floor=self.min_alpha, lr=float(lr))
        self.device = self.model.device
        self.actor = ActorView(self.model.actor)
        self.critic,self.critic_target = self.model.critic,self.model.critic_target
        self.actor_opt,self.critic_opt = self.critic_actor_optimizers
        self.alpha_opt = self.model.ent_coef_optimizer
    @property
    def critic_actor_optimizers(self): return self.model.actor.optimizer,self.model.critic.optimizer
    @property
    def log_alpha(self): return self.model.log_ent_coef
    @property
    def alpha(self): return float(self.log_alpha.detach().exp().item())
    @property
    def updates(self): return int(self.model._n_updates)
    def _project_alpha_floor(self): self.alpha_opt.project()
    @th.no_grad()
    def act(self, state, deterministic=False):
        state = check_batch(state)
        if state.shape != (STATE_DIM,): raise ValueError('Expected single observation')
        # Native actor output already lives in normalized action coordinates.
        return self.model.actor(th.as_tensor(state,device=self.device).reshape(1,-1), deterministic=deterministic)[0].cpu().numpy().astype(np.float32)
    @th.no_grad()
    def compute_target(self, batch):
        """Diagnostic-only Bellman target; never used to optimize the agent."""
        sn,r,d = (th.as_tensor(batch[k],device=self.device,dtype=th.float32) for k in ('next_states','rewards','dones'))
        a,lp=self.model.actor.action_log_prob(sn)
        q=th.cat(self.critic_target(sn,a),dim=1).min(dim=1,keepdim=True).values
        return self.reward_scale*r+self.gamma*(1-d)*(q-self.log_alpha.detach().exp()*lp.reshape(-1,1))
    def update(self, batch):
        """Observe the exact native update's forward passes, without extra RNG draws."""
        buffer=self.model.replay_buffer
        buffer.supply(batch,self.reward_scale)
        b=buffer.pending
        trace={}; logs=[]
        original=self.model.actor.action_log_prob
        def observe_lp(obs):
            a,lp=original(obs); logs.append(lp.detach()); return a,lp
        def observe_q(_,args,out):
            if 'q' not in trace: trace['q']=th.cat(tuple(x.detach() for x in out),1).min(1,keepdim=True).values
        def observe_target(_,args,out):
            trace['q_next']=th.cat(tuple(x.detach() for x in out),1).min(1,keepdim=True).values
        handles=[self.critic.register_forward_hook(observe_q),self.critic_target.register_forward_hook(observe_target)]
        self.model.actor.action_log_prob=observe_lp
        alpha_before=self.alpha
        try:
            self.model.train(gradient_steps=1,batch_size=len(b.observations))
        finally:
            del self.model.actor.action_log_prob
            for h in handles: h.remove()
            buffer.pending=None
        if len(logs)!=2 or set(trace)!={'q','q_next'}:
            raise RuntimeError('SB3 train instrumentation contract changed')
        with th.no_grad():
            target=b.rewards+self.gamma*(1-b.dones)*(trace['q_next']-alpha_before*logs[1].reshape(-1,1))
        v=self.model.logger.name_to_value
        metrics={'critic_loss':float(v['train/critic_loss']),'actor_loss':float(v['train/actor_loss']),
            'alpha_loss':float(v['train/ent_coef_loss']),'alpha':self.alpha,'entropy':float(-logs[0].mean()),
            'q_mean':float(trace['q'].mean()),'target_mean':float(target.mean()),
            'critic_grad_norm':self.critic_opt.last_grad_norm,'actor_grad_norm':self.actor_opt.last_grad_norm}
        if not all(np.isfinite(list(metrics.values()))): raise FloatingPointError(f'Nonfinite SAC metrics: {metrics}')
        return metrics
    def state_dict(self):
        return dict(backend=BACKEND,sb3_version=SB3_VERSION,action_semantics=ACTION_SEMANTICS,state_dim=STATE_DIM,
            spec=self.spec,actor=self.model.actor.state_dict(),critic=self.critic.state_dict(),critic_target=self.critic_target.state_dict(),
            actor_opt=self.actor_opt.state_dict(),critic_opt=self.critic_opt.state_dict(),alpha_opt=self.alpha_opt.state_dict(),
            log_alpha=self.log_alpha.detach().clone(),updates=self.updates,gamma=self.gamma,tau=self.tau,
            reward_scale=self.reward_scale,target_entropy=self.target_entropy,min_alpha=self.min_alpha)
    def load_state_dict(self,state):
        if state.get('backend')!=BACKEND or state.get('sb3_version')!=SB3_VERSION or state.get('action_semantics')!=ACTION_SEMANTICS or state.get('spec')!=self.spec or state.get('state_dim')!=STATE_DIM:
            raise ValueError('Incompatible SAC backend/configuration; old manual SAC checkpoints cannot resume')
        for name,net in [('actor',self.model.actor),('critic',self.critic),('critic_target',self.critic_target)]:
            net.load_state_dict(state[name],strict=True)
        for name,opt in [('actor_opt',self.actor_opt),('critic_opt',self.critic_opt),('alpha_opt',self.alpha_opt)]:
            opt.load_state_dict(state[name])
        with th.no_grad(): self.log_alpha.copy_(state['log_alpha'].to(self.device))
        self._project_alpha_floor()
        self.model._n_updates=int(state['updates'])
        if self.updates<0: raise ValueError('Invalid update count')
