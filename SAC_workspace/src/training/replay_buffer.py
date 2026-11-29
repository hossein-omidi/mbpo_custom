"""SB3-backed FIFO storage with the original PV scenario/checkpoint contract."""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from stable_baselines3.common.buffers import ReplayBuffer as NativeReplay
from mbpo.geometry10 import ACTION_SEMANTICS, STATE_DIM, ACTION_DIM, LOW, HIGH, check_batch


class ReplayBuffer:
    fields=('states','actions','rewards','next_states','dones')
    def __init__(self,capacity,state_dim=STATE_DIM,action_dim=ACTION_DIM,seed=0):
        self.capacity=int(capacity); self.state_dim=int(state_dim)
        if self.capacity<=0 or (state_dim,action_dim)!=(STATE_DIM,ACTION_DIM): raise ValueError('Invalid PV replay dimensions')
        self._storage=NativeReplay(self.capacity,gym.spaces.Box(LOW.astype(np.float32),HIGH.astype(np.float32),dtype=np.float32),gym.spaces.Box(-1.,1.,(ACTION_DIM,),dtype=np.float32),device='cpu',n_envs=1,optimize_memory_usage=False,handle_timeout_termination=True)
        self.states=self._storage.observations[:,0,:]; self.next_states=self._storage.next_observations[:,0,:]
        self.actions=self._storage.actions[:,0,:]; self.rewards=self._storage.rewards; self.dones=self._storage.dones
        self.generations=np.full(self.capacity,-1,np.int64)
        self.rng=np.random.default_rng(seed)
    @property
    def count(self): return self.capacity if self._storage.full else self._storage.pos
    @property
    def head(self): return self._storage.pos
    def __len__(self): return self.count
    def add(self,state,action,reward,next_state,done,*,generation=-1):
        from SAC_workspace.src.representation.representation import encode
        s=encode(state); sn=encode(next_state); a=np.asarray(action,np.float32)
        if a.shape!=(ACTION_DIM,) or not np.isfinite(a).all() or (np.abs(a)>1.).any() or not np.isfinite(reward) or done not in (0,1,False,True): raise ValueError('Invalid PV replay transition')
        if bool(done)!=bool(np.isclose(sn[-1],0.,atol=1e-7)) or s[-1]<=0.: raise ValueError('Invalid PV terminal transition')
        g=int(generation)
        if g < -1: raise ValueError('Invalid model generation')
        self.generations[self.head]=g
        self._storage.add(s.reshape(1,-1),sn.reshape(1,-1),a.reshape(1,-1),np.asarray([reward],np.float32),np.asarray([done],np.float32),[{'TimeLimit.truncated':False}])
    def sample(self,batch_size):
        if not 0<int(batch_size)<=self.count: raise ValueError('Insufficient replay rows')
        # Same independent replay RNG as the audited scenario protocol.
        ix=self.rng.integers(0,self.count,size=int(batch_size))
        return {k:getattr(self,k)[ix].copy() for k in self.fields}
    def prune_before_generation(self,minimum):
        if not self.count: return 0
        if (self.generations[:self.count]<0).any(): raise ValueError('Generation pruning is model-replay only')
        order=(np.arange(self.count)+self.head)%self.capacity if self._storage.full else np.arange(self.count)
        keep=order[self.generations[order]>=int(minimum)]; removed=self.count-len(keep)
        if not removed: return 0
        for k in (*self.fields,'generations'):
            a=getattr(self,k); a[:len(keep)]=a[keep].copy()
        self._storage.pos=len(keep)%self.capacity; self._storage.full=len(keep)==self.capacity
        self._storage.timeouts[:len(keep)]=0.
        return removed
    def state_dict(self):
        return dict(action_semantics=ACTION_SEMANTICS,state_dim=self.state_dim,capacity=self.capacity,count=self.count,head=self.head,rng=self.rng.bit_generator.state,generations=self.generations[:self.count].copy(),**{k:getattr(self,k)[:self.count].copy() for k in self.fields})
    def load_state_dict(self,data):
        if data.get('action_semantics')!=ACTION_SEMANTICS or data.get('state_dim')!=self.state_dim or data.get('capacity')!=self.capacity: raise ValueError('Incompatible PV replay checkpoint')
        n,h=int(data['count']),int(data['head'])
        if not 0<=n<=self.capacity or not 0<=h<self.capacity or (n<self.capacity and h!=n): raise ValueError('Corrupt replay indices')
        for k in self.fields:
            a=np.asarray(data[k]); dest=getattr(self,k)[:n]
            if a.shape!=dest.shape or not np.isfinite(a).all(): raise ValueError(f'Corrupt replay field {k}')
            dest[:]=a
        check_batch(self.states[:n]); check_batch(self.next_states[:n])
        if (np.abs(self.actions[:n])>1).any() or not np.isin(self.dones[:n],[0.,1.]).all() or not np.array_equal(self.dones[:n,0].astype(bool),np.isclose(self.next_states[:n,-1],0.,atol=1e-7)) or (self.states[:n,-1]<=0).any(): raise ValueError('Corrupt replay transition')
        g=np.asarray(data.get('generations',np.full(n,-1)),np.int64)
        if g.shape!=(n,) or (g<-1).any(): raise ValueError('Corrupt replay generations')
        self.generations[:n]=g; self._storage.pos=h; self._storage.full=n==self.capacity; self._storage.timeouts[:n]=0.
        self.rng.bit_generator.state=data['rng']
