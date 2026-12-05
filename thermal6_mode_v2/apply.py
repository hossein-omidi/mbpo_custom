#!/usr/bin/env python3
"""Install Thermal6 v2 on compatible original sources; no Git metadata required."""
import argparse
import difflib
import os
import tempfile
import stat
from pathlib import Path
import subprocess
import sys

MODE_CODE = '''
# Policy observation contracts. The physical simulator always keeps Geometry10.
THERMAL6 = 'thermal6'
THERMAL6_FEATURES = ('dni_norm', 'dhi_norm', 'power_norm', 'panel_tilt_norm',
                     'panel_azimuth_bounded_norm', 'cell_temperature_norm')
# Affine, invertible normalization in Celsius, not a physical temperature clamp.
THERMAL6_TEMP_OFFSET_C = 25.0
THERMAL6_TEMP_SCALE_C = 100.0
THERMAL6_LOW = np.array([0., 0., 0., 0., -1., -np.inf], dtype=np.float32)
THERMAL6_HIGH = np.array([1., 1., 1., 1., 1., np.inf], dtype=np.float32)


def policy_bounds(mode):
    if mode == 'geometry10':
        return LOW, HIGH
    if mode == THERMAL6:
        return THERMAL6_LOW, THERMAL6_HIGH
    raise ValueError(f'Unknown policy observation mode: {mode!r}')


def check_policy_observation(observation, mode):
    if mode == 'geometry10':
        return check_batch(observation)
    low, high = policy_bounds(mode)
    x = np.asarray(observation, dtype=np.float32)
    if x.ndim < 1 or x.shape[-1] != len(low) or not np.isfinite(x).all():
        raise ValueError('Invalid Thermal6 observation shape or nonfinite value')
    if np.any(x < low - 1e-5) or np.any(x > high + 1e-5):
        raise ValueError('Thermal6 observation outside bounds')
    return x


def project_policy_observation(physical, observation, mode):
    x = check_batch(observation)
    if mode == 'geometry10':
        return x
    if mode != THERMAL6 or x.shape != (STATE_DIM,):
        raise ValueError('Thermal6 projection requires one current physical observation')
    from mbpo.geometry10 import AZIMUTH_CENTER_DEG, AZIMUTH_HALF_RANGE_DEG
    base = physical.unwrapped
    if getattr(base, 'power_model', None) != 'pvwatts_sapm':
        raise ValueError('Thermal6 requires the physical PVWatts/SAPM cell-temperature backend')
    result = getattr(base, '_last_power_result', None)
    temp = getattr(result, 'cell_temperature_c', None)
    if temp is None or not np.isfinite(temp):
        raise ValueError('Thermal6 requires finite current-boundary cell temperature')
    if not np.isclose(float(result.power_w), float(x[2])*POWER_NORM, rtol=2e-6, atol=2e-4):
        raise ValueError('Cell temperature and boundary power are not synchronized')
    az = (float(decode_panel_azimuth(x[PANEL_AZ])) - AZIMUTH_CENTER_DEG) / AZIMUTH_HALF_RANGE_DEG
    y = np.array([*x[:4], az, (float(temp)-THERMAL6_TEMP_OFFSET_C)/THERMAL6_TEMP_SCALE_C], dtype=np.float32)
    return check_policy_observation(y, mode)


def observation_for_policy(policy, physical, observation):
    mode = getattr(policy, 'observation_mode', 'geometry10')
    if mode == 'geometry10':
        return observation  # preserve the original evaluator interface
    return project_policy_observation(physical, observation, mode)
'''

# All replacements are exact, unique source anchors. No broad regex changes.
def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f'Expected exactly one source anchor: {old[:130]!r} (found {s.count(old)})')
    return s.replace(old,new,1)


def config(s):
    s=replace(s, '# Optional experimental collection schedule; None preserves original IID training.', "# Policy observation only; the physical simulator remains Geometry10.\nPOLICY_OBSERVATION_MODE = 'geometry10'  # or 'thermal6' (native SAC only)\n\n# Optional experimental collection schedule; None preserves original IID training.")
    return replace(s, "    protocol = {\n        'version': 'pv_nsrdb_month_stratified_v1',", "    if POLICY_OBSERVATION_MODE not in ('geometry10', 'thermal6'):\n        raise ValueError('Unknown policy observation mode')\n    if POLICY_OBSERVATION_MODE == 'thermal6':\n        if power_model != 'pvwatts_sapm':\n            raise ValueError('Thermal6 requires PVWatts/SAPM')\n        algo['policy_observation_mode'] = POLICY_OBSERVATION_MODE\n    protocol = {\n        'version': 'pv_nsrdb_month_stratified_v1',")


def env(s):
    s=replace(s,'TAU, PANEL_AZ, check_batch, decode_panel_azimuth','TAU, PANEL_AZ, check_batch, decode_panel_azimuth, POWER_NORM')
    s=replace(s,'\n\ndef rng_state(rng):',MODE_CODE+'\n\ndef rng_state(rng):')
    s=replace(s,'*, schedule_seed=None):','*, schedule_seed=None, observation_mode="geometry10"):')
    s=replace(s,'        if protocol is not None:\n            self.ids', '        self.observation_mode = observation_mode\n        low, high = policy_bounds(observation_mode)\n        self.observation_space = gym.spaces.Box(low, high, dtype=np.float32)\n        if protocol is not None:\n            self.ids')
    s=replace(s,"        return obs, {'scenario_id': self.scenario_id}","        return project_policy_observation(self.physical, obs, self.observation_mode), {'scenario_id': self.scenario_id}")
    s=replace(s,"        info['physical_reward_kwh'] = float(reward)","        info['physical_reward_kwh'] = float(reward)\n        info['pv_remaining_fraction'] = float(obs[TAU])")
    return replace(s,'        return obs, float(reward), self.terminal, False, info',
        '        policy_obs = project_policy_observation(self.physical, obs, self.observation_mode)\n'
        '        if self.observation_mode == THERMAL6:\n'
        '            temp = info.get("cell_temperature_c")\n'
        '            if (temp is None or not np.isfinite(temp) or not np.isclose(\n'
        '                    policy_obs[5], (float(temp)-THERMAL6_TEMP_OFFSET_C)/THERMAL6_TEMP_SCALE_C,\n'
        '                    rtol=2e-6, atol=1e-6)):\n'
        '                raise RuntimeError("Thermal6 next observation disagrees with boundary temperature metadata")\n'
        '        return policy_obs, float(reward), self.terminal, False, info')


def policy(s):
    s=replace(s,'from .replay import MixedReplay','from .replay import MixedReplay\nfrom .env import policy_bounds, check_policy_observation')
    s=replace(s,'def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_sizes=(64,64),','def __init__(self, state_dim=None, action_dim=ACTION_DIM, hidden_sizes=(64,64),')
    s=replace(s,'                 mbpo_kwargs=None):','                 mbpo_kwargs=None, observation_mode="geometry10"):')
    s=replace(s,'        if ((state_dim,action_dim) != (STATE_DIM,ACTION_DIM)','        self.observation_mode = observation_mode\n        low, high = policy_bounds(observation_mode)\n        self.state_dim = len(low)\n        state_dim = self.state_dim if state_dim is None else state_dim\n        if observation_mode != "geometry10" and mbpo_kwargs is not None:\n            raise ValueError("Thermal6 does not support synthetic replay")\n        if env is not None and (env.observation_space.shape != (self.state_dim,) or\n                not np.array_equal(env.observation_space.low, low) or\n                not np.array_equal(env.observation_space.high, high)):\n            raise ValueError("Native environment and policy observation contracts differ")\n        if ((state_dim,action_dim) != (self.state_dim,ACTION_DIM)')
    s=replace(s,'        self.device = require_cpu_runtime(device)','        if observation_mode != "geometry10":\n            self.spec["policy_observation_mode"] = observation_mode\n        self.device = require_cpu_runtime(device)')
    s=replace(s,'self.model.predict(check_batch(state), deterministic=deterministic)','self.model.predict(check_policy_observation(state, self.observation_mode), deterministic=deterministic)')
    s=replace(s,'state_dim=STATE_DIM, spec=self.spec, updates=self.updates,','state_dim=self.state_dim, spec=self.spec, updates=self.updates,')
    s=replace(s,"state.get('state_dim') != STATE_DIM:","state.get('state_dim') != self.state_dim:")
    s=replace(s,'        self.model.set_logger(self.logger)\n        actual = self.actor.state_dict()','        low, high = policy_bounds(self.observation_mode)\n        if (self.model.observation_space.shape != (self.state_dim,) or\n                not np.array_equal(self.model.observation_space.low, low) or\n                not np.array_equal(self.model.observation_space.high, high)):\n            raise ValueError("Native archive observation contract mismatch")\n        self.model.set_logger(self.logger)\n        actual = self.actor.state_dict()')
    return replace(s,"        if self.model.replay_buffer.size() != state['count']:","        rb = self.model.replay_buffer\n        if rb.observations.shape[-1] != self.state_dim:\n            raise ValueError('Native replay observation dimension mismatch')\n        if self.observation_mode != 'geometry10':\n            low, high = policy_bounds(self.observation_mode)\n            if (type(rb) is not ReplayBuffer or rb.optimize_memory_usage or\n                    rb.next_observations is None or rb.next_observations.shape != rb.observations.shape or\n                    rb.observation_space.shape != (self.state_dim,) or\n                    not np.array_equal(rb.observation_space.low, low) or\n                    not np.array_equal(rb.observation_space.high, high)):\n                raise ValueError('Thermal6 requires native separate-observation replay with matching space')\n        if self.model.replay_buffer.size() != state['count']:")


def workflow(s):
    s=replace(s,'    owner.native_env = PVEnv(owner.env, owner.scenario_protocol, owner.scenario_rng,\n                             schedule_seed=int(owner.seed))','    mode = a.get("policy_observation_mode", "geometry10")\n    if mbpo and mode != "geometry10":\n        raise ValueError("Thermal6 is SAC-only; the current MBPO ensemble cannot predict cell temperature")\n    owner.native_env = PVEnv(owner.env, owner.scenario_protocol, owner.scenario_rng,\n                             schedule_seed=int(owner.seed), observation_mode=mode)')
    s=replace(s,'mbpo_kwargs=kwargs)\n    # Native SB3','mbpo_kwargs=kwargs, observation_mode=mode)\n    # Native SB3')
    # Physical time is still independently validated by both physical adapters.
    s=replace(s,"        if self.done != bool(np.isclose(next_obs[-1], 0., atol=1e-7)):\n            raise RuntimeError('Terminal next observation was lost by the native collector')", "        mode = getattr(self.owner.agent, 'observation_mode', 'geometry10')\n        if mode == 'geometry10':\n            remaining = next_obs[-1]\n        else:\n            from .env import check_policy_observation\n            check_policy_observation(next_obs, mode)\n            remaining = info['pv_remaining_fraction']\n            expected = (self.owner.env.horizon - len(self.infos) - 1) / self.owner.env.horizon\n            if not np.isclose(remaining, expected, atol=1e-6):\n                raise RuntimeError('Physical clock differs from episode step')\n        if self.done != bool(np.isclose(remaining, 0., atol=1e-7)):\n            raise RuntimeError('Terminal next observation was lost by the native collector')")
    s=replace(s,"        self.infos.append(info)\n        if self.mbpo:","        if self.done and mode != 'geometry10':\n            self.terminal_policy_observation = np.array(next_obs, copy=True)\n        self.infos.append(info)\n        if self.mbpo:")
    s=replace(s,"    if owner.native_env.steps != 0:\n        raise RuntimeError('Expected the next day to have been auto-reset')","    if getattr(owner.agent, 'observation_mode', 'geometry10') != 'geometry10':\n        slot = (rb.pos-1) % rb.buffer_size\n        if (not bool(rb.dones[slot, 0]) or bool(rb.timeouts[slot, 0]) or\n                not np.array_equal(rb.next_observations[slot, 0], callback.terminal_policy_observation)):\n            raise RuntimeError('Reduced observation terminal replay insertion mismatch')\n    if owner.native_env.steps != 0:\n        raise RuntimeError('Expected the next day to have been auto-reset')")
    return s


def protocol(s):
    # Single focus day is valid; the existing n<=2 anchor ordering already supports n=1.
    s=replace(s,'len(chosen)<2','len(chosen)<1')
    s=replace(s,'focus_ids must be None or at least two unique TRAIN scenario IDs','focus_ids must be None or a nonempty list of unique TRAIN scenario IDs')
    s=replace(s,'                action = policy.act(obs, deterministic=True)','                from SB3_workspace.env import observation_for_policy\n                action = policy.act(observation_for_policy(policy, self.env, obs), deterministic=True)')
    # Explicit separate policy fields; existing state_dim describes physical contract.
    s=replace(s,'    horizon: int, resume: bool,\n) -> dict:', '    horizon: int, resume: bool, policy_observation_mode: str = "geometry10",\n) -> dict:')
    s=replace(s,'    if resume:\n        if not path.is_file():\n            raise FileNotFoundError("Resume requires run_metadata.json', '    if policy_observation_mode != "geometry10":\n        from SB3_workspace.env import policy_bounds, THERMAL6_FEATURES\n        metadata["policy_observation_mode"] = policy_observation_mode\n        metadata["policy_state_dim"] = len(policy_bounds(policy_observation_mode)[0])\n        metadata["policy_observation_features"] = list(THERMAL6_FEATURES)\n    if resume:\n        if not path.is_file():\n            raise FileNotFoundError("Resume requires run_metadata.json')
    s=replace(s,'        state = {k: v.detach().cpu().clone() for k, v in policy.actor.state_dict().items()}','        if getattr(policy, "observation_mode", "geometry10") != "geometry10":\n            metadata["policy_observation_mode"] = policy.observation_mode\n            metadata["policy_state_dim"] = policy.state_dim\n        state = {k: v.detach().cpu().clone() for k, v in policy.actor.state_dict().items()}')
    return s


def trainer(s):
    return replace(s,'                horizon=self.env.horizon, resume=resume is not None)','                horizon=self.env.horizon, resume=resume is not None,\n                policy_observation_mode=cfg.algo.get("policy_observation_mode", "geometry10"))')


def mc_eval(s):
    s=replace(s,'        return agent.act(obs,deterministic=True)','        from SB3_workspace.env import observation_for_policy\n        return agent.act(observation_for_policy(agent, env, obs),deterministic=True)')
    return replace(s,"          target_entropy=a['target_entropy'],min_alpha=a['min_alpha'],device=device)","          target_entropy=a['target_entropy'],min_alpha=a['min_alpha'],device=device,\n          observation_mode=a.get('policy_observation_mode','geometry10'))")


def sac_eval(s):
    s=replace(s,"    if method=='sac': return agent.act(env.state,deterministic=True)","    if method=='sac':\n        from SB3_workspace.env import observation_for_policy\n        return agent.act(observation_for_policy(agent, env, env.state),deterministic=True)")
    return replace(s,"min_alpha=cfg.algo['min_alpha'], device=device)","min_alpha=cfg.algo['min_alpha'], device=device,\n                     observation_mode=cfg.algo.get('policy_observation_mode','geometry10'))")


def single(s):
    s=replace(s,"        if method=='sac': a=agent.act(obs,deterministic=True)","        if method=='sac':\n            from SB3_workspace.env import observation_for_policy\n            policy_obs=observation_for_policy(agent,env,obs)\n            a=agent.act(policy_obs,deterministic=True)")
    # Keep physical solar zenith for diagnostic daylight selection only, not policy input.
    s=replace(s,"        if trace: states.append((obs.copy(),np.asarray(a).copy()))","        if trace:\n            state_for_q=policy_obs if method=='sac' else obs\n            pair=(state_for_q.copy(),np.asarray(a).copy())\n            states.append((*pair,float(obs[6])) if len(state_for_q)==6 else pair)")
    s=replace(s,'    daylight=[i for i,(s,_) in enumerate(states) if s[6]<.5]','    daylight=[i for i,row in enumerate(states) if (row[2] if len(row)==3 else row[0][6])<.5]')
    s=replace(s,'        s,a=states[i]; actions=','        s,a=states[i][:2]; actions=')
    s=replace(s,'        native=PVEnv(physical)\n        agent=NativePolicy(env=native,device=\'cpu\',','        mode=opts.get("policy_observation_mode","geometry10")\n        native=PVEnv(physical,observation_mode=mode)\n        agent=NativePolicy(env=native,device=\'cpu\',observation_mode=mode,')
    return s


def paired(s):
    return replace(s,"    require_cpu_runtime(args.device or 'cpu')\n    if args.dry_run:","    require_cpu_runtime(args.device or 'cpu')\n    from SAC_workspace.src.config.config import POLICY_OBSERVATION_MODE\n    if POLICY_OBSERVATION_MODE != 'geometry10':\n        raise ValueError('Thermal6 is SAC-only. Use the native standalone SAC trainer; paired MBPO requires Geometry10.')\n    if args.dry_run:")


def mbpo_trainer(s):
    return replace(s,"        require_cpu_runtime(device)\n        seed_all(int(seed), device='cpu')","        require_cpu_runtime(device)\n        if cfg.sac.algo.get('policy_observation_mode', 'geometry10') != 'geometry10':\n            raise ValueError('Thermal6 is SAC-only; MBPO requires Geometry10')\n        seed_all(int(seed), device='cpu')")


def native_cli(s):
    return replace(s,'        trainer=MBPOTrainer(cfg,args.run_dir,seed=args.seed,device=args.device,resume=args.resume)','        if cfg.sac.algo.get("policy_observation_mode", "geometry10") != "geometry10":\n            parser.error("Thermal6 is SAC-only; MBPO requires Geometry10")\n        trainer=MBPOTrainer(cfg,args.run_dir,seed=args.seed,device=args.device,resume=args.resume)')

def reference_test(s):
    # The test constructs a synthetic literal reference, not the current experiment.
    # Pin its independent variables; never change the user's active schedule.
    s=replace(s, "                  patch.object(reference, '_SKELETON', skeleton)):",
        "                  patch.object(reference, '_SKELETON', skeleton),\n"
        "                  patch.object(reference, 'TRAINING_BLOCKS', None),\n"
        "                  patch.object(reference, 'POLICY_OBSERVATION_MODE', 'geometry10')):")
    # Test the real override separately on the same independent config fixture.
    return replace(s, "                cfg = reference.load_config(require_data=False, power_model='legacy')\n",
        "                cfg = reference.load_config(require_data=False, power_model='legacy')\n"
        "                with patch.object(reference, 'TRAINING_BLOCKS', dict(\n"
        "                        focus_episodes=1, rehearsal_episodes=0, fixed_draw=0,\n"
        "                        fixed_initial_orientation=True, focus_ids=['2018-01-01'])):\n"
        "                    focused = reference.load_config(require_data=False, power_model='legacy')\n"
        "                self.assertFalse(focused.train_env['randomize_initial_orientation'])\n"
        "                self.assertEqual(focused.eval_env, cfg.eval_env)\n"
        "                self.assertNotIn('training_blocks', cfg.protocol)\n"
        "                self.assertEqual(focused.protocol['training_blocks']['focus_ids'], ['2018-01-01'])\n")


def pause_test(s):
    # Both SAC and MBPO consume this same fixture. Keep scenario_id mandatory.
    return replace(s, "return dict(epoch=owner.epoch,env_steps=owner.env_steps,return_kwh=.09,alpha=.9,model_fits=0,",
        "return dict(epoch=owner.epoch,env_steps=owner.env_steps,scenario_id='train-day',return_kwh=.09,alpha=.9,model_fits=0,")


TRANSFORMS = {
 'SAC_workspace/src/config/config.py': config,
 'SB3_workspace/env.py': env,
 'SB3_workspace/policy.py': policy,
 'SB3_workspace/workflow.py': workflow,
 'SAC_workspace/src/training/experiment_protocol.py': protocol,
 'SAC_workspace/src/training/trainer.py': trainer,
 'MBPO_workspace/workflows/09_monte_carlo_evaluate.py': mc_eval,
 'SAC_workspace/src/evaluation/evaluation.py': sac_eval,
 'PV_experiments/single_day.py': single,
 'PV_experiments/train.py': paired,
 'MBPO_workspace/workflows/08_monte_carlo_train.py': native_cli,
 'MBPO_workspace/src/trainer.py': mbpo_trainer,
 'SAC_workspace/tests/test_reference_config_resolution.py': reference_test,
 'MBPO_workspace/tests/test_stage6_readiness.py': pause_test,
}


def atomic_source_write(path, text):
    """Replace complete source bytes; preserve mode, never leave a partial file."""
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644
    fd, name = tempfile.mkstemp(prefix='.'+path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(text.encode('utf-8'))
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(name, mode)
        os.replace(name, path)
    finally:
        if os.path.exists(name):os.unlink(name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--check',action='store_true');g.add_argument('--apply',action='store_true')
    p.add_argument('--diff',action='store_true');p.add_argument('--verify',action='store_true')
    a=p.parse_args();root=a.root.resolve(); changes={}; already=[]
    for rel,fn in TRANSFORMS.items():
        path=root/rel; old=path.read_bytes().decode('utf-8')
        # Explicit marker makes a repeated install safe, without auto-rewriting user config.
        if '# THERMAL6_MODE_V1' in old.splitlines()[:3]:
            raise SystemExit(f'V1 is installed in {rel}; use the original pre-V1 source or its verified rollback before V2.')
        if '# THERMAL6_MODE_V2' in old.splitlines()[:3]:
            already.append(rel); continue
        try:new=fn(old)
        except ValueError as exc:raise SystemExit(f'Source mismatch in {rel}: {exc}') from exc
        new='# THERMAL6_MODE_V2\n'+new
        compile(new,str(path),'exec');changes[rel]=(old,new)
    test_rel='SB3_workspace/tests/test_thermal6_mode.py'
    test=(Path(__file__).parent/'test_thermal6_mode.py').read_text(encoding='utf-8')
    compile(test,test_rel,'exec'); testpath=root/test_rel
    if testpath.exists() and testpath.read_text(encoding='utf-8')!=test:
        raise SystemExit(f'Existing different test file: {test_rel}')
    if not testpath.exists():changes[test_rel]=(None,test)
    if already and len(already)!=len(TRANSFORMS):raise SystemExit('Partial install detected; inspect Git diff before retrying')
    if a.diff:
        for rel,(old,new) in changes.items():
            print(''.join(difflib.unified_diff((old or '').splitlines(True),new.splitlines(True),fromfile='a/'+rel if old is not None else '/dev/null',tofile='b/'+rel)),end='')
    print(f'Source and syntax preflight: PASS; {len(changes)} files require changes')
    if a.check:return
    if a.verify:
        import ast
        rel='SAC_workspace/src/config/config.py'
        source=changes[rel][1] if rel in changes else (root/rel).read_text(encoding='utf-8')
        modes=[node.value.value for node in ast.parse(source).body
               if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='POLICY_OBSERVATION_MODE' for t in node.targets)
               and isinstance(node.value,ast.Constant)]
        if modes != ['geometry10']:
            raise SystemExit('Full installer verification requires default Geometry10; use the focused Thermal6 test after opting in.')
    written=[]
    try:
        for rel,(old,new) in changes.items():
            path=root/rel;atomic_source_write(path,new);written.append(rel)
        if a.verify:
            subprocess.run([sys.executable,'-m','pytest','-q','-ra','SAC_workspace/tests','SB3_workspace/tests','MBPO_workspace/tests','geometry10_tests/test_scientific_representation.py'],cwd=root,check=True)
    except BaseException:
        for rel in reversed(written):
            old=changes[rel][0]; path=root/rel
            if old is None:path.unlink()
            else:atomic_source_write(path,old)
        print('Rolled back changed files',file=sys.stderr);raise
    print('Thermal6 installed. Default Geometry10 is retained; opt in via POLICY_OBSERVATION_MODE.')

if __name__=='__main__':main()
