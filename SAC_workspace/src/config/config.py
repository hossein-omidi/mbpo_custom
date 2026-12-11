# THERMAL6_MODE_V2
# POSTPROCESSING_TRAJECTORY_UNCERTAINTY_V1
# PVWATT_DEV_REPAIR_V3
"""Read the existing PV configuration without importing Ray or TensorFlow.

Only literal dictionaries from the committed configuration modules are loaded.
Failures are explicit; SAC must never silently run a different weather/MDP.
"""
from __future__ import annotations
import ast
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
_BASE = ROOT / 'examples/config/pv_tracking/_nsrdb_base.py'
_REFERENCE = ROOT / 'examples/config/pv_tracking/conf_geometry10.py'
_COMPACT = ROOT / 'examples/config/pv_tracking/conf_compact.py'  # legacy import compatibility
_SKELETON = ROOT / 'examples/config/pv_tracking/0.py'


def _parse(path: Path) -> ast.Module:
    if not path.is_file():
        raise FileNotFoundError(f'Required reference configuration missing: {path}')
    return ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


def _literal(node, names=None):
    """Restricted interpreter for configuration literals and module constants."""
    names = names or {}
    if isinstance(node, ast.Constant): return node.value
    if isinstance(node, ast.Name):
        if node.id in names: return names[node.id]
        raise ValueError(f'Unknown reference config constant: {node.id}')
    if isinstance(node, ast.Dict):
        return {_literal(k, names): _literal(v, names) for k,v in zip(node.keys,node.values)}
    if isinstance(node, (ast.Tuple,ast.List,ast.Set)):
        seq = [_literal(v, names) for v in node.elts]
        return tuple(seq) if isinstance(node,ast.Tuple) else set(seq) if isinstance(node,ast.Set) else seq
    if isinstance(node, ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):
        val = _literal(node.operand, names)
        return -val if isinstance(node.op,ast.USub) else +val
    if isinstance(node, ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult,ast.Div)):
        x,y = _literal(node.left, names), _literal(node.right, names)
        if isinstance(node.op,ast.Add):return x+y
        if isinstance(node.op,ast.Sub):return x-y
        if isinstance(node.op,ast.Mult):return x*y
        return x/y
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('len','list','tuple') and len(node.args)==1 and not node.keywords:
        val = _literal(node.args[0], names)
        return {'len': len, 'list': list, 'tuple': tuple}[node.func.id](val)
    raise ValueError(f'Non-literal configuration expression: {ast.dump(node)[:140]}')


def _module_constants(path):
    known = {}
    for node in _parse(path).body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            try: known[node.targets[0].id] = _literal(node.value, known)
            except (ValueError, TypeError, KeyError): pass
    return known


def _named_function_dict(path: Path, name: str, variable: str) -> dict:
    names = _module_constants(path)
    for node in _parse(path).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            for statement in node.body:
                if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == variable for t in statement.targets):
                    if isinstance(statement.value, ast.Dict):
                        return _literal(statement.value, names)
    raise ValueError(f'Expected literal {name}.{variable} dict not found in {path}')


def _updated_dict(path: Path, name: str, variable: str = 'kw') -> dict:
    names = _module_constants(path)
    for node in _parse(path).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            for statement in node.body:
                if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                    call = statement.value
                    if isinstance(call.func, ast.Attribute) and call.func.attr == 'update' and isinstance(call.func.value, ast.Name) and call.func.value.id == variable and len(call.args) == 1 and isinstance(call.args[0], ast.Dict):
                        return _literal(call.args[0], names)
    raise ValueError(f'No literal {variable}.update dict found in {path}')


def _reference_eval_defaults(path: Path) -> dict:
    """Resolve the explicit reference *evaluation* builder, not training overrides.

    The legacy module imports TensorFlow through its configuration dependencies;
    this restricted AST reader inspects only the declared builder expression.
    Unknown AST constructs fail rather than silently choosing defaults.
    """
    names = _module_constants(path)
    func = next((n for n in _parse(path).body if isinstance(n, ast.FunctionDef)
                 and n.name == 'nsrdb_evaluation_environment_kwargs'), None)
    if func is None:
        raise ValueError('Reference NSRDB evaluation builder is missing')
    for stmt in func.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == 'kw'):
            call = stmt.value
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == 'nsrdb_environment_kwargs' and not call.args):
                raise ValueError('Reference NSRDB evaluation builder changed unexpectedly')
            overrides = {kw.arg: _literal(kw.value, names) for kw in call.keywords}
            base = _named_function_dict(path, 'nsrdb_environment_kwargs', 'kw')
            base.update(overrides)
            base.pop('fixed_eval_dates', None)
            return base
    raise ValueError('Cannot derive NSRDB evaluation defaults')


def _constant(path: Path, name: str) -> Any:
    names = _module_constants(path)
    if name not in names: raise ValueError(f'Cannot resolve {name} in {path}')
    return names[name]


def _call_kwargs(path: Path, call_name: str, key: str) -> dict:
    for node in _parse(path).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'params' for t in node.targets):
            call = node.value
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == call_name:
                for kw in call.keywords:
                    if kw.arg == key:
                        return _literal(kw.value, _module_constants(path))
    return {}


def _literal_mapping_fields(path: Path, name: str, keys: set[str]) -> dict:
    """Extract only literal entries from a legacy dictionary containing Ray expressions."""
    for node in _parse(path).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            assert isinstance(node.value, ast.Dict)
            for k, v in zip(node.value.keys, node.value.values):
                if isinstance(k, ast.Constant) and k.value == 'kwargs' and isinstance(v, ast.Dict):
                    result = {}
                    for key_node, val_node in zip(v.keys, v.values):
                        if isinstance(key_node, ast.Constant) and key_node.value in keys:
                            result[key_node.value] = _literal(val_node, _module_constants(path))
                    return result
    return {}


# Policy observation only; the physical simulator remains Geometry10.
# The primary standalone SAC experiment uses the validated solar-relative state.
# Set PV_POLICY_OBSERVATION_MODE=thermal6_ghi to run the seven-feature baseline.
POLICY_OBSERVATION_MODE = os.environ.get('PV_POLICY_OBSERVATION_MODE', 'thermal6_solar_relative')

# Keep the existing instantaneous policy as the default. No physics changes.
POLICY_ENCODER = os.environ.get('PV_POLICY_ENCODER', 'weather_gru')
WEATHER_GRU = dict(type='weather_gru', window_size=4, hidden_size=8, padding_type='reset')


def configured_policy_encoder(mode):
    if POLICY_ENCODER == 'mlp':
        return None
    if POLICY_ENCODER != 'weather_gru':
        raise ValueError(f'Unknown PV_POLICY_ENCODER: {POLICY_ENCODER!r}')
    from SB3_workspace.features import normalize_encoder
    return normalize_encoder(mode, WEATHER_GRU)

# Optional experimental collection schedule; None preserves original IID training.
# Recommended paired experiment: dict(focus_episodes=100, rehearsal_episodes=150,
#                                     fixed_draw=0, fixed_initial_orientation=True)
TRAINING_BLOCKS = dict(
    focus_episodes=1,
    rehearsal_episodes=0,
    fixed_draw=None,
    fixed_initial_orientation=True,
    focus_ids=None,
)


@dataclass(frozen=True)
class SACConfig:
    train_env: dict
    eval_env: dict
    algo: dict
    manifest: Path
    config_paths: tuple[Path, ...]
    protocol: dict

    def to_dict(self) -> dict:
        return {'train_env': self.train_env, 'eval_env': self.eval_env,
                'algo': self.algo, 'protocol': self.protocol,
                'manifest': str(self.manifest),
                'reference_configs': [str(p) for p in self.config_paths]}


def load_config(require_data: bool = True, *, power_model='pvwatts_sapm',
                wind_reference_height_m=2.0, gamma_pdc=-0.004,
                sapm_mount='open_rack_glass_polymer',
                wind_powerlaw_exponent=0.14, weather_uncertainty=None) -> SACConfig:
    """Materialize the effective *geometry-aware MBPO task* for an independent SAC run.

    Only optimizer and replay implementation are SAC-specific; environmental
    and finite-horizon task settings are inherited from the reference sources.
    """
    nsrdb = _named_function_dict(_BASE, 'nsrdb_environment_kwargs', 'kw')
    nsrdb.update(_call_kwargs(_REFERENCE, 'build_nsrdb_params', 'train_env_kwargs'))
    eval_env = _reference_eval_defaults(_BASE)
    eval_env.update(_call_kwargs(_REFERENCE, 'build_nsrdb_params', 'eval_env_kwargs'))
    if power_model not in ('legacy', 'pvwatts_sapm'):
        raise ValueError(f'Unknown power_model {power_model!r}')
    if power_model == 'pvwatts_sapm':
        import math
        from pvlib.temperature import TEMPERATURE_MODEL_PARAMETERS
        if (wind_reference_height_m is None or not math.isfinite(float(wind_reference_height_m))
                or float(wind_reference_height_m) <= 0):
            raise ValueError('A positive wind reference height is mandatory')
        if not -0.02 < float(gamma_pdc) <= 0:
            raise ValueError('Invalid gamma_pdc')
        if sapm_mount not in TEMPERATURE_MODEL_PARAMETERS['sapm']:
            raise ValueError('Unknown SAPM mount preset')
        if not 0 <= float(wind_powerlaw_exponent) <= 1:
            raise ValueError('Invalid wind exponent')
    for env in (nsrdb, eval_env):
        env['scenario_manifest'] = str((ROOT / _constant(_BASE, 'NSRDB_MANIFEST')).resolve())
        if power_model == 'pvwatts_sapm':
            env.update(power_model=power_model,
                       wind_reference_height_m=float(wind_reference_height_m),
                       gamma_pdc=float(gamma_pdc), sapm_mount=str(sapm_mount),
                       wind_powerlaw_exponent=float(wind_powerlaw_exponent))
    if weather_uncertainty is not None:
        from mbpo.env.trajectory_uncertainty import normalized_spec
        spec = normalized_spec(weather_uncertainty)
        nsrdb['weather_uncertainty'] = dict(spec)
        eval_env['weather_uncertainty'] = dict(spec)
    skeleton = _literal_mapping_fields(_SKELETON, 'params', {'discount', 'tau', 'reward_scale', 'n_train_repeat', 'n_epochs', 'n_initial_exploration_steps', 'min_alpha'})
    base_algo = _updated_dict(_BASE, 'default_nsrdb_algo_kwargs', 'kw')
    # The default NSRDB algorithm block is a literal dict, and conf_geometry10 overrides it.
    skeleton.update({k: v for k, v in base_algo.items() if k in {'discount', 'tau', 'reward_scale', 'n_train_repeat', 'n_epochs', 'n_initial_exploration_steps', 'min_alpha'}})
    skeleton.update(_call_kwargs(_REFERENCE, 'build_nsrdb_params', 'algo_kwargs'))
    policy = _call_kwargs(_REFERENCE, 'build_nsrdb_params', 'policy_params_kwargs')
    critic = _call_kwargs(_REFERENCE, 'build_nsrdb_params', 'q_params_kwargs')
    replay = _call_kwargs(_REFERENCE, 'build_nsrdb_params', 'replay_pool_params_kwargs')
    if tuple(policy.get('hidden_layer_sizes', ())) != tuple(critic.get('hidden_layer_sizes', ())) or not policy:
        raise ValueError('Reference actor/critic hidden layer dimensions missing or inconsistent')
    if nsrdb.get('observation_mode') != 'geometry10' or eval_env.get('observation_mode') != 'geometry10':
        raise ValueError('SAC and MBPO must use the same geometry10 reference')
    # Shared physical actuator objective in both training and evaluation.
    for name, env in (('training',nsrdb),('evaluation',eval_env)):
        if (not np_isclose(env.get('movement_penalty'),1.0)
                or env.get('movement_cost_mode') != 'geometry'):
            raise ValueError(f'{name} reference must enable physical movement cost')
    if float(skeleton['discount']) != 1.0:
        raise ValueError('Reference discount changed; audit finite-horizon objective first')
    # SAC-only settings are named separately; do not copy model-based settings.
    algo = {'epochs': int(skeleton['n_epochs']), 'start_steps': int(skeleton['n_initial_exploration_steps']),
            'updates_per_step': int(skeleton['n_train_repeat']), 'gamma': float(skeleton['discount']),
            'reward_scale': float(skeleton['reward_scale']), 'tau': float(skeleton['tau']),
            'hidden_sizes': tuple(policy['hidden_layer_sizes']), 'batch_size': 256,
            'replay_size': int(replay.get('kwargs', {}).get('max_size', 50000)),
            'lr': 3e-4, 'alpha_init': 1.0, 'target_entropy': -2.0,
            'min_alpha': None, 'training_backend': 'geometry10_sb3_native_multirate_v1',
            'eval_interval': 50, 'checkpoint_interval': 50}
    if POLICY_OBSERVATION_MODE not in ('geometry10', 'thermal6', 'thermal6_ghi', 'thermal6_diffuse', 'thermal6_solar_relative'):
        raise ValueError('Unknown policy observation mode')
    if POLICY_OBSERVATION_MODE in ('thermal6', 'thermal6_ghi', 'thermal6_diffuse', 'thermal6_solar_relative'):
        if power_model != 'pvwatts_sapm':
            raise ValueError('Thermal6-family modes require PVWatts/SAPM')
        algo['policy_observation_mode'] = POLICY_OBSERVATION_MODE
    encoder = configured_policy_encoder(POLICY_OBSERVATION_MODE)
    if encoder is not None:
        algo['policy_encoder'] = encoder
    if POLICY_OBSERVATION_MODE in ('thermal6_ghi', 'thermal6_diffuse', 'thermal6_solar_relative'):
        for env_name, env in (('training', nsrdb), ('evaluation', eval_env)):
            if env.get('weather_source') != 'nsrdb_multiyear':
                raise ValueError(
                    f'Thermal6+GHI requires NSRDB multiyear weather for {env_name}')
    protocol = {
        'version': 'pv_nsrdb_month_stratified_v1',
        'split_seed': 2026,
        'validation_days_per_month': 1,
        'test_days_per_month': 2,
        'preferred_validation_ids': list(_constant(_BASE, 'NSRDB_VALIDATION_SCENARIO_IDS')),
        'evaluation_interval_episodes': 50,
        'target_fraction': 0.90,
        'sustain_checkpoints': 2,
        'bootstrap_replicates': 2000,
    }
    if TRAINING_BLOCKS is not None:
        from SAC_workspace.src.training.experiment_protocol import validate_block_settings
        protocol['training_blocks'] = validate_block_settings(TRAINING_BLOCKS)
        nsrdb['randomize_initial_orientation'] = not protocol['training_blocks']['fixed_initial_orientation']
    if protocol['evaluation_interval_episodes'] != algo['eval_interval']:
        raise ValueError('Periodic evaluation and checkpoint protocol intervals disagree')
    expected_start = str(_constant(_BASE, 'EPISODE_START_TIME'))
    expected_periods = int(_constant(_BASE, 'EPISODE_PERIODS'))
    expected_freq = str(_constant(_BASE, 'EPISODE_FREQ'))
    expected_tz = str(_constant(_BASE, 'EPISODE_TZ'))
    from mbpo.env.simulation_clock import CLOCK
    if (expected_start,expected_periods,expected_freq,expected_tz)!=(CLOCK.episode_start_utc,CLOCK.periods,CLOCK.freq,'UTC'):
        raise ValueError('Literal NSRDB reference disagrees with the shared clock')
    for env_name, env in (('training', nsrdb), ('evaluation', eval_env)):
        if (int(env['periods']) != expected_periods
                or env['start_time'] != expected_start
                or env['freq'] != expected_freq or env['tz'] != expected_tz):
            raise ValueError(
                '{} episode grid differs from shared NSRDB reference: '
                'start_time={!r}, periods={!r}, freq={!r}, tz={!r}'.format(
                    env_name, env['start_time'], env['periods'], env['freq'], env['tz']))
    manifest = Path(nsrdb['scenario_manifest'])
    if require_data:
        if not manifest.is_file():
            raise FileNotFoundError(f'NSRDB manifest is missing: {manifest}\n'
                'Run existing: python scripts/prepare_nsrdb_newyork_catalog.py\n'
                'Do NOT silently fall back to clear-sky.')
        from mbpo.env.nsrdb_weather import load_scenario_manifest
        loaded = load_scenario_manifest(manifest)
        ids = {str(s['scenario_id']) for s in loaded['scenarios']}
        if not set(_constant(_BASE, 'NSRDB_VALIDATION_SCENARIO_IDS')) <= ids:
            raise ValueError('NSRDB scenario manifest is missing reference validation days')
        episode = loaded.get('episode', {})
        site = loaded.get('site', {})
        for field, expected in (('start_time', nsrdb['start_time']),
                                ('periods', nsrdb['periods']), ('freq', nsrdb['freq'])):
            if episode.get(field) != expected:
                raise ValueError(f'Manifest episode {field}: {episode.get(field)!r} != {expected!r}')
        for field, expected in (('latitude', nsrdb['latitude']), ('longitude', nsrdb['longitude'])):
            if not np_isclose(site.get(field), expected):
                raise ValueError(f'Manifest site {field}: {site.get(field)!r} != {expected!r}')
        for row in loaded['scenarios']:
            path = Path(row['_year_path'])
            if not path.is_file():
                raise FileNotFoundError(f'NSRDB year data missing: {path}')
    return SACConfig(nsrdb, eval_env, algo, manifest, (_BASE, _REFERENCE, _SKELETON), protocol)


def np_isclose(actual, expected) -> bool:
    # Avoid NumPy as a configuration-loading dependency.
    try:
        return abs(float(actual) - float(expected)) < 1e-8
    except (ValueError, TypeError):
        return False


def write_snapshot(config: SACConfig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config.to_dict(), indent=2, sort_keys=True), encoding='utf-8')
