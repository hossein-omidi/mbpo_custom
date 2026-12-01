#!/usr/bin/env python3
"""Install the CPU-only Stage 5–7 training/recovery and readiness patch."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from datetime import datetime, timezone
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
PAYLOAD = PACKAGE / "payload"
STATE_NAME = ".geometry10_stage5_7_cpu_ready_state.json"
BACKUP_ROOT = "geometry10_stage5_7_cpu_ready/backups"


def read(root: Path, relative: str) -> str:
    path = root / relative
    if not path.is_file():
        raise RuntimeError(f"Required source file is missing: {relative}")
    return path.read_text(encoding="utf-8")


def replace_once(source: str, old: str, new: str, label: str) -> str:
    if new in source:
        return source
    count = source.count(old)
    if count == 1:
        return source.replace(old, new, 1)
    raise RuntimeError(
        f"{label}: expected one reviewed source anchor or an already-installed "
        f"replacement; found {count} old anchors"
    )


def insert_before(source: str, marker: str, block: str, label: str) -> str:
    if block.strip() in source:
        return source
    if source.count(marker) != 1:
        raise RuntimeError(f"{label}: insertion marker is missing or ambiguous")
    return source.replace(marker, textwrap.dedent(block).strip("\n") + "\n\n" + marker, 1)


def add_pause(source, target):
    source = replace_once(source, "    def train(self, epochs=None):\n",
                          "    def train(self, epochs=None, *, pause_after=None):\n", "pause signature")
    source = replace_once(source,
        "        try:\n            if (self.epoch > 0 and (self.epoch % eval_interval == 0 or self.epoch == "+target+")",
        "        if pause_after is not None:\n"
        "            if not self.epoch < pause_after < "+target+" or pause_after % eval_interval or pause_after % checkpoint_interval:\n"
        "                raise ValueError('Pause must be a future scheduled checkpoint and evaluation boundary before the final epoch')\n"
        "        paused = False\n"
        "        try:\n            if (self.epoch > 0 and (self.epoch % eval_interval == 0 or self.epoch == "+target+")", "pause boundary")
    source = replace_once(source, "            self.save()\n            completed = True\n        finally:\n",
        "                if pause_after is not None and self.epoch == pause_after:\n"
        "                    break\n"
        "            self.save()\n"
        "            paused = pause_after is not None and self.epoch == pause_after\n"
        "            completed = not paused\n"
        "        finally:\n", "pause checkpoint")
    return replace_once(source, "status='completed' if completed else 'failed')",
                        "status='completed' if completed else ('paused' if paused else 'failed'))", "pause status")


def transform_policy(source: str) -> str:
    source = insert_before(
        source, "class EpisodeLogger(Logger):",
        (PAYLOAD / "require_cpu_runtime.pyfrag").read_text(encoding="utf-8"),
        "SB3 policy CPU guard",
    )
    source = replace_once(
        source, "        self.device = torch.device(device)\n",
        "        self.device = require_cpu_runtime(device)\n",
        "NativePolicy device",
    )
    return source


def transform_workflow(source: str) -> str:
    if "from copy import deepcopy\n" not in source:
        source = replace_once(source, "import csv\n", "import csv\nfrom copy import deepcopy\n",
                              "SB3 workflow deepcopy import")
    source = insert_before(
        source, "DIAGNOSTICS =",
        (PAYLOAD / "restore_exploration_rng.pyfrag").read_text(encoding="utf-8"),
        "SB3 exploration RNG restore",
    )
    return source


def transform_sac_trainer(source: str) -> str:
    source = replace_once(
        source,
        "from SB3_workspace.workflow import attach_native, run_native_episode, restore_replay\n",
        "from SB3_workspace.workflow import attach_native, run_native_episode, restore_replay\n"
        "from SB3_workspace.workflow import restore_exploration_rng\n"
        "from SB3_workspace.policy import require_cpu_runtime\n",
        "SAC trainer imports",
    )
    old_seed = (
        "def seed_all(seed, device='cpu'):\n"
        "    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)\n"
        "    if torch.device(device).type == 'cuda': torch.cuda.manual_seed_all(seed)\n"
    )
    new_seed = (
        "def seed_all(seed, device='cpu'):\n"
        "    if torch.device(device).type != 'cpu':\n"
        "        raise ValueError('The modern PV training workflow is CPU-only')\n"
        "    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)\n"
    )
    source = replace_once(source, old_seed, new_seed, "SAC seed_all")
    source = replace_once(
        source, "        seed_all(seed, device=device)\n",
        "        require_cpu_runtime(device)\n        seed_all(seed, device='cpu')\n",
        "SACTrainer CPU preflight",
    )
    source = replace_once(
        source, "        self.exploration_rng.bit_generator.state = ckpt['exploration_rng']\n",
        "        restore_exploration_rng(self, ckpt['exploration_rng'])\n",
        "SAC exploration RNG restore",
    )
    source = add_pause(source, "until")
    return source


def transform_mbpo_trainer(source: str) -> str:
    source = replace_once(
        source,
        "from SB3_workspace.workflow import attach_native, run_native_episode, restore_replay\n",
        "from SB3_workspace.workflow import attach_native, run_native_episode, restore_replay\n"
        "from SB3_workspace.workflow import restore_exploration_rng\n"
        "from SB3_workspace.policy import require_cpu_runtime\n",
        "MBPO trainer imports",
    )
    source = insert_before(
        source, "def validate_model_fit_frequency(",
        (PAYLOAD / "assert_state_equal.pyfrag").read_text(encoding="utf-8"),
        "MBPO replay snapshot comparator",
    )
    source = replace_once(
        source, "        seed_all(int(seed), device=device)\n",
        "        require_cpu_runtime(device)\n        seed_all(int(seed), device='cpu')\n",
        "MBPOTrainer CPU preflight",
    )
    old_pool_check = (
        "        if not np.array_equal(self.real_pool.interval_mean_power_norm[:len(self.real_pool)],ck['real_pool']['interval_mean_power_norm']):\n"
        "            raise ValueError('Native and exported interval energy labels differ')\n"
        "        if len(self.real_pool) != ck['real_pool']['count'] or len(self.model_pool) != ck['model_pool']['count']:\n"
        "            raise ValueError('Native replay and scientific exports disagree')\n"
    )
    new_pool_check = (
        "        _assert_state_equal(self.real_pool.state_dict(), ck['real_pool'], 'real replay')\n"
        "        _assert_state_equal(self.model_pool.state_dict(), ck['model_pool'], 'synthetic replay')\n"
    )
    source = replace_once(source, old_pool_check, new_pool_check, "MBPO full replay verification")
    source = replace_once(
        source, "        self.exploration_rng.bit_generator.state = ck['exploration_rng']\n",
        "        restore_exploration_rng(self, ck['exploration_rng'])\n",
        "MBPO exploration RNG restore",
    )
    source = add_pause(source, "target")
    return source


def transform_core(source: str) -> str:
    source = insert_before(
        source, "def require_repo(root: Path=PROJECT_ROOT):",
        (PAYLOAD / "core_helpers.pyfrag").read_text(encoding="utf-8"),
        "PV experiment dependency and uncertainty helpers",
    )
    old_load_tail = (
        "    if cfg.get('dataset_identity') is not None and cfg['dataset_identity']!=dataset_identity(root):\n"
        "        raise ValueError('Current data differ from frozen experiment')\n"
        "    return cfg\n"
    )
    new_load_tail = (
        "    if cfg.get('dataset_identity') is not None and cfg['dataset_identity']!=dataset_identity(root):\n"
        "        raise ValueError('Current data differ from frozen experiment')\n"
        "    if cfg.get('device') != 'cpu':\n"
        "        raise ValueError('Managed experiments are CPU-only; use a new CPU experiment name')\n"
        "    if cfg.get('dependency_manifest_sha256') != dependency_manifest_identity(root):\n"
        "        raise ValueError('Modern dependency manifests changed; use a new immutable experiment name')\n"
        "    return cfg\n"
    )
    source = replace_once(source, old_load_tail, new_load_tail, "load_experiment dependency identity")
    init_signature = (
        "def initialize_experiment(name:str, *, seeds:list[int] | None=None, epochs:int | None=None,\n"
        "    uncertainty_file:str | None=None, device:str='cpu',model_epochs:int | None=None,\n"
        "    model_max_train_samples:int | None=None,root:Path=PROJECT_ROOT,dry_run:bool=False):\n"
        "    require_repo(root)\n"
        "    path=config_path(name,root)\n"
    )
    init_replacement = (
        "def initialize_experiment(name:str, *, seeds:list[int] | None=None, epochs:int | None=None,\n"
        "    uncertainty_file:str | None=None, device:str='cpu',model_epochs:int | None=None,\n"
        "    model_max_train_samples:int | None=None,root:Path=PROJECT_ROOT,dry_run:bool=False):\n"
        "    require_repo(root)\n"
        "    if device not in (None, 'cpu'):\n"
        "        raise ValueError('Managed PV experiments are CPU-only; use --device cpu')\n"
        "    path=config_path(name,root)\n"
    )
    source = replace_once(
        source, init_signature, init_replacement,
        "initialize_experiment CPU guard",
    )
    source = replace_once(
        source,
        "        if device is not None and cfg['device']!=device:\n"
        "            raise ValueError('Device differs from frozen experiment configuration; use a new experiment name')\n",
        "        if cfg.get('device') != 'cpu' or device not in (None, 'cpu'):\n"
        "            raise ValueError('Managed experiments are CPU-only; use a new experiment name')\n",
        "frozen experiment CPU identity",
    )
    source = replace_once(
        source, "    inp=uncertainty_file or DEFAULT_UNCERTAINTY\n",
        "    if uncertainty_file is None:\n"
        "        raise ValueError('New experiments require an explicit uncertainty specification')\n"
        "    inp=uncertainty_file\n",
        "no silent uncertainty default",
    )
    source = replace_once(
        source,
        "        'uncertainty_original_input':inp,\n",
        "        'uncertainty_original_input':inp,\n"
        "        'uncertainty_interpretation': (\n"
        "            'hypothetical sensitivity assumption; not calibrated to NSRDB measurement accuracy'\n"
        "            if (root/DEFAULT_UNCERTAINTY).is_file() and spec == read_json(root/DEFAULT_UNCERTAINTY)\n"
        "            else 'user-supplied uncertainty assumptions; calibration status is not inferred'),\n"
        "        'dependency_manifest_sha256':dependency_manifest_identity(root),\n",
        "frozen dependency and uncertainty interpretation",
    )
    source = replace_once(
        source,
        "    if not dry_run:\n"
        "        data['training_runtime']=runtime_identity(root)\n"
        "        data['dataset_identity']=dataset_identity(root)\n"
        "        dest=base_path(name,root)\n"
        "        dest.mkdir(parents=True,exist_ok=True)\n"
        "        specpath=dest/'uncertainty_spec.json'\n",
        "    dest=base_path(name,root)\n"
        "    if dest.exists() and any(dest.iterdir()):\n"
        "        raise FileExistsError(f'Experiment destination is nonempty and has no immutable experiment.json: {dest}')\n"
        "    if not dry_run:\n"
        "        data['training_runtime']=runtime_identity(root)\n"
        "        data['dataset_identity']=dataset_identity(root)\n"
        "        dest.mkdir(parents=True,exist_ok=True)\n"
        "        specpath=dest/'uncertainty_spec.json'\n",
        "immutable experiment destination guard",
    )
    return source


def transform_train(source: str) -> str:
    source = replace_once(
        source,
        "                   command_override,require_files,atomic_json)\n",
        "                   command_override,require_files,atomic_json,\n"
        "                   resolve_uncertainty_input)\n"
        "from SB3_workspace.policy import require_cpu_runtime\n",
        "PV_experiments train imports",
    )
    old_plan = (
        "def train_plan(args,root=PROJECT_ROOT,dry_run=False):\n"
        "    specified=parse_seeds(args.seeds)\n"
        "    cfg=initialize_experiment(args.name,seeds=specified,epochs=args.epochs,\n"
        "        uncertainty_file=args.uncertainty_spec,device=args.device,\n"
        "        model_epochs=args.model_epochs,model_max_train_samples=args.model_max_train_samples,\n"
        "        root=root,dry_run=dry_run)\n"
        "    selected=selected_seeds(cfg,specified)\n"
        "    return cfg,selected\n"
    )
    new_plan = (
        "def train_plan(args,root=PROJECT_ROOT,dry_run=False):\n"
        "    specified=parse_seeds(args.seeds)\n"
        "    uncertainty_file=resolve_uncertainty_input(\n"
        "        args.name, args.uncertainty_spec,\n"
        "        getattr(args, 'use_default_hypothetical_uncertainty', False), root)\n"
        "    cfg=initialize_experiment(args.name,seeds=specified,epochs=args.epochs,\n"
        "        uncertainty_file=uncertainty_file,device=args.device or 'cpu',\n"
        "        model_epochs=args.model_epochs,model_max_train_samples=args.model_max_train_samples,\n"
        "        root=root,dry_run=dry_run)\n"
        "    reference=getattr(args,'readiness_reference',None)\n"
        "    if reference is not None:\n"
        "        from mbpo.audit_support import runtime_identity,dataset_identity\n"
        "        if runtime_identity(root)!=reference['training_runtime'] or dataset_identity(root)!=reference['dataset_identity']:\n"
        "            raise ValueError('Production source/dependencies/data differ from the accepted pilot')\n"
        "        if cfg['uncertainty_sha256']!=reference['uncertainty_sha256'] or cfg.get('model_epochs')!=reference.get('model_epochs') or cfg.get('model_max_train_samples')!=reference.get('model_max_train_samples'):\n"
        "            raise ValueError('Production uncertainty/model settings differ from the accepted pilot')\n"
        "        if not dry_run and (cfg['training_runtime']!=reference['training_runtime'] or cfg['dataset_identity']!=reference['dataset_identity']):\n"
        "            raise ValueError('Production frozen provenance differs from the accepted pilot')\n"
        "    selected=selected_seeds(cfg,specified)\n"
        "    return cfg,selected\n"
    )
    source = replace_once(source, old_plan, new_plan, "PV_experiments train_plan")
    source = replace_once(
        source,
        "def run(args,root=PROJECT_ROOT):\n"
        "    if args.dry_run: return _run_locked(args,root)\n",
        "def run(args,root=PROJECT_ROOT):\n"
        "    require_cpu_runtime(args.device or 'cpu')\n"
        "    if args.dry_run: return _run_locked(args,root)\n",
        "PV_experiments CPU runtime guard",
    )
    source = replace_once(
        source,
        "          f\"uncertainty SHA256={cfg['uncertainty_sha256'][:16]}…\",flush=True)\n",
        "          f\"uncertainty SHA256={cfg['uncertainty_sha256'][:16]}…\",flush=True)\n"
        "    print('Uncertainty interpretation:', cfg['uncertainty_interpretation'], flush=True)\n",
        "uncertainty interpretation display",
    )
    old_resume = (
        "                ck=directory/'latest.pt';require_files([ck]);cmd+=['--resume',str(ck)]\n"
    )
    new_resume = (
        "                required=[directory/name for name in (\n"
        "                    'latest.pt','run_metadata.json','training_identity.json',\n"
        "                    'scenario_split.json','config.json','resolved_mdp.json')]\n"
        "                missing=[str(path) for path in required if not path.is_file()]\n"
        "                if missing:\n"
        "                    raise RuntimeError('Cannot safely resume an incomplete run; missing committed provenance/checkpoint files: '+', '.join(missing))\n"
        "                ck=directory/'latest.pt';require_files([ck]);cmd+=['--resume',str(ck)]\n"
    )
    source = replace_once(source, old_resume, new_resume, "safe incomplete-run recovery preflight")
    source = replace_once(
        source,
        "    p.add_argument('--uncertainty-spec',default=None,help='Default on first run: prior 5%% hypothetical spec')\n"
        "    p.add_argument('--device',default=None,help='Default on first run: cpu (or cuda)')\n",
        "    p.add_argument('--uncertainty-spec',default=None,help='Explicit uncertainty specification for a new experiment')\n"
        "    p.add_argument('--use-default-hypothetical-uncertainty',action='store_true',\n"
        "                   help='Explicitly opt into the repository 5%% hypothetical sensitivity specification')\n"
        "    p.add_argument('--device',choices=('cpu',),default=None,help='CPU-only modern training runtime')\n",
        "PV_experiments CLI uncertainty and CPU controls",
    )
    source = replace_once(source,
        "    frozen=uncertainty_path(cfg,root)\n",
        "    pause_after=getattr(args,'pause_after',None)\n"
        "    if pause_after is not None:\n"
        "        from SAC_workspace.src.config.config import load_config\n"
        "        reference=load_config(require_data=False)\n"
        "        if not 0 < pause_after < cfg['epochs'] or pause_after % reference.algo['checkpoint_interval'] or pause_after % reference.protocol['evaluation_interval_episodes']:\n"
        "            raise ValueError('Pause must be a scheduled checkpoint/evaluation boundary before the frozen final epoch')\n"
        "    frozen=uncertainty_path(cfg,root)\n", "managed pause validation")
    source = replace_once(source,
        "            state,_=inspect_training_run(cfg,algorithm,seed,root)\n",
        "            state,meta=inspect_training_run(cfg,algorithm,seed,root)\n"
        "            if pause_after is not None and state=='incomplete' and meta and meta.get('training_status')=='paused' and meta.get('final_epoch')==pause_after:\n"
        "                print(f'SKIP already paused: {algorithm} seed {seed}',flush=True)\n"
        "                continue\n", "managed pause discovery")
    source = replace_once(source,
        "            if algorithm=='mbpo':cmd+=command_override(cfg)\n",
        "            if pause_after is not None:cmd+=['--pause-after',str(pause_after)]\n"
        "            if algorithm=='mbpo':cmd+=command_override(cfg)\n", "forward pause boundary")
    source = replace_once(source,
        "                after,_=inspect_training_run(cfg,algorithm,seed,root)\n"
        "                if after!='completed':raise RuntimeError(f'{algorithm} seed {seed}: workflow returned success without completed run metadata')\n",
        "                after,meta=inspect_training_run(cfg,algorithm,seed,root)\n"
        "                if pause_after is not None:\n"
        "                    if after!='incomplete' or not meta or meta.get('training_status')!='paused' or meta.get('final_epoch')!=pause_after:\n"
        "                        raise RuntimeError(f'{algorithm} seed {seed}: no committed pause boundary')\n"
        "                elif after!='completed':raise RuntimeError(f'{algorithm} seed {seed}: workflow returned success without completed run metadata')\n"
        "    if pause_after is not None:\n"
        "        print('Pause plan complete. Resume using the same experiment name and --resume (omit --pause-after).',flush=True)\n"
        "        return\n", "managed pause result")
    source = replace_once(source,
        "    p.add_argument('--resume',action='store_true',help='Resume incomplete runs from matching latest.pt')\n",
        "    p.add_argument('--resume',action='store_true',help='Resume incomplete runs from matching latest.pt')\n"
        "    p.add_argument('--pause-after',type=int,default=None,help='Pause at a scheduled checkpoint before frozen final epoch')\n", "pause CLI")
    return source


def transform_workflow08(source: str) -> str:
    source = replace_once(
        source, "    parser.add_argument('--device',default='cpu')\n",
        "    parser.add_argument('--device',choices=('cpu',),default='cpu')\n",
        "managed training CPU CLI",
    )
    source = replace_once(
        source,
        "    print('Weather uncertainty scenario: hypothetical; NOT calibrated NSRDB measurement accuracy')\n"
        "    print('Parameter SHA256:',spec_fingerprint(spec))\n",
        "    selected_spec=Path(args.uncertainty_spec).resolve()\n"
        "    default_spec=(Path(__file__).resolve().parents[2] / 'PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json').resolve()\n"
        "    if default_spec.is_file() and json.loads(selected_spec.read_text()) == json.loads(default_spec.read_text()):\n"
        "        print('Uncertainty interpretation: HYPOTHETICAL sensitivity assumption; NOT calibrated NSRDB measurement accuracy')\n"
        "    else:\n"
        "        print('Uncertainty interpretation: user-supplied assumptions; calibration status is not inferred by this runner')\n"
        "    print('Uncertainty specification:', selected_spec)\n"
        "    print('Parameter SHA256:',spec_fingerprint(spec))\n",
        "uncertainty interpretation in low-level trainer",
    )
    source = replace_once(source,
        "    args=parser.parse_args(argv)\n",
        "    parser.add_argument('--pause-after',type=int,default=None)\n"
        "    args=parser.parse_args(argv)\n", "child pause CLI")
    source = replace_once(source, "    trainer.train(epochs=args.epochs)\n",
        "    trainer.train(epochs=args.epochs,pause_after=args.pause_after)\n"
        "    if args.pause_after is not None:\n"
        "        from mbpo.audit_support import atomic_json, sha_file\n"
        "        run=Path(args.run_dir).resolve()\n"
        "        meta=json.loads((run/'run_metadata.json').read_text())\n"
        "        if meta.get('training_status')!='paused' or meta.get('final_epoch')!=args.pause_after:\n"
        "            raise RuntimeError('Training did not commit the requested pause')\n"
        "        from mbpo.audit_support import episode_commit\n"
        "        history=episode_commit(run/'episodes.csv',trainer.epoch,trainer.env_steps,meta['horizon'],updates=trainer.agent.updates)\n"
        "        atomic_json(run/'stage6_pause_receipt.json',{'epoch':args.pause_after,'checkpoint_sha256':sha_file(run/'latest.pt'),'history':history,'resumed':False})\n"
        "    elif receipt is not None and receipt.get('resumed'):\n"
        "        from mbpo.audit_support import atomic_json, sha_file\n"
        "        run=Path(args.run_dir).resolve()\n"
        "        meta=json.loads((run/'run_metadata.json').read_text())\n"
        "        if meta.get('training_status')=='completed':\n"
        "            meta['stage6_pause_receipt_sha256']=sha_file(receipt_path)\n"
        "            atomic_json(run/'run_metadata.json',meta)\n", "child pause forwarding")
    source = replace_once(source,
        "    if args.algorithm=='sac':\n",
        "    receipt_path=Path(args.run_dir).resolve()/'stage6_pause_receipt.json'\n"
        "    receipt=None\n"
        "    if args.resume is not None and receipt_path.is_file():\n"
        "        from mbpo.audit_support import sha_file\n"
        "        receipt=json.loads(receipt_path.read_text())\n"
        "        if not receipt.get('resumed') and sha_file(Path(args.resume))!=receipt['checkpoint_sha256']:\n"
        "            raise ValueError('Pause checkpoint changed before recovery')\n"
        "    if args.algorithm=='sac':\n", "pause receipt integrity")
    source = replace_once(source,
        "    trainer.train(epochs=args.epochs,pause_after=args.pause_after)\n",
        "    if receipt is not None and not receipt.get('resumed'):\n"
        "        from mbpo.audit_support import atomic_json\n"
        "        if trainer.epoch != receipt['epoch']:\n"
        "            raise ValueError('Restored epoch differs from pause receipt')\n"
        "        receipt['resumed']=True\n"
        "        atomic_json(receipt_path,receipt)\n"
        "    trainer.train(epochs=args.epochs,pause_after=args.pause_after)\n", "pause receipt after native recovery")
    return source


def transform_sac_workflow(source: str) -> str:
    source = replace_once(
        source,
        "    p.add_argument('--run-dir', default=str(ROOT / 'SAC_workspace/runs/sac_seed0'))\n",
        "    p.add_argument('--run-dir', required=True, help='Use outputs/paper_experiments/<name>/runs/... for managed experiments')\n",
        "SAC direct workflow output location",
    )
    source = replace_once(
        source, "    p.add_argument('--device', default='cpu')\n",
        "    p.add_argument('--device', choices=('cpu',), default='cpu')\n",
        "SAC direct workflow CPU CLI",
    )
    return source


def build_plan(root: Path):
    transforms = {
        "SB3_workspace/policy.py": transform_policy,
        "SB3_workspace/workflow.py": transform_workflow,
        "SAC_workspace/src/training/trainer.py": transform_sac_trainer,
        "MBPO_workspace/src/trainer.py": transform_mbpo_trainer,
        "PV_experiments/core.py": transform_core,
        "PV_experiments/train.py": transform_train,
        "MBPO_workspace/workflows/08_monte_carlo_train.py": transform_workflow08,
        "SAC_workspace/workflows/03_train.py": transform_sac_workflow,
    }
    plan = {}
    for relative, transform in transforms.items():
        old = read(root, relative).encode("utf-8")
        new_text = transform(old.decode("utf-8"))
        compile(new_text, relative, "exec")
        new = new_text.encode("utf-8")
        if new != old:
            plan[relative] = (old, new)

    requirements_rel = "SAC_workspace/requirements-sac.txt"
    old_req = read(root, requirements_rel)
    new_req = (PAYLOAD / "requirements-sac.txt").read_text(encoding="utf-8")
    reviewed_req = (
        "# Install in a SEPARATE Python 3.10/3.11 environment, not the legacy TF1/Ray MBPO env.\n"
        "# These are compatibility targets for source integration; full NSRDB runs must\n"
        "# be validated on the user's machine before research claims.\n"
        "numpy>=1.24,<2\n"
        "pandas>=1.5,<2.3\n"
        "pvlib>=0.10.4,<0.14  # 0.14+ removes read_psm3, used by existing NSRDB loader\n"
        "gym==0.26.2\n"
        "scipy>=1.10,<1.14\n"
        "torch>=2.1,<3\n"
        "matplotlib>=3.7,<3.10\n"
        "gymnasium==1.2.2\n"
        "stable-baselines3==2.7.1\n"
    )
    if old_req == new_req:
        pass
    elif old_req == reviewed_req:
        plan[requirements_rel] = (old_req.encode(), new_req.encode())
    else:
        raise RuntimeError(
            f"{requirements_rel} differs from both the reviewed baseline and the Stage 5 CPU manifest; "
            "review local dependency edits before applying"
        )

    env_rel = "environment/pv-experiment.yml"
    env_path = root / env_rel
    new_env = (PAYLOAD / "pv-experiment.yml").read_bytes()
    if env_path.exists():
        if env_path.read_bytes() != new_env:
            raise RuntimeError(f"{env_rel} already exists with different content; refusing to overwrite")
    else:
        plan[env_rel] = (None, new_env)

    test_rel = "MBPO_workspace/tests/test_stage5_training_recovery.py"
    test_path = root / test_rel
    new_test = (PAYLOAD / "test_stage5_training_recovery.py").read_bytes()
    if test_path.exists():
        if test_path.read_bytes() != new_test:
            raise RuntimeError(f"{test_rel} already exists with different content; refusing to overwrite")
    else:
        plan[test_rel] = (None, new_test)

    for rel, filename in (
        ("PV_experiments/readiness.py", "readiness.py"),
        ("MBPO_workspace/tests/test_stage6_readiness.py", "test_stage6_readiness.py"),
    ):
        target = root / rel
        data = (PAYLOAD / filename).read_bytes()
        if target.exists():
            if target.read_bytes() != data:
                raise RuntimeError(f"{rel} already exists with different content")
        else:
            plan[rel] = (None, data)
    return plan


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".stage5-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def compile_plan(root: Path, plan):
    for relative, (_old, new) in plan.items():
        if relative.endswith(".py"):
            compile(new.decode("utf-8"), str(root / relative), "exec")


def print_plan(plan, show_diff=False):
    print(f"Stage 5 source-contract preflight: PASS; {len(plan)} files require changes")
    for relative, (old, new) in plan.items():
        print(f"  {'ADD' if old is None else 'UPDATE'}: {relative}")
        if show_diff and old is not None:
            diff = difflib.unified_diff(
                old.decode("utf-8").splitlines(True),
                new.decode("utf-8").splitlines(True),
                fromfile=relative + " (before)",
                tofile=relative + " (after)",
            )
            sys.stdout.writelines(diff)


def restore(root: Path, backup_dir: Path, installed_hashes: dict):
    state_path = root / STATE_NAME
    state = json.loads(state_path.read_text(encoding="utf-8"))
    for relative, backup_rel in state["backups"].items():
        target = root / relative
        expected = installed_hashes.get(relative)
        if not target.is_file() or sha(target.read_bytes()) != expected:
            raise RuntimeError(f"Rollback refused: {relative} changed after installation")
        if backup_rel is not None and not (backup_dir / backup_rel).is_file():
            raise RuntimeError(f"Rollback refused: backup missing for {relative}")
    for relative, backup_rel in state["backups"].items():
        target = root / relative
        if backup_rel is None:
            target.unlink(missing_ok=True)
        else:
            write_atomic(target, (backup_dir / backup_rel).read_bytes())
    state_path.unlink(missing_ok=True)
    print("Stage 5 rollback completed; exact original bytes restored")


def run_full_tests(root: Path):
    command = [
        sys.executable, "-m", "pytest", "-q", "-ra",
        "SAC_workspace/tests",
        "SB3_workspace/tests",
        "MBPO_workspace/tests",
    ]
    print("Running the complete active regression suites:")
    print(" ".join(command))
    return subprocess.run(command, cwd=root, check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--rollback", action="store_true")
    parser.add_argument("--diff", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not root.is_dir():
        parser.error(f"Repository root does not exist: {root}")
    if args.verify and not args.apply:
        parser.error("--verify requires --apply")

    if args.rollback:
        state_path = root / STATE_NAME
        if not state_path.is_file():
            raise SystemExit("No Stage 5 installation state exists")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        restore(root, root / state["backup_dir"], state["installed_hashes"])
        return 0

    plan = build_plan(root)
    compile_plan(root, plan)
    if args.check:
        print_plan(plan, args.diff)
        return 0

    if not plan:
        print("Stage 5 already installed; zero files require changes")
        return run_full_tests(root) if args.verify else 0

    if (root / STATE_NAME).exists():
        raise RuntimeError("An existing Stage 5–7 installation has local changes; inspect before reinstalling")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_dir = root / BACKUP_ROOT / stamp
    backups = {}
    installed_hashes = {}
    for relative, (old, _new) in plan.items():
        if old is None:
            backups[relative] = None
        else:
            backup_rel = relative + ".before"
            path = backup_dir / backup_rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(old)
            backups[relative] = backup_rel

    try:
        for relative, (_old, new) in plan.items():
            write_atomic(root / relative, new)
            installed_hashes[relative] = sha(new)

        if build_plan(root):
            raise RuntimeError("Post-install idempotence check failed")

        state = {
            "schema": 1,
            "created_utc": stamp,
            "backup_dir": str(backup_dir.relative_to(root)),
            "backups": backups,
            "installed_hashes": installed_hashes,
        }
        write_atomic(
            root / STATE_NAME,
            json.dumps(state, indent=2, sort_keys=True).encode("utf-8"),
        )
        print(f"Stage 5 installed: {len(plan)} files changed")
        print(f"Exact backups: {backup_dir}")

    except BaseException:
        for relative in installed_hashes:
            backup_rel = backups[relative]
            target = root / relative
            if backup_rel is None:
                target.unlink(missing_ok=True)
            else:
                write_atomic(target, (backup_dir / backup_rel).read_bytes())
        (root / STATE_NAME).unlink(missing_ok=True)
        raise
    if args.verify:
        try:
            code = run_full_tests(root)
        except KeyboardInterrupt:
            restore(root, backup_dir, installed_hashes)
            raise
        if code != 0:
            print("Regression suite failed; restoring exact pre-install bytes.", file=sys.stderr)
            restore(root, backup_dir, installed_hashes)
            return code
    print("Stage 5–7 installation and idempotence: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
