"""Pure orchestration tests. No scientific outcomes or native training mocked as evidence."""
from pathlib import Path
import json, os, subprocess, sys, tempfile

RUNNER = Path(__file__).with_name('run_pv_experiment.sh')

def check():
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/'PV_experiments').mkdir()
        for f in ('train.py','represent.py'): (root/'PV_experiments'/f).touch()
        (root/'MBPO_workspace/src').mkdir(parents=True)
        source=root/'MBPO_workspace/src/sample_complexity.py'
        source.write_text('    if metadata.get("run_schema") != 3:\n')
        def call(*args, ok=True, env=None):
            p=subprocess.run(['bash',str(RUNNER),'--root',str(root),*args],text=True,capture_output=True,env=env)
            assert (p.returncode==0)==ok,(args,p.returncode,p.stdout,p.stderr)
            return p.stdout+p.stderr
        count=0
        s=call('--name','smoke','--profile','smoke','--hypothetical','--dry-run');count+=1
        assert '--epochs 5' in s and '--seeds 0' in s and '--mode smoke' in s and '--kind training' in s
        assert '--kind learning' not in s and '--kind collect' not in s and '--mode validation' not in s
        s=call('--name','pilot','--profile','pilot','--hypothetical','--pause-after','150','--dry-run');count+=1
        assert '--epochs 200' in s and '--pause-after 150' in s and 'PV_experiments.evaluate' not in s
        s=call('--name','production','--profile','long','--pilot','pilot','--scope','full','--dry-run');count+=1
        assert 'PV_experiments.readiness --pilot pilot --production-name production' in s
        assert '--epochs 2000' in s and '--draws 100' in s and '--kind collect' in s
        assert '--kind all --stage validation' in s and '--with-trajectories --scope full' in s
        assert 'PV_experiments.advanced_report' in s
        assert not (root/'outputs').exists()
        call('--name','unsafe','--profile','long','--hypothetical','--dry-run',ok=False);count+=1
        base=root/'outputs/paper_experiments/pilot';base.mkdir(parents=True)
        (base/'experiment.json').write_text(json.dumps({'seeds':[0,1],'epochs':200}))
        run=base/'runs/sac_seed0';run.mkdir(parents=True)
        (run/'run_metadata.json').write_text(json.dumps({'evaluation_interval_episodes':50,'sustain_checkpoints':2}))
        ev=base/'evaluations/validation/seed0';ev.mkdir(parents=True)
        (ev/'mc_summary.json').write_text(json.dumps({'draws_per_day':7}))
        s=call('--name','pilot','--profile','pilot','--resume','--dry-run');count+=1
        cmd=next(x for x in s.splitlines() if 'PV_experiments.train' in x)
        assert '--resume' in cmd and '--epochs' not in cmd and '--seeds' not in cmd
        assert '--mode validation --draws 7' in s
        call('--name','pilot','--phase','post','--stage','test','--dry-run',ok=False);count+=1
        s=call('--name','pilot','--phase','post','--stage','test','--confirm-test','--draws','10','--scope','full','--dry-run');count+=1
        assert '--mode test --draws 10 --confirm-test' in s and '--kind trajectories --stage test' in s
        assert '--mode model' not in s and '--kind learning' not in s and '--kind calendar --stage test' in s
        call('--name','pilot','--phase','eval','--draws','9','--dry-run',ok=False);count+=1
        call('--name','pilot','--phase','train','--epochs','201','--resume','--dry-run',ok=False);count+=1
        s=call('--name','pilot','--phase','figures','--tag','v2','--trajectory-tag','v1','--dry-run');count+=1
        assert 'PV_experiments.evaluate' not in s and '--tag v2' in s and '--trajectory-tag v1' in s
        s=call('--name','pilot','--phase','post','--seeds','1','--figures','evaluation','--advanced','none','--dry-run');count+=1
        assert 'PV_experiments.report' not in s and '--kind evaluation' in s and '--kind learning' not in s
        call('--name','pilot','--phase','figures','--seeds','0','--figures','learning','--advanced','none','--dry-run',ok=False);count+=1
        source.write_text('    if metadata.get("run_schema") != 2:\n')
        s=call('--name','pilot','--phase','post','--dry-run',ok=False);count+=1
        assert 'postprocessing_schema3.patch' in s and '--mode smoke' not in s
        source.write_text('    if metadata.get("run_schema") != 3:\n')
        # Prove that a real child-process failure stops all downstream modules.
        dispatcher=root/'dispatcher'; logfile=root/'commands.jsonl'
        dispatcher.write_text(f'#!{sys.executable}\n'+'''import json,os,sys
if sys.argv[1:2]==['-']:
    os.execv(os.environ['REAL_PY'],[os.environ['REAL_PY'],*sys.argv[1:]])
with open(os.environ['CALL_LOG'],'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')
if sys.argv[1:3]==['-m','PV_experiments.evaluate']: sys.exit(17)
''')
        dispatcher.chmod(0o755)
        env=dict(os.environ,REAL_PY=sys.executable,CALL_LOG=str(logfile))
        call('--name','pilot','--phase','post','--python',str(dispatcher),ok=False,env=env);count+=1
        commands=[json.loads(line) for line in logfile.read_text().splitlines()]
        assert len(commands)==1 and commands[0][:2]==['-m','PV_experiments.evaluate']
        print(f'{count} orchestration checks passed (CLI routing/guards only).')

if __name__=='__main__': check()
