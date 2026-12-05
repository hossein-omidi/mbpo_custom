"""No SB3 or NSRDB needed. Scope: numerical projection and guarded source transforms."""
import ast
import sys
import types
from types import SimpleNamespace
import numpy as np
import unittest
import apply


def circular(deg):
    r=np.deg2rad(deg);return np.array([np.sin(r),np.cos(r)])

def decode(pair):
    return np.clip(np.mod(np.rad2deg(np.arctan2(float(pair[0]),float(pair[1]))),360.),45.,315.)

def check(x):
    x=np.asarray(x,np.float32)
    if x.shape[-1]!=10 or not np.isfinite(x).all():raise ValueError('bad geometry fixture')
    return x


def fixture(az=180.,sun=90.,time=1.,temp=45.):
    x=np.array([.25,.05,.05,.5,*circular(az),.4,*circular(sun),time],np.float32)
    env=SimpleNamespace(unwrapped=SimpleNamespace(power_model='pvwatts_sapm',_last_power_result=SimpleNamespace(power_w=100.,cell_temperature_c=temp)))
    return env,x

class Offline(unittest.TestCase):
    def setUp(self):
        self.saved={k:sys.modules.get(k) for k in ('mbpo','mbpo.geometry10')}
        m=types.ModuleType('mbpo');m.__path__=[];g=types.ModuleType('mbpo.geometry10')
        g.AZIMUTH_CENTER_DEG=180.;g.AZIMUTH_HALF_RANGE_DEG=135.
        sys.modules['mbpo']=m;sys.modules['mbpo.geometry10']=g
        self.ns=dict(np=np,LOW=np.zeros(10),HIGH=np.ones(10),check_batch=check,STATE_DIM=10,POWER_NORM=2000.,PANEL_AZ=slice(4,6),decode_panel_azimuth=decode)
        exec(compile(apply.MODE_CODE,'mode','exec'),self.ns)
        self.project=self.ns['project_policy_observation']
    def tearDown(self):
        for k,v in self.saved.items():
            if v is None:sys.modules.pop(k,None)
            else:sys.modules[k]=v
    def test_projection(self):
        e,x=fixture(); np.testing.assert_allclose(self.project(e,x,'thermal6'),[.25,.05,.05,.5,0,.2],atol=1e-6)
        e,y=fixture(sun=250,time=0.);np.testing.assert_array_equal(self.project(e,x,'thermal6'),self.project(e,y,'thermal6'))
    def test_azimuth_and_temperature(self):
        for az,norm in [(45.,-1.),(180.,0.),(315.,1.)]:
            e,x=fixture(az=az,temp=-15.);v=self.project(e,x,'thermal6');self.assertAlmostEqual(float(v[4]),norm,places=6);self.assertAlmostEqual(float(v[5]),-.4,places=6)
    def test_reject_inconsistent_temperature(self):
        e,x=fixture();e.unwrapped._last_power_result.power_w=120.
        with self.assertRaises(ValueError):self.project(e,x,'thermal6')
        e,x=fixture(temp=None)
        with self.assertRaises(ValueError):self.project(e,x,'thermal6')
        e,x=fixture();e.unwrapped.power_model='legacy'
        with self.assertRaises(ValueError):self.project(e,x,'thermal6')
    def test_exact_anchor_guard(self):
        self.assertEqual(apply.replace('a','a','b'),'b')
        for s in ('','aa'):
            with self.assertRaises(ValueError):apply.replace(s,'a','b')
    def test_config_change(self):
        source="""# Optional experimental collection schedule; None preserves original IID training.\nTRAINING_BLOCKS = None\ndef f(power_model):\n    algo = {}\n    protocol = {\n        'version': 'pv_nsrdb_month_stratified_v1',}\n    return algo, protocol\n"""
        new=apply.config(source);ns={};exec(compile(new,'configfixture','exec'),ns)
        self.assertEqual(ns['f']('pvwatts_sapm')[0],{})
        ns['POLICY_OBSERVATION_MODE']='thermal6';self.assertEqual(ns['f']('pvwatts_sapm')[0],{'policy_observation_mode':'thermal6'})
        with self.assertRaises(ValueError):ns['f']('legacy')

    def test_reference_fixture_isolation(self):
        from unittest.mock import patch
        source = """class Reference(unittest.TestCase):
    def runTest(self):
        if True:
            root=base=compact=skeleton=None
            with (patch.object(reference, 'ROOT', root),
                  patch.object(reference, '_BASE', base),
                  patch.object(reference, '_REFERENCE', compact),
                  patch.object(reference, '_SKELETON', skeleton)):
                cfg = reference.load_config(require_data=False, power_model='legacy')
            self.assertTrue(cfg.train_env['randomize_initial_orientation'])
            self.assertFalse(cfg.eval_env['randomize_initial_orientation'])
"""
        # Synthetic loader with the inspected production override behavior.
        original = dict(focus_episodes=1,fixed_initial_orientation=True,focus_ids=['2023-04-02'])
        ref=SimpleNamespace(ROOT=1,_BASE=2,_REFERENCE=3,_SKELETON=4,
            TRAINING_BLOCKS=original,POLICY_OBSERVATION_MODE='thermal6')
        calls=[]
        def load_config(**kwargs):
            assert ref.POLICY_OBSERVATION_MODE=='geometry10'
            blocks=ref.TRAINING_BLOCKS;calls.append(blocks)
            return SimpleNamespace(train_env={'randomize_initial_orientation':blocks is None or not blocks['fixed_initial_orientation']},
                eval_env={'randomize_initial_orientation':False},protocol={} if blocks is None else {'training_blocks':blocks})
        ref.load_config=load_config
        ns=dict(unittest=unittest,patch=patch,reference=ref)
        exec(compile(apply.reference_test(source),'reference_fixture','exec'),ns)
        ns['Reference']().runTest()
        self.assertIs(ref.TRAINING_BLOCKS,original)
        self.assertEqual(ref.POLICY_OBSERVATION_MODE,'thermal6')
        self.assertIsNone(calls[0]);self.assertEqual(calls[1]['focus_ids'],['2018-01-01'])
    def test_pause_fixture_schema(self):
        source="""def train_episode(owner):
    return dict(epoch=owner.epoch,env_steps=owner.env_steps,return_kwh=.09,alpha=.9,model_fits=0,
                synthetic_accepted=0,mean_model_batch=0.)
"""
        ns={};exec(compile(apply.pause_test(source),'pause_fixture','exec'),ns)
        result=ns['train_episode'](SimpleNamespace(epoch=2,env_steps=4))
        self.assertEqual(result['scenario_id'],'train-day')
        self.assertEqual(result['epoch'],2);self.assertEqual(result['return_kwh'],.09)
    def test_atomic_write_preserves_bytes_and_permissions(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'source.py';path.write_bytes(b'old\r\n');path.chmod(0o640)
            original=path.read_bytes().decode('utf-8')
            apply.atomic_source_write(path,'new\n')
            self.assertEqual(path.read_bytes(),b'new\n')
            self.assertEqual(path.stat().st_mode & 0o777,0o640)
            apply.atomic_source_write(path,original)
            self.assertEqual(path.read_bytes(),b'old\r\n')

if __name__=='__main__':unittest.main()
