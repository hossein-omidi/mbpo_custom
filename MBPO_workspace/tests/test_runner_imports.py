import unittest
from pathlib import Path

class ArchitectureTest(unittest.TestCase):
    def test_modern_pipeline_no_ray_or_tf(self):
        root=Path(__file__).resolve().parents[1]/'src'
        for name in ('config.py','trainer.py','dynamics.py','replay.py','evaluation.py','plots.py'):
            text=(root/name).read_text(encoding='utf-8')
            self.assertNotIn('import tensorflow',text)
            self.assertNotIn('from ray import',text)
            self.assertNotIn('import ray',text)
    def test_shared_sac_environment_and_optimizer(self):
        root=Path(__file__).resolve().parents[2]
        for rel in ('MBPO_workspace/src/trainer.py','SAC_workspace/src/training/trainer.py'):
            source=(root/rel).read_text(encoding='utf-8')
            self.assertIn('from SB3_workspace.workflow import attach_native, run_native_episode, restore_replay',source)
            self.assertIn('from SAC_workspace.src.environment.environment import SACEnvironment',source)
        workflow=(root/'SB3_workspace/workflow.py').read_text(encoding='utf-8')
        self.assertIn('NativePolicy(',workflow)
        self.assertIn('model.learn(',workflow)
        self.assertIn('rb.model_pool = o.model_pool',workflow)

if __name__=='__main__':unittest.main()
