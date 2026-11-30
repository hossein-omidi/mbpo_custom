"""Targeted regression tests: do not publish partial rewards or invalid oracle upper bounds."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys
import types
import numpy as np
from MBPO_workspace.src.advanced_suite import _read_eval, export_detail
from MBPO_workspace.src.evaluation import ideal_instantaneous_poa
from MBPO_workspace.tests.test_advanced_suite_v5 import sample_paths, setup_dir
from MBPO_workspace.tests.test_y_poa_reference import MinimalEnv

class ScientificSafetyTests(unittest.TestCase):
    def test_partial_reward_column_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            setup_dir(root,sample_paths(),rich=True)
            fp=root/'trajectories_detailed.csv'
            with fp.open(newline='') as f:
                r=csv.DictReader(f); fields=r.fieldnames;rows=list(r)
            row=next(x for x in rows if x['method']=='sac' and x['step']=='3')
            row['net_step_kwh']=''
            with fp.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
            with self.assertRaisesRegex(ValueError,'Partly missing'):
                _read_eval(root)

    def test_oracle_rejects_failure_to_dominate_fixed(self):
        from MBPO_workspace.tests.test_y_poa_reference import recorded_fixed_path
        env=MinimalEnv(); fixed=recorded_fixed_path(env)
        # Corrupt paired fixed DC power: a certified gross reference must refuse it.
        fixed['power'][0]=1e6
        with self.assertRaisesRegex(RuntimeError,'below fixed DC power'):
            ideal_instantaneous_poa(None,fixed,env=env)

if __name__=='__main__':unittest.main()
