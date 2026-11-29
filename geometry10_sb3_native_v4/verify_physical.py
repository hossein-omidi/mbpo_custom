#!/usr/bin/env python3
"""Mandatory local NSRDB-backed Gymnasium/direct environment parity check."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
from SB3_workspace.env import PVEnv, validate_reference_grid
from SAC_workspace.src.config.config import load_config
from SAC_workspace.src.environment.environment import SACEnvironment
from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol


def main():
    cfg=load_config(require_data=True)
    protocol=build_scenario_protocol(cfg.manifest,cfg.protocol)
    sid=protocol['train_ids'][0]
    direct=SACEnvironment(cfg.train_env); wrapped=SACEnvironment(cfg.train_env)
    try:
        validate_reference_grid(direct); validate_reference_grid(wrapped)
        direct.seed(741); s=direct.reset(scenario_id=sid,realization_id=0)
        adapter=PVEnv(wrapped)
        t,_=adapter.reset(seed=741,options={'scenario_id':sid,'realization_id':0})
        np.testing.assert_array_equal(s,t)
        rng=np.random.default_rng(744)
        raw=0.; adapter_raw=0.
        for i in range(direct.horizon):
            a=rng.uniform(-1,1,2).astype(np.float32)
            s,r,d,info=direct.step(a); t,q,term,trunc,other=adapter.step(a)
            np.testing.assert_array_equal(s,t)
            np.testing.assert_allclose(r,q,rtol=0,atol=1e-12)
            assert bool(d)==term==(i+1==direct.horizon) and not trunc
            assert info['scenario_id']==other['scenario_id']==sid
            for k in ('energy_kwh','movement_cost','power_dc_w'):
                np.testing.assert_allclose(info[k],other[k],rtol=0,atol=1e-12)
            raw+=r;adapter_raw+=q
        assert raw==adapter_raw
        print(f'PASS: exact physical adapter parity over {direct.horizon} transitions; scenario {sid}, return {raw:.10f} kWh')
    finally:
        direct.close();wrapped.close()

if __name__=='__main__': main()
