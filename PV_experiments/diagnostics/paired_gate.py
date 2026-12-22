"""Check one-step forks against an untouched, identically seeded training plant."""

import argparse
import json
from pathlib import Path
import numpy as np
from SAC_workspace.src.config.config import load_config
from SAC_workspace.src.environment.environment import SACEnvironment
from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol
from SB3_workspace.env import PVEnv, THERMAL6_SOLAR_RELATIVE
from SB3_workspace.variants import branch_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uncertainty-spec", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = load_config(weather_uncertainty=json.loads(args.uncertainty_spec.read_text()))
    split = build_scenario_protocol(cfg.manifest, cfg.protocol)
    rng = np.random.default_rng(args.seed)
    ids = sorted(split["train_ids"])
    plants = []
    try:
        for _ in range(2):
            p = SACEnvironment(cfg.train_env)
            plants.append(p)
            p.seed(args.seed)
        live, control = [
            PVEnv(p, observation_mode=THERMAL6_SOLAR_RELATIVE) for p in plants
        ]
        for sid in (ids[0], ids[-1]):
            opts = dict(scenario_id=sid)
            np.testing.assert_array_equal(
                live.reset(options=opts)[0], control.reset(options=opts)[0]
            )
            for i in range(live.physical.horizon):
                a = rng.uniform(-1, 1, 2).astype(np.float32)
                branch_step(live, -a)
                _, forecast, predicted, terminal, meta = branch_step(live, a)
                x, r, done, _, info = live.step(a)
                y, s, end, _, ref = control.step(a)
                np.testing.assert_array_equal(x, y)
                np.testing.assert_array_equal(forecast, y)
                if (
                    (r, done) != (s, end)
                    or (predicted, terminal) != (s, end)
                    or any(info.get(k) != v or ref.get(k) != v for k, v in meta.items())
                ):
                    raise RuntimeError(f"Branch mismatch on {sid} at {i}")
            print("Matched", sid, i + 1, "transitions, including terminal", flush=True)
    finally:
        for p in plants:
            p.close()


if __name__ == "__main__":
    main()
