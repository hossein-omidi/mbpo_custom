#!/usr/bin/env python3
"""Non-mutating dependency and runtime preflight for Geometry10 SB3/MBPO.

No package is installed, removed, upgraded, or downgraded by this script.
"""
from __future__ import annotations

import importlib.metadata as metadata
import os
import subprocess
import sys
import warnings

from packaging.specifiers import SpecifierSet
from packaging.version import Version


SPECS = {
    "numpy": ">=1.24,<2",
    "pandas": ">=1.5,<2.3",
    "scipy": ">=1.10,<1.14",
    "pvlib": ">=0.10.4,<0.14",
    "gym": "==0.26.2",
    "gymnasium": "==1.2.2",
    "stable-baselines3": "==2.7.1",
    "torch": ">=2.3,<3",
    "matplotlib": ">=3.7,<3.10",
}


def main() -> int:
    failures = []
    print("=== Geometry10 modern SB3/MBPO environment preflight ===")
    print("Python:", sys.version.replace("\n", " "))
    if not ((3, 10) <= sys.version_info[:2] < (3, 13)):
        failures.append("Python must be 3.10, 3.11, or 3.12 for this validated stack.")

    for name, spec in SPECS.items():
        try:
            raw = metadata.version(name)
            ok = Version(raw) in SpecifierSet(spec)
            print(f"{name:22s} {raw:18s} {'OK' if ok else 'OUT OF RANGE: ' + spec}")
            if not ok:
                failures.append(f"{name} {raw} is outside {spec}")
        except metadata.PackageNotFoundError:
            print(f"{name:22s} MISSING")
            failures.append(f"{name} is not installed")

    # Show the source and declared requirements of the distribution reported
    # by the user's pip check. Do not assume it belongs to this repository.
    try:
        dist = metadata.distribution("simple-worm")
        print("\n=== Separate 'simple-worm' distribution metadata ===")
        print("Version:", dist.version)
        print("Installed location:", dist.locate_file(""))
        print("direct_url.json:", dist.read_text("direct_url.json") or "(not present)")
        print("Requires-Dist:")
        for requirement in dist.requires or []:
            print("  ", requirement)
    except metadata.PackageNotFoundError:
        print("\nNo installed distribution named 'simple-worm' was found.")

    # Imports and numerical smoke tests.
    try:
        import numpy as np
        import pandas as pd
        import scipy
        import torch
        import gymnasium
        import pvlib
        import pvlib.iotools
        import stable_baselines3
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: F401

        if not hasattr(pvlib.iotools, "read_psm3"):
            failures.append("pvlib.iotools.read_psm3 is missing; the current NSRDB loader requires it.")
        idx = pd.DatetimeIndex(["2024-06-21T12:00:00Z"])
        solar = pvlib.solarposition.get_solarposition(
            idx, latitude=35.7, longitude=51.4
        )
        if not np.isfinite(solar[["zenith", "azimuth"]].to_numpy()).all():
            failures.append("PVLib solar-position smoke test returned non-finite values.")
        print("\nPVLib solar-position smoke test: PASS")

        layer = torch.nn.Linear(4, 2)
        x = torch.randn(8, 4)
        loss = layer(x).square().mean()
        loss.backward()
        print("PyTorch CPU forward/backward: PASS")
        print("PyTorch CUDA runtime:", torch.version.cuda)
        if torch.cuda.is_available():
            z = torch.randn(64, 64, device="cuda", requires_grad=True)
            (z @ z).mean().backward()
            torch.cuda.synchronize()
            print("PyTorch CUDA device:", torch.cuda.get_device_name(0))
            print("PyTorch CUDA forward/backward: PASS")
        else:
            print("CUDA unavailable; CPU remains usable. Do not select device='cuda'.")

        # Tiny CPU-only SAC learning test using the installed Gymnasium/SB3 pair.
        class SmokeEnv(gymnasium.Env):
            metadata = {"render_modes": []}

            def __init__(self):
                super().__init__()
                self.observation_space = gymnasium.spaces.Box(
                    low=-1.0, high=1.0, shape=(3,), dtype=np.float32
                )
                self.action_space = gymnasium.spaces.Box(
                    low=-1.0, high=1.0, shape=(2,), dtype=np.float32
                )
                self.n = 0

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                self.n = 0
                return np.zeros(3, dtype=np.float32), {}

            def step(self, action):
                self.n += 1
                obs = np.full(3, min(self.n / 10.0, 1.0), dtype=np.float32)
                reward = -float(np.square(np.asarray(action)).sum())
                terminated = self.n >= 8
                return obs, reward, terminated, False, {}

        from stable_baselines3 import SAC

        env = SmokeEnv()
        model = SAC(
            "MlpPolicy", env,
            learning_starts=4,
            buffer_size=64,
            batch_size=4,
            train_freq=1,
            gradient_steps=1,
            policy_kwargs={"net_arch": [16, 16]},
            device="cpu",
            seed=7,
            verbose=0,
        )
        model.learn(total_timesteps=16)
        env.close()
        if model.num_timesteps != 16:
            failures.append("SB3 SAC smoke run did not complete 16 transitions.")
        print("SB3 2.7.1 + Gymnasium SAC CPU smoke test: PASS")

    except Exception as exc:
        failures.append(f"Runtime smoke test failed: {type(exc).__name__}: {exc}")

    # Gym is intentionally retained for the legacy project adapter; the warning
    # printed on import is expected for Gym 0.26.2 and is not an SB3 failure.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import gym
        print("Legacy Gym import:", gym.__version__, "(retained for legacy adapter)")
    except Exception as exc:
        failures.append(f"Legacy Gym import failed: {type(exc).__name__}: {exc}")

    print("\n=== pip check ===")
    check = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        capture_output=True, text=True,
    )
    if check.stdout.strip():
        print(check.stdout.strip())
    if check.stderr.strip():
        print(check.stderr.strip())
    if check.returncode != 0:
        failures.append(
            "pip check is not clean. Resolve the reported distribution metadata "
            "conflict before a long training run; this script will not alter packages."
        )
    else:
        print("pip check: PASS")

    if failures:
        print("\nPREFLIGHT: NOT READY")
        for item in failures:
            print(" -", item)
        return 1

    print("\nPREFLIGHT: PASS")
    print("No package changes were made.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
