# Geometry10 SB3 Native Workflow V4

**Purpose:** a narrowly corrected, source-guarded V4 refinement of the V3 native SB3 migration. It keeps V3's architecture and scientific protocol; it does not introduce a new SAC or MBPO algorithm.

## What V4 changes

1. Fixes the V3 installer fingerprint logic. Paths represented in the canonical V1 installation receipt are checked against their V1 postimage SHA-256 first; only untouched paths are checked against the base Git blob SHA-1. V3 checked the base pin first, which can falsely reject a valid V1 postimage. The `mbpo/audit_support.py` base pin is also corrected.
2. Makes SB3 actor initialization explicit with `log_std_init=0.0`, a closer migration candidate for the previous actor's unconstrained log-standard-deviation output. This is not weight-level equivalence; compare initial action dispersion before production training.
3. Expresses actuator energy as a time-invariant linear cost per degree, algebraically identical to the existing motor-energy formula. No reward values change under the current actuator parameters.
4. Adds an explicit 195-transition / 300-second timestamp-grid acceptance check and records the movement-cost contract and coefficients in `resolved_mdp`.
5. Adds offline installer tests for V1/base fingerprint precedence, V3-layering rejection, cost coefficients and grid consistency.

## What V4 deliberately preserves

- Official `stable_baselines3.SAC` and `SAC.learn()` own real environment collection, replay insertion/sampling, warm-up, actor/critic/entropy optimization and target updates.
- SAC-only uses the unmodified SB3 `ReplayBuffer`.
- MBPO uses one small SB3 replay subclass to combine native real replay with native-backed synthetic replay. It does not implement SAC losses or a separate SAC optimizer.
- The factorized weather/power PyTorch ensemble, Gaussian NLL, scenario-level model holdout, real-only fitting, one-step synthetic rollouts, model skill gate, support rejection and generation expiry remain project-specific.
- Geometry10 state/action semantics, simulator, 195-step horizon, five-minute sampling, physical energy accounting and independent validation/test scenarios remain unchanged.
- The outer experiment manager still commits one completed 195-step episode at a time. Each episode is executed by native `SAC.learn(total_timesteps=195, reset_num_timesteps=False)`; the manager does not manually collect actions or call SAC `.train()`.

## Important: source-tree requirement

V4 is intended for the canonical V1-installed source tree identified by `.geometry10_sb3_remaster_v1.json`. It is **not** a generic installer for an arbitrary checkout.

- Do not install the colleague's V2 ZIP: it is a six-document architecture/migration specification, not an executable patch.
- Do not install V3 first.
- Do not apply V4 on top of a V3 receipt.
- Do not edit hashes or bypass a fingerprint error.
- The local-only `SAC_workspace/src/evaluation/evaluation.py` must exist and pass the loader-interface check. The public GitHub snapshot does not contain this local file.

## Installation

Work on a dedicated branch and inspect your working tree first:

```bash
git status --short
git rev-parse HEAD
git switch -c SB3-native-workflow-v4
```

Extract this package at the repository root, then:

```bash
P=geometry10_sb3_native_v4

python "$P/install.py" --root . --dry-run
```

The dry run must list the complete plan and end with `DRY RUN ONLY`. If it reports a source mismatch, stop and send the full output. Do not edit the source or the fingerprint table.

If the dry run succeeds:

```bash
python "$P/install.py" --root . --apply
python "$P/install.py" --root . --dry-run
```

Install the pinned dependencies only after the source dry-run passes:

```bash
python -m pip install -r "$P/requirements-sb3.txt"
python -m pip check
```

V4 pins SB3 2.7.1 and Gymnasium 1.2.2 to avoid combining an RL lifecycle migration with a library-version upgrade.

## Acceptance sequence

```bash
python -m pytest -q "$P/tests/test_installer_offline.py"
python -m compileall -q SB3_workspace SAC_workspace MBPO_workspace PV_experiments mbpo
python check_geometry10_components.py
python "$P/verify_physical.py"
```

The native runtime suite requires the pinned SB3/Gymnasium dependencies:

```bash
python -m pytest -q SB3_workspace/tests/test_native_runtime.py
python "$P/verify_managed.py" --help
```

Then run the existing 45-episode, one-seed integration pilot with a new run name. Do not reuse a V1/V3 experiment directory or checkpoint. Run SAC-only and MBPO with paired seeds and identical physical/scenario protocols. Inspect the new `resolved_mdp.json`, episode CSV, native checkpoint, replay archive, validation and representation outputs before increasing the training budget.

## Reward and actuator model

The raw physical reward is:

\[
r_t^{\mathrm{raw}} =
P_{t+1}\frac{300}{3.6\times10^6}
-
\left(\kappa_\beta|\Delta\beta_t|+
      \kappa_\gamma|\Delta\gamma_t|\right)
\quad [\mathrm{kWh}]
\]

with:

\[
\kappa_\beta=\frac{\lambda P_{\mathrm{act}}}
 {3.6\times10^6\omega_\beta},\qquad
\kappa_\gamma=\frac{\lambda P_{\mathrm{act}}}
 {3.6\times10^6\omega_\gamma}.
\]

For the current defaults \(P_{\mathrm{act}}=30\) W, \(\omega_\beta=1.5\) deg/s, \(\omega_\gamma=2\) deg/s and \(\lambda=1\):

- tilt coefficient: \(5.5555556\times10^{-6}\) kWh/degree;
- azimuth coefficient: \(4.1666667\times10^{-6}\) kWh/degree;
- maximum sequential movement time: 150 s;
- maximum per-step movement cost: 0.00125 kWh (1.25 Wh).

The 300-second interval is used for gross PV energy and to verify that the full action domain is feasible. It does not multiply the movement cost. The V4 cost is algebraically identical to the previous \(P_{\mathrm{act}}\times t_{\mathrm{move}}\) formula, so it preserves the current physical reward values.

A continuous `Box([-1,1]^2)` means continuous-valued actions at discrete five-minute decision times; it does not mean a continuously changing action trajectory within a five-minute interval. The simulator still uses the selected target pose for the next interval's power calculation rather than integrating power along the slew trajectory. That remains an explicit discrete-time approximation.

## Verification limits

The offline installer and source-transformation tests can run without SB3 or the local NSRDB data. The real SB3 runtime, physical parity, exact checkpoint continuation and end-to-end evaluation/representation must pass on the user's `simple-worm` environment before production training. A successful dry-run is not evidence that these runtime gates have passed.


## Managed 45-episode integration pilot

The first managed pilot must use a fresh run directory and one seed. It exercises the 8,000-real-transition warm-up and post-warm-up optimization:

```bash
NAME=geom10_sb3_native_45ep_v4

python -m PV_experiments.train --name "$NAME" --seeds 0 --epochs 45 --device cpu --model-epochs 5 --model-max-train-samples 5000 --dry-run

python -m PV_experiments.train --name "$NAME" --seeds 0 --epochs 45 --device cpu --model-epochs 5 --model-max-train-samples 5000

python "$P/verify_managed.py" --name "$NAME" --seeds 0 --epochs 45
python -m PV_experiments.status --name "$NAME"

python -m PV_experiments.evaluate --name "$NAME" --mode smoke --draws 2
python -m PV_experiments.evaluate --name "$NAME" --mode model
python -m PV_experiments.evaluate --name "$NAME" --mode validation --draws 2

python -m PV_experiments.represent --name "$NAME" --kind collect --stage validation --scope representative --tag v4
python -m PV_experiments.represent --name "$NAME" --kind all --stage validation --with-trajectories --scope representative --trajectory-tag v4 --tag v4
```

Expected per algorithm: 8,775 real interactions and 1,550 SAC gradient updates. MBPO has four scheduled model-fit opportunities if the configured model-fit frequency is 195 steps. If model skill/holdout gates reject all synthetic data, the pilot has not fully exercised MBPO; inspect the metrics or run a larger fresh pilot. Do not disable the model gate.

Before a 200-episode/two-seed comparison, inspect the initial policy dispersion associated with `log_std_init=0.0` on representative Geometry10 observations and compare it with the legacy actor. V4 deliberately records this initialization rather than silently accepting SB3's much smaller default `-3`. The comparison is a migration diagnostic, not a reason to alter the physical reward or action space.
