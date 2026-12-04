# V2 revision notes — read before installation

This replaces the original focused/rehearsal V1 package; **do not install both**. Target is `SB3-probabilistic-gate-v1`, commit `a2734aa4a63c95bbb81ebd1cd70fb8e93cb6c762`. The submitted alternative ZIP targets `SB3-V1-Server` and is not compatible. Keep the 64×64 actor/critic and 50,000 native replay settings on the current branch; no changes to architecture, sampling or reward. If a modified source fails the exact-blob guard, stop and inspect differences rather than bypassing it. Use a fresh branch and commit/save local work before applying; no persistent backup is added, but the installer automatically restores original bytes on failure. The scheduler is disabled on install. V2 uses a different protocol mode (`focused_day_blocks_v2`) so archived V1 schedules cannot be silently reinterpreted.

## Adopted corrections

- Fresh deterministic focus permutation each complete pass, without identical consecutive focus anchors at pass boundaries. Explicit 2-day cohorts alternate; random access reconstructs any episode without advancing a checkpoint RNG. The full-catalogue default may not complete even one focus pass in a typical run; use explicit TRAIN focus IDs to test repeated passes over a small cohort. Rehearsal always draws distinct dates from the full training partition, excluding the current focus date.
- Strict-block feasibility bound: `1 + (R + H*B - 2)//(H*B)`, further limited by available focus dates and episode budget. The model requires at least `m + 2*max(8,m)` distinct days when its probabilistic gate is enabled (24 at m=8). A count alone does not ensure the persistent inner roles have enough days. The native paired manager still permits a strict real-only diagnostic with a warning; never present it as active MBPO. The preview reports the actual maximum active-day count at episode boundaries for the proposed schedule, which can be tighter than the upper bound. `mbpo_day_count_structurally_possible=true` means only that the necessary count is not ruled out; it is not acceptance or readiness.
- Shared audit of actual episode order, interaction counts and fixed-draw seed consistency in readiness and completed paired evaluation/report/representation. Fixed weather seeds must also agree across paired methods. No new history columns. No-fitted-ensemble representation reports `unavailable_no_completed_fits` rather than failing on an empty CSV. No fake scores or curves.
- Optional offline retention audit (see below). No additional online evaluation, no model gate relaxation, no new production dependencies.

## Optional forgetting / retention audit

After the complete managed experiment has been sealed, from the repository root:

```bash
python "$P/evaluate_retention.py" --name "$EXP" --seed 0 --max-days 3 --stride 1 --out "outputs/retention_${EXP}_seed0"
```

Use `--days` followed by the exact encountered focus dates to select a fixed panel of training days. `--stride 2` halves the approximate number of periodic snapshots while retaining the final one; `--draw` overrides the fixed diagnostic realization. The tool checks the existing completed paired-run seals and frozen config/physical/protocol identity, loads native policies using the existing evaluation loader and sealed actor snapshots, and reuses the physical single-day evaluator with identical draw and pose for the astronomical reference and both controllers. It writes `training_cohort_learning.csv`, per-date plots, and `retention_metadata.json` including exact source snapshot hashes. No managed run is modified. It is an in-sample, fixed-draw diagnostic, not independent validation or proof of forgetting/convergence. The peak drop is `max(0, previous observed post-exposure peak gain - current gain)`; unavailable before a previous post-exposure checkpoint. Evaluation has not been run with native SB3/NSRDB in the authoring environment. For 1000 episodes and 50-episode checkpoint spacing, 3 dates and both algorithms require 120 additional policy episodes, plus 3 astronomical reference episodes. This overhead is opt-in and must be excluded from real training interaction counts.

---


Target: `hossein-omidi/mbpo_custom`, branch `SB3-probabilistic-gate-v1`, reviewed commit `a2734aa4a63c95bbb81ebd1cd70fb8e93cb6c762`. This patch is a controlled **collection schedule experiment**, not an architecture rewrite or a convergence guarantee. It is an alternative to, not an add-on to, the previous repeated-day shuffled-cycle scheduler patch. Use a fresh branch/worktree from the reviewed version. It retains the corrected probabilistic gate already in that branch.

## Design

An episode remains exactly one 195-transition simulated tracking day. The 300-second agent/weather clock, 15-second integration, Geometry10 observation/action, physical reward, native SB3 learner, actor/critics, entropy, optimizer, ensemble, and real/model replay implementations remain unchanged.

The default installation is inactive (`TRAINING_BLOCKS = None`), preserving the existing weighted IID scheduler. When enabled, the frozen outer train/validation/test partition remains unchanged. Each complete pass uses a deterministic seed-specific permutation of eligible focus dates, with the boundary constraint described above. The optional `focus_ids` subset can include previously successful TRAIN dates representing clear, overcast and variable weather. Otherwise all original TRAIN dates are eligible as focus dates. Neither validation nor test dates can be used as focus or rehearsal dates. There is no automatic cloud classification: random calendar days do not guarantee weather-regime balance. `train_probabilities` still records the original partition weights; it is not the realized distribution of a focused experiment. Nonuniform original weights are rejected in block mode rather than silently reinterpreted.

Each block begins with `rehearsal_episodes` distinct, randomly sampled TRAIN days excluding its focus date, followed by `focus_episodes` consecutive repetitions of the focus date. Rehearsal sets are sampled independently between blocks and can overlap. The schedule is a pure function of the completed-episode index, frozen protocol, and paired training seed. The RNG streams are independent of policy exploration. Both algorithms execute the same sequence for each paired seed. Same historical date does not imply the same action, observed state trajectory or episode return.

A block with 150 diverse days and 100 focus episodes contains 48,750 real transitions. At each completed block the existing 50,000-transition buffer retains at least those 151 distinct historical days. Actual selection/acceptance-role counts can still fail, and the gate remains fail-closed. Strict 100-consecutive-episode blocks with the reference capacity retain at most 4 historical days, insufficient for the 24-day total minimum across all three model roles. The installer does not change model admission or enlarge replay to disguise this limitation. A strict paired run can execute, but MBPO will be real-only with these settings; it cannot establish model-based sampling savings. A warning is emitted for structurally impossible strict configurations and hybrid blocks exceeding replay capacity.

`fixed_draw=0` fixes an enabled uncertainty realization within each historical day; the profile remains time-varying. Different dates have distinct seed identities. `fixed_initial_orientation=True` gives the reference 30°/180° reset pose for all training episodes. `fixed_draw=None` and `fixed_initial_orientation=False` re-enable original weather/pose randomness. These are frozen experimental conditions, not changes to the physical MDP transition equations. All evaluation continues on the existing disjoint held-out days using the original evaluation reset settings and common weather realizations. No future meteorological values are introduced into policy inputs.

## Install

From the repository root, with no active training process using the checkout:

```bash
conda activate pv-experiment
# Optional but recommended: preserve your previous branch for archived runs.
git switch -c SB3-focused-day-blocks-v2
P=geometry10_block_schedule_v2
python "$P/apply.py" --root . --check --write-patch geometry10_block_schedule_v2.patch
python "$P/apply.py" --root . --apply --verify
```

Extract the package in the repository root first. `--check` is read-only except the explicitly requested generated Git diff. Do not separately apply that generated diff if using the installer. Each modified source must match its exact reviewed Git blob; anchors must occur exactly once and proposed source is compiled before writing. The installer restores its own exact original bytes if the native regression suite or Git whitespace check fails. It refuses to overwrite an existing new test file. No dependency changes, no deletion of checkpoints, no remote writes. No concurrent modifications while installing. `--verify` runs the full active SAC, SB3, MBPO and scientific representation test suites. Do not proceed if these fail.

## Configure (one setting)

Edit `SAC_workspace/src/config/config.py`. Replace `TRAINING_BLOCKS = None` with:

```python
TRAINING_BLOCKS = dict(
    focus_episodes=100,
    rehearsal_episodes=150,
    fixed_draw=0,
    fixed_initial_orientation=True,
    focus_ids=None,
)
```

`focus_ids=None` selects random focus days from the full training catalogue. To use your successful clear/overcast/variable diagnostic days, replace None with their actual ISO date strings (at least two distinct TRAIN dates). Retrieve them from the diagnostic metadata; do not guess or use validation/test dates. Focus dates are permuted deterministically for every complete pass. At a pass boundary, a first/second swap prevents the previous focus date from being selected again immediately (for two dates, fixed alternation is necessary). With rehearsal, a rehearsal date can coincide with the previous focus date; phase lengths remain exact. Rehearsal still uses the entire eligible TRAIN pool. Examples of other experimental settings:

```python
# Strict focus diagnostic, not a viable MBPO sample-efficiency experiment with 50k replay:
TRAINING_BLOCKS = dict(focus_episodes=100, rehearsal_episodes=0,
                       fixed_draw=0, fixed_initial_orientation=True)
# Generalization experiment: keep block design, randomize weather and initial pose:
TRAINING_BLOCKS = dict(focus_episodes=100, rehearsal_episodes=150,
                       fixed_draw=None, fixed_initial_orientation=False)
# Original scheduler:
TRAINING_BLOCKS = None
```

Choose one configuration before starting a fresh named experiment. Do not change settings mid-run. Changing source configuration changes the source identity; preserve older code for old experiment evaluation/recovery. Run the focused new suite again after configuration if desired:

```bash
python -m pytest -q SB3_workspace/tests/test_day_block_schedule_v2.py
python "$P/inspect_schedule.py" --epochs 1000 --seed 0 --csv focused_plan_seed0.csv
```

Preview uses the actual local catalogue and frozen partition. It does not collect simulated transitions. Check focus dates/weather classes before a long run. No automatic balancing by cloud regime is claimed.

## Re-certify and train

Because the physical source identity includes the config and protocol files, regenerate the physical certificate even though physical equations have not changed. Do this after selecting the final settings, and with the exact uncertainty specification for the run:

```bash
SPEC=PostProcessing_MC_patch/examples/hypothetical_uncertainty_5pct.json
python geometry10_multirate_v1/verify_convergence.py --uncertainty-spec "$SPEC" --draw-ids 0,1 --out multirate_convergence.json
python PostProcessing_MC_patch/tools/verify_mc_environment.py --uncertainty-spec "$SPEC" --convergence-report multirate_convergence.json --out multirate_physical_audit.json
```

Use your intended uncertainty assumptions, not necessarily the hypothetical example. The managed entry point performs its own preflight. Use the same specification and unchanged source for both methods. Start with a paired pilot of 1,000 episodes (four blocks), pausing at 450 (inside the second focus block, and on the existing checkpoint/evaluation grid). This exercises native pause/resume and the subsequent switch. One seed is useful for debugging; two paired seeds are recommended for the readiness gate.

```bash
EXP=focused100_rehearsal150_pilot_v2
python -m PV_experiments.train --name "$EXP" --seeds 0:1 --epochs 1000 --device cpu --uncertainty-spec "$SPEC" --pause-after 450
python "$P/inspect_schedule.py" --run "outputs/paper_experiments/$EXP/runs/sac_seed0" --csv focused_sac_seed0_pause.csv
python "$P/inspect_schedule.py" --run "outputs/paper_experiments/$EXP/runs/mbpo_seed0" --csv focused_mbpo_seed0_pause.csv
python -m PV_experiments.train --name "$EXP" --resume
```

At 1,000 episodes there are 195,000 real interactions and 374,000 native SAC optimizer iterations per run under the existing warm-up and update ratio. Exactly 400 episodes are focused (four anchor blocks) and 600 rehearsal episodes. These are normal interactions and included in the sampling budget. No guarantee that 100 episodes converges. The strict first block includes the initial 8,000-transition warm-up; the recommended design completes warm-up during rehearsal before entering focus.

The existing postprocessing works with the unchanged run layout and CSV schema:

```bash
python -m PV_experiments.evaluate --name "$EXP" --mode smoke --draws 3
python -m PV_experiments.evaluate --name "$EXP" --mode model --realization-id 0
python -m PV_experiments.evaluate --name "$EXP" --mode validation --draws 10
python -m PV_experiments.report --name "$EXP" --kind all --stage validation
python -m PV_experiments.represent --name "$EXP" --kind all --stage validation --tag v1
python -m PV_experiments.readiness --pilot "$EXP"
```

If ensemble admission does not occur, the model readiness audit may appropriately block promotion; do not bypass it. Use the original test partition only after model/schedule selection. The new `inspect_schedule.py` optionally exports an exact plan and checks actual scenario IDs, interaction counts, repeated fixed-draw seed identity, and frozen protocol identity. It reports observed focus days and actual synthetic draw fraction when available. It is not a substitute for the native scientific readiness gate. Existing raw training return curves may jump when weather days change; compare independent validation and within-day trajectories, rather than interpreting those jumps as optimizer divergence.

## Technical integration

Seven existing production files are modified, one native test file added. All are in the active code paths:

- `SAC_workspace/src/config/config.py`: the only user setting, frozen in SAC/MBPO config.
- `SAC_workspace/src/training/experiment_protocol.py`: pure schedule, validation, new protocol fingerprint including settings; outer split unchanged.
- `SB3_workspace/env.py`: choose scenario by completed episodes; increment only after successful true terminal transition; use existing realization parameter and existing fixed-pose initialization. No extra physical steps, no in-episode scenario changes, no manual extra reset after native SB3 auto-reset. Existing terminal observation/reward checks retained.
- `SB3_workspace/workflow.py`: pass paired seed, verify episode counters and auto-reset identity, restore index from native checkpoint timesteps divided by actual horizon after replay restoration. The existing pre-reset scenario/physical RNG snapshot remains authoritative; native checkpoint loader uses force_reset=True. No changes to either trainer class, `NativePolicy.learn`, optimizer, model fitting callback, replay sampling or fake environment.
- `PV_experiments/readiness.py`: verify recorded sequence against frozen paired seed and fixed-draw weather seed consistency. Existing physical, model admission and synthetic replay checks preserved.
- `SB3_workspace/tests/test_day_block_schedule_v2.py`: scheduler, focus cohort validation, native adapter, SAC and mixed-replay recovery across a block boundary, readiness checks. Native tests use the repository's existing numerical physical fixture, not real weather.

MBPO retains actual real scenario labels in native replay; its model fitting uses persistent historical-day roles and synthetic rollout origins' scenario IDs. Terminal auto-reset does not turn the next day into a synthetic transition target. External validation reconstructs the same frozen protocol and selects the unchanged validation/test roles. Training/evaluation provenance hashes already include all modified runtime source paths (readiness is independently hashed by its audit). No changes required to clock, NSRDB data loader or reward accounting. V2 additionally audits actual history in `PV_experiments/core.py` before managed paired postprocessing, and guards the zero-fit representation in `PV_experiments/representation/motion_diagnostics.py`. Re-certification and fresh experiment names remain mandatory.

## Scientific recommendation

Compare with an IID experiment on the same budget, paired seeds and evaluation days. To isolate ordering from weather and initial-pose effects, additionally use `focus_episodes=1`, `rehearsal_episodes=0`, fixed draw/pose as a shuffled no-replacement daily-order control. This is not identical to the original IID baseline; it removes blocks while keeping the controlled reset policy. The 100/150 profile changes the collection distribution as well as order, so superiority cannot be attributed to order alone without matched-distribution controls. Avoid using training return as evidence of generalization or sample savings. No increase to actor/critic/ensemble depth is proposed. If focus learning is strong but independent validation worsens, reduce focus length, increase diversity, or consider replay retention; do not silently change the objective or independent-day gates.

## Verification boundary

The GitHub branch was read at the pinned revision above. The source replacement anchors for all seven production files were confirmed unique. Seven isolated scheduler/contract tests passed (including strict block order, arbitrary-index reconstruction, training-only explicit anchors and 150 distinct rehearsal days); three adapter checks passed using the exact GitHub `SB3_workspace/env.py` source (blob SHA `aa94f1262e737b72efea929d78916207eb2d8931`) transformed by the installer, with Gymnasium/physical dependencies mocked. Python syntax checks passed for the installer, tools and test payload. Native Gym/Gymnasium/SB3/PVLib and the NSRDB dataset are unavailable in the authoring runtime. The complete patch has not been installed or run on a full native checkout here. The supplied native tests, local full regression suite, physical certification and actual managed pause/resume pilot remain necessary. No empirical improvement or verified global convergence is claimed. No remote GitHub modifications were made.
