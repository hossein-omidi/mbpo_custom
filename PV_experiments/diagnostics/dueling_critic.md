# Continuous-action dueling SAC

This is an opt-in standalone Weather-GRU SAC experiment on experiment/v2.
The physical reward, observation, actuator, scenario distribution, native SB3
optimizer, entropy target, replay buffer, Bellman targets and evaluation remain
unchanged. Do not apply the fixed-panel reward-centering patch for this design.
Use a new run name in a separate worktree. The repository authenticates source
bytes, so keep the original worktree for previously recorded runs.

## Critic definition

Let h be the existing 18-dimensional features (10 current observations and
8 GRU features), and g(s,a) the existing executable normalized increment.
For each independent Q head use a state trunk, a two-layer state-value stream,
and a one-hidden-layer nonlinear advantage stream conditioned on state and
executed movement. The online and target critics are constructed by the same
SB3 policy factory. Both Q heads share the existing critic's weather encoder,
while actor, online critic and target critic have independent encoders.

Let l(s), u(s) be the feasible normalized movement bounds from the current
pose, intersected with [-1,1]^2. Map the three-point Gauss-Legendre tensor rule
to this rectangle. With nodes m_j and positive weights w_j summing to one,

    A_i(s,a) = F_i(h, g(s,a)) - sum_j w_j F_i(h, m_j)
    Q_i(s,a) = V_i(h) + A_i(s,a).

The nine-node weighted mean of A is exactly zero up to floating-point error.
This is a well-defined gauge using a fixed finite reference measure, and an
approximation to a uniform continuous-action integral. V is an average Q under
that measure; it is not the entropy-adjusted SAC policy value. The quadrature
rule does not restrict sampled or optimized actions to its nodes. The
reference does not enter the physical reward or replay data. During critic
training gradients flow through both terms of A. During actor training the
state-only term has zero derivative with respect to the action. q1_forward and
the twin forward both return complete Q(s,a), as in native SB3.

The state projection of the advantage hidden layer is reused for
the query and all reference nodes. For the current 128/128 widths the original
actor has 19,772 parameters and both critics together have 38,970; the new
critic has 72,250 including the same GRU. Increased capacity is a confound
when interpreting an observed improvement. No implementation change in site-packages or custom
SAC loss is required.

The decomposition may help represent large state values and small action
differences but offers no global optimality or learning-improvement guarantee.
Mechanical clipping and temporal exploration are unchanged. The observed
weather history still may be partially informative. Additional action-contrast
losses, gSDE and reward centering are deliberately excluded from this ablation.

## Apply and train

Use SB3 2.7.1, the original raw NSRDB CSVs and the same frozen uncertainty
JSON as your control. This example starts a fresh CUDA experiment. Run in
the new worktree. Adjust SPEC to the actual existing file before training.
Keep this environment for evaluation and trajectory collection. The manager
creates a separate convergence certificate for each new CUDA experiment.
For a CPU-only installation, use device=cpu, hide CUDA and verify that the
root convergence report matches your local data and runtime. Rebuild it with
geometry10_multirate_v1/verify_convergence.py --uncertainty-spec "$SPEC"
only in the new worktree if needed. The complete diagnostics/check.sh
also tests the separate CPU-only MBPO contract.

```bash
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export PV_POLICY_OBSERVATION_MODE=thermal6_solar_relative PV_POLICY_ENCODER=weather_gru
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
device=cuda
name=sac_dueling_motion_5040_seed0
SPEC=../mbpo_custom-dev/outputs/paper_experiments/sac_motion_v2_10080_seed0_retry1/uncertainty_spec.json
# Run only if this worktree lacks a prepared catalog.
test -f data/pv_weather/nsrdb/newyork_multiyear_manifest.json || python scripts/prepare_nsrdb_newyork_catalog.py
python -m pytest -q -rs SB3_workspace/tests/test_{dueling_critic,sac_device,motion_critic,weather_gru}.py
python -m PV_experiments.diagnostics.bellman_probe
args=(--algorithm sac --name "$name" --seeds 0 --device "$device" --epochs 5040 --critic-architecture dueling)
python -m PV_experiments.train "${args[@]}" --uncertainty-spec "$SPEC" --pause-after 50 --dry-run
python -m PV_experiments.train "${args[@]}" --uncertainty-spec "$SPEC" --pause-after 50

# Only after checking the pause, or to resume an interrupted existing run.
python -m PV_experiments.train "${args[@]}" --resume-only
```

The first live training command pauses at an authenticated checkpoint for local pipeline
validation. It is optional; omit --pause-after to train without pausing.
Resume with the same architecture flag. For a fresh control experiment use
another name and omit --critic-architecture; the original architecture and
serialized specs are retained when the flag is absent. Never load weights or
optimizer state from the older critic into the new one. For custom programmatic
callers set cfg.algo['critic_architecture'] = 'dueling' before constructing
SACTrainer or loading a matching checkpoint. The native zip, frozen manager
and run config hashes distinguish the two architectures. Paired MBPO is
unchanged. The TRAIN-only single_day command also accepts the new flag.

## Evaluation and diagnostics

Use the existing evaluate and represent commands without any new flag.
The frozen experiment reconstructs the critic configuration. The final
evaluation summary records the selected dueling architecture. The existing
final_checkpoint_q_disagreement.csv also contains the mean state value,
mean advantage and mean absolute advantage for each Q head for dueling runs.
These are measured on deterministic draw-zero validation states and in
the usual scaled soft-Q units. Use the physical net-energy metrics for
performance comparisons.

```bash
python -m PV_experiments.evaluate --name "$name" --mode validation --seeds 0 --draws 100
python -m PV_experiments.represent --name "$name" --kind collect \
  --stage validation --seeds 0 --scope representative --trajectory-tag v1
python -m PV_experiments.represent --name "$name" --kind all \
  --stage validation --seeds 0 --with-trajectories --trajectory-tag v1 --tag v1

python -m PV_experiments.diagnostics.advantage_probe --name "$name" \
  --seed 0 --out dueling_action_contrasts.csv
```

The optional CPU action-contrast probe reads a completed authenticated checkpoint,
samples decision times without using energy outcomes, and compares two
uniformly sampled feasible first actions per selected state. It reconstructs
identical physical and GRU states by replaying a deterministic prefix,
then samples the frozen actor after the forced first action until the true
terminal transition with identical weather and common random seeds. The
Monte Carlo target includes the subsequent entropy terms and no entropy
of the forced action. It also records physical net-return differences.
No learned Q is used as a bootstrap in this diagnostic. It can take
several minutes; default is 2 states per day, 1 pair per state and 2 paired
rollouts. Increase --rollouts for lower conditional Monte Carlo uncertainty.
Results describe the sampled states and validation dates, with Monte Carlo
SE conditional on each fixed state/weather. They are not independent
training seeds or a population confidence interval. The probe adds no
training transitions and is never used to select actor actions.

For comparing learning, keep other configuration and the weather distributions
identical. Compare matched validation checkpoints and individual days,
including direct/diffuse regimes, and eventually repeat across independent
training seeds. A full cycle has 2520 training dates in the historical split.
At 5040 episodes compare checkpoints 4050 through 5000 inclusive every 50
episodes. Use test dates only after the design is fixed.

## Verification and interpretation

Reviewed against experiment/v2 at ed9238084cbac41fd0ff63bca0732ef65d8ccbb2.
The new heads initialize in an isolated CPU random stream after the original
SB3 allocations. A matched seed therefore gives the same actor and initial
sampling stream in the two experiments. Learning changes the distributions
after updates. The deterministic quadrature buffers are rebuilt on load.
Managed reports check the recorded architecture against the run configuration.
Evaluation checks movement scales against the physical environment.

For replay commands a and next commands a' sampled from the actor, the target
and policy loss remain

    y = scale * net_kWh + (1 - terminal) * gamma *
        (min_i Q_target_i(s',a') - alpha * log pi(a'|s'))
    L_actor = E[alpha * log pi(a|s) - min_i Q_i(s,a)]

For any two commands in the same state the difference of each Q head equals
the difference of its raw F outputs. Its action derivative is the derivative
of F through executed motion. The minimum can switch heads, so calculate
min Q at each action before differencing. Entropy remains in command space.
Several commands can execute the same motion at a stop, where gradients
through a strictly saturated coordinate vanish. The state-only reference
contains no astronomical command, future observation or optimal action.

Centering removes an arbitrary additive shift between V and A. A constant
raw F still yields A=0. If conditional mean targets differ across actions
at a state, the best state-only squared-error predictor loses the variance
of these conditional means given that state, relative to an unrestricted
predictor. Sparse coverage, noise and approximation error can hide that
signal. No auxiliary penalty forces a preference where none is justified.
The terminal fixture in test_dueling_critic.py balances two actions in two
states with reversed labels, so a state-only fit cannot pass. This is a
capacity and optimizer check, not a solar performance estimate.

For a real run, inspect paired soft-return errors and compare against the
zero-difference predictor on those same pairs. Also inspect net kWh against
the astronomical controller. The probe uses each policy's own trajectory
prefix and pose-dependent feasible actions, so comparisons across models are
descriptive. Draw-zero weather and repeated actor samples do not average over
unobserved future weather. Never treat 100 weather draws on each of 12 days
as 1200 independent days. Report per-day paired means, their sample SD, and
training-seed variation separately. Preserve the same split and draw IDs.
