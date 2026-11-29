# V4.1 technical notes

## Why the V4 assertion was wrong

The V4 constructor set `use_sde=False` and passed `log_std_init=0.0` in
`policy_kwargs`. In SB3 2.7.1, the `log_std_init` option is applied to the
gSDE-specific log-standard-deviation parameter. With ordinary SAC
(`use_sde=False`), the actor uses a regular `nn.Linear` log-std head. Its bias
is initialized by the ordinary PyTorch module initializer, not forced to zero.
Thus the V4 assertion `m.actor.log_std.bias == 0` was not a valid test of the
configured policy.

V4.1 keeps `use_sde=False`, removes the ineffective argument, and checks that
the actual distribution parameters returned by `get_action_dist_params()`
are finite and within SB3's standard log-std clamp. No policy head is manually
reinitialized.

## Why ensemble initialization needs an RNG scope

The V4 dynamics source constructs each `GaussianDeltaNet` on CPU and then calls
`.to(self.device)`. PyTorch's default CPU generator therefore supplies the
initial weights even when the final model device is CUDA.

V4.1 uses:

```python
with torch.random.fork_rng(devices=[]):
    torch.random.default_generator.manual_seed(int(seed))
    # construct the weather and power networks
```

The scope restores the caller's CPU RNG state on exit. The ensemble's own
`np.random.default_rng(seed)` remains responsible for model split/bootstrap
sampling. The ensemble architecture and fitting code are untouched.

This means the dynamics ensemble is reproducibly initialized from its own
seed without consuming the global CPU RNG stream before `NativePolicy` builds
the SB3 actor/critics. The added runtime regression test exercises the actual
construction order and compares the initial SAC actor state dictionaries.

## Deliberately unchanged

- `stable_baselines3.SAC` and `SAC.learn()`
- `use_sde=False`
- actor and critic network architecture
- twin-Q losses, entropy tuning, target updates, and native Adam optimizers
- stock SAC replay and the MBPO `MixedReplay` extension
- model ensemble architecture, Gaussian NLL, fitting, holdout and rollout logic
- Geometry10 state/action and physical transition
- net-energy reward and its scale
- callbacks, checkpoint layout, evaluator, and experiment manager

## Checkpoint compatibility

The policy `spec` now records `log_std_init=None` and `use_sde=False`.
Because the policy spec is part of checkpoint compatibility validation,
V4 checkpoints are intentionally rejected by V4.1's strict spec check.
Start a new experiment ID. This is a metadata/schema guard, not a change to
the actor/critic learning equations.
