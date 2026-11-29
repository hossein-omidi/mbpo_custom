# Verification record

Reviewed base: `e0392b65540d6e500bf4dace2239e8913e3c52a3` via GitHub connector.

Executed in this sandbox:

- Seven offline pytest tests: clock independence, sequential finite-rate motion
  including wrap and zero movement, energy units, native weather interpolation,
  cached solar grid, different endpoint/integrated power, fail-closed installation
  and receipt round-trip on an actual temporary Git repository.
- Python compilation of the package, payload, installer and acceptance script.
- Transformed/compiled the locally available earlier V4 source copies of
  `SB3_workspace/env.py`, `SB3_workspace/replay.py`, `SB3_workspace/workflow.py`
  and `SB3_workspace/tests/test_native_runtime.py` (not a full current checkout).
- Remote source-anchor checks on the reviewed commit. These are textual checks,
  not execution of the transformed project.

Not executed in this sandbox: real-branch installer end-to-end, SB3 native training,
actual pvlib vector/scalar parity, physical data convergence, model fit or generated
replay, checkpoint continuation and managed figures. The sandbox lacks the full
working tree, pvlib, Gym/Gymnasium, SB3 and local NSRDB data. Local preflight and
acceptance commands are mandatory. No claim is made that this change improves
policy performance, reduces chattering or is a field-calibrated actuator model.

Important assumptions: sequential actuator order (tilt then azimuth), constant
slew rates, no acceleration transient, holding losses or overnight reset cost;
linear weather reconstruction at midpoint nodes (with nighttime DNI zero);
unchanged finite horizon/partial observation. The managed workflow is the scope;
retired legacy scripts and older artifacts are not supported.
