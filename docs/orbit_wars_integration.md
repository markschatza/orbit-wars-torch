# Orbit Wars Integration Plan

This fork is the Torch-engine sandbox for the current `C:\git\orbit-wars`
training workflow. The first goal is not to replace the active training loop;
it is to prove parity and then port the high-volume simulation path.

## Milestones

1. Establish a Kaggle-interpreter parity harness.
2. Validate no-op, scripted sniper, and seeded random games against Kaggle.
3. Port the current candidate generator and 58-feature schema.
4. Load the active ResNet checkpoint and score candidate batches on device.
5. Emit Parquet files matching the existing training-data schema.
6. Benchmark batched GPU generation against the current `ProcessPoolExecutor`
   generator.

## Current Status

- Fork cloned at `C:\git\orbit-wars-torch`.
- No-op and nearest-sniper parity checks are available in
  `tools/parity_check.py`.
- Terminal outcome checks are available in `tools/terminal_check.py`. These
  compare seeded game end turn plus winner without requiring per-tick float
  state identity.
- Raw engine throughput checks are available in `tools/benchmark_engine.py`.
- The active 58-feature model schema is mirrored in
  `orbit_wars_torch/feature_schema.py`.
- Current TabularResNet checkpoint loading is available in
  `orbit_wars_torch/resnet_model.py` and `tools/inspect_checkpoint.py`.
- A correctness-first legacy bridge is available in
  `orbit_wars_torch/legacy_agent.py`. It builds the current 58-feature
  candidates from batched Torch engine state, batches ResNet scoring, and
  selects moves per source planet.
- A faster tensor-native candidate path is available in
  `orbit_wars_torch/tensor_agent.py`. It builds a compact nearest-target
  slate directly from engine tensors, emits the same 58-column schema, batches
  ResNet scoring, and only decodes final selected moves back to Python lists.

## Baseline Measurements

These are local Windows measurements using the existing `C:\git\orbit-wars`
virtualenv. The OpenSpiel registration logs are noisy but unrelated to the
Orbit Wars result.

- Raw no-op engine, 64 envs x 100 steps: CPU about 2,021 env-steps/s.
- Raw no-op engine, 64 envs x 100 steps: GPU about 1,788 env-steps/s.
- Legacy bridge, 8 envs x 5 steps, CPU: about 169 env-steps/s.
- Legacy bridge, 4 envs x 2 steps, GPU: works, but is currently slow because
  feature construction still copies state to CPU and then sends features back
  to GPU.
- Tensor path, 8 envs x 5 steps, CPU: about 987 env-steps/s.
- Tensor path, 64 envs x 50 steps: CPU about 637 env-steps/s, GPU about 644
  env-steps/s.
- Tensor path, 256 envs x 50 steps, GPU: about 945 env-steps/s.

The tensor path is already several times faster than the legacy bridge. It is
not a byte-for-byte port of the old tactical candidate generator yet: incoming
fleet timing features are still zero-filled, orbit lead aiming is approximated
with current-position targeting, and the candidate slate is nearest-target
based rather than the full legacy tactical target set. Those are the next
quality/parity items.

## Guardrails

- Treat Kaggle interpreter parity as a release gate for training labels.
- Keep the submitted competition agent separate; this repo accelerates offline
  simulation and evaluation.
- Preserve the current feature order from `scripts/train_model.py` before
  reusing existing checkpoints.
- Record any known rule differences in this document before generating large
  datasets.
