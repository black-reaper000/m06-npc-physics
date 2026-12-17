# Progress

## 2026-12-17

- Verified M05.2 on native MuJoCo. All 42 benchmark runs completed in 21 matched pairs. See [M06](M06.md).
- Added seed- and phase-controlled training and compared the brace actors on held-out starts and clips. The multi-clip brace actor logged 466 low-height frames versus 467 for zero residual on eight paired impacts. See [phase training](PHASE_MILESTONE.md) and [impact reward](RECOVERY_MILESTONE.md).
- Added a full-body recovery latch. The actor made 506 corrective steps after BRACE. All three controllers recorded 0/6 sustained stands and 512 low frames on held-out impacts. See [get-up checkpoint and evaluation](GETUP_MILESTONE.md).
- Installed PyTorch 2.11.0+cu128 on E: in a separate virtual environment. Verified CUDA forward and backward execution on the RTX 5060 Ti and reran both recovery PPO batches with 1,944 transitions. Warm PPO took 28.0 ms on CPU and 30.1 ms on CUDA. Native rollouts remained CPU-bound. The original environment still passed 67 tests. See [CUDA training](CUDA_TRAINING.md).
- Verified MuJoCo Warp on the RTX 5060 Ti in a third environment. The passive SOMA graph benchmark reached 2.44× throughput at 32 worlds and 7.96× at 128 compared with serial CPU execution. One world was slower. No GPU recovery rollout has been validated.
- Inspected Git. The M06 project directory is an extracted source tree without Git metadata. The upstream ProtoMotions checkout is at `ad3be4df7d0841c30d2cb1e26d2a60262ce43b6d` and has pre-existing H1_2 mesh changes. Upstream files and history were left in place.

## Next implementation step

Capture the compiled M06 native SOMA scene with its PD actuators, player, and crate, plus one saved pre-contact state and control sequence. Run the same scene in a single Warp world. Compare joint mapping, first player-contact timing and body, force samples, pelvis trajectory, and recovery-latch activation against native MuJoCo. Record tolerances and stop on contact overflow or nonfinite state. Once parity is verified, run the same workload in 32 and 128 worlds and measure end-to-end throughput before training on the new backend.
