# CONTEXT.md — Dynamic, Environment-Aware NPC Intelligence Engine

**Active project:** `E:\NPC_AI\m06`

**Current milestone:** Native M06 recovery evaluated. CUDA optimizer and standalone MJWarp physics verified on the RTX 5060 Ti.

**Continuity:** Read [PROGRESS.md](PROGRESS.md) for the latest checkpoint and exact next step. See [DECISIONS.md](DECISIONS.md) and [ERRORS.md](ERRORS.md) for technical history.

The current controller uses a frozen anatomical SOMA tracker, a brace-only arm residual, and a full-body residual activated by a post-fall latch. Neither policy has demonstrated reliable get-up. The native reference harness uses ProtoMotions 3 and CPU MuJoCo 3.5.0. PPO can run in the separate CUDA environment while the original Python environment handles native rollouts. A third, isolated MJWarp environment verified batched GPU physics on the standalone SOMA model. The full recovery harness still uses native CPU simulation.
