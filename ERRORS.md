# Errors and resolutions

| Symptom | Cause and resolution |
| --- | --- |
| PyTorch CUDA was unavailable in the original environment | That virtual environment contains PyTorch 2.11.0+cpu. Installed 2.11.0+cu128 in a separate E: environment and verified finite CUDA gradients. The original environment was retained for native rollouts. |
| Native rollout workers failed allocating the terrain array | Too many MuJoCo processes initialized terrain while diagnostic runs overlapped. Reduced the experiment to three workers and resumed using the same plan. Replayed failed trials and retained valid completed trials. |
| Earlier residual composition could turn a tiny request into a full-cap correction | Absolute joint clipping amplified requested changes when a tracker target was already outside a limit. The corrected composition restricts correction direction without increasing magnitude. A regression test covers it. |
| MuJoCo Warp direct Python stepping was slower than native MuJoCo in the smoke test | On this workload, direct launches consumed much more wall time. CUDA graph capture and batching reduced that overhead. First-use kernel compilation took approximately 106 seconds and is excluded from warm timings. |
| Older install and launch errors | See the historical errors section of [CONTEXT.md](CONTEXT.md) for TorchScript, Rtree, TorchInductor, and input. |
