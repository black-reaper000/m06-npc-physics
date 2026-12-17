# CUDA recovery training on the RTX 5060 Ti

The original ProtoMotions 3 CPU environment remains at `E:\training_resources\venvs\protomotions`. The isolated optimizer environment is at `E:\training_resources\venvs\protomotions-cuda`. It contains Python 3.11, PyTorch 2.11.0+cu128 and NumPy 2.4.6. No driver or global Python change was needed. The RTX 5060 Ti reported compute capability 12.0, the installed build includes sm_120, and a CUDA matrix multiplication and backward pass produced finite gradients on cuda:0.

Each timed recovery run reused the same captured brace reference rollouts and generated two fresh batches of native MuJoCo recovery rollouts using the old CPU interpreter. The seed schedule, worker count, checkpoints, PPO passes and scenario plan matched. Each produced 1,944 transitions and 426 sampled recovery decisions. The optimizer parent used CPU or CUDA as specified. All 67 regression tests still passed in the original environment.

| Timed stage | CPU run | CUDA run |
| --- | ---: | ---: |
| Fresh MuJoCo rollout wall time | 134.44 s | 117.21 s |
| PPO optimizer time, both batches, including cold startup | 0.109 s | 0.371 s |
| Total training wall time | 137.65 s | 121.38 s |
| Warm identical-batch PPO update, median of 20 repeats | 27.98 ms | 30.11 ms |

The CUDA end-to-end run took 16.27 seconds less wall time. Its unchanged CPU simulation workers account for the difference, so the timing does not show that CUDA sped up training. In the warmed identical-batch comparison using the same CUDA-enabled PyTorch build, a GPU update took 7.6% longer. The updates consumed a small share of total runtime. The measured peak PyTorch allocation was 22.1 MiB on the GPU. These timings are for this batch size and machine. The full wall times are single-run measurements and include ordinary host variation.

The GPU-trained checkpoint is saved in `getup_timing_cuda/getup_batch_2.pt` and reloads on CPU. This benchmark stops after training. The report does not assign a new held-out recovery score to that checkpoint.

## Reproduce

```powershell
$Cpu = 'E:\training_resources\venvs\protomotions\Scripts\python.exe'
$Gpu = 'E:\training_resources\venvs\protomotions-cuda\Scripts\python.exe'
& $Cpu .\getup_milestone.py --device cpu --native-python $Cpu --references .\getup_milestone\training_brace --workers 3 --train-only --out .\timing_cpu_repeat
& $Gpu .\getup_milestone.py --device cuda --native-python $Cpu --references .\getup_milestone\training_brace --workers 3 --train-only --out .\timing_cuda_repeat
& $Gpu .\benchmark_getup_optimizer.py --out .\optimizer_repeat.json
```

Raw results: CPU training (`getup_timing_cpu/training_report.json` in local runs), CUDA training (`getup_timing_cuda/training_report.json` in local runs), [repeated PPO benchmark](getup_cuda_optimizer_timing.json).

## MuJoCo Warp follow-up

The standalone smoke test loaded the anatomical SOMA model on the RTX 5060 Ti using MuJoCo 3.5.0, MuJoCo Warp 3.5.0.2 and Warp 1.12.0. The probe ran passive physics with a floor, no player or crate, and no policy. With CUDA graph capture, 32 worlds ran at 2.44× the throughput of the serial CPU reference, and 128 worlds ran at 7.96×. A single world was slower on the GPU. Warm timings exclude the first cold compilation and graph setup. These are physics-only comparisons with serial CPU stepping. They do not predict the speedup of a complete recovery run or against multiple CPU workers.

Use the original CPU logs for tracked physical replay. The pinned ProtoMotions Newton backend wraps a MuJoCo Warp solver and is the integration candidate. The next gate is matching the full M06 scene and contact data at one world, then measuring batched recovery rollouts.

- [Raw Python stepping](mjwarp_soma_timing.json)
- [CUDA graph benchmark](mjwarp_soma_graph_timing.json)
- [Official MuJoCo Warp documentation](https://mujoco.readthedocs.io/en/3.5.0/mjwarp/)
