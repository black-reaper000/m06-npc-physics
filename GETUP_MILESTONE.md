# M06 post-fall recovery controller

The existing brace actor runs until measured pelvis height drops below 0.48 m. At that point a separate recovery actor takes over. It stays active through changes in planner intent and hands control back after the NPC maintains a pelvis height of at least 0.70 m and root up alignment of at least 0.75 for 15 consecutive control steps. A physical episode reset clears the latch.

The recovery actor sees the existing observations plus four limb positions relative to the pelvis, their ground-contact flags, and latch state. It can change the PD position targets of all 52 native joint DOFs by up to 0.8 rad each, subject to joint limits. It holds each sampled decision for three control steps. There are no changes to the NPC's free root, applied root forces, actuator strengths, or frozen SOMA tracker. Outside recovery, the controller returns the same brace commands as the brace-only condition.

The reward gives credit for rising, aligning the root with world up, and sustaining an upright posture after a physical fall. It charges for time spent low and applied residual effort. PPO trains the recovery actor from scratch against a fixed, matched brace-only return. All training states come from ongoing native falls after player contact. The training loop makes two on-policy updates with independently seeded exploration.

## Clip split and comparisons

| Use | Clips | Starting phases | Seeds |
| --- | --- | --- | --- |
| Train | 0 walk, 2 backward jog stop, 3 jump | 10%, 32% | 501–509 |
| Evaluate | 8 idle turn, 9 chest warm-up | 17%, 34% | 601–608 |

Each evaluation triple compares zero residual, the saved brace-only checkpoint, and the same brace actor with the recovery controller. The clip, phase, initial NPC and prop states, scripted player command and 108-step horizon are paired. Both evaluation clips were excluded from training the recovery actor and brace checkpoint. Clip 9 was used in an earlier evaluation. The frozen SOMA tracker's pretraining split against these clips is unknown.

A trial records a sustained get-up only after a measured fall followed by 15 qualifying upright frames. The threshold count and minimum height are separate outcomes. Idle and receding cases check whether the controller changes motion without a fall.

## Reproduce

Run from `E:\NPC_AI\m06` in PowerShell with a fresh output directory and no other simulation batches.

```powershell
$Python = 'E:\training_resources\venvs\protomotions\Scripts\python.exe'
& $Python -m unittest test_getup_controller test_recovery_reward test_phase_trial test_motor_interface test_m05 test_input test_perception test_benchmark
& $Python .\getup_milestone.py --out .\getup_repeat --workers 3
```

The driver can resume a partial run using the original plan and initial checkpoint with `--resume`.

## Results

Two PPO batches collected 1,944 simulator steps and 426 sampled full-body recovery decisions. The two batches included 16 physical falls. Neither training batch produced a sustained stand. The final checkpoint reloaded with identical parameters.

All eight held-out triples matched at the start and completed the full 108-step horizon. In the six impact cases, the recovery and brace-only frame logs matched through the first fall frame. The idle and receding controls produced identical frame logs under all three controllers.

| Scenario | Clip | Seed | Phase | Zero low frames | Brace low frames | Recovery low frames | Recovery corrections after BRACE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| front | 8 | 601 | 17% | 85 | 85 | 85 | 84 |
| rear | 8 | 602 | 34% | 86 | 86 | 86 | 85 |
| left | 8 | 603 | 17% | 86 | 86 | 86 | 85 |
| right | 9 | 604 | 34% | 80 | 80 | 80 | 79 |
| front | 9 | 605 | 17% | 91 | 91 | 91 | 90 |
| rear | 9 | 606 | 34% | 84 | 84 | 84 | 83 |
| idle | 8 | 607 | 17% | 0 | 0 | 0 | 0 |
| recede | 9 | 608 | 34% | 0 | 0 | 0 | 0 |

The recovery actor applied 506 nonzero corrections outside BRACE, with a peak applied joint correction of 0.135 rad. The zero-residual, brace-only and recovery conditions logged 512, 512 and 512 low frames respectively. Sustained stands were 0/6, 0/6 and 0/6. On right seed 604, the recovery actor raised the post-settle pelvis peak from 0.122 m to 0.191 m versus brace-only, which remained far below the 0.70 m standing threshold.

The controller changed physical motion after the fall. This training run did not produce a get-up. All 67 tests passed. See training metrics (`getup_milestone/training_report.json` in local runs), matched evaluation (`getup_milestone/evaluation_report.json` in local runs), and checkpoint (`getup_milestone/getup_batch_2.pt` in local runs). Checkpoint SHA-256 is `b5989f95bfc235e40d8e4934af884e4271a33e1dc728182397982d7ae7257234`.
