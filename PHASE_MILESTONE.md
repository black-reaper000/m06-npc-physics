# M06 controlled-phase training and evaluation

The phase-controlled launcher assigns the clip and its starting timestamp before the upstream reference reset. It disables motion resampling for that reset, verifies the resulting assignment, and runs one native episode. It stops at the requested horizon or the first upstream termination. The NPC receives position targets through the existing MuJoCo PD interface. The player proxy uses the existing bounded physical drive.

The recorded experiment uses clip 0 from the installed SOMA mini library and an 84-step horizon at 30 Hz. Directional player trials start 0.88 to 1.08 m from the NPC and use seeded approach speeds between 1.85 and 2.15 m/s. Idle and receding trials retain the original spacing and speed. The percentages below are fractions of the clip's full duration.

| Use | Scenarios | Seeds | Starting phases |
| --- | --- | --- | --- |
| Training | Front, rear, left, right | 101–108 | 8%, 28% |
| Evaluation | Front, rear, left, right, idle, recede | 201–210 | 18%, 36% |

The multi-scenario update starts from the earlier M06 brace-only checkpoint. It collects a single on-policy batch from all eight trials before applying four PPO optimization passes. Evaluation starts after the updated checkpoint is saved. The holdout varies seeds and exact starting phases, with the same clip and overlapping playback windows. The experiment therefore tests new starts on one clip. It does not establish generalization to unseen clips or motion frames.

The evaluation baseline is the same frozen tracker with zero residual. Both conditions share the clip, phase, seed, horizon, initial NPC state, player state, crate state and scripted velocity. Pairing checks compare the logged values. The primary physical readouts are measured player contact, steps below 0.48 m, minimum root height and whether upstream terminated the trial. The height cutoff is a proxy for time spent low.

## Reproduce

From `E:\NPC_AI\m06` in PowerShell, choose a fresh output directory.

```powershell
$Python = 'E:\training_resources\venvs\protomotions\Scripts\python.exe'
& $Python -m unittest test_phase_trial test_m05 test_input test_perception test_benchmark test_motor_interface
& $Python .\phase_milestone.py --out .\phase_repeat --workers 3
```

For an isolated baseline trial with a specific start:

```powershell
& $Python .\run_m05.py --headless --scenario front --close-contact --seed 201 --motion-id 0 --motion-phase 0.18 --steps 84 --out .\phase_example
```

The default launch path is unchanged when motion ID and phase are omitted. The phase harness uses the existing Python environment and local pretrained models. It records the plan, rollout data, physical frame logs, training metrics, checkpoint, and matched evaluation in the output directory.


## Results

Training collected **672 native transitions** across eight contact trials, including 149 active brace decisions. Four finite PPO passes changed actor weights by up to 0.001202. Reloaded inference matched exactly.

All 10 evaluation pairs matched recorded starting states and completed 84 steps without a reset or early termination. All eight directional pairs made player contact at the same step in both conditions. Idle and receding controls had no player contact or residual motion and produced identical frame logs.

| Scenario | Seed | Start phase | Contact step | Baseline below 0.48 m | Actor below 0.48 m | Baseline min height | Actor min height |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| front | 201 | 18% | 11 | 59 | 59 | 0.050 m | 0.050 m |
| rear | 202 | 18% | 7 | 63 | 63 | 0.158 m | 0.141 m |
| left | 203 | 18% | 5 | 66 | 66 | 0.101 m | 0.102 m |
| right | 204 | 18% | 7 | 66 | 66 | 0.048 m | 0.048 m |
| front | 205 | 36% | 10 | 0 | 0 | 0.846 m | 0.847 m |
| rear | 206 | 36% | 8 | 61 | 61 | 0.115 m | 0.112 m |
| left | 207 | 36% | 5 | 67 | 67 | 0.100 m | 0.104 m |
| right | 208 | 36% | 8 | 0 | 0 | 0.717 m | 0.724 m |
| idle | 209 | 18% | None | 0 | 0 | 0.911 m | 0.911 m |
| recede | 210 | 36% | None | 0 | 0 | 0.886 m | 0.886 m |

The contact trials tied in all eight comparisons, with 382 below-threshold steps per condition in aggregate. Changes in minimum root height ranged from -0.018 m to +0.006 m. The largest applied residual was 0.0065 rad. This experiment showed no improvement on the measured below-height outcome.

Checkpoint SHA-256 is `df4685ae60fdfcb99c777afd032a0195211e218ffcd666744bf40dbce51bcb57`. The complete metrics are in training_report.json (`phase_milestone/training_report.json` in local runs) and evaluation_report.json (`phase_milestone/evaluation_report.json` in local runs). The local regression suite passed 59 tests.
