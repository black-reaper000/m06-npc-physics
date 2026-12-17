# M06 multi-clip impact reward experiment

## Why the previous policy tied

The previous phase-controlled experiment produced 175 active residual decisions across eight impact trials. Only 32 came before the first player contact, and 6 coincided with the 382 frames spent below 0.48 m. The planner generally left BRACE once the NPC went down, so the arm controller mainly had an opportunity to prevent or soften a fall. The median active correction across those trials was 0.0058 rad and the maximum was 0.0065 rad, compared with a 0.24 rad cap.

The old training reward's height term was saturated on all 60 pre-contact frames. Across the training data, the mean absolute low-height penalty was about 0.656 per step, compared with 0.014 for the contact term and 0.021 for the tracker position-target error. Most of the measured reward variation therefore arrived around or after falling.

Two matched diagnostic runs replayed old cases with the larger scripted arm correction, up to 0.24 rad. The rear case at seed 206 spent 58 steps below the threshold versus 61 at baseline. The right case at seed 208 went from 0 to 60. The scripted controller uses different targets and can blend out beyond BRACE, so this probe shows that arm corrections can change the outcome in either direction. It does not isolate amplitude as the cause of the original tie.

A separate replay multiplied the old learned actor's outputs by eight while preserving its action directions and BRACE gate. The applied correction reached 0.0521 rad. Rear seed 206 went from 61 to 60 low frames, and right seed 208 stayed at zero. Increasing the old actor's output was insufficient to materially change those two trials.

## Reward and training design

Once measured player contact occurs, the reward combines sustained upright posture, changes in posture, and a penalty for time below 0.48 m. Upright posture combines root height and the torso's alignment with world up. Before player contact, the reward only charges for residual effort. The reward also charges for residual effort after contact. The actor still receives its original masked observations and applies joint corrections only during BRACE.

Each training rollout has a fixed zero-residual comparison at the same clip, phase, seed, initial physical state and player command. PPO uses the difference between the rollout return and the matched baseline return to reduce variation across starting conditions. The baseline is fixed before the actor samples its actions. The critic still fits the rollout returns. The two training batches are on-policy, with distinct residual sampling seeds.

The residual actor was freshly initialized. Only observation dimensions, schema and native joint indices were reused from the earlier M06 checkpoint. The frozen SOMA tracker is shared by both conditions. The clip split applies to residual training. The frozen tracker's pretraining does not have a verified split against these local motion files.

| Split | Clip IDs and motion | Starting phases | Seeds |
| --- | --- | --- | --- |
| Train | 0 walk, 2 backward jog stop, 3 jump | 10%, 32% | 301–312 |
| Evaluate | 7 dance step, 9 chest warm-up | 19%, 41% | 401–410 |

The evaluation compares matched front, rear, left, and right approaches on both held-out clips, plus idle and receding controls. The horizon is 84 steps at 30 Hz. Report actual player contact independently of the scenario label. The below-height count is a proxy for time spent low.

## Reproduce

From `E:\NPC_AI\m06`, use a fresh output directory. Three workers fit the observed local memory budget when no other simulation batch is running.

```powershell
$Python = 'E:\training_resources\venvs\protomotions\Scripts\python.exe'
& $Python -m unittest test_recovery_reward test_phase_trial test_motor_interface test_m05 test_input test_perception test_benchmark
& $Python .\recovery_milestone.py --out .\recovery_repeat --workers 3
```

For an interrupted run, pass `--resume` with the original output path and plan. Native trials are checked for a valid horizon or terminal reason, successful spawn, matching motion assignment and finite bounded corrections before reuse.

## Results

Two PPO updates collected 2,016 transitions, including 467 active brace decisions. All 24 training rollouts recorded player contact. The saved checkpoint reloaded with exactly matching inference on the recorded inputs.

All ten held-out pairs matched their recorded starts and completed 84 steps without early termination or a reset. Idle and receding controls produced identical frame logs with zero residual and no player contact.

| Clip | Scenario | Seed | Start phase | Player contact step (base → actor) | Steps below 0.48 m (base → actor) |
| ---: | --- | ---: | ---: | --- | --- |
| 7 | front | 401 | 19% | 3 → 3 | 33 → 32 |
| 7 | rear | 402 | 41% | 7 → 7 | 63 → 63 |
| 7 | left | 403 | 19% | 6 → 6 | 56 → 56 |
| 7 | right | 404 | 41% | 4 → 4 | 63 → 63 |
| 9 | rear | 405 | 19% | 9 → 9 | 63 → 63 |
| 9 | front | 406 | 41% | 6 → 6 | 66 → 66 |
| 9 | right | 407 | 19% | 7 → 7 | 64 → 64 |
| 9 | left | 408 | 41% | 8 → 8 | 59 → 59 |
| 7 | idle | 409 | 19% | none → none | 0 → 0 |
| 9 | recede | 410 | 41% | none → none | 0 → 0 |

The 8 paired impact trials totaled 467 steps below 0.48 m for the baseline and 466 for the actor. The actor recorded fewer steps in 1 trials, the same in 7, and more in 0. The mean change in the discounted impact reward was +0.184 per impact trial. These runs do not establish a reliable improvement.

Largest deterministic arm correction was 0.0298 rad. All 63 tests passed. See the training metrics (`recovery_milestone/training_report.json` in local runs), matched evaluation (`recovery_milestone/evaluation_report.json` in local runs), and checkpoint (`recovery_milestone/actor_batch_2.pt` in local runs). Checkpoint SHA-256 is `767372e7feb7f767d6ff506f25d60c814e72d9e6f3d22487f907273e75ca3ef1`.

The first run encountered terrain allocation failures under overlapping workers. It was resumed with three workers, retaining valid completed trials and replaying failed ones. The saved plan and initial model parameters were verified before reuse.
