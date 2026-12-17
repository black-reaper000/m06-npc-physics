# M06 NPC Physics

An experimental environment-aware NPC built around the anatomical SOMA motion tracker in NVIDIA ProtoMotions 3 and native MuJoCo. The project evaluates player contact, a brace residual, and a full-body post-fall recovery residual. The latter applies corrections after BRACE ends. It achieved zero sustained get-ups in six held-out impacts.

## Setup

- Install [ProtoMotions 3](https://github.com/NVlabs/ProtoMotions) at revision `ad3be4df7d0841c30d2cb1e26d2a60262ce43b6d` with the native MuJoCo backend. Obtain the upstream anatomical SOMA FSQ checkpoint and mini motion library through its documented distribution. This snapshot does not redistribute them.
- The verified local setup uses Windows, Python 3.11, MuJoCo 3.5.0, and PyTorch 2.11.0. Scripts with Windows paths use the original test machine's E: drive conventions. Pass `--repo` for a direct trial or adjust the launcher defaults for a different checkout. The milestone runners use the launcher defaults.
- Run the local test suite in the ProtoMotions environment with `python -m unittest discover`.

```powershell
python .\run_m05.py --repo E:\training_resources\repos\ProtoMotions --headless --scenario front --seed 201 --motion-id 0 --motion-phase 0.18 --steps 84
```

To regenerate the training artifacts, run the following from the project directory using the verified CPU environment. Use fresh output directories, keeping the names shown for the stages that hand their checkpoints to the next runner.

```powershell
python .\train_residual.py --seed 42 --steps 180 --brace-only --out .\ppo_brace
python .\phase_milestone.py --out .\phase_milestone --workers 3
python .\recovery_milestone.py --out .\recovery_milestone --workers 3
python .\getup_milestone.py --out .\getup_milestone --workers 3
```

## Results and continuity

- [Progress and next step](PROGRESS.md)
- [Post-fall recovery results](GETUP_MILESTONE.md)
- [CPU, CUDA, and MuJoCo Warp measurements](CUDA_TRAINING.md)
- [Architecture context](CONTEXT.md) · [Decisions](DECISIONS.md) · [Errors](ERRORS.md)

This public snapshot includes the adapter source, tests, trial plans, and benchmark summaries. It omits weights, full simulation traces, and machine logs. Upstream code and assets remain under their respective terms.
