"""Phase-controlled one-episode evaluator for the pinned ProtoMotions checkout."""


def evaluate_trial(evaluator, args, metadata):
    import torch

    from run_m05 import TrialTerminated

    env = evaluator.env
    manager = env._motion.motion_manager
    lengths = manager.motion_lib.motion_lengths
    if not 0 <= args.motion_id < len(lengths):
        raise ValueError(f"Motion ID {args.motion_id} outside library of {len(lengths)} clips")
    length = float(lengths[args.motion_id])
    time = args.motion_phase * length
    if time + (args.steps + 1) * env.dt >= length:
        raise ValueError(f"Clip {args.motion_id} is {length:.3f}s, too short for this phase and horizon")
    ids, times = manager.get_assignment()
    ids.fill_(args.motion_id)
    times.fill_(time)
    manager.set_assignment(ids, times)
    evaluator.agent.eval()
    with torch.no_grad():
        obs, _ = env.reset(sample_flat=True, disable_motion_resample=True)
        actual_ids, actual_times = manager.get_assignment()
        metadata.update(motion_id=int(actual_ids[0]), start_time_s=float(actual_times[0]),
                        clip_length_s=length, requested_phase=args.motion_phase,
                        control_dt_s=float(env.dt))
        if metadata["motion_id"] != args.motion_id or abs(metadata["start_time_s"] - time) > 1e-5:
            raise RuntimeError("Reset did not preserve assigned motion ID and phase")
        for step in range(args.steps):
            evaluator.agent.pre_collect_step(step)
            enriched = evaluator.agent.add_agent_info_to_obs(obs)
            action = evaluator._policy_action(evaluator.agent.obs_dict_to_tensordict(enriched))
            obs, _, dones, _, _ = env.step(action)
            if bool(dones.any()):
                raise TrialTerminated
