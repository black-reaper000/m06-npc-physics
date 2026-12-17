"""Impact-focused reward from measured root pose and contacts."""

import numpy as np

REWARD_NAME = "impact_upright_v1"


def upright_score(root_pose):
    """Combine height clearance and world-up alignment of the torso root."""
    z = float(root_pose[2])
    qx, qy = root_pose[4:6]
    up = 1.0 - 2.0 * (float(qx) ** 2 + float(qy) ** 2)
    clearance = float(np.clip((z - .48) / .32, 0., 1.))
    alignment = float(np.clip((up - .2) / .8, 0., 1.))
    return clearance * alignment


class ImpactReward:
    def __init__(self):
        self.had_impact = False

    def step(self, before, after, applied, contacts, cap):
        if any(c["other"] == "player" and c["normal_N"] > 1 for c in contacts):
            self.had_impact = True
        effort = float(np.mean(np.square(applied / cap)))
        if not self.had_impact:
            return -.05 * effort

        health = upright_score(after)
        progress = health - upright_score(before)
        loss_of_height = float(after[2] < .48)
        return .6 * health + 2.0 * progress - .9 * loss_of_height - .05 * effort
