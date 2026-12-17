"""M06 residual policy contract in MuJoCo simulator DOF order."""

from dataclasses import dataclass

import numpy as np

SCHEMA_VERSION = 1
INTENTS = (
    "TRACK", "LOOK_REQUEST", "RETREAT_REQUEST", "AVOID_REQUEST",
    "BRACE", "RECOVER_REQUEST",
)
ARM_CAP_RAD = 0.24
RECOVERY_CAP_RAD = 0.8


@dataclass(frozen=True)
class MotorObservation:
    version: int
    environment: np.ndarray
    joint_position: np.ndarray
    joint_velocity: np.ndarray
    gravity_local: np.ndarray
    root_velocity_local: np.ndarray
    root_angular_velocity_local: np.ndarray
    root_height: float
    previous_residual: np.ndarray
    tracker_targets: np.ndarray
    arm_dof_indices: np.ndarray
    goal: np.ndarray
    support: np.ndarray | None = None


@dataclass(frozen=True)
class RecoveryCommand:
    residual: np.ndarray


def goal_vector(perception, root_position, heading):
    """Encode intent, confidence, local direction and optional local target.

    Position offsets are in meters. The last channel marks target validity.
    """
    intent = perception["intent"]
    encoded = np.zeros(len(INTENTS), dtype=np.float32)
    encoded[INTENTS.index(intent)] = 1
    direction = heading.T @ perception["direction"]
    target = np.zeros(3)
    valid = intent == "BRACE" and perception["target"] is not None
    if valid:
        offset = np.asarray(perception["target"]) - root_position
        target[:2] = heading.T @ offset[:2]
        target[2] = offset[2]
    return np.asarray(
        [*encoded, perception["confidence"], *direction, *target, valid],
        dtype=np.float32,
    )


def compose_targets(base, indices, requested, limits, limited, cap_rad=ARM_CAP_RAD):
    """Apply a residual in radians to selected targets within the configured cap.

    If a tracker target already lies beyond a joint limit, only corrections
    toward the valid interval are allowed. A limit never increases the
    magnitude of a requested correction.
    """
    requested = np.asarray(requested, dtype=float)
    if requested.shape != indices.shape or not np.isfinite(requested).all():
        raise ValueError("Residual policy must return one finite value per selected DOF")
    if not np.any(requested):
        return base

    original = base[indices]
    delta = np.clip(requested, -cap_rad, cap_rad)
    lower = np.minimum(limits[limited, 0] - original[limited], 0)
    upper = np.maximum(limits[limited, 1] - original[limited], 0)
    delta[limited] = np.clip(delta[limited], lower, upper)
    output = base.copy()
    output[indices] = original + delta
    return output
