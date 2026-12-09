"""Geometric tests from the S2 open_start reach calibration."""

import numpy as np
from scipy.spatial.transform import Rotation

POSITION_TOL_M = 0.001
DIRECTION_TOL_DEG = 2.0


def approach_directions(center, closing, base):
    """Sample inward directions in the plane perpendicular to the two jaws."""
    start = center - base
    projected = start - (start @ closing) * closing
    if np.linalg.norm(projected) < 1e-8:
        start = np.eye(3)[np.argmin(abs(closing))]
        projected = start - (start @ closing) * closing
    first = projected / np.linalg.norm(projected)
    for degrees in range(0, 360, 30):
        yield degrees, Rotation.from_rotvec(np.deg2rad(degrees) * closing).apply(first)


def wrist_distance_bound(robot, base, yaw, target, inward):
    """A necessary distance condition for the aligned Panda spherical tool."""
    # The tip sits directly along its approach axis from the seventh joint.
    tail = robot.fixed_tail @ robot.sphere
    axis = tail[:3, 2]
    length = tail[:3, 3] @ axis
    if length <= 0 or not np.allclose(tail[:3, 3], length * axis):
        raise ValueError("Wrist distance check requires an axially mounted point tool")
    shoulder = base + Rotation.from_euler("z", yaw).apply(robot.origins[0][:3, 3])
    # Rotations preserve lengths. Even the sum of all intervening offsets
    # (with no joint limits) must span the shoulder-to-wrist distance.
    max_span = sum(float(np.linalg.norm(origin[:3, 3])) for origin in robot.origins[1:])
    needed = float(np.linalg.norm(target - length * inward - shoulder))
    tolerance = POSITION_TOL_M + 2 * length * np.sin(np.deg2rad(DIRECTION_TOL_DEG / 2))
    return {
        "panda_joint1_to_joint7_upper_m": max_span, "required_at_exact_pose_m": needed,
        "max_relief_from_pose_tolerance_m": float(tolerance),
        "excluded_even_with_tolerance": bool(needed > max_span + tolerance),
    }
