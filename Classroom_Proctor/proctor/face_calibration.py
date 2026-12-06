"""Corrections fitted to Columbia Gaze development subjects."""
from math import copysign


# The head correction is capped outside the measured working range.
YAW_GAIN = 1.320683
IRIS_YAW_SHIFT = .00460521
VERTICAL_WEIGHTS = (-269.126839, 79.311293, -.0980257)


def corrected_yaw(yaw):
    return yaw + copysign(min(7.0, (YAW_GAIN - 1) * abs(yaw)), yaw)


def projected_eye_motion(offsets, heights, apertures, head, mesh_pose):
    yaw, pitch = head if mesh_pose else (0.0, 0.0)
    horizontal = tuple(offset + IRIS_YAW_SHIFT * yaw for offset in offsets)
    height = sum(heights) / 2
    aperture = sum(apertures) / 2
    vertical = sum(a * b for a, b in zip(VERTICAL_WEIGHTS, (height, aperture, pitch)))
    return horizontal, vertical
