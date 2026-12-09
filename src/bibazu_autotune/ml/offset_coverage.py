"""Identify the recorded setups that support a relative offset recommendation."""

import math

import numpy as np

from ..analytical_model import quaternion_matrix
from ..trial_context import normalize_quaternion

OFFSET_TRAINING_SETUPS = "offset_training_setups"


def is_20x20_support(vertices_m, source, normal_axis, tolerance_m):
    normal = "xyz".index(normal_axis)
    vertices = vertices_m @ quaternion_matrix(source).T
    heights = vertices[:, normal]
    contact = vertices[heights - heights.min() <= tolerance_m]
    spans = np.ptp(contact, axis=0)
    return all(0.0195 <= spans[axis] <= 0.0205 for axis in range(3) if axis != normal)


def offset_training_setup(
    part_hash, source, turn, mount, active_nozzles, fraction, *, offset_mm, standing_20x20=False
):
    return {
        "part_hash": part_hash,
        "source_quaternion_xyzw": list(normalize_quaternion(source)),
        "axis": turn.axis,
        "signed_angle_deg": turn.signed_angle_deg,
        "array_index": mount.array_index,
        "reference_nozzle": mount.nozzle_index,
        "normal_axis": mount.normal_axis,
        "active_nozzles": list(active_nozzles),
        "inset_fraction": fraction,
        "offset_mm": offset_mm,
        "standing_20x20": standing_20x20,
    }


def has_offset_training_coverage(setup, records):
    if not isinstance(records, (list, tuple)):
        return False
    fields = ("axis", "array_index", "reference_nozzle", "normal_axis", "active_nozzles")
    for record in records:
        if not isinstance(record, dict) or any(setup[key] != record.get(key) for key in fields):
            continue
        try:
            if not math.isclose(setup["inset_fraction"], record["inset_fraction"], abs_tol=1e-8):
                continue
            # Compare at the SPS setpoint resolution, including floating-point readback.
            if not math.isclose(setup["offset_mm"], record["offset_mm"], abs_tol=1e-6):
                continue
            angle, recorded_angle = setup["signed_angle_deg"], record["signed_angle_deg"]
            if angle * recorded_angle <= 0 or not math.isclose(angle, recorded_angle, abs_tol=0.1):
                continue
            if setup["standing_20x20"] and record.get("standing_20x20") is True:
                return True
            if setup["part_hash"] == record.get("part_hash"):
                pose = normalize_quaternion(record["source_quaternion_xyzw"])
                if abs(np.dot(setup["source_quaternion_xyzw"], pose)) >= 1 - 1e-8:
                    return True
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    return False
