"""Material fractions in the oriented bounding box of the full STL."""

from collections import OrderedDict
from threading import Lock

import numpy as np

from ..analytical_model import quaternion_matrix
from ..trial_context import normalize_quaternion

FILL_FEATURES = tuple(
    (f"fill_h{h}_q{q}_l{along}", "1") for h in range(2) for q in range(2) for along in range(2)
)
RESOLUTION = 64
# Only keep the eight numbers, so closing a workpiece also releases its mesh.
_cache = OrderedDict()
_lock = Lock()


def material_fills(analysis, source_quaternion, normal_axis, turn, *, legacy=False):
    """H points away from the band, L follows the signed turn, Q = H × L."""
    pose = normalize_quaternion(source_quaternion)
    if (
        normal_axis not in ("y", "z")
        or turn.axis not in ("x", "y", "z")
        or normal_axis == turn.axis
    ):
        raise ValueError("Bandnormale und Kippachse müssen bekannte, senkrechte Achsen sein.")
    if not np.isfinite(turn.signed_angle_deg) or not 0 < abs(turn.signed_angle_deg) <= 360:
        raise ValueError("Eindeutiger Drehsinn für die Füllgrade fehlt.")
    if not analysis.geometry.valid_volume or not len(analysis.faces):
        raise ValueError("Füllgrade benötigen eine geschlossene, konsistent orientierte STL.")
    key = (analysis.sha256, pose, normal_axis, turn.axis, turn.signed_angle_deg > 0, legacy)
    with _lock:
        if key not in _cache:
            height = np.eye(3)["xyz".index(normal_axis)]
            along = turn.direction
            basis = np.stack((along, np.cross(height, along), height))
            vertices = analysis.vertices_m
            if not legacy:
                # Remove the arbitrary STL origin before rotation, rather than after it.
                vertices = vertices - vertices.min(axis=0)
            vertices = vertices @ (basis @ quaternion_matrix(pose)).T
            sample = _sample_box_legacy if legacy else _sample_box
            _cache[key] = sample(vertices, analysis.faces)
            if len(_cache) > 256:
                _cache.popitem(last=False)
        _cache.move_to_end(key)
        return _cache[key]


def _intersections(a, b, axis, coordinate):
    t = (coordinate - a[:, axis]) / (b[:, axis] - a[:, axis])
    return a + t[:, None] * (b - a)


def _ordered_intersections(a, b, axis, coordinate):
    # Adjacent triangles traverse their shared edge in opposite directions.
    # Evaluating both from the same endpoint gives bit-identical cuts, so the
    # half-open crossing rule still holds when a voxel row passes through them.
    ascending = (a[:, axis] <= b[:, axis])[:, None]
    return _intersections(np.where(ascending, a, b), np.where(ascending, b, a), axis, coordinate)


def _sample_box(vertices, faces):
    return _sample_box_with(vertices, faces, _ordered_intersections, check_parity=True)


def _sample_box_legacy(vertices, faces):
    return _sample_box_with(vertices, faces, _intersections, check_parity=False)


def _sample_box_with(vertices, faces, intersect, *, check_parity):
    span = np.ptp(vertices, axis=0)
    if not np.isfinite(span).all() or (span <= 0).any():
        raise ValueError("Die Werkstückbox hat kein endliches positives Volumen.")
    triangles = ((vertices - vertices.min(axis=0)) / span)[faces]
    starts = triangles
    ends = np.roll(triangles, -1, axis=1)
    centers = (np.arange(RESOLUTION) + 0.5) / RESOLUTION
    occupied = np.zeros((RESOLUTION, RESOLUTION, RESOLUTION), dtype=bool)
    # Each horizontal slice cuts triangles into line segments. Half-open intervals
    # count shared vertices exactly once, including on internal and disjoint contours.
    for h, height in enumerate(centers):
        crosses = (starts[:, :, 2] > height) != (ends[:, :, 2] > height)
        a, b = starts[crosses], ends[crosses]
        segments = intersect(a, b, 2, height)[:, :2].reshape(-1, 2, 2)
        left, right = segments[:, 0], segments[:, 1]
        for q, crosswise in enumerate(centers):
            mask = (left[:, 1] > crosswise) != (right[:, 1] > crosswise)
            a, b = left[mask], right[mask]
            crossings = np.sort(intersect(a, b, 1, crosswise)[:, 0])
            if check_parity and len(crossings) % 2:
                raise ValueError("Das geschlossene STL liefert eine ungerade Zahl von Schnitten.")
            occupied[h, q] = np.searchsorted(crossings, centers, side="right") % 2
    half = RESOLUTION // 2
    fractions = occupied.reshape(2, half, 2, half, 2, half).mean(axis=(1, 3, 5))
    return tuple(map(float, fractions.flat))
