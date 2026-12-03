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


def material_fills(analysis, source_quaternion, normal_axis, turn):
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
    key = (analysis.sha256, pose, normal_axis, turn.axis, turn.signed_angle_deg > 0)
    with _lock:
        if key not in _cache:
            height = np.eye(3)["xyz".index(normal_axis)]
            along = turn.direction
            basis = np.stack((along, np.cross(height, along), height))
            # The translation onto Y=0/Z=0 cancels when subtracting the box minimum.
            vertices = analysis.vertices_m @ (basis @ quaternion_matrix(pose)).T
            _cache[key] = _sample_box(vertices, analysis.faces)
            if len(_cache) > 256:
                _cache.popitem(last=False)
        _cache.move_to_end(key)
        return _cache[key]


def _sample_box(vertices, faces):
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
        t = (height - a[:, 2]) / (b[:, 2] - a[:, 2])
        segments = (a[:, :2] + t[:, None] * (b[:, :2] - a[:, :2])).reshape(-1, 2, 2)
        left, right = segments[:, 0], segments[:, 1]
        for q, crosswise in enumerate(centers):
            mask = (left[:, 1] > crosswise) != (right[:, 1] > crosswise)
            a, b = left[mask], right[mask]
            t = (crosswise - a[:, 1]) / (b[:, 1] - a[:, 1])
            crossings = np.sort(a[:, 0] + t * (b[:, 0] - a[:, 0]))
            occupied[h, q] = np.searchsorted(crossings, centers, side="right") % 2
    half = RESOLUTION // 2
    fractions = occupied.reshape(2, half, 2, half, 2, half).mean(axis=(1, 3, 5))
    return tuple(map(float, fractions.flat))
