from itertools import product
from pathlib import Path

import numpy as np
import pytest
import trimesh

from bibazu_autotune.analytical_model import Turn
from bibazu_autotune.geometry import analyze_stl
from bibazu_autotune.ml.material_fill import FILL_FEATURES, material_fills
from bibazu_autotune.orientation_animation import rotate

PARTS = Path(__file__).parent / "fixtures" / "workpieces"
IDENTITY = (0, 0, 0, 1)


def fills(analysis, pose=IDENTITY, angle=90, normal="z"):
    return material_fills(analysis, pose, normal, Turn("x", angle))


def test_full_box_and_known_corner(tmp_path):
    part = tmp_path / "box.stl"
    trimesh.creation.box(extents=[16, 24, 32]).export(part)
    assert fills(analyze_stl(part)) == (1,) * 8
    centers = [point for point in product(range(4), repeat=3) if point != (3, 0, 3)]
    trimesh.voxel.ops.multibox(centers, remove_internal_faces=True).export(part)
    analysis = analyze_stl(part)
    for angle, normal, name in [
        (180, "z", "fill_h1_q0_l1"),
        (-180, "z", "fill_h1_q1_l0"),
        (180, "y", "fill_h0_q0_l1"),
    ]:
        assert dict(
            zip(dict(FILL_FEATURES), fills(analysis, angle=angle, normal=normal), strict=True)
        ) == {key: 0.875 if key == name else 1 for key, _ in FILL_FEATURES}


def test_full_box_independent_of_origin_and_face_diagonals(tmp_path):
    mesh = trimesh.creation.box(extents=[20, 20, 30])
    first = tmp_path / "centered.stl"
    mesh.export(first)
    # Rotation around the square cross-section changes the triangulated diagonals
    # but leaves the physical cuboid unchanged. The second STL has a corner origin.
    mesh.apply_transform(
        [[0, -1, 0, 10], [1, 0, 0, 10], [0, 0, 1, 15], [0, 0, 0, 1]]
    )
    second = tmp_path / "translated.stl"
    mesh.export(second)
    pose = rotate(IDENTITY, "y", -90)
    turn = Turn("y", -90)
    for path in (first, second):
        analysis = analyze_stl(path)
        assert material_fills(analysis, pose, "z", turn) == (1.0,) * 8


def test_internal_cavity(tmp_path):
    outer = trimesh.creation.box(extents=[4, 4, 4])
    cavity = trimesh.creation.box(extents=[2, 2, 2])
    cavity.invert()
    path = tmp_path / "cavity.stl"
    (outer + cavity).export(path)
    assert fills(analyze_stl(path)) == (0.875,) * 8


def test_rk1a_pins_change_layer():
    analysis = analyze_stl(PARTS / "Rk1a.STL")
    upright = fills(analysis)
    assert upright == pytest.approx((0.714,) * 4 + (0.789,) * 4, abs=0.02)
    assert fills(analysis, (1, 0, 0, 0)) == pytest.approx(upright[4:] + upright[:4], abs=0.002)


def test_kl4i_flat_moves_to_the_other_end():
    analysis = analyze_stl(PARTS / "Kl4i.STL")
    initial = rotate(IDENTITY, "y", -90)
    for pose, end in [(initial, 0), (rotate(initial, "z", 180), 1)]:
        cells = np.array(fills(analysis, pose)).reshape(2, 2, 2)
        empty = np.zeros_like(cells, dtype=bool)
        empty[1, :, end] = True
        assert np.all(cells[empty] == 0)
        assert cells[~empty] == pytest.approx([0.785] * 6, abs=0.02)
