import math
from pathlib import Path

import numpy as np
import pytest
import trimesh
from test_engine import parameters

from bibazu_autotune import analytical_model
from bibazu_autotune.analytical_model import (
    AnalyticalModel,
    ModelConfiguration,
    Turn,
    orient_body,
    tipping_mechanics,
)
from bibazu_autotune.autotune import AutotunePipeline
from bibazu_autotune.geometry import analyze_stl
from bibazu_autotune.ml.features import (
    LEGACY_FIXED_SETUP_METHOD,
    context_for_candidate,
    context_for_fixed_setup,
)
from bibazu_autotune.orientation_animation import rotate

DL1A_POSES = (
    (0.6123102873547679, -0.35358191878791967, 0.6124121975747997, -0.3535636278909063),
    (-0.6124699817382712, -0.3534130372397991, 0.6124445057912611, 0.3533998781897925),
    (-0.18293853115676773, 0.6829950037351333, -0.18304187131712946, 0.6830424525867869),
    (-0.6830971941775612, -0.18293132544754234, 0.6829415715427537, 0.1830441567913669),
)


@pytest.mark.parametrize(
    "source,target,axis,angle,array,pressure_pa,legacy_pressure_pa",
    [
        (0, 1, "y", -180, 2, 266884, 188530),
        (1, 0, "y", 180, 2, 295800, 207600),
        (2, 1, "z", 180, 1, 266875, 188530),
        (3, 0, "z", -180, 1, 295797, 207600),
    ],
)
def test_dl1a_uses_fixed_prism_axis_and_shares_pressure_with_ml(
    source, target, axis, angle, array, pressure_pa, legacy_pressure_pa
):
    path = Path(__file__).parent / "fixtures" / "workpieces" / "Dl1a.stl"
    analysis = analyze_stl(path, density=1150)
    context = {
        "part_name": "Dl1a",
        "source_pose_id": source,
        "target_pose_id": target,
        "source_quaternion_xyzw": DL1A_POSES[source],
        "target_quaternion_xyzw": DL1A_POSES[target],
        "commands": [{"axis": axis, "signed_angle_deg": angle}],
    }
    config = ModelConfiguration(distance_m=0.025)
    params = parameters()
    result = AutotunePipeline().prepare(analysis, context, params, config)
    assert not result.missing
    candidate = next(c for c in result.candidates if c.key == (array, 1))
    assert candidate.status == "outside_model", candidate.message
    assert candidate.mechanics.bearing_profile_length_m == pytest.approx(0.05, abs=1e-5)
    assert candidate.pressure.gauge_pa == pytest.approx(pressure_pa, abs=15)

    features = context_for_candidate(analysis, candidate, config, params)
    assert features.analytical_gauge(50) == pytest.approx(candidate.pressure.gauge_pa / 100)
    recorded = params["arrays"][array - 1]
    recorded["offset_mm"] = candidate.impact.offset_m * 1000
    recorded["nozzles_enabled"] = [i in candidate.impact.active_nozzles for i in range(1, 7)]
    fixed = context_for_fixed_setup(
        analysis, DL1A_POSES[source], candidate.turn, candidate.mount, config, params
    )
    assert fixed.analytical_gauge(50) == pytest.approx(features.analytical_gauge(50))
    legacy = context_for_fixed_setup(
        analysis,
        DL1A_POSES[source],
        candidate.turn,
        candidate.mount,
        config,
        params,
        setup_method=LEGACY_FIXED_SETUP_METHOD,
    )
    assert legacy.analytical_gauge(50) * 100 == pytest.approx(legacy_pressure_pa, abs=15)


def _step_mesh(*, mirrored=False, tapered=False):
    # Extrude the stepped X/Z side view along the transverse width Y.
    section = [(0, 3), (30, 3), (30, 0), (80, 0), (80, 20), (0, 30 if tapered else 20)]
    triangles = [[0, 1, 5], [1, 4, 5], [1, 2, 3], [1, 3, 4]]
    mesh = trimesh.creation.extrude_triangulation(section, triangles, 20)
    sign = -1 if mirrored else 1
    mesh.apply_transform(np.array([[sign, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]))
    return mesh


@pytest.mark.parametrize("mirrored", [False, True])
def test_step_box_extends_bearing_profile_only_towards_overhang(tmp_path, mirrored):
    path = tmp_path / "step.stl"
    _step_mesh(mirrored=mirrored).export(path)
    analysis = analyze_stl(path, density=1150)
    config = ModelConfiguration()
    angle = 180 if mirrored else -180
    mount = next(m for m in config.mounts if m.array_index == 2 and m.nozzle_index == 1)
    body = orient_body(analysis, {"source_quaternion_xyzw": [0, 0, 0, 1]})
    result = tipping_mechanics(body, Turn("y", angle), mount, config)
    assert result.bearing_profile_length_m == pytest.approx(0.05)
    assert result.pivot_m[0] == pytest.approx(0)
    offset = body.center - result.pivot_m
    assert result.inertia_axis_kg_m2 == pytest.approx(
        body.inertia[1, 1] + body.mass_kg * (offset[0] ** 2 + offset[2] ** 2)
    )
    direct = tipping_mechanics(body, Turn("y", -angle), mount, config)
    assert direct.bearing_profile_length_m is None


def test_tapered_overhang_does_not_get_a_prism_axis(tmp_path):
    path = tmp_path / "tapered.stl"
    _step_mesh(tapered=True).export(path)
    analysis = analyze_stl(path, density=1150)
    config = ModelConfiguration()
    source = [0, 0, 0, 1]
    context = {
        "source_quaternion_xyzw": source,
        "target_quaternion_xyzw": rotate(source, "y", -180),
        "actuation": "free_y",
        "signed_angle_deg": -180,
    }
    results = AnalyticalModel().evaluate(analysis, context, parameters(), config)
    assert results
    assert all(c.status == "blocked" and "durchdringt" in c.message for c in results)


def test_prism_axis_does_not_allow_collision_with_other_bearing_plane(tmp_path, monkeypatch):
    mesh = _step_mesh()
    mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 0, 1]))
    path = tmp_path / "step_across_belt.stl"
    mesh.export(path)
    analysis = analyze_stl(path, density=1150)
    config = ModelConfiguration(uphill_deg=0, cross_slope_deg=0)
    mount = next(m for m in config.mounts if m.array_index == 2 and m.nozzle_index == 4)
    body = orient_body(analysis, {"source_quaternion_xyzw": [0, 0, 0, 1]})

    detected = []
    detect_profile = analytical_model.bearing_profile_length

    def track_profile(*args):
        length = detect_profile(*args)
        detected.append(length)
        return length

    monkeypatch.setattr(analytical_model, "bearing_profile_length", track_profile)
    with pytest.raises(ValueError, match="durchdringt"):
        tipping_mechanics(body, Turn("x", 90), mount, config)
    assert detected == [pytest.approx(0.05)]
