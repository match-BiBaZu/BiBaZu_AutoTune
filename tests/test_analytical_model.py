import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import trimesh
from shapely import Polygon, box
from test_engine import parameters
from test_geometry import write_box

from bibazu_autotune.analytical_model import (
    AnalyticalModel,
    AnalyticalPressureModel,
    AutomaticOffsetEstimator,
    ModelConfiguration,
    NozzleMount,
    TippingMechanics,
    Turn,
    coverage_weights,
    drag_factor,
    drag_force,
    jet_hit_weights,
    jet_overlap_fractions,
    orient_body,
    resolve_turn,
    tipping_mechanics,
)
from bibazu_autotune.autotune import AutotunePipeline
from bibazu_autotune.geometry import analyze_stl
from bibazu_autotune.ml.features import (
    LEGACY_FIXED_SETUP_METHOD,
    context_for_candidate,
    model_coefficients,
)
from bibazu_autotune.model_defaults import ModelDefaultsStore
from bibazu_autotune.orientation_animation import rotate
from bibazu_autotune.pressure_scaling import scale_pressure
from bibazu_autotune.trial_context import manual_context


def configured(**values):
    # Preserve the original reference geometry independently of current machine defaults.
    config = ModelConfiguration(
        **{
            "diameter_m": 0.0007,
            "pitch_m": (0.024 - 0.0007) / 7,
            "offset_safety_m": 0,
            "offset_strategy": "fixed",
            **values,
        }
    )
    return replace(
        config,
        mounts=tuple(
            replace(
                m,
                row_center_m=(0.015 if m.normal_axis == "z" else 0.02)
                + (2 * (m.nozzle_index - 1) if m.nozzle_index <= 3 else 0),
                longitudinal_offset_m=2.0 * (m.nozzle_index - 4) if m.nozzle_index >= 4 else 0,
            )
            for m in config.mounts
        ),
    )


def pose(axis="y", angle=90, sha="a" * 64):
    target = [0.0, 0.0, 0.0, math.cos(math.radians(angle) / 2)]
    target["xyz".index(axis)] = math.sin(math.radians(angle) / 2)
    return manual_context("Box", sha, [0, 0, 0, 1], target)


def analyzed_body(tmp_path):
    analysis = analyze_stl(write_box(tmp_path / "box.stl"), density=2700)
    ctx = pose(sha=analysis.sha256)
    return analysis, ctx, orient_body(analysis, ctx)


def test_fixed_offset_uses_recorded_nozzles_even_when_auto_selection_differs(tmp_path):
    _, _, body = analyzed_body(tmp_path)
    config = configured()
    turn = Turn("y", 90)
    mount = next(m for m in config.mounts if m.array_index == 2 and m.nozzle_index == 1)
    mechanics = tipping_mechanics(body, turn, mount, config)
    estimator = AutomaticOffsetEstimator()
    automatic = estimator.estimate(body, turn, mount, mechanics, config)
    offset = automatic.offset_m - 0.001
    fixed = estimator.at_offset(body, turn, mount, mechanics, config, offset, (1,))
    assert fixed.offset_m == offset
    assert fixed.active_nozzles == (1,)
    assert all(nozzle == 1 for nozzle, _ in fixed.opening_ids)
    assert fixed.points_m[0][0] == pytest.approx(automatic.points_m[0][0] + 0.001)
    inactive_reference = estimator.at_offset(body, turn, mount, mechanics, config, offset, (2,))
    assert inactive_reference.active_nozzles == (2,)
    assert inactive_reference.area_eff_m2 == 0


def test_gravity_and_default_mounts():
    config = ModelConfiguration()
    assert config.gravity[0] == pytest.approx(-9.81 * math.sin(math.radians(2.2)))
    assert config.gravity[1] == pytest.approx(-9.81 * math.cos(math.radians(2.2)) / math.sqrt(2))
    assert config.gravity[1] == config.gravity[2]
    assert np.linalg.norm(config.gravity) == pytest.approx(9.81)
    assert config.diameter_m == 0.0008
    assert config.pitch_m == 0.0028
    assert config.center_span_m == pytest.approx(0.0196)
    assert config.outer_width_m == pytest.approx(0.0204)
    assert [
        (m.array_index, m.nozzle_index)
        for m in config.mounts
        if m.rotation_axis == "y" and m.nozzle_index == 1
    ] == [
        (2, 1),
        (4, 1),
    ]
    assert [
        (m.array_index, m.nozzle_index)
        for m in config.mounts
        if m.rotation_axis == "z" and m.nozzle_index == 1
    ] == [
        (1, 1),
        (3, 1),
    ]


@pytest.mark.parametrize("axis,angle", [("y", 180), ("z", -90)])
def test_cylinder_mantle_weights_include_partial_hits_and_preserve_nozzle_selection(
    tmp_path, axis, angle
):
    path = tmp_path / "cylinder.stl"
    trimesh.creation.cylinder(radius=10, height=30, sections=256).export(path)
    analysis = analyze_stl(path, density=1200)
    source = rotate([0, 0, 0, 1], "y", -90)
    context = manual_context(
        path.stem,
        analysis.sha256,
        source,
        rotate(source, axis, angle),
        rotation_axis=axis,
        signed_angle_deg=angle,
    )
    config = ModelConfiguration(
        distance_m=0.0174, half_hit_lower=0.1, cylinder_distance_loss_factor=2
    )
    values = parameters()
    for array in values["arrays"]:
        array["pulse_duration_ms"] = 50
    model = AnalyticalModel()
    candidate = model.evaluate(analysis, context, values, config)[0]
    impact = candidate.impact
    assert impact.weights[:8] == (0.50, 0.80, 0.95, 1, 0.85, 0.55, 0.05, 0.05)
    assert impact.area_eff_m2 == pytest.approx(4.75 * math.pi * config.jet_radius_m**2)
    assert impact.opening_distances_m[3] == pytest.approx(0.017455, abs=1e-6)
    transverse = 1 if axis == "y" else 2
    assert impact.points_m[7][transverse] > 0.020  # Only the footprint reaches the mantle.
    assert impact.geometric_weights[7] == 0.5
    assert 0.020 < impact.opening_distances_m[7] < 0.0274
    assert all(distance is None for distance in impact.opening_distances_m[8:])

    stronger = replace(config, cylinder_distance_loss_factor=3)
    changed = model.evaluate(analysis, context, values, stronger)[0]
    assert changed.impact.offset_m == impact.offset_m
    assert changed.impact.active_nozzles == impact.active_nozzles == (1,)
    assert changed.impact.full_weights == impact.full_weights
    assert changed.impact.geometric_weights == impact.geometric_weights
    assert changed.impact.area_eff_m2 < impact.area_eff_m2
    assert changed.pressure.gauge_pa > candidate.pressure.gauge_pa

    zero_area = replace(config, cylinder_distance_loss_factor=20_000)
    for setup_only in (False, True):
        blocked = model.evaluate(analysis, context, values, zero_area, setup_only=setup_only)[0]
        assert blocked.impact.active_nozzles == (1,)
        assert blocked.impact.area_eff_m2 == 0
        assert blocked.status == "blocked" and blocked.pressure is None
        assert "Keine wirksame Strahlfläche" in blocked.message


def test_cylinder_distance_factor_default_round_trip_and_validation(tmp_path):
    store = ModelDefaultsStore(tmp_path / "defaults.json")
    store.path.write_text('{"schema_version": 2, "model_parameters": {}}', "utf-8")
    config = store.load().configuration
    assert config.cylinder_distance_loss_factor == 1
    store.save_parameters(replace(config, cylinder_distance_loss_factor=2.7), 1200)
    assert store.load().configuration.cylinder_distance_loss_factor == 2.7
    for factor in (0, 0.5, 1):
        store.save_parameters(replace(config, cylinder_distance_loss_factor=factor), 1200)
        assert store.load().configuration.cylinder_distance_loss_factor == factor
    for invalid in (-0.1, float("nan"), float("inf"), True, "2"):
        with pytest.raises(ValueError, match="Abstandsabwertung"):
            replace(config, cylinder_distance_loss_factor=invalid).validate()


def test_sloped_triangle_uses_local_distances_in_analytical_and_ml_setup(tmp_path):
    path = tmp_path / "triangle.stl"
    mesh = trimesh.creation.extrude_triangulation([[0, 0], [20, 10], [0, 20]], [[0, 1, 2]], 30)
    # Extrude along X, with a triangular Y/Z section whose near face is z = y / 2.
    mesh.apply_transform(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]))
    mesh.export(path)
    analysis = analyze_stl(path, density=1294)
    source = [0, 0, 0, 1]
    context = manual_context(
        path.stem,
        analysis.sha256,
        source,
        rotate(source, "y", 180),
        rotation_axis="y",
        signed_angle_deg=180,
    )
    config = ModelConfiguration()
    values = parameters()
    model = AnalyticalModel()
    candidate = model.evaluate(analysis, context, values, config)[0]
    baseline = model.evaluate(
        analysis, context, values, replace(config, cylinder_distance_loss_factor=0)
    )[0]

    impact = candidate.impact
    assert impact.offset_m == baseline.impact.offset_m
    assert impact.active_nozzles == baseline.impact.active_nozzles == (1,)
    assert impact.geometric_weights == baseline.impact.geometric_weights
    assert impact.opening_distances_m[:7] == pytest.approx(
        [config.distance_m + point[1] / 2 for point in impact.points_m[:7]]
    )
    assert impact.weights[:8] == (0.9, 0.75, 0.7, 0.6, 0.55, 0.5, 0.2, 0.0)
    assert impact.area_eff_m2 == pytest.approx(4.2 * math.pi * config.jet_radius_m**2)
    assert candidate.pressure.gauge_pa > baseline.pressure.gauge_pa

    features = context_for_candidate(analysis, candidate, config, values, source_quaternion=source)
    assert features.fixed_setup().area_eff_m2 == pytest.approx(impact.area_eff_m2)
    old_model = features.fixed_setup(
        coefficients=model_coefficients(replace(config, cylinder_distance_loss_factor=2)),
        setup_method=LEGACY_FIXED_SETUP_METHOD,
    )
    assert old_model.area_eff_m2 == pytest.approx(baseline.impact.area_eff_m2)


@pytest.mark.parametrize("axis,angle", [("x", 90), ("y", -90), ("z", 90)])
def test_pose_turn_and_roadmap_priority(axis, angle):
    config = ModelConfiguration()
    assert resolve_turn(pose(axis, angle), config) == Turn(axis, angle)
    ctx = {**pose(), "kind": "roadmap", "actuation": f"free_{axis}", "signed_angle_deg": angle}
    assert resolve_turn(ctx, config) == Turn(axis, angle)
    ctx["commands"] = [{"axis": "x", "signed_angle_deg": -45}]
    assert resolve_turn(ctx, config) == Turn("x", -45)


def test_ambiguous_and_multi_step_turns():
    config = ModelConfiguration()
    with pytest.raises(ValueError, match="mehrdeutig"):
        resolve_turn(pose(angle=180), config)
    assert resolve_turn(
        pose(angle=180), replace(config, manual_axis="y", manual_angle_deg=-180)
    ) == Turn("y", -180)
    with pytest.raises(ValueError, match="Mehrstufige"):
        resolve_turn({**pose(), "flip_count": 2}, config)
    with pytest.raises(ValueError, match="eindeutige"):
        resolve_turn(pose(angle=0), config)
    with pytest.raises(ValueError, match="passen nicht"):
        resolve_turn(pose(angle=180), replace(config, manual_axis="x", manual_angle_deg=180))


@pytest.mark.parametrize(
    "axis,sign,normal,beta,half,vertical",
    [
        ("y", 1, "z", 0, 0.01, 0.02),
        ("y", -1, "z", 0, 0.01, 0.02),
        ("z", 1, "y", 90, 0.01, 0.015),
        ("z", -1, "y", 90, 0.01, 0.015),
        ("x", 1, "y", 90, 0.02, 0.015),
        ("x", -1, "z", 0, 0.015, 0.02),
    ],
)
def test_box_mechanics_independent_reference(tmp_path, axis, sign, normal, beta, half, vertical):
    _, _, body = analyzed_body(tmp_path)
    config = configured(uphill_deg=0, cross_slope_deg=beta)
    mount = NozzleMount(1, 4 if axis == "x" else 1, axis, normal, 0.01)
    result = tipping_mechanics(body, Turn(axis, sign * 90), mount, config)
    assert result.delta_h_m == pytest.approx(math.hypot(half, vertical) - vertical)
    assert result.tipping_angle_deg == pytest.approx(math.degrees(math.atan2(half, vertical)))
    dimensions = [0.02, 0.03, 0.04]
    perpendicular = [dimensions[i] for i in range(3) if i != "xyz".index(axis)]
    expected = body.mass_kg * (
        (perpendicular[0] ** 2 + perpendicular[1] ** 2) / 12 + half**2 + vertical**2
    )
    assert result.inertia_axis_kg_m2 == pytest.approx(expected)


def test_collision_and_missing_straight_edge(tmp_path):
    _, _, body = analyzed_body(tmp_path)
    with pytest.raises(ValueError, match="durchdringt"):
        tipping_mechanics(
            body,
            Turn("x", 90),
            NozzleMount(2, 4, "x", "z", 0.01),
            configured(uphill_deg=0, cross_slope_deg=0),
        )
    vertices = np.array([[0, 0, 0], [0.01, 0.02, 0], [0, 0, 0.03], [0.01, 0.02, 0.03]])
    irregular = replace(body, vertices=vertices)
    with pytest.raises(ValueError, match="Kippkante"):
        tipping_mechanics(irregular, Turn("y", 90), NozzleMount(2, 1, "y", "z", 0.01), configured())


@pytest.mark.parametrize("angle", [90, -90])
def test_offset_conversion_full_hits_and_lever(tmp_path, angle):
    _, _, body = analyzed_body(tmp_path)
    config = configured(uphill_deg=0, cross_slope_deg=0, spread_angle_deg=0)
    mount = next(m for m in config.mounts if m.array_index == 2 and m.nozzle_index == 1)
    turn = Turn("y", angle)
    mechanics = tipping_mechanics(body, turn, mount, config)
    impact = AutomaticOffsetEstimator().estimate(body, turn, mount, mechanics, config)
    assert impact.weights == (1.0,) * 8 + (0.0,) * 16
    assert impact.active_nozzles == (1,)
    radius = config.jet_radius_m
    for p in impact.points_m[:8]:
        assert p[0] == pytest.approx(body.vertices[:, 0].max() - impact.offset_m)
    assert impact.area_eff_m2 == pytest.approx(8 * math.pi * radius**2)
    assert impact.lever_arm_m == pytest.approx(0.02 - radius - config.margin_m, abs=1e-7)
    assert abs(impact.com_offsets_m[0][0]) != pytest.approx(impact.lever_arm_m)
    clearance = radius + config.margin_m
    expected_offset = 0.02 - clearance if angle > 0 else clearance
    assert impact.offset_m == pytest.approx(expected_offset, abs=1e-7)


def test_partial_width_shift_and_no_hit(tmp_path):
    _, _, body = analyzed_body(tmp_path)
    config = configured(uphill_deg=0, cross_slope_deg=0)
    mount = next(m for m in config.mounts if m.array_index == 2 and m.nozzle_index == 1)
    turn = Turn("y", 90)
    mechanics = tipping_mechanics(body, turn, mount, config)
    estimator = AutomaticOffsetEstimator()
    partial = estimator.estimate(body, turn, mount, mechanics, config)
    assert sum(partial.weights) == 8
    assert 0 < sum(partial.full_weights) < sum(partial.weights)
    one = estimator.estimate(
        body,
        turn,
        replace(mount, row_center_m=-0.005),
        mechanics,
        replace(config, spread_angle_deg=0),
    )
    assert 0 < sum(one.weights) < 8
    single = estimator.estimate(
        body,
        turn,
        replace(mount, row_center_m=0.039),
        mechanics,
        replace(config, spread_angle_deg=0),
    )
    assert sum(single.weights) == 1
    with pytest.raises(ValueError, match="Öffnung"):
        estimator.estimate(body, turn, replace(mount, row_center_m=1), mechanics, config)


def test_three_hit_weights_and_tangency():
    shape = box(0, 0, 10, 10)
    assert jet_hit_weights(shape, [(5, 5), (0, 5), (-0.5, 5), (-1, 5), (-1.1, 5)], 1) == (
        1,
        0.5,
        0,
        0,
        0,
    )
    hollow = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], holes=[[(3, 3), (7, 3), (7, 7), (3, 7)]])
    assert jet_hit_weights(hollow, [(5, 5), (2.5, 5), (3, 5), (3.5, 5), (4, 5)], 1) == (
        0,
        1,
        0.5,
        0,
        0,
    )


def test_coverage_against_circular_segment_reference():
    positions = [-1.1, -1, -0.8, -0.5, -0.4, 0, 0.4, 0.5, 0.8, 1, 1.1]
    centers = [(x, 0) for x in positions]
    shape = box(0, -10, 10, 10)
    expected = [
        0 if x <= -1 else 1 if x >= 1 else 0.5 + (math.asin(x) + x * math.sqrt(1 - x * x)) / math.pi
        for x in positions
    ]
    actual = jet_overlap_fractions(shape, centers, 1)
    assert actual == pytest.approx(expected, abs=1e-5)
    assert jet_hit_weights(shape, centers, 1) == (0, 0, 0, 0, 0.5, 0.5, 0.5, 1, 1, 1, 1)
    # Coverage depends on the relative geometry, not on the import length unit.
    assert jet_overlap_fractions(
        box(0, -0.01, 0.01, 0.01), [(x / 1000, 0) for x in positions], 0.001
    ) == pytest.approx(actual, abs=1e-12)


def test_half_hit_interval_thresholds_and_customization():
    assert coverage_weights((0, 0.249999, 0.25, 0.5, 0.749999, 0.75, 1)) == (
        0,
        0,
        0.5,
        0.5,
        0.5,
        1,
        1,
    )
    shape, centers = box(0, -10, 10, 10), [(-0.2, 0), (0, 0), (0.2, 0)]
    assert jet_hit_weights(shape, centers, 1) == (0.5, 0.5, 0.5)
    assert jet_hit_weights(shape, centers, 1, half_lower=0.4, half_upper=0.6) == (0, 0.5, 1)


@pytest.mark.parametrize(
    "lower,upper",
    [
        (0, 0.75),
        (0.25, 1),
        (0.6, 0.7),
        (0.2, 0.4),
        (0.5, 0.5),
        (float("nan"), 0.75),
        (0.25, float("inf")),
    ],
)
def test_invalid_hit_thresholds_rejected(lower, upper):
    with pytest.raises(ValueError, match="Treffergrenzen"):
        ModelConfiguration(half_hit_lower=lower, half_hit_upper=upper).validate()
    with pytest.raises(ValueError, match="Treffergrenzen"):
        jet_hit_weights(box(0, 0, 1, 1), [(0.5, 0.5)], 1, half_lower=lower, half_upper=upper)


def test_screenshot_regression_seven_hits_one_misses(tmp_path):
    mesh = trimesh.creation.box(extents=[80, 20, 20])
    # A tiny non-cardinal pose reproduces the near-edge placement in the screenshot.
    mesh.apply_transform(trimesh.transformations.rotation_matrix(math.radians(0.004), [0, 0, 1]))
    path = tmp_path / "near_edge.stl"
    path.write_bytes(trimesh.exchange.stl.export_stl(mesh))
    analysis = analyze_stl(path, density=1000)
    body = orient_body(analysis, pose("y", -90))
    config = configured(distance_m=0.0174, contact_tolerance_m=0.00005)
    mount = NozzleMount(2, 1, "y", "z", 0.012)
    turn = Turn("y", -90)
    mechanics = tipping_mechanics(body, turn, mount, config)
    impact = AutomaticOffsetEstimator().estimate(body, turn, mount, mechanics, config)
    assert impact.weights == (0.5,) + (1.0,) * 5 + (0.5, 0.0) + (0.0,) * 16
    assert len(impact.coverage_fractions) == 24
    assert 0.5 < impact.coverage_fractions[0] < 0.75
    assert 0.25 < impact.coverage_fractions[6] < 0.5
    assert impact.coverage_fractions[7] == 0
    assert sum(impact.full_weights) == 1
    assert impact.offset_m == pytest.approx(0.0078366 - config.jet_radius_m, abs=1e-6)
    assert impact.area_eff_m2 == pytest.approx(6 * math.pi * config.jet_radius_m**2)
    predictor = AnalyticalPressureModel()
    weighted = predictor.predict(body, mechanics, impact, 100, config)
    binary = predictor.predict(
        body,
        mechanics,
        replace(impact, area_eff_m2=7 * math.pi * config.jet_radius_m**2),
        100,
        config,
    )
    full_only = predictor.predict(
        body,
        mechanics,
        replace(impact, area_eff_m2=sum(impact.full_weights) * math.pi * config.jet_radius_m**2),
        100,
        config,
    )
    assert binary.gauge_pa < weighted.gauge_pa < full_only.gauge_pa


def test_holes_are_excluded_by_exact_projection(tmp_path):
    _, _, body = analyzed_body(tmp_path)
    # Four solid bars make a frame with a through-opening in the XY projection.
    bars = []
    for extents, center in [
        ([0.04, 0.004, 0.01], [0, 0.002, 0.005]),
        ([0.04, 0.004, 0.01], [0, 0.038, 0.005]),
        ([0.004, 0.032, 0.01], [-0.018, 0.02, 0.005]),
        ([0.004, 0.032, 0.01], [0.018, 0.02, 0.005]),
    ]:
        mesh = trimesh.creation.box(extents=extents)
        mesh.apply_translation(center)
        bars.append(mesh)
    frame = trimesh.util.concatenate(bars)
    body = replace(body, vertices=np.asarray(frame.vertices), faces=np.asarray(frame.faces))
    shape = body.silhouette("z")
    from shapely import Point

    assert not shape.covers(Point(0, 0.02))
    assert shape.covers(Point(-0.018, 0.02))
    config = configured(uphill_deg=0, cross_slope_deg=0, spread_angle_deg=0)
    mechanics = TippingMechanics((0.02, 0.04, 0), ((-0.02, 0.04, 0), (0.02, 0.04, 0)), 1, 0.01, 45)
    impact = AutomaticOffsetEstimator().estimate(
        body, Turn("x", -90), NozzleMount(2, 4, "x", "z", 0.02), mechanics, config
    )
    assert sum(impact.weights) == 1  # A bounding box would incorrectly admit all eight.


def test_longitudinal_row_offsets_center_maximal_region(tmp_path):
    _, _, body = analyzed_body(tmp_path)
    config = configured(
        uphill_deg=0, cross_slope_deg=0, spread_angle_deg=0, opening_count=3, pitch_m=0.004
    )
    mount = NozzleMount(2, 4, "x", "z", 0.01)
    mechanics = tipping_mechanics(body, Turn("x", -90), mount, config)
    impact = AutomaticOffsetEstimator().estimate(body, Turn("x", -90), mount, mechanics, config)
    assert sum(impact.weights) == 3
    assert np.diff([p[0] for p in impact.points_m[:3]]) == pytest.approx([0.004, 0.004])
    assert np.mean([p[0] for p in impact.points_m[:3]]) == pytest.approx(0, abs=1e-8)


@pytest.mark.parametrize("c_c", [0.5, 1.0, 1.2])
@pytest.mark.parametrize("gauge_pa", [0, 5000, 40000, 80000])
def test_drag_force_matches_reference_equation_5_3(c_c, gauge_pa):
    config = ModelConfiguration(
        distance_m=0.025, drag_coefficient=0.9, mesh_coefficient=0.6, concentricity_coefficient=c_c
    )
    # Independent direct transcription of (5.3), not using drag_factor or jet_radius_m.
    p_0, p_1, A_st = 101300 + gauge_pa, 101300, 0.0002
    expected = (
        0.9
        * c_c**2
        * 0.6
        * A_st
        * p_1
        * 1.4
        / (1.4 - 1)
        * ((p_0 / p_1) ** ((1.4 - 1) / 1.4) - 1)
        * (0.0008 / (0.0008 + 2 * 0.025 * math.tan(math.radians(20) / 2))) ** 2
    )
    assert drag_force(gauge_pa, A_st, config) == pytest.approx(expected, rel=1e-12)


def test_concentricity_halves_to_quarter_force_and_one_preserves_previous_force():
    config = ModelConfiguration(distance_m=0.025)
    previous_force = 0.02300857996507076  # Captured before adopting c_c**2.
    assert drag_force(40000, 0.0002, config) == pytest.approx(previous_force, rel=1e-12)
    assert drag_force(
        40000, 0.0002, replace(config, concentricity_coefficient=0.5)
    ) == pytest.approx(previous_force / 4, rel=1e-12)


@pytest.mark.parametrize("c_c", [1e200, 1e308])
def test_concentricity_square_overflow_is_reported_as_value_error(c_c):
    with pytest.raises(ValueError, match="Strömungsfaktor.*endlichen Zahlenbereichs"):
        drag_factor(0.0002, ModelConfiguration(concentricity_coefficient=c_c))


@pytest.mark.parametrize("c_c", [0.5, 1.0, 1.2])
@pytest.mark.parametrize("pulse_ms", [10, 100, 500])
def test_pressure_inverse_matches_force_without_clipping(tmp_path, pulse_ms, c_c):
    _, _, body = analyzed_body(tmp_path)
    config = configured(
        distance_m=0.025, uphill_deg=0, cross_slope_deg=0, concentricity_coefficient=c_c
    )
    mount = next(m for m in config.mounts if m.array_index == 2 and m.nozzle_index == 1)
    mechanics = tipping_mechanics(body, Turn("y", 90), mount, config)
    impact = AutomaticOffsetEstimator().estimate(body, Turn("y", 90), mount, mechanics, config)
    result = AnalyticalPressureModel().predict(body, mechanics, impact, pulse_ms, config)
    expected_force = math.sqrt(
        2 * mechanics.inertia_axis_kg_m2 * body.mass_kg * 9.81 * mechanics.delta_h_m
    ) / (pulse_ms / 1000 * impact.lever_arm_m)
    assert result.force_n == pytest.approx(expected_force)
    assert drag_force(result.gauge_pa, impact.area_eff_m2, config) == pytest.approx(expected_force)
    # Evaluate the returned absolute pressure against (5.3) independently.
    expected_reference_force = (
        c_c**2
        * 0.47
        * impact.area_eff_m2
        * 101300
        * 1.4
        / (1.4 - 1)
        * ((result.absolute_pa / 101300) ** ((1.4 - 1) / 1.4) - 1)
        * (0.0007 / (0.0007 + 2 * 0.025 * math.tan(math.radians(20) / 2))) ** 2
    )
    assert expected_reference_force == pytest.approx(expected_force, rel=1e-12)
    assert result.absolute_pa - result.gauge_pa == pytest.approx(config.ambient_pa)
    if c_c == 1 and pulse_ms == 100:
        # Regression values captured from the previous implementation with c_c = 1.
        assert result.force_n == pytest.approx(0.25283376003573044, rel=1e-12)
        assert result.gauge_pa == pytest.approx(310446.80419411196, rel=1e-12)
        assert result.absolute_pa == pytest.approx(411746.80419411196, rel=1e-12)
    if pulse_ms == 10:
        assert result.gauge_pa > 80000
        assert result.warnings
    twice_area = replace(impact, area_eff_m2=impact.area_eff_m2 * 2)
    assert (
        AnalyticalPressureModel().predict(body, mechanics, twice_area, pulse_ms, config).gauge_pa
        < result.gauge_pa
    )


def test_candidates_ignore_hardware_activations_and_use_individual_pulses(tmp_path):
    analysis, ctx, _ = analyzed_body(tmp_path)
    params = parameters()
    for array in params["arrays"]:
        array["enabled"] = False
        array["nozzles_enabled"] = [False] * 6
    params["arrays"][3]["pulse_duration_ms"] = 100
    config = configured(uphill_deg=0, cross_slope_deg=0)
    result = AutotunePipeline().prepare(analysis, ctx, params, config)
    assert not result.missing
    assert [(c.mount.array_index, c.mount.nozzle_index) for c in result.candidates] == [
        (2, 1),
        (4, 1),
    ]
    assert all(c.pressure is not None for c in result.candidates)
    assert result.candidates[1].pressure.gauge_pa < result.candidates[0].pressure.gauge_pa
    assert result.ml.status == "not_implemented"
    assert not any(a["enabled"] for a in params["arrays"])


def test_missing_mount_and_parameter_validation(tmp_path):
    analysis, ctx, _ = analyzed_body(tmp_path)
    missing_mounts = replace(
        ModelConfiguration(),
        mounts=tuple(replace(m, row_center_m=None) for m in ModelConfiguration().mounts),
    )
    result = AnalyticalModel().evaluate(analysis, ctx, parameters(), missing_mounts)
    assert all(c.status == "blocked" and "Montageposition" in c.message for c in result)
    for values in (
        {"kappa": 1},
        {"pitch_m": 0.0001},
        {"diameter_m": float("nan")},
        {"spread_angle_deg": 180},
        {"margin_m": -1},
        {"opening_count": 0},
    ):
        with pytest.raises(ValueError):
            ModelConfiguration(**values).validate()


def test_tilted_energy_barrier_uses_actual_gravity(tmp_path):
    _, _, body = analyzed_body(tmp_path)
    config = configured()
    mechanics = tipping_mechanics(body, Turn("y", 90), NozzleMount(2, 1, "y", "z", 0.015), config)
    alpha, beta = math.radians(2.2), math.radians(45)
    a = -0.01 * math.sin(alpha) + 0.02 * math.cos(alpha) * math.cos(beta)
    b = 0.02 * math.sin(alpha) + 0.01 * math.cos(alpha) * math.cos(beta)
    assert mechanics.delta_h_m == pytest.approx(math.hypot(a, b) - a)
    assert mechanics.tipping_angle_deg == pytest.approx(math.degrees(math.atan2(b, a)))


def test_rotated_inertia_and_center_are_consistent(tmp_path):
    analysis, _, _ = analyzed_body(tmp_path)
    body = orient_body(analysis, {"source_quaternion_xyzw": [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]})
    assert body.center == pytest.approx([0, 0.02, 0.015])
    original = np.diag(analysis.material.inertia_kg_m2)
    np.testing.assert_allclose(body.inertia, np.diag(original[[0, 2, 1]]), atol=1e-19)


def test_unsymmetric_prism_uses_mass_center_not_bounding_box(tmp_path):
    length, width, height = 20, 30, 40
    vertices = [
        [0, 0, 0],
        [length, 0, 0],
        [0, 0, height],
        [0, width, 0],
        [length, width, 0],
        [0, width, height],
    ]
    faces = [[0, 3, 4], [0, 4, 1], [0, 1, 2], [3, 5, 4], [0, 2, 5], [0, 5, 3], [1, 4, 5], [1, 5, 2]]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    path = tmp_path / "wedge.stl"
    path.write_bytes(trimesh.exchange.stl.export_stl(mesh))
    analysis = analyze_stl(path, density=2700)
    ctx = pose(sha=analysis.sha256)
    body = orient_body(analysis, ctx)
    assert body.center == pytest.approx([0.02 / 3, 0.015, 0.04 / 3])
    config = configured(uphill_deg=0, cross_slope_deg=0, spread_angle_deg=0)
    mount = NozzleMount(2, 1, "y", "z", 0.015)
    mechanics = tipping_mechanics(body, Turn("y", 90), mount, config)
    a, b = 2 * 0.02 / 3, 0.04 / 3
    assert mechanics.delta_h_m == pytest.approx(math.hypot(a, b) - b)
    expected = body.mass_kg * ((0.02**2 + 0.04**2) / 18 + a * a + b * b)
    assert mechanics.inertia_axis_kg_m2 == pytest.approx(expected)
    impact = AutomaticOffsetEstimator().estimate(body, Turn("y", 90), mount, mechanics, config)
    assert impact.center_offsets_m[0] != impact.com_offsets_m[0]


@pytest.mark.parametrize("with_command", [False, True])
def test_dl2i_observed_pose_recovers_longitudinal_tipping_edge(with_command):
    # Original Dl2i geometry and observed poses from StableComponentRoadmaps.
    path = Path(__file__).parent / "fixtures" / "workpieces" / "Dl2i.stl"
    analysis = analyze_stl(path, density=1150)
    angle = -119.97518992347548
    context = {
        "part_name": "Dl2i",
        "source_pose_id": 0,
        "target_pose_id": 2,
        "source_quaternion_xyzw": [
            -0.18266748391818077,
            0.6831261784695812,
            -0.18263793985825674,
            0.6830919392972509,
        ],
        "target_quaternion_xyzw": [
            0.6828675870320825,
            0.18361846768479345,
            -0.6828852703863657,
            -0.18342252968327002,
        ],
        "actuation": "floor_main_neg_x",
        "signed_angle_deg": angle,
    }
    if with_command:
        context["commands"] = [{"axis": "x", "signed_angle_deg": angle}]

    mounts = tuple(
        replace(mount, row_center_m=0.01244) if mount.rotation_axis == "x" else mount
        for mount in ModelConfiguration().mounts
    )
    config = ModelConfiguration(distance_m=0.025, mounts=mounts)
    result = AutotunePipeline().prepare(analysis, context, parameters(), config)
    assert not result.missing
    candidate = next(c for c in result.candidates if c.key == (2, 4))
    assert candidate.status == "ready", candidate.message
    assert math.dist(*candidate.mechanics.edge_m) == pytest.approx(0.08)
    assert candidate.mechanics.tipping_angle_deg == pytest.approx(104.95, abs=0.01)
    assert candidate.impact.active_nozzles == (4, 5, 6)
    assert candidate.impact.offset_m == pytest.approx(0.05928, abs=1e-5)
    assert candidate.pressure.gauge_pa == pytest.approx(44378, abs=10)


def test_full_mesh_and_pressure_limits(tmp_path):
    mesh = trimesh.creation.box(extents=[20, 30, 40])
    for _ in range(4):
        mesh = mesh.subdivide()
    path = tmp_path / "dense.stl"
    path.write_bytes(trimesh.exchange.stl.export_stl(mesh))
    analysis = analyze_stl(path, density=2700)
    assert len(analysis.faces) == 3072
    assert len(analysis.preview_triangles) <= 1500
    assert not analysis.vertices_m.flags.writeable
    assert not analysis.faces.flags.writeable
    body = orient_body(analysis, pose())
    config = configured(uphill_deg=0, cross_slope_deg=0)
    mount = NozzleMount(2, 1, "y", "z", 0.015)
    mechanics = tipping_mechanics(body, Turn("y", 90), mount, config)
    impact = AutomaticOffsetEstimator().estimate(body, Turn("y", 90), mount, mechanics, config)
    pressure = AnalyticalPressureModel().predict(body, mechanics, impact, 1, config)
    assert pressure.gauge_pa > 600000
    assert len(pressure.warnings) == 2  # Reference/flow checks remain analytical.
    scaled = scale_pressure(pressure.gauge_pa, config.pressure_scale_a, config.pressure_scale_b_pa)
    assert "SPS-Druckgrenzen" in scaled.warnings[0]
    expected_critical = config.ambient_pa * ((1.2) ** 3.5 - 1)
    assert pressure.critical_gauge_pa == pytest.approx(expected_critical)
    with pytest.raises(ValueError, match="positiv"):
        drag_force(10000, 0, config)
