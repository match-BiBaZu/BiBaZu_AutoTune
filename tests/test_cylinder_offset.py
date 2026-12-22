from dataclasses import replace

import pytest
import trimesh
from test_engine import parameters
from test_gui import offline_window as offline_window
from test_model_gui import select_manual

from bibazu_autotune.analytical_model import (
    AnalyticalModel,
    AutomaticOffsetEstimator,
    ModelConfiguration,
    TippingMechanics,
    orient_body,
)
from bibazu_autotune.autotune import AutotunePipeline
from bibazu_autotune.candidate_transfer import candidate_parameters
from bibazu_autotune.geometry import analyze_stl
from bibazu_autotune.orientation_animation import rotate
from bibazu_autotune.trial_context import manual_context
from bibazu_autotune.workpiece import WorkpieceSelection


@pytest.fixture
def cylinder(tmp_path):
    path = tmp_path / "cylinder.stl"
    trimesh.creation.cylinder(radius=10, height=80, sections=256).export(path)
    return analyze_stl(path, density=1200)


def context_for(analysis, axis, angle, *, source=None):
    if source is None:
        source = [0, 0, 0, 1]
    return manual_context(
        analysis.path.stem,
        analysis.sha256,
        source,
        rotate(source, axis, angle),
        rotation_axis=axis,
        signed_angle_deg=angle,
    )


@pytest.mark.parametrize("angle", [-90, 90])
def test_standing_cylinder_uses_diameter_for_either_direction(cylinder, angle):
    config = ModelConfiguration()
    context = context_for(cylinder, "y", angle)
    result = AutotunePipeline().prepare(cylinder, context, parameters(), config)

    clearance = config.jet_radius_m + config.margin_m
    front = clearance + config.offset_inset_fraction * (0.020 - 2 * clearance)
    expected = 0.020 - front if angle > 0 else front
    assert result.offset.value == pytest.approx({(2, 1): expected * 1000, (4, 1): expected * 1000})
    for candidate in result.candidates:
        assert candidate.impact.offset_length_m == pytest.approx(0.020)
        assert candidate.impact.active_nozzles == (1,)
        assert candidate.impact.opening_distances_m == ()
        assert candidate.impact.lever_arm_m == pytest.approx(0.020 - front)
        assert candidate.mechanics.edge_m is None
        assert candidate.mechanics.pivot_m[0] == pytest.approx(0.010 if angle > 0 else -0.010)
        assert candidate.pressure.gauge_pa > 0


def test_standing_offset_is_stable_when_a_facet_aligns_with_the_pivot(cylinder):
    config = ModelConfiguration()
    source = rotate([0, 0, 0, 1], "z", 180 / 256)
    context = context_for(cylinder, "y", 90, source=source)
    result = AnalyticalModel().evaluate(cylinder, context, parameters(), config)
    original = AnalyticalModel().evaluate(
        cylinder, context_for(cylinder, "y", 90), parameters(), config
    )[0]
    expected = 0.020 - config.jet_radius_m - config.margin_m
    expected -= config.offset_inset_fraction * (0.020 - 2 * (config.jet_radius_m + config.margin_m))
    assert result[0].impact.offset_m == pytest.approx(expected, abs=0.00001)
    assert result[0].mechanics.edge_m is None
    assert result[0].pressure.gauge_pa == pytest.approx(original.pressure.gauge_pa, rel=0.01)


def test_longitudinal_cylinder_uses_same_row_centering_as_matching_box(cylinder, tmp_path):
    source = rotate([0, 0, 0, 1], "y", 90)
    context = context_for(cylinder, "x", 90, source=source)
    mounts = tuple(
        replace(mount, row_center_m=0.01244) if mount.rotation_axis == "x" else mount
        for mount in ModelConfiguration().mounts
    )
    config = ModelConfiguration(mounts=mounts)
    result = AnalyticalModel().evaluate(cylinder, context, parameters(), config)[0]
    assert result.impact is not None, result.message
    assert result.pressure is None
    assert "Längsachse" in result.message

    path = tmp_path / "box.stl"
    trimesh.creation.box(extents=[80, 20, 20]).export(path)
    analysis = analyze_stl(path, density=1200)
    body = orient_body(analysis, context_for(analysis, "x", 90))
    # The X offset rule uses full hits. Supply a pivot on the side of the box
    # that yields a positive lever so the existing estimator can select a result.
    pivot = (0, 0, 0.020)
    mechanics = TippingMechanics(pivot, (pivot, (0.080, 0, 0.020)), 1, 1, 1)
    expected = AutomaticOffsetEstimator().estimate(
        body, result.turn, result.mount, mechanics, config
    )
    assert result.impact.offset_m == pytest.approx(expected.offset_m)
    assert result.impact.active_nozzles == expected.active_nozzles
    assert result.impact.full_weights == expected.full_weights


@pytest.mark.parametrize("angle,offset_mm,tip_deg", [(-90, 12.6465, 72.85), (90, 67.3535, 79.07)])
def test_longitudinal_cylinder_tips_over_end(cylinder, angle, offset_mm, tip_deg):
    source = rotate([0, 0, 0, 1], "y", 90)
    context = context_for(cylinder, "y", angle, source=source)
    config = ModelConfiguration(distance_m=0.025)
    values = parameters()
    values["arrays"][1]["pulse_duration_ms"] = 500
    model = AnalyticalModel()
    result = model.evaluate(cylinder, context, values, config)[0]
    assert result.impact.offset_m * 1000 == pytest.approx(offset_mm, abs=0.0001)
    assert result.mechanics.edge_m is None
    assert result.mechanics.tipping_angle_deg == pytest.approx(tip_deg, abs=0.01)
    assert result.pressure.gauge_pa > 0
    assert candidate_parameters(values, result)["arrays"][1]["offset_mm"] == pytest.approx(
        round(offset_mm, 1)
    )
    ml_setup = model.evaluate(cylinder, context, values, config, setup_only=True)[0]
    assert ml_setup.status == "ready" and ml_setup.mechanics == result.mechanics


@pytest.mark.parametrize("angle", [-90, 90])
@pytest.mark.parametrize("axis,reorient", [("x", "y"), ("y", "x"), ("z", None)])
def test_axial_rotation_blocks_pressure_transfer_and_ml(cylinder, axis, reorient, angle):
    source = rotate([0, 0, 0, 1], reorient, 90) if reorient else None
    context = context_for(cylinder, axis, angle, source=source)
    model = AnalyticalModel()
    config = ModelConfiguration()
    values = parameters()
    for setup_only in (False, True):
        results = model.evaluate(cylinder, context, values, config, setup_only=setup_only)
        assert results
        for result in results:
            assert result.status == "blocked" and "Längsachse" in result.message
            assert result.mechanics is None and result.pressure is None
            with pytest.raises(ValueError, match="übernehmbares Ergebnis"):
                candidate_parameters(values, result)


def test_offset_at_true_stl_contour_reports_if_no_opening_fits(cylinder):
    config = ModelConfiguration(offset_inset_fraction=0)
    context = context_for(cylinder, "y", -90)
    result = AnalyticalModel().evaluate(cylinder, context, parameters(), config)[0]
    assert result.impact.offset_m == pytest.approx(config.jet_radius_m + config.margin_m)
    assert result.impact.active_nozzles == ()
    assert "Keine Düse mit Volltreffer" in result.message
    assert result.pressure is None


def test_contact_point_and_pressure_are_visible_in_gui(offline_window, cylinder):
    window, services, errors, wait = offline_window
    window.autotune_settings.density.setText("1200")
    window.autotune_settings.model_panel.fields["distance_m"][0].setValue(25.0)
    select_manual(window, cylinder)
    window.editor.speed.setValue(100)
    window.editor.rows[1]["pulse_duration_ms"].setValue(500)
    window.calculate_autotune()
    wait(lambda: window.autotune_settings.model_result is not None)
    table = window.autotune_results.table
    assert float(table.item(0, 4).text()) == pytest.approx(13.3535)
    assert float(table.item(0, 5).text()) > 0
    details = window.autotune_results.details.toPlainText()
    assert "Projizierte Bauteillänge in X [mm]: 20" in details
    assert "Kontaktpunkt [mm]" in details and "Kippachse Y" in details
    assert "Wirksamer Hebelarm zur Kippachse" in details
    assert window.import_button.isEnabled() and not services.calls and not errors


def test_cylinder_distance_factor_is_saved_and_hits_are_visible(offline_window, cylinder):
    window, services, errors, wait = offline_window
    panel = window.autotune_settings.model_panel
    panel.density.setText("1200")
    field, _ = panel.fields["cylinder_distance_loss_factor"]
    assert field.value() == 1
    assert field.minimum() == 0
    field.stepUp()
    assert field.value() == 1.1
    panel.save_parameters_button.click()
    assert panel.defaults_store.load().configuration.cylinder_distance_loss_factor == 1.1

    panel.fields["distance_m"][0].setValue(17.4)
    source = rotate([0, 0, 0, 1], "y", 90)
    context = context_for(cylinder, "y", 90, source=source)
    window.accept_selection(WorkpieceSelection(context, cylinder.path, cylinder.unit, cylinder))
    window.editor.speed.setValue(100)
    window.editor.rows[1]["pulse_duration_ms"].setValue(500)
    window.calculate_autotune()
    wait(lambda: window.autotune_settings.model_result is not None)
    details = window.autotune_results.details.toPlainText()
    assert "Abstandsgewichtung anhand der STL-Oberfläche in Schritten von 0,05" in details
    assert "Düsenabstand [mm]" in details and "geometrisches Gewicht" in details
    assert not services.calls and not errors
