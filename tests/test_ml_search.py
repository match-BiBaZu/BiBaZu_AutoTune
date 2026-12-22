"""Ranking, bounds and dialog integration of read-only GP recommendations."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest
from test_analytical_model import pose
from test_engine import parameters
from test_gui import offline_window as offline_window
from test_model_gui import prepare
from test_nozzle_groups import box_analysis

from bibazu_autotune.analytical_model import AnalyticalPressureModel, ModelConfiguration
from bibazu_autotune.ml.artifacts import (
    FLIP_CLASSES,
    FOUR_LAYER_MLP_MODEL_KIND,
    GP_MODEL_KIND,
    ORDINAL_GP_MODEL_KIND,
    ORDINAL_MLP_MODEL_KIND,
)
from bibazu_autotune.ml.features import FEATURES, context_for_candidate, context_from_snapshot
from bibazu_autotune.ml.grid_heatmap import heatmap_color
from bibazu_autotune.ml.model_catalog import ModelPicker
from bibazu_autotune.ml.offset_coverage import OFFSET_TRAINING_SETUPS
from bibazu_autotune.ml.recommendation import RecommendationDialog
from bibazu_autotune.ml.search import GridRange, grid_axes, score_grid
from bibazu_autotune.pressure_reference_view import REFERENCE_COLOR, reference_path


def test_grid_prefers_lower_setpoints_and_checks_bounds():
    pytest.importorskip("threadpoolctl")

    class Context:
        def analytical_gauge(self, duration):
            return 1500 + duration

        def row(self, pressure, duration, reference):
            return pressure, duration, reference, *([1.0] * (len(FEATURES) - 3))

    context = Context()
    model = SimpleNamespace(
        classes=FLIP_CLASSES,
        feature_bounds=np.array(
            [(500, 1000), (100, 500), (0, 6000), *([(1, 1)] * (len(FEATURES) - 3))]
        ),
        probabilities=lambda features: np.tile([0.1, 0.8, 0.1], (len(features), 1)),
    )
    grid = score_grid(model, context, GridRange(800, 1200, 400), GridRange(100, 110, 10))
    assert [(p.pressure_mbar, p.pulse_duration_ms) for p in grid] == [
        (800, 100),
        (800, 110),
        (1200, 100),
        (1200, 110),
    ]
    assert grid[0].outside_features == ()
    assert grid[-1].outside_features == ("pressure_mbar",)
    with pytest.raises(ValueError, match="10000"):
        grid_axes(GridRange(0, 6000, 1), GridRange(1, 500, 1))
    with pytest.raises(ValueError, match="6000"):
        grid_axes(GridRange(0, 6001, 1), GridRange(1, 1, 1))


def score_probability_grid(flip_by_pair, pressure, duration):
    pytest.importorskip("threadpoolctl")
    context = SimpleNamespace(
        analytical_gauge=lambda duration: 1500 + duration,
        row=lambda p, t, reference: (p, t, reference, *([1.0] * (len(FEATURES) - 3))),
    )

    def probabilities(features):
        flip = np.array([flip_by_pair[p, t] for p, t in features[:, :2]])
        return np.column_stack((1 - flip, flip))

    model = SimpleNamespace(
        classes=("not_flipped", "flipped"),
        feature_bounds=np.tile([0, 6000], (len(FEATURES), 1)),
        probabilities=probabilities,
    )
    return score_grid(model, context, pressure, duration)


def test_neighbor_mean_can_outweigh_higher_nominal_probability():
    pressure = GridRange(1000, 1500, 100)
    nominal_probabilities = [0.50, 0.95, 0.50, 0.85, 0.93, 0.85]
    flip_by_pair = {
        (p, 50): flip
        for p, flip in zip(pressure.values("pressure_mbar"), nominal_probabilities, strict=True)
    }
    ranked = score_probability_grid(flip_by_pair, pressure, GridRange(50, 50, 1))
    isolated_peak = next(point for point in ranked if point.pressure_mbar == 1100)

    assert ranked[0].pressure_mbar == 1400
    assert ranked[0].flip_probability == 0.93
    assert ranked[0].selection_score == pytest.approx(0.9216847027)
    assert isolated_peak.flip_probability == 0.95
    assert isolated_peak.selection_score == pytest.approx(0.9121847027)


def test_grid_score_uses_only_existing_neighbors_including_diagonals():
    flip_by_pair = {
        (1000, 40): 0.11,
        (1100, 40): 0.24,
        (1200, 40): 0.31,
        (1000, 50): 0.42,
        (1100, 50): 0.59,
        (1200, 50): 0.63,
        (1000, 60): 0.71,
        (1100, 60): 0.86,
        (1200, 60): 0.97,
    }
    ranked = score_probability_grid(flip_by_pair, GridRange(1000, 1200, 100), GridRange(40, 60, 10))
    scores = {
        (point.pressure_mbar, point.pulse_duration_ms): point.selection_score for point in ranked
    }

    expected_neighbor_means = {
        (1000, 40): (0.24 + 0.42 + 0.59) / 3,
        (1100, 40): (0.11 + 0.31 + 0.42 + 0.59 + 0.63) / 5,
        (1100, 50): (0.11 + 0.24 + 0.31 + 0.42 + 0.63 + 0.71 + 0.86 + 0.97) / 8,
    }
    for (p, t), mean in expected_neighbor_means.items():
        expected = 0.90 * flip_by_pair[p, t] + 0.08 * mean + 0.01 * (1 - p / 6000)
        expected += 0.01 * (1 - (t - 1) / 499)
        assert scores[p, t] == pytest.approx(expected)


def test_single_cell_uses_its_own_probability_for_the_neighbor_mean():
    ranked = score_probability_grid({(0, 1): 0.6}, GridRange(0, 0, 1), GridRange(1, 1, 1))
    assert ranked[0].selection_score == pytest.approx(0.98 * 0.6 + 0.02)


def test_grid_breaks_equal_scores_by_pressure_then_duration(monkeypatch):
    monkeypatch.setattr(
        "bibazu_autotune.ml.search._selection_scores",
        lambda pressures, durations, _: [0.5] * (len(pressures) * len(durations)),
    )
    flip_by_pair = {(p, t): 0.5 for p in (1000, 1100) for t in (40, 50)}
    ranked = score_probability_grid(flip_by_pair, GridRange(1000, 1100, 100), GridRange(40, 50, 10))
    assert [(point.pressure_mbar, point.pulse_duration_ms) for point in ranked] == [
        (1000, 40),
        (1000, 50),
        (1100, 40),
        (1100, 50),
    ]


def test_actual_autotune_candidate_and_archived_snapshot_share_features(
    offline_window,
    tmp_path,
    monkeypatch,
):
    window, services, errors, wait = offline_window
    settings, model_panel = prepare(window, wait, tmp_path)
    window.editor.speed.setValue(30)
    window.calculate_button.click()
    wait(lambda: settings.model_result is not None)
    candidate = window.autotune_results.selected_candidate()
    assert window.ml_button.isEnabled()
    parameters = window.editor.parameters()
    config = model_panel.configuration()
    live = context_for_candidate(settings.analysis, candidate, config, parameters)
    recorded = window.editor.parameters()
    recorded["arrays"][candidate.mount.array_index - 1]["offset_mm"] = live.offset_mm
    archived = context_from_snapshot(
        {
            "material": asdict(settings.analysis.material),
            "candidate": asdict(candidate),
            "configuration": asdict(config),
        },
        recorded,
        candidate.mount.array_index,
    )
    assert live.row(2000, 70, live.analytical_gauge(70)) == archived.row(
        2000,
        70,
        archived.analytical_gauge(70),
    )

    monkeypatch.setattr("bibazu_autotune.ml.recommendation.model_directory", lambda: tmp_path)
    window.ml_button.click()
    (dialog,) = window.ml_dialogs
    wait(lambda: dialog.worker is None)
    assert dialog.context.offset_mm == live.offset_mm
    assert dialog.belt_speed.value() == live.conveyor_speed_mm_per_sec
    pressure = [widget.value() for widget in dialog.pressure]
    duration = [widget.value() for widget in dialog.duration]
    assert "kein trainiertes Modell" in dialog.status.text()
    assert pressure == [1000, 6000, 100]
    assert duration == [20, 100, 10]
    pressures, durations = grid_axes(GridRange(*pressure), GridRange(*duration))
    assert len(pressures) * len(durations) == 459
    assert window.editor.parameters() == parameters
    assert not services.calls and not errors


def test_ml_recommendation_from_poses_without_calculation_or_plc(
    offline_window, tmp_path, monkeypatch
):
    pytest.importorskip("threadpoolctl")
    window, services, errors, wait = offline_window
    assert not window.ml_button.isEnabled()
    settings, _ = prepare(window, wait, tmp_path)
    before = window.editor.parameters()
    assert before["conveyor_speed_mm_per_sec"] == 0
    assert window.ml_button.isEnabled()
    assert not window.import_button.isEnabled()

    reference_durations, speeds = [], []
    predict = AnalyticalPressureModel.predict

    def track_reference(self, body, mechanics, impact, pulse_ms, config):
        reference_durations.append(pulse_ms)
        return predict(self, body, mechanics, impact, pulse_ms, config)

    def probabilities(features):
        speeds.extend(features[:, -2])
        return np.tile([0.25, 0.75], (len(features), 1))

    model = SimpleNamespace(
        classes=("not_flipped", "flipped"),
        feature_bounds=np.tile([0, 1e9], (len(FEATURES), 1)),
        probabilities=probabilities,
        metadata={"part_groups": [], "validation": {"status": "validated"}},
    )
    write_model(tmp_path / "model", GP_MODEL_KIND)
    monkeypatch.setattr(AnalyticalPressureModel, "predict", track_reference)
    monkeypatch.setattr("bibazu_autotune.ml.recommendation.model_directory", lambda: tmp_path)
    monkeypatch.setattr("bibazu_autotune.ml.recommendation.load_model", lambda _: model)

    window.ml_button.click()
    (dialog,) = window.ml_dialogs
    wait(lambda: dialog.worker is None)
    assert dialog.setup_picker.count() > 0
    assert not reference_durations
    assert not dialog.search.isEnabled()
    assert "Geplante Bandgeschwindigkeit" in dialog.status.text()
    dialog.belt_speed.setValue(35)
    dialog.pressure[1].setValue(dialog.pressure[0].value())
    dialog.duration[1].setValue(dialog.duration[0].value())
    dialog.search.click()
    wait(lambda: dialog.worker is None)
    assert dialog.grid.rowCount() == 1
    assert "Vorschlag" in dialog.status.text()
    dialog.belt_speed.setValue(40)
    assert dialog.grid.rowCount() == 0
    assert speeds == [35]
    assert reference_durations == [20]
    assert settings.model_result is None
    assert window.state == "disconnected"
    assert window.editor.parameters() == before
    assert not services.calls and not errors


def test_ml_recommendation_windows_keep_models_and_results_independent(
    offline_window, tmp_path, monkeypatch
):
    pytest.importorskip("threadpoolctl")
    window, services, errors, wait = offline_window
    prepare(window, wait, tmp_path)
    standard, ordinal = tmp_path / "standard", tmp_path / "ordinal"
    write_model(standard, GP_MODEL_KIND, name="Standard")
    write_model(ordinal, ORDINAL_GP_MODEL_KIND, name="Ordinal")
    monkeypatch.setattr("bibazu_autotune.ml.recommendation.model_directory", lambda: tmp_path)

    def load_model(path):
        flip = {standard: 0.75, ordinal: 0.25}[path]
        return SimpleNamespace(
            classes=("not_flipped", "flipped"),
            feature_bounds=np.tile([0, 1e9], (len(FEATURES), 1)),
            probabilities=lambda features: np.tile([1 - flip, flip], (len(features), 1)),
            metadata={"part_groups": [], "validation": {"status": "validated"}},
        )

    monkeypatch.setattr("bibazu_autotune.ml.recommendation.load_model", load_model)
    window.ml_button.click()
    window.ml_button.click()
    first, second = window.ml_dialogs
    assert all(dialog.isVisible() and not dialog.isModal() for dialog in (first, second))
    wait(lambda: first.worker is None and second.worker is None)
    first.select_model(next(entry for entry in first.catalog if entry.path == standard))
    second.select_model(next(entry for entry in second.catalog if entry.path == ordinal))
    assert "Standard" in first.windowTitle() and "Ordinal" in second.windowTitle()
    for dialog in (first, second):
        dialog.belt_speed.setValue(35)
        dialog.pressure[1].setValue(dialog.pressure[0].value())
        dialog.duration[1].setValue(dialog.duration[0].value())
        dialog.search.click()
    wait(lambda: first.worker is None and second.worker is None)
    assert first.grid.rows[0].flip_probability == 0.75
    assert second.grid.rows[0].flip_probability == 0.25

    second.belt_speed.setValue(40)
    assert second.grid.rowCount() == 0
    assert first.grid.rowCount() == 1 and first.belt_speed.value() == 35
    second.close()
    assert window.ml_dialogs == [first]
    assert first.isVisible() and first.grid.rowCount() == 1

    window.editor.speed.setValue(45)
    assert first.grid.rowCount() == 0
    assert "Aufbau geändert" in first.status.text()
    assert not services.calls and not errors


def test_main_window_waits_for_ml_setup_when_closing(offline_window, tmp_path, monkeypatch):
    window, services, errors, wait = offline_window
    prepare(window, wait, tmp_path)
    monkeypatch.setattr("bibazu_autotune.ml.recommendation.model_directory", lambda: tmp_path)
    window.ml_button.click()
    (dialog,) = window.ml_dialogs
    assert dialog.worker is not None
    assert not window.close()
    assert not window.ml_button.isEnabled()
    wait(lambda: not window.isVisible())
    assert not window.ml_dialogs
    assert not services.calls and not errors


def test_recommendation_recalculates_offset_settings_and_checks_model_coverage(
    offline_window, tmp_path, monkeypatch
):
    window, _, _, wait = offline_window
    analysis = box_analysis(tmp_path, length=20)
    config = ModelConfiguration(distance_m=0.0174, margin_m=0)
    model_path = tmp_path / "model"
    write_model(model_path, GP_MODEL_KIND)
    monkeypatch.setattr("bibazu_autotune.ml.recommendation.model_directory", lambda: tmp_path)
    received_offsets = []

    def probabilities(features):
        offset_column = [name for name, _ in FEATURES].index("offset_mm")
        received_offsets.extend(features[:, offset_column])
        return np.tile([0.25, 0.75], (len(features), 1))

    model = SimpleNamespace(
        classes=("not_flipped", "flipped"),
        feature_bounds=np.tile([0, 1e9], (len(FEATURES), 1)),
        probabilities=probabilities,
        metadata={"part_groups": [analysis.sha256], "validation": {"status": "validated"}},
    )
    monkeypatch.setattr("bibazu_autotune.ml.recommendation.load_model", lambda _: model)
    dialog = RecommendationDialog(None, analysis.sha256, "Quader", window)
    dialog.prepare_workpiece(
        analysis, pose("y", -90, sha=analysis.sha256), parameters(), config, (4, 1)
    )
    wait(lambda: dialog.worker is None)
    assert dialog.inset.value() == 10
    assert dialog.margin.value() == 1
    assert dialog.context.offset_mm == 5.6
    assert dialog.offset_warning.isHidden()
    initial_lever = dialog.context.lever_arm_m

    dialog.inset.setValue(0)
    assert not dialog.search.isEnabled()
    wait(lambda: dialog.worker is None)
    assert dialog.context.offset_mm == 4.5
    assert dialog.context.lever_arm_m > initial_lever
    assert "Empfohlen sind 10 %" in dialog.offset_warning.text()
    dialog.pressure[1].setValue(dialog.pressure[0].value())
    dialog.duration[1].setValue(dialog.duration[0].value())
    dialog.search.click()
    wait(lambda: dialog.worker is None)
    assert received_offsets == [4.5]
    assert "Offset 4.5 mm · Einrückung 0 %" in dialog.status.text()

    coverage = dict(dialog.offset_training_setup, part_hash="another-standing-part")
    assert coverage["standing_20x20"]
    metadata_file = model_path / "metadata.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    other_offset = dict(coverage, offset_mm=3.6)
    metadata_file.write_text(
        json.dumps({**metadata, OFFSET_TRAINING_SETUPS: [other_offset]}), encoding="utf-8"
    )
    dialog.refresh_models()
    assert "Empfohlen sind 10 %" in dialog.offset_warning.text()

    metadata_file.write_text(
        json.dumps({**metadata, OFFSET_TRAINING_SETUPS: [coverage]}), encoding="utf-8"
    )
    dialog.refresh_models()
    assert dialog.offset_warning.isHidden()
    assert dialog.grid.rowCount() == 0

    dialog.margin.setValue(0)
    assert not dialog.search.isEnabled()
    wait(lambda: dialog.worker is None)
    assert dialog.context.offset_mm == 3.5
    assert "1 mm Randabstand" in dialog.offset_warning.text()
    dialog.search.click()
    wait(lambda: dialog.worker is None)
    assert received_offsets == [4.5, 3.5]
    assert "Offset 3.5 mm · Einrückung 0 % · Randabstand 0 mm" in dialog.status.text()

    dialog.inset.setValue(10)
    wait(lambda: dialog.worker is None)
    assert dialog.context.offset_mm == 4.8
    assert "1 mm Randabstand" in dialog.offset_warning.text()
    dialog.close()


def write_model(path, kind, created_utc=None, trials=None, *, name="Flipmodell"):
    path.mkdir()
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "name": name,
                "model_kind": kind,
                "created_utc": created_utc,
                "trials": trials,
                "part_groups": ["test-a", "test-b"],
            }
        ),
        encoding="utf-8",
    )


def test_model_picker_filters_sorts_and_preserves_selection_on_reload(
    qt_application, tmp_path, monkeypatch
):
    older = tmp_path / "old"
    newer = tmp_path / "new"
    newest = tmp_path / "ordinal"
    write_model(older, GP_MODEL_KIND, "2025-12-31T14:00:00+00:00", 1000)
    write_model(newer, GP_MODEL_KIND, "2026-01-01T14:00:00+00:00", 90)
    write_model(
        newest,
        ORDINAL_GP_MODEL_KIND,
        "2026-02-01T15:00:00+00:00",
        9,
        name="Flipmodell · Ordinaler Gaußprozess",
    )
    write_model(tmp_path / "legacy", GP_MODEL_KIND)
    write_model(tmp_path / "one-layer", "mlp_classifier", "2026-03-01T15:00:00+00:00", 600)
    write_model(
        tmp_path / "four-layer", FOUR_LAYER_MLP_MODEL_KIND, "2026-03-02T15:00:00+00:00", 600
    )
    write_model(tmp_path / "ordinal-mlp", ORDINAL_MLP_MODEL_KIND, "2026-03-03T15:00:00+00:00", 600)
    write_model(tmp_path / ".training-staging", GP_MODEL_KIND, "2026-12-01T15:00:00+00:00", 1500)
    invalid = tmp_path / "invalid"
    invalid.mkdir()
    (invalid / "metadata.json").write_text("{", encoding="utf-8")
    monkeypatch.setattr("bibazu_autotune.ml.recommendation.model_directory", lambda: tmp_path)
    dialog = RecommendationDialog(None, "test", "Simulierter Aufbau")
    assert dialog.selected_model.path == newest
    assert "9 Versuche" in dialog.model_summary.text()

    def choose_older(picker):
        def column(index):
            return [picker.proxy.index(row, index).data() for row in range(picker.proxy.rowCount())]

        assert column(0)[0] == "Flipmodell"
        assert column(3) == [9, 90, 1000, "—", "—"]
        assert column(4)[:3] == [2, 2, 2]
        assert picker.selected_model().path == newest
        picker.kind.setCurrentIndex(picker.kind.findData("Gaußprozess"))
        assert column(3) == [90, 1000, "—"]
        assert column(4) == [2, 2, 2]
        picker.table.sortByColumn(3, Qt.SortOrder.DescendingOrder)
        assert column(3) == [1000, 90, "—"]
        picker.table.selectRow(0)
        picker.confirm.click()
        return picker.result()

    monkeypatch.setattr(ModelPicker, "exec", choose_older)
    dialog.open_model_picker()
    assert dialog.selected_model.path == older
    assert "1000 Versuche" in dialog.model_summary.text()
    write_model(tmp_path / "fresh", GP_MODEL_KIND, "2026-02-02T15:00:00+00:00", 1200)
    dialog.reload.click()
    assert dialog.selected_model.path == older
    dialog.close()


def test_scored_grid_links_maps_and_table_and_clears_after_input_change(
    qt_application, tmp_path, monkeypatch
):
    pytest.importorskip("threadpoolctl")
    context = SimpleNamespace(
        analytical_gauge=lambda duration: 1500 + duration,
        reference_sps_mbar=lambda gauge: gauge * 2 - 2250,
        row=lambda p, duration, ref: (p, duration, ref, *([1.0] * (len(FEATURES) - 3))),
    )

    def probabilities(features):
        flip = (features[:, 0] - 500) / 1000 + (features[:, 1] - 100) / 100
        return np.column_stack((1 - flip, flip))

    model = SimpleNamespace(
        classes=("not_flipped", "flipped"),
        feature_bounds=np.array(
            [(500, 1000), (100, 500), (0, 6000), *([(1, 1)] * (len(FEATURES) - 3))]
        ),
        probabilities=probabilities,
        metadata={"part_groups": ["test"], "validation": {"status": "validated"}},
    )
    write_model(tmp_path / "model", GP_MODEL_KIND)
    monkeypatch.setattr("bibazu_autotune.ml.recommendation.model_directory", lambda: tmp_path)
    monkeypatch.setattr("bibazu_autotune.ml.recommendation.load_model", lambda _: model)
    dialog = RecommendationDialog(context, "test", "Simulierter Aufbau")
    dialog.pressure[0].setValue(800)
    dialog.pressure[1].setValue(1200)
    dialog.pressure[2].setValue(400)
    dialog.duration[0].setValue(100)
    dialog.duration[1].setValue(110)
    dialog.show()
    try:
        dialog.search.click()
        assert dialog.worker is not None and dialog.worker.wait(5000)
        qt_application.processEvents()
        assert dialog.worker is None
        assert dialog.views.currentIndex() == 0
        assert dialog.grid.rowCount() == 4
        assert dialog.heatmap.points[0].outside_features == ("pressure_mbar",)
        assert "1200 mbar SPS / 110 ms" in dialog.status.text()
        assert dialog.probability.count() == 2
        assert dialog.probability.findData("overflipped") == -1
        chart = dialog.heatmap
        score_map = dialog.score_map
        assert score_map.points == chart.points
        assert score_map.locations == chart.locations
        assert chart.references == score_map.references == [950, 970]
        left, right = [chart.cell_rect(chart.plot_area(), column, 0).center() for column in (0, 1)]
        on_line = left + (right - left) * (150 / 400)
        image = chart.grab().toImage()
        pixel = on_line.toPoint()
        assert any(
            image.pixelColor(pixel.x() + dx, pixel.y() + dy) == REFERENCE_COLOR
            for dx in range(-2, 3)
            for dy in range(-2, 3)
        )
        assert score_map.selected_row == chart.selected_row == 0
        best_score = chart.points[0].selection_score
        score_text = f"{best_score:.4f}"
        score_column = dialog.grid.headers.index("Score")
        assert dialog.grid.index(0, score_column).data() == score_text
        assert f"Score {score_text}" in dialog.status.text()
        assert f"Score {score_text}" in dialog.point_details.text()
        score_color = heatmap_color(best_score).rgb()
        assert score_map.image.pixel(1, 0) == score_color
        flip_color = chart.image.pixelColor(0, 0)
        dialog.probability.setCurrentIndex(dialog.probability.findData("not_flipped"))
        assert chart.image.pixelColor(0, 0) != flip_color
        assert score_map.image.pixel(1, 0) == score_color

        upper_left = chart.cell_rect(chart.plot_area(), 0, 1).center().toPoint()
        QTest.mouseClick(chart, Qt.MouseButton.LeftButton, pos=upper_left)
        assert "800 mbar SPS / 110 ms" in dialog.point_details.text()
        assert dialog.grid.rows[dialog.table.currentIndex().row()].pulse_duration_ms == 110
        QTest.keyClick(chart, Qt.Key.Key_Down)
        assert "800 mbar SPS / 100 ms" in dialog.point_details.text()
        assert "950.00 mbar SPS" in dialog.point_details.text()

        score_tab = score_map.parentWidget()
        assert dialog.views.tabText(dialog.views.indexOf(score_tab)) == "Score-Map"
        dialog.views.setCurrentWidget(score_tab)
        lower_right = score_map.cell_rect(score_map.plot_area(), 1, 0).center().toPoint()
        QTest.mouseClick(score_map, Qt.MouseButton.LeftButton, pos=lower_right)
        assert "1200 mbar SPS / 100 ms" in dialog.point_details.text()
        assert chart.selected_row == score_map.selected_row == dialog.table.currentIndex().row()
        QTest.keyClick(score_map, Qt.Key.Key_Left)
        assert "800 mbar SPS / 100 ms" in dialog.point_details.text()
        assert chart.selected_row == score_map.selected_row == dialog.table.currentIndex().row()

        dialog.views.setCurrentWidget(dialog.table)
        dialog.table.setCurrentIndex(dialog.grid.index(0, 0))
        assert chart.selected_row == score_map.selected_row == 0
        dialog.pressure[0].setValue(900)
        assert chart.image.isNull()
        assert score_map.image.isNull()
        assert chart.references == score_map.references == []
        assert dialog.grid.rowCount() == 0
        assert not dialog.probability.isEnabled()
        assert not dialog.point_details.text()
    finally:
        if dialog.worker is not None:
            dialog.worker.wait(5000)
            qt_application.processEvents()
        dialog.close()


def test_reference_curve_interpolates_and_clips_at_grid_limits():
    # Uneven pressure intervals and transposed axes are used in the review table.
    path = reference_path(
        [1000, 1200, 1800],
        [20, 40, 60],
        [50, 150, 250, 350],
        [800, 1400, None, 2000],
        horizontal=False,
    )
    assert path.elementCount() == 2
    start, end = [path.elementAt(i) for i in range(2)]
    assert QPointF(start.x, start.y) == QPointF(50 + 100 / 3, 20)
    assert end.x == 150
    assert end.y == pytest.approx(40 + 20 / 3)
    assert reference_path([1000], [20], [50], [1000], horizontal=True).elementCount() > 0
    assert reference_path([1000], [20], [50], [1500], horizontal=True).isEmpty()
