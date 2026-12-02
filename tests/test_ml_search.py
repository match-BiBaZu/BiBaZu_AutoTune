"""Ranking, bounds and dialog integration of read-only GP recommendations."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtTest import QTest
from test_gui import offline_window as offline_window
from test_model_gui import prepare

from bibazu_autotune.ml.artifacts import FLIP_CLASSES, GP_MODEL_KIND, ORDINAL_GP_MODEL_KIND
from bibazu_autotune.ml.features import FEATURES, context_for_candidate, context_from_snapshot
from bibazu_autotune.ml.model_catalog import ModelPicker
from bibazu_autotune.ml.recommendation import RecommendationDialog
from bibazu_autotune.ml.search import GridRange, grid_axes, score_grid


def test_grid_tie_breaking_limits_and_out_of_range():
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

    opened = []

    def close_dialog():
        dialog = window.ml_dialog
        opened.append(
            (
                dialog.status.text(),
                [widget.value() for widget in dialog.pressure],
                [widget.value() for widget in dialog.duration],
            )
        )
        window.ml_dialog.reject()

    monkeypatch.setattr("bibazu_autotune.ml.recommendation.model_directory", lambda: tmp_path)
    QTimer.singleShot(0, close_dialog)
    window.ml_button.click()
    status, pressure, duration = opened[0]
    assert "kein trainiertes Modell" in status
    assert pressure == [1000, 6000, 100]
    assert duration == [20, 100, 10]
    pressures, durations = grid_axes(GridRange(*pressure), GridRange(*duration))
    assert len(pressures) * len(durations) == 459
    assert window.editor.parameters() == parameters
    assert not services.calls and not errors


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


def test_scored_grid_links_diagram_and_table_and_clears_after_input_change(
    qt_application, tmp_path, monkeypatch
):
    pytest.importorskip("threadpoolctl")
    context = SimpleNamespace(
        analytical_gauge=lambda duration: 1500 + duration,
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
        flip_color = chart.image.pixelColor(0, 0)
        dialog.probability.setCurrentIndex(dialog.probability.findData("not_flipped"))
        assert chart.image.pixelColor(0, 0) != flip_color

        upper_left = chart.cell_rect(chart.plot_area(), 0, 1).center().toPoint()
        QTest.mouseClick(chart, Qt.MouseButton.LeftButton, pos=upper_left)
        assert "800 mbar SPS / 110 ms" in dialog.point_details.text()
        assert dialog.grid.rows[dialog.table.currentIndex().row()].pulse_duration_ms == 110
        QTest.keyClick(chart, Qt.Key.Key_Down)
        assert "800 mbar SPS / 100 ms" in dialog.point_details.text()

        dialog.views.setCurrentWidget(dialog.table)
        dialog.table.setCurrentIndex(dialog.grid.index(0, 0))
        assert chart.selected_row == 0
        dialog.pressure[0].setValue(900)
        assert chart.image.isNull()
        assert dialog.grid.rowCount() == 0
        assert not dialog.probability.isEnabled()
        assert not dialog.point_details.text()
    finally:
        if dialog.worker is not None:
            dialog.worker.wait(5000)
            qt_application.processEvents()
        dialog.close()
