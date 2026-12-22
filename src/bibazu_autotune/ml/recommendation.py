"""Display model probabilities and rank setpoints for a fixed setup."""

from dataclasses import replace

from PyQt6.QtCore import QAbstractTableModel, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..analytical_model import (
    DEFAULT_OFFSET_INSET_FRACTION,
    AnalyticalModel,
    ModelConfiguration,
    resolve_turn,
)
from ..pressure_reference_view import reference_label, reference_swatch
from ..recipes import LIMITS
from .artifacts import FLIP_CLASSES, load_model, model_directory
from .features import context_for_candidate
from .grid_heatmap import CLASS_LABELS, GridHeatmap, legend_swatch, point_summary
from .model_catalog import ModelPicker, read_catalog
from .offset_coverage import has_offset_training_coverage, is_20x20_support, offset_training_setup
from .search import GridRange, grid_axes, score_grid

PROBABILITY_HEADERS = tuple(f"P({label})" for label in FLIP_CLASSES)
DEFAULT_PRESSURE = GridRange(1000, 6000, 100)
DEFAULT_DURATION = GridRange(20, 100, 10)
DEFAULT_INSET_PERCENT = DEFAULT_OFFSET_INSET_FRACTION * 100
DEFAULT_MARGIN_MM = ModelConfiguration().margin_m * 1000


class GridTable(QAbstractTableModel):
    headers = (
        "Druck [mbar SPS]",
        "Impuls [ms]",
        "Score",
        "Analytisch [mbar]",
        *PROBABILITY_HEADERS,
        "Bereich",
    )

    def __init__(self, parent):
        super().__init__(parent)
        self.rows = ()

    def show_points(self, points):
        self.beginResetModel()
        self.rows = points
        self.endResetModel()

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.rows)

    def columnCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.headers[section]
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        point = self.rows[index.row()]
        if role == Qt.ItemDataRole.ToolTipRole and point.reference_sps_mbar is not None:
            detail = point_summary(point, "\n")
            if point.outside_features:
                detail += "\nAußerhalb der beobachteten Spannen: " + ", ".join(
                    point.outside_features
                )
            return detail
        if point.outside_features:
            if role == Qt.ItemDataRole.ToolTipRole:
                return "Außerhalb der beobachteten Spannen: " + ", ".join(point.outside_features)
            if role == Qt.ItemDataRole.BackgroundRole:
                return QBrush(QColor("#f8d9aa"))
            if role == Qt.ItemDataRole.ForegroundRole:
                return QBrush(QColor("#442600"))
        if role == Qt.ItemDataRole.DisplayRole:
            values = (
                str(point.pressure_mbar),
                str(point.pulse_duration_ms),
                f"{point.selection_score:.4f}",
                f"{point.analytical_mbar:.2f}" if point.analytical_mbar is not None else "—",
                *(
                    f"{point.probabilities[label]:.1%}" if label in point.probabilities else "—"
                    for label in FLIP_CLASSES
                ),
                "Extrapolation" if point.outside_features else "In Merkmalsspannen",
            )
            return values[index.column()]
        return None


class SetupWorker(QThread):
    def __init__(self, analysis, pose, parameters, configuration, parent):
        super().__init__(parent)
        self.analysis = analysis
        self.pose = pose
        self.parameters = parameters
        self.configuration = configuration
        self.options = []
        self.error = ""

    def run(self):
        try:
            candidates = AnalyticalModel().evaluate(
                self.analysis, self.pose, self.parameters, self.configuration, setup_only=True
            )
            failures = []
            for candidate in candidates:
                label = f"Array {candidate.mount.array_index} · {candidate.nozzle_label}"
                try:
                    if candidate.status == "blocked":
                        raise ValueError(candidate.message)
                    context = context_for_candidate(
                        self.analysis,
                        candidate,
                        self.configuration,
                        self.parameters,
                        source_quaternion=self.pose["source_quaternion_xyzw"],
                    )
                except ValueError as exc:
                    failures.append(f"{label} · {exc}")
                    continue
                label += f" · Offset {context.offset_mm:g} mm · Verzögerung {context.delay_ms:g} ms"
                impact = candidate.impact
                training_setup = None
                if impact.offset_strategy == "relative":
                    source = self.pose["source_quaternion_xyzw"]
                    standing = (
                        candidate.turn.axis == "y"
                        and candidate.turn.signed_angle_deg < 0
                        and is_20x20_support(
                            self.analysis.vertices_m,
                            source,
                            candidate.mount.normal_axis,
                            self.configuration.contact_tolerance_m,
                        )
                    )
                    training_setup = offset_training_setup(
                        self.analysis.sha256,
                        source,
                        candidate.turn,
                        candidate.mount,
                        impact.active_nozzles,
                        impact.offset_inset_fraction,
                        offset_mm=context.offset_mm,
                        standing_20x20=standing,
                    )
                self.options.append((candidate.key, label, context, training_setup))
            if not self.options:
                self.error = "Kein geeigneter Aufbau gefunden.\n" + "\n".join(failures)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class SearchWorker(QThread):
    def __init__(self, path, context, pressure, duration, parent):
        super().__init__(parent)
        self.path = path
        self.context = context
        self.pressure = pressure
        self.duration = duration
        self.result = None
        self.error = ""

    def run(self):
        try:
            model = load_model(self.path)
            self.result = (
                model.metadata,
                score_grid(
                    model,
                    self.context,
                    self.pressure,
                    self.duration,
                    include_reference=True,
                ),
            )
        except ImportError:
            self.error = "ML-Abhängigkeiten fehlen. AutoTune mit Setup.ps1 einrichten."
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class RecommendationDialog(QDialog):
    work_finished = pyqtSignal()

    def __init__(self, context, part_hash, setup, parent=None):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1080, 680)
        self.context = context
        self.part_hash = part_hash
        self.worker = None
        self.setup_current = True
        self.setup_picker = self.belt_speed = None
        self.inset = self.margin = self.offset_warning = None
        self.offset_training_setup = None
        self.setup_error = ""
        self.catalog = []
        self.selected_model = None
        layout = QVBoxLayout(self)
        setup_label = QLabel(setup)
        setup_label.setWordWrap(True)
        layout.addWidget(setup_label)
        form = QFormLayout()
        self.form = form
        catalog = QHBoxLayout()
        self.model_summary = QLabel()
        self.model_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.model_summary.setWordWrap(True)
        self.pick_model = QPushButton("Modell auswählen …")
        self.pick_model.clicked.connect(self.open_model_picker)
        self.reload = QPushButton("Modelle aktualisieren")
        self.reload.clicked.connect(self.refresh_models)
        catalog.addWidget(self.model_summary, 1)
        catalog.addWidget(self.pick_model)
        catalog.addWidget(self.reload)
        form.addRow("Modell", catalog)
        self.pressure = self.range_widgets(
            form, "Druck [mbar SPS]", "pressure_mbar", DEFAULT_PRESSURE
        )
        self.duration = self.range_widgets(
            form, "Impulsdauer [ms]", "pulse_duration_ms", DEFAULT_DURATION
        )
        layout.addLayout(form)
        actions = QHBoxLayout()
        self.search = QPushButton("Raster bewerten")
        self.search.clicked.connect(self.start_search)
        close = QPushButton("Schließen")
        close.clicked.connect(self.reject)
        actions.addWidget(self.search)
        actions.addWidget(close)
        layout.addLayout(actions)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.views = QTabWidget()
        self.reference_legends = []
        self.probability = QComboBox()
        self.heatmap = GridHeatmap()
        self.add_map_tab("Diagramm", self.heatmap, self.probability)
        self.score_map = GridHeatmap(show_scores=True)
        self.add_map_tab("Score-Map", self.score_map)
        self.table = QTableView()
        self.grid = GridTable(self.table)
        self.table.setModel(self.grid)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setDefaultSectionSize(135)
        self.table.setColumnWidth(self.grid.headers.index("Score"), 80)
        self.views.addTab(self.table, "Tabelle")
        layout.addWidget(self.views, 1)
        self.point_details = QLabel()
        self.point_details.setTextFormat(Qt.TextFormat.PlainText)
        self.point_details.setWordWrap(True)
        layout.addWidget(self.point_details)
        self.probability.currentIndexChanged.connect(self.update_heatmap_probability)
        self.heatmap.point_selected.connect(self.select_row)
        self.score_map.point_selected.connect(self.select_row)
        self.table.selectionModel().currentRowChanged.connect(self.show_selected_point)
        self.refresh_models()

    def prepare_workpiece(self, analysis, pose, parameters, configuration, preferred_key):
        self.workpiece_inputs = analysis, pose, parameters, configuration
        self.setup_picker = QComboBox()
        self.setup_picker.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.belt_speed = QDoubleSpinBox()
        self.belt_speed.setRange(0, 200)
        self.belt_speed.setDecimals(1)
        self.belt_speed.setSuffix(" mm/s")
        self.belt_speed.setValue(parameters["conveyor_speed_mm_per_sec"])
        self.form.insertRow(0, "Aufbau", self.setup_picker)
        self.form.insertRow(1, "Geplante Bandgeschwindigkeit", self.belt_speed)
        try:
            relative = configuration.offset_strategy == "relative" and (
                resolve_turn(pose, configuration).axis in ("y", "z")
            )
        except ValueError:
            relative = False  # The setup worker reports the pose error.
        if relative:
            self.inset = QDoubleSpinBox()
            self.inset.setRange(0, 50)
            self.inset.setDecimals(1)
            self.inset.setSuffix(" %")
            self.inset.setKeyboardTracking(False)
            self.inset.setValue(DEFAULT_INSET_PERCENT)
            self.margin = QDoubleSpinBox()
            self.margin.setRange(0, 1000)
            self.margin.setDecimals(6)
            self.margin.setSingleStep(0.1)
            self.margin.setSuffix(" mm")
            self.margin.setKeyboardTracking(False)
            self.margin.setValue(DEFAULT_MARGIN_MM)
            self.margin.setToolTip("Zusätzlicher Abstand zwischen Strahlrand und Bauteilkante.")
            self.offset_warning = QLabel()
            self.offset_warning.setWordWrap(True)
            self.offset_warning.hide()
            self.form.insertRow(2, "Einrückung je Seite", self.inset)
            self.form.insertRow(3, "Zusätzlicher Randabstand", self.margin)
            self.form.insertRow(4, self.offset_warning)
            self.inset.valueChanged.connect(self.recalculate_offset)
            self.margin.valueChanged.connect(self.recalculate_offset)
        self.setup_picker.currentIndexChanged.connect(self.select_setup)
        self.belt_speed.valueChanged.connect(self.invalidate)
        self.start_setup(preferred_key)

    def recalculate_offset(self):
        selection = self.setup_picker.currentData()
        self.start_setup(selection[0] if selection is not None else None)

    def start_setup(self, preferred_key):
        analysis, pose, parameters, configuration = self.workpiece_inputs
        if self.inset is not None:
            configuration = replace(
                configuration,
                offset_inset_fraction=self.inset.value() / 100,
                margin_m=self.margin.value() / 1000,
            )
        self.setup_picker.blockSignals(True)
        self.setup_picker.clear()
        self.setup_picker.blockSignals(False)
        self.context = self.offset_training_setup = None
        self.setup_error = ""
        self.worker = SetupWorker(analysis, pose, parameters, configuration, self)
        self.worker.finished.connect(lambda: self.show_setups(preferred_key))
        self.worker.finished.connect(self.work_finished)
        self.invalidate()
        self.status.setText("Ermittle geeignete Arrays, Düsen und Offset …")
        self.worker.start()

    def show_setups(self, preferred_key):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        if self.setup_current:
            self.setup_error = worker.error
            self.setup_picker.blockSignals(True)
            selected = 0
            for index, (key, label, context, training_setup) in enumerate(worker.options):
                self.setup_picker.addItem(label, (key, context, training_setup))
                if key == preferred_key:
                    selected = index
            self.setup_picker.setCurrentIndex(selected if worker.options else -1)
            self.setup_picker.blockSignals(False)
        self.select_setup()

    def select_setup(self, *_):
        selection = self.setup_picker.currentData()
        self.context = selection[1] if selection is not None else None
        self.offset_training_setup = selection[2] if selection is not None else None
        self.invalidate()

    def add_map_tab(self, title, heatmap, probability=None):
        chart = QWidget()
        layout = QVBoxLayout(chart)
        controls = QHBoxLayout()
        if probability is not None:
            controls.addWidget(QLabel("Farbe zeigt"))
            controls.addWidget(probability)
        controls.addStretch()
        for caption, extrapolation in (("Empfehlung", False), ("Extrapolation", True)):
            swatch = QLabel()
            swatch.setPixmap(legend_swatch(extrapolation))
            controls.addWidget(swatch)
            controls.addWidget(QLabel(caption))
        swatch = QLabel()
        swatch.setPixmap(reference_swatch())
        label = QLabel()
        label.setToolTip(
            "Analytischer Überdruck, auf den SPS-Sollwert skaliert. p_SPS = a · p_analytisch + b"
        )
        controls.addWidget(swatch)
        controls.addWidget(label)
        self.reference_legends.append((swatch, label))
        layout.addLayout(controls)
        layout.addWidget(heatmap, 1)
        self.views.addTab(chart, title)

    def range_widgets(self, layout, label, field, initial):
        low, high, _ = LIMITS[field]
        widgets = []
        row = QHBoxLayout()
        for caption, minimum, value in (
            ("Von", low, initial.minimum),
            ("Bis", low, initial.maximum),
            ("Schritt", 1, initial.step),
        ):
            spin = QSpinBox()
            spin.setRange(minimum, high)
            spin.setValue(value)
            spin.valueChanged.connect(self.invalidate)
            row.addWidget(QLabel(caption))
            row.addWidget(spin, 1)
            widgets.append(spin)
        layout.addRow(label, row)
        return widgets

    def refresh_models(self):
        previous = self.selected_model
        try:
            self.catalog = read_catalog(model_directory())
        except OSError as exc:
            self.catalog = []
            self.select_model(None)
            self.status.setText(f"Modellordner nicht lesbar: {exc}")
            return
        for model in self.catalog:
            if previous is not None and model.path == previous.path:
                self.select_model(model)
                return
        default = next((model for model in self.catalog if model.kind), None)
        self.select_model(default or next(iter(self.catalog), None))

    def open_model_picker(self):
        picker = ModelPicker(self.catalog, self.selected_model, self)
        try:
            if picker.exec() == QDialog.DialogCode.Accepted:
                model = picker.selected_model()
                if model is not None and model != self.selected_model:
                    self.select_model(model)
        finally:
            picker.deleteLater()

    def select_model(self, model):
        self.selected_model = model
        model_title = model.summary if model is not None else "Druck und Impulsdauer"
        self.setWindowTitle(f"ML-Empfehlung · {model_title}")
        self.model_summary.setText(model.summary if model is not None else "—")
        self.model_summary.setToolTip(model.tooltip if model is not None else "")
        self.invalidate()

    def invalidate_setup(self):
        self.setup_current = False
        self.invalidate()

    def invalidate(self, *_):
        self.show_points(())
        self.update_controls()
        if self.offset_warning is not None:
            show_warning = (
                self.setup_current
                and self.offset_training_setup is not None
                and self.selected_model is not None
                and (
                    self.inset.value() != DEFAULT_INSET_PERCENT
                    or self.margin.value() != DEFAULT_MARGIN_MM
                )
                and not has_offset_training_coverage(
                    self.offset_training_setup, self.selected_model.offset_training_setups
                )
            )
            self.offset_warning.setText(
                "Für diese Lage und diesen Offset fehlen passende Trainingsdaten. "
                f"Empfohlen sind {DEFAULT_INSET_PERCENT:g} % Einrückung "
                f"und {DEFAULT_MARGIN_MM:g} mm Randabstand."
                if show_warning
                else ""
            )
            self.offset_warning.setVisible(show_warning)
        if not self.setup_current:
            self.status.setText("Aufbau geändert. ML-Empfehlung erneut öffnen.")
        elif self.setup_error:
            self.status.setText(self.setup_error)
        elif self.selected_model is None:
            self.status.setText("Im Modellordner ist noch kein trainiertes Modell verfügbar.")
        elif self.belt_speed is not None and self.belt_speed.value() == 0:
            self.status.setText("Geplante Bandgeschwindigkeit größer als 0 mm/s eingeben.")
        else:
            self.status.setText("")

    def update_controls(self):
        editable = self.worker is None and self.setup_current
        for widget in (self.reload, *self.pressure, *self.duration):
            widget.setEnabled(editable)
        self.pick_model.setEnabled(editable and bool(self.catalog))
        has_speed = self.belt_speed is None or self.belt_speed.value() > 0
        if self.setup_picker is not None:
            self.setup_picker.setEnabled(editable and self.setup_picker.count() > 1)
            self.belt_speed.setEnabled(editable and self.context is not None)
        if self.inset is not None:
            self.inset.setEnabled(editable)
            self.margin.setEnabled(editable)
        self.search.setEnabled(
            editable and self.context is not None and self.selected_model is not None and has_speed
        )

    def start_search(self):
        if not self.search.isEnabled():
            return
        self.invalidate()
        pressure = GridRange(*(widget.value() for widget in self.pressure))
        duration = GridRange(*(widget.value() for widget in self.duration))
        try:
            pressures, durations = grid_axes(pressure, duration)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.status.setText(f"Bewerte {len(pressures) * len(durations)} Parameterpaare …")
        context = self.context
        if self.belt_speed is not None:
            context = replace(context, conveyor_speed_mm_per_sec=self.belt_speed.value())
        self.worker = SearchWorker(self.selected_model.path, context, pressure, duration, self)
        self.worker.finished.connect(self.show_result)
        self.worker.finished.connect(self.work_finished)
        self.update_controls()
        self.worker.start()

    def show_result(self):
        worker, self.worker = self.worker, None
        self.update_controls()
        worker.deleteLater()
        if not self.setup_current:
            return
        if worker.error:
            self.status.setText("Modell oder Suche nicht verfügbar: " + worker.error)
            return
        metadata, rows = worker.result
        self.show_points(rows)
        best = rows[0]
        details = [f"{label}: {value:.1%}" for label, value in best.probabilities.items()]
        missing = [label for label in FLIP_CLASSES if label not in best.probabilities]
        if missing:
            details.append(
                "Wahrscheinlichkeiten nur für beobachtete Klassen · keine Schätzung für "
                + ", ".join(missing)
            )
        if best.outside_features:
            details.append("Extrapolation außerhalb beobachteter Merkmalsspannen")
        if self.part_hash not in metadata["part_groups"]:
            details.append("Bauteil war nicht in den Trainingsdaten")
        if metadata["validation"].get("status") != "validated":
            external = metadata.get("external_validation", {})
            if external.get("status") == "validated":
                details.append(f"Extern geprüft · {len(external.get('by_part', {}))} Bauteile")
            else:
                details.append("An neuen Bauteilen ungeprüft")
        summary = (
            f"Vorschlag {best.pressure_mbar} mbar SPS / {best.pulse_duration_ms} ms"
            f" · Score {best.selection_score:.4f}"
        )
        if self.setup_picker is not None:
            summary += f" · Offset {self.context.offset_mm:g} mm"
        if self.inset is not None:
            summary += (
                f" · Einrückung {self.inset.value():g} % · Randabstand {self.margin.value():g} mm"
            )
        if best.analytical_mbar is not None:
            summary += f" · analytisch {best.analytical_mbar:.2f} mbar Überdruck"
        self.status.setText(summary + "\n" + " · ".join(details))

    def show_points(self, rows):
        self.grid.show_points(rows)
        self.heatmap.set_points(rows)
        self.score_map.set_points(rows)
        for swatch, label in self.reference_legends:
            label.setText(reference_label(self.heatmap.pressures, self.heatmap.references))
            swatch.setVisible(bool(rows))
            label.setVisible(bool(rows))
        self.probability.blockSignals(True)
        self.probability.clear()
        self.probability.setEnabled(bool(rows))
        if rows:
            for label, caption in CLASS_LABELS.items():
                if label in rows[0].probabilities:
                    self.probability.addItem(f"P({caption})", label)
            self.select_row(0)
        else:
            self.point_details.clear()
        self.probability.blockSignals(False)

    def update_heatmap_probability(self, _):
        label = self.probability.currentData()
        if label is not None:
            self.heatmap.update_colors(label)

    def select_row(self, row):
        index = self.grid.index(row, 0)
        self.table.setCurrentIndex(index)
        self.table.scrollTo(index)

    def show_selected_point(self, current, previous):
        row = current.row()
        self.heatmap.set_selected(row)
        self.score_map.set_selected(row)
        self.point_details.setText(
            "Ausgewählt · " + point_summary(self.grid.rows[row]) if current.isValid() else ""
        )

    def done(self, result):
        if self.worker is None:
            super().done(result)

    def closeEvent(self, event):
        if self.worker is not None:
            event.ignore()
        else:
            super().closeEvent(event)
