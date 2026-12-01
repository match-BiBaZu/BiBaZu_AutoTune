"""Display model probabilities for a fixed setup. This dialog only reads inputs."""

from PyQt6.QtCore import QAbstractTableModel, Qt, QThread
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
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

from ..recipes import LIMITS
from .artifacts import (
    FLIP_CLASSES,
    FLIP_MODEL_LABELS,
    MODEL_APPROACH_LABELS,
    load_model,
    model_approach,
    model_directory,
    read_metadata,
)
from .grid_heatmap import CLASS_LABELS, GridHeatmap, legend_swatch, point_summary
from .search import GridRange, grid_axes, score_grid

PROBABILITY_HEADERS = tuple(f"P({label})" for label in FLIP_CLASSES)


class GridTable(QAbstractTableModel):
    headers = (
        "Druck [mbar SPS]",
        "Impuls [ms]",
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
                f"{point.analytical_mbar:.2f}",
                *(
                    f"{point.probabilities[label]:.1%}" if label in point.probabilities else "—"
                    for label in FLIP_CLASSES
                ),
                "Extrapolation" if point.outside_features else "In Merkmalsspannen",
            )
            return values[index.column()]
        return None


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
                ),
            )
        except ImportError:
            self.error = "ML-Abhängigkeiten fehlen. AutoTune mit Setup.ps1 einrichten."
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class RecommendationDialog(QDialog):
    def __init__(self, context, part_hash, setup, pressure, duration, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ML-Empfehlung · Druck und Impulsdauer")
        self.resize(1080, 680)
        self.context = context
        self.part_hash = part_hash
        self.worker = None
        self.setup_current = True
        layout = QVBoxLayout(self)
        setup_label = QLabel(setup)
        setup_label.setWordWrap(True)
        layout.addWidget(setup_label)
        form = QFormLayout()
        catalog = QHBoxLayout()
        self.models = QComboBox()
        self.reload = QPushButton("Modelle aktualisieren")
        self.reload.clicked.connect(self.refresh_models)
        catalog.addWidget(self.models, 1)
        catalog.addWidget(self.reload)
        form.addRow("Modell", catalog)
        self.pressure = self.range_widgets(form, "Druck [mbar SPS]", "pressure_mbar", pressure, 100)
        self.duration = self.range_widgets(
            form, "Impulsdauer [ms]", "pulse_duration_ms", duration, 10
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
        chart = QWidget()
        chart_layout = QVBoxLayout(chart)
        chart_controls = QHBoxLayout()
        chart_controls.addWidget(QLabel("Farbe zeigt"))
        self.probability = QComboBox()
        chart_controls.addWidget(self.probability)
        chart_controls.addStretch()
        for caption, extrapolation in (("Empfehlung", False), ("Extrapolation", True)):
            swatch = QLabel()
            swatch.setPixmap(legend_swatch(extrapolation))
            chart_controls.addWidget(swatch)
            chart_controls.addWidget(QLabel(caption))
        chart_layout.addLayout(chart_controls)
        self.heatmap = GridHeatmap()
        chart_layout.addWidget(self.heatmap, 1)
        self.views.addTab(chart, "Diagramm")
        self.table = QTableView()
        self.grid = GridTable(self.table)
        self.table.setModel(self.grid)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setDefaultSectionSize(135)
        self.views.addTab(self.table, "Tabelle")
        layout.addWidget(self.views, 1)
        self.point_details = QLabel()
        self.point_details.setTextFormat(Qt.TextFormat.PlainText)
        self.point_details.setWordWrap(True)
        layout.addWidget(self.point_details)
        self.probability.currentIndexChanged.connect(self.update_heatmap_probability)
        self.heatmap.point_selected.connect(self.select_row)
        self.table.selectionModel().currentRowChanged.connect(self.show_selected_point)
        self.models.currentIndexChanged.connect(self.invalidate)
        self.refresh_models()

    def range_widgets(self, layout, label, field, initial, step):
        low, high, _ = LIMITS[field]
        widgets = []
        row = QHBoxLayout()
        for caption, minimum, value in (
            ("Von", low, initial),
            ("Bis", low, initial),
            ("Schritt", 1, step),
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
        current = self.models.currentData()
        self.models.blockSignals(True)
        self.models.clear()
        try:
            directory = model_directory()
            if directory.is_dir():
                for path in sorted(directory.iterdir()):
                    if not path.is_dir() or path.name.startswith("."):
                        continue
                    if not (path / "metadata.json").is_file():
                        continue
                    try:
                        meta = read_metadata(path)
                        name = str(meta.get("name", path.name))
                        model_label = FLIP_MODEL_LABELS.get(str(meta.get("model_kind")))
                        approach_label = MODEL_APPROACH_LABELS.get(model_approach(meta))
                        if model_label and not name.endswith(f" · {model_label}"):
                            name = f"{name} · {model_label}"
                        if approach_label:
                            name = f"{name} · {approach_label}"
                        label = f"{name} · {meta.get('created_utc', '')}"
                    except (OSError, ValueError):
                        label = f"{path.name} · Metadaten ungültig"
                    self.models.addItem(label, path)
            if (index := self.models.findData(current)) >= 0:
                self.models.setCurrentIndex(index)
        except OSError as exc:
            self.models.blockSignals(False)
            self.invalidate()
            self.status.setText(f"Modellordner nicht lesbar: {exc}")
            return
        self.models.blockSignals(False)
        self.invalidate()

    def invalidate_setup(self):
        self.setup_current = False
        self.invalidate()

    def invalidate(self, *_):
        self.show_points(())
        self.update_controls()
        if not self.setup_current:
            self.status.setText("Aufbau geändert. ML-Empfehlung erneut öffnen.")
        elif self.models.count() == 0:
            self.status.setText("Im Modellordner ist noch kein trainiertes Modell verfügbar.")
        else:
            self.status.setText("")

    def update_controls(self):
        idle = self.worker is None
        for widget in (self.models, self.reload, *self.pressure, *self.duration):
            widget.setEnabled(idle and self.setup_current)
        self.search.setEnabled(idle and self.setup_current and self.models.count() > 0)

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
        self.worker = SearchWorker(
            self.models.currentData(), self.context, pressure, duration, self
        )
        self.worker.finished.connect(self.show_result)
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
            details.append("An neuen Bauteilen ungeprüft")
        self.status.setText(
            f"Vorschlag {best.pressure_mbar} mbar SPS / {best.pulse_duration_ms} ms "
            f"· analytisch {best.analytical_mbar:.2f} mbar Überdruck\n" + " · ".join(details)
        )

    def show_points(self, rows):
        self.grid.show_points(rows)
        self.heatmap.set_points(rows)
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
            self.heatmap.set_probability(label)

    def select_row(self, row):
        index = self.grid.index(row, 0)
        self.table.setCurrentIndex(index)
        self.table.scrollTo(index)

    def show_selected_point(self, current, previous):
        row = current.row()
        self.heatmap.set_selected(row)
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
