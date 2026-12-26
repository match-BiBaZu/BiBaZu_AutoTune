"""Browse exported training runs using their metadata."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from PyQt6.QtCore import QAbstractTableModel, QRegularExpression, QSortFilterProxyModel, Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHeaderView,
    QTableView,
    QVBoxLayout,
)

from .artifacts import (
    FLIP_MODEL_LABELS,
    FOUR_LAYER_MLP_MODEL_KIND,
    MODEL_APPROACH_LABELS,
    ORDINAL_MLP_MODEL_KIND,
    RESIDUAL_GP_MODEL_KIND,
    RESIDUAL_MLP_MODEL_KIND,
    model_approach,
    read_metadata,
)
from .offset_coverage import OFFSET_TRAINING_SETUPS


@dataclass(frozen=True)
class ModelEntry:
    path: Path
    name: str
    kind: str | None = None
    approach: str | None = None
    created: datetime | None = None
    trials: int | None = None
    parts: int | None = None
    feature_version: str | None = None
    offset_training_setups: tuple[dict, ...] = ()

    @property
    def kind_label(self):
        return self.kind or "Unbekannt"

    @property
    def date_label(self):
        return self.created.strftime("%d.%m.%Y %H:%M:%S") if self.created else ""

    @property
    def timestamp(self):
        return self.created.timestamp() if self.created else float("-inf")

    @property
    def summary(self):
        details = [self.name]
        if self.kind:
            details.append(self.kind)
        if self.created:
            details.append(self.date_label)
        if self.trials is not None:
            details.append(f"{self.trials} Versuche")
        return " · ".join(details)

    @property
    def tooltip(self):
        return "\n".join(
            filter(None, (self.approach, self.feature_version, f"Modell-ID {self.path.name}"))
        )


def local_training_time(value):
    if not isinstance(value, str):
        return None
    try:
        created = datetime.fromisoformat(value)
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        return created.astimezone()
    except (ValueError, OverflowError, OSError):
        return None


def read_catalog(directory):
    try:
        paths = sorted(directory.iterdir())
    except FileNotFoundError:
        return []

    entries = []
    for path in paths:
        if path.name.startswith(".") or not path.is_dir():
            continue
        try:
            metadata = read_metadata(path)
            if metadata.get("model_kind") in (
                "mlp_classifier",
                FOUR_LAYER_MLP_MODEL_KIND,
                ORDINAL_MLP_MODEL_KIND,
            ):
                continue  # Retired MLP exports remain on disk for historical comparisons.
            approach = MODEL_APPROACH_LABELS.get(model_approach(metadata))
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            entries.append(ModelEntry(path, f"{path.name} · Metadaten ungültig"))
            continue
        kind = FLIP_MODEL_LABELS.get(str(metadata.get("model_kind")))
        name = str(metadata.get("name") or path.name)
        if kind:
            name = name.removesuffix(f" · {kind}") or name
        historical_label = {
            RESIDUAL_GP_MODEL_KIND: "Residual-Gaußprozess (OvR)",
            RESIDUAL_MLP_MODEL_KIND: "Residual-MLP (2 Schichten)",
        }.get(str(metadata.get("model_kind")))
        if historical_label:
            name = name.removesuffix(f" · {historical_label}") or name
        trials = metadata.get("trials")
        groups = metadata.get("part_groups")
        offset_setups = metadata.get(OFFSET_TRAINING_SETUPS)
        entries.append(
            ModelEntry(
                path=path,
                name=name,
                kind=kind,
                approach=approach,
                feature_version=str(metadata.get("feature_version") or ""),
                created=local_training_time(metadata.get("created_utc")),
                trials=trials if type(trials) is int and trials >= 0 else None,
                parts=len(groups) if isinstance(groups, list) else None,
                offset_training_setups=(
                    tuple(offset_setups) if isinstance(offset_setups, list) else ()
                ),
            )
        )
    return sorted(entries, key=lambda entry: entry.timestamp, reverse=True)


class ModelTable(QAbstractTableModel):
    headers = ("Name", "Modelltyp", "Trainiert am", "Versuche", "Bauteile")

    def __init__(self, entries, parent):
        super().__init__(parent)
        self.entries = entries

    def rowCount(self, parent):
        return 0 if parent.isValid() else len(self.entries)

    def columnCount(self, parent):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.headers[section]
        return None

    def data(self, index, role):
        if not index.isValid():
            return None
        entry = self.entries[index.row()]
        if role == Qt.ItemDataRole.ToolTipRole:
            return entry.tooltip
        if role == Qt.ItemDataRole.UserRole:
            values = (
                entry.name.casefold(),
                entry.kind_label.casefold(),
                entry.timestamp,
                entry.trials if entry.trials is not None else -1,
                entry.parts if entry.parts is not None else -1,
            )
            return values[index.column()]
        if role == Qt.ItemDataRole.DisplayRole:
            values = (entry.name, entry.kind_label, entry.date_label, entry.trials, entry.parts)
            value = values[index.column()]
            return "—" if value is None or value == "" else value
        return None


class ModelPicker(QDialog):
    def __init__(self, entries, selected, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Trainiertes Modell auswählen")
        self.resize(820, 420)
        layout = QVBoxLayout(self)
        filters = QFormLayout()
        self.kind = QComboBox()
        self.kind.addItem("Alle Modelltypen", "")
        for kind in sorted({entry.kind_label for entry in entries}, key=str.casefold):
            self.kind.addItem(kind, kind)
        filters.addRow("Modelltyp", self.kind)
        layout.addLayout(filters)

        self.table = QTableView()
        self.source = ModelTable(entries, self)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.source)
        self.proxy.setSortRole(Qt.ItemDataRole.UserRole)
        self.proxy.setFilterKeyColumn(1)
        self.table.setModel(self.proxy)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(2, Qt.SortOrder.DescendingOrder)
        layout.addWidget(self.table, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        self.confirm = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.confirm.setText("Übernehmen")
        buttons.addButton("Abbrechen", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.table.doubleClicked.connect(self.accept)
        self.table.selectionModel().currentChanged.connect(self.update_confirm)
        self.kind.currentIndexChanged.connect(self.filter_models)
        layout.addWidget(buttons)

        selected_row = next((row for row, entry in enumerate(entries) if entry == selected), 0)
        current = self.proxy.mapFromSource(self.source.index(selected_row, 0))
        if current.isValid():
            self.table.selectRow(current.row())
            self.table.scrollTo(current)
        self.update_confirm()

    def filter_models(self):
        kind = self.kind.currentData()
        pattern = (
            QRegularExpression.anchoredPattern(QRegularExpression.escape(kind)) if kind else ""
        )
        self.proxy.setFilterRegularExpression(pattern)
        if not self.table.currentIndex().isValid() and self.proxy.rowCount():
            self.table.selectRow(0)
        self.update_confirm()

    def selected_model(self):
        current = self.proxy.mapToSource(self.table.currentIndex())
        return self.source.entries[current.row()] if current.isValid() else None

    def update_confirm(self):
        self.confirm.setEnabled(self.table.currentIndex().isValid())
