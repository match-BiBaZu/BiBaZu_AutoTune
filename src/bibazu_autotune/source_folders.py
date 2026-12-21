"""Persistent starting directories for the Roadmap and STL file pickers."""

from pathlib import Path

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from .roadmap_transition_dialog import default_roadmap_directory


def source_folder(preferences: QSettings, kind: str) -> str:
    fallback = default_roadmap_directory() if kind == "roadmap" else Path.home()
    saved = preferences.value(f"source_folders/{kind}", "", type=str)
    return str(Path(saved) if saved and Path(saved).is_dir() else fallback)


class SourceFoldersDialog(QDialog):
    def __init__(self, preferences: QSettings, parent=None):
        super().__init__(parent)
        self.preferences = preferences
        self.setWindowTitle("Standardordner für die Dateiauswahl")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.fields = {}
        for kind, caption in (("roadmap", "Roadmap"), ("stl", "STL")):
            row = QHBoxLayout()
            field = QLineEdit(preferences.value(f"source_folders/{kind}", "", type=str))
            field.setPlaceholderText(source_folder(preferences, kind))
            field.setMinimumWidth(380)
            row.addWidget(field)

            browse = QPushButton("Auswählen …")
            browse.clicked.connect(
                lambda checked=False, kind=kind, caption=caption: self.browse(kind, caption)
            )
            row.addWidget(browse)
            form.addRow(caption, row)
            self.fields[kind] = field

        layout.addWidget(QLabel("Leere Felder verwenden den bisherigen Standardordner."))
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.save_folders)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def browse(self, kind, caption):
        field = self.fields[kind]
        path = QFileDialog.getExistingDirectory(
            self,
            f"Standardordner für {caption}",
            field.text() or source_folder(self.preferences, kind),
        )
        if path:
            field.setText(path)

    def save_folders(self):
        folders = {}
        for kind, field in self.fields.items():
            text = field.text().strip()
            if text:
                try:
                    folder = Path(text).expanduser().resolve()
                    if not folder.is_dir():
                        raise ValueError(f"Ordner nicht gefunden: {text}")
                except (OSError, RuntimeError, ValueError) as exc:
                    QMessageBox.warning(self, "Standardordner", str(exc))
                    return
                folders[kind] = str(folder)
            else:
                folders[kind] = ""

        for kind, folder in folders.items():
            key = f"source_folders/{kind}"
            if folder:
                self.preferences.setValue(key, folder)
            else:
                self.preferences.remove(key)
        self.preferences.sync()
        if self.preferences.status() != QSettings.Status.NoError:
            QMessageBox.warning(self, "Standardordner", "Ordner konnten nicht gespeichert werden.")
            return
        self.accept()
