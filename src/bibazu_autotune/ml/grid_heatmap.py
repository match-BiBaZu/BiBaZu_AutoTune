"""Interactive view of the evaluated pressure and pulse-duration grid."""

from PyQt6.QtCore import QEvent, QLineF, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import QToolTip, QWidget

from ..pressure_reference_view import draw_reference_path, reference_path

CLASS_LABELS = {"flipped": "Flip", "not_flipped": "Kein Flip", "overflipped": "Überdreht"}
COLORS = ("#29275e", "#355f8d", "#23888d", "#5cbd76", "#f6df67")
RECOMMENDATION = QColor("#ffd166")
HATCH = QBrush(QColor(12, 21, 33, 155), Qt.BrushStyle.BDiagPattern)


def legend_swatch(extrapolation):
    pixmap = QPixmap(16, 12)
    pixmap.fill(QColor("#e2e8f0"))
    painter = QPainter(pixmap)
    if extrapolation:
        painter.fillRect(pixmap.rect(), HATCH)
    else:
        outline = pixmap.rect().adjusted(2, 2, -2, -2)
        painter.setPen(QPen(QColor("#101829"), 4))
        painter.drawRect(outline)
        painter.setPen(QPen(RECOMMENDATION, 2))
        painter.drawRect(outline)
    painter.end()
    return pixmap


def point_summary(point, separator=" · "):
    return separator.join(
        [
            f"{point.pressure_mbar} mbar SPS / {point.pulse_duration_ms} ms",
            f"Score {point.selection_score:.4f}",
            *(f"{CLASS_LABELS[label]} {value:.1%}" for label, value in point.probabilities.items()),
            *(
                [f"Analytisch {point.analytical_mbar:.2f} mbar"]
                if point.analytical_mbar is not None
                else []
            ),
            *(
                [f"Referenz erste Kippkante {point.reference_sps_mbar:.2f} mbar SPS"]
                if point.reference_sps_mbar is not None
                else []
            ),
            *(["Extrapolation"] if point.outside_features else []),
        ]
    )


def heatmap_color(value):
    level = max(0.0, min(1.0, value)) * (len(COLORS) - 1)
    lower = min(int(level), len(COLORS) - 2)
    fraction = level - lower
    start, end = QColor(COLORS[lower]), QColor(COLORS[lower + 1])
    return QColor.fromRgbF(
        *(
            a + (b - a) * fraction
            for a, b in zip(start.getRgbF()[:3], end.getRgbF()[:3], strict=True)
        )
    )


def tick_indices(length):
    count = min(6, length)
    return [0] if count == 1 else [round(i * (length - 1) / (count - 1)) for i in range(count)]


class GridHeatmap(QWidget):
    point_selected = pyqtSignal(int)

    def __init__(self, *, show_scores=False):
        super().__init__()
        self.setMinimumSize(420, 290)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.show_scores = show_scores
        metric = "Scores" if show_scores else "Wahrscheinlichkeiten"
        self.setAccessibleName(f"{metric} im Druck- und Impulsdauerraster")
        self.points = ()
        self.selected_row = -1
        self.image = QImage()

    def set_points(self, points):
        self.points = points
        self.pressures = sorted({point.pressure_mbar for point in points})
        self.durations = sorted({point.pulse_duration_ms for point in points})
        references = {point.pulse_duration_ms: point.reference_sps_mbar for point in points}
        self.references = [references[duration] for duration in self.durations]
        pressure_indices = {value: index for index, value in enumerate(self.pressures)}
        duration_indices = {value: index for index, value in enumerate(self.durations)}
        self.locations = [
            (pressure_indices[point.pressure_mbar], duration_indices[point.pulse_duration_ms])
            for point in points
        ]
        self.rows_by_location = {location: row for row, location in enumerate(self.locations)}
        self.selected_row = -1
        self.update_colors()

    def update_colors(self, label="flipped"):
        self.image = QImage(len(self.pressures), len(self.durations), QImage.Format.Format_RGB32)
        for point, (column, row) in zip(self.points, self.locations, strict=True):
            value = point.selection_score if self.show_scores else point.probabilities[label]
            self.image.setPixelColor(column, len(self.durations) - row - 1, heatmap_color(value))
        self.update()

    def set_selected(self, row):
        self.selected_row = row
        self.update()

    def plot_area(self):
        return QRectF(self.rect()).adjusted(76, 17, -84, -56)

    def cell_rect(self, area, column, row):
        width = area.width() / len(self.pressures)
        height = area.height() / len(self.durations)
        return QRectF(
            area.left() + column * width, area.bottom() - (row + 1) * height, width, height
        )

    def point_at(self, position):
        area = self.plot_area()
        if not self.points or not area.contains(position):
            return None
        column = int((position.x() - area.left()) * len(self.pressures) / area.width())
        row = int((area.bottom() - position.y()) * len(self.durations) / area.height())
        return self.rows_by_location[
            min(column, len(self.pressures) - 1), min(row, len(self.durations) - 1)
        ]

    def event(self, event):
        if event.type() == QEvent.Type.ToolTip:
            row = self.point_at(QPointF(event.pos()))
            if row is None:
                QToolTip.hideText()
                event.ignore()
            else:
                point = self.points[row]
                detail = point_summary(point, "\n")
                if point.outside_features:
                    detail += ": " + ", ".join(point.outside_features)
                QToolTip.showText(event.globalPos(), detail, self)
            return True
        return super().event(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            row = self.point_at(event.position())
            if row is not None:
                self.point_selected.emit(row)
                return
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        shift = {
            Qt.Key.Key_Left: (-1, 0),
            Qt.Key.Key_Right: (1, 0),
            Qt.Key.Key_Down: (0, -1),
            Qt.Key.Key_Up: (0, 1),
        }.get(event.key())
        if shift is None or not self.points:
            super().keyPressEvent(event)
            return
        column, row = self.locations[max(0, self.selected_row)]
        column = max(0, min(len(self.pressures) - 1, column + shift[0]))
        row = max(0, min(len(self.durations) - 1, row + shift[1]))
        self.point_selected.emit(self.rows_by_location[column, row])

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#f1f5f9"))
        painter.setPen(QColor("#334155"))
        if not self.points:
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Raster bewerten, um Ergebnisse zu sehen.",
            )
            return
        area = self.plot_area()
        painter.drawImage(area, self.image)
        painter.save()
        painter.setClipRect(area)
        extrapolations = QPainterPath()
        for point, location in zip(self.points, self.locations, strict=True):
            if point.outside_features:
                extrapolations.addRect(self.cell_rect(area, *location))
        painter.fillPath(extrapolations, HATCH)
        path = reference_path(
            self.pressures,
            [self.cell_rect(area, column, 0).center().x() for column in range(len(self.pressures))],
            [self.cell_rect(area, 0, row).center().y() for row in range(len(self.durations))],
            self.references,
            horizontal=True,
        )
        draw_reference_path(painter, path)
        painter.restore()
        painter.drawRect(area)
        self.draw_axes(painter, area)
        self.draw_scale(painter, area)
        self.draw_marker(painter, area, 0, RECOMMENDATION)
        if self.selected_row > 0:
            self.draw_marker(painter, area, self.selected_row, QColor("#ffffff"))

    def draw_axes(self, painter, area):
        align = Qt.AlignmentFlag
        for column in tick_indices(len(self.pressures)):
            x = self.cell_rect(area, column, 0).center().x()
            painter.drawLine(QLineF(x, area.bottom(), x, area.bottom() + 4))
            painter.drawText(
                QRectF(x - 30, area.bottom() + 6, 60, 16),
                align.AlignCenter,
                str(self.pressures[column]),
            )
        painter.drawText(
            QRectF(area.left(), area.bottom() + 29, area.width(), 19),
            align.AlignCenter,
            "SPS-Druck [mbar]",
        )
        for row in tick_indices(len(self.durations)):
            y = self.cell_rect(area, 0, row).center().y()
            painter.drawLine(QLineF(area.left() - 4, y, area.left(), y))
            painter.drawText(
                QRectF(30, y - 9, area.left() - 38, 18),
                align.AlignRight | align.AlignVCenter,
                str(self.durations[row]),
            )
        painter.save()
        painter.translate(18, area.center().y())
        painter.rotate(-90)
        painter.drawText(
            QRectF(-area.height() / 2, -10, area.height(), 20),
            align.AlignCenter,
            "Impulsdauer [ms]",
        )
        painter.restore()

    def draw_scale(self, painter, area):
        scale = QRectF(area.right() + 17, area.top(), 13, area.height())
        gradient = QLinearGradient(scale.bottomLeft(), scale.topLeft())
        for i, color in enumerate(COLORS):
            gradient.setColorAt(i / (len(COLORS) - 1), QColor(color))
        painter.fillRect(scale, QBrush(gradient))
        painter.drawRect(scale)
        for percent in (0, 25, 50, 75, 100):
            y = scale.bottom() - percent / 100 * scale.height()
            painter.drawText(
                QRectF(scale.right() + 7, y - 9, 43, 18),
                Qt.AlignmentFlag.AlignVCenter,
                f"{percent / 100:.2f}" if self.show_scores else f"{percent} %",
            )

    def draw_marker(self, painter, area, row, color):
        cell = self.cell_rect(area, *self.locations[row])
        mark = QRectF(0, 0, max(5.0, cell.width() - 3), max(5.0, cell.height() - 3))
        mark.moveCenter(cell.center())
        painter.save()
        painter.setClipRect(area.adjusted(-3, -3, 3, 3))
        painter.setPen(QPen(QColor("#101829"), 4))
        painter.drawRect(mark)
        painter.setPen(QPen(color, 2))
        painter.drawRect(mark)
        painter.restore()
