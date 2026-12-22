"""Draw an analytical SPS pressure reference over a discrete raster."""

from math import isfinite

import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap

REFERENCE_COLOR = QColor("#f472d0")
REFERENCE_OUTLINE = QColor("#31133d")
REFERENCE_LABEL = "Analytischer SPS-Druck"


def reference_label(pressures, references):
    values = [value for value in references if value is not None and isfinite(value)]
    if not values:
        return f"{REFERENCE_LABEL} nicht verfügbar"
    if max(values) < pressures[0] or min(values) > pressures[-1]:
        return f"{REFERENCE_LABEL} außerhalb des Rasters"
    return REFERENCE_LABEL


def draw_reference_path(painter, path):
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    for color, width in ((REFERENCE_OUTLINE, 4), (REFERENCE_COLOR, 2)):
        pen = QPen(color, width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.drawPath(path)
    painter.restore()


def reference_swatch():
    pixmap = QPixmap(22, 12)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    path = QPainterPath(QPointF(3, 9))
    path.lineTo(19, 3)
    draw_reference_path(painter, path)
    painter.end()
    return pixmap


def reference_path(pressures, pressure_centers, duration_centers, references, *, horizontal):
    """Interpolate between cell centers, clipping the curve to the evaluated pressure range."""
    path = QPainterPath()
    if not pressures:
        return path
    lower, upper = pressures[0], pressures[-1]
    references = [p if p is not None and isfinite(p) else None for p in references]
    pressures = np.asarray(pressures, dtype=float)
    pressure_centers = np.asarray(pressure_centers, dtype=float)

    def point(pressure, duration):
        position = float(np.interp(pressure, pressures, pressure_centers))
        return QPointF(position, duration) if horizontal else QPointF(duration, position)

    def segment(start, end):
        if start == end:
            path.addEllipse(start, 1.5, 1.5)
        else:
            path.moveTo(start)
            path.lineTo(end)

    for index, (duration, pressure) in enumerate(zip(duration_centers, references, strict=True)):
        if pressure is None:
            continue
        previous = references[index - 1] if index else None
        following = references[index + 1] if index + 1 < len(references) else None
        if previous is None and following is None and lower <= pressure <= upper:
            center = point(pressure, duration)
            path.addEllipse(center, 1.5, 1.5)
        if (
            following is None
            or max(pressure, following) < lower
            or min(pressure, following) > upper
        ):
            continue
        end_duration = duration_centers[index + 1]
        start_pressure = max(lower, min(upper, pressure))
        end_pressure = max(lower, min(upper, following))
        if pressure != following:
            span = following - pressure
            start_fraction = (start_pressure - pressure) / span
            end_fraction = (end_pressure - pressure) / span
            start_duration = duration + (end_duration - duration) * start_fraction
            end_duration = duration + (end_duration - duration) * end_fraction
        else:
            start_duration = duration
        segment(point(start_pressure, start_duration), point(end_pressure, end_duration))
    return path
