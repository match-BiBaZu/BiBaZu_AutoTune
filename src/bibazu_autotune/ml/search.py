"""Evaluate a grid of SPS setpoints for a fixed analytical setup."""

from dataclasses import dataclass, replace
from threading import Lock

import numpy as np

from ..recipes import LIMITS
from .features import (
    ANALYTICAL_TRAINING,
    AXIS_VERSIONS,
    BASE_VERSION_BY_RESIDUAL,
    FEATURE_VERSION,
    FILL_BASE_VERSIONS,
    FIXED_SETUP_METHOD,
    GEOMETRY_VERSIONS,
    LEGACY_FIXED_SETUP_METHOD,
    ML_GEOMETRY_FILL_VERSIONS,
    NO_ANALYTICAL_PRESSURE_VERSIONS,
    RELATIVE_PRESSURE_VERSIONS,
    ROBUST_FILL_BASE_VERSIONS,
    SEMI_PI_GEOMETRY_FILL_VERSION,
    feature_indices,
    feature_list,
    relative_pressure_values,
    setpoint,
)

MAX_POINTS = 10_000
_prediction_lock = Lock()


@dataclass(frozen=True)
class GridRange:
    minimum: int
    maximum: int
    step: int

    def values(self, name):
        setpoint(self.minimum, name)
        setpoint(self.maximum, name)
        if type(self.step) is not int or self.step < 1 or self.minimum > self.maximum:
            raise ValueError("Ungültiges Raster. Untergrenze, Obergrenze und Schrittweite prüfen.")
        if (self.maximum - self.minimum) % self.step:
            raise ValueError("Die Obergrenze muss mit der Schrittweite erreichbar sein.")
        return range(self.minimum, self.maximum + 1, self.step)


@dataclass(frozen=True)
class GridPoint:
    pressure_mbar: int
    pulse_duration_ms: int
    analytical_mbar: float | None
    probabilities: dict[str, float]
    outside_features: tuple[str, ...]
    selection_score: float
    reference_sps_mbar: float | None = None

    @property
    def flip_probability(self):
        return self.probabilities["flipped"]


def grid_axes(pressure, duration):
    pressures = pressure.values("pressure_mbar")
    durations = duration.values("pulse_duration_ms")
    if len(pressures) * len(durations) > MAX_POINTS:
        raise ValueError(f"Das Raster darf höchstens {MAX_POINTS} Parameterpaare enthalten.")
    return pressures, durations


def _selection_scores(pressures, durations, flip_probabilities):
    p_min, p_max, _ = LIMITS["pressure_mbar"]
    t_min, t_max, _ = LIMITS["pulse_duration_ms"]
    grid = flip_probabilities.reshape(len(durations), len(pressures))
    scores = []
    for row, duration in enumerate(durations):
        duration_preference = (t_max - duration) / (t_max - t_min)
        for column, pressure in enumerate(pressures):
            pressure_preference = (p_max - pressure) / (p_max - p_min)
            center = grid[row, column]
            window = grid[max(0, row - 1) : row + 2, max(0, column - 1) : column + 2]
            neighbor_mean = center
            if window.size > 1:
                neighbor_mean = (window.sum() - center) / (window.size - 1)
            score = (
                0.90 * center
                + 0.08 * neighbor_mean
                + 0.01 * pressure_preference
                + 0.01 * duration_preference
            )
            scores.append(float(score))
    return scores


def score_grid(model, context, pressure, duration, *, include_reference=False):
    """Rank setpoints and optionally calculate additional analytical values for display."""
    from threadpoolctl import threadpool_limits

    pressures, durations = grid_axes(pressure, duration)
    analytical = getattr(model, "metadata", {}).get(ANALYTICAL_TRAINING)
    if analytical is not None:
        if analytical.get("method") not in (FIXED_SETUP_METHOD, LEGACY_FIXED_SETUP_METHOD):
            raise ValueError("Unbekannte analytische Berechnungsgrundlage des ML-Modells.")
        if context.fixed_setup is None:
            raise ValueError("STL und Versuchsaufbau für die Neuberechnung fehlen.")
        context = replace(
            context.fixed_setup(
                coefficients=analytical["coefficients"], setup_method=analytical["method"]
            ),
            conveyor_speed_mm_per_sec=context.conveyor_speed_mm_per_sec,
            delay_ms=context.delay_ms,
        )
    version = getattr(model, "feature_version", FEATURE_VERSION)
    columns = feature_list(version)
    residual = version in BASE_VERSION_BY_RESIDUAL
    with_relative = version in RELATIVE_PRESSURE_VERSIONS
    base_version = BASE_VERSION_BY_RESIDUAL.get(version, version)
    without_pressure = version in NO_ANALYTICAL_PRESSURE_VERSIONS
    needs_sps_reference = residual or with_relative
    axes = context.axis_values() if version in AXIS_VERSIONS else ()
    fills = (
        context.fill_values(legacy=base_version not in ROBUST_FILL_BASE_VERSIONS)
        if base_version in FILL_BASE_VERSIONS
        else ()
    )
    geometry = context.geometry_values() if version in GEOMETRY_VERSIONS else ()
    ml_columns = (
        feature_indices(SEMI_PI_GEOMETRY_FILL_VERSION, version)
        if version in ML_GEOMETRY_FILL_VERSIONS
        else None
    )
    rows = []
    analytical_by_duration = {}
    sps_reference_by_duration = {}
    for duration_ms in durations:
        if without_pressure:
            no_pressure_rows = (
                context.row_without_analytical_pressure(p, duration_ms) + axes + fills + geometry
                for p in pressures
            )
            if ml_columns is not None:
                rows.extend(tuple(row[i] for i in ml_columns) for row in no_pressure_rows)
            else:
                rows.extend(no_pressure_rows)
            if not include_reference:
                continue
            try:
                reference = context.analytical_gauge(duration_ms)
            except (ValueError, OverflowError):
                continue
        else:
            reference = context.analytical_gauge(duration_ms)
        analytical_by_duration[duration_ms] = reference
        sps_reference = context.reference_sps_mbar(reference) if needs_sps_reference else None
        if include_reference and not needs_sps_reference:
            # The plot reference is optional for models that do not use it as a feature.
            try:
                sps_reference = context.reference_sps_mbar(reference)
            except (ValueError, OverflowError):
                pass
        if sps_reference is not None:
            sps_reference_by_duration[duration_ms] = sps_reference
        if without_pressure:
            continue
        tail = (sps_reference,) if residual else ()
        for value in pressures:
            relative = relative_pressure_values(value, sps_reference) if with_relative else ()
            rows.append(
                context.row(value, duration_ms, reference)
                + axes
                + fills
                + relative
                + geometry
                + tail
            )

    matrix = np.asarray(rows, dtype=float)
    lower, upper = model.feature_bounds.T
    outside = ((matrix < lower) & ~np.isclose(matrix, lower, rtol=1e-8, atol=1e-12)) | (
        (matrix > upper) & ~np.isclose(matrix, upper, rtol=1e-8, atol=1e-12)
    )
    # Native thread-pool limits are shared by concurrent recommendation windows.
    with _prediction_lock, threadpool_limits(limits=1):
        probabilities = np.concatenate(
            [model.probabilities(matrix[i : i + 256]) for i in range(0, len(rows), 256)],
        )
    if (
        probabilities.shape != (len(rows), len(model.classes))
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(axis=1), 1)
    ):
        raise ValueError("Das Modell lieferte ungültige Wahrscheinlichkeiten.")
    flip_probabilities = probabilities[:, model.classes.index("flipped")]
    scores = _selection_scores(pressures, durations, flip_probabilities)
    points = [
        GridPoint(
            row[0],
            row[1],
            analytical_by_duration.get(row[1]),
            {label: float(p) for label, p in zip(model.classes, probability, strict=True)},
            tuple(name for (name, _), flag in zip(columns, flags, strict=True) if flag),
            score,
            reference_sps_mbar=sps_reference_by_duration.get(row[1]),
        )
        for row, probability, flags, score in zip(rows, probabilities, outside, scores, strict=True)
    ]
    return sorted(
        points, key=lambda row: (-row.selection_score, row.pressure_mbar, row.pulse_duration_ms)
    )
