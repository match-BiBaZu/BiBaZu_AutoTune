"""Physics-informed features available before a flip is performed."""

from dataclasses import dataclass, replace
from functools import partial
from math import isfinite
from types import SimpleNamespace
from typing import Callable

import numpy as np

from ..analytical_model import (
    AnalyticalPressureModel,
    AutomaticOffsetEstimator,
    ModelConfiguration,
    NozzleMount,
    orient_body,
    tipping_mechanics,
)
from ..candidate_transfer import candidate_setup_offset
from ..pressure_scaling import scale_pressure
from ..recipes import LIMITS, validate_parameters
from .material_fill import FILL_FEATURES, material_fills

FEATURE_VERSION = "physics-v1"
ANALYTICAL_TRAINING = "analytical_training"
LEGACY_FIXED_SETUP_METHOD = "fixed-setup-v1"
FIXED_SETUP_METHOD = "fixed-setup-v2"
MODEL_COEFFICIENT_FIELDS = (
    "spread_angle_deg",
    "drag_coefficient",
    "mesh_coefficient",
    "concentricity_coefficient",
    "kappa",
    "contact_tolerance_m",
    "half_hit_lower",
    "half_hit_upper",
    "cylinder_distance_loss_factor",
    "pressure_scale_a",
    "pressure_scale_b_pa",
)
_SETPOINT_FEATURES = (
    ("pressure_mbar", "mbar SPS"),
    ("pulse_duration_ms", "ms"),
)
_CONTEXT_FEATURES = (
    ("mass_kg", "kg"),
    ("inertia_axis_kg_m2", "kg m²"),
    ("delta_h_m", "m"),
    ("lever_arm_m", "m"),
    ("area_eff_m2", "m²"),
    ("target_angle_deg", "°"),
    ("offset_mm", "mm"),
    ("conveyor_speed_mm_per_sec", "mm/s"),
    ("delay_ms", "ms"),
)
FEATURES = _SETPOINT_FEATURES + (("analytical_gauge_mbar", "mbar Überdruck"),) + _CONTEXT_FEATURES
NO_ANALYTICAL_PRESSURE_VERSION = "physics-no-analytical-pressure-v1"
FILL_VERSION = "physics-fill-2x2x2-v1"
RESIDUAL_VERSION = "residual-v1"
RESIDUAL_FILL_VERSION = "residual-fill-2x2x2-v1"
AXIS_FEATURE_VERSION = "physics-axis-v1"
AXIS_NO_ANALYTICAL_PRESSURE_VERSION = "physics-no-analytical-pressure-axis-v1"
AXIS_FILL_VERSION = "physics-fill-2x2x2-axis-v1"
AXIS_RESIDUAL_VERSION = "residual-axis-v1"
AXIS_RESIDUAL_FILL_VERSION = "residual-fill-2x2x2-axis-v1"
AXIS_RELATIVE_FEATURE_VERSION = "physics-axis-v2"
AXIS_RELATIVE_FILL_VERSION = "physics-fill-2x2x2-axis-v2"
AXIS_RESIDUAL_RELATIVE_VERSION = "residual-axis-v2"
AXIS_RESIDUAL_RELATIVE_FILL_VERSION = "residual-fill-2x2x2-axis-v2"
AXIS_GEOMETRY_FEATURE_VERSION = "physics-axis-v3"
LEGACY_AXIS_GEOMETRY_FILL_VERSION = "physics-fill-2x2x2-axis-v3"
AXIS_GEOMETRY_FILL_VERSION = "physics-fill-2x2x2-axis-v4"
AXIS_RESIDUAL_GEOMETRY_VERSION = "residual-axis-v3"
LEGACY_AXIS_RESIDUAL_GEOMETRY_FILL_VERSION = "residual-fill-2x2x2-axis-v3"
AXIS_RESIDUAL_GEOMETRY_FILL_VERSION = "residual-fill-2x2x2-axis-v4"
AXIS_GEOMETRY_NO_ANALYTICAL_PRESSURE_VERSION = "physics-no-analytical-pressure-axis-v2"
LEGACY_ML_GEOMETRY_FILL_VERSION = "ml-fill-2x2x2-axis-v1"
ML_GEOMETRY_FILL_VERSION = "ml-fill-2x2x2-axis-v2"
LEGACY_SEMI_PI_GEOMETRY_FILL_VERSION = "semi-pi-fill-2x2x2-axis-v1"
SEMI_PI_GEOMETRY_FILL_VERSION = "semi-pi-fill-2x2x2-axis-v2"
ML_GEOMETRY_FILL_VERSIONS = frozenset((ML_GEOMETRY_FILL_VERSION, LEGACY_ML_GEOMETRY_FILL_VERSION))
SEMI_PI_GEOMETRY_FILL_VERSIONS = frozenset(
    (SEMI_PI_GEOMETRY_FILL_VERSION, LEGACY_SEMI_PI_GEOMETRY_FILL_VERSION)
)
ROBUST_FILL_BASE_VERSIONS = frozenset(
    (AXIS_GEOMETRY_FILL_VERSION, ML_GEOMETRY_FILL_VERSION, SEMI_PI_GEOMETRY_FILL_VERSION)
)
ROTATION_AXES = ("x", "y", "z")
AXIS_FEATURES = tuple((f"rotation_axis_{axis}", "1") for axis in ROTATION_AXES)
RELATIVE_PRESSURE_FEATURES = (("pressure_difference_mbar", "mbar SPS"), ("pressure_ratio", "1"))
GEOMETRY_FEATURES = (
    ("length_mm", "mm"),
    ("width_mm", "mm"),
    ("height_mm", "mm"),
    ("tipping_edge_length_mm", "mm"),
)
GEOMETRY_VERSIONS = frozenset(
    (
        AXIS_GEOMETRY_FEATURE_VERSION,
        AXIS_GEOMETRY_FILL_VERSION,
        LEGACY_AXIS_GEOMETRY_FILL_VERSION,
        AXIS_RESIDUAL_GEOMETRY_VERSION,
        AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
        LEGACY_AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
        AXIS_GEOMETRY_NO_ANALYTICAL_PRESSURE_VERSION,
        *ML_GEOMETRY_FILL_VERSIONS,
        *SEMI_PI_GEOMETRY_FILL_VERSIONS,
    )
)
RELATIVE_PRESSURE_VERSIONS = frozenset(
    (
        AXIS_RELATIVE_FEATURE_VERSION,
        AXIS_RELATIVE_FILL_VERSION,
        AXIS_RESIDUAL_RELATIVE_VERSION,
        AXIS_RESIDUAL_RELATIVE_FILL_VERSION,
        AXIS_GEOMETRY_FEATURE_VERSION,
        AXIS_GEOMETRY_FILL_VERSION,
        LEGACY_AXIS_GEOMETRY_FILL_VERSION,
        AXIS_RESIDUAL_GEOMETRY_VERSION,
        AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
        LEGACY_AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
    )
)
AXIS_VERSIONS = frozenset(
    (
        AXIS_FEATURE_VERSION,
        AXIS_NO_ANALYTICAL_PRESSURE_VERSION,
        AXIS_FILL_VERSION,
        AXIS_RESIDUAL_VERSION,
        AXIS_RESIDUAL_FILL_VERSION,
        AXIS_RELATIVE_FEATURE_VERSION,
        AXIS_RELATIVE_FILL_VERSION,
        AXIS_RESIDUAL_RELATIVE_VERSION,
        AXIS_RESIDUAL_RELATIVE_FILL_VERSION,
        *GEOMETRY_VERSIONS,
    )
)
NO_ANALYTICAL_PRESSURE_VERSIONS = frozenset(
    (
        NO_ANALYTICAL_PRESSURE_VERSION,
        AXIS_NO_ANALYTICAL_PRESSURE_VERSION,
        AXIS_GEOMETRY_NO_ANALYTICAL_PRESSURE_VERSION,
        *ML_GEOMETRY_FILL_VERSIONS,
        *SEMI_PI_GEOMETRY_FILL_VERSIONS,
    )
)
BASE_VERSION_BY_FILL = {
    FILL_VERSION: FEATURE_VERSION,
    AXIS_FILL_VERSION: AXIS_FEATURE_VERSION,
    AXIS_RELATIVE_FILL_VERSION: AXIS_RELATIVE_FEATURE_VERSION,
    AXIS_GEOMETRY_FILL_VERSION: AXIS_GEOMETRY_FEATURE_VERSION,
    LEGACY_AXIS_GEOMETRY_FILL_VERSION: AXIS_GEOMETRY_FEATURE_VERSION,
}
FILL_BASE_VERSIONS = (
    frozenset(BASE_VERSION_BY_FILL) | ML_GEOMETRY_FILL_VERSIONS | SEMI_PI_GEOMETRY_FILL_VERSIONS
)
RESIDUAL_REFERENCE = ("reference_sps_mbar", "mbar SPS")
RESIDUAL_VERSION_BY_BASE = {
    FEATURE_VERSION: RESIDUAL_VERSION,
    FILL_VERSION: RESIDUAL_FILL_VERSION,
    AXIS_FEATURE_VERSION: AXIS_RESIDUAL_VERSION,
    AXIS_FILL_VERSION: AXIS_RESIDUAL_FILL_VERSION,
    AXIS_RELATIVE_FEATURE_VERSION: AXIS_RESIDUAL_RELATIVE_VERSION,
    AXIS_RELATIVE_FILL_VERSION: AXIS_RESIDUAL_RELATIVE_FILL_VERSION,
    AXIS_GEOMETRY_FEATURE_VERSION: AXIS_RESIDUAL_GEOMETRY_VERSION,
    AXIS_GEOMETRY_FILL_VERSION: AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
    LEGACY_AXIS_GEOMETRY_FILL_VERSION: LEGACY_AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
}
BASE_VERSION_BY_RESIDUAL = {version: base for base, version in RESIDUAL_VERSION_BY_BASE.items()}
LEGACY_RESIDUAL_VERSIONS = frozenset(BASE_VERSION_BY_RESIDUAL) - RELATIVE_PRESSURE_VERSIONS
FEATURES_BY_VERSION = {
    FEATURE_VERSION: FEATURES,
    NO_ANALYTICAL_PRESSURE_VERSION: _SETPOINT_FEATURES + _CONTEXT_FEATURES,
    FILL_VERSION: FEATURES + FILL_FEATURES,
    RESIDUAL_VERSION: FEATURES + (RESIDUAL_REFERENCE,),
    RESIDUAL_FILL_VERSION: FEATURES + FILL_FEATURES + (RESIDUAL_REFERENCE,),
    AXIS_FEATURE_VERSION: FEATURES + AXIS_FEATURES,
    AXIS_NO_ANALYTICAL_PRESSURE_VERSION: _SETPOINT_FEATURES + _CONTEXT_FEATURES + AXIS_FEATURES,
    AXIS_FILL_VERSION: FEATURES + AXIS_FEATURES + FILL_FEATURES,
    AXIS_RESIDUAL_VERSION: FEATURES + AXIS_FEATURES + (RESIDUAL_REFERENCE,),
    AXIS_RESIDUAL_FILL_VERSION: FEATURES + AXIS_FEATURES + FILL_FEATURES + (RESIDUAL_REFERENCE,),
    AXIS_RELATIVE_FEATURE_VERSION: FEATURES + AXIS_FEATURES + RELATIVE_PRESSURE_FEATURES,
    AXIS_RELATIVE_FILL_VERSION: FEATURES
    + AXIS_FEATURES
    + FILL_FEATURES
    + RELATIVE_PRESSURE_FEATURES,
    AXIS_RESIDUAL_RELATIVE_VERSION: (
        FEATURES + AXIS_FEATURES + RELATIVE_PRESSURE_FEATURES + (RESIDUAL_REFERENCE,)
    ),
    AXIS_RESIDUAL_RELATIVE_FILL_VERSION: (
        FEATURES
        + AXIS_FEATURES
        + FILL_FEATURES
        + RELATIVE_PRESSURE_FEATURES
        + (RESIDUAL_REFERENCE,)
    ),
}
FEATURES_BY_VERSION.update(
    {
        AXIS_GEOMETRY_FEATURE_VERSION: FEATURES_BY_VERSION[AXIS_RELATIVE_FEATURE_VERSION]
        + GEOMETRY_FEATURES,
        AXIS_GEOMETRY_FILL_VERSION: FEATURES_BY_VERSION[AXIS_RELATIVE_FILL_VERSION]
        + GEOMETRY_FEATURES,
        AXIS_RESIDUAL_GEOMETRY_VERSION: FEATURES_BY_VERSION[AXIS_RELATIVE_FEATURE_VERSION]
        + GEOMETRY_FEATURES
        + (RESIDUAL_REFERENCE,),
        AXIS_RESIDUAL_GEOMETRY_FILL_VERSION: FEATURES_BY_VERSION[AXIS_RELATIVE_FILL_VERSION]
        + GEOMETRY_FEATURES
        + (RESIDUAL_REFERENCE,),
        AXIS_GEOMETRY_NO_ANALYTICAL_PRESSURE_VERSION: FEATURES_BY_VERSION[
            AXIS_NO_ANALYTICAL_PRESSURE_VERSION
        ]
        + GEOMETRY_FEATURES,
    }
)
FEATURES_BY_VERSION[SEMI_PI_GEOMETRY_FILL_VERSION] = (
    _SETPOINT_FEATURES + _CONTEXT_FEATURES + AXIS_FEATURES + FILL_FEATURES + GEOMETRY_FEATURES
)
SEMI_PI_FEATURE_NAMES = frozenset(
    (
        "mass_kg",
        "inertia_axis_kg_m2",
        "delta_h_m",
        "lever_arm_m",
        "area_eff_m2",
        "tipping_edge_length_mm",
    )
)
FEATURES_BY_VERSION[ML_GEOMETRY_FILL_VERSION] = tuple(
    feature
    for feature in FEATURES_BY_VERSION[SEMI_PI_GEOMETRY_FILL_VERSION]
    if feature[0] not in SEMI_PI_FEATURE_NAMES
)
FEATURES_BY_VERSION.update(
    {
        LEGACY_AXIS_GEOMETRY_FILL_VERSION: FEATURES_BY_VERSION[AXIS_GEOMETRY_FILL_VERSION],
        LEGACY_AXIS_RESIDUAL_GEOMETRY_FILL_VERSION: FEATURES_BY_VERSION[
            AXIS_RESIDUAL_GEOMETRY_FILL_VERSION
        ],
        LEGACY_ML_GEOMETRY_FILL_VERSION: FEATURES_BY_VERSION[ML_GEOMETRY_FILL_VERSION],
        LEGACY_SEMI_PI_GEOMETRY_FILL_VERSION: FEATURES_BY_VERSION[SEMI_PI_GEOMETRY_FILL_VERSION],
    }
)
LEGACY_RESIDUAL_FEATURE_WIDTHS = frozenset(
    len(FEATURES_BY_VERSION[v]) for v in LEGACY_RESIDUAL_VERSIONS
)
RESIDUAL_FEATURE_WIDTHS = frozenset(len(FEATURES_BY_VERSION[v]) for v in BASE_VERSION_BY_RESIDUAL)


def feature_list(version):
    if not isinstance(version, str) or version not in FEATURES_BY_VERSION:
        raise ValueError("Das Modell verwendet einen anderen Merkmalsatz.")
    return FEATURES_BY_VERSION[version]


def feature_indices(source_version, target_version):
    """Select a feature subset in the target schema's column order."""
    source = {name: index for index, (name, _) in enumerate(feature_list(source_version))}
    return tuple(source[name] for name, _ in feature_list(target_version))


def target_angle_column(version):
    return tuple(name for name, _ in feature_list(version)).index("target_angle_deg")


def relative_pressure_values(pressure_mbar, reference_sps_mbar):
    ratio = pressure_mbar / reference_sps_mbar if reference_sps_mbar > 0 else 0.0
    return pressure_mbar - reference_sps_mbar, ratio


def geometry_features(body, mechanics):
    """Measure the oriented STL along the machine axes and at the initial pivot."""
    dimensions_mm = np.ptp(body.vertices, axis=0) * 1000
    edge_length_mm = 0.0
    if mechanics.edge_m is not None:
        start, end = np.asarray(mechanics.edge_m, dtype=float)
        edge_length_mm = float(np.linalg.norm(end - start) * 1000)
    return tuple(float(value) for value in np.round((*dimensions_mm, edge_length_mm), 6))


def finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"Ungültiges oder fehlendes Merkmal: {name}.")
    return float(value)


def model_coefficients(configuration):
    return {name: getattr(configuration, name) for name in MODEL_COEFFICIENT_FIELDS}


def with_model_coefficients(configuration, coefficients):
    if not isinstance(coefficients, dict) or set(coefficients) != set(MODEL_COEFFICIENT_FIELDS):
        raise ValueError("Unvollständige Modellkoeffizienten für die Neuberechnung.")
    config = replace(
        configuration, **{name: finite_number(value, name) for name, value in coefficients.items()}
    )
    config.validate()
    return config


def setpoint(value, name):
    low, high, _ = LIMITS[name]
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name}: ganzzahliger SPS-Wert von {low} bis {high} erforderlich.")
    return value


@dataclass(frozen=True)
class FeatureContext:
    configuration: ModelConfiguration | None
    mass_kg: float
    inertia_axis_kg_m2: float
    delta_h_m: float
    lever_arm_m: float
    area_eff_m2: float
    target_angle_deg: float
    offset_mm: float
    conveyor_speed_mm_per_sec: float
    delay_ms: float
    material_fill: Callable[[], tuple[float, ...]] | None = None
    fixed_setup: Callable[..., "FeatureContext"] | None = None
    rotation_axis: str | None = None
    geometry: tuple[float, ...] | None = None

    def axis_values(self):
        if self.rotation_axis not in ROTATION_AXES:
            raise ValueError("Eindeutige Kippachse für den Merkmalsatz fehlt.")
        return tuple(float(self.rotation_axis == axis) for axis in ROTATION_AXES)

    def fill_values(self, *, legacy=False):
        if self.material_fill is None:
            raise ValueError("STL oder Ausgangspose für das Geometriemodell fehlt.")
        return self.material_fill(legacy=True) if legacy else self.material_fill()

    def geometry_values(self):
        geometry = self.geometry
        if geometry is None and self.fixed_setup is not None:
            geometry = self.fixed_setup().geometry
        if geometry is None:
            raise ValueError("STL oder Ausgangspose für die Bauteilabmessungen fehlt.")
        return tuple(
            finite_number(value, name)
            for value, (name, _) in zip(geometry, GEOMETRY_FEATURES, strict=True)
        )

    def __post_init__(self):
        for name, _ in _CONTEXT_FEATURES:
            finite_number(getattr(self, name), name)

    def _pressure_configuration(self):
        if self.configuration is None:
            raise ValueError("Konfiguration für die analytische Druckberechnung fehlt.")
        return self.configuration

    def analytical_gauge(self, duration_ms):
        """Re-evaluate the reference for this pulse using the common pressure model."""
        return (
            AnalyticalPressureModel()
            .predict(
                SimpleNamespace(mass_kg=self.mass_kg),
                SimpleNamespace(
                    inertia_axis_kg_m2=self.inertia_axis_kg_m2, delta_h_m=self.delta_h_m
                ),
                SimpleNamespace(
                    lever_arm_m=self.lever_arm_m,
                    area_eff_m2=self.area_eff_m2,
                    offset_m=self.offset_mm / 1000,
                ),
                setpoint(duration_ms, "pulse_duration_ms"),
                self._pressure_configuration(),
            )
            .gauge_pa
            / 100
        )

    def row_without_analytical_pressure(self, pressure_mbar, duration_ms):
        return (
            setpoint(pressure_mbar, "pressure_mbar"),
            setpoint(duration_ms, "pulse_duration_ms"),
            *(getattr(self, name) for name, _ in _CONTEXT_FEATURES),
        )

    def row(self, pressure_mbar, duration_ms, analytical_gauge_mbar):
        pressure, duration, *setup = self.row_without_analytical_pressure(
            pressure_mbar, duration_ms
        )
        return (
            pressure,
            duration,
            finite_number(analytical_gauge_mbar, "analytical_gauge_mbar"),
            *setup,
        )

    def reference_sps_mbar(self, analytical_gauge_mbar):
        configuration = self._pressure_configuration()
        return (
            scale_pressure(
                analytical_gauge_mbar * 100,
                configuration.pressure_scale_a,
                configuration.pressure_scale_b_pa,
            ).gauge_pa
            / 100
        )


def context_for_candidate(
    analysis, candidate, configuration, parameters, *, source_quaternion=None
):
    """Use the same rounded offset and selected setup as a campaign."""
    if candidate.mechanics is None:
        raise ValueError("Dem Kandidaten fehlen die analytischen Kippdaten.")
    offset = candidate_setup_offset(candidate)
    parameters = validate_parameters(parameters)
    array = parameters["arrays"][candidate.mount.array_index - 1]
    array["offset_mm"] = offset
    array["nozzles_enabled"] = [i in candidate.impact.active_nozzles for i in range(1, 7)]
    return FeatureContext(
        configuration,
        analysis.material.mass_kg,
        candidate.mechanics.inertia_axis_kg_m2,
        candidate.mechanics.delta_h_m,
        candidate.impact.lever_arm_m,
        candidate.impact.area_eff_m2,
        abs(candidate.turn.signed_angle_deg),
        offset,
        parameters["conveyor_speed_mm_per_sec"],
        array["delay_ms"],
        partial(
            material_fills, analysis, source_quaternion, candidate.mount.normal_axis, candidate.turn
        )
        if source_quaternion is not None
        else None,
        partial(
            context_for_fixed_setup,
            analysis,
            source_quaternion,
            candidate.turn,
            candidate.mount,
            configuration,
            parameters,
        )
        if source_quaternion is not None
        else None,
        rotation_axis=candidate.turn.axis,
    )


def context_for_fixed_setup(
    analysis,
    source_quaternion,
    turn,
    mount,
    configuration,
    parameters,
    *,
    coefficients=None,
    setup_method=FIXED_SETUP_METHOD,
):
    """Reconstruct physics for the given SPS offset and activated nozzles."""
    if setup_method not in (FIXED_SETUP_METHOD, LEGACY_FIXED_SETUP_METHOD):
        raise ValueError("Unbekannte analytische Berechnungsgrundlage des ML-Modells.")
    config = (
        configuration
        if coefficients is None
        else with_model_coefficients(configuration, coefficients)
    )
    config.validate()
    parameters = validate_parameters(parameters)
    array = parameters["arrays"][mount.array_index - 1]
    active = tuple(i for i, enabled in enumerate(array["nozzles_enabled"], 1) if enabled)
    body = orient_body(analysis, {"source_quaternion_xyzw": source_quaternion})
    mechanics = tipping_mechanics(body, turn, mount, config)
    impact = AutomaticOffsetEstimator().at_offset(
        body,
        turn,
        mount,
        mechanics,
        config,
        array["offset_mm"] / 1000,
        active,
        legacy_cylinder_only=setup_method == LEGACY_FIXED_SETUP_METHOD,
    )
    return FeatureContext(
        config,
        body.mass_kg,
        mechanics.inertia_axis_kg_m2,
        mechanics.delta_h_m,
        impact.lever_arm_m,
        impact.area_eff_m2,
        abs(turn.signed_angle_deg),
        array["offset_mm"],
        parameters["conveyor_speed_mm_per_sec"],
        array["delay_ms"],
        partial(material_fills, analysis, source_quaternion, mount.normal_axis, turn),
        partial(
            context_for_fixed_setup,
            analysis,
            source_quaternion,
            turn,
            mount,
            configuration,
            parameters,
            setup_method=setup_method,
        ),
        rotation_axis=turn.axis,
        geometry=geometry_features(body, mechanics),
    )


def _snapshot_configuration(snapshot):
    raw_config = dict(snapshot["configuration"])
    # These fields affect the pressure formula. An absent value cannot be inferred
    # from the current defaults, which may differ from the recorded setup.
    for name in (
        "drag_coefficient",
        "concentricity_coefficient",
        "mesh_coefficient",
        "ambient_pa",
        "kappa",
        "diameter_m",
        "distance_m",
        "spread_angle_deg",
        "gravity_m_s2",
    ):
        finite_number(raw_config.get(name), name)
    # Mounts are not inputs to the pressure formula. The training archive reader
    # resolves the band normal independently from recorded mounting evidence.
    if "mounts" in raw_config:
        raw_config["mounts"] = tuple(NozzleMount(**item) for item in raw_config["mounts"])
    return ModelConfiguration(**raw_config)


def context_from_snapshot(
    snapshot, parameters, array_index, *, target_angle_deg=None, feature_version=FEATURE_VERSION
):
    configuration = None
    if feature_version not in NO_ANALYTICAL_PRESSURE_VERSIONS:
        configuration = _snapshot_configuration(snapshot)
    candidate = snapshot["candidate"]
    mechanics, impact = candidate["mechanics"], candidate["impact"]
    array = parameters["arrays"][array_index - 1]
    return FeatureContext(
        configuration,
        snapshot["material"]["mass_kg"],
        mechanics["inertia_axis_kg_m2"],
        mechanics["delta_h_m"],
        impact["lever_arm_m"],
        impact["area_eff_m2"],
        abs(
            finite_number(
                (candidate.get("turn") or {}).get("signed_angle_deg", target_angle_deg),
                "target_angle_deg",
            )
        ),
        array["offset_mm"],
        parameters["conveyor_speed_mm_per_sec"],
        array["delay_ms"],
        rotation_axis=(candidate.get("turn") or {}).get("axis"),
    )
