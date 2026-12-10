"""Verify the residual prior, serialization and the normalized SPS raster."""

import numpy as np
import pytest

from bibazu_autotune.analytical_model import ModelConfiguration
from bibazu_autotune.ml.artifacts import (
    FLIP_CLASSES,
    RESIDUAL_GP_MODEL_KIND,
    load_model,
    save_model,
)
from bibazu_autotune.ml.features import RESIDUAL_FILL_VERSION, RESIDUAL_VERSION, FeatureContext
from bibazu_autotune.ml.grid_heatmap import point_summary
from bibazu_autotune.ml.search import GridRange, score_grid


@pytest.fixture
def residual_ml():
    pytest.importorskip("sklearn")
    pytest.importorskip("skops")
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        yield


@pytest.fixture
def context(monkeypatch):
    context = FeatureContext(
        ModelConfiguration(pressure_scale_a=2, pressure_scale_b_pa=-50_000),
        mass_kg=0.025,
        inertia_axis_kg_m2=1e-5,
        delta_h_m=0.007,
        lever_arm_m=0.020,
        area_eff_m2=1e-5,
        target_angle_deg=180,
        offset_mm=20,
        conveyor_speed_mm_per_sec=50,
        delay_ms=10,
    )
    monkeypatch.setattr(
        FeatureContext, "analytical_gauge", lambda _context, duration: 100_000 / duration
    )
    return context


def residual_rows(context, pressures, duration=100):
    gauge = context.analytical_gauge(duration)
    reference = context.reference_sps_mbar(gauge)
    return np.asarray([context.row(int(p), duration, gauge) + (reference,) for p in pressures])


def test_three_class_raster_keeps_two_windows_and_learns_overflip(residual_ml, context, tmp_path):
    from bibazu_autotune.ml.residual_learning.gaussian_process import (
        ResidualGaussianProcessClassifier,
        physical_probabilities,
    )

    pressure = np.repeat(np.arange(500, 5501, 100), 3)
    features = residual_rows(context, pressure)
    assert features[0, -1] == 1500
    labels = np.select(
        [
            ((2200 <= pressure) & (pressure <= 2800)) | ((3900 <= pressure) & (pressure <= 4600)),
            pressure >= 4800,
        ],
        ["flipped", "overflipped"],
        default="not_flipped",
    )
    prior = physical_probabilities(np.array([500, 1500, 5500]), 1500, FLIP_CLASSES)
    np.testing.assert_allclose(prior[1], [0.50, 0.49, 0.01])
    assert np.all(np.diff(prior[:, 0]) < 0)
    estimator = ResidualGaussianProcessClassifier().fit(features, labels)
    artifact = save_model(
        estimator,
        {
            "name": "Residual-GP",
            "part_groups": ["fixture"],
            "validation": {"status": "unvalidated"},
            "feature_bounds": np.column_stack(
                (features.min(axis=0), features.max(axis=0))
            ).tolist(),
        },
        tmp_path,
        model_kind=RESIDUAL_GP_MODEL_KIND,
        feature_version=RESIDUAL_VERSION,
    )
    model = load_model(artifact)
    np.testing.assert_allclose(model.probabilities(features), estimator.predict_proba(features))
    grid = score_grid(model, context, GridRange(500, 5500, 50), GridRange(100, 100, 1))
    by_pressure = {point.pressure_mbar: point for point in grid}
    dense_pressure = np.arange(500, 5501, 50)
    mask = [by_pressure[p].flip_probability >= 0.5 for p in dense_pressure]
    transitions = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    assert len(transitions) == 2
    for (first, end), midpoint in zip(transitions, (2500, 4300), strict=True):
        assert dense_pressure[first] < midpoint < dense_pressure[end - 1]
    assert not mask[np.searchsorted(dense_pressure, 3300)]
    high_pressure = by_pressure[5200].probabilities["overflipped"]
    assert high_pressure > 0.5
    assert high_pressure - by_pressure[1500].probabilities["overflipped"] > 0.3
    assert "1500.00 mbar SPS" in point_summary(by_pressure[1500])


@pytest.mark.parametrize("classes", [FLIP_CLASSES[:2], FLIP_CLASSES[1:]])
def test_binary_residual_probit_with_observed_classes(residual_ml, context, classes):
    from bibazu_autotune.ml.residual_learning.gaussian_process import (
        ResidualGaussianProcessClassifier,
        physical_probabilities,
    )

    pressure = np.arange(900, 4201, 100)
    features = residual_rows(context, pressure)
    labels = np.where(pressure < 2400, classes[0], classes[1])
    prior = physical_probabilities(pressure, 1500, classes)
    if "not_flipped" in classes:
        assert prior[pressure == 1500, 1] == pytest.approx(0.5)
        assert np.all(np.diff(prior[:, 1]) > 0)
    else:
        np.testing.assert_allclose(prior, 0.5)
    model = ResidualGaussianProcessClassifier().fit(features, labels)
    assert tuple(model.classes_) == classes
    np.testing.assert_allclose(model.predict_proba(features).sum(axis=1), 1)
    assert tuple(model.predict(features[[2, -3]])) == classes


@pytest.mark.parametrize(
    "classes,version,weight",
    [
        (FLIP_CLASSES, RESIDUAL_VERSION, 1),
        (FLIP_CLASSES, RESIDUAL_VERSION, 0.5),
        (FLIP_CLASSES[:2], RESIDUAL_FILL_VERSION, 0),
        (FLIP_CLASSES[1:], RESIDUAL_VERSION, 0.5),
    ],
)
def test_residual_mlp_learns_corrections_to_weighted_prior(
    residual_ml, context, classes, version, weight
):
    from bibazu_autotune.ml.residual_learning.neural_network import ResidualMLPClassifier
    from bibazu_autotune.ml.residual_learning.prior import physical_probabilities

    pressures = np.arange(500, 5501, 100)
    features = residual_rows(context, pressures)
    if version == RESIDUAL_FILL_VERSION:
        features = np.column_stack((features[:, :-1], np.ones((len(features), 8)), features[:, -1]))
    thresholds = (2200, 4200) if len(classes) == 3 else (2200,)
    labels = np.asarray(classes)[np.digitize(pressures, thresholds)]
    model = ResidualMLPClassifier(prior_weight=weight).fit(features, labels)
    assert tuple(model.classes_) == classes
    np.testing.assert_array_equal(model.predict(features[[0, -1]]), labels[[0, -1]])
    assert model.weights_[0].shape[1] == 32
    assert model.weights_[1].shape[1] == 16
    np.testing.assert_allclose(model.predict_proba(features).sum(axis=1), 1)

    model.weights_[-1].fill(0)
    prior = physical_probabilities(pressures, features[:, -1], classes) ** weight
    expected = prior / prior.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(model.predict_proba(features), expected)
