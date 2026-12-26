"""Synthetic tests for the unified probability-residual classifiers."""

# ruff: noqa: E402

import json

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("skops")
from scipy.special import ndtr
from sklearn.base import clone, is_classifier
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits

from bibazu_autotune.analytical_model import ModelConfiguration
from bibazu_autotune.ml.artifacts import (
    FLIP_CLASSES,
    FLIP_MODEL_LABELS,
    RESIDUAL_GPR_MODEL_KIND,
    RESIDUAL_MLPR_MODEL_KIND,
    RESIDUAL_RF_MODEL_KIND,
    load_model,
    save_model,
)
from bibazu_autotune.ml.features import (
    AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
    FeatureContext,
    feature_list,
    relative_pressure_values,
)
from bibazu_autotune.ml.fit_progress import observe_fit
from bibazu_autotune.ml.grid_heatmap import point_summary
from bibazu_autotune.ml.model_catalog import read_catalog
from bibazu_autotune.ml.residual_learning.prior import physical_probabilities, residual_inputs
from bibazu_autotune.ml.residual_learning.probability_regression import (
    ResidualGaussianProcessRegressorClassifier,
    ResidualMLPRegressorClassifier,
    base_probabilities,
    project_probability_simplex,
    reconstruct_probabilities,
    regression_inputs,
    residual_targets,
)
from bibazu_autotune.ml.residual_learning.random_forest import ResidualRandomForestClassifier
from bibazu_autotune.ml.search import GridRange, score_grid

VERSION = AXIS_RESIDUAL_GEOMETRY_FILL_VERSION
MODELS = [
    (RESIDUAL_GPR_MODEL_KIND, ResidualGaussianProcessRegressorClassifier),
    (RESIDUAL_MLPR_MODEL_KIND, ResidualMLPRegressorClassifier),
    (RESIDUAL_RF_MODEL_KIND, ResidualRandomForestClassifier),
]


@pytest.fixture(autouse=True)
def limit_threads():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture
def context(monkeypatch):
    monkeypatch.setattr(FeatureContext, "analytical_gauge", lambda _context, _duration: 2000)
    return FeatureContext(
        ModelConfiguration(pressure_scale_a=1, pressure_scale_b_pa=0),
        mass_kg=0.025,
        inertia_axis_kg_m2=1e-5,
        delta_h_m=0.007,
        lever_arm_m=0.02,
        area_eff_m2=1e-5,
        target_angle_deg=180,
        offset_mm=20,
        conveyor_speed_mm_per_sec=50,
        delay_ms=10,
        material_fill=lambda: (0.5,) * 8,
        rotation_axis="x",
        geometry=(20, 30, 40, 20),
    )


def rows(context, classes=FLIP_CLASSES):
    # Each input is repeated with different experimental outcomes.
    reference = context.reference_sps_mbar(2000)
    X = np.array(
        [
            context.row(p, 80, 2000)
            + context.axis_values()
            + context.fill_values()
            + relative_pressure_values(p, reference)
            + context.geometry_values()
            + (reference,)
            for p in (1000, 2000, 3000, 4000)
            for _ in classes
        ]
    )
    return X, np.asarray(classes * 4)


def metadata(X):
    return {
        "name": "Synthetic",
        "part_groups": ["fixture"],
        "validation": {"status": "unvalidated"},
        "feature_bounds": np.column_stack((X.min(axis=0), X.max(axis=0))).tolist(),
    }


@pytest.mark.parametrize("classes", [FLIP_CLASSES, FLIP_CLASSES[:2], FLIP_CLASSES[1:]])
def test_prior_and_residual_targets(classes):
    pressure = np.array([1000, 2000, 3000])
    ref = np.full(3, 2000)
    base = base_probabilities(pressure, ref, classes)
    np.testing.assert_array_equal(base, physical_probabilities(pressure, ref, classes))
    expected_center = [0.50, 0.49, 0.01] if len(classes) == 3 else [0.5, 0.5]
    np.testing.assert_allclose(base[1], expected_center)
    uniform = np.full_like(base, 1 / len(classes))
    np.testing.assert_allclose(base_probabilities(pressure, ref, classes, weight=0), uniform)
    np.testing.assert_allclose(
        base_probabilities(pressure, ref, classes, weight=0.5), 0.5 * (base + uniform)
    )
    labels = np.resize(classes, len(base))
    targets = residual_targets(labels, classes, base)
    np.testing.assert_allclose(targets.sum(axis=1), 0, atol=1e-15)
    np.testing.assert_allclose(reconstruct_probabilities(base, targets), labels[:, None] == classes)
    np.testing.assert_allclose(reconstruct_probabilities(base, np.zeros_like(base)), base)


def test_custom_prior_and_simplex():
    pressure = np.array([1000, 3000, 5000])
    ref = 2000
    z = 3 * np.tanh((pressure - 1.5 * ref) / 500)
    expected = np.column_stack((ndtr(-z), 0.9 * ndtr(z), 0.1 * ndtr(z)))
    np.testing.assert_allclose(
        base_probabilities(pressure, ref, FLIP_CLASSES, a=3, b=500, c=1.5, epsilon=0.1),
        expected,
    )
    np.testing.assert_allclose(expected[1], [0.5, 0.45, 0.05])
    for settings in ({"a": 0}, {"b": 0}, {"c": -1}, {"epsilon": 2}, {"weight": np.nan}):
        with pytest.raises(ValueError, match="Prior"):
            base_probabilities(pressure, ref, FLIP_CLASSES, **settings)
    np.testing.assert_allclose(
        project_probability_simplex(np.array([[-0.1, 0.95, 0.15], [0.5, 0.49, 0.01]])),
        [[0, 0.9, 0.1], [0.5, 0.49, 0.01]],
    )
    with pytest.raises(ValueError, match="residuen"):
        reconstruct_probabilities(expected, np.full_like(expected, np.nan))


@pytest.mark.parametrize("kind,factory", MODELS)
@pytest.mark.parametrize("classes", [FLIP_CLASSES, FLIP_CLASSES[:2], FLIP_CLASSES[1:]])
def test_fit_clone_and_roundtrip(kind, factory, classes, context, tmp_path):
    X, y = rows(context, classes)
    assert X.shape[1] == len(feature_list(VERSION)) == 30
    np.testing.assert_array_equal(regression_inputs(X), residual_inputs(X))
    assert regression_inputs(X).shape[1] == 28
    estimator = factory(prior_a=2.5, prior_b=800, prior_c=1.2, prior_epsilon=0.06, prior_weight=0.7)
    if kind == RESIDUAL_GPR_MODEL_KIND:
        estimator.set_params(noise_variance=0.2)
    elif kind == RESIDUAL_MLPR_MODEL_KIND:
        estimator.set_params(alpha=0.1)
    else:
        estimator.set_params(n_estimators=7, min_samples_leaf=1)
    assert is_classifier(estimator)
    assert clone(estimator).get_params() == estimator.get_params()
    progress = []
    with observe_fit(progress.append):
        estimator.fit(X, y)
    probabilities, distances = estimator.predict_proba_with_projection(X)
    assert tuple(estimator.classes_) == classes
    assert estimator.n_features_in_ == 30
    assert np.isfinite(probabilities).all()
    assert np.all((0 <= probabilities) & (probabilities <= 1))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(estimator.predict(X), estimator.classes_[probabilities.argmax(1)])
    assert np.all(distances >= 0)
    if kind == RESIDUAL_GPR_MODEL_KIND:
        gp = estimator.regressor_[-1]
        assert gp.L_.shape == (len(X), len(X))
        assert gp.alpha_.shape == (len(X), len(classes))
        assert gp.alpha == pytest.approx(0.20000001)
        assert not gp.normalize_y
        assert any("Gemeinsamer Residual-Kernel" in message for message in progress)
        far = X[:1].copy()
        far[:, 0] = 1e6
        np.testing.assert_allclose(estimator.predict_proba(far), estimator._base(far, classes))
    if kind != RESIDUAL_RF_MODEL_KIND:
        assert estimator.regressor_[0].n_features_in_ == 28
        np.testing.assert_allclose(estimator.regressor_[0].mean_, regression_inputs(X).mean(0))
    artifact = save_model(
        estimator, metadata(X), tmp_path, model_kind=kind, feature_version=VERSION
    )
    restored = load_model(artifact)
    [entry] = read_catalog(tmp_path)
    assert entry.path == artifact
    assert entry.kind_label == FLIP_MODEL_LABELS[kind]
    assert restored.estimator.get_params() == estimator.get_params()
    assert restored.metadata["physical_prior"]["c"] == 1.2
    assert restored.metadata["prior_weight"] == 0.7
    np.testing.assert_allclose(restored.probabilities(X), probabilities, rtol=0, atol=1e-15)
    restored.estimator.set_params(prior_weight=0.1)
    np.testing.assert_allclose(restored.probabilities(X), probabilities, rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="erneut trainieren"):
        save_model(
            restored.estimator, metadata(X), tmp_path, model_kind=kind, feature_version=VERSION
        )
    grid = score_grid(restored, context, GridRange(1000, 4000, 1000), GridRange(80, 80, 1))
    assert len(grid) == 4
    assert grid[0].selection_score == max(point.selection_score for point in grid)
    assert "mbar SPS" in point_summary(grid[0])


def test_rf_legacy_artifact_and_predictions(context, tmp_path):
    X, y = rows(context)
    base = physical_probabilities(X[:, 0], X[:, -1], FLIP_CLASSES)
    forest = RandomForestRegressor(
        n_estimators=12,
        min_samples_leaf=5,
        max_features=0.5,
        random_state=0,
        n_jobs=1,
    ).fit(residual_inputs(X), (y[:, None] == FLIP_CLASSES).astype(float) - base)
    expected = project_probability_simplex(base + forest.predict(residual_inputs(X)))
    estimator = ResidualRandomForestClassifier(n_estimators=12).fit(X, y)
    np.testing.assert_allclose(estimator.predict_proba(X), expected, atol=1e-15)
    # Recreate an old serialized state without the subsequently added attributes.
    for name in (
        "prior_a",
        "prior_b",
        "prior_c",
        "prior_epsilon",
        "prior_weight",
        "max_depth",
        "criterion",
        "bootstrap",
        "n_jobs",
        "fitted_prior_",
        "fitted_parameters_",
    ):
        del estimator.__dict__[name]
    artifact = save_model(
        estimator,
        metadata(X),
        tmp_path,
        model_kind=RESIDUAL_RF_MODEL_KIND,
        feature_version=VERSION,
    )
    path = artifact / "metadata.json"
    old_metadata = json.loads(path.read_text(encoding="utf-8"))
    for key in ("physical_prior", "prior_weight", "hyperparameters", "regressor_hyperparameters"):
        old_metadata.pop(key)
    path.write_text(json.dumps(old_metadata), encoding="utf-8")
    restored = load_model(artifact)
    np.testing.assert_allclose(restored.probabilities(X), expected, atol=1e-15)
    np.testing.assert_allclose(clone(restored.estimator).fit(X, y).predict_proba(X), expected)


@pytest.mark.parametrize("kind,factory", MODELS)
def test_two_separated_flip_windows(kind, factory, context):
    pressure = np.repeat(np.arange(1000, 5001, 200), 5)
    reference = context.reference_sps_mbar(2000)
    X = np.array(
        [
            context.row(int(p), 80, 2000)
            + context.axis_values()
            + context.fill_values()
            + relative_pressure_values(p, reference)
            + context.geometry_values()
            + (reference,)
            for p in pressure
        ]
    )
    y = np.where(
        ((1800 <= pressure) & (pressure <= 2400)) | ((3400 <= pressure) & (pressure <= 4000)),
        "flipped",
        "not_flipped",
    )
    estimator = factory()
    if kind == RESIDUAL_MLPR_MODEL_KIND:
        # Approximately the full-data alpha/n ratio on this small synthetic dataset.
        estimator.set_params(alpha=0.1)
    estimator.fit(X, y)
    probabilities = estimator.predict_proba(X)[:, 1]
    assert probabilities[pressure == 2000].mean() > 0.5
    assert probabilities[pressure == 3600].mean() > 0.5
    assert probabilities[pressure == 3000].mean() < 0.5
