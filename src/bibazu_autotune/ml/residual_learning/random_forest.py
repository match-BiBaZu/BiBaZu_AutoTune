"""Random forest regression of the correction to the analytical class probabilities."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.utils.validation import check_is_fitted, validate_data

from ..artifacts import FLIP_CLASSES
from ..features import LEGACY_RESIDUAL_FEATURE_WIDTHS, RESIDUAL_FEATURE_WIDTHS
from ..forest_features import relative_pressure_features
from .prior import physical_probabilities, residual_inputs


def project_probability_simplex(values):
    """Find the closest nonnegative probability vector with unit sum for each row."""
    sorted_values = np.sort(values, axis=1)[:, ::-1]
    thresholds = (np.cumsum(sorted_values, axis=1) - 1) / np.arange(1, values.shape[1] + 1)
    active = (sorted_values > thresholds).sum(axis=1) - 1
    correction = thresholds[np.arange(len(values)), active]
    return np.maximum(values - correction[:, None], 0)


def _forest_inputs(X):
    inputs = residual_inputs(X)
    if X.shape[1] in LEGACY_RESIDUAL_FEATURE_WIDTHS:
        return np.column_stack((inputs, relative_pressure_features(X)))
    return inputs


class ResidualRandomForestClassifier(ClassifierMixin, BaseEstimator):
    """Fit probability residuals of the analytical prior with a multi-output forest."""

    def __init__(self, *, n_estimators=300, min_samples_leaf=5, max_features=0.5, random_state=0):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        if X.shape[1] not in RESIDUAL_FEATURE_WIDTHS:
            raise ValueError(
                "Der Residual Random Forest benötigt einen SPS-Referenzdruck je Versuch."
            )
        observed = set(y)
        if not observed.issubset(FLIP_CLASSES) or "flipped" not in observed or len(observed) < 2:
            raise ValueError("Das Flipmodell benötigt Flips und mindestens eine Gegenklasse.")
        classes = np.array([label for label in FLIP_CLASSES if label in observed])
        prior = physical_probabilities(X[:, 0], X[:, -1], classes)
        residuals = (y[:, None] == classes[None, :]).astype(float) - prior
        forest = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )
        forest.fit(_forest_inputs(X), residuals)
        self.classes_ = classes
        self.forest_ = forest
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "forest_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        prior = physical_probabilities(X[:, 0], X[:, -1], self.classes_)
        correction = self.forest_.predict(_forest_inputs(X))
        return project_probability_simplex(prior + correction)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
