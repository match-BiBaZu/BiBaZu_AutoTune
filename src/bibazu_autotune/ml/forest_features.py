"""Pressure-relative inputs for tree models using the analytical SPS reference."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from .features import LEGACY_RESIDUAL_FEATURE_WIDTHS, relative_pressure_values


def relative_pressure_features(X):
    return np.asarray(
        [
            relative_pressure_values(pressure, reference)
            for pressure, reference in zip(X[:, 0], X[:, -1], strict=True)
        ],
        dtype=np.float64,
    ).reshape(-1, 2)


class PressureReferenceFeatures(TransformerMixin, BaseEstimator):
    """Use pressure difference and ratio in place of the raw SPS reference column."""

    def fit(self, X, y=None):
        validate_data(self, X, dtype=np.float64)
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        if X.shape[1] in LEGACY_RESIDUAL_FEATURE_WIDTHS:
            return np.column_stack((X[:, :-1], relative_pressure_features(X)))
        return X
