"""Shared probability-residual regression and the GP/MLP implementations."""

import warnings
from copy import deepcopy
from numbers import Real

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

from ..artifacts import FLIP_CLASSES
from ..features import LEGACY_RESIDUAL_FEATURE_WIDTHS, RESIDUAL_FEATURE_WIDTHS
from ..fit_progress import optimization_callback
from ..forest_features import relative_pressure_features
from .prior import physical_probabilities, residual_inputs

# Independent of the historical probit/logit models.
DEFAULT_PRIOR_A = 2.0
DEFAULT_PRIOR_B = 1000.0
DEFAULT_PRIOR_C = 1.0
DEFAULT_PRIOR_EPSILON = 0.02
DEFAULT_PRIOR_WEIGHT = 1.0


def base_probabilities(
    pressure,
    reference,
    classes,
    *,
    a=DEFAULT_PRIOR_A,
    b=DEFAULT_PRIOR_B,
    c=DEFAULT_PRIOR_C,
    epsilon=DEFAULT_PRIOR_EPSILON,
    weight=DEFAULT_PRIOR_WEIGHT,
):
    """Construct the prior in observed class order, including both binary cases."""
    if not (
        all(
            isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value)
            for value in (a, b, c, epsilon, weight)
        )
        and a > 0
        and b > 0
        and c > 0
        and 0 <= epsilon <= 1
        and 0 <= weight <= 1
    ):
        raise ValueError("Ungültige Parameter des physikalischen Priors.")
    canonical = tuple(label for label in FLIP_CLASSES if label in classes)
    if len(canonical) != len(classes) or len(canonical) < 2 or "flipped" not in canonical:
        raise ValueError("Ungültige Flipklassen.")
    pressure, reference = np.broadcast_arrays(
        np.asarray(pressure, dtype=float), np.asarray(reference, dtype=float)
    )
    pressure, reference = np.atleast_1d(pressure), np.atleast_1d(reference)
    if pressure.ndim != 1 or not (np.isfinite(pressure).all() and np.isfinite(reference).all()):
        raise ValueError("Ungültige SPS-Druckwerte für den physikalischen Prior.")
    if (a, b, c, epsilon) == (2.0, 1000.0, 1.0, 0.02):
        physical = physical_probabilities(pressure, reference, canonical)
    else:
        z = a * np.tanh((pressure - c * reference) / b)
        crossed = ndtr(z)
        if len(canonical) == 3:
            physical = np.column_stack((ndtr(-z), (1 - epsilon) * crossed, epsilon * crossed))
        elif "not_flipped" in canonical:
            physical = np.column_stack((ndtr(-z), crossed))
        else:
            physical = np.full((len(z), 2), 0.5)
    physical = physical[:, [canonical.index(label) for label in classes]]
    if weight == 1:
        return physical
    return weight * physical + (1 - weight) / len(classes)


def regression_inputs(X):
    """Reuse the residual schema and derive relative pressures only for legacy schemas."""
    inputs = residual_inputs(X)
    if X.shape[1] in LEGACY_RESIDUAL_FEATURE_WIDTHS:
        return np.column_stack((inputs, relative_pressure_features(X)))
    return inputs


def residual_targets(y, classes, base):
    return (np.asarray(y)[:, None] == np.asarray(classes)[None, :]).astype(float) - base


def project_probability_simplex(values):
    """Find the closest nonnegative probability vector with unit sum for each row."""
    sorted_values = np.sort(values, axis=1)[:, ::-1]
    thresholds = (np.cumsum(sorted_values, axis=1) - 1) / np.arange(1, values.shape[1] + 1)
    active = (sorted_values > thresholds).sum(axis=1) - 1
    correction = thresholds[np.arange(len(values)), active]
    return np.maximum(values - correction[:, None], 0)


def reconstruct_probabilities(base, correction):
    correction = np.asarray(correction)
    if correction.shape != base.shape or not np.isfinite(correction).all():
        raise ValueError("Ungültige vorhergesagte Wahrscheinlichkeitsresiduen.")
    probabilities = project_probability_simplex(base + correction)
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1 + 1e-12).any()
        or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Ungültige projizierte Klassenwahrscheinlichkeiten.")
    # Guard the upper bound against floating-point roundoff of an exact vertex.
    return np.minimum(probabilities, 1.0)


class ProbabilityResidualClassifier(ClassifierMixin, BaseEstimator):
    """Common classifier interface for multi-output regressors."""

    _regressor_attribute = "regressor_"

    def __init__(
        self,
        *,
        prior_a=DEFAULT_PRIOR_A,
        prior_b=DEFAULT_PRIOR_B,
        prior_c=DEFAULT_PRIOR_C,
        prior_epsilon=DEFAULT_PRIOR_EPSILON,
        prior_weight=DEFAULT_PRIOR_WEIGHT,
    ):
        self.prior_a = prior_a
        self.prior_b = prior_b
        self.prior_c = prior_c
        self.prior_epsilon = prior_epsilon
        self.prior_weight = prior_weight

    def prior_parameters(self):
        return {
            "a": self.prior_a,
            "b": self.prior_b,
            "c": self.prior_c,
            "epsilon": self.prior_epsilon,
            "weight": self.prior_weight,
        }

    def fitted_prior_parameters(self):
        return self.fitted_prior_

    def _base(self, X, classes, *, parameters=None):
        if parameters is None:
            parameters = self.fitted_prior_parameters()
        return base_probabilities(X[:, 0], X[:, -1], classes, **parameters)

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        if X.shape[1] not in RESIDUAL_FEATURE_WIDTHS:
            raise ValueError("Residual Learning benötigt einen SPS-Referenzdruck je Versuch.")
        observed = set(y)
        if not observed.issubset(FLIP_CLASSES) or "flipped" not in observed or len(observed) < 2:
            raise ValueError("Das Flipmodell benötigt Flips und mindestens eine Gegenklasse.")
        classes = np.array([label for label in FLIP_CLASSES if label in observed])
        prior = self.prior_parameters()
        targets = residual_targets(y, classes, self._base(X, classes, parameters=prior))
        regressor = self._fit_regressor(regression_inputs(X), targets)
        self.classes_ = classes
        self.fitted_prior_ = prior
        self.fitted_parameters_ = deepcopy(self.get_params(deep=False))
        setattr(self, self._regressor_attribute, regressor)
        return self

    def _fit_regressor(self, X, targets):
        return self._make_regressor().fit(X, targets)

    def _prediction_components(self, X):
        check_is_fitted(self, self._regressor_attribute)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        correction = getattr(self, self._regressor_attribute).predict(regression_inputs(X))
        return self._base(X, self.classes_), correction

    def predict_proba(self, X):
        return reconstruct_probabilities(*self._prediction_components(X))

    def predict_proba_with_projection(self, X):
        """Return probabilities and the per-row Euclidean projection distances."""
        base, correction = self._prediction_components(X)
        probabilities = reconstruct_probabilities(base, correction)
        return probabilities, np.linalg.norm(probabilities - (base + correction), axis=1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class ResidualGaussianProcessRegressorClassifier(ProbabilityResidualClassifier):
    """Zero-mean multi-output GP with a common covariance and observation noise."""

    def __init__(
        self,
        *,
        constant_value=1.0,
        constant_bounds=(0.01, 100),
        length_scale=1.0,
        length_scale_bounds=(0.01, 100),
        noise_variance=0.1,
        jitter=1e-8,
        optimizer="fmin_l_bfgs_b",
        n_restarts_optimizer=0,
        random_state=0,
        prior_a=DEFAULT_PRIOR_A,
        prior_b=DEFAULT_PRIOR_B,
        prior_c=DEFAULT_PRIOR_C,
        prior_epsilon=DEFAULT_PRIOR_EPSILON,
        prior_weight=DEFAULT_PRIOR_WEIGHT,
    ):
        super().__init__(
            prior_a=prior_a,
            prior_b=prior_b,
            prior_c=prior_c,
            prior_epsilon=prior_epsilon,
            prior_weight=prior_weight,
        )
        self.constant_value = constant_value
        self.constant_bounds = constant_bounds
        self.length_scale = length_scale
        self.length_scale_bounds = length_scale_bounds
        self.noise_variance = noise_variance
        self.jitter = jitter
        self.optimizer = optimizer
        self.n_restarts_optimizer = n_restarts_optimizer
        self.random_state = random_state

    def _make_regressor(self):
        if not (
            np.isfinite([self.noise_variance, self.jitter]).all()
            and self.noise_variance > 0
            and self.jitter >= 0
        ):
            raise ValueError("Der Residual-GP benötigt eine positive Beobachtungsvarianz.")
        kernel = ConstantKernel(self.constant_value, self.constant_bounds) * RBF(
            self.length_scale, self.length_scale_bounds
        )
        return make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                kernel=kernel,
                alpha=self.noise_variance + self.jitter,
                optimizer=self.optimizer,
                n_restarts_optimizer=self.n_restarts_optimizer,
                random_state=self.random_state,
                normalize_y=False,
            ),
        )

    def _fit_regressor(self, X, targets):
        pipeline = self._make_regressor()
        gp = pipeline[-1]
        callback = (
            optimization_callback("Gemeinsamer Residual-Kernel")
            if self.optimizer == "fmin_l_bfgs_b"
            else None
        )
        if callback is None:
            return pipeline.fit(X, targets)

        def optimizer(objective, initial_theta, bounds):
            result = minimize(
                objective,
                initial_theta,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                callback=callback,
            )
            if not result.success:
                warnings.warn(f"L-BFGS-B: {result.message}", ConvergenceWarning, stacklevel=2)
            return result.x, result.fun

        gp.optimizer = optimizer
        try:
            return pipeline.fit(X, targets)
        finally:
            gp.optimizer = self.optimizer


class ResidualMLPRegressorClassifier(ProbabilityResidualClassifier):
    """Multi-output squared-error network with an identity output layer."""

    def __init__(
        self,
        *,
        hidden_layer_sizes=(32, 16),
        alpha=10.0,
        activation="tanh",
        solver="lbfgs",
        max_iter=2000,
        max_fun=15000,
        tol=1e-4,
        random_state=0,
        prior_a=DEFAULT_PRIOR_A,
        prior_b=DEFAULT_PRIOR_B,
        prior_c=DEFAULT_PRIOR_C,
        prior_epsilon=DEFAULT_PRIOR_EPSILON,
        prior_weight=DEFAULT_PRIOR_WEIGHT,
    ):
        super().__init__(
            prior_a=prior_a,
            prior_b=prior_b,
            prior_c=prior_c,
            prior_epsilon=prior_epsilon,
            prior_weight=prior_weight,
        )
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.activation = activation
        self.solver = solver
        self.max_iter = max_iter
        self.max_fun = max_fun
        self.tol = tol
        self.random_state = random_state

    def _make_regressor(self):
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=self.hidden_layer_sizes,
                loss="squared_error",
                activation=self.activation,
                solver=self.solver,
                alpha=self.alpha,
                max_iter=self.max_iter,
                max_fun=self.max_fun,
                tol=self.tol,
                random_state=self.random_state,
            ),
        )
