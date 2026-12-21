"""One latent Gaussian process with ordered probit thresholds for the flip classes."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtri
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from .artifacts import FLIP_CLASSES
from .fit_progress import optimization_callback
from .probit import laplace_posterior, latent_moments, log_interval_probability


def _thresholds(parameters):
    if len(parameters) == 1:
        return parameters.copy()
    center, log_width = parameters
    half_width = 0.5 * np.exp(log_width)
    return np.array([center - half_width, center + half_width])


class OrdinalGaussianProcessClassifier(ClassifierMixin, BaseEstimator):
    """Learn one threshold for each gap between observed flip classes."""

    def __init__(self, kernel):
        self.kernel = kernel

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        observed = set(y)
        if not observed.issubset(FLIP_CLASSES) or "flipped" not in observed or len(observed) < 2:
            raise ValueError("Das Flipmodell benötigt Flips und mindestens eine Gegenklasse.")
        classes = np.array([label for label in FLIP_CLASSES if label in observed])
        ranks = np.argmax(y[:, None] == classes, axis=1)
        fractions = (np.cumsum(np.bincount(ranks))[:-1] + 0.5) / (len(ranks) + 1)
        initial_thresholds = ndtri(fractions)
        threshold_parameters = [initial_thresholds.mean()]
        threshold_bounds = [(-8.0, 8.0)]
        if len(classes) == 3:
            threshold_parameters.append(np.log(initial_thresholds[1] - initial_thresholds[0]))
            threshold_bounds.append((np.log(0.01), np.log(16.0)))

        dimensions = self.kernel.n_dims

        def posterior(parameters):
            kernel = self.kernel.clone_with_theta(parameters[:dimensions])
            thresholds = _thresholds(parameters[dimensions:])
            bounds = np.r_[-np.inf, thresholds, np.inf]
            mode = laplace_posterior(kernel(X), bounds[ranks], bounds[ranks + 1])
            return kernel, thresholds, mode

        def negative_log_evidence(parameters):
            return -posterior(parameters)[2][0]

        # Fit the kernel hyperparameters and thresholds jointly using the Laplace evidence.
        optimum = minimize(
            negative_log_evidence,
            np.r_[self.kernel.theta, threshold_parameters],
            method="L-BFGS-B",
            bounds=[*self.kernel.bounds, *threshold_bounds],
            options={"eps": 1e-5, "ftol": 1e-6, "maxiter": 25},
            callback=optimization_callback("Kernel und Klassenschwellen", 25),
        )
        if not np.isfinite(optimum.fun):
            raise ValueError("Der ordinale Gaußprozess konnte nicht angepasst werden.")
        kernel, thresholds, (_, coefficients, sqrt_curvature, factor) = posterior(optimum.x)
        self.classes_ = classes
        self.kernel_ = kernel
        self.thresholds_ = thresholds
        self.X_train_ = X.copy()
        self.coefficients_ = coefficients
        self.sqrt_curvature_ = sqrt_curvature
        self.factor_ = factor
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "factor_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        mean, variance = latent_moments(
            self.kernel_, self.X_train_, X, self.coefficients_, self.sqrt_curvature_, self.factor_
        )
        # Integrate the probit likelihood over the Gaussian predictive distribution.
        bounds = np.r_[-np.inf, self.thresholds_, np.inf]
        z = (bounds[None, :] - mean[:, None]) / np.sqrt(1 + variance[:, None])
        probabilities = np.exp(log_interval_probability(z[:, :-1], z[:, 1:]))
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]
