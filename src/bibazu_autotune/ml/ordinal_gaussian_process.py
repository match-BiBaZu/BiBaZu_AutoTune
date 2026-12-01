"""One latent Gaussian process with ordered probit thresholds for the flip classes."""

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtri
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from .artifacts import FLIP_CLASSES

LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)


def _log_interval_probability(lower, upper):
    # Reflect positive intervals into the lower tail to avoid subtracting two CDFs near 1.
    reflect = lower > 0
    log_upper = log_ndtr(np.where(reflect, -lower, upper))
    log_lower = log_ndtr(np.where(reflect, -upper, lower))
    return log_upper + np.log(-np.expm1(log_lower - log_upper))


def _laplace_posterior(covariance, lower, upper):
    # Represent the latent values as K @ coefficients to avoid inverting K in Newton's method.
    coefficients = np.zeros(len(lower))
    latent = np.zeros_like(coefficients)
    log_probability = _log_interval_probability(lower, upper)
    log_posterior = log_probability.sum()

    for _ in range(50):
        lo, hi = lower - latent, upper - latent
        lo_density = np.exp(-0.5 * lo**2 - LOG_SQRT_2PI - log_probability)
        hi_density = np.exp(-0.5 * hi**2 - LOG_SQRT_2PI - log_probability)
        gradient = lo_density - hi_density
        # Infinite bounds contribute zero to the derivatives of the log likelihood.
        curvature = (
            gradient**2
            - np.where(np.isfinite(lo), lo, 0) * lo_density
            + np.where(np.isfinite(hi), hi, 0) * hi_density
        )
        sqrt_curvature = np.sqrt(np.maximum(curvature, 0))
        scaled_covariance = sqrt_curvature[:, None] * covariance * sqrt_curvature
        scaled_covariance.flat[:: len(lower) + 1] += 1
        factor = cholesky(scaled_covariance, lower=True, check_finite=False)

        # At the mode, coefficients equal the gradient of the log likelihood.
        if np.max(np.abs(gradient - coefficients)) < 1e-6:
            log_evidence = log_posterior - np.log(factor.diagonal()).sum()
            return log_evidence, coefficients, sqrt_curvature, factor

        b = sqrt_curvature**2 * latent + gradient
        update = b - sqrt_curvature * cho_solve(
            (factor, True), sqrt_curvature * (covariance @ b), check_finite=False
        )
        direction = update - coefficients
        latent_direction = covariance @ direction

        step = 1.0
        for _ in range(20):
            next_coefficients = coefficients + step * direction
            next_latent = latent + step * latent_direction
            next_log_probability = _log_interval_probability(
                lower - next_latent, upper - next_latent
            )
            next_log_posterior = next_log_probability.sum() - 0.5 * (
                next_coefficients @ next_latent
            )
            if next_log_posterior >= log_posterior - 1e-10:
                coefficients, latent = next_coefficients, next_latent
                log_probability, log_posterior = next_log_probability, next_log_posterior
                break
            step *= 0.5
        else:
            break

    raise ValueError("Die Laplace-Approximation des ordinalen Gaußprozesses konvergiert nicht.")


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
            mode = _laplace_posterior(kernel(X), bounds[ranks], bounds[ranks + 1])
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
        cross_covariance = self.kernel_(self.X_train_, X)
        mean = cross_covariance.T @ self.coefficients_
        projected = solve_triangular(
            self.factor_,
            self.sqrt_curvature_[:, None] * cross_covariance,
            lower=True,
            check_finite=False,
        )
        variance = np.maximum(self.kernel_.diag(X) - np.einsum("ij,ij->j", projected, projected), 0)
        # Integrate the probit likelihood over the Gaussian predictive distribution.
        bounds = np.r_[-np.inf, self.thresholds_, np.inf]
        z = (bounds[None, :] - mean[:, None]) / np.sqrt(1 + variance[:, None])
        probabilities = np.exp(_log_interval_probability(z[:, :-1], z[:, 1:]))
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]
