"""One-vs-rest probit Gaussian processes with an analytical prior mean."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

from ..artifacts import FLIP_CLASSES
from ..features import RESIDUAL_FILL_VERSION, RESIDUAL_VERSION, feature_list
from ..probit import laplace_posterior, latent_moments


def physical_probabilities(pressure_mbar, reference_sps_mbar, classes):
    """Map the first-edge prior to the observed final outcome classes in order."""
    z = 2 * np.tanh((pressure_mbar - reference_sps_mbar) / 1000)
    if len(classes) == 3:
        crossed = ndtr(z)
        return np.column_stack((ndtr(-z), 0.98 * crossed, 0.02 * crossed))
    if "not_flipped" in classes:
        return np.column_stack((ndtr(-z), ndtr(z)))
    return np.full((len(z), 2), 0.5)


def _kernel_inputs(X):
    # The gauge pressure and scaled SPS reference are reserved for the physical mean.
    return np.delete(X[:, :-1], 2, axis=1)


def _fit_submodel(kernel, X, positive, prior):
    # With a positive label the interval is (-prior, inf) for the residual.
    lower = np.where(positive, -prior, -np.inf)
    upper = np.where(positive, np.inf, -prior)

    def posterior(theta):
        fitted_kernel = kernel.clone_with_theta(theta)
        covariance = fitted_kernel(X)
        covariance.flat[:: len(X) + 1] += 1e-8
        return fitted_kernel, laplace_posterior(covariance, lower, upper)

    optimum = minimize(
        lambda theta: -posterior(theta)[1][0],
        kernel.theta,
        method="L-BFGS-B",
        bounds=kernel.bounds,
        options={"eps": 1e-5, "ftol": 1e-6, "maxiter": 25},
    )
    if not np.isfinite(optimum.fun) or not np.isfinite(optimum.x).all():
        raise ValueError("Der Residual-Gaußprozess konnte nicht angepasst werden.")
    fitted_kernel, (_, coefficients, sqrt_curvature, factor) = posterior(optimum.x)
    return fitted_kernel, coefficients, sqrt_curvature, factor


class ResidualGaussianProcessClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, *, use_physics_prior=True):
        self.use_physics_prior = use_physics_prior

    def _prior(self, X, classes):
        if self.use_physics_prior:
            return ndtri(physical_probabilities(X[:, 0], X[:, -1], classes))
        return np.zeros((len(X), len(classes)))

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        if X.shape[1] not in (
            len(feature_list(RESIDUAL_VERSION)),
            len(feature_list(RESIDUAL_FILL_VERSION)),
        ):
            raise ValueError("Der Residual-GP benötigt einen SPS-Referenzdruck je Versuch.")
        observed = set(y)
        if not observed.issubset(FLIP_CLASSES) or "flipped" not in observed or len(observed) < 2:
            raise ValueError("Das Flipmodell benötigt Flips und mindestens eine Gegenklasse.")
        classes = np.array([label for label in FLIP_CLASSES if label in observed])
        indices = (
            (classes.tolist().index("flipped"),)
            if len(classes) == 2
            else tuple(range(len(classes)))
        )
        prior = self._prior(X, classes)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(_kernel_inputs(X))
        kernel = ConstantKernel(1.0, (0.01, 100)) * RBF(1.0, (0.1, 100))
        submodels = [_fit_submodel(kernel, X_train, y == classes[i], prior[:, i]) for i in indices]
        self.classes_ = classes
        self.scaler_ = scaler
        self.X_train_ = X_train
        self.class_indices_ = indices
        self.submodels_ = submodels
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "submodels_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        prior = self._prior(X, self.classes_)
        scaled = self.scaler_.transform(_kernel_inputs(X))
        probits = []
        for i, submodel in zip(self.class_indices_, self.submodels_, strict=True):
            kernel, coefficients, sqrt_curvature, factor = submodel
            mean, variance = latent_moments(
                kernel, self.X_train_, scaled, coefficients, sqrt_curvature, factor
            )
            probits.append((prior[:, i] + mean) / np.sqrt(1 + variance))
        if len(probits) == 1:
            sign = 1 if self.classes_[0] == "flipped" else -1
            return np.column_stack((ndtr(sign * probits[0]), ndtr(-sign * probits[0])))
        log_probabilities = log_ndtr(np.column_stack(probits))
        return np.exp(log_probabilities - logsumexp(log_probabilities, axis=1, keepdims=True))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
