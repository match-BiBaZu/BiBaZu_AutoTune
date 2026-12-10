"""Two-hidden-layer MLP that corrects the analytical class logits."""

import warnings
from math import prod
from numbers import Real

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ..artifacts import FLIP_CLASSES
from ..features import RESIDUAL_FILL_VERSION, RESIDUAL_VERSION, feature_list
from .prior import physical_probabilities, residual_inputs


def _hidden_activations(inputs, first, second):
    hidden = np.tanh(inputs @ first[:-1] + first[-1])
    return hidden, np.tanh(hidden @ second[:-1] + second[-1])


def _log_probabilities(activation, output, offset):
    return log_softmax(offset + activation @ output[:-1] + output[-1], axis=1)


class ResidualMLPClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, *, prior_weight=0.5, alpha=0.001, max_iter=2000, random_state=0):
        self.prior_weight = prior_weight
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state

    def _prior_offset(self, features, classes):
        probabilities = physical_probabilities(features[:, 0], features[:, -1], classes)
        return self.prior_weight * np.log(probabilities)

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        if X.shape[1] not in (
            len(feature_list(RESIDUAL_VERSION)),
            len(feature_list(RESIDUAL_FILL_VERSION)),
        ):
            raise ValueError("Das Residual-MLP benötigt einen SPS-Referenzdruck je Versuch.")
        if not isinstance(self.prior_weight, Real) or not 0 <= self.prior_weight <= 1:
            raise ValueError("Das Physikgewicht muss zwischen 0 und 1 liegen.")
        observed = set(y)
        if not observed.issubset(FLIP_CLASSES) or "flipped" not in observed or len(observed) < 2:
            raise ValueError("Das Flipmodell benötigt Flips und mindestens eine Gegenklasse.")

        classes = np.array([label for label in FLIP_CLASSES if label in observed])
        scaler = StandardScaler()
        inputs = scaler.fit_transform(residual_inputs(X))
        offset = self._prior_offset(X, classes)
        rows = np.arange(len(y))
        ranks = np.argmax(y[:, None] == classes, axis=1)
        first_units, second_units = 32, 16
        shapes = (
            (inputs.shape[1] + 1, first_units),
            (first_units + 1, second_units),
            (second_units + 1, len(classes)),
        )
        first_end = prod(shapes[0])
        second_end = first_end + prod(shapes[1])

        def unpack(parameters):
            blocks = np.split(parameters, (first_end, second_end))
            return tuple(block.reshape(shape) for block, shape in zip(blocks, shapes, strict=True))

        def loss_and_gradient(parameters):
            first, second, output = unpack(parameters)
            hidden, activation = _hidden_activations(inputs, first, second)
            log_prob = _log_probabilities(activation, output, offset)
            loss = -log_prob[rows, ranks].mean() + 0.5 * self.alpha * (parameters @ parameters)
            output_gradient = np.exp(log_prob)
            output_gradient[rows, ranks] -= 1
            output_gradient /= len(y)
            second_gradient = (output_gradient @ output[:-1].T) * (1 - activation**2)
            first_gradient = (second_gradient @ second[:-1].T) * (1 - hidden**2)
            gradient = np.concatenate(
                (
                    (inputs.T @ first_gradient).ravel(),
                    first_gradient.sum(axis=0),
                    (hidden.T @ second_gradient).ravel(),
                    second_gradient.sum(axis=0),
                    (activation.T @ output_gradient).ravel(),
                    output_gradient.sum(axis=0),
                )
            )
            return loss, gradient + self.alpha * parameters

        rng = check_random_state(self.random_state)
        initial_hidden = [
            rng.normal(size=prod(shape)) / np.sqrt(shape[0]) for shape in shapes[:2]
        ]
        initial = np.concatenate((*initial_hidden, np.zeros(prod(shapes[2]))))
        optimum = minimize(
            loss_and_gradient,
            initial,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-7},
        )
        if not np.isfinite(optimum.fun) or not np.isfinite(optimum.x).all():
            raise ValueError("Das Residual-MLP konnte nicht angepasst werden.")
        if not optimum.success:
            warnings.warn(f"Residual-MLP: {optimum.message}", ConvergenceWarning, stacklevel=2)

        self.classes_ = classes
        self.scaler_ = scaler
        self.weights_ = unpack(optimum.x)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "weights_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        inputs = self.scaler_.transform(residual_inputs(X))
        first, second, output = self.weights_
        _, activation = _hidden_activations(inputs, first, second)
        offset = self._prior_offset(X, self.classes_)
        return np.exp(_log_probabilities(activation, output, offset))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
