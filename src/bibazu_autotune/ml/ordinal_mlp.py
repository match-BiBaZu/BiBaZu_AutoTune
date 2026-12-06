"""A neural network with a cumulative logit output for the ordered flip classes."""

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from .artifacts import FLIP_CLASSES


def _log_probabilities(score, cutoff, gap=None):
    lower = cutoff - score
    if gap is None:
        return np.column_stack((log_expit(lower), log_expit(-lower)))
    upper = lower + gap
    # Factor the difference of the two sigmoids to avoid cancellation in either tail.
    middle = log_expit(upper) + log_expit(-lower) + np.log(-np.expm1(-gap))
    return np.column_stack((log_expit(lower), middle, log_expit(-upper)))


def _likelihood_gradient(score, ranks, cutoff, gap=None):
    """Differentiate the negative log likelihood by score and mean loss by gap."""
    lower = cutoff - score
    if gap is None:
        return np.where(ranks == 0, expit(-lower), -expit(lower)), np.empty(0)
    upper = lower + gap
    middle = ranks == 1
    last = ranks == 2
    upper_gradient = last * expit(upper) - middle * expit(-upper)
    lower_gradient = middle * expit(lower) - (ranks == 0) * expit(-lower)
    gap_factor = np.exp(-gap) / (-np.expm1(-gap))
    gap_gradient = upper_gradient.mean() - middle.mean() * gap_factor
    return -(lower_gradient + upper_gradient), np.array([gap_gradient])


class OrdinalMLPClassifier(ClassifierMixin, BaseEstimator):
    """Learn a shared nonlinear score and ordered cutoffs for the observed classes."""

    def __init__(self, *, hidden_units=16, alpha=0.01, max_iter=500, random_state=0):
        self.hidden_units = hidden_units
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        observed = set(y)
        if not observed.issubset(FLIP_CLASSES) or "flipped" not in observed or len(observed) < 2:
            raise ValueError("Das Flipmodell benötigt Flips und mindestens eine Gegenklasse.")
        classes = np.array([label for label in FLIP_CLASSES if label in observed])
        ranks = np.argmax(y[:, None] == classes, axis=1)
        rows = np.arange(len(y))

        # Include the hidden biases in the input matrix. The cutoffs supply the output bias.
        inputs = np.column_stack((X, np.ones(len(X))))
        weight_shape = (inputs.shape[1], self.hidden_units)
        input_weight_count = inputs.shape[1] * self.hidden_units
        weight_count = input_weight_count + self.hidden_units

        def loss_and_gradient(parameters):
            weights = parameters[:weight_count]
            input_weights = weights[:input_weight_count].reshape(weight_shape)
            output_weights = weights[input_weight_count:]
            cutoffs = parameters[weight_count:]
            hidden = np.tanh(inputs @ input_weights)
            score = hidden @ output_weights
            log_probability = _log_probabilities(score, *cutoffs)[rows, ranks]
            loss = -log_probability.mean() + 0.5 * self.alpha * (weights @ weights)

            score_gradient, gap_gradient = _likelihood_gradient(score, ranks, *cutoffs)
            score_gradient /= len(y)
            hidden_gradient = (1 - hidden**2) * score_gradient[:, None] * output_weights
            weight_gradient = np.r_[(inputs.T @ hidden_gradient).ravel(), hidden.T @ score_gradient]
            weight_gradient += self.alpha * weights
            return loss, np.r_[weight_gradient, -score_gradient.sum(), gap_gradient]

        rng = check_random_state(self.random_state)
        initial_input = rng.normal(size=input_weight_count) / np.sqrt(inputs.shape[1])
        initial_output = rng.normal(size=self.hidden_units) / np.sqrt(self.hidden_units)
        fractions = np.cumsum(np.bincount(ranks))[:-1] / len(y)
        thresholds = logit(fractions)
        initial_cutoffs = np.r_[thresholds[0], np.diff(thresholds)]
        bounds = [(None, None)] * (weight_count + 1) + [(1e-4, None)] * (len(classes) - 2)
        optimum = minimize(
            loss_and_gradient,
            np.r_[initial_input, initial_output, initial_cutoffs],
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.max_iter},
        )
        if not np.isfinite(optimum.fun) or not np.isfinite(optimum.x).all():
            raise ValueError("Das ordinale MLP konnte nicht angepasst werden.")
        if not optimum.success:
            warnings.warn(f"Ordinales MLP: {optimum.message}", ConvergenceWarning, stacklevel=2)

        self.classes_ = classes
        self.input_weights_ = optimum.x[:input_weight_count].reshape(weight_shape)
        self.output_weights_ = optimum.x[input_weight_count:weight_count]
        self.cutoffs_ = optimum.x[weight_count:]
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "classes_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        hidden = np.tanh(X @ self.input_weights_[:-1] + self.input_weights_[-1])
        score = hidden @ self.output_weights_
        return np.exp(_log_probabilities(score, *self.cutoffs_))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
