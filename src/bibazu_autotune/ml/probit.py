"""Laplace inference for probit likelihoods with latent interval bounds."""

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import log_ndtr

LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)


def log_interval_probability(lower, upper):
    # Reflect positive intervals into the lower tail to avoid subtracting two CDFs near 1.
    reflect = lower > 0
    log_upper = log_ndtr(np.where(reflect, -lower, upper))
    log_lower = log_ndtr(np.where(reflect, -upper, lower))
    return log_upper + np.log(-np.expm1(log_lower - log_upper))


def laplace_posterior(covariance, lower, upper):
    # Represent the latent values as K @ coefficients to avoid inverting K in Newton's method.
    coefficients = np.zeros(len(lower))
    latent = np.zeros_like(coefficients)
    log_probability = log_interval_probability(lower, upper)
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
            next_log_probability = log_interval_probability(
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

    raise ValueError("Die Laplace-Approximation des Gaußprozesses konvergiert nicht.")


def latent_moments(kernel, X_train, X, coefficients, sqrt_curvature, factor):
    cross_covariance = kernel(X_train, X)
    mean = cross_covariance.T @ coefficients
    projected = solve_triangular(
        factor, sqrt_curvature[:, None] * cross_covariance, lower=True, check_finite=False
    )
    variance = np.maximum(kernel.diag(X) - np.einsum("ij,ij->j", projected, projected), 0)
    return mean, variance
