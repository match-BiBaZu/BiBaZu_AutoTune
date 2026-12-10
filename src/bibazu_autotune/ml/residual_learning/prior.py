"""First-edge physics shared by the residual classifiers."""

import numpy as np
from scipy.special import ndtr


def physical_probabilities(pressure_mbar, reference_sps_mbar, classes):
    """Map the first-edge prior to the observed final outcome classes in order."""
    z = 2 * np.tanh((pressure_mbar - reference_sps_mbar) / 1000)
    if len(classes) == 3:
        crossed = ndtr(z)
        return np.column_stack((ndtr(-z), 0.98 * crossed, 0.02 * crossed))
    if "not_flipped" in classes:
        return np.column_stack((ndtr(-z), ndtr(z)))
    return np.full((len(z), 2), 0.5)


def residual_inputs(features):
    # Keep both analytical pressures in the prior. The learned correction sees the setpoint.
    return np.delete(features[:, :-1], 2, axis=1)
