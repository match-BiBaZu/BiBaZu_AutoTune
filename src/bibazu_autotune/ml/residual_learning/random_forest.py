"""Random forest regression of the correction to the analytical class probabilities."""

from sklearn.ensemble import RandomForestRegressor

from .probability_regression import (
    DEFAULT_PRIOR_A,
    DEFAULT_PRIOR_B,
    DEFAULT_PRIOR_C,
    DEFAULT_PRIOR_EPSILON,
    DEFAULT_PRIOR_WEIGHT,
    ProbabilityResidualClassifier,
)
from .probability_regression import project_probability_simplex as project_probability_simplex


class ResidualRandomForestClassifier(ProbabilityResidualClassifier):
    """Fit probability residuals of the analytical prior with a multi-output forest."""

    _regressor_attribute = "forest_"

    # Historical artifacts have no prior or explicit sklearn-default attributes.
    # These literal fallbacks are independent of future training defaults.
    prior_a = 2.0
    prior_b = 1000.0
    prior_c = 1.0
    prior_epsilon = 0.02
    prior_weight = 1.0
    max_depth = None
    criterion = "squared_error"
    bootstrap = True
    n_jobs = 1

    def __init__(
        self,
        *,
        n_estimators=300,
        min_samples_leaf=5,
        max_features=0.5,
        max_depth=None,
        random_state=0,
        criterion="squared_error",
        bootstrap=True,
        n_jobs=1,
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
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_depth = max_depth
        self.random_state = random_state
        self.criterion = criterion
        self.bootstrap = bootstrap
        self.n_jobs = n_jobs

    def _make_regressor(self):
        return RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            max_depth=self.max_depth,
            random_state=self.random_state,
            criterion=self.criterion,
            bootstrap=self.bootstrap,
            n_jobs=self.n_jobs,
        )

    def fitted_prior_parameters(self):
        # Loaded forests trained before the configurable prior used these exact values.
        return getattr(
            self, "fitted_prior_", {"a": 2.0, "b": 1000.0, "c": 1.0, "epsilon": 0.02, "weight": 1.0}
        )
