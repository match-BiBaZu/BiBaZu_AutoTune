"""Portable flip classifier artifacts and their compatibility checks."""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from .. import model_defaults
from .features import (
    BASE_VERSION_BY_RESIDUAL,
    FEATURE_VERSION,
    FEATURES,
    LEGACY_RESIDUAL_VERSIONS,
    ML_GEOMETRY_FILL_VERSIONS,
    SEMI_PI_GEOMETRY_FILL_VERSIONS,
    feature_list,
)

GP_MODEL_KIND = "gp_physics_classifier"
ORDINAL_GP_MODEL_KIND = "ordinal_gp_physics_classifier"
RANDOM_FOREST_MODEL_KIND = "random_forest_classifier"
DEEP_MLP_MODEL_KIND = "deep_mlp_classifier"
FOUR_LAYER_MLP_MODEL_KIND = "four_layer_mlp_classifier"
ORDINAL_MLP_MODEL_KIND = "ordinal_mlp_classifier"
RESIDUAL_GP_MODEL_KIND = "residual_gp_ovr_classifier"
RESIDUAL_MLP_MODEL_KIND = "residual_mlp_classifier"
RESIDUAL_RF_MODEL_KIND = "residual_rf_classifier"
RESIDUAL_GPR_MODEL_KIND = "residual_gp_regressor_classifier"
RESIDUAL_MLPR_MODEL_KIND = "residual_mlp_regressor_classifier"
PROBABILITY_RESIDUAL_MODEL_KINDS = frozenset(
    (RESIDUAL_GPR_MODEL_KIND, RESIDUAL_MLPR_MODEL_KIND, RESIDUAL_RF_MODEL_KIND)
)
RESIDUAL_MODEL_KINDS = frozenset(
    (RESIDUAL_GP_MODEL_KIND, RESIDUAL_MLP_MODEL_KIND, *PROBABILITY_RESIDUAL_MODEL_KINDS)
)
PHYSICS_INFORMED_FEATURES = "physics_informed_features"
PHYSICS_INFORMED_FEATURES_LABEL = "Physics-Informed Features"
DATA_DRIVEN_FEATURES = "data_driven_features"
DATA_DRIVEN_FEATURES_LABEL = "Reines ML"
SEMI_PI_FEATURES = "semi_physics_informed_features"
SEMI_PI_FEATURES_LABEL = "Semi-PI Features"
RESIDUAL_LEARNING = "residual_learning"
RESIDUAL_LEARNING_LABEL = "Residual Learning"
FLIP_MODEL_LABELS = {
    GP_MODEL_KIND: "Gaußprozess",
    ORDINAL_GP_MODEL_KIND: "Ordinaler Gaußprozess",
    RANDOM_FOREST_MODEL_KIND: "Random Forest",
    DEEP_MLP_MODEL_KIND: "Neuronales Netzwerk (MLP, 2 Schichten)",
    FOUR_LAYER_MLP_MODEL_KIND: "Neuronales Netzwerk (MLP, 4 Schichten)",
    ORDINAL_MLP_MODEL_KIND: "Neuronales Netzwerk (Ordinales MLP)",
    RESIDUAL_GPR_MODEL_KIND: "Residual-Gaußprozess (Regression)",
    RESIDUAL_MLPR_MODEL_KIND: "Residual-MLP (Regression)",
    RESIDUAL_RF_MODEL_KIND: "Residual Random Forest",
    RESIDUAL_GP_MODEL_KIND: "Residual-Gaußprozess (Probit OvR)",
    RESIDUAL_MLP_MODEL_KIND: "Residual-MLP (Logit)",
}
MODEL_APPROACH_BY_KIND = {
    GP_MODEL_KIND: PHYSICS_INFORMED_FEATURES,
    ORDINAL_GP_MODEL_KIND: PHYSICS_INFORMED_FEATURES,
    RANDOM_FOREST_MODEL_KIND: PHYSICS_INFORMED_FEATURES,
    DEEP_MLP_MODEL_KIND: PHYSICS_INFORMED_FEATURES,
    FOUR_LAYER_MLP_MODEL_KIND: PHYSICS_INFORMED_FEATURES,
    ORDINAL_MLP_MODEL_KIND: PHYSICS_INFORMED_FEATURES,
    RESIDUAL_GP_MODEL_KIND: RESIDUAL_LEARNING,
    RESIDUAL_MLP_MODEL_KIND: RESIDUAL_LEARNING,
    RESIDUAL_RF_MODEL_KIND: RESIDUAL_LEARNING,
    RESIDUAL_GPR_MODEL_KIND: RESIDUAL_LEARNING,
    RESIDUAL_MLPR_MODEL_KIND: RESIDUAL_LEARNING,
}
MODEL_APPROACH_LABELS = {
    PHYSICS_INFORMED_FEATURES: PHYSICS_INFORMED_FEATURES_LABEL,
    DATA_DRIVEN_FEATURES: DATA_DRIVEN_FEATURES_LABEL,
    SEMI_PI_FEATURES: SEMI_PI_FEATURES_LABEL,
    RESIDUAL_LEARNING: RESIDUAL_LEARNING_LABEL,
}
FLIP_CLASSES = ("not_flipped", "flipped", "overflipped")
SCHEMA_VERSION = 2
TRAINING_SNAPSHOT_FILENAME = "training_snapshot.npz"
FEATURE_SCHEMA = [{"name": name, "unit": unit} for name, unit in FEATURES]
GP_KERNEL_TYPES = (
    "sklearn.gaussian_process.kernels.ConstantKernel",
    "sklearn.gaussian_process.kernels.Product",
    "sklearn.gaussian_process.kernels.RBF",
)
TRUSTED_TYPES_BY_KIND = {
    GP_MODEL_KIND: (
        "sklearn.gaussian_process._gpc._BinaryGaussianProcessClassifierLaplace",
        *GP_KERNEL_TYPES,
    ),
    ORDINAL_GP_MODEL_KIND: (
        "bibazu_autotune.ml.ordinal_gaussian_process.OrdinalGaussianProcessClassifier",
        *GP_KERNEL_TYPES,
    ),
    RANDOM_FOREST_MODEL_KIND: (
        "sklearn.tree._tree.Tree",
        "bibazu_autotune.ml.forest_features.PressureReferenceFeatures",
    ),
    DEEP_MLP_MODEL_KIND: (),
    FOUR_LAYER_MLP_MODEL_KIND: (),
    ORDINAL_MLP_MODEL_KIND: ("bibazu_autotune.ml.ordinal_mlp.OrdinalMLPClassifier",),
    RESIDUAL_GP_MODEL_KIND: (
        "bibazu_autotune.ml.residual_learning.gaussian_process.ResidualGaussianProcessClassifier",
        *GP_KERNEL_TYPES,
    ),
    RESIDUAL_MLP_MODEL_KIND: (
        "bibazu_autotune.ml.residual_learning.neural_network.ResidualMLPClassifier",
    ),
    RESIDUAL_RF_MODEL_KIND: (
        "sklearn.tree._tree.Tree",
        "bibazu_autotune.ml.residual_learning.random_forest.ResidualRandomForestClassifier",
    ),
    RESIDUAL_GPR_MODEL_KIND: (
        "bibazu_autotune.ml.residual_learning.probability_regression."
        "ResidualGaussianProcessRegressorClassifier",
        *GP_KERNEL_TYPES,
    ),
    RESIDUAL_MLPR_MODEL_KIND: (
        "bibazu_autotune.ml.residual_learning.probability_regression."
        "ResidualMLPRegressorClassifier",
    ),
}


def model_directory():
    return model_defaults.default_path().parent / "ml_models"


def library_versions():
    return {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "skops")}


def read_metadata(directory):
    directory = Path(directory)
    data = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Ungültige Modellmetadaten.")
    for key in ("validation", "external_validation"):
        try:
            report = json.loads((directory / f"{key}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(report, dict) and report.get("status") in ("validated", "unvalidated"):
            data[key] = report
    return data


def model_approach(metadata):
    expected = MODEL_APPROACH_BY_KIND.get(str(metadata.get("model_kind")))
    if expected == PHYSICS_INFORMED_FEATURES:
        version = metadata.get("feature_version")
        if version in ML_GEOMETRY_FILL_VERSIONS:
            expected = DATA_DRIVEN_FEATURES
        elif version in SEMI_PI_GEOMETRY_FILL_VERSIONS:
            expected = SEMI_PI_FEATURES
    # Older artifacts record the classifier and feature schema without an approach field.
    if metadata.get("model_approach", expected) != expected:
        raise ValueError("Modellansatz und Modelltyp passen nicht zusammen.")
    return expected


def model_feature_version(version, model_kind):
    if model_kind in RESIDUAL_MODEL_KINDS or (
        model_kind == RANDOM_FOREST_MODEL_KIND and version in LEGACY_RESIDUAL_VERSIONS
    ):
        return version
    return BASE_VERSION_BY_RESIDUAL.get(version, version)


def _model_features(model_kind, feature_version):
    columns = feature_list(feature_version)
    if model_feature_version(feature_version, model_kind) != feature_version or (
        model_kind in RESIDUAL_MODEL_KINDS and feature_version not in BASE_VERSION_BY_RESIDUAL
    ):
        raise ValueError("Modelltyp und Merkmalsatz passen nicht zusammen.")
    return columns


def _probability_regression_metadata(estimator):
    """Record the constructor settings and the actual sklearn regressor configuration."""
    from sklearn.pipeline import Pipeline

    prior = estimator.fitted_prior_parameters()
    parameters = estimator.get_params(deep=False)
    if (
        prior != estimator.prior_parameters()
        or getattr(estimator, "fitted_parameters_", parameters) != parameters
    ):
        raise ValueError("Residual-Hyperparameter wurden geändert. Bitte erneut trainieren.")
    regressor = getattr(estimator, estimator._regressor_attribute)
    scaler_parameters = None
    if isinstance(regressor, Pipeline):
        scaler_parameters = regressor[0].get_params(deep=False)
        regressor = regressor[-1]
    regression = regressor.get_params(deep=False)
    if "kernel" in regression:
        regression["kernel"] = repr(regression["kernel"])
    details = {
        "physical_prior": {key: value for key, value in prior.items() if key != "weight"},
        "prior_weight": prior["weight"],
        "hyperparameters": parameters,
        "regressor_hyperparameters": regression,
    }
    if hasattr(regressor, "kernel_"):
        details["fitted_kernel"] = {
            "constant_value": float(regressor.kernel_.k1.constant_value),
            "length_scale": float(regressor.kernel_.k2.length_scale),
        }
    if scaler_parameters is not None:
        details["scaler_hyperparameters"] = scaler_parameters
    # Normalize tuples to the JSON representation used by the metadata reader.
    return json.loads(json.dumps(details, allow_nan=False))


def save_model(
    estimator,
    metadata,
    directory=None,
    *,
    model_kind=GP_MODEL_KIND,
    feature_version=FEATURE_VERSION,
    training_snapshot=None,
):
    from skops.io import dump

    if model_kind not in TRUSTED_TYPES_BY_KIND:
        raise ValueError("Dieses Modell wird von AutoTune nicht unterstützt.")
    columns = _model_features(model_kind, feature_version)
    if getattr(estimator, "n_features_in_", None) != len(columns):
        raise ValueError("Eingabebreite des Klassifikators passt nicht zum Merkmalsatz.")
    trained_classes = set(estimator.classes_)
    classes = tuple(label for label in FLIP_CLASSES if label in trained_classes)
    if trained_classes != set(classes) or "flipped" not in classes or len(classes) < 2:
        raise ValueError("Das Flipmodell benötigt Flips und mindestens eine Gegenklasse.")
    directory = Path(directory) if directory is not None else model_directory()
    directory.mkdir(parents=True, exist_ok=True)
    model_id = uuid4().hex
    target = directory / model_id
    # Three-class GP exports also work with readers of the original format.
    legacy_format = (
        model_kind == GP_MODEL_KIND
        and classes == FLIP_CLASSES
        and feature_version == FEATURE_VERSION
    )
    metadata = {
        **metadata,
        "schema_version": 1 if legacy_format else SCHEMA_VERSION,
        "model_kind": model_kind,
        "model_approach": model_approach(
            {"model_kind": model_kind, "feature_version": feature_version}
        ),
        "model_id": model_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_version": feature_version,
        "features": [{"name": name, "unit": unit} for name, unit in columns],
        "classes": classes,
        "libraries": library_versions(),
    }
    if model_kind == RESIDUAL_MLP_MODEL_KIND:
        metadata["prior_weight"] = float(estimator.prior_weight)
    if model_kind in PROBABILITY_RESIDUAL_MODEL_KINDS:
        if not _matches_model_kind(estimator, model_kind):
            raise ValueError("Der Klassifikator passt nicht zum Residualmodell.")
        metadata.update(_probability_regression_metadata(estimator))
    with TemporaryDirectory(prefix=".training-", dir=directory) as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        dump(estimator, bundle / "model.skops")
        if training_snapshot is not None:
            np.savez_compressed(bundle / TRAINING_SNAPSHOT_FILENAME, **training_snapshot)
        (bundle / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        bundle.rename(target)
    return target


@dataclass(frozen=True)
class FlipModel:
    estimator: object
    metadata: dict
    feature_bounds: np.ndarray

    @property
    def feature_version(self):
        return self.metadata["feature_version"]

    @property
    def classes(self):
        return tuple(self.metadata["classes"])

    def probabilities(self, features):
        prediction = self.estimator.predict_proba(features)
        # scikit-learn chooses its own column order.
        classes = list(self.estimator.classes_)
        return prediction[:, [classes.index(label) for label in self.classes]]


def load_model(directory):
    from skops.io import get_untrusted_types, loads

    directory = Path(directory)
    metadata = read_metadata(directory)
    schema_version = metadata.get("schema_version")
    if schema_version not in (1, SCHEMA_VERSION):
        raise ValueError("Unbekanntes Modellformat.")
    model_kind = metadata.get("model_kind")
    if not isinstance(model_kind, str) or model_kind not in TRUSTED_TYPES_BY_KIND:
        raise ValueError("Dieses Modell wird von AutoTune nicht unterstützt.")
    if schema_version == 1 and model_kind != GP_MODEL_KIND:
        raise ValueError("Unbekanntes Modellformat.")
    metadata["model_approach"] = model_approach(metadata)
    columns = _model_features(model_kind, metadata.get("feature_version"))
    if (schema_version == 1 and metadata["feature_version"] != FEATURE_VERSION) or (
        metadata.get("features") != [{"name": name, "unit": unit} for name, unit in columns]
    ):
        raise ValueError("Das Modell verwendet einen anderen Merkmalsatz. Bitte erneut trainieren.")
    if metadata.get("libraries") != library_versions():
        raise ValueError(
            "Die Bibliotheksversionen passen nicht zum Modell. Beide Programme abgleichen "
            "und das Modell erneut trainieren."
        )
    classes = metadata.get("classes")
    if (
        not isinstance(classes, list)
        or "flipped" not in classes
        or len(classes) < 2
        or classes != [label for label in FLIP_CLASSES if label in classes]
        or (schema_version == 1 and classes != list(FLIP_CLASSES))
    ):
        raise ValueError("Ungültige Flipklassen in der Modelldatei.")
    bounds = np.asarray(metadata.get("feature_bounds"), dtype=float)
    if (
        bounds.shape != (len(columns), 2)
        or not np.isfinite(bounds).all()
        or (bounds[:, 0] > bounds[:, 1]).any()
        or not isinstance(metadata.get("part_groups"), list)
        or not isinstance(metadata.get("validation"), dict)
    ):
        raise ValueError("Ungültiger Trainingsbereich oder fehlende Prüfmetadaten.")

    data = (directory / "model.skops").read_bytes()
    untrusted = get_untrusted_types(data=data)
    if set(untrusted).difference(TRUSTED_TYPES_BY_KIND[model_kind]):
        raise ValueError("Die Modelldatei enthält nicht unterstützte Typen.")
    estimator = loads(data, trusted=untrusted)
    if (
        not _matches_model_kind(estimator, model_kind)
        or set(getattr(estimator, "classes_", ())) != set(classes)
        or getattr(estimator, "n_features_in_", None) != len(columns)
    ):
        raise ValueError("Der geladene Klassifikator passt nicht zum Flipmodell.")
    if model_kind == RESIDUAL_MLP_MODEL_KIND:
        weight = metadata.get("prior_weight")
        if (
            type(weight) not in (int, float)
            or not 0 <= weight <= 1
            or weight != estimator.prior_weight
        ):
            raise ValueError("Ungültiges Physikgewicht in der Modelldatei.")
    if model_kind in PROBABILITY_RESIDUAL_MODEL_KINDS:
        # Older RF artifacts predate configuration metadata and use historical defaults.
        if (
            model_kind != RESIDUAL_RF_MODEL_KIND
            or hasattr(estimator, "fitted_prior_")
            or "physical_prior" in metadata
        ):
            expected = _probability_regression_metadata(estimator)
            if any(metadata.get(key) != value for key, value in expected.items()):
                raise ValueError("Residual-Hyperparameter und Modell passen nicht zusammen.")
    return FlipModel(estimator, metadata, bounds)


def _matches_model_kind(estimator, model_kind):
    if model_kind in (RESIDUAL_GPR_MODEL_KIND, RESIDUAL_MLPR_MODEL_KIND):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        from .residual_learning.probability_regression import (
            ResidualGaussianProcessRegressorClassifier,
            ResidualMLPRegressorClassifier,
        )

        expected, regressor_type = {
            RESIDUAL_GPR_MODEL_KIND: (
                ResidualGaussianProcessRegressorClassifier,
                GaussianProcessRegressor,
            ),
            RESIDUAL_MLPR_MODEL_KIND: (ResidualMLPRegressorClassifier, MLPRegressor),
        }[model_kind]
        pipeline = getattr(estimator, "regressor_", None)
        return (
            type(estimator) is expected
            and type(pipeline) is Pipeline
            and len(pipeline.steps) == 2
            and type(pipeline[0]) is StandardScaler
            and type(pipeline[1]) is regressor_type
        )
    if model_kind == RESIDUAL_RF_MODEL_KIND:
        from .residual_learning.random_forest import ResidualRandomForestClassifier

        return type(estimator) is ResidualRandomForestClassifier
    if model_kind == RESIDUAL_MLP_MODEL_KIND:
        from .residual_learning.neural_network import ResidualMLPClassifier

        return type(estimator) is ResidualMLPClassifier

    if model_kind == RESIDUAL_GP_MODEL_KIND:
        from .residual_learning.gaussian_process import ResidualGaussianProcessClassifier

        return type(estimator) is ResidualGaussianProcessClassifier and estimator.use_physics_prior

    if model_kind == RANDOM_FOREST_MODEL_KIND:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline

        from .forest_features import PressureReferenceFeatures

        if type(estimator) is Pipeline:
            if (
                len(estimator.steps) != 2
                or type(estimator.steps[0][1]) is not PressureReferenceFeatures
            ):
                return False
            estimator = estimator.steps[-1][1]
        return (
            type(estimator) is RandomForestClassifier
            and getattr(estimator, "n_outputs_", None) == 1
        )

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if (
        type(estimator) is not Pipeline
        or len(estimator.steps) != 2
        or type(estimator.steps[0][1]) is not StandardScaler
    ):
        return False

    classifier = estimator.steps[1][1]
    if model_kind == GP_MODEL_KIND:
        from sklearn.gaussian_process import GaussianProcessClassifier

        return (
            type(classifier) is GaussianProcessClassifier
            and classifier.multi_class == "one_vs_rest"
        )
    if model_kind == ORDINAL_GP_MODEL_KIND:
        from .ordinal_gaussian_process import OrdinalGaussianProcessClassifier

        return type(classifier) is OrdinalGaussianProcessClassifier
    if model_kind in (DEEP_MLP_MODEL_KIND, FOUR_LAYER_MLP_MODEL_KIND):
        from sklearn.neural_network import MLPClassifier

        return type(classifier) is MLPClassifier

    if model_kind == ORDINAL_MLP_MODEL_KIND:
        from .ordinal_mlp import OrdinalMLPClassifier

        return type(classifier) is OrdinalMLPClassifier

    return False
