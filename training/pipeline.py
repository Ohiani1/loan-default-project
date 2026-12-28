"""Build one sklearn Pipeline per model, with all preprocessing inside it.

Imputation, scaling and encoding are fitted by Pipeline.fit, so in each
cross-validation fold they only ever see that fold's training rows. Only
library classes are used, so a saved model loads without this package.
"""

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from training.schema import CATEGORICAL, NUMERIC

LOG_COLUMNS = ["revenue", "loan_amnt"]
PLAIN_COLUMNS = [c for c in NUMERIC if c not in LOG_COLUMNS]

ESTIMATORS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "lightgbm": LGBMClassifier,
}


def build_preprocessor() -> ColumnTransformer:
    log_numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=100,
        sparse_output=False,
        dtype=np.float32,
    )
    return ColumnTransformer(
        [
            ("log_numeric", log_numeric, LOG_COLUMNS),
            ("numeric", numeric, PLAIN_COLUMNS),
            ("categorical", categorical, list(CATEGORICAL)),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_pipeline(model_cfg: dict, seed: int) -> Pipeline:
    kind = model_cfg["type"]
    params = dict(model_cfg.get("params") or {})
    params["random_state"] = seed
    if kind in ("random_forest", "lightgbm"):
        params["n_jobs"] = -1
    if kind == "lightgbm":
        params |= {"verbose": -1, "deterministic": True, "force_row_wise": True}
    return Pipeline([("preprocess", build_preprocessor()), ("model", ESTIMATORS[kind](**params))])
