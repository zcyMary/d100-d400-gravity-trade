"""Estimator pipelines for Gaussian gravity and boosted trees."""

from typing import Any

from glum import GeneralizedLinearRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from gravity_trade.config import CONFIG, SEED
from gravity_trade.feature_engineering import RemotenessTransformer
from gravity_trade.preprocessing import (
    CATEGORICAL,
    CORE,
    MULTILATERAL,
    validate_features,
)


def pipeline(
    name: str, features: list[str], constrained: bool = False, **params: Any
) -> Pipeline:
    """Build an unfitted pipeline for the estimator name and feature subset.

    constrained applies the expected GDP and distance directions to numeric
    LightGBM predictors. params are passed to the final estimator. Imputation,
    remoteness and scaling are fit when the returned pipeline is fit.
    """
    validate_features(features)
    numeric = [feature for feature in features if feature not in CATEGORICAL]
    categorical = [feature for feature in features if feature in CATEGORICAL]
    # Explicit binary flags retain one-hot semantics and a known output order.
    preprocess = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        (
                            "scale",
                            "passthrough" if name == "LGBM" else StandardScaler(),
                        ),
                    ]
                ),
                numeric,
            ),
            (
                "missing",
                MissingIndicator(features="all"),
                [
                    name
                    for name in ("diplo_disagreement", "comrelig")
                    if name in numeric
                ],
            ),
            ("category", OneHotEncoder(handle_unknown="ignore"), categorical),
        ],
        sparse_threshold=1.0,
    )
    if name == "LGBM":
        constraints = [
            1 if col in CORE[:2] else -1 if col == CORE[2] else 0 for col in numeric
        ]
        if constrained and categorical:
            raise ValueError("Constrained experiment requires numeric features.")
        estimator = LGBMRegressor(
            objective="regression",
            verbosity=-1,
            n_jobs=CONFIG["lgbm"]["threads"],
            random_state=SEED,
            deterministic=True,
            force_col_wise=True,
            max_bin=63,
            monotone_constraints=(
                constraints
                + [0]
                * sum(col in numeric for col in ("diplo_disagreement", "comrelig"))
            )
            if constrained
            else None,
            **params,
        )
    elif name == "OLS":
        estimator = LinearRegression()
    elif name == "PPML":
        estimator = PoissonRegressor(alpha=0.01, max_iter=500, tol=1e-7)
    else:
        estimator = GeneralizedLinearRegressor(family="normal", **params)
    remoteness = (
        RemotenessTransformer() if set(features) & set(MULTILATERAL) else "passthrough"
    )
    return Pipeline(
        [("remoteness", remoteness), ("features", preprocess), ("estimator", estimator)]
    )
