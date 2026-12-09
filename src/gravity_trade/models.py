"""Estimator pipelines for Gaussian gravity and boosted trees."""

from typing import Any

from glum import GeneralizedLinearRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from gravity_trade.config import CONFIG, SEED
from gravity_trade.feature_engineering import RemotenessTransformer
from gravity_trade.preprocessing import (
    CATEGORICAL,
    CORE,
    MULTILATERAL,
    validate_features,
)


def pipeline(
    name: str,
    features: list[str],
    constrained: bool = False,
    n_knots: int = 3,
    **params: Any,
) -> Pipeline:
    """Build an unfitted pipeline for the estimator name and feature subset.

    constrained applies the expected GDP and distance directions to numeric
    LightGBM predictors. params are passed to the final estimator. Imputation,
    remoteness and scaling are fit when the returned pipeline is fit.

    Args:
        name: Model name or source feature key, as applicable.
        features: Names of the predictors to include, in order.
        constrained: Whether to impose LightGBM's expected directional constraints.
        n_knots: Number of quantile knots for each continuous spline input.
        params: Selected hyperparameters for the final estimator.

    Returns:
        An unfitted estimator pipeline with fold-local feature processing.
    """
    validate_features(features, model_name=name)
    if name not in {"LGBM", "GLM", "GLM-linear", "OLS", "PPML"}:
        raise ValueError(f"Unknown model: {name}")
    continuous = {
        *CORE,
        *MULTILATERAL,
        "log_pop_o_lag",
        "log_pop_d_lag",
        "time_gap",
        "diplo_disagreement",
        "comrelig",
    }
    categorical = [
        feature
        for feature in features
        if feature in CATEGORICAL or (name == "GLM" and feature == "year")
    ]
    spline = [
        feature for feature in features if name == "GLM" and feature in continuous
    ]
    missing = [
        feature for feature in ("diplo_disagreement", "comrelig") if feature in features
    ]
    numeric = [
        feature
        for feature in features
        if feature not in categorical and feature not in spline
    ]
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
                "spline",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        (
                            "basis",
                            SplineTransformer(
                                n_knots=n_knots,
                                knots="quantile",
                                degree=3,
                                include_bias=False,
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                spline,
            ),
            (
                "missing",
                MissingIndicator(features="all"),
                missing,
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
        estimator = GeneralizedLinearRegressor(
            family="poisson", alpha=0.01, max_iter=500
        )
    else:
        estimator = GeneralizedLinearRegressor(
            family="normal", gradient_tol=0.001, **params
        )
    remoteness = (
        RemotenessTransformer() if set(features) & set(MULTILATERAL) else "passthrough"
    )
    return Pipeline(
        [("remoteness", remoteness), ("features", preprocess), ("estimator", estimator)]
    )
