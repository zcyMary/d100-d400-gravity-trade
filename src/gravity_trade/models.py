"""Estimator pipelines for Gaussian gravity and boosted trees."""

from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from gravity_trade.gaussian import GaussianElasticNet
from gravity_trade.preprocessing import CATEGORICAL, CORE

SEED = 42


def pipeline(
    name: str, features: list[str], constrained: bool = False, **params: object
) -> Pipeline:
    """Fit imputation, encoding and scaling within each training fold."""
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
                ["diplo_disagreement"]
                if "diplo_disagreement" in numeric and categorical
                else [],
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
            n_jobs=4,
            random_state=SEED,
            deterministic=True,
            force_col_wise=True,
            max_bin=63,
            monotone_constraints=constraints if constrained else None,
            **params,
        )
    elif name == "OLS":
        estimator = LinearRegression()
    elif name == "PPML":
        estimator = PoissonRegressor(alpha=0.01, max_iter=500, tol=1e-7)
    else:
        estimator = GaussianElasticNet(**params)
    return Pipeline([("features", preprocess), ("estimator", estimator)])
