"""Tune model pipelines on grouped folds and evaluate frozen holdouts."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    train_test_split,
)

from gravity_trade.evaluation import diagnostics
from gravity_trade.models import SEED, pipeline
from gravity_trade.preprocessing import CONTEXT, CORE, FEATURES, LINKS, POLICIES

GRIDS = {
    "GLM": {"alpha": [0.0001, 0.003, 0.03], "l1_ratio": [0.1, 0.7]},
    "LGBM": [
        {
            "learning_rate": [rate],
            "n_estimators": [trees],
            "num_leaves": [leaves],
            "min_child_weight": [weight],
            "min_child_samples": [80],
        }
        for rate, trees, leaves, weight in (
            (0.08, 300, 31, 1),
            (0.05, 450, 63, 10),
            (0.08, 400, 63, 1),
            (0.06, 500, 127, 10),
            (0.08, 450, 127, 50),
            (0.10, 250, 63, 50),
        )
    ],
}


def estimator_grid(name: str) -> list[dict[str, list[float]]]:
    """Address estimator parameters through their pipeline step."""
    grid = GRIDS[name]
    candidates = [grid] if isinstance(grid, dict) else grid
    return [
        {f"estimator__{key}": values for key, values in candidate.items()}
        for candidate in candidates
    ]


def score(y: pd.Series, pred: np.ndarray) -> dict[str, float]:
    """Summarize errors in natural log units and signed prediction bias."""
    mse = mean_squared_error(y, pred)
    return {
        "r2": r2_score(y, pred),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "mae": mean_absolute_error(y, pred),
        "bias": float(np.mean(pred - y)),
    }


def main() -> None:
    """Run group holdout, grouped CV, model ladder, and robustness comparisons."""
    data = pd.read_parquet("data/gravity.parquet")
    out = Path("results")
    out.mkdir(exist_ok=True)
    a, b = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(
            data, groups=data.pair_id
        )
    )
    train, test = data.iloc[a], data.iloc[b]
    assert set(train.pair_id).isdisjoint(test.pair_id)
    y, actual = train.log_trade, test.log_trade
    predictions, fitted, chosen, records, ladder, sensitivity = {}, {}, {}, [], [], []
    predictions["Training mean"] = np.repeat(y.mean(), len(test))
    predictions["Year mean"] = (
        test.year.map(train.groupby("year").log_trade.mean())
        .fillna(y.mean())
        .to_numpy()
    )
    predictions["Core OLS"] = pipeline("OLS", CORE).fit(train, y).predict(test)
    for name in GRIDS:
        print(f"Tuning {name} on the grouped training sample", flush=True)
        search = GridSearchCV(
            pipeline(name, FEATURES),
            estimator_grid(name),
            cv=GroupKFold(3, shuffle=True, random_state=SEED),
            scoring="neg_mean_squared_error",
            error_score="raise",
        )
        search.fit(train, y, groups=train.pair_id)
        fitted[name] = search.best_estimator_
        predictions[name] = search.predict(test)
        chosen[name] = {
            "parameters": {
                key.removeprefix("estimator__"): value
                for key, value in search.best_params_.items()
            },
            "cv_mse": float(-search.best_score_),
        }
        joblib.dump(search.best_estimator_, out / f"{name.lower()}.joblib", compress=3)
        pd.DataFrame(search.cv_results_).to_csv(
            out / f"cv_{name.lower()}.csv", index=False
        )
        print(name, chosen[name], score(actual, predictions[name]), flush=True)
    for name, pred in predictions.items():
        records.append({"model": name, **score(actual, pred)})
    pd.DataFrame(records).to_csv(out / "metrics.csv", index=False)
    (out / "design.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "train_rows": len(train),
                "test_rows": len(test),
                "train_pairs": int(train.pair_id.nunique()),
                "test_pairs": int(test.pair_id.nunique()),
                "chosen": chosen,
                "economies": int(pd.concat([data.iso3_o, data.iso3_d]).nunique()),
            },
            indent=2,
        )
    )
    diagnostics(data, test, predictions, fitted, out)

    for name, selection in chosen.items():
        params = selection["parameters"]
        for label, columns in (
            ("Core gravity", CORE),
            ("+ Geography and history", CORE + LINKS),
            ("+ Policy and political distance", CORE + LINKS + POLICIES),
            ("+ Year and lagged population", CORE + LINKS + POLICIES + CONTEXT),
        ):
            pred = pipeline(name, columns, **params).fit(train, y).predict(test)
            ladder.append({"model": name, "features": label, **score(actual, pred)})
        ladder.append(
            {
                "model": name,
                "features": "+ Country identities",
                **score(actual, predictions[name]),
            }
        )
        earlier, future = train.loc[train.year.le(2015)], test.loc[test.year.ge(2016)]
        # Tune again using only pre-2016 observations for genuine temporal extrapolation.
        print(f"Tuning {name} on pre-2016 pairs", flush=True)
        temporal = GridSearchCV(
            pipeline(name, FEATURES),
            estimator_grid(name),
            scoring="neg_mean_squared_error",
            cv=GroupKFold(3, shuffle=True, random_state=SEED),
            error_score="raise",
        ).fit(earlier, earlier.log_trade, groups=earlier.pair_id)
        pd.DataFrame(temporal.cv_results_).to_csv(
            out / f"cv_{name.lower()}_future.csv", index=False
        )
        sensitivity.append(
            {
                "model": name,
                "split": "Future and unseen pairs",
                "n": len(future),
                **score(future.log_trade, temporal.predict(future)),
            }
        )
        row_train, row_test = train_test_split(data, test_size=0.2, random_state=SEED)
        pred = (
            pipeline(name, FEATURES, **params)
            .fit(row_train, row_train.log_trade)
            .predict(row_test)
        )
        sensitivity.append(
            {
                "model": name,
                "split": "Random rows (fixed hyperparameters, diagnostic)",
                "n": len(row_test),
                **score(row_test.log_trade, pred),
            }
        )
    pd.DataFrame(ladder).to_csv(out / "ladder.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "sensitivity.csv", index=False)
    numeric = [
        col
        for col in FEATURES
        if col not in {"iso3_o", "iso3_d", "legal_new_o", "legal_new_d", "rta_type"}
    ]
    params = chosen["LGBM"]["parameters"]
    monotonic = []
    for constrained in (False, True):
        pred = pipeline("LGBM", numeric, constrained=constrained, **params)
        monotonic.append(
            {
                "constrained": constrained,
                **score(actual, pred.fit(train, y).predict(test)),
            }
        )
    pd.DataFrame(monotonic).to_csv(out / "monotonic.csv", index=False)
    # Same numeric inputs in the constraint comparison, including missingness treatment.
    scaled = train.tradeflow_baci / train.tradeflow_baci.mean()
    ppml = pipeline("PPML", CORE).fit(train, scaled)
    level_pred = ppml.predict(test) * train.tradeflow_baci.mean()
    pd.DataFrame(
        [
            {
                "model": "Core PPML",
                **score(test.tradeflow_baci, level_pred),
                "poisson_deviance_thousand_usd": float(
                    2
                    * np.mean(
                        test.tradeflow_baci * np.log(test.tradeflow_baci / level_pred)
                        - test.tradeflow_baci
                        + level_pred
                    )
                ),
            }
        ]
    ).to_csv(out / "ppml.csv", index=False)


if __name__ == "__main__":
    main()
