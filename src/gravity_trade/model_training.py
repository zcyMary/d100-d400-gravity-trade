"""Train and evaluate the predeclared gravity experiment."""

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline

from gravity_trade.config import CONFIG, SEED
from gravity_trade.evaluation import diagnostics, score
from gravity_trade.models import pipeline
from gravity_trade.paths import PREPARED, RESULTS
from gravity_trade.preprocessing import (
    CATEGORICAL,
    CONTEXT,
    CORE,
    FEATURES,
    LINKS,
    POLICIES,
)
from gravity_trade.tuning import tune

MODELS = ("GLM", "LGBM")


def split_pairs(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split directed observations by undirected pair, then check disjointness."""
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=CONFIG["test_size"], random_state=SEED
    )
    a, b = next(splitter.split(data, groups=data.pair_id))
    train, test = data.iloc[a], data.iloc[b]
    if not set(train.pair_id).isdisjoint(test.pair_id):
        raise RuntimeError("Undirected pair leakage across the holdout.")
    return train, test


def baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Predict test records using the training mean, year means, and core OLS."""
    y = train.log_trade
    return {
        "Training mean": np.repeat(y.mean(), len(test)),
        "Year mean": test.year.map(train.groupby("year").log_trade.mean())
        .fillna(y.mean())
        .to_numpy(),
        "Core OLS": pipeline("OLS", CORE).fit(train, y).predict(test),
    }


def fit_primary(
    train: pd.DataFrame, out: Path
) -> tuple[dict[str, Pipeline], dict[str, Any]]:
    """Run the primary searches and persist fitted pipelines and CV results."""
    fitted, chosen = {}, {}
    for name in MODELS:
        start = perf_counter()
        fitted[name], chosen[name] = tune(name, train, out / f"cv_{name.lower()}.csv")
        elapsed = perf_counter() - start
        print(f"{name} tuning and full refit: {elapsed:.1f} seconds", flush=True)
        joblib.dump(fitted[name], out / f"{name.lower()}.joblib", compress=3)
    return fitted, chosen


def feature_ladder(
    name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    params: dict[str, Any],
    final: np.ndarray,
) -> list[dict[str, Any]]:
    """Compare nested feature sets on a fixed holdout and fixed hyperparameters."""
    blocks = (
        ("Core gravity", CORE),
        ("+ Geography and history", CORE + LINKS),
        ("+ Policy and political distance", CORE + LINKS + POLICIES),
        ("+ Year and lagged population", CORE + LINKS + POLICIES + CONTEXT),
    )
    rows = [
        {
            "model": name,
            "features": label,
            **score(
                test.log_trade,
                pipeline(name, columns, **params)
                .fit(train, train.log_trade)
                .predict(test),
            ),
        }
        for label, columns in blocks
    ]
    return [
        *rows,
        {"model": name, "features": "+ Remoteness", **score(test.log_trade, final)},
    ]


def split_sensitivity(
    data: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    chosen: dict[str, Any],
) -> list[dict[str, Any]]:
    """Refit fixed primary settings for future and random-row sensitivity."""
    cutoff = CONFIG["future_start"]
    earlier, future = train.loc[train.year.lt(cutoff)], test.loc[test.year.ge(cutoff)]
    row_train, row_test = train_test_split(
        data, test_size=CONFIG["test_size"], random_state=SEED
    )
    rows = []
    for name in MODELS:
        temporal = pipeline(name, FEATURES, **chosen[name]["parameters"]).fit(
            earlier, earlier.log_trade
        )
        random_row = pipeline(name, FEATURES, **chosen[name]["parameters"]).fit(
            row_train, row_train.log_trade
        )
        for label, model, frame in (
            (
                "Future and unseen pairs (fixed primary hyperparameters)",
                temporal,
                future,
            ),
            ("Random rows (fixed hyperparameters, diagnostic)", random_row, row_test),
        ):
            rows.append(
                {
                    "model": name,
                    "split": label,
                    "n": len(frame),
                    **score(frame.log_trade, model.predict(frame)),
                }
            )
    return rows


def alternative_models(
    train: pd.DataFrame, test: pd.DataFrame, params: dict[str, Any], out: Path
) -> None:
    """Save constrained-tree and level-scale core Poisson comparisons."""
    numeric = [column for column in FEATURES if column not in CATEGORICAL]
    monotonic = []
    for constrained in (False, True):
        model = pipeline("LGBM", numeric, constrained=constrained, **params)
        pred = model.fit(train, train.log_trade).predict(test)
        monotonic.append({"constrained": constrained, **score(test.log_trade, pred)})
    pd.DataFrame(monotonic).to_csv(out / "monotonic.csv", index=False)
    mean = train.tradeflow_baci.mean()
    ppml = pipeline("PPML", CORE).fit(train, train.tradeflow_baci / mean)
    level_pred = ppml.predict(test) * mean
    actual = test.tradeflow_baci
    deviance = 2 * np.mean(actual * np.log(actual / level_pred) - actual + level_pred)
    pd.DataFrame(
        [
            {
                "model": "Core PPML",
                **score(actual, level_pred),
                "poisson_deviance_thousand_usd": float(deviance),
            }
        ]
    ).to_csv(out / "ppml.csv", index=False)


def main() -> None:
    """Run primary, diagnostic and robustness evaluations from the prepared data."""
    started = perf_counter()
    data = pd.read_parquet(PREPARED)
    RESULTS.mkdir(parents=True, exist_ok=True)
    train, test = split_pairs(data)
    fitted, chosen = fit_primary(train, RESULTS)
    predictions = baselines(train, test) | {
        name: model.predict(test) for name, model in fitted.items()
    }
    metrics = [
        {"model": name, **score(test.log_trade, pred)}
        for name, pred in predictions.items()
    ]
    pd.DataFrame(metrics).to_csv(RESULTS / "metrics.csv", index=False)
    design = {
        "seed": SEED,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_pairs": int(train.pair_id.nunique()),
        "test_pairs": int(test.pair_id.nunique()),
        "chosen": chosen,
        "economies": int(pd.concat([data.iso3_o, data.iso3_d]).nunique()),
    }
    (RESULTS / "design.json").write_text(
        json.dumps(design, indent=2) + "\n", encoding="utf-8"
    )
    phase = perf_counter()
    diagnostics(data, test, predictions, fitted, RESULTS)
    print(f"Holdout diagnostics: {perf_counter() - phase:.1f} seconds", flush=True)
    phase = perf_counter()
    ladder = [
        row
        for name in MODELS
        for row in feature_ladder(
            name, train, test, chosen[name]["parameters"], predictions[name]
        )
    ]
    pd.DataFrame(ladder).to_csv(RESULTS / "ladder.csv", index=False)
    print(f"Feature ladder: {perf_counter() - phase:.1f} seconds", flush=True)
    phase = perf_counter()
    pd.DataFrame(split_sensitivity(data, train, test, chosen)).to_csv(
        RESULTS / "sensitivity.csv", index=False
    )
    print(
        f"Future and random-row refits: {perf_counter() - phase:.1f} seconds",
        flush=True,
    )
    phase = perf_counter()
    alternative_models(train, test, chosen["LGBM"]["parameters"], RESULTS)
    print(f"Alternative models: {perf_counter() - phase:.1f} seconds", flush=True)
    print(
        f"Total training and evaluation: {perf_counter() - started:.1f} seconds",
        flush=True,
    )


if __name__ == "__main__":
    main()
