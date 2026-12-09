"""Log completed gravity experiments to a local MLflow SQLite store."""

import json
import math
from pathlib import Path

import pandas as pd

from gravity_trade.paths import RESULTS, ROOT


def log_run(out: Path = RESULTS) -> str:
    """Log model parameters, evaluation metrics, and fitted model artifacts.

    Args:
        out: Directory containing one completed training run.

    Returns:
        The local MLflow run ID.
    """
    from mlflow import MlflowClient

    design = json.loads((out / "design.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(out / "metrics.csv")
    artifact_root = out / "mlflow_artifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{(out / 'mlflow.db').as_posix()}"
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("gravity-trade")
    experiment_id = (
        experiment.experiment_id
        if experiment is not None
        else client.create_experiment(
            "gravity-trade", artifact_location=artifact_root.as_uri()
        )
    )
    run_id = client.create_run(experiment_id).info.run_id
    try:
        client.log_param(run_id, "seed", design["seed"])
        client.log_param(run_id, "split_method", design["split_method"])
        for name, selected in design["chosen"].items():
            for key, value in selected["parameters"].items():
                client.log_param(run_id, f"{name}.{key}", value)
        for row in scores.to_dict("records"):
            name = row.pop("model").replace(" ", "_")
            for key, value in row.items():
                if isinstance(value, (float, int)) and math.isfinite(value):
                    client.log_metric(run_id, f"{name}.{key}", value)
        for filename in (
            "design.json",
            "metrics.csv",
            "cv_glm.csv",
            "cv_lgbm.csv",
            "glm.joblib",
            "lgbm.joblib",
            "lorenz.png",
            "shap_beeswarm.png",
        ):
            client.log_artifact(run_id, str(out / filename))
        client.log_artifact(run_id, str(ROOT / "config.yaml"))
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id)
    return run_id


if __name__ == "__main__":
    print(f"Local MLflow run: {log_run()}")
