# Predicting bilateral trade with gravity models

This project compares a Gaussian elastic-net GLM and LightGBM for predicting the natural log of positive merchandise exports between held-out country pairs. The unit of observation is a directed exporter-importer-year. Both directions and all years of a pair stay together in validation and holdout assignment.

## Reproduce

The Pixi environment and tasks are defined in `pixi.toml` and pinned in `pixi.lock`. Python packaging and command entry points are defined in `pyproject.toml`.

Install [Pixi](https://pixi.sh/) and run from the repository root on Linux x86-64, Windows x86-64, or macOS on Apple Silicon and Intel.

```sh
pixi install --locked
pixi run test
pixi run prepare
pixi run train
```

The first preparation run downloads a 197 MiB archive. For offline preparation, place the original `Gravity_csv_V202211.zip` in `data/raw/` before running the command. The loader verifies SHA-256, reads selected columns in chunks, and writes the cleaned data to `data/gravity.parquet`. Training selects settings on a seeded 40% sample of training pairs, then refits on every training pair. Edit `config.yaml` to change the seed, split or tuning proportion, thread count, search ranges, or stopping rules. Each stage prints its elapsed time. LightGBM uses a fixed budget of four threads by default. Results and local model artifacts are generated under `results/`.

For an example output, open the [holdout metrics](reference_results/metrics.csv), [Lorenz curves](reference_results/lorenz.png), and [learning curves](reference_results/learning_curve.png). See [stage timings](reference_results/benchmark.json) for the Mac reference run. The preparation, notebook, and optional tracking setup are separate from core model timing.

Use `pixi run notebook` to open `notebooks/eda_cleaning.ipynb`. It reproduces the audit, distributions, the small-value trade tail, logged predictor tails, annual sample composition, year-by-feature missingness, cleaning losses, reciprocal trades, category contrasts, feature correlations, and mirror-flow leakage checks from the raw ZIP. Run `pixi run pre-commit install` to enable local commit hooks or `pixi run pre-commit run --all-files` to check the tree.

## Repository structure

| Path | Purpose |
| --- | --- |
| `src/gravity_trade/` | Data loading and validation, model pipelines, tuning, evaluation and plotting |
| `notebooks/eda_cleaning.ipynb` | Raw-data audit, cleaning, and exploratory figures |
| `tests/` | Data validation and unit tests for transformations, split assignment, settings, and metrics |
| `reference_results/` | Versioned reference outputs and experiment settings |
| `config.yaml` | Pydantic-validated split, preprocessing, tuning, and runtime controls |
| `pixi.toml`, `pixi.lock` | Multi-platform environment, optional tracking environment, and tasks |

## Data and design

- **Data.** The target is positive directed BACI merchandise exports in current thousand USD, modelled on the natural-log scale. The reference sample covers 1996–2020. Source fields, units, definitions and construction steps are listed in the [feature dictionary](reference_results/features.csv). [CEPII Gravity V202211](https://www.cepii.fr/cepii/en/bdd_modele/bdd_modele_item.asp?id=8) · [Original CSV archive](https://www.cepii.fr/DATA_DOWNLOAD/gravity/data/Gravity_csv_V202211.zip)
- **Holdout.** A seeded MD5 hash of the undirected `pair_id` assigns pairs to the main holdout. Adding rows or reordering the data leaves existing pairs' assignments intact. Both primary models tune on the same 40% sample of training pairs and refit on the full training set.
- **Gaussian models.** The nonlinear GLM uses `glum.GeneralizedLinearRegressor(family="normal")`, cubic splines for continuous predictors, and one-hot year fixed effects. The nine grouped CV candidates combine three alpha values with 20, 30, or 40 knots at a fixed L1 ratio of 0.7. The linear GLM reference is independently tuned on the same groups and scored on the same holdout. Unseen years in the historical refit receive the all-zero fixed-effect encoding.
- **Boosting.** Optuna runs 25 sequential TPE trials with pair-grouped outer folds. Each fold chooses its stopping iteration using a separate inner validation set. After a fold finishes, the median pruner compares running mean outer validation MSE at the same fold step. After the first five completed trials, it can skip any remaining folds for a weak trial. The final refit uses the winning trial’s median best iteration, with a 3,000-round cap per fold.
- **Evaluation.** Log-scale MSE and signed error assess predictive accuracy. Normalized Gini measures ordering by weighting observations by actual positive trade amounts and dividing by the oracle ranking Gini. The Lorenz plot includes Core OLS, both primary models, Oracle and the random diagonal. The boosting replay records fit and validation MSE through the configured tree cap and marks both stopping thresholds.
- **Robustness.** Feature-ladder reductions, constrained trees, and glum PPML fit on the same sampled training pairs used for tuning. Every row records its fit scope. The ladder endpoint reuses the full primary fit, so the endpoint gain combines a feature change with a training-size change. Historical and random-row refits reuse primary settings and the selected tree count. The historical refit only uses pre-2016 observations; the settings were selected on the main training period.

## Diagnostics and tracking

The versioned diagnostics include calibration, permutation losses, PDP with individual curves, distance and remoteness ALE, native LightGBM TreeSHAP, and paired bootstrap uncertainty. The DALEX check uses the same 2,000 observations and distance grid as the hand-written PDP. The notebook also examines the distance bump using lagged GDP-product tertiles on training pairs.

For local MLflow logging, run `pixi run --environment tracking train-tracked`. This records the parameters, metrics and fitted model files in a SQLite store under `results/`. Use `pixi run --environment tracking track` to register an already completed run. [MLflow Tracking](https://mlflow.org/docs/latest/tracking/)

## Reference run

CEPII V202211 yielded 605,081 modelling rows across 19,806 undirected pairs. The MD5 holdout contains 119,796 rows across 3,917 unseen pairs. The linear GLM comparison uses this same holdout.

| Model | Holdout R² | Log MSE | Normalized Gini |
| --- | ---: | ---: | ---: |
| Training mean | -0.000 | 17.832 | 0.000 |
| Year mean | 0.003 | 17.776 | 0.096 |
| Core OLS | 0.616 | 6.840 | 0.963 |
| GLM | 0.694 | 5.453 | 0.970 |
| LGBM | 0.785 | 3.825 | 0.981 |
| Linear GLM | 0.661 | 6.037 | 0.966 |

The GLM selected 40 knots with alpha 0.001. Best grouped validation MSE by knot count was 5.663 at 20 knots, 5.603 at 30 knots, 5.547 at 40 knots. The 30-to-40-knot improvement was 0.0568 CV MSE. The search caps the knot count at 40 to control runtime.

LightGBM completed 13 of 25 trials and selected 1,005 trees. The counts below show pruned trials over proposed trials in each learning-rate band.

| Learning rate | Prior per-iteration pruning | Current per-fold pruning |
| --- | ---: | ---: |
| Below 0.02 | 14/15 | 2/3 |
| 0.02 to below 0.05 | 14/20 | 5/13 |
| 0.05 and above | 1/5 | 5/9 |

The lowest band has only 3 current proposals. The counts describe the realized search and its proposed learning rates.

On an Apple M5 Pro, training and evaluation took 12 minutes 31 seconds, including the learning-curve replay and DALEX check.

The [archived reproducibility check](reference_results/reproducibility.json) used the previous per-iteration pruning policy.

The [reference outputs](reference_results/) include tuning scores, robustness checks and diagnostic figures. The [archived early-stopping ablation](reference_results/early_stopping_ablation.json) used the previous split and search. The [current stopping comparison](reference_results/learning_curve_stops.csv) uses the selected Optuna settings and a fixed validation fold. Fresh runs write to the local `results/` directory.

## Author and licence

Repository owner and project contact. [zcyMary on GitHub](https://github.com/zcyMary)

Data and project-code licensing information. [Licence notice](LICENSE.md)

## AI assistance

OpenAI Codex helped implement the code and run validation.
