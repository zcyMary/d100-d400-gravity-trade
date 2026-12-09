# Predicting bilateral trade with gravity models

This project compares a Gaussian elastic-net GLM and LightGBM for predicting the natural log of positive merchandise exports between held-out country pairs. The unit of observation is a directed exporter-importer-year. Both directions and all years of a pair are held together during cross-validation and the main holdout.

## Reproduce

The Pixi environment and tasks are defined in `pixi.toml` and pinned in `pixi.lock`. Python packaging and command entry points are defined in `pyproject.toml`.

Install [Pixi](https://pixi.sh/) and run from the repository root on Linux x86-64, Windows x86-64, or macOS on Apple Silicon and Intel.

```sh
pixi install --locked
pixi run test
pixi run prepare
pixi run train
```

The first preparation run downloads a 197 MiB archive. For offline preparation, place the original `Gravity_csv_V202211.zip` in `data/raw/` before running the command. The loader verifies SHA-256, reads selected columns in chunks, and writes the cleaned data to `data/gravity.parquet`. Training selects settings on a seeded 40% sample of training pairs, then refits on every training pair. Edit `config.yaml` to change the seed, split or tuning proportion, thread count, search ranges, or stopping rules. Each stage prints its elapsed time. A thread setting of `-1` uses the available CPU budget, shared across concurrent LightGBM search fits. Results and local model artifacts are generated under `results/`.

On a 15-core Apple M5 Pro, a complete `pixi run --locked train` run took 7.8 minutes from the prepared Parquet. The timing excludes initial installation, data download, and notebook execution. See [stage timings](reference_results/benchmark.json).

Use `pixi run notebook` to open `notebooks/eda_cleaning.ipynb`. It reproduces the audit, distributions, the small-value trade tail, year-by-feature missingness, cleaning losses, reciprocal trades, category contrasts, feature correlations, and mirror-flow leakage checks from the raw ZIP. Run `pixi run pre-commit install` to enable local commit hooks or `pixi run pre-commit run --all-files` to check the tree.

## Data and design

- **Source**: Conte, Cotterlaz and Mayer (2022), [CEPII Gravity V202211](https://www.cepii.fr/cepii/en/bdd_modele/bdd_modele_item.asp?id=8), Etalab 2.0. [Original CSV archive](https://www.cepii.fr/DATA_DOWNLOAD/gravity/data/Gravity_csv_V202211.zip).
- **Target**: BACI trade flow, in current thousand USD before logging, 1996–2020. Missing flows are unobserved, so the task covers the intensive margin.
- **Features**: lagged macroeconomic size, distance, historical and geographic links, policy, political distance, GDP-weighted exporter and importer remoteness, and year. Bilateral distance is represented once. Remoteness is fit inside each training fold, and missingness indicators cover political disagreement and common religion. Current trade measures and contemporaneous macro inputs are excluded. Historical data use a fixed release and do not reproduce real-time publication vintages.
- **Evaluation**: grouped cross-validation minimizes log MSE. The Gaussian model uses the course-standard `glum.GeneralizedLinearRegressor(family="normal")`. LightGBM starts with 20 randomized configurations using scikit-learn's `HalvingRandomSearchCV`. All candidates at a given round use the same three grouped folds and the same number of trees. Successive rounds use 100, 300 and 900 trees, with the best candidates promoted by validation MSE. The learning-rate range is 0.01–0.15. The winning configuration then uses 35-round early stopping with zero minimum improvement and a 1,500-tree cap on separate inner group splits. The full refit uses the median winning iteration across folds. The final holdout compares mean and OLS baselines, while future-and-unseen and random-row splits assess sensitivity. Both reuse the selected primary settings. The future fit uses only pre-2016 observations, while hyperparameter selection used the main training period, including later years. Treat its score as a fixed-settings sensitivity check. A positive-flow Poisson model checks the level-scale formulation.

`results/metrics.csv` contains the holdout metrics. See `design.json` and the CV tables for sample sizes and parameters, `ladder.csv` for feature blocks, and `sensitivity.csv` for split comparisons. Diagnostics include predicted versus observed plots, calibration bins, individual and grouped permutation importance, five partial-dependence plots, ALE for distance and both remoteness features, and paired cluster-bootstrap intervals.

## Reference run

CEPII V202211 yielded 605,081 modelling rows. The primary holdout contained 121,508 rows across 3,962 unseen undirected pairs.

| Model | Holdout R² | Log MSE |
| --- | ---: | ---: |
| Training mean | -0.000 | 17.941 |
| Year mean | 0.003 | 17.882 |
| Core OLS | 0.622 | 6.785 |
| GLM | 0.669 | 5.936 |
| LGBM | 0.788 | 3.810 |

The [reference outputs](reference_results/) include tuning scores, robustness checks and diagnostic figures. The [early stopping ablation](reference_results/early_stopping_ablation.json) records the comparison with the original search. Fresh runs write to the local `results/` directory.

## AI assistance

OpenAI Codex helped implement the code and run validation.
