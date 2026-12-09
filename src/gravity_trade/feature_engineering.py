"""Training-only proxy for economic remoteness."""

from typing import Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class RemotenessTransformer(TransformerMixin, BaseEstimator):
    """Map countries to GDP-weighted log distance among observed training links."""

    def fit(self, X: pd.DataFrame, y: object = None) -> Self:
        """Learn a GDP-weighted country mapping from training rows X.

        Each partner-year contributes once per distinct link across directions.
        The response y is unused. Returns the fitted transformer.

        Args:
            X: Input predictor frame, with its original index and column names.
            y: Observed response, in the same row order as the predictors.

        Returns:
            The fitted remoteness transformer.
        """
        links = (
            pd.concat(
                [
                    X[
                        [
                            f"iso3_{home}",
                            f"iso3_{partner}",
                            "year",
                            "log_dist",
                            f"log_gdp_{partner}_lag",
                        ]
                    ].set_axis(
                        ["country", "partner", "year", "distance", "log_gdp"], axis=1
                    )
                    for home, partner in (("o", "d"), ("d", "o"))
                ]
            )
            .dropna()
            .drop_duplicates()
        )
        links["weight"] = np.exp(links.log_gdp)
        links["weighted_dist"] = links.distance * links.weight
        totals = links.groupby("country")[["weight", "weighted_dist"]].sum()
        self.mapping_ = totals.weighted_dist / totals.weight
        self.fallback_ = float(self.mapping_.median()) if len(totals) else 0.0
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return X with exporter and importer remoteness columns.

        The fitted country median is used for IDs absent from training.
        The order and index of X are preserved.

        Args:
            X: Input predictor frame, with its original index and column names.

        Returns:
            Original rows with exporter and importer remoteness appended.
        """
        check_is_fitted(self, ["mapping_", "fallback_"])
        return X.assign(
            remoteness_o=X.iso3_o.map(self.mapping_).fillna(self.fallback_),
            remoteness_d=X.iso3_d.map(self.mapping_).fillna(self.fallback_),
        )
