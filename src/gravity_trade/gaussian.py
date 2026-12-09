"""Gaussian elastic net using feature-space sufficient statistics."""

from typing import Self

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import ElasticNet
from sklearn.utils.validation import check_is_fitted, validate_data


class GaussianElasticNet(RegressorMixin, BaseEstimator):
    """Fit an elastic-net GLM using a small equivalent least-squares problem.

    Centered X'X and X'y determine the Gaussian objective up to a constant.
    Factor the feature covariance and solve in its nonzero eigenspace. This
    avoids repeatedly sweeping hundreds of thousands of sparse input rows.
    """

    def __init__(self, alpha: float = 1.0, l1_ratio: float = 0.5) -> None:
        self.alpha = alpha
        self.l1_ratio = l1_ratio

    def fit(self, X: object, y: object) -> Self:
        """Estimate penalized coefficients and an unpenalized intercept."""
        X, y = validate_data(self, X, y, accept_sparse="csr", dtype=np.float64)
        n = X.shape[0]
        mean = np.asarray(X.mean(axis=0)).ravel()
        target_mean = float(np.mean(y))
        cross = X.T @ X
        if sparse.issparse(cross):
            cross = cross.toarray()
        covariance = cross / n - np.outer(mean, mean)
        target_cross = X.T @ (y - target_mean) / n
        eigenvalues, vectors = np.linalg.eigh(covariance)
        keep = eigenvalues > np.finfo(float).eps * len(mean) * max(eigenvalues[-1], 1)
        rank = int(keep.sum())
        if rank:
            roots = np.sqrt(eigenvalues[keep])
            basis = vectors[:, keep].T
            weight = np.sqrt(rank)
            reduced_X = weight * roots[:, None] * basis
            reduced_y = weight * (basis @ target_cross) / roots
            reduced = ElasticNet(
                alpha=self.alpha,
                l1_ratio=self.l1_ratio,
                fit_intercept=False,
                max_iter=20_000,
                tol=1e-8,
            ).fit(reduced_X, reduced_y)
            self.coef_ = reduced.coef_
        else:
            self.coef_ = np.zeros(len(mean))
        self.intercept_ = target_mean - mean @ self.coef_
        return self

    def predict(self, X: object) -> np.ndarray:
        """Predict the conditional mean on the log-trade scale."""
        check_is_fitted(self, ["coef_", "intercept_"])
        X = validate_data(self, X, reset=False, accept_sparse="csr", dtype=np.float64)
        return X @ self.coef_ + self.intercept_
