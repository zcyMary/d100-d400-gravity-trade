"""Compare the sufficient-statistic GLM to the original Gaussian objective."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.linear_model import ElasticNet

from gravity_trade.gaussian import GaussianElasticNet


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("l1_ratio", [0.1, 0.7])
def test_matches_elastic_net(sparse: bool, l1_ratio: float) -> None:
    """Check predictions with translated inputs and collinear features."""
    rng = np.random.default_rng(14)
    x = rng.normal(size=(800, 5))
    x[:, 4] = 2 * x[:, 2]
    x += np.arange(5)
    y = 5 + x[:, 0] * 2 - x[:, 1] + rng.normal(size=len(x))
    x = csr_matrix(x) if sparse else x
    kwargs = {"alpha": 0.015, "l1_ratio": l1_ratio}
    expected = ElasticNet(**kwargs, max_iter=20_000, tol=1e-10).fit(x, y)
    actual = GaussianElasticNet(**kwargs).fit(x, y)
    assert np.allclose(actual.predict(x), expected.predict(x), atol=1e-6)
