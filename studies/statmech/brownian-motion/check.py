"""Checks for the Brownian-motion study: the spread grows linearly in time.

For n independent steps of variance s², the position has variance n s² whatever the
distribution of one step (the central limit theorem then makes it Gaussian). This is
the law behind Einstein's diffusion result, <x²> = 2 D t.
"""

import numpy as np
import pytest

WALKERS = 20_000
STEPS = 400


def _steps(kind, rng, shape):
    """Steps with variance 1 drawn from three different distributions."""
    if kind == "coin":
        return rng.choice([-1.0, 1.0], size=shape)
    if kind == "uniform":
        return rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=shape)
    return rng.standard_normal(shape)


@pytest.mark.parametrize("kind", ["coin", "uniform", "gaussian"])
def test_variance_grows_linearly_with_steps(kind):
    rng = np.random.default_rng(1905)
    x = np.cumsum(_steps(kind, rng, (WALKERS, STEPS)), axis=1)
    n = np.arange(1, STEPS + 1)
    slope = np.polyfit(n, x.var(axis=0), 1)[0]
    # Sampling error of a variance from 20 000 walkers is about 1%.
    assert slope == pytest.approx(1.0, rel=0.03)
