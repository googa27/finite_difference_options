"""Regression tests for the maintained Findiff derivative API."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import ncx2

from finite_difference_options.instruments.operators import SpatialOperator
from finite_difference_options.pricing import (
    create_log_grid,
    create_unified_european_call,
    create_unified_pricing_engine,
)
from finite_difference_options.processes.affine import GeometricBrownianMotion
from finite_difference_options.processes.nonaffine import ConstantElasticityVariance
from finite_difference_options.validation.black_scholes_parity import black_scholes_call_oracle


def test_spatial_operator_uses_maintained_findiff_api_and_quadratic_oracle() -> None:
    """The GBM generator is exact for a quadratic under second-order stencils."""

    grid = np.linspace(80.0, 120.0, 5)
    process = GeometricBrownianMotion(mu=0.08, sigma=0.2)
    values = grid**2

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="FinDiff is deprecated")
        observed = SpatialOperator(process, discount_rate=0.03).build(grid)(values)

    first_derivative = 2.0 * grid
    second_derivative = np.full_like(grid, 2.0)
    expected = (
        0.5 * process.sigma**2 * grid**2 * second_derivative + process.mu * grid * first_derivative - 0.03 * values
    )
    assert_allclose(observed, expected, atol=1e-10)


def test_spatial_operator_uses_local_spacing_on_a_nonuniform_grid() -> None:
    grid = np.array([50.0, 60.0, 75.0, 100.0, 130.0, 150.0])
    process = GeometricBrownianMotion(mu=0.08, sigma=0.2)

    observed = SpatialOperator(process, discount_rate=0.03).build(grid)(grid**2)

    assert_allclose(observed, (process.sigma**2 + 2.0 * process.mu - 0.03) * grid**2, rtol=1e-12)


def test_log_grid_call_matches_black_scholes() -> None:
    """The README example: spacing taken from the first cell alone gave 5.83 instead of 4.615."""
    engine = create_unified_pricing_engine(GeometricBrownianMotion(mu=0.05, sigma=0.2))
    option = create_unified_european_call(strike=100.0, maturity=0.25)
    grid = create_log_grid(s_min=50.0, s_max=150.0, n_points=101, center=100.0)

    prices = engine.price_option(option, grid, time_grid=np.linspace(0.0, option.maturity, 12))

    expected = black_scholes_call_oracle(spot=100.0, strike=100.0, rate=0.05, sigma=0.2, maturity=0.25)
    assert np.interp(100.0, grid, prices[0]) == pytest.approx(expected, abs=0.01)


def _cev_call(spot: float, strike: float, rate: float, sigma: float, beta: float, maturity: float) -> float:
    """Schroder (1989) noncentral chi-square call for ``dS = r S dt + sigma S**beta dW``, ``beta < 1``."""
    power = 2.0 * (1.0 - beta)
    k = 2.0 * rate / (sigma**2 * power * np.expm1(rate * power * maturity))
    x = k * spot**power * np.exp(rate * power * maturity)
    y = k * strike**power
    order = 2.0 / power
    return float(
        spot * ncx2.sf(2.0 * y, 2.0 + order, 2.0 * x)
        - strike * np.exp(-rate * maturity) * ncx2.cdf(2.0 * x, order, 2.0 * y)
    )


@pytest.mark.parametrize(("sigma", "beta"), [(2.0, 0.5), (0.2, 0.8)])
def test_cev_call_uses_the_model_covariance(sigma: float, beta: float) -> None:
    engine = create_unified_pricing_engine(ConstantElasticityVariance(mu=0.05, sigma=sigma, beta=beta))
    option = create_unified_european_call(strike=100.0, maturity=1.0)
    grid = np.linspace(1.0, 300.0, 300)

    prices = engine.price_option(option, grid, time_grid=np.linspace(0.0, 1.0, 101))

    expected = _cev_call(100.0, 100.0, 0.05, sigma, beta, 1.0)
    assert np.interp(100.0, grid, prices[0]) == pytest.approx(expected, abs=0.01)
