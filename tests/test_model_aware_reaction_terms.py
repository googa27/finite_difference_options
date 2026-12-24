"""Regression tests for model-aware operators and reaction terms."""

from __future__ import annotations


import numpy as np
import pytest
from numpy.testing import assert_allclose

from finite_difference_options.instruments.operators import SpatialOperator
from finite_difference_options.pricing import create_unified_european_call, create_unified_pricing_engine
from finite_difference_options.processes import create_cev_process
from finite_difference_options.processes.affine import (
    GeometricBrownianMotion,
    create_black_scholes_process,
    create_standard_heston,
)
from finite_difference_options.solvers.base import FiniteDifferenceSolverAdapter


def test_spatial_operator_accepts_explicit_discount_independent_of_drift() -> None:
    grid = np.linspace(80.0, 120.0, 5)
    process = GeometricBrownianMotion(mu=0.08, sigma=0.2)
    values = np.ones_like(grid)

    explicit = SpatialOperator(process, discount_rate=0.03).build(grid)(values)
    implied = SpatialOperator(process).build(grid)(values)

    assert_allclose(explicit[1:-1], -0.03, atol=1e-10)
    assert_allclose(implied[1:-1], -0.08, atol=1e-10)


def test_unified_adapter_preserves_explicit_zero_discount_rate() -> None:
    process = GeometricBrownianMotion(mu=0.08, sigma=0.2)
    adapter = FiniteDifferenceSolverAdapter(process)

    class ZeroRateInstrument:
        risk_free_rate = 0.0
        discount_rate = None

    assert adapter._risk_free_rate_for(ZeroRateInstrument()) == 0.0


def test_heston_discount_is_reaction_not_drift_component() -> None:
    process = create_standard_heston(r=0.06, dividend_yield=0.02)
    states = np.array([[np.log(100.0), 0.04], [np.log(110.0), 0.09]])

    coefficients = process.evaluate_coefficients(0.0, states)
    reaction_only = process.apply_generator(
        0.0,
        states,
        value=np.ones(2),
        gradient=np.zeros((2, 2)),
        hessian=np.zeros((2, 2, 2)),
    )

    assert_allclose(coefficients.discount, [0.06, 0.06])
    assert_allclose(reaction_only, [-0.06, -0.06])
    assert_allclose(coefficients.drift[:, 0], 0.06 - 0.02 - 0.5 * states[:, 1])


@pytest.mark.parametrize(
    "process",
    [
        create_black_scholes_process(mu=0.02, sigma=0.2, dividend_yield=0.03),
        create_cev_process(mu=0.02, sigma=0.2, beta=1.0, dividend_yield=0.03),
    ],
    ids=["gbm", "cev"],
)
def test_dividend_yield_separates_the_discount_rate_from_the_drift(process) -> None:
    """With r = 5% and q = 3% the at-the-money call is worth 8.6525; discounting at the drift 2% gives 8.9160."""
    grid, times = np.linspace(0.0, 400.0, 401), np.linspace(0.0, 1.0, 101)

    prices = create_unified_pricing_engine(process).price_option(
        create_unified_european_call(100.0, 1.0), grid, time_grid=times
    )

    assert process.risk_free_rate == pytest.approx(0.05)
    assert prices[0, 100] == pytest.approx(8.6525, abs=5e-3)
