"""Tests for the finite difference Black--Scholes pricer."""

import numpy as np
import pytest
from finite_difference_options.processes.affine import GeometricBrownianMotion
from finite_difference_options.instruments.base import EuropeanCall, EuropeanPut
from finite_difference_options.pricing import OptionPricer, create_unified_pricing_engine
from finite_difference_options.pricing.engines import (
    BlackScholesPDE,
    GridParameters,
    create_default_pricing_engine,
)
from finite_difference_options.solvers.finite_difference import ExplicitEuler


def black_scholes_call(s, k, r, sigma, T):
    """Analytical Black--Scholes formula for calls."""
    from math import log, sqrt, exp
    from scipy.stats import norm

    d1 = (log(s / k) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    return s * norm.cdf(d1) - k * exp(-r * T) * norm.cdf(d2)


def black_scholes_put(s, k, r, sigma, T):
    """Analytical Black--Scholes formula for puts."""
    from math import log, sqrt, exp
    from scipy.stats import norm

    d1 = (log(s / k) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    return k * exp(-r * T) * norm.cdf(-d2) - s * norm.cdf(-d1)


def test_call_matches_analytical():
    rate = 0.05
    sigma = 0.2
    T = 1.0
    K = 1.0
    S_max = 3.0
    ns = 100
    nt = 100

    s = np.linspace(0.0, S_max, ns)
    t = np.linspace(0.0, T, nt)

    model = GeometricBrownianMotion(mu=rate, sigma=sigma)
    instrument = EuropeanCall(strike=K, maturity=T, model=model)

    pricer = BlackScholesPDE(instrument=instrument)
    grid = pricer.price(option=instrument, s=s, t=t)

    idx = np.searchsorted(s, 1.0)
    pde_price = grid[-1, idx]
    analytical = black_scholes_call(1.0, K, rate, sigma, T)

    assert abs(pde_price - analytical) < 1e-2


def test_put_matches_analytical():
    rate = 0.05
    sigma = 0.2
    T = 1.0
    K = 1.0
    S_max = 3.0
    ns = 100
    nt = 100

    s = np.linspace(0.0, S_max, ns)
    t = np.linspace(0.0, T, nt)

    model = GeometricBrownianMotion(mu=rate, sigma=sigma)
    instrument = EuropeanPut(strike=K, maturity=T, model=model)

    pricer = BlackScholesPDE(instrument=instrument)
    grid = pricer.price(option=instrument, s=s, t=t)

    idx = np.searchsorted(s, 1.0)
    pde_price = grid[-1, idx]
    analytical = black_scholes_put(1.0, K, rate, sigma, T)

    assert abs(pde_price - analytical) < 1e-2


def test_call_matches_analytical_explicit_euler():
    rate = 0.05
    sigma = 0.2
    T = 1.0
    K = 1.0
    S_max = 3.0
    ns = 50
    nt = 4000

    s = np.linspace(0.0, S_max, ns)
    t = np.linspace(0.0, T, nt)

    model = GeometricBrownianMotion(mu=rate, sigma=sigma)
    instrument = EuropeanCall(strike=K, maturity=T, model=model)

    pricer = BlackScholesPDE(instrument=instrument, time_stepper=ExplicitEuler())
    grid = pricer.price(option=instrument, s=s, t=t)

    idx = np.searchsorted(s, 1.0)
    pde_price = grid[-1, idx]
    analytical = black_scholes_call(1.0, K, rate, sigma, T)

    assert abs(pde_price - analytical) < 5e-2


def test_compute_spot_price_interpolates_between_nodes():
    """The nearest of 101 nodes on [0, 300] to spot 100 is 99, which priced 9.82 instead of 10.45."""
    model = GeometricBrownianMotion(mu=0.05, sigma=0.2)
    instrument = EuropeanCall(strike=100.0, maturity=1.0, model=model)
    grid = GridParameters(300.0, 101, 200)

    for spot in (100.0, 101.0):
        price = create_default_pricing_engine().compute_spot_price(instrument, spot, grid)
        assert abs(price - black_scholes_call(spot, 100.0, 0.05, 0.2, 1.0)) < 0.03


@pytest.mark.parametrize(
    ("option_class", "lower", "upper", "exact"),
    [(EuropeanCall, 0.0, 1.4, black_scholes_call), (EuropeanPut, 0.7, 3.0, black_scholes_put)],
)
def test_edge_values_follow_the_time_to_maturity(option_class, lower, upper, exact):
    """Edge values frozen at full maturity priced this call 0.1083 instead of 0.1045 on a grid ending at 1.4."""
    model = GeometricBrownianMotion(mu=0.05, sigma=0.2)
    option = option_class(strike=1.0, maturity=1.0, model=model)
    s, t = np.linspace(lower, upper, 201), np.linspace(0.0, 1.0, 201)
    expected = exact(1.0, 1.0, 0.05, 0.2, 1.0)

    legacy = BlackScholesPDE(instrument=option).price(option=option, s=s, t=t)[-1]
    unified = create_unified_pricing_engine(model).price_option(option, s, time_grid=t)[0]
    assert np.interp(1.0, s, legacy) == pytest.approx(expected, abs=2e-4)
    assert np.interp(1.0, s, unified) == pytest.approx(expected, abs=2e-4)


def test_zero_based_routes_use_the_same_edge_values():
    """The two routes that build their own grid from zero, on a grid ending near the strike."""
    model = GeometricBrownianMotion(mu=0.05, sigma=0.2)
    option = EuropeanCall(strike=1.0, maturity=1.0, model=model)
    expected = black_scholes_call(1.0, 1.0, 0.05, 0.2, 1.0)

    engine_price = create_default_pricing_engine().compute_spot_price(option, 1.0, GridParameters(1.4, 201, 201))
    result = OptionPricer(instrument=option).compute_grid(s_max=1.4, s_steps=201, t_steps=201)
    assert engine_price == pytest.approx(expected, abs=2e-4)
    assert np.interp(1.0, result.s, result.values[-1]) == pytest.approx(expected, abs=2e-4)
