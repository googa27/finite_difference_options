"""Tests for finite difference Greek calculations."""

import numpy as np
from scipy.stats import norm

from finite_difference_options.greeks import GreeksCalculatorFactory
from finite_difference_options.pricing import (
    OptionPricer,
    create_unified_european_call,
    create_unified_pricing_engine,
)
from finite_difference_options.processes import create_sabr_model, create_standard_heston
from finite_difference_options.processes.affine import GeometricBrownianMotion
from finite_difference_options.instruments.base import EuropeanCall


def bs_call_greeks(s: float, k: float, r: float, sigma: float, T: float) -> tuple[float, float, float]:
    """Return analytical Delta, Gamma and Theta for a call option."""

    from math import log, sqrt, exp

    d1 = (log(s / k) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    delta = norm.cdf(d1)
    gamma = norm.pdf(d1) / (s * sigma * sqrt(T))
    theta = -s * norm.pdf(d1) * sigma / (2 * sqrt(T)) - r * k * exp(-r * T) * norm.cdf(d2)
    return delta, gamma, theta


def test_finite_difference_greeks_match_analytical():
    rate = 0.05
    sigma = 0.2
    T = 1.0
    K = 1.0
    S_max = 3.0
    ns = 300
    nt = 300

    model = GeometricBrownianMotion(mu=rate, sigma=sigma)
    instrument = EuropeanCall(strike=K, maturity=T, model=model)
    pricer = OptionPricer(instrument=instrument)
    s, t, values, delta, gamma, theta = pricer.compute_grid(
        s_max=S_max,
        s_steps=ns,
        t_steps=nt,
        return_greeks=True,
    )

    idx = np.searchsorted(s, 1.0)
    delta_a, gamma_a, theta_a = bs_call_greeks(1.0, K, rate, sigma, T)

    assert abs(delta[-1, idx] - delta_a) < 1e-2
    assert abs(gamma[-1, idx] - gamma_a) < 2e-2
    assert abs(theta[-1, idx] - theta_a) < 1e-2


def test_compute_greeks_theta_is_the_calendar_time_derivative():
    """Unified surfaces run from valuation to maturity, so an at-the-money call has negative Theta."""
    engine = create_unified_pricing_engine(GeometricBrownianMotion(mu=0.05, sigma=0.2))
    s = np.linspace(0.0, 300.0, 301)
    t = np.linspace(0.0, 0.5, 201)
    prices = engine.price_option(create_unified_european_call(100.0, 0.5), s, time_grid=t)

    theta = engine.compute_greeks(prices, s, time_grid=t)["theta"][0, 100]

    assert np.isclose(theta, bs_call_greeks(100.0, 100.0, 0.05, 0.2, 0.5)[2], atol=0.02)
    assert "theta" not in engine.compute_greeks(prices, s)


def test_heston_greeks_are_spot_and_volatility_derivatives():
    """On the axes x = log S and v: delta = V_x/S, gamma = (V_xx - V_x)/S^2, vega = 2 sqrt(v) V_v."""
    spot = np.geomspace(50.0, 200.0, 401)
    variance = np.array([0.0, 0.01, 0.04, 0.1, 0.25, 0.5])
    surface = spot[:, None] ** 2 + 3.0 * variance
    prices = np.stack([surface, surface])
    calculator = GreeksCalculatorFactory.create_calculator(create_standard_heston())

    greeks = calculator.calculate(prices, np.log(spot), variance, time_grid=np.array([0.0, 1.0]))

    interior = slice(2, -2)
    expected_delta = np.broadcast_to(2.0 * spot[:, None], (401, 6))
    np.testing.assert_allclose(greeks["delta"][interior], expected_delta[interior], rtol=1e-4)
    np.testing.assert_allclose(greeks["gamma"][interior], 2.0, rtol=1e-3)
    np.testing.assert_allclose(greeks["vega"], np.broadcast_to(6.0 * np.sqrt(variance), (401, 6)), atol=1e-9)


def test_sabr_greeks_use_the_forward_and_volatility_axes_directly():
    forward, volatility = np.linspace(80.0, 120.0, 41), np.linspace(0.1, 0.5, 5)
    surface = forward[:, None] ** 2 + 3.0 * volatility
    calculator = GreeksCalculatorFactory.create_calculator(create_sabr_model(alpha=0.3, beta=1.0, rho=-0.2))

    greeks = calculator.calculate(np.stack([surface, surface]), forward, volatility)

    np.testing.assert_allclose(greeks["delta"], np.broadcast_to(2.0 * forward[:, None], (41, 5)), rtol=1e-9)
    np.testing.assert_allclose(greeks["gamma"][2:-2], 2.0, rtol=1e-9)
    np.testing.assert_allclose(greeks["vega"], 3.0, rtol=1e-9)
