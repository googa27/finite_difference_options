"""American/Bermudan obstacle LCP route tests for issue #66."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import norm

from finite_difference_options.exceptions import ValidationError
from finite_difference_options.pricing import (
    UnifiedAmericanOption,
    UnifiedBermudanOption,
    create_unified_american_call,
    create_unified_american_put,
    create_unified_bermudan_put,
    create_unified_european_call,
    create_unified_european_put,
    create_unified_pricing_engine,
)
from finite_difference_options.processes import create_black_scholes_process
from finite_difference_options.processes.nonaffine import ConstantElasticityVariance
from finite_difference_options.solvers import PolicyIterationLCP
from finite_difference_options.validation.black_scholes_parity import black_scholes_call_oracle


def _spot_index(grid: np.ndarray, spot: float = 100.0) -> int:
    return int(np.argmin(np.abs(grid - spot)))


def _american_tree(kind: str, spot: float, strike: float, rate: float, carry: float, sigma: float, steps: int) -> float:
    """Price one year of American exercise as the mean of the ``steps`` and ``steps + 1`` binomial (CRR) trees."""

    def price(n: int) -> float:
        dt, up = 1.0 / n, np.exp(sigma * np.sqrt(1.0 / n))
        weight = (np.exp((rate - carry) * dt) - 1.0 / up) / (up - 1.0 / up)
        sign = 1.0 if kind == "call" else -1.0
        value = np.maximum(sign * (spot * up ** np.arange(-n, n + 1, 2.0) - strike), 0.0)
        for level in range(n - 1, -1, -1):
            held = np.exp(-rate * dt) * (weight * value[1:] + (1.0 - weight) * value[:-1])
            value = np.maximum(held, sign * (spot * up ** np.arange(-level, level + 1, 2.0) - strike))
        return float(value[0])

    return 0.5 * (price(steps) + price(steps + 1))


def _market_setup():
    process = create_black_scholes_process(mu=0.05, sigma=0.20)
    engine = create_unified_pricing_engine(process)
    grid = np.linspace(1.0e-6, 260.0, 121)
    times = np.linspace(0.0, 1.0, 81)
    return engine, grid, times


def test_american_and_bermudan_options_are_distinct_contracts() -> None:
    american = create_unified_american_put(100.0, 1.0)
    bermudan = create_unified_bermudan_put(100.0, 1.0, exercise_dates=(0.5, 1.0))

    assert isinstance(american, UnifiedAmericanOption)
    assert isinstance(bermudan, UnifiedBermudanOption)
    assert american.exercise_style == "american"
    assert bermudan.exercise_style == "bermudan"
    assert bermudan.exercise_dates == (0.5, 1.0)

    with pytest.raises(ValidationError, match="exercise_dates"):
        UnifiedBermudanOption(strike=100.0, maturity=1.0, option_type="put", exercise_dates=(0.75, 0.5))


def test_american_put_satisfies_obstacle_and_complementarity_diagnostics() -> None:
    engine, grid, times = _market_setup()
    option = create_unified_american_put(100.0, 1.0)

    prices = engine.price_option(option, grid, time_grid=times)
    payoff = option.payoff(grid)
    diagnostics = engine.solver.last_lcp_diagnostics

    assert prices.shape == (len(times), len(grid))
    assert_allclose(prices[-1], payoff, atol=1.0e-10)
    assert np.all(prices >= payoff - 5.0e-8)
    assert diagnostics.converged
    assert diagnostics.exercise_style == "american"
    assert diagnostics.max_primal_violation <= 5.0e-8
    assert diagnostics.max_dual_violation <= 5.0e-5
    assert diagnostics.max_complementarity <= 5.0e-4
    assert diagnostics.max_iterations > 0
    assert diagnostics.exercise_boundary[0] > 0.0


def test_american_put_dominates_matched_european_put_at_valuation() -> None:
    engine, grid, times = _market_setup()
    american = create_unified_american_put(100.0, 1.0)
    european = create_unified_european_put(100.0, 1.0)

    american_prices = engine.price_option(american, grid, time_grid=times)
    european_prices = engine.price_option(european, grid, time_grid=times)
    spot_idx = _spot_index(grid)

    assert american_prices[0, spot_idx] >= european_prices[0, spot_idx] - 5.0e-3
    assert american_prices[0, spot_idx] > american.payoff(grid)[spot_idx]


def test_non_dividend_american_call_matches_european_call() -> None:
    engine, grid, times = _market_setup()
    american = create_unified_american_call(100.0, 1.0)
    european = create_unified_european_call(100.0, 1.0)

    american_prices = engine.price_option(american, grid, time_grid=times)
    european_prices = engine.price_option(european, grid, time_grid=times)
    spot_idx = _spot_index(grid)

    assert abs(american_prices[0, spot_idx] - european_prices[0, spot_idx]) <= 0.75
    assert engine.solver.last_lcp_diagnostics.exercise_boundary[0] == 0.0


def test_bermudan_put_orders_between_european_and_american_values() -> None:
    engine, grid, times = _market_setup()
    european = create_unified_european_put(100.0, 1.0)
    bermudan = create_unified_bermudan_put(100.0, 1.0, exercise_dates=(0.25, 0.5, 0.75, 1.0))
    american = create_unified_american_put(100.0, 1.0)

    european_prices = engine.price_option(european, grid, time_grid=times)
    bermudan_prices = engine.price_option(bermudan, grid, time_grid=times)
    bermudan_diagnostics = engine.solver.last_lcp_diagnostics
    american_prices = engine.price_option(american, grid, time_grid=times)
    spot_idx = _spot_index(grid)

    assert european_prices[0, spot_idx] <= bermudan_prices[0, spot_idx] + 5.0e-3
    assert bermudan_prices[0, spot_idx] <= american_prices[0, spot_idx] + 5.0e-3
    assert bermudan_diagnostics.exercise_style == "bermudan"


def test_maturity_only_bermudan_put_uses_discounted_continuation_boundary() -> None:
    spot_grid = np.linspace(0.0, 200.0, 101)
    time_grid = np.linspace(0.0, 1.0, 61)
    strike = 100.0
    rate = 0.05
    payoff = np.maximum(strike - spot_grid, 0.0)
    solver = PolicyIterationLCP(tolerance=1.0e-8, max_iterations=10_000)

    values = solver.solve_black_scholes(
        spot_grid=spot_grid,
        payoff=payoff,
        time_grid=time_grid,
        strike=strike,
        option_type="put",
        risk_free_rate=rate,
        dividend_yield=0.0,
        volatility=0.2,
        exercise_style="bermudan",
        exercise_dates=(1.0,),
    )

    assert values[-1, 0] == pytest.approx(strike * np.exp(-rate), abs=1.0e-10)
    assert solver.last_diagnostics.exercise_boundary[0] == 0.0


def test_bermudan_schedule_must_align_with_time_grid_nodes() -> None:
    engine, grid, _ = _market_setup()
    option = create_unified_bermudan_put(100.0, 1.0, exercise_dates=(0.35,))
    coarse_times = np.linspace(0.0, 1.0, 6)

    with pytest.raises(ValidationError, match="Bermudan exercise_dates must align"):
        engine.price_option(option, grid, time_grid=coarse_times)


def test_bermudan_dates_are_calendar_dates_on_a_nonuniform_grid() -> None:
    """One early date: the value is the discounted mean of max(K - S, European put) at that date."""
    rate, sigma, strike, maturity, date = 0.05, 0.20, 100.0, 1.0, 0.8
    times = np.unique(np.append(np.linspace(0.0, 1.0, 201) ** 2, date))
    engine = create_unified_pricing_engine(create_black_scholes_process(mu=rate, sigma=sigma))
    grid = np.linspace(0.0, 250.0, 251)

    prices = engine.price_option(
        create_unified_bermudan_put(strike, maturity, exercise_dates=(date,)), grid, time_grid=times
    )

    normal = np.linspace(-8.0, 8.0, 20_001)
    spot = 100.0 * np.exp((rate - 0.5 * sigma**2) * date + sigma * np.sqrt(date) * normal)
    tau = maturity - date
    d1 = (np.log(spot / strike) + (rate + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
    held = strike * np.exp(-rate * tau) * norm.cdf(sigma * np.sqrt(tau) - d1) - spot * norm.cdf(-d1)
    expected = np.exp(-rate * date) * np.trapezoid(np.maximum(strike - spot, held) * norm.pdf(normal), normal)
    assert prices[0, 100] == pytest.approx(expected, abs=0.02)

    coarse = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 1.0])
    with pytest.raises(ValidationError, match="Bermudan exercise_dates must align"):
        engine.price_option(create_unified_bermudan_put(strike, maturity, (0.7,)), grid, time_grid=coarse)


def test_non_gbm_process_fails_closed_for_american_lcp_route() -> None:
    process = ConstantElasticityVariance(mu=0.05, sigma=0.20, beta=0.70)
    engine = create_unified_pricing_engine(process)
    grid = np.linspace(1.0e-6, 260.0, 121)
    times = np.linspace(0.0, 1.0, 81)
    option = create_unified_american_put(100.0, 1.0)

    with pytest.raises(ValidationError, match="only one-factor Black-Scholes/GBM"):
        engine.price_option(option, grid, time_grid=times)


def test_lcp_iteration_limit_failure_is_explicit() -> None:
    engine, grid, times = _market_setup()
    option = UnifiedAmericanOption(
        strike=100.0,
        maturity=1.0,
        option_type="put",
        lcp_tolerance=1.0e-14,
        lcp_max_iterations=1,
    )

    with pytest.raises(ValidationError, match="American LCP solver did not converge"):
        engine.price_option(option, grid, time_grid=times)


@pytest.mark.parametrize(
    "exercise", [{"exercise_style": "american"}, {"exercise_style": "bermudan", "exercise_dates": (0.5, 1.0)}]
)
def test_call_without_dividends_keeps_time_value_at_the_truncated_upper_edge(exercise: dict[str, object]) -> None:
    """Never exercised early without dividends, so the edge is ``Smax - K exp(-r tau)``, not ``Smax - K``."""
    grid = np.linspace(0.0, 150.0, 151)
    values = PolicyIterationLCP().solve_black_scholes(
        spot_grid=grid,
        payoff=np.maximum(grid - 100.0, 0.0),
        time_grid=np.linspace(0.0, 1.0, 51),
        strike=100.0,
        option_type="call",
        risk_free_rate=0.05,
        dividend_yield=0.0,
        volatility=0.2,
        **exercise,
    )

    european = black_scholes_call_oracle(spot=140.0, strike=100.0, rate=0.05, sigma=0.2, maturity=1.0)
    assert values[-1, 150] == pytest.approx(150.0 - 100.0 * np.exp(-0.05), abs=1e-10)
    assert values[-1, 140] == pytest.approx(european, abs=0.05)


def test_american_far_field_waits_for_the_best_exercise_time() -> None:
    """For ``r > q > 0`` the deterministic exercise value peaks at an interior waiting time."""
    grid = np.array([80.0, 100.0, 120.0, 140.0, 150.0])
    _, upper = PolicyIterationLCP._boundary_values(
        grid,
        strike=100.0,
        option_type="call",
        risk_free_rate=0.10,
        dividend_yield=0.05,
        tau=10.0,
        exercise_tau=np.linspace(0.0, 10.0, 10_001),
    )

    wait = np.log(0.10 * 100.0 / (0.05 * 150.0)) / (0.10 - 0.05)
    assert upper == pytest.approx(150.0 * np.exp(-0.05 * wait) - 100.0 * np.exp(-0.10 * wait), rel=1e-7)


@pytest.mark.parametrize(
    ("kind", "rate", "carry", "sigma"),
    [("put", 0.05, 0.0, 0.2), ("put", 0.08, 0.03, 0.4), ("call", 0.03, 0.08, 0.2), ("call", 0.05, 0.05, 0.3)],
)
def test_american_prices_match_a_high_resolution_tree(kind: str, rate: float, carry: float, sigma: float) -> None:
    grid = np.linspace(0.0, 400.0, 801)
    sign = 1.0 if kind == "call" else -1.0
    solver = PolicyIterationLCP(theta=0.5)
    values = solver.solve_black_scholes(
        spot_grid=grid,
        payoff=np.maximum(sign * (grid - 100.0), 0.0),
        time_grid=np.linspace(0.0, 1.0, 401) ** 2,
        strike=100.0,
        option_type=kind,
        risk_free_rate=rate,
        dividend_yield=carry,
        volatility=sigma,
        exercise_style="american",
    )

    for spot in (80.0, 100.0, 120.0):
        tree = _american_tree(kind, spot, 100.0, rate, carry, sigma, 2000)
        assert np.interp(spot, grid, values[-1]) == pytest.approx(tree, abs=2.0e-3)
    assert max(level.residual for level in solver.last_diagnostics.levels) <= 1.0e-8 * (1.0 + values.max())
    assert np.mean([level.iterations for level in solver.last_diagnostics.levels]) < 4.0


def test_call_exercise_boundary_is_the_first_exercised_node_above_the_strike() -> None:
    grid = np.linspace(0.0, 250.0, 251)
    payoff = np.maximum(grid - 100.0, 0.0)
    solver = PolicyIterationLCP()
    values = solver.solve_black_scholes(
        spot_grid=grid,
        payoff=payoff,
        time_grid=np.linspace(0.0, 1.0, 51),
        strike=100.0,
        option_type="call",
        risk_free_rate=0.03,
        dividend_yield=0.08,
        volatility=0.2,
        exercise_style="american",
    )

    boundary = solver.last_diagnostics.exercise_boundary
    first_exercised = grid[np.argmax((values[-1] <= payoff) & (payoff > 0.0))]
    assert boundary[-1] == first_exercised
    assert 110.0 < boundary[-1] < 130.0
    assert np.all(np.diff(boundary) >= 0.0)
