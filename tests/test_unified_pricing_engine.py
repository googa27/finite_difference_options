"""Tests for unified pricing engine."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm

from finite_difference_options.pricing import (
    UnifiedEuropeanOption,
    UnifiedBasketOption,
    UnifiedPricingEngine,
    create_unified_european_call,
    create_unified_european_put,
    create_unified_basket_call,
    create_unified_pricing_engine,
    create_log_grid,
    create_linear_grid,
)
from finite_difference_options.processes import (
    GeometricBrownianMotion,
    create_black_scholes_process,
    create_standard_heston,
)
from finite_difference_options.exceptions import ValidationError
from finite_difference_options.validation.heston_oracle import HestonOracleCase, heston_call_oracle


class TestUnifiedEuropeanOption:
    """Test unified European option."""

    def test_european_call_initialization(self):
        """Test European call initialization."""
        option = UnifiedEuropeanOption(strike=100.0, maturity=1.0, option_type="call")
        assert option.strike == 100.0
        assert option.maturity == 1.0
        assert option.option_type == "call"

    def test_european_put_initialization(self):
        """Test European put initialization."""
        option = UnifiedEuropeanOption(strike=100.0, maturity=1.0, option_type="put")
        assert option.option_type == "put"

    def test_parameter_validation(self):
        """Test parameter validation."""
        # Invalid strike
        with pytest.raises(ValidationError, match="strike"):
            UnifiedEuropeanOption(strike=-100.0, maturity=1.0)

        # Invalid maturity
        with pytest.raises(ValidationError, match="maturity"):
            UnifiedEuropeanOption(strike=100.0, maturity=-1.0)

        # Invalid option type
        with pytest.raises(ValidationError, match="option_type must be"):
            UnifiedEuropeanOption(strike=100.0, maturity=1.0, option_type="invalid")

    def test_call_payoff_1d(self):
        """Test call option payoff computation."""
        option = UnifiedEuropeanOption(strike=100.0, maturity=1.0, option_type="call")
        price_grid = np.array([80.0, 90.0, 100.0, 110.0, 120.0])

        payoff = option.payoff(price_grid)
        expected = np.array([0.0, 0.0, 0.0, 10.0, 20.0])
        assert_allclose(payoff, expected)

    def test_put_payoff_1d(self):
        """Test put option payoff computation."""
        option = UnifiedEuropeanOption(strike=100.0, maturity=1.0, option_type="put")
        price_grid = np.array([80.0, 90.0, 100.0, 110.0, 120.0])

        payoff = option.payoff(price_grid)
        expected = np.array([20.0, 10.0, 0.0, 0.0, 0.0])
        assert_allclose(payoff, expected)

    def test_payoff_2d_grid(self):
        """Test payoff with 2D price grid."""
        option = UnifiedEuropeanOption(strike=100.0, maturity=1.0, option_type="call")

        # Create 2D grid (e.g., for Heston model: price x volatility)
        s_grid = np.array([90.0, 100.0, 110.0])
        v_grid = np.array([0.04, 0.09])

        # For European option, only first grid (price) matters
        payoff = option.payoff(s_grid, v_grid)
        expected = np.array([0.0, 0.0, 10.0])  # Based on s_grid only
        assert_allclose(payoff, expected)

    def test_no_grids_error(self):
        """Test error when no grids provided."""
        option = UnifiedEuropeanOption(strike=100.0, maturity=1.0)

        with pytest.raises(ValidationError, match="At least one grid required"):
            option.payoff()


class TestUnifiedBasketOption:
    """Test unified basket option."""

    def test_basket_call_initialization(self):
        """Test basket call initialization."""
        strikes = np.array([100.0, 110.0])
        weights = np.array([0.6, 0.4])

        option = UnifiedBasketOption(strikes=strikes, weights=weights, maturity=1.0, option_type="call")
        assert_array_equal(option.strikes, strikes)
        assert_array_equal(option.weights, weights)
        assert option.maturity == 1.0
        assert option.option_type == "call"

    def test_parameter_validation(self):
        """Test basket option parameter validation."""
        # Mismatched strikes and weights
        with pytest.raises(ValidationError, match="strikes and weights must have same length"):
            UnifiedBasketOption(strikes=np.array([100.0]), weights=np.array([0.6, 0.4]), maturity=1.0)

        # Negative strike
        with pytest.raises(ValidationError, match="All strikes must be positive"):
            UnifiedBasketOption(
                strikes=np.array([-100.0, 110.0]),
                weights=np.array([0.6, 0.4]),
                maturity=1.0,
            )

    def test_basket_call_payoff_2d(self):
        """Test basket call payoff computation."""
        strikes = np.array([100.0, 110.0])
        weights = np.array([0.6, 0.4])

        option = UnifiedBasketOption(strikes=strikes, weights=weights, maturity=1.0, option_type="call")

        # Create 2D grids
        s1_grid = np.array([90.0, 100.0, 110.0])
        s2_grid = np.array([100.0, 120.0])

        payoff = option.payoff(s1_grid, s2_grid)

        # Basket strike = 0.6 * 100 + 0.4 * 110 = 104
        # Basket values at each grid point:
        # (90, 100): 0.6*90 + 0.4*100 = 94 -> max(94-104, 0) = 0
        # (90, 120): 0.6*90 + 0.4*120 = 102 -> max(102-104, 0) = 0
        # (100, 100): 0.6*100 + 0.4*100 = 100 -> max(100-104, 0) = 0
        # (100, 120): 0.6*100 + 0.4*120 = 108 -> max(108-104, 0) = 4
        # (110, 100): 0.6*110 + 0.4*100 = 106 -> max(106-104, 0) = 2
        # (110, 120): 0.6*110 + 0.4*120 = 114 -> max(114-104, 0) = 10

        expected = np.array([[0.0, 0.0], [0.0, 4.0], [2.0, 10.0]])
        assert_allclose(payoff, expected)

    def test_basket_put_payoff_2d(self):
        """Test basket put payoff computation."""
        strikes = np.array([100.0, 110.0])
        weights = np.array([0.6, 0.4])

        option = UnifiedBasketOption(strikes=strikes, weights=weights, maturity=1.0, option_type="put")

        s1_grid = np.array([90.0, 100.0])
        s2_grid = np.array([100.0])

        payoff = option.payoff(s1_grid, s2_grid)

        # Basket strike = 104
        # (90, 100): basket = 94 -> max(104-94, 0) = 10
        # (100, 100): basket = 100 -> max(104-100, 0) = 4

        expected = np.array([[10.0], [4.0]])
        assert_allclose(payoff, expected)

    def test_wrong_number_of_grids(self):
        """Test error with wrong number of grids."""
        option = UnifiedBasketOption(strikes=np.array([100.0, 110.0]), weights=np.array([0.6, 0.4]), maturity=1.0)

        with pytest.raises(ValidationError, match="Expected 2 grids, got 1"):
            option.payoff(np.array([100.0]))


class TestUnifiedPricingEngine:
    """Test unified pricing engine."""

    def test_engine_initialization_1d(self):
        """Test engine initialization with 1D process."""
        process = GeometricBrownianMotion(mu=0.05, sigma=0.2)
        engine = UnifiedPricingEngine(process)

        assert engine.process is process
        assert engine.solver is not None

    def test_engine_initialization_2d(self):
        """Test engine initialization with 2D process."""
        process = create_standard_heston()
        engine = UnifiedPricingEngine(process)

        assert engine.process is process
        assert engine.solver is not None

    def test_price_option_1d_gbm(self):
        """Test option pricing with 1D GBM."""
        process = create_black_scholes_process(0.05, 0.2)
        engine = UnifiedPricingEngine(process)

        option = create_unified_european_call(100.0, 0.25)
        s_grid = create_log_grid(50.0, 150.0, 21, center=100.0)
        time_grid = np.linspace(0, 0.25, 10)

        prices = engine.price_option(option, s_grid, time_grid=time_grid)

        # Check dimensions
        assert prices.shape == (len(time_grid), len(s_grid))

        # Check that prices are non-negative
        assert np.all(prices >= 0)

        # Check terminal condition matches payoff
        terminal_payoff = option.payoff(s_grid)
        assert_allclose(prices[-1], terminal_payoff, rtol=1e-10)

    def test_price_option_2d_heston(self):
        """Test option pricing with 2D Heston."""
        process = create_standard_heston()
        engine = UnifiedPricingEngine(process)

        option = create_unified_european_call(100.0, 0.25)
        spot_grid = create_log_grid(50.0, 150.0, 11, center=100.0)
        x_grid = np.log(spot_grid)
        v_grid = create_linear_grid(0.01, 0.5, 6)
        time_grid = np.linspace(0, 0.25, 5)

        prices = engine.price_option(option, x_grid, v_grid, time_grid=time_grid)

        # Check dimensions
        assert prices.shape == (len(time_grid), len(x_grid), len(v_grid))

        # Check that prices are non-negative
        assert np.all(prices >= 0)

        # Check terminal condition.  European options depend on spot, which the
        # engine obtains from Heston's log-spot coordinate via explicit metadata.
        terminal_payoff = option.payoff(spot_grid).reshape(-1, 1)
        expected_terminal = np.broadcast_to(terminal_payoff, (len(x_grid), len(v_grid)))
        assert_allclose(prices[-1], expected_terminal, rtol=1e-10)

    def test_price_option_wrong_dimensions(self):
        """Test error with wrong number of grids."""
        process = create_standard_heston()  # 2D process
        engine = UnifiedPricingEngine(process)

        option = create_unified_european_call(100.0, 0.25)
        s_grid = create_log_grid(50.0, 150.0, 11)

        # Only provide 1 grid for 2D process
        with pytest.raises(ValidationError, match="Expected 2 grids, got 1"):
            engine.price_option(option, s_grid)

    def test_compute_greeks_1d(self):
        """Test Greeks computation for 1D process."""
        process = create_black_scholes_process(0.05, 0.2)
        engine = UnifiedPricingEngine(process)

        # Create simple price array
        s_grid = np.linspace(80, 120, 21)
        time_grid = np.linspace(0, 0.25, 5)

        # Mock price array (increasing with spot)
        prices = np.zeros((len(time_grid), len(s_grid)))
        for i, s in enumerate(s_grid):
            prices[:, i] = max(s - 100, 0)  # Call payoff

        greeks = engine.compute_greeks(prices, s_grid, time_grid=time_grid)

        assert "delta" in greeks
        assert "gamma" in greeks
        assert "theta" in greeks

        # Check shapes
        assert greeks["delta"].shape == (len(s_grid),)
        assert greeks["gamma"].shape == (len(s_grid),)
        assert greeks["theta"].shape == prices.shape

    def test_compute_greeks_2d(self):
        """Test Greeks computation for 2D process."""
        process = create_standard_heston()
        engine = UnifiedPricingEngine(process)

        s_grid = np.linspace(80, 120, 11)
        v_grid = np.linspace(0.01, 0.5, 6)
        time_grid = np.linspace(0, 0.25, 3)

        # Mock price array
        prices = np.zeros((len(time_grid), len(s_grid), len(v_grid)))
        for i, s in enumerate(s_grid):
            for j, _v in enumerate(v_grid):
                prices[:, i, j] = max(s - 100, 0)

        greeks = engine.compute_greeks(prices, s_grid, v_grid, time_grid=time_grid)

        assert "delta" in greeks
        assert "gamma" in greeks
        assert "vega" in greeks
        assert "theta" in greeks

        # Check shapes
        assert greeks["delta"].shape == (len(s_grid), len(v_grid))
        assert greeks["gamma"].shape == (len(s_grid), len(v_grid))
        assert greeks["vega"].shape == (len(s_grid), len(v_grid))
        assert greeks["theta"].shape == prices.shape


class TestConvenienceFunctions:
    """Test convenience functions."""

    def test_create_unified_european_call(self):
        """Test unified European call creation."""
        option = create_unified_european_call(100.0, 1.0)
        assert isinstance(option, UnifiedEuropeanOption)
        assert option.strike == 100.0
        assert option.maturity == 1.0
        assert option.option_type == "call"

    def test_create_unified_european_put(self):
        """Test unified European put creation."""
        option = create_unified_european_put(100.0, 1.0)
        assert isinstance(option, UnifiedEuropeanOption)
        assert option.option_type == "put"

    def test_create_unified_basket_call(self):
        """Test unified basket call creation."""
        strikes = np.array([100.0, 110.0])
        weights = np.array([0.6, 0.4])

        option = create_unified_basket_call(strikes, weights, 1.0)
        assert isinstance(option, UnifiedBasketOption)
        assert_array_equal(option.strikes, strikes)
        assert_array_equal(option.weights, weights)
        assert option.option_type == "call"

    def test_create_unified_pricing_engine(self):
        """Test unified pricing engine creation."""
        process = create_black_scholes_process(0.05, 0.2)
        engine = create_unified_pricing_engine(process)

        assert isinstance(engine, UnifiedPricingEngine)
        assert engine.process is process

    def test_create_log_grid(self):
        """Test logarithmic grid creation."""
        grid = create_log_grid(50.0, 200.0, 11)

        assert len(grid) == 11
        assert grid[0] == 50.0
        assert grid[-1] == 200.0
        assert np.all(np.diff(grid) > 0)  # Increasing

    def test_create_log_grid_centered(self):
        """Test centered logarithmic grid creation."""
        grid = create_log_grid(50.0, 200.0, 11, center=100.0)

        assert len(grid) == 11
        assert 50.0 <= grid[0] <= 200.0
        assert 50.0 <= grid[-1] <= 200.0

        # Should be roughly centered around 100
        center_idx = len(grid) // 2
        assert 90.0 <= grid[center_idx] <= 110.0

    def test_create_log_grid_centered_stays_monotone_when_bounds_are_asymmetric(self):
        """Centered log grids must not clamp after overshooting a bound."""
        grid = create_log_grid(50.0, 150.0, 21, center=100.0)

        assert grid[0] == 50.0
        assert grid[-1] == 150.0
        assert np.all(np.diff(grid) > 0)

    def test_create_linear_grid(self):
        """Test linear grid creation."""
        grid = create_linear_grid(0.0, 1.0, 11)

        assert len(grid) == 11
        assert grid[0] == 0.0
        assert grid[-1] == 1.0
        assert_allclose(np.diff(grid), 0.1, rtol=1e-10)


class TestPricingEngineIntegration:
    """Integration tests for unified pricing engine."""

    def test_gbm_call_pricing_integration(self):
        """Test complete GBM call pricing workflow."""
        # Set up Black-Scholes parameters
        process = create_black_scholes_process(0.05, 0.2)
        engine = create_unified_pricing_engine(process)

        # Create option
        option = create_unified_european_call(100.0, 0.25)

        # Create grids
        s_grid = create_log_grid(50.0, 150.0, 21, center=100.0)
        time_grid = np.linspace(0, 0.25, 10)

        # Price option
        prices = engine.price_option(option, s_grid, time_grid=time_grid)

        # Extract price at spot = 100
        s_idx = np.argmin(np.abs(s_grid - 100.0))
        option_price = prices[0, s_idx]  # At t=0

        # Black-Scholes value 4.6150; the 21-node log grid leaves a discretization error below 0.15
        assert option_price == pytest.approx(4.6150, abs=0.15)

        # Compute Greeks
        greeks = engine.compute_greeks(prices, s_grid)

        # Delta should be around 0.5 for ATM call
        delta_atm = greeks["delta"][s_idx]
        assert 0.3 <= delta_atm <= 0.7

    @pytest.mark.parametrize(
        ("option_type", "grid", "expected"),
        [
            ("put", np.linspace(60.0, 300.0, 241), 5.5735),
            ("call", np.linspace(0.0, 150.0, 151), 10.4506),
        ],
    )
    def test_truncated_grid_matches_black_scholes(self, option_type, grid, expected):
        """Edges near the strike must follow the remaining maturity and the truncated spot."""
        engine = create_unified_pricing_engine(create_black_scholes_process(0.05, 0.2))
        option = UnifiedEuropeanOption(strike=100.0, maturity=1.0, option_type=option_type)

        prices = engine.price_option(option, grid, time_grid=np.linspace(0.0, 1.0, 201))

        assert np.interp(100.0, grid, prices[0]) == pytest.approx(expected, abs=0.01)

    @pytest.mark.parametrize(
        "times",
        [np.linspace(0.0, 1.0, 101) ** 2, 1.0 - np.linspace(1.0, 0.0, 101) ** 2],
        ids=["dense_at_valuation", "dense_at_maturity"],
    )
    def test_nonuniform_calendar_grid_dates_every_row(self, times):
        """Row i must be the Black-Scholes value at calendar time times[i], and Theta its calendar derivative."""

        def exact(tau):
            d1 = 0.07 * np.sqrt(tau) / 0.2
            return 100.0 * norm.cdf(d1) - 100.0 * np.exp(-0.05 * tau) * norm.cdf(d1 - 0.2 * np.sqrt(tau))

        engine = create_unified_pricing_engine(create_black_scholes_process(0.05, 0.2))
        grid = np.linspace(0.0, 300.0, 301)
        prices = engine.price_option(create_unified_european_call(100.0, 1.0), grid, time_grid=times)
        theta = engine.compute_greeks(prices, grid, time_grid=times)["theta"][0, 100]

        for row in (0, 25, 50, 75):
            assert prices[row, 100] == pytest.approx(exact(1.0 - times[row]), abs=0.02)
        assert theta == pytest.approx(-6.4140, abs=0.05)

    def test_nonuniform_calendar_grid_dates_heston_rows(self):
        """The ADI route follows the same calendar grid as the one-dimensional routes."""
        times = np.linspace(0.0, 1.0, 61) ** 2
        row = 42
        engine = create_unified_pricing_engine(create_standard_heston(0.03, 1.5, 0.04, 0.3, -0.5))
        log_spot, variance = np.log(100.0) + np.linspace(-1.2, 1.2, 61), np.linspace(0.0, 0.4, 41)

        prices = engine.price_option(create_unified_european_call(100.0, 1.0), log_spot, variance, time_grid=times)

        case = HestonOracleCase(100.0, 100.0, 0.03, 0.0, float(1.0 - times[row]), 0.04, 1.5, 0.04, 0.3, -0.5)
        assert prices[row, 30, 4] == pytest.approx(heston_call_oracle(case), abs=0.1)

    def test_heston_call_pricing_integration(self):
        """Test complete Heston call pricing workflow."""
        # Set up Heston parameters
        process = create_standard_heston()
        engine = create_unified_pricing_engine(process)

        # Create option
        option = create_unified_european_call(100.0, 0.25)

        # Create grids
        spot_grid = create_log_grid(50.0, 150.0, 15, center=100.0)
        x_grid = np.log(spot_grid)
        v_grid = create_linear_grid(0.01, 0.3, 8)
        time_grid = np.linspace(0, 0.25, 6)

        # Price option
        prices = engine.price_option(option, x_grid, v_grid, time_grid=time_grid)

        # Extract price at spot = 100, variance = 0.04
        s_idx = np.argmin(np.abs(spot_grid - 100.0))
        v_idx = np.argmin(np.abs(v_grid - 0.04))
        option_price = prices[0, s_idx, v_idx]

        # Current ADI smoke solver is intentionally coarse; exact Heston accuracy is
        # covered by the independent Fourier oracle tests.
        assert 1.0 <= option_price <= 20.0

        # Compute Greeks
        greeks = engine.compute_greeks(prices, x_grid, v_grid)

        # Check that Greeks have reasonable values
        delta_atm = greeks["delta"][s_idx, v_idx]
        vega_atm = greeks["vega"][s_idx, v_idx]

        spot_delta_atm = delta_atm / spot_grid[s_idx]
        assert 0.2 <= spot_delta_atm <= 0.8
        assert vega_atm >= 0  # Vega should be positive for calls

    def test_heston_basket_option_pricing_fails_closed_on_variance_factor(self):
        """Basket payoffs must not treat Heston variance as a second asset."""
        process = create_standard_heston()
        engine = create_unified_pricing_engine(process)

        strikes = np.array([100.0, 100.0])
        weights = np.array([0.5, 0.5])
        option = create_unified_basket_call(strikes, weights, 0.25)

        s_grid = create_log_grid(80.0, 120.0, 9)
        v_grid = create_linear_grid(0.01, 0.25, 9)
        time_grid = np.linspace(0, 0.25, 5)

        with pytest.raises(ValidationError, match="tradable spot.*variance"):
            engine.price_option(option, s_grid, v_grid, time_grid=time_grid)


class TestErrorHandling:
    """Test error handling in unified pricing engine."""

    def test_unsupported_dimension_error(self):
        """Test error for unsupported process dimensions."""
        # This would require creating a 4D+ process, which we don't have
        # Skip for now as our framework supports up to 3D
        pass

    def test_invalid_time_grid(self):
        """Test handling of invalid time grids."""
        process = create_black_scholes_process(0.05, 0.2)
        engine = create_unified_pricing_engine(process)
        option = create_unified_european_call(100.0, 0.25)
        s_grid = create_log_grid(50.0, 150.0, 11)

        # Empty time grid should use default
        prices = engine.price_option(option, s_grid, time_grid=np.array([]))
        assert prices.shape[0] > 0  # Should create default time grid

    def test_custom_time_grid_must_span_instrument_maturity(self):
        """Custom grids must cover the full valuation-to-maturity horizon."""
        process = create_black_scholes_process(0.05, 0.2)
        engine = create_unified_pricing_engine(process)
        option = create_unified_european_call(100.0, 0.25)
        s_grid = create_log_grid(50.0, 150.0, 11)

        with pytest.raises(ValidationError, match="span"):
            engine.price_option(option, s_grid, time_grid=np.array([0.0, 0.10]))

    def test_boundary_condition_defaults(self):
        """Test that default boundary conditions are created."""
        process = create_black_scholes_process(0.05, 0.2)
        engine = create_unified_pricing_engine(process)
        option = create_unified_european_call(100.0, 0.25)
        s_grid = create_log_grid(50.0, 150.0, 11)

        # Should work without explicit boundary conditions
        prices = engine.price_option(option, s_grid)
        assert prices.shape == (50, len(s_grid))  # Default time grid size
