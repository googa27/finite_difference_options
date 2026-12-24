"""Greeks calculator interface for PDE pricing.

The module exposes a small strategy surface that maps a computed price surface
into first-order and second-order sensitivities (Delta/Gamma/Theta/Vega, where
supported).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional

import numpy as np
from numpy.typing import NDArray

from ..processes.base import FactorRole, ProcessFactorMetadata, StochasticProcess
from finite_difference_options.exceptions import ValidationError


class GreeksCalculator(ABC):
    """Abstract base class for computing option Greeks from price grids."""

    def calculate(
        self,
        prices: NDArray[np.float64],
        *grids: NDArray[np.float64],
        time_grid: Optional[NDArray[np.float64]] = None,
    ) -> Dict[str, NDArray[np.float64]]:
        """Calculate option Greeks.

        Parameters
        ----------
        prices : NDArray[np.float64]
            Option prices on the grid.
        *grids : NDArray[np.float64]
            Spatial grids.
        time_grid : NDArray[np.float64], optional
            Time grid.

        Returns
        -------
        Dict[str, NDArray[np.float64]]
            Dictionary of Greeks.
        """
        raise NotImplementedError

    @abstractmethod
    def delta(self, grid: NDArray[np.float64], s: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return Delta values across the price grid."""

    @abstractmethod
    def gamma(self, grid: NDArray[np.float64], s: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return Gamma values across the price grid."""

    @abstractmethod
    def theta(self, grid: NDArray[np.float64], t: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return Theta values across the price grid."""


class FDCalculator1D(GreeksCalculator):
    """Finite-difference Greeks calculator for one-dimensional processes.

    Prices are in calendar-time order (``prices[0]`` is the valuation date).
    Returns spatial Greeks with shape ``(n_s,)`` for Delta/Gamma and, when
    ``time_grid`` is given, the calendar Theta ``dV/dt`` with shape
    ``(n_t, n_s)``.
    """

    def __init__(self) -> None:
        """Initialize calculator."""
        from .finite_difference import FiniteDifferenceGreeks

        self._fd_greeks = FiniteDifferenceGreeks()

    def calculate(
        self,
        prices: NDArray[np.float64],
        *grids: NDArray[np.float64],
        time_grid: Optional[NDArray[np.float64]] = None,
    ) -> Dict[str, NDArray[np.float64]]:
        """Calculate Greeks for 1D process."""
        if len(grids) != 1:
            raise ValidationError("1D calculator requires exactly one grid")

        s_grid = grids[0]

        greeks: Dict[str, NDArray[np.float64]] = {}
        greeks["delta"] = self.delta(prices, s_grid)
        greeks["gamma"] = self.gamma(prices, s_grid)
        if time_grid is not None:
            # ``theta`` differentiates in time to maturity; these prices are in calendar order.
            greeks["theta"] = -self.theta(prices, time_grid)

        # For the test expectations, return spatial dimensions only for delta/gamma
        # and full shape for theta
        greeks["delta"] = greeks["delta"][0]  # Take first time step
        greeks["gamma"] = greeks["gamma"][0]  # Take first time step
        # theta already has the full shape

        return greeks

    def delta(self, grid: NDArray[np.float64], s: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return Delta values across the price grid."""

        return self._fd_greeks.delta(grid, s)

    def gamma(self, grid: NDArray[np.float64], s: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return Gamma values across the price grid."""

        return self._fd_greeks.gamma(grid, s)

    def theta(self, grid: NDArray[np.float64], t: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return Theta values across the price grid."""

        return self._fd_greeks.theta(grid, t)


class FDCalculator2D(GreeksCalculator):
    """Finite-difference Greeks calculator for two-dimensional processes.

    The implementation returns Delta/Gamma/Vega as first-time-step spatial
    slices (``(n_x, n_y)``) and, when ``time_grid`` is given, the calendar
    Theta ``dV/dt`` on the full time grid. ``prices[0]`` is the valuation date.

    Delta and Gamma are derivatives in the spot and Vega in the volatility,
    whatever the state axes are. For ``x = log S`` and ``v = sigma**2``::

        delta = V_x / S,  gamma = (V_xx - V_x) / S**2,  vega = 2 sqrt(v) V_v

    A process without a variance or volatility axis has no ``"vega"`` entry.
    """

    def __init__(self, factors: tuple[ProcessFactorMetadata, ...]) -> None:
        """Initialize calculator with the factors of the two state axes."""
        from .finite_difference import FiniteDifferenceGreeks

        self._factors = factors
        self._fd_greeks = FiniteDifferenceGreeks()

    def calculate(
        self,
        prices: NDArray[np.float64],
        *grids: NDArray[np.float64],
        time_grid: Optional[NDArray[np.float64]] = None,
    ) -> Dict[str, NDArray[np.float64]]:
        """Calculate Greeks for 2D process."""
        if len(grids) != 2:
            raise ValidationError("2D calculator requires exactly two grids")

        s_grid, v_grid = grids
        spot_factor, volatility_factor = self._factors
        value = prices[:1]

        greeks: Dict[str, NDArray[np.float64]] = {}
        delta, gamma = self.delta(value, s_grid)[0], self.gamma(value, s_grid)[0]
        if spot_factor.coordinate == "log_spot":
            spot = np.exp(s_grid)[:, None]
            delta, gamma = delta / spot, (gamma - delta) / spot**2
        greeks["delta"], greeks["gamma"] = delta, gamma
        if time_grid is not None:
            # ``theta`` differentiates in time to maturity; these prices are in calendar order.
            greeks["theta"] = -self.theta(prices, time_grid)

        if volatility_factor.role in {FactorRole.VARIANCE, FactorRole.VOLATILITY}:
            vega = np.gradient(prices[0], v_grid, axis=1)
            if volatility_factor.role is FactorRole.VARIANCE:
                vega = 2.0 * np.sqrt(v_grid) * vega
            greeks["vega"] = vega

        return greeks

    def delta(self, grid: NDArray[np.float64], s: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return Delta values across the price grid."""

        return self._fd_greeks.delta(grid, s)

    def gamma(self, grid: NDArray[np.float64], s: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return Gamma values across the price grid."""

        return self._fd_greeks.gamma(grid, s)

    def theta(self, grid: NDArray[np.float64], t: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return Theta values across the price grid."""

        return self._fd_greeks.theta(grid, t)


class GreeksCalculatorFactory:
    """Factory for creating appropriate Greeks calculators."""

    @staticmethod
    def create_calculator(process: StochasticProcess) -> GreeksCalculator:
        """Create appropriate Greeks calculator for process.

        Parameters
        ----------
        process : StochasticProcess
            Stochastic process for the underlying asset(s).

        Returns
        -------
        GreeksCalculator
            Appropriate Greeks calculator for the process.
        """
        if process.dimension.is_univariate:
            return FDCalculator1D()
        else:
            return FDCalculator2D(process.factor_metadata())
