"""Base classes for financial instruments.

This module contains the abstract interfaces and base implementations
for all financial instruments in the unified framework.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, field_validator, ConfigDict
from findiff import FinDiff, BoundaryConditions

from finite_difference_options.exceptions import InstrumentError
from ..processes.base import StochasticProcess
from .operators import SpatialOperator


class Instrument(BaseModel):
    """Base class for all financial instruments."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    maturity: float

    @field_validator("maturity")
    @classmethod
    def validate_maturity(cls, v):
        """Validate maturity."""
        if v <= 0:
            raise InstrumentError(f"Invalid instrument parameter: maturity must be positive, got {v}")
        return v

    def payoff(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute payoff at maturity.

        Parameters
        ----------
        state : NDArray[np.float64]
            Underlying asset state(s) at maturity.

        Returns
        -------
        NDArray[np.float64]
            Payoff value(s).
        """
        raise NotImplementedError("Subclasses must implement payoff method")

    def generator(self, s: NDArray[np.float64]) -> FinDiff:
        """Return the discretised infinitesimal generator on the spatial grid.

        This method is used by the PDE solver to construct the spatial operator.

        Parameters
        ----------
        s : NDArray[np.float64]
            Spatial grid for the underlying asset price.

        Returns
        -------
        FinDiff
            Discretised infinitesimal generator.
        """
        raise NotImplementedError("Subclasses must implement generator method")

    def boundary_conditions(self, s: NDArray[np.float64], time_to_maturity: float | None = None) -> BoundaryConditions:
        """Return boundary conditions for the spatial grid.

        The pricing routes call this at every time step, with the time to maturity being solved.

        Parameters
        ----------
        s : NDArray[np.float64]
            Spatial grid for the underlying asset price.
        time_to_maturity : float, optional
            Time to maturity of the boundary values; the full maturity when omitted.

        Returns
        -------
        BoundaryConditions
            Boundary conditions for the spatial grid.
        """
        raise NotImplementedError("Subclasses must implement boundary_conditions method")


class EuropeanOption(Instrument):
    """Base class for European options."""

    strike: float
    model: StochasticProcess

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        arbitrary_types_allowed=True,  # Allow arbitrary types like StochasticProcess
    )

    @field_validator("strike")
    @classmethod
    def validate_strike(cls, v):
        """Validate strike price."""
        if v <= 0:
            raise InstrumentError(f"Invalid option parameter: strike price must be positive, got {v}")
        return v

    def generator(self, s: NDArray[np.float64]) -> FinDiff:
        """Return the discretised infinitesimal generator on the spatial grid."""
        operator = SpatialOperator(self.model)
        return operator.build(s)

    def boundary_conditions(self, s: NDArray[np.float64], time_to_maturity: float | None = None) -> BoundaryConditions:
        """Return boundary conditions for the spatial grid."""
        # This will be implemented by subclasses
        raise NotImplementedError("Subclasses must implement boundary_conditions method")


class EuropeanCall(EuropeanOption):
    """European call option."""

    def payoff(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute call option payoff."""
        return np.maximum(state - self.strike, 0.0)

    def boundary_conditions(self, s: NDArray[np.float64], time_to_maturity: float | None = None) -> BoundaryConditions:
        """Return boundary conditions for the spatial grid."""
        from ..boundary_conditions.builder import BlackScholesBoundaryBuilder

        builder = BlackScholesBoundaryBuilder()
        return builder.build(s, self, time_to_maturity=time_to_maturity)


class EuropeanPut(EuropeanOption):
    """European put option."""

    def payoff(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute put option payoff."""
        return np.maximum(self.strike - state, 0.0)

    def boundary_conditions(self, s: NDArray[np.float64], time_to_maturity: float | None = None) -> BoundaryConditions:
        """Return boundary conditions for the spatial grid."""
        from ..boundary_conditions.builder import BlackScholesBoundaryBuilder

        builder = BlackScholesBoundaryBuilder()
        return builder.build(s, self, time_to_maturity=time_to_maturity)
