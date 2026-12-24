"""Policy iteration for the one-dimensional Black--Scholes obstacle problem."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_banded

from finite_difference_options.exceptions import ValidationError
from finite_difference_options.solvers.black_scholes import _black_scholes_tridiagonal_operator

Array = NDArray[np.float64]


@dataclass(frozen=True)
class LCPLevelDiagnostics:
    """Complementarity diagnostics for one obstacle time step.

    ``residual`` is ``max |min(A value - rhs, value - payoff)|``, which is zero exactly at the LCP solution.
    """

    time_index: int
    tau: float
    iterations: int
    converged: bool
    residual: float
    primal_violation: float
    dual_violation: float
    complementarity: float
    active_nodes: int
    exercise_boundary: float
    reason: str


@dataclass(frozen=True)
class LCPDiagnostics:
    """Aggregated diagnostics for an American/Bermudan LCP solve."""

    exercise_style: str
    levels: tuple[LCPLevelDiagnostics, ...]
    tolerance: float
    max_iterations: int

    @property
    def converged(self) -> bool:
        """Whether every obstacle solve converged."""

        return all(level.converged for level in self.levels)

    @property
    def max_primal_violation(self) -> float:
        """Maximum obstacle violation ``max(payoff - value, 0)``."""

        return max((level.primal_violation for level in self.levels), default=0.0)

    @property
    def max_dual_violation(self) -> float:
        """Maximum negative dual residual violation."""

        return max((level.dual_violation for level in self.levels), default=0.0)

    @property
    def max_complementarity(self) -> float:
        """Maximum componentwise complementarity product."""

        return max((level.complementarity for level in self.levels), default=0.0)

    @property
    def exercise_boundary(self) -> tuple[float, ...]:
        """Exercise-boundary estimate per diagnosed time level: the exercised node nearest the strike."""

        return tuple(level.exercise_boundary for level in self.levels)


@dataclass
class PolicyIterationLCP:
    """One-dimensional Black-Scholes obstacle solver.

    The solver advances the transformed forward time ``tau = T - t`` and solves
    at each exercise date the LCP ``min(A value - rhs, value - payoff) = 0``.
    Each iteration fixes which nodes exercise and solves one tridiagonal system
    (Reisinger and Witte, https://arxiv.org/abs/1012.4976). It stops when
    ``max |min(A value - rhs, value - payoff)| <= tolerance * (1 + max |value|)``.
    """

    theta: float = 1.0
    tolerance: float = 1.0e-8
    max_iterations: int = 10_000
    fail_on_nonconvergence: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.theta <= 1.0:
            raise ValueError("theta must lie in (0, 1] for the LCP solver")
        if self.tolerance <= 0.0 or not np.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        self.last_diagnostics = LCPDiagnostics(
            exercise_style="american",
            levels=(),
            tolerance=self.tolerance,
            max_iterations=self.max_iterations,
        )

    def solve_black_scholes(
        self,
        *,
        spot_grid: Array,
        payoff: Array,
        time_grid: Array,
        strike: float,
        option_type: str,
        risk_free_rate: float,
        dividend_yield: float,
        volatility: float,
        exercise_style: str,
        exercise_dates: tuple[float, ...] = (),
    ) -> Array:
        """Return values ordered by increasing transformed time ``tau``."""

        grid = self._validate_grid(spot_grid)
        payoff_array = np.asarray(payoff, dtype=np.float64)
        if payoff_array.shape != grid.shape:
            raise ValueError("payoff must have the same shape as spot_grid")
        tau_grid = self._validate_time_grid(time_grid)
        option_kind = option_type.lower()
        if option_kind not in {"call", "put"}:
            raise ValueError("option_type must be 'call' or 'put'")
        if exercise_style not in {"american", "bermudan"}:
            raise ValueError("exercise_style must be 'american' or 'bermudan'")
        if not np.isfinite(strike) or strike <= 0.0:
            raise ValueError("strike must be finite and positive")
        if not np.isfinite(risk_free_rate) or not np.isfinite(dividend_yield):
            raise ValueError("risk_free_rate and dividend_yield must be finite")
        if not np.isfinite(volatility) or volatility <= 0.0:
            raise ValueError("volatility must be finite and positive")

        maturity = float(tau_grid[-1])
        exercise_tau = self._exercise_times_in_tau(exercise_style, exercise_dates, maturity)
        self._validate_bermudan_grid_alignment(exercise_style, exercise_tau, tau_grid)
        operator = _black_scholes_tridiagonal_operator(
            grid,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            volatility=volatility,
        )
        identity = np.array([[0.0], [1.0], [0.0]])
        bands = np.stack(operator)

        values = np.empty((len(tau_grid), len(grid)), dtype=np.float64)
        values[0] = payoff_array
        levels: list[LCPLevelDiagnostics] = []

        for step_index, (tau_prev, tau_next) in enumerate(
            zip(tau_grid[:-1], tau_grid[1:], strict=True),
            start=1,
        ):
            dt = float(tau_next - tau_prev)
            system = identity - self.theta * dt * bands
            rhs = _multiply(identity + (1.0 - self.theta) * dt * bands, values[step_index - 1])
            # The operator is zero in the edge rows, so these are the Dirichlet conditions.
            rhs[[0, -1]] = self._boundary_values(
                grid,
                strike=strike,
                option_type=option_kind,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                tau=float(tau_next),
                exercise_tau=tau_grid if exercise_style == "american" else (0.0, *exercise_tau),
            )
            if self._exercise_allowed(exercise_style, float(tau_next), exercise_tau):
                solution, level = self._policy_iteration(
                    system,
                    rhs,
                    payoff_array,
                    grid,
                    option_type=option_kind,
                    tau=float(tau_next),
                    time_index=step_index,
                    exercise=values[step_index - 1] <= payoff_array,
                )
            else:
                solution = _solve(system, rhs)
                level = LCPLevelDiagnostics(
                    time_index=step_index,
                    tau=float(tau_next),
                    iterations=0,
                    converged=True,
                    residual=0.0,
                    primal_violation=0.0,
                    dual_violation=0.0,
                    complementarity=0.0,
                    active_nodes=0,
                    exercise_boundary=0.0,
                    reason="linear_continuation_step",
                )
            values[step_index] = solution
            levels.append(level)

        self.last_diagnostics = LCPDiagnostics(
            exercise_style=exercise_style,
            levels=tuple(levels),
            tolerance=self.tolerance,
            max_iterations=self.max_iterations,
        )
        if self.fail_on_nonconvergence and not self.last_diagnostics.converged:
            worst = max(levels, key=lambda level: level.residual)
            raise ValidationError(
                "American LCP solver did not converge "
                f"(tau={worst.tau:.6g}, iterations={worst.iterations}, residual={worst.residual:.3e})"
            )
        return values

    @staticmethod
    def _validate_grid(spot_grid: Array) -> Array:
        grid = np.asarray(spot_grid, dtype=np.float64)
        if grid.ndim != 1 or len(grid) < 5:
            raise ValueError("American LCP requires a one-dimensional grid with at least five nodes")
        if not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0.0):
            raise ValueError("American LCP grid must be finite and strictly increasing")
        if grid[0] < 0.0:
            raise ValueError("spot grid lower boundary must be non-negative")
        return grid

    @staticmethod
    def _validate_time_grid(time_grid: Array) -> Array:
        grid = np.asarray(time_grid, dtype=np.float64)
        if grid.ndim != 1 or len(grid) < 2:
            raise ValueError("time_grid must be one-dimensional with at least two points")
        if not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0.0):
            raise ValueError("time_grid must be finite and strictly increasing")
        if not np.isclose(grid[0], 0.0, rtol=0.0, atol=1.0e-12):
            raise ValueError("time_grid must start at zero transformed time")
        return grid

    @staticmethod
    def _boundary_values(
        grid: Array,
        *,
        strike: float,
        option_type: str,
        risk_free_rate: float,
        dividend_yield: float,
        tau: float,
        exercise_tau: Sequence[float] | Array,
    ) -> tuple[float, float]:
        """Return the best discounted forward exercise value over the dates still ahead of ``tau``."""
        dates = np.asarray(exercise_tau, dtype=np.float64)
        waits = np.maximum(tau - dates[dates <= tau + 1.0e-10], 0.0)
        spot = grid[0] if option_type == "put" else grid[-1]
        forward = spot * np.exp(-dividend_yield * waits) - strike * np.exp(-risk_free_rate * waits)
        if option_type == "put":
            return float(max(np.max(-forward), 0.0)), 0.0
        return 0.0, float(max(np.max(forward), 0.0))

    @staticmethod
    def _exercise_times_in_tau(
        exercise_style: str,
        exercise_dates: tuple[float, ...],
        maturity: float,
    ) -> tuple[float, ...]:
        if exercise_style == "american":
            return ()
        if not exercise_dates:
            raise ValueError("Bermudan exercise requires exercise_dates")
        taus = []
        previous = -np.inf
        for date in exercise_dates:
            if not np.isfinite(date) or date <= 0.0 or date > maturity:
                raise ValueError("exercise_dates must lie in (0, maturity]")
            if date <= previous:
                raise ValueError("exercise_dates must be strictly increasing")
            previous = date
            tau = maturity - float(date)
            if tau > 1.0e-12:
                taus.append(tau)
        return tuple(sorted(taus))

    @staticmethod
    def _exercise_allowed(exercise_style: str, tau: float, exercise_tau: tuple[float, ...]) -> bool:
        if exercise_style == "american":
            return True
        return any(np.isclose(tau, date, rtol=0.0, atol=1.0e-10) for date in exercise_tau)

    @staticmethod
    def _validate_bermudan_grid_alignment(
        exercise_style: str,
        exercise_tau: tuple[float, ...],
        tau_grid: Array,
    ) -> None:
        if exercise_style != "bermudan":
            return
        missing = [tau for tau in exercise_tau if not np.any(np.isclose(tau_grid, tau, rtol=0.0, atol=1.0e-10))]
        if missing:
            formatted = ", ".join(f"{tau:.12g}" for tau in missing)
            raise ValueError(
                "Bermudan exercise_dates must align with time_grid nodes after maturity-date "
                f"transformation; missing tau nodes: {formatted}"
            )

    def _policy_iteration(
        self,
        system: Array,
        rhs: Array,
        payoff: Array,
        grid: Array,
        *,
        option_type: str,
        tau: float,
        time_index: int,
        exercise: NDArray[np.bool_],
    ) -> tuple[Array, LCPLevelDiagnostics]:
        """Solve ``min(system value - rhs, value - payoff) = 0`` from the policy ``exercise``."""
        converged = False
        for iteration in range(1, self.max_iterations + 1):  # noqa: B007
            value = _solve(np.where(exercise, [[0.0], [1.0], [0.0]], system), np.where(exercise, payoff, rhs))
            value[exercise] = payoff[exercise]
            slack, dual = value - payoff, _multiply(system, value) - rhs
            residual = float(np.max(np.abs(np.minimum(dual, slack))))
            converged = residual <= self.tolerance * (1.0 + float(np.max(np.abs(value))))
            if converged:
                break
            exercise = slack < dual

        interior = slice(1, -1)
        active = np.flatnonzero((slack <= 0.0) & (payoff > 0.0))
        interior_active = active[(active > 0) & (active < len(grid) - 1)]
        boundary = 0.0
        if len(interior_active):
            boundary = float(grid[interior_active[-1 if option_type == "put" else 0]])
        return value, LCPLevelDiagnostics(
            time_index=time_index,
            tau=tau,
            iterations=iteration,
            converged=converged,
            residual=residual,
            primal_violation=float(np.max(-slack[interior], initial=0.0)),
            dual_violation=float(np.max(-dual[interior], initial=0.0)),
            complementarity=float(np.max(np.abs(slack[interior] * dual[interior]), initial=0.0)),
            active_nodes=len(active),
            exercise_boundary=boundary,
            reason="policy_iteration_converged" if converged else "iteration_limit",
        )


def _multiply(bands: Array, vector: Array) -> Array:
    """Multiply the row-aligned ``(lower, diagonal, upper)`` bands by ``vector``."""
    product = bands[1] * vector
    product[1:] += bands[0, 1:] * vector[:-1]
    product[:-1] += bands[2, :-1] * vector[1:]
    return product


def _solve(bands: Array, rhs: Array) -> Array:
    """Solve the tridiagonal system with row-aligned ``(lower, diagonal, upper)`` bands."""
    ordered = np.zeros_like(bands)
    ordered[0, 1:], ordered[1], ordered[2, :-1] = bands[2, :-1], bands[1], bands[0, 1:]
    return solve_banded((1, 1), ordered, rhs)


__all__ = ["LCPDiagnostics", "LCPLevelDiagnostics", "PolicyIterationLCP"]
