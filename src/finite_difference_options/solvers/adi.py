"""ADI (Alternating Direction Implicit) solver for multi-dimensional PDEs.

This module implements a conservative Douglas ADI route for 2D/3D linear
parabolic problems on monotone tensor-product grids. The public solver API uses
calendar-time output order (``solution[0]`` valuation, ``solution[-1]``
terminal/payoff) while the numerical march is performed in forward
``tau = T - t`` time from the terminal condition.

The semi-discrete operator convention is

    u_tau = sum_i A_i u + A_mixed u - reaction * u + source

where each directional component ``A_i`` contains the drift and diagonal
covariance term for one coordinate and ``A_mixed`` contains every off-diagonal
covariance contribution exactly once. ``time_grid`` holds increasing
time-to-maturity nodes. Pass an :class:`AxisGrid` with ``coordinate_system="log"``
for a log-price axis: its edge rows then take the value as linear in the price.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from finite_difference_options.exceptions import ValidationError
from finite_difference_options.grids import AxisGrid, as_axis_grid
from finite_difference_options.solvers._tridiagonal import TridiagonalLU

Array = NDArray[np.float64]


@dataclass
class ADISolver:
    """Douglas ADI solver for 2D/3D parabolic PDEs.

    Parameters
    ----------
    theta
        Douglas implicitness parameter. ``0.5`` is the standard directional
        correction used by the repository's experimental ADI route.
    scheme
        Currently only ``"douglas"`` is implemented and advertised.
    """

    theta: float = 0.5
    scheme: str = "douglas"
    last_diagnostics: dict[str, Any] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.theta <= 1.0:
            raise ValidationError(f"theta must be between 0 and 1, got {self.theta}")
        if self.scheme != "douglas":
            raise ValidationError(f"unsupported ADI scheme {self.scheme!r}; only 'douglas' is implemented")

    def solve_2d(
        self,
        initial_condition: Array,
        drift: Array,
        covariance: Array,
        time_grid: Array,
        spatial_grids: Tuple[Array | AxisGrid, Array | AxisGrid],
        boundary_conditions: Optional[Dict[str, Any]] = None,
        *,
        reaction: Optional[Array | float] = None,
        source: Optional[Array | float] = None,
    ) -> Array:
        """Solve a 2D forward-time parabolic PDE with calendar-time output.

        ``initial_condition`` is the terminal payoff at ``tau=0``. The returned
        array is reversed into public calendar order so that ``result[-1]`` is
        exactly the supplied terminal/payoff surface.
        """
        grids = self._validate_grids(spatial_grids)
        nt = self._validate_time_grid(time_grid)
        nx, ny = len(grids[0]), len(grids[1])
        self._validate_2d_inputs(drift, covariance, initial_condition, nx, ny)
        reaction_field = self._coerce_field("reaction", reaction, (nx, ny), default=0.0)
        source_field = self._coerce_field("source", source, (nx, ny), default=0.0)

        tau_solution = np.zeros((nt, nx, ny), dtype=float)
        positivity_floor = self._uses_positivity_floor(initial_condition, source_field)
        tau_solution[0] = self._apply_boundary_conditions_2d(
            np.asarray(initial_condition, dtype=float).copy(),
            grids,
            boundary_conditions,
        )

        for step in range(nt - 1):
            dt = float(time_grid[step + 1] - time_grid[step])
            next_solution = self._douglas_step_2d(
                tau_solution[step],
                drift,
                covariance,
                reaction_field,
                source_field,
                grids,
                dt,
                boundary_conditions,
            )
            tau_solution[step + 1] = self._apply_positivity_floor(next_solution, enabled=positivity_floor)

        self.last_diagnostics = self._diagnostics(
            dimension=2,
            time_grid=time_grid,
            grids=grids,
            positivity_floor=positivity_floor,
        )
        return tau_solution[::-1]

    def solve_3d(
        self,
        initial_condition: Array,
        drift: Array,
        covariance: Array,
        time_grid: Array,
        spatial_grids: Tuple[Array | AxisGrid, Array | AxisGrid, Array | AxisGrid],
        boundary_conditions: Optional[Dict[str, Any]] = None,
        *,
        reaction: Optional[Array | float] = None,
        source: Optional[Array | float] = None,
    ) -> Array:
        """Solve a 3D forward-time parabolic PDE with calendar-time output."""
        grids = self._validate_grids(spatial_grids)
        nt = self._validate_time_grid(time_grid)
        nx, ny, nz = len(grids[0]), len(grids[1]), len(grids[2])
        self._validate_3d_inputs(drift, covariance, initial_condition, nx, ny, nz)
        reaction_field = self._coerce_field("reaction", reaction, (nx, ny, nz), default=0.0)
        source_field = self._coerce_field("source", source, (nx, ny, nz), default=0.0)

        tau_solution = np.zeros((nt, nx, ny, nz), dtype=float)
        positivity_floor = self._uses_positivity_floor(initial_condition, source_field)
        tau_solution[0] = self._apply_boundary_conditions_3d(
            np.asarray(initial_condition, dtype=float).copy(),
            grids,
            boundary_conditions,
        )

        for step in range(nt - 1):
            dt = float(time_grid[step + 1] - time_grid[step])
            next_solution = self._douglas_step_3d(
                tau_solution[step],
                drift,
                covariance,
                reaction_field,
                source_field,
                grids,
                dt,
                boundary_conditions,
            )
            tau_solution[step + 1] = self._apply_positivity_floor(next_solution, enabled=positivity_floor)

        self.last_diagnostics = self._diagnostics(
            dimension=3,
            time_grid=time_grid,
            grids=grids,
            positivity_floor=positivity_floor,
        )
        return tau_solution[::-1]

    def _douglas_step_2d(
        self,
        u_old: Array,
        drift: Array,
        covariance: Array,
        reaction: Array,
        source: Array,
        grids: tuple[AxisGrid, ...],
        dt: float,
        boundary_conditions: Optional[Dict[str, Any]],
    ) -> Array:
        directional_old = [
            self._directional_operator(u_old, drift, covariance, grids, axis=0),
            self._directional_operator(u_old, drift, covariance, grids, axis=1),
        ]
        full_old = directional_old[0] + directional_old[1]
        full_old += self._mixed_operator(u_old, covariance, grids)
        full_old += -reaction * u_old + source

        predictor = self._apply_boundary_conditions_2d(u_old + dt * full_old, grids, boundary_conditions)
        rhs_x = predictor - self.theta * dt * directional_old[0]
        x_solved = self._solve_direction(rhs_x, drift, covariance, grids, dt, axis=0)
        x_solved = self._apply_boundary_conditions_2d(x_solved, grids, boundary_conditions)

        rhs_y = x_solved - self.theta * dt * directional_old[1]
        y_solved = self._solve_direction(rhs_y, drift, covariance, grids, dt, axis=1)
        return self._apply_boundary_conditions_2d(y_solved, grids, boundary_conditions)

    def _douglas_step_3d(
        self,
        u_old: Array,
        drift: Array,
        covariance: Array,
        reaction: Array,
        source: Array,
        grids: tuple[AxisGrid, ...],
        dt: float,
        boundary_conditions: Optional[Dict[str, Any]],
    ) -> Array:
        directional_old = [
            self._directional_operator(u_old, drift, covariance, grids, axis=0),
            self._directional_operator(u_old, drift, covariance, grids, axis=1),
            self._directional_operator(u_old, drift, covariance, grids, axis=2),
        ]
        full_old = directional_old[0] + directional_old[1] + directional_old[2]
        full_old += self._mixed_operator(u_old, covariance, grids)
        full_old += -reaction * u_old + source

        current = self._apply_boundary_conditions_3d(u_old + dt * full_old, grids, boundary_conditions)
        for axis, old_directional in enumerate(directional_old):
            rhs = current - self.theta * dt * old_directional
            current = self._solve_direction(rhs, drift, covariance, grids, dt, axis=axis)
            current = self._apply_boundary_conditions_3d(current, grids, boundary_conditions)
        return current

    def _validate_2d_inputs(
        self,
        drift: Array,
        covariance: Array,
        initial_condition: Array,
        nx: int,
        ny: int,
    ) -> None:
        if drift.shape != (nx, ny, 2):
            raise ValidationError(f"drift must have shape ({nx}, {ny}, 2), got {drift.shape}")
        if covariance.shape != (nx, ny, 2, 2):
            raise ValidationError(f"covariance must have shape ({nx}, {ny}, 2, 2), got {covariance.shape}")
        if initial_condition.shape != (nx, ny):
            raise ValidationError(f"initial_condition must have shape ({nx}, {ny}), got {initial_condition.shape}")
        self._validate_finite_and_psd(drift, covariance)

    def _validate_3d_inputs(
        self,
        drift: Array,
        covariance: Array,
        initial_condition: Array,
        nx: int,
        ny: int,
        nz: int,
    ) -> None:
        if drift.shape != (nx, ny, nz, 3):
            raise ValidationError(f"drift must have shape ({nx}, {ny}, {nz}, 3), got {drift.shape}")
        if covariance.shape != (nx, ny, nz, 3, 3):
            raise ValidationError(f"covariance must have shape ({nx}, {ny}, {nz}, 3, 3), got {covariance.shape}")
        if initial_condition.shape != (nx, ny, nz):
            raise ValidationError(
                f"initial_condition must have shape ({nx}, {ny}, {nz}), got {initial_condition.shape}"
            )
        self._validate_finite_and_psd(drift, covariance)

    def _validate_finite_and_psd(self, drift: Array, covariance: Array) -> None:
        if not np.all(np.isfinite(drift)):
            raise ValidationError("ADI drift contains non-finite values")
        if not np.all(np.isfinite(covariance)):
            raise ValidationError("ADI covariance contains non-finite values")
        if not np.allclose(covariance, np.swapaxes(covariance, -1, -2), rtol=1e-10, atol=1e-12):
            raise ValidationError("ADI covariance must be symmetric")
        eigenvalues = np.linalg.eigvalsh(covariance.reshape(-1, covariance.shape[-1], covariance.shape[-1]))
        min_eigenvalue = float(np.min(eigenvalues))
        if min_eigenvalue < -1e-10:
            raise ValidationError(
                f"ADI covariance must be positive semi-definite; minimum eigenvalue is {min_eigenvalue:.2e}"
            )

    def _validate_time_grid(self, time_grid: Array) -> int:
        if time_grid.ndim != 1 or len(time_grid) < 2:
            raise ValidationError("time_grid must be a one-dimensional array with at least two nodes")
        if not np.all(np.isfinite(time_grid)):
            raise ValidationError("time_grid contains non-finite values")
        if not np.all(np.diff(time_grid) > 0.0):
            raise ValidationError("time_grid must be strictly increasing")
        return len(time_grid)

    def _validate_grids(self, grids: tuple[Array | AxisGrid, ...]) -> tuple[AxisGrid, ...]:
        validated: list[AxisGrid] = []
        for axis, grid in enumerate(grids):
            try:
                candidate = as_axis_grid(grid, name=f"axis_{axis}")
            except ValidationError as exc:
                raise ValidationError(f"invalid ADI grid axis {axis}: {exc}") from exc
            validated.append(candidate)
        return tuple(validated)

    def _coerce_field(
        self,
        name: str,
        value: Optional[Array | float],
        shape: tuple[int, ...],
        *,
        default: float,
    ) -> Array:
        if value is None:
            return np.full(shape, default, dtype=float)
        field_value = np.asarray(value, dtype=float)
        try:
            result = np.broadcast_to(field_value, shape).astype(float, copy=True)
        except ValueError as exc:
            raise ValidationError(
                f"{name} must be scalar or broadcastable to shape {shape}, got {field_value.shape}"
            ) from exc
        if not np.all(np.isfinite(result)):
            raise ValidationError(f"{name} contains non-finite values")
        return result

    def _directional_operator(
        self,
        u: Array,
        drift: Array,
        covariance: Array,
        grids: tuple[AxisGrid, ...],
        *,
        axis: int,
    ) -> Array:
        speed, variance = drift[..., axis], covariance[..., axis, axis]
        first, second = self._axis_first_second(u, grids[axis], axis=axis)
        operator = 0.5 * variance * second + speed * first
        values, result, speed, variance = (np.moveaxis(field, axis, 0) for field in (u, operator, speed, variance))
        lower, upper = self._edge_slopes(speed, variance, grids[axis])
        result[0] += lower * (values[1] - values[0])
        result[-1] += upper * (values[-1] - values[-2])
        return operator

    @staticmethod
    def _edge_slopes(drift: Array, variance: Array, grid: AxisGrid | Array) -> tuple[Array, Array]:
        """Return what multiplies ``u[1] - u[0]`` and ``u[-1] - u[-2]`` in the two edge rows (axis 0 is the line).

        On a log-price axis the value is taken as linear in the price at the edge. Then ``u_xx = u_x``, so
        drift and diffusion combine into the signed slope ``drift + variance / 2``, and ``u_x`` is the
        one-sided price difference. Other axes drop diffusion and keep only drift that points into the grid.
        """
        axis_grid = as_axis_grid(grid)
        lower_gap, upper_gap = axis_grid[1] - axis_grid[0], axis_grid[-1] - axis_grid[-2]
        if axis_grid.coordinate_system == "log":
            slope = drift + 0.5 * variance
            return slope[0] / np.expm1(lower_gap), -slope[-1] / np.expm1(-upper_gap)
        return np.maximum(drift[0], 0.0) / lower_gap, np.minimum(drift[-1], 0.0) / upper_gap

    def _mixed_operator(self, u: Array, covariance: Array, grids: tuple[AxisGrid, ...]) -> Array:
        result = np.zeros_like(u, dtype=float)
        for axis_a in range(len(grids)):
            first_a = self._axis_first_derivative(u, grids[axis_a], axis=axis_a)
            for axis_b in range(axis_a + 1, len(grids)):
                cross = self._axis_first_derivative(first_a, grids[axis_b], axis=axis_b)
                result += covariance[..., axis_a, axis_b] * cross
        return result

    def _axis_first_second(self, u: Array, grid: AxisGrid | Array, *, axis: int) -> tuple[Array, Array]:
        axis_grid = as_axis_grid(grid, name=f"axis_{axis}")
        first = np.zeros_like(u, dtype=float)
        second = np.zeros_like(u, dtype=float)
        for idx in range(1, len(axis_grid) - 1):
            wl1, wc1, wu1 = axis_grid.local_derivative_weights(idx, order=1)
            wl2, wc2, wu2 = axis_grid.local_derivative_weights(idx, order=2)
            lower, center, upper = self._axis_slices(axis, u.ndim, idx)
            first[center] = wl1 * u[lower] + wc1 * u[center] + wu1 * u[upper]
            second[center] = wl2 * u[lower] + wc2 * u[center] + wu2 * u[upper]
        return first, second

    def _axis_first_derivative(self, u: Array, grid: AxisGrid | Array, *, axis: int) -> Array:
        first, _ = self._axis_first_second(u, grid, axis=axis)
        return first

    def _solve_direction(
        self,
        rhs: Array,
        drift: Array,
        covariance: Array,
        grids: tuple[AxisGrid, ...],
        dt: float,
        *,
        axis: int,
    ) -> Array:
        lower, diag, upper = self._line_systems(
            np.moveaxis(drift[..., axis], axis, -1), np.moveaxis(covariance[..., axis, axis], axis, -1), grids[axis], dt
        )
        lines = np.moveaxis(rhs, axis, -1)
        # The outer couplings of each line are zero, so all lines together are one tridiagonal system.
        solved = TridiagonalLU.factor(lower.ravel(), diag.ravel(), upper.ravel()).solve(lines.ravel())
        return np.moveaxis(solved.reshape(lines.shape), -1, axis)

    def _line_systems(self, drift: Array, variance: Array, grid: AxisGrid, dt: float) -> tuple[Array, Array, Array]:
        """Return the row-aligned bands of ``I - theta dt L`` with the line along the last axis."""
        lower, diag, upper = np.zeros_like(drift), np.ones_like(drift), np.zeros_like(drift)
        for idx in range(1, len(grid) - 1):
            first = grid.local_derivative_weights(idx, order=1)
            second = grid.local_derivative_weights(idx, order=2)
            for band, w1, w2 in zip((lower, diag, upper), first, second, strict=True):
                band[..., idx] -= self.theta * dt * (0.5 * variance[..., idx] * w2 + drift[..., idx] * w1)
        lower_slope, upper_slope = self._edge_slopes(np.moveaxis(drift, -1, 0), np.moveaxis(variance, -1, 0), grid)
        upper[..., 0], lower[..., -1] = -self.theta * dt * lower_slope, self.theta * dt * upper_slope
        diag[..., 0], diag[..., -1] = 1.0 - upper[..., 0], 1.0 - lower[..., -1]
        return lower, diag, upper

    def _axis_slices(self, axis: int, ndim: int, idx: int) -> tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
        lower: list[Any] = [slice(None)] * ndim
        center: list[Any] = [slice(None)] * ndim
        upper: list[Any] = [slice(None)] * ndim
        lower[axis] = idx - 1
        center[axis] = idx
        upper[axis] = idx + 1
        return tuple(lower), tuple(center), tuple(upper)

    def _apply_boundary_conditions_2d(
        self,
        u: Array,
        grids: tuple[AxisGrid, ...],
        boundary_conditions: Optional[Dict[str, Any]],
    ) -> Array:
        if boundary_conditions is None:
            return u
        if hasattr(boundary_conditions, "apply_boundaries"):
            try:
                return boundary_conditions.apply_boundaries(u, grids)
            except Exception as exc:  # pragma: no cover - manager-specific path
                raise ValidationError("2D boundary manager failed during ADI substep") from exc
        if not isinstance(boundary_conditions, dict):
            raise ValidationError("2D boundary_conditions must be a dict or boundary manager")

        result = u.copy()
        for boundary_location, boundary_spec in boundary_conditions.items():
            kind = boundary_spec.get("type")
            value = boundary_spec.get("value", 0.0)
            if boundary_location == "left":
                result[0, :] = self._boundary_values(kind, value, result[1, :])
            elif boundary_location == "right":
                result[-1, :] = self._boundary_values(kind, value, result[-2, :])
            elif boundary_location == "bottom":
                result[:, 0] = self._boundary_values(kind, value, result[:, 1])
            elif boundary_location == "top":
                result[:, -1] = self._boundary_values(kind, value, result[:, -2])
            else:
                raise ValidationError(f"unsupported 2D boundary location {boundary_location!r}")
        return result

    def _apply_boundary_conditions_3d(
        self,
        u: Array,
        grids: tuple[AxisGrid, ...],
        boundary_conditions: Optional[Dict[str, Any]],
    ) -> Array:
        if boundary_conditions is None:
            return u
        if hasattr(boundary_conditions, "apply_boundaries"):
            try:
                return boundary_conditions.apply_boundaries(u, grids)
            except Exception as exc:  # pragma: no cover - manager-specific path
                raise ValidationError("3D boundary manager failed during ADI substep") from exc
        if not isinstance(boundary_conditions, dict):
            raise ValidationError("3D boundary_conditions must be a dict or boundary manager")

        result = u.copy()
        for boundary_location, boundary_spec in boundary_conditions.items():
            kind = boundary_spec.get("type")
            value = boundary_spec.get("value", 0.0)
            if boundary_location == "left":
                result[0, :, :] = self._boundary_values(kind, value, result[1, :, :])
            elif boundary_location == "right":
                result[-1, :, :] = self._boundary_values(kind, value, result[-2, :, :])
            elif boundary_location == "bottom":
                result[:, 0, :] = self._boundary_values(kind, value, result[:, 1, :])
            elif boundary_location == "top":
                result[:, -1, :] = self._boundary_values(kind, value, result[:, -2, :])
            elif boundary_location == "front":
                result[:, :, 0] = self._boundary_values(kind, value, result[:, :, 1])
            elif boundary_location == "back":
                result[:, :, -1] = self._boundary_values(kind, value, result[:, :, -2])
            else:
                raise ValidationError(f"unsupported 3D boundary location {boundary_location!r}")
        return result

    def _boundary_values(self, kind: str, value: Any, neighbour: Array) -> Array | float:
        if kind == "dirichlet":
            return value
        if kind == "zero_gradient":
            return neighbour
        raise ValidationError(f"unsupported ADI boundary condition type {kind!r}")

    def _uses_positivity_floor(self, initial_condition: Array, source: Array) -> bool:
        """Enable a disclosed positivity limiter for nonnegative pricing routes.

        Linear parabolic pricing equations with nonnegative payoff/source satisfy
        a maximum-principle lower bound. The finite-grid Douglas route can create
        roundoff/pre-asymptotic undershoots near nonsmooth payoffs; flooring only
        this explicitly nonnegative route prevents negative option values without
        changing signed manufactured-PDE tests.
        """
        return bool(np.all(initial_condition >= 0.0) and np.all(source >= 0.0))

    def _apply_positivity_floor(self, solution: Array, *, enabled: bool) -> Array:
        if not enabled:
            return solution
        return np.maximum(solution, 0.0)

    def _diagnostics(
        self,
        *,
        dimension: int,
        time_grid: Array,
        grids: tuple[AxisGrid, ...],
        positivity_floor: bool,
    ) -> dict[str, Any]:
        return {
            "scheme": "douglas",
            "dimension": dimension,
            "theta": self.theta,
            "time_orientation": "forward_tau_internal_calendar_output",
            "steps": len(time_grid) - 1,
            "mixed_derivative_pairs": [(a, b) for a in range(dimension) for b in range(a + 1, dimension)],
            "grid_uniformity": [grid.uniform for grid in grids],
            "grid_diagnostics": [grid.to_public_dict() for grid in grids],
            "reaction_treatment": "explicit_predictor_once",
            "source_treatment": "explicit_predictor_once",
            "positivity_floor": positivity_floor,
            "boundary_treatment": "payoff_predictor_and_each_directional_substep",
        }


# Backwards-compatible helper aliases used by legacy tests/docs.
def create_adi_solver(theta: float = 0.5) -> ADISolver:
    """Create ADI solver with specified parameters."""
    return ADISolver(theta=theta)
