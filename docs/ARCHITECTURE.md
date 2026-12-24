# Finite Difference Options — Architecture Specification

**Status:** Canonical target architecture  
**Audit baseline:** 2026-06-26  
**Repository:** `googa27/finite_difference_options`  
**Default branch:** `main`  
**Portfolio epic:** [`haircut-engine` #62](https://github.com/googa27/haircut-engine/issues/62)  
**Local modernization epic:** [#50](https://github.com/googa27/finite_difference_options/issues/50)

---

## 1. Architectural mission

Finite Difference Options provides reusable and independently verifiable finite-difference mechanisms for parabolic, obstacle and related pricing PDEs. It is a numerical library first; products, APIs, CLIs, UIs, reports and frontend clients are outer adapters.

The core invariant is:

```text
explicit PDE + conventions
        ↓
typed FD problem
        ↓
grid + differential operators + boundary algebra
        ↓
time / ADI / LCP policy
        ↓
solution + Greeks + residual/convergence/performance diagnostics
```

No layer may fabricate coefficients, infer generic boundaries from product strings or hide a solver fallback.

## 2. Federated portfolio context

```mermaid
flowchart LR
  H[Haircut Engine generic solver contract] --> A[FD integration adapter]
  A --> C[Native FD contracts]
  C --> G[Grids]
  C --> O[Operators]
  C --> B[Boundary conditions]
  G --> T[Time integration / ADI / LCP]
  O --> T
  B --> T
  T --> R[Results / Greeks / diagnostics]

  PDP[PDP] -. no dependency .-> C
  FEM[finite_element_options] -. no production dependency .-> C
```

Repository ownership:

- `finite_difference_options` owns reusable FD numerical mechanisms and FD-specific diagnostics.
- `haircut-engine` owns domain/CASCADE policy, solver routing and portfolio evidence.
- `finite_element_options` owns production FEM mechanisms.
- `PDP` owns data acquisition and data-product contracts.

Cross-repository integration uses versioned wheels, contracts and parity fixtures—not Git submodules or source-tree imports.

## 3. Audit findings and decisions

| Finding | Risk | Decision / owner |
|---|---|---|
| `pyproject.toml` contains only Ruff settings | No installable project metadata, dependency contract or wheel definition | Complete package foundation under #51 |
| Runtime dependencies live only in pinned requirements files | Consumers cannot resolve a published library correctly | PEP 621 runtime ranges plus development lock |
| Public examples import `finite_difference_options.*`; code mixes relative and `finite_difference_options.*` imports | Checkout behavior masks broken installation and split identity | Real package namespace and import cleanup under #51/#52 |
| Legacy and newer processes, pricers, Greeks, boundaries and solvers coexist | Divergent semantics and duplicated fixes | One canonical implementation per capability under #52 |
| `SolverFactory` routes primarily by process dimension | Dimension does not prove coefficient, BC, obstacle or scheme support | Capability predicates and explicit problem contracts |
| `ADISolverWrapper` used to construct dummy drift and hard-coded covariance | Numerically plausible but model-incorrect output | Removed from selectable multidimensional routes under #43; #46 replaces the selectable ADI path with a documented Douglas split, process-derived coefficients, one calendar-output layout, mixed/reaction/source terms, and explicit diagnostics. #59 owns production hardening/ops metadata. |
| Generic 1D adapter guesses boundary conditions from `option_type` | Product assumptions hidden in numerical core | #48 adds typed model-aware Black-Scholes/Heston boundary resolvers, fail-closed unsupported products, explicit discount/carry inputs, and solver regression gates. Long-term package split under #52 will move this algebra behind public contracts. |
| American exercise discussed without an obstacle solve | European PDE results could be mislabeled as American | #66 adds explicit American/Bermudan option contracts, a 1D Black-Scholes policy-iteration LCP reference route, primal/dual/complementarity diagnostics, active-set/exercise-boundary evidence, and fail-closed nonconvergence. Multidimensional American/ADI remains gated until separate work-precision evidence exists. |
| Core requirements include FastAPI, Typer, Streamlit and plotting | Numerical consumers install unrelated application stacks | Separate published extras |
| SciPy is only in development requirements | Runtime metadata does not match numerical implementation needs | Put actual numerical runtime dependencies in core metadata |
| CI and contributor guidance rely on repository-root state and `.gemini_project` | Non-durable architecture/task source and weak wheel confidence | GitHub/docs/tests authoritative; clean-wheel CI |
| Next.js client shares repository without explicit product boundary | Frontend lifecycle can couple numerical release | Independent app lock/API contract and optional CI |
| `tests/test_unified_pricing_engine.py` was excluded from blocking CI while known regressions existed | Green main could hide unified-engine time-orientation, payoff-broadcasting or incompatible-route debt | Reintroduced under #72 with explicit calendar-time semantics, multidimensional European payoff-broadcast tests and strict issue-linked xfail quarantine for #45/#62 |
| CI and Gemini automation were ambiguous about blocking vs advisory failures | External review quota/auth/tool failures could masquerade as package or numerical failures | `docs/CI_POLICY.md` defines the blocking `CI` workflow, optional Node profile, and advisory Gemini failure classification under #69 |

## 4. Architectural principles

1. **The PDE problem is explicit input.** Coefficients, boundaries, time and measure conventions are never inferred from dimension alone.
2. **Finite-difference mechanics are the core.** Products and interfaces are adapters.
3. **One canonical implementation per capability.** Legacy paths have migration and removal dates.
4. **Boundary and mixed-derivative algebra are first-class.** They are tested independently.
5. **Fail closed.** Unsupported dimensions, coefficients, BCs, obstacles and outputs are rejected before operator construction.
6. **Correctness before performance.** Consistency, stability and convergence precede speed claims.
7. **Small numerical wheel.** API, CLI, UI, plotting and frontend stacks are optional.
8. **Diagnostics are part of the result.** Residual, iterations, reuse and failure state cannot be discarded.
9. **Independent release integration.** Entry points and compatibility matrices replace source-tree coupling.
10. **Durable governance.** GitHub issues, canonical docs, tests and manifests are authoritative.

## 5. Target package topology

```text
src/finite_difference_options/
  __init__.py                  # narrow stable public API; no app stack imports
  py.typed
  contracts/                   # domain-neutral capability and solver-evidence records
  boundary_conditions/
  instruments/
  models/
  processes/
  pricing/
  solvers/
  greeks/
  validation/
  integrations/
    haircut_backend.py         # entry-point discoverable backend factory
  api/                         # optional FastAPI application; gated by [api]
  cli/                         # optional Typer application; gated by [cli]
  plotting/                    # optional plotting backends; gated by [viz]
  risk/                        # application/reporting adapters, not numerical core

nextjs-client/                 # independently locked frontend example when present
benchmarks/
examples/

tests/
  architecture/
  contract/
  unit/
  integration/
  numerical/
  performance/
```

This is now a real PEP 621 src-layout package. The directory named `src/` is only the setuptools package root; public code imports `finite_difference_options.*`, never `src.*`. Boundaries are justified by dependency direction, semantic ownership, optional installation or independent testing. The canonical boundary-condition API is `finite_difference_options.boundary_conditions`; `finite_difference_options.pricing` must not carry marker-only compatibility subpackages.

The machine-readable architecture contract is `docs/architecture_contract.toml`. It is the CI-enforced source of truth for the `src/finite_difference_options` package boundary allowlist, root-module policy, optional profile topology, and topology-count ratchet; update it with `tests/architecture`, `tests/test_packaging_contract.py`, and `scripts/check_architecture_contract.py` in every hierarchy-changing PR.
## 6. Dependency direction

```text
contracts and diagnostic schemas
             ↑
grids / operators / boundary conditions
             ↑
time integration / one-dimensional / ADI / LCP / Greeks
             ↑
validation and integration adapters
             ↑
API / CLI / UI / frontend / examples
```

Hard rules:

- Contracts cannot import `findiff`, FastAPI, Typer, Streamlit, plotting, frontend code or Haircut.
- Grids/operators/boundaries cannot import products, interfaces, reporting or integration adapters.
- Solvers consume explicit coefficient/operator/boundary records and do not inspect product strings.
- The Haircut adapter imports canonical public FD APIs only.
- API, CLI and UI import the installed package; numerical core never imports them.
- The Next.js client interacts through a versioned service schema only.
- No module imports the distribution as `src`.
- Optional imports are lazy and identify the required extra.
- Architecture tests enforce the graph.

## 7. Mathematical problem contract

A generic linear parabolic problem is represented explicitly:

\[
\partial_\tau u(x,\tau)
= \frac12\sum_{i,j=1}^{d} a_{ij}(x,\tau)\,\partial_{ij}u
+ \sum_{i=1}^{d} b_i(x,\tau)\,\partial_i u
- c(x,\tau)u
+ f(x,\tau),
\]

with domain, coordinate transform, time orientation, initial or terminal condition and boundary data supplied by the caller.

The contract distinguishes:

- problem identity/hash from FD method controls so Pinares, Haircut, and other consumers can ask different solvers to price the same claim;
- covariance/diffusion matrix \(A=[a_{ij}]\) and its coordinate convention;
- state-factor roles (`tradable_spot`, `variance`, `volatility`, `short_rate`, `auxiliary_state`) and payoff transforms used to validate payoff/process compatibility before payoff allocation;
- drift `b`;
- reaction/discount `c`;
- source `f`;
- optional jump, system or obstacle terms;
- requested output time orientation.

No solver may replace absent inputs with dummy zeros, hard-coded variances or product defaults.

## 8. Native contract model

```text
FDProblem
├── state domain and coordinate transforms
├── time interval and orientation
├── drift, diffusion/covariance, reaction and source fields
├── initial/terminal condition
├── typed boundary specifications
├── optional obstacle, jump or system terms
└── units and convention metadata

FDConfiguration
├── grid family, nodes and truncation policy
├── stencil order and upwind/central policy
├── theta, Rannacher, ADI or LCP policy
├── linear solver, tolerances and iteration limits
├── output and Greek requests
└── dtype/device/resource limits

FDResult
├── solution and coordinates
├── point values, Greeks and exercise boundary
├── residual/convergence/complementarity diagnostics
├── covariance, boundary and stability checks
├── operator/factorization reuse and stage timings
├── warnings/regularization/fallback trace
└── version and reproducibility metadata
```

Contracts are immutable or snapshot-able and serialization-tested. `tests/fixtures/quant_problem_specs/pinares_fixed_price_proxy.json` is the public-synthetic compatibility smoke for the Pinares fixed-price option proxy: it verifies that Pinares owns the financial problem and this backend owns only grid/time/stability controls.

## 9. Grid architecture

Grid APIs declare dimension, coordinate system, monotonic nodes, transforms, truncation/far-field policy and boundary locations. Issue #47 makes this executable through `finite_difference_options.grids.AxisGrid` and `TensorGrid`: raw NumPy arrays remain accepted by legacy solvers, but typed axes preserve family/coordinate-system metadata, local spacing ratios, physical coordinates for log axes, interpolation domain checks and public diagnostics. Supported families include:

- uniform physical-coordinate grids;
- uniform log-coordinate grids;
- sinh/tanh clustered grids;
- strike-centered grids;
- variance-boundary clustered grids;
- multidimensional tensor-product grids.

Validation checks finite monotone coordinates, minimum node count, spacing ratios, transform invertibility and requested evaluation points. Non-tensor unstructured grids are outside the FD core unless a dedicated method is added. ADI line systems and directional/mixed derivative operators consume the local grid metrics rather than a single global spacing, and solver diagnostics preserve each axis's grid identity.

## 10. Differential operators

Operators are constructed from explicit grid and coefficient records. Process objects expose an executable generator contract with a single normalized coefficient convention: `evaluate_coefficients(t, x)` returns batched `states (n,d)`, `drift (n,d)`, `covariance (n,d,d)`, and `discount (n,)` even when the caller supplies one state point. Exact affine covariance, when available, uses the tensor form \(a(x,t)=a_0(t)+\sum_k x_k a_k(t)\) through both raw coefficient accessors and `AffineCovarianceForm`; models whose native covariance is quadratic/bilinear in the declared state fail closed instead of advertising an inexact affine form. Heston declares the executable state as `(log_spot, variance)`, with spot recovered for vanilla payoffs only through the factor metadata `exp` transform, so basket routes cannot consume variance as a second tradable asset. Its Feller condition is exposed as `FellerDiagnostics` (margin, ratio, CIR dimension, zero-boundary class, policy, route-capability requirement, and correlation degeneracy); strict rejection is an opt-in policy for routes that cannot support an attainable variance boundary. Generator application uses `0.5 tr(a Hessian)+b·grad-c value+source`, with discount supplied explicitly and never inferred from drift. Each derivative declares order, local stencil, boundary closure and bias.

Rules:

- Uniform and nonuniform coefficients are different implementations or policies, not one formula with an unstated approximation.
- Mixed derivatives use the declared covariance convention and sign.
- Upwinding is selected by a typed policy and local drift criteria where applicable.
- Boundary rows are owned by boundary algebra, not accidental stencil truncation.
- Operator matrices expose sparsity, dimensions and expected consistency tests.
- Use `findiff` only where its semantics are verified and do not prevent required diagnostics or nonuniform formulas.

## 11. Boundary-condition architecture

Typed hierarchy:

```text
BoundaryCondition
├── Dirichlet(value, boundary_set)
├── Neumann(derivative, value, boundary_set)
├── Robin(alpha, beta, value, boundary_set)
├── Periodic(pairing)
└── Asymptotic(formula, validity assumptions)
```

The generic solver never reads `option_type` to choose a boundary. Product adapters translate financial assumptions into explicit BC records before numerical routing.

Tests cover boundary residuals, corners, time dependence, transformed coordinates and incompatibility rejection.

## 12. One-dimensional time integration

Theta-family integration is explicit. For a semidiscrete operator `L`, a representative step is

\[
\left(I-\theta\Delta\tau L_{n+1}\right)u_{n+1}
=
\left(I+(1-\theta)\Delta\tau L_n\right)u_n
+ \Delta\tau\left[\theta f_{n+1}+(1-\theta)f_n\right],
\]

subject to the repository's declared operator sign and boundary algebra.

Time-dependent coefficients require explicit reassembly/reuse policy. Rannacher smoothing is modeled as a start-up sequence, not a Boolean that silently changes the scheme: `RannacherCrankNicolson` supports exactly two or four Backward-Euler half-steps, records every realised substep as `ThetaSubstepRecord`, and then resumes the declared theta/CN policy. Stability and temporal convergence are tested independently of spatial error.

## 13. Multidimensional ADI architecture

An ADI policy declares:

- supported dimension;
- operator split into directional and mixed components;
- scheme variant and theta parameters;
- coefficient time/state dependence;
- boundary treatment per substep;
- linear-solver and reuse policy;
- stability/consistency assumptions;
- diagnostics and fallback behavior.

Covariance validation occurs before operator construction. A route must prove the mixed-derivative coefficient and sign using manufactured or analytical cases. The current dummy drift/covariance wrapper cannot be selectable or advertised after migration begins.

## 14. Obstacle/LCP architecture

Obstacle problems add an explicit obstacle `\psi` and complementarity conditions, for example:

\[
u \ge \psi,\qquad
\mathcal{R}(u) \ge 0,\qquad
(u-\psi)\,\mathcal{R}(u)=0.
\]

`solvers/policy_iteration.py` solves each obstacle time step by policy iteration (Reisinger and Witte, [arXiv:1012.4976](https://arxiv.org/abs/1012.4976)): fix the exercised nodes, solve one tridiagonal system, exercise where `u - psi < A u - b`, and stop when `max |min(A u - b, u - psi)|` is within tolerance. A level that reaches the iteration limit fails the solve. Diagnostics include the residual, primal/dual/complementarity violations and the exercise boundary.

Issue #63 replaces the former callable-bond global value cap with an explicit Bermudan schedule event model. `CallableBondPDEModel` now carries contractual coupon/redemption cash flows, pre-maturity call dates, settlement prices and clean/dirty conventions; it validates that the process exposes exactly one short-rate state. Backward induction advances each inter-event segment with the process drift/covariance and configured θ-stepper, adds full contractual future coupon jumps even after settlement, keeps same-date coupon jumps outside exercise caps, treats coupon-date clean calls as ex-coupon, and applies issuer exercise only on those call dates over the remaining settlement-to-maturity horizon. Its generic PDE generator and boundary methods fail closed so continuous-call or American-style exercise cannot be selected accidentally without a diagnosed LCP route.

## 15. Greeks and sensitivities

Finite-difference Greeks are separate from PDE discretization operators but share grid metadata. A result records coordinate transform, stencil/order, one-sided treatment, evaluation/interpolation point, smoothing policy and error evidence.

Issue #57 makes nonuniform requested-coordinate Greek estimation executable in `FiniteDifferenceGreeks`. Uniform grids keep the legacy `np.gradient` path for stable public fixtures, while nonuniform grids use direct local-coordinate finite-difference weights for first and second spatial derivatives. `sample_delta` and `sample_gamma` return `GreekEstimate` records that distinguish requested-coordinate interpolation from nearest-node values and include stencil order, uniform/nonuniform spacing class, bracketing coordinates, nearby spacings, domain-edge distance, reference/refinement error indicators and the explicit expiry-kink policy. At expiry, callers must name nonsmooth coordinates; Delta/Gamma sampling at such a coordinate fails closed because the payoff derivative is undefined or distributional.

Issue #58 adds `finite_difference_options.validation.greek_derivative_gates` and the executable registry row `FD-GREEKS-VALIDATION-V0`. The PR gate runs a 12-case Black-Scholes matrix over in/at/out-of-the-money spots, short/long maturities and low/high volatility on strike-centered nonuniform grids, checks Delta/Gamma against closed-form derivatives, requires material refinement improvement, bounds strike-on-node versus half-cell shifted sensitivity, verifies expiry-kink rejection and reuses the Rannacher Gamma roughness check. `scripts/run_greek_derivative_validation.py` writes `finite-difference-greek-validation/v0` JSON artifacts; blocking CI uploads the PR artifact and `.github/workflows/derivative-validation.yml` runs the broader scheduled matrix.

Issue #56 adds a blocking kinked-call regression showing that four BE half-steps reduce near-strike Gamma high-frequency roughness versus starting directly with CN on the same grid. The schedule is available through `FiniteDifferenceSolver.last_step_schedule` and the legacy `PDEModel.last_step_schedule` bridge until typed result DTOs replace array-only returns.

Black-Scholes nonuniform-Greek evidence is split between `FD-GREEKS-NONUNIFORM-V0` for local stencil/requested-coordinate diagnostics and `FD-GREEKS-VALIDATION-V0` for the convergence/stability artifact gate required before changing maturity claims.

## 16. Backend plugin architecture

Candidate entry point:

```toml
[project.entry-points."haircut.solver_backends"]
finite_difference_options = "finite_difference_options.integrations.haircut_backend:create_backend"
```

Adapter lifecycle:

1. Expose lightweight backend identity and capability metadata.
2. Validate solver-contract version, maturity and request compatibility.
3. Map generic records to native immutable FD contracts without reinterpretation.
4. Select only explicit validated native policies.
5. Reject absent coefficients, unsupported BCs or invalid covariance before operator work.
6. Solve and normalize values, Greeks and diagnostics.
7. Record package, contract, benchmark-registry and environment identity.

The adapter imports only Haircut's public solver protocol seam (`haircut.solvers.backend_protocol` and `haircut.solvers.contracts`), no Haircut domain/application, PDP or delivery modules, and advertises only tested capabilities. Contract-major drift fails closed before a backend object is returned.

Issue #79 adds `src/finite_difference_options/contracts/backend_capabilities.py` as the first executable FD adapter contract. It owns the data-only `FDCapabilityManifest`, `FDRouteRequest`, and `UnsupportedRouteDiagnostic` records used to screen QuantProblemSpec-style payloads before grid, operator, or ADI allocation. The default manifest intentionally advertises only validated FD/ADI capabilities: 1D/2D/3D uniform or log-uniform parabolic routes, drift/diffusion/reaction/source/mixed-derivative terms, Dirichlet/Neumann/Robin/second-derivative boundaries, European exercise, value/Delta/Gamma outputs, and theta/Crank-Nicolson/Rannacher/explicit/ADI controls.

Unsupported dimensions, jump/PIDE or HJB/control terms, free-boundary/American exercise, unsupported Greeks, unsupported stability controls, and missing measure/numeraire/units/date conventions produce explicit unsupported-route diagnostics. They must not fall through to placeholder coefficients, guessed boundaries, or plausible-looking downgraded outputs.

Issue #80 adds the public-synthetic Black-Scholes call parity fixture in `src/finite_difference_options/validation/black_scholes_parity.py`. The fixture defines its analytical oracle, convergence table, tolerance, boundary assumptions, resource controls, and `SolverEvidence` payload with route/backend/code/config/seed/convention fields. It uses only synthetic parameters and is part of the blocking CI stable suite so adapter/router evidence cannot drift silently.

Issue #76 extends the adapter tests to consume the same public-synthetic `QuantProblemSpec` vanilla-call JSON fixture validated by `haircut-engine` #91. The fixture is vendored under `tests/fixtures/quant_problem_specs/` as a data contract, not as a Python import, and the adapter must preserve schema version, measure, numeraire, units, valuation/vintage timing, boundary details, and requested outputs before route support is claimed. Issue #59 keeps that Haircut-origin fixture as a screening/fail-closed compatibility fixture: it is not executed unless its canonical fields match this repository's executable Black-Scholes oracle fixture.

Issue #59 adds the `finite_difference_options.integrations.haircut_backend` factory as the current executable Haircut backend seam. The adapter exposes backend identity, a serializable capability manifest, pre-solve route screening, explicit unsupported-route diagnostics, and an executable public-synthetic Black-Scholes evidence bundle using `BS-CALL-PARITY-V0` and `QPS-VANILLA-CALL-V0`. It deliberately refuses supported-looking private, unknown, or merely label-compatible payloads unless they match the canonical executable problem spec exported by `public_black_scholes_problem_spec()`, so no coefficients, boundaries, grids, or fallback routes are fabricated.

Issue #140 replaces the legacy `haircut_engine.solver_backends` group with the canonical `haircut.solver_backends` group. A built FD wheel now declares exactly one `finite_difference_options` backend entry point under the canonical group and no FD backend entry point under the legacy group. The executable screen/solve adapter remains in `integrations/haircut_backend.py`, while `integrations/haircut_protocol.py` is the single optional boundary that maps the native FD capability manifest into Haircut's public `BackendIdentity` and `BackendCapabilityManifest` dataclasses when a released Haircut wheel is installed. Neither module redefines Haircut generic protocol shapes or adds a production local-path/VCS dependency. Both executable seams share `integrations/public_fixture_identity.py` and compare canonical JSON with exact keys and JSON value types, so unknown top-level fields and Python equality aliases such as `True == 1` cannot reach numerical work.

The issue #140 repository-wide mypy gate also records a scoped legacy no-growth exception in `mypy.ini`. It suppresses only the pre-existing error-code categories in the exact named legacy modules; `integrations/haircut_backend.py`, `integrations/haircut_protocol.py`, and every unlisted module remain fully checked. The pre-existing global missing-stub policy is unchanged and is now pinned by the same fitness test so broader global suppressions cannot appear silently. Owner: finite_difference_options maintainers. Risk: a same-category error inside a listed legacy module can be masked. Refactoring trigger: any feature change to a suppressed function/module must remove the relevant code suppression, or the portfolio typing initiative must retire the baseline. `tests/architecture/test_mypy_ratchet.py` prevents the exception set from broadening silently.

Issue #141 adds `finite_difference_options.integrations.compiled_pde_adapter` and the `fd-options qps screen/solve` CLI as the compiled `pde_ir.v0` consumption seam for VQPW. The seam consumes only serialized public-synthetic fixtures, imports no `financial_problem_formulations` source tree, recomputes and preserves the source IR canonical hash and compiled-operator hash, carries measure/numeraire/units/time/boundary evidence into the result bundle, and executes only the exact 1D European Black-Scholes/fixed-price proxy-compatible public route through a compiled-PDE-specific native FD route. That route maps the validated coefficients, domain/grid, theta controls and explicit time-dependent far-field boundary schedule into native matrices and records the applied schedule in evidence; it does not call the legacy parity fixture, infer rate from `model.mu`, or copy boundary metadata as a substitute for solver provenance. Mutated/private payloads, unsupported boundary/dimension/exercise/output requests, hash drift, and compiler-schema drift fail before grid, operator, or solver allocation.

Issue #175 extracts the compiled adapter's immutable result DTOs and identity vocabulary into `integrations/_compiled_pde_contracts.py`, and strict JSON plus source/compiler/solver-plan validation into `integrations/_compiled_pde_validation.py`. The public `compiled_pde_adapter` module retains fixture loading, screening and solve orchestration. All existing function/class bodies and numerical routes are unchanged; public class module names remain stable for trusted historical DTO pickles. The same prerequisite extracts grid-level/refinement/residual measurements from `validation/fd_verification.py` into the existing `validation/fd_evidence/grid_metrics.py` responsibility, preserving the public verification functions and legacy private aliases. This removes the 782-line adapter exception without increasing a maintainability ceiling. The captured c85b403 wheel contract in `tests/fixtures/compiled_pde_adapter_v0_contract.json` fixes public signatures, screening JSON and historical pickle identities; its provenance is documented in `docs/COMPILED_ADAPTER_EXTRACTION.md`.

Issue #142 adds the executable `fd-bs-001` verification artifact runner at `fd-options validation run-benchmark fd-bs-001 --out <path>`. It reuses the exact compiled Black-Scholes native FD route and emits independently recomputable evidence: analytical q-aware price/Delta/Gamma gates, three-level spatial refinement, temporal convergence against a same-space high-time-step reference, payoff/algebraic/boundary residual norms, separately manufactured PDE consistency residuals with an h²-scaled cap and observed order, no-arbitrage checks, the boundary schedule actually applied, independent operator-sign/source/reaction/boundary perturbation failures with recomputed pass/fail thresholds, installed package provenance, and separately hashed request/config/provenance/convention/result/status/evidence identities. `validate_fd_bs_verification_bundle(...)` recomputes all hashes, recomputes `evidence.status`, and reruns the numerical truth before accepting the artifact, so residual convergence, rehashed false rows, or stored booleans alone cannot qualify a run as verified.

Project #17 adds `finite_difference_options.integrations.solve_public_quant_problem_spec` and `released_fd_solver_contract()` as the released public-synthetic FD solver contract API for Pinares fixed-price proxy parity. The API consumes exact checked-in QuantProblemSpec fixtures, preserves measure/numeraire/units/date conventions through `FDRouteRequest`, executes only the validated Black-Scholes/Pinares public-synthetic routes, and accepts an optional `BandedOperatorCache` so repeated 1D solves reuse theta-system operators and pivoted LAPACK factorizations without caching RHS values or boundary data.

## 17. Canonical implementation consolidation

For every duplicated capability, choose one canonical path based on correctness evidence, API clarity and maintainability. The other path becomes:

- a migration shim with warning and removal version;
- a reference implementation used only in tests; or
- deleted after golden/parity coverage.

Inventory at minimum (the executable owner map lives in
`docs/CANONICAL_IMPLEMENTATION_INVENTORY.md` and is mirrored in
`docs/architecture_contract.toml` under `[[canonical_capabilities]]`):

- stochastic process interfaces and coefficient extraction;
- instruments/payoffs and product adapters;
- one-dimensional solvers and time steppers;
- ADI implementations;
- boundary-condition classes;
- Greek calculators;
- plotting and reporting helpers;
- old and unified pricer facades.

Do not merge implementation variants by adding more conditional branches to one god object. Separate stable contracts from method-specific implementations.

## 18. Delivery architecture

Python core is the source of numerical truth. Outer applications follow:

```text
interface schema → application adapter → public FD API → result DTO
```

- CLI is a Typer extra and contains no numerical formulas.
- FastAPI is an API extra with bounded schemas/work and cancellation.
- Streamlit is a UI extra rendering public result DTOs.
- Plotting is a visualization extra.
- Next.js has its own package lock and consumes a versioned API schema.
- Regulatory report endpoints remain examples unless domain ownership and validated specifications are established elsewhere.

## 19. Packaging and dependency profiles

Use PEP 621 metadata with explicit build backend, `requires-python`, bounded runtime dependencies, package discovery under `src`, extras, scripts/entry points, license and project URLs.

Core includes actual numerical runtime dependencies. If SciPy sparse solvers are used at runtime, SciPy belongs in core metadata rather than development-only requirements. `findiff` remains only if canonical routes validate its behavior and it does not block required diagnostics or nonuniform support.

Publishable profiles: `api`, `cli`, `ui`, `viz`, `validation` and `docs`. Test, lint, typing, build and audit packages belong in dependency groups. A checked lock reproduces development CI; wheel metadata uses compatible ranges.

## 20. Performance architecture

Optimization order:

1. Establish manufactured/analytical correctness and observed order.
2. Profile grid/operator construction, boundary application, factorization, solve/ADI substeps, Greeks and serialization.
3. Remove repeated construction, dense conversion and unnecessary histories.
4. Reuse operators/factorizations with complete cache keys. The validated public 1D cache key includes grid bytes, dtype, coefficients, theta and time step; ADI line-system cache keys include directional grid, axis type, drift/covariance line, theta and time step, and both report hit/miss/reuse diagnostics.
5. Compare stencil, linear-solver and ADI policies at equal error.
6. Establish noise-aware regression budgets.

Benchmark metadata includes problem/grid/config hash, dimensions and node counts, nonzeros, time steps, package versions, hardware/BLAS/threads, dtype/device, cold/warm/cache state, stage timings, memory, iterations/residuals and achieved error.

## 21. Validation architecture

| Layer | Purpose |
|---|---|
| Architecture | Import boundaries, canonical namespace, optional application isolation |
| Contract | Problem/config/result serialization and compatibility |
| Unit | Grids, stencil coefficients, boundary algebra, step matrices and failure paths |
| Numerical | Manufactured/analytical solutions, convergence, invariants, ADI and Greeks |
| Integration | End-to-end problem→operator→solve→result and optional apps |
| Parity | Shared Haircut backend fixtures from `googa27/haircut-engine#64` |
| Performance | Accuracy-adjusted stage/memory regressions |
| Packaging | sdist/wheel content, clean install and missing-extra behavior |

Default tests are deterministic and offline. Frontend and service tests are separate from numerical-core tests.

## 22. Architecture fitness gates and CI release topology

The package/architecture gate for #51/#60 is `pytest -q tests/architecture tests/test_packaging_contract.py --no-cov` plus `python scripts/check_architecture_contract.py`. It is intentionally ratcheted: it records the current `src/finite_difference_options` package surface, enforces the rule **No new root package under `src/`** unless `docs/ARCHITECTURE.md` and the gate baseline are updated, rejects historical `src.*` imports, verifies wheel metadata/entry points, and prevents numerical-core modules from importing API, CLI, UI or plotting stacks.

CI now treats package evidence as a first-class release signal: package jobs build sdist/wheel artifacts and import the wheel outside the checkout; optional-profile jobs install the wheel with `api`, `cli`, `ui`, `viz`, and `validation` extras; the audit job checks `requirements-dev.lock.txt`, `pip check`, `pip-audit`, and a CycloneDX SBOM. Dependency-drift tooling such as `deptry` can still be added later, but PEP 621 metadata and clean-wheel tests are now executable.

| Job | Purpose | Policy |
|---|---|---|
| `package` | Build sdist/wheel, run `twine check`, and import the wheel outside the checkout | Blocking |
| `test` | Compile, Ruff smoke, mypy-on-contract-critical modules, architecture/packaging contracts, coverage XML, JUnit, and stable regression suite | Blocking |
| `optional-profiles` | Install built wheel with each optional extra and import the advertised optional surface | Blocking for package/profile changes |
| `audit` | Validate the development lock, `pip check`, `pip-audit`, and CycloneDX SBOM artifact | Release blocking |
| `node` | Optional frontend install/test/lint when `nextjs-client` exists | Changed/scheduled |
| Numerical baseline | Manufactured, BS, convergence, BC and Greek tests | Blocking |
| Multidimensional | Real-coefficient ADI and mixed-term tests | Blocking when advertised |
| Obstacle | LCP/complementarity tests | Blocking when advertised |
| Haircut parity | Clean-wheel plugin and shared fixtures | Blocking for compatibility changes |
| Performance | Stable benchmark artifact | Regression policy |

One Python version and one all-application environment do not establish library support.

## 23. Compatibility and deprecation policy

No compatibility shim may become a second implementation. The policy below is the issue #60 successor/predecessor map for package migration: #51 introduces the replacement namespace, #52 consolidates predecessor imports into one canonical implementation per capability, and #59 connects the Haircut backend only through the replacement public API.

- Distribution API and Haircut solver-contract versions are independent.
- The compatibility matrix is owned by `googa27/haircut-engine#65` and referenced in release notes.
- Unknown combinations are unsupported.
- Public deprecations name replacement, warning version, removal version/date and migration example.
- Shims contain no new numerical behavior.
- Breaking operator, boundary, time, ADI/LCP or Greek semantics require explicit versioning and migration fixtures.

## 24. Migration plan

### Phase 0 — Prevent new coupling

- No new `finite_difference_options.*` public imports, product-boundary guessing, placeholder coefficients or mandatory application dependencies.
- Add characterization tests before moving code.

### Phase 1 — Package foundation

- Implement #51: full `pyproject.toml`, canonical namespace, wheel metadata and clean-install CI.
- Add architecture contracts and public symbol inventory.
- Move development tools to dependency groups and optional applications to extras.

### Phase 2 — Canonical module inventory

- Implement #52 inventory of processes, pricers, operators, BCs, Greeks and solvers.
  The current inventory is the reviewed `docs/CANONICAL_IMPLEMENTATION_INVENTORY.md`
  table plus the executable `[[canonical_capabilities]]` entries in
  `docs/architecture_contract.toml`.
- Choose one implementation per capability.
- Add `_compat` shims only for known public imports.

### Phase 3 — Explicit numerical contracts

- Replace dimension-only routing with typed capability predicates.
- Remove dummy coefficient and product-boundary inference from selectable routes.
- Complete numerical blockers #42–#58.

### Phase 4 — Applications as adapters

- Make CLI, API and Streamlit consume the installed package.
- Give Next.js an independent API contract and CI.
- Keep report examples outside numerical ownership.

### Phase 5 — Backend integration

- Implement #59 entry-point adapter.
- Run shared Haircut conformance/parity from installed wheels.
- Publish compatibility under Haircut #65.

### Phase 6 — Release maturity

- Establish minimum/latest/profile CI, accuracy-adjusted performance budgets and supply-chain evidence.
- Remove legacy imports only after deprecation windows and downstream evidence.

## 25. Architecture decisions

| ADR | Decision | Rationale |
|---|---|---|
| FD-ADR-001 | Real `finite_difference_options` package under `src`; `src` is not public | Correct wheel behavior |
| FD-ADR-002 | PDE coefficients and BCs are explicit problem inputs | Prevent model-incorrect placeholder output |
| FD-ADR-003 | Capability routing replaces dimension-only selection | Dimension alone does not establish support |
| FD-ADR-004 | One canonical implementation per numerical capability | Reduce semantic drift and maintenance cost |
| FD-ADR-005 | API, CLI, UI, plotting and frontend are optional outer applications | Small numerical wheel |
| FD-ADR-006 | Entry-point plugin for Haircut integration | Independent releases and lazy discovery |
| FD-ADR-007 | Accuracy and convergence precede performance | Numerical credibility |
| FD-ADR-008 | Compatibility shims are time-bounded boundary code | One source of numerical truth |
| FD-ADR-009 | GitHub/docs/tests are authoritative, not agent databases | Durable governance |
| FD-ADR-010 | Profile-specific CI replaces one application-wide environment | Honest support and dependency isolation |

## 26. Issue map

- Numerical correctness and API semantics: #42–#49
- Modernization epic: #50
- Package foundation and imports: #51
- Canonical implementation consolidation: #52
- API/capability/documentation contracts: #53–#55
- Rannacher, nonuniform Greeks and refinements: #56–#58
- Haircut backend adapter: #59
- Portfolio protocol/parity/release: `haircut-engine` #62–#65

## 27. References

- PyPA project metadata: https://packaging.python.org/en/latest/guides/writing-pyproject-toml/
- PyPA `src` layout: https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/
- PyPA plugin discovery: https://packaging.python.org/en/latest/guides/creating-and-discovering-plugins/
- Python `importlib.metadata`: https://docs.python.org/3/library/importlib.metadata.html
- uv dependencies and groups: https://docs.astral.sh/uv/concepts/projects/dependencies/
- SciPy sparse linear algebra: https://docs.scipy.org/doc/scipy/reference/sparse.linalg.html
- NumPy numerical gradient: https://numpy.org/doc/stable/reference/generated/numpy.gradient.html

---

*End of canonical Finite Difference Options architecture specification.*

<!-- PORTFOLIO-CONSTITUTION:START -->
## Portfolio architecture baseline

Source of truth: `docs/ARCHITECTURE.yaml`. Tracking: [Project #24](https://github.com/users/googa27/projects/24), [finite_difference_options issue](https://github.com/googa27/finite_difference_options/issues/139). Profile: `strict`; enforcement: `Blocking`.

### Research-backed defaults

| Decision | Evidence | Repository application |
|---|---|---|
| Agent context | [Hermes context files](https://hermes-agent.nousresearch.com/docs/user-guide/features/context-files), [AGENTS.md](https://agents.md/) | Root `AGENTS.md`; progressive detail stays in linked docs. |
| AI tool escalation | [MCP tools specification](https://modelcontextprotocol.io/specification/2025-06-18/server/tools) | Stable CLI/contracts and skills first; plugin/MCP only after measured need and least-privilege review. |
| Python source layout | [PyPA src layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/) | Declared Python roots: `src`. |
| Test layout | [pytest good practices](https://docs.pytest.org/en/stable/explanation/goodpractices.html) | Unit/integration/e2e/architecture boundaries are explicit. |
| Module budget | [Pylint too-many-lines rationale](https://pylint.readthedocs.io/en/latest/user_guide/messages/convention/too-many-lines.html) plus AI review locality | 500 physical lines is stricter than Pylint's broad default; existing excess is a no-growth ratchet. |
| Evolution | [Evolutionary architecture](https://evolutionaryarchitecture.com/precis.html) | Architecture characteristics have executable fitness functions and incremental exceptions. |
| Data layers | [Medallion architecture](https://learn.microsoft.com/en-us/azure/databricks/lakehouse/medallion) | Applied only where data is consumed; simple repos record an explicit non-use decision. |
| Python protocols | [Python data model](https://docs.python.org/3/reference/datamodel.html), [NumPy dispatch](https://numpy.org/doc/stable/user/basics.dispatch.html) | Dunders express true protocols/laws; named methods own policy and effects. |

### Maintained-library decision table

| Capability | Selected route | Alternatives | Boundary / custom-code rule |
|---|---|---|---|
| Existing runtime stack | `findiff`, `numpy`, `pydantic`, `scipy` | Reimplementation from scratch | Preserve public adapters; research maintenance/API/license before additions. |
| Architecture contract bootstrap | Python standard-library JSON parser over the JSON subset of YAML 1.2 | Hand-written YAML parser; mandatory platform service | Repo-local dependency-free structural gate; richer maintained tools remain repo-specific. |
| Import/dependency rules | Existing repo lint/import tools where configured; declarative YAML boundary is authoritative | Custom import framework | Keep custom AST checks narrow; use maintained Import Linter/Tach/Ruff/deptry when warranted. |
| AI interaction | AGENTS + deterministic CLI/contracts + capability discovery + skills | MCP/plugin in every repo | Escalate only after measured interoperability/lifecycle need. |

### Two-user design

- AI: AGENTS + solver CLI/capability matrix + maintained Hermes skill; MCP only for demonstrated cross-client dispatch.
- Human/notebook: Typed solver API and notebook examples; array/grid protocols only when NumPy semantics are exact; named solve/price/validate methods remain primary.
- Planned Python protocols: Immutable grids/specs/results: deterministic __repr__ and value equality where arrays are compared explicitly.; Grid/result collections may use __iter__/__len__; pure payoff/operator objects may use __call__.; Solving, calibration, boundary policy, I/O, and diagnostics stay named methods; avoid lossy array coercion.
- Core posture: Consume FPF contracts; avoid PDP/UI runtime dependencies; emit SolverRunEvidence/ModelOutput bundles.
- Data posture: No data ownership; fixture inputs are public-synthetic and content-addressed.

### Extension and exception discipline

Probable extensions must cross named ports/capability registries rather than adding sibling modules indefinitely. Every exception is exact, risk-bearing, no-growth, and has a refactoring trigger. Generated/vendor/migration/resource paths are declared explicitly; they do not silently weaken runtime rules.
<!-- PORTFOLIO-CONSTITUTION:END -->

## Cached tridiagonal LAPACK adapter

The public one-dimensional cache uses `solvers/_tridiagonal.py` for SciPy `dgttrf` factorization and `dgttrs` repeated solves. Operator assembly, theta/time conventions, Dirichlet boundary rows, cache keys/counters, public APIs and float64 output rank remain unchanged. Factor and RHS-coefficient arrays are read-only snapshots; each solve owns its RHS buffer. Shape, finiteness, native status and the retained absolute U-pivot floor are checked explicitly. Empty multi-RHS batches return before entering the native wrapper. [The numerical statement, compatibility limits and measured decision](LAPACK_CACHE_REFACTOR.md) accompany the architecture decision and regression tests.

The compiled adapter and grid-evidence extractions are individually registered in
`docs/architecture_contract.toml`. Required-file checks and static import rules
prevent contracts/validation from depending backwards on their orchestration
facades, and prevent grid metrics from importing `fd_verification`. The checker
resolves absolute, relative and imported-member paths; twelve negative mutation
cases in `tests/architecture/test_compiled_boundary_contract.py` exercise missing
modules and forbidden dependency edges without changing numerical code.

Issue #170 adds an explicit compiled v1 executor with a private banded operator/kernel in `solvers/_compiled_black_scholes.py`, reusing `solvers/_tridiagonal.py`. V0 remains the default and retains dense arithmetic for historical replay. `validation/fd_evidence/replay_identity.py` owns version/runtime identity and `carry_bounds.py` owns deterministic-carry pointwise diagnostics. See [COMPILED_PDE_V1.md](COMPILED_PDE_V1.md) for exact-dt cache scope, version refusal, evidence acceptance and consumer limits.

## Declared dependency audit floors (issues180–183)

Validation and development require HTTPX2>=2.12,<3; its locked HTTPCore2
must be >=2.10. The optional development and audit profiles require pip>=26.2,<27
and urllib3>=2.8,<3, and development requires virtualenv>=21.15.2,<22.
Both uv.lock and requirements-dev.lock.txt retain compatible fixed versions;
requirements-dev.txt mirrors these floors. These installer/transport tools
remain outside numerical core. Existing cryptography, GitPython and build
safeguards remain in force. Do not suppress newly discovered advisories or
describe an import/pip-check pass as an audit pass. Re-run actual unsuppressed
audits and SBOMs on fresh native and legacy declared environments, plus normal
optional profiles and source gates. Fitness: tests/architecture/test_declared_security_floors.py.
No solver, coefficient, boundary, numerical tolerance or capability maturity changes.

## AnyIO legacy and HTTP-facing floor (issue184)

The optional api, validation and development profiles require AnyIO>=4.14.2,<5.
Both declared locks select4.14.2; legacy Python-discovery1.6.1 matches the
updated virtualenv21.14.5 dependency. The legacy AnyIO4.14.1 audit refused
three database entries. Upstream TLS-IDNA and undrained-stderr advisories affect
<=4.14.1; the supplementary-group advisory specifies4.14.0 only, so retain that
source/database discrepancy instead of asserting all three are reachable here.
Fresh unsuppressed native/legacy audits and SBOMs are required; no advisory ignore.
Numerical runtime and mandatory core remain unchanged. Issue179 compiler release
is separately blocked until these declared dependency repairs actually integrate.

## Registered compiler fixture versions (issue179)

The compiled adapter accepts only the exact packaged public-synthetic records
for `pde_ir_symbolic_compiler.v0` and `.v1`. The named public factory
`packaged_compiled_black_scholes_fixture_for_compiler(compiler_version)` selects
one record; unknown selections raise `CompiledPDEAdapterError`. The legacy
no-argument factory, fixture bytes, public signatures and default CLI stay v0.
Compiler identity is separate from the explicit banded numerical-solver v1 API.

The current compiler fixture has its own manifest identity and records the
actual FPF candidate source commit and normal wheel that produced it. Historical
compiler.v0 evidence is preserved. Whole-record hash recomputation, exact
registered version/hash pairs and type-sensitive complete fixture comparison
remain required before numerical work. Rehashed expressions, changed units,
boundaries, numerical plans, private data, unknown fields or provenance refuse;
two known hashes are not a general compiler trust policy. No coefficients,
boundary/time convention, numerical tolerance, maturity or dependency changes.

Run `pytest -q tests/unit/test_compiler_fixture_versions.py
tests/test_compiled_pde_compatibility.py --no-cov` alongside the complete
repository gates. Normal wheel validation must run the same public factory,
screen and solve APIs with analytical price/Delta/Gamma and convergence checks.
This contract does not claim full five-provider release, market calibration,
optional-profile promotion or resulting-default acceptance by itself.


## October optional dependency boundary

GitPython>=3.2.1,<4, Virtualenv>=21.15.2,<22 and Streamlit>=1.66.1,<2 remain
within their existing optional profiles. Streamlit's ordinary Pillow<14 range
admits the patched Pillow13 release; no resolver override or mandatory core
dependency is added. Both frozen locks retain their own numerical pins.
The [CI profile controls](CI_POLICY.md#october-2026-declared-lock-security-refresh)
and `tests/architecture/test_october_dependency_repair.py` govern this boundary.

## Advisory PR review governance (issue186)

Provider execution requires `workflow_dispatch` with the dedicated boolean
`run_provider=true`; that input defaults to false. Automatic PR, synchronize,
comment and review events remain disabled even if both operator variables already
match. Missing/false manual input also never invokes or installs the provider CLI.
A manual request additionally requires exact
`GEMINI_PR_REVIEW_MODE=free-tier-operator-asserted` and
`GEMINI_PR_REVIEW_MODEL=gemini-2.5-flash`; empty/disabled/unknown configuration
refuses. No model or CLI fallback is selected.
This is an operator assertion, not verification of account eligibility, free
quota, price or a billing restriction. Leave it disabled when those are unknown.
No credential/account probes or paid fallback belong in this workflow.

The reviewed action remains pinned to `f77273f4c914e4bf38440cf36a0369cb64a37489`
and CLI `0.40.0-preview.3`. Google's current models documentation says 2.5 is
served to eligible prior users, not universally retired. This CLI's explicit
2.5 Flash selection has a single-model availability chain. Newer recommended
3.5/3.8 models and aliases are refused here: this old CLI can route Gemini 3
selections through downgrade chains. Supporting them requires separate primary
compatibility/no-fallback evidence and review, not an automatic substitution.
Vertex, CodeAssist, WIF, credit overage, extensions and automatic CLI updates are
not enabled. Agent delegation and experimental dynamic model routing are
explicitly disabled in the supported pinned settings. The default-disabled path is the only unconditional no-provider-cost
path; an API key's own account billing policy is outside this source contract.

The PR job has only read-only contents/pull-request permission. No GitHub App
credential, model-controlled GitHub mutation, OIDC, MCP or built-in tools are
provided. It refuses a private repository before provider execution, then fetches native
PR metadata and a comparison bound to immutable base/head
commits, without checking out or
executing the reviewed PR head separately. Existing trusted-actor triggers remain.
The model step receives empty GitHub tokens and returns artifact data only;
triage/labels and the separate conversational workflow are unchanged.

`scripts/classify_pr_review.py` validates a complete native patch (at most 30
files, 64 KiB context), binds the exact PR/head and checks a fresh current head. The prepared
JSON enters the action prompt as an action-input expression, never a literal
environment placeholder or shell eval.
Binary, missing/truncated or oversized patches refuse before provider execution.
Nonempty starts, ordered ranges, equal unchanged gaps and newline markers are checked.
It reads actual CLI stdout/stderr (at most 128 KiB each), not just wrapper outcome.
A green wrapper containing `ModelNotFoundError`, quota/auth/service errors, empty,
invalid, duplicate-key or oversized output never counts as review. A closed JSON
schema allows at most 20 findings on actual added lines, with 2000 UTF-8-byte summary
and message bounds. Exact configured-model telemetry, zero model errors and zero
tool calls are required. JSON `bounded_review` means bounded untrusted model data;
it is not provider identity/eligibility verification, correctness or approval.
Native head readback is point-in-time and does not promise a head cannot move later.

Only normalized `.advisory/report.json` is archived for 14 days; the local summary
contains fixed status text. The pinned upstream action separately exposes public
prompt/response/error in native outputs/summary, so it must never receive private
payloads. No provider was contacted for source tests. Dedicated source review and
real deterministic CI remain the acceptance route when hosted service eligibility
is unavailable. Fitness controls: `tests/test_pr_review_governance.py` and
`tests/architecture/test_ci_policy_contracts.py`; all numerical/runtime/lock
contracts remain unchanged.
