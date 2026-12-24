# CI policy

Audit baseline: 2026-07-03
Owning issues: [#69](https://github.com/googa27/finite_difference_options/issues/69), [#51](https://github.com/googa27/finite_difference_options/issues/51), [#67](https://github.com/googa27/finite_difference_options/issues/67)

## Blocking signals

The `CI` workflow is the blocking repository validation signal for pull requests and pushes.

### Package job

The package job builds the release artifacts from PEP 621 metadata on Python 3.12:

1. `python -m build --sdist --wheel`;
2. `python -m twine check dist/*`;
3. clean-wheel import smoke outside the repository checkout;
4. release manifest generation with artifact, lockfile, capability-matrix and benchmark-registry hashes;
5. upload of the sdist/wheel/manifest artifacts with bounded retention.

The clean-wheel smoke imports only core/contract/validation/backend modules, proving that the wheel does not depend on repository-relative `src.*` imports.

### Test job

The test job installs the development profile with `python -m pip install -e '.[dev]'` and runs:

1. static smoke gate:
   - `python -m compileall -q src tests scripts`;
   - `ruff check . --select E9,F63,F7,F82`;
   - `ruff format --check .` across the declared repository tree, using the exact Ruff version pinned in the development profile;
   - mypy on contract-critical modules with ignore-missing-imports and follow-imports=silent;
2. architecture, documentation, and packaging contracts:
   - `python scripts/check_architecture_contract.py`;
   - `lint-imports`;
   - `python scripts/check_markdown_links.py`;
   - `pytest -q tests/architecture tests/test_packaging_contract.py --no-cov`;
3. stable regression suite:
   - `pytest -q --cov=finite_difference_options --cov-report=xml --junitxml=junit.xml`;
4. derivative validation artifact:
   - `python scripts/run_greek_derivative_validation.py --mode pr --output artifacts/fd-greek-derivative-validation.json`.

The stable suite is now the whole deterministic Python suite. Known broader performance/application maturity work is still tracked in GitHub issues, but package/import regressions are blocking. The derivative artifact is uploaded with coverage/JUnit artifacts so PRs expose Delta/Gamma convergence, strike-alignment and Rannacher-stability evidence instead of relying only on console logs.

### Scheduled derivative validation

The `Derivative validation broad matrix` workflow runs weekly and on demand. It executes `scripts/run_greek_derivative_validation.py --mode broad` and uploads `fd-greek-derivative-validation-broad.json`; failures are blocking for that workflow and indicate that the derivative maturity claim needs review before release.

### Optional-profile job

The optional-profile job builds a wheel and installs it in clean environments for these extras:

- `api`;
- `cli`;
- `ui`;
- `viz`;
- `validation`.

Each profile imports its advertised optional surface from the installed wheel. The validation profile composes the API extra and owns `httpx2>=2.12,<3` for Starlette/FastAPI TestClient; its clean-wheel smoke imports TestClient/httpx2 and proves legacy `httpx` is absent. This keeps FastAPI, Typer, Streamlit, Matplotlib/Plotly/Seaborn, and test tooling out of core metadata while still proving the extras resolve.

### Audit/SBOM job

The audit job has independent `native` and `legacy` Python 3.12 matrix jobs, each with a fresh, distinct environment. Native uses pinned bootstrap uv 0.11.25, checks lock freshness, then runs `uv sync --frozen --extra dev --python 3.12 --no-install-project` against the committed `uv.lock`. Legacy creates another clean environment and installs only `requirements-dev.lock.txt`; it never overlays the native or a separately resolved development profile.

Both jobs independently run dependency coherence, full installed inventory, unsuppressed vulnerability audit and CycloneDX SBOM generation. Profile-specific artifacts retain the input hashes, inventory, audit JSON and SBOM, including available evidence when a step fails. Audits govern installed third-party dependencies; the native `--no-install-project` scope does not certify a project wheel or numerical behavior. Separate package/profile jobs and local release acceptance own those obligations. A failure in either lock blocks that audit profile, and a success in one cannot waive the other. Once inventory establishes a coherent environment, the SBOM step explicitly runs even after a vulnerability audit fails, preserving that failed audit result. Missing or incoherent environments are not claimed audited. Job-level prefix configuration uses the allowed GitHub workspace context and distinct adjacent directories outside the checkout.

The legacy file is a pinned freeze, not a hash-complete export; no `--require-hashes` success is claimed. The native frozen sync uses the committed uv package hashes. These Linux Python 3.12 checks do not prove Windows or Emscripten acceptance. Primary semantics: [uv lock checking, frozen and exact synchronization](https://docs.astral.sh/uv/concepts/projects/sync/).
`requirements-dev.lock.txt` is the pinned reproducible development/audit environment. `pyproject.toml` remains the package metadata source of truth and intentionally keeps compatible runtime ranges. Security-critical development floors for cryptography and GitPython, plus a ceiling excluding yanked build 1.5.1, are declared directly and enforced against both `uv.lock` and the legacy audit lock by architecture tests. The declared optional profiles also enforce HTTPX2 >=2.12, pip >=26.2, urllib3 >=2.8, virtualenv >=21.15.2, and AnyIO >=4.14.2; both locks enforce the paired HTTPCore2 >=2.10 floor. The fitness test requires a positive safe lower bound and rejects ranges that merely blacklist one known unsafe release. A stronger lower bound may exclude the historical audited minimum; the gate checks that its bound is at or above that minimum, rather than forcing that exact version to remain selectable. Lock freshness, resolver/coherence and installed-profile gates separately establish an installable environment. It also requires an equivalent or stricter compatibility ceiling, including the upper interval implied by compatible-release specifiers. Governed native/legacy pins must remain in that bounded interval; legacy pins are parsed as complete marker-free plain exact requirements, so inactive markers or partial version prefixes cannot waive them. Hash continuations/comments preserve their documented parsing scope rather than imply a hash-complete legacy export. These tools remain optional; the numerical core dependencies are unchanged. The validation profile deliberately states its own AnyIO floor beside its API composition: both remain governed independently, and the explicit repeated constraint is compatible.

### Direct development parser ownership

The blocking CI-policy architecture test imports `yaml`. The development extra and `requirements-dev.txt` therefore declare `PyYAML>=6.0.3,<7` directly (issue #192), rather than relying on pre-commit to install it transitively. Both locks retain the reviewed PyYAML 6.0.3 distribution. This is a development-only dependency; numerical core and production optional profiles are unchanged. A fresh pytest/parser environment without pre-commit verifies the blocking policy tests independently of that transitive edge.

### Node job

The Node job is a presence-gated application-profile smoke:

- if `nextjs-client/package.json` is absent, the job records that the Next.js client is absent and skips install/test/lint/build/audit;
- if `nextjs-client/package-lock.json` is present, it uses `npm ci`;
- if the package exists without a lockfile, it uses `npm install --no-audit --no-fund` and emits an explicit log message;
- when a maintained frontend exists, the job runs tests, lint, production build, npm audit, and emits an npm SBOM artifact from the committed lockfile.

If the frontend becomes a maintained deliverable, a successor issue must add a committed lockfile, explicit `test`, `lint`, and `build` scripts, and separate dependency/audit evidence. Until then, frontend checks are scoped to the optional application profile, not the numerical core package.

## Supply-chain/runtime controls

All third-party GitHub Actions are pinned to reviewed full commit SHAs. Mutable tags such as `@v7` may appear only in explanatory comments, not as executable refs. The core official action matrix uses Node-24-backed releases: checkout v7.0.1, setup-python v7.0.0, setup-node v7.0.0, and upload-artifact v7.0.1. `tests/architecture/test_ci_policy_contracts.py` owns the immutable commit mapping and rejects legacy action pins. The CI workflow declares top-level read-only contents permission, workflow concurrency/cancellation, per-job timeouts, and explicit artifact retention.

Release-manifest generation is intentionally lightweight and deterministic: `scripts/write_release_manifest.py` hashes built distributions plus governance inputs (`pyproject.toml`, requirements/lock files, capability matrix, and benchmark-registry fixture). This links source commit, artifact hashes, CI run metadata, and production route evidence without reading secrets.

## Advisory automated-review signals

Gemini PR review, issue triage, and conversational CLI workflows are advisory automation. They may add useful feedback, but quota, authentication, configuration, external-service, or tool failures are classified as review-service events rather than repository-validation failures.

The workflows therefore:

- do not post generic failure comments for service failures;
- leave labels unchanged when advisory issue triage cannot produce trustworthy JSON;
- write a warning and step summary that the failure is advisory;
- keep `CI` as the source of truth for blocking Python/Node/package validation.

Issue #61 hardens issue triage's authority boundary:

- the Gemini issue analysis job has no GitHub issue-write permission and receives an empty `GITHUB_TOKEN`;
- the label-application job has no Gemini/GCP/model credentials and receives only bounded job outputs;
- `google-github-actions/run-gemini-cli` is pinned to the reviewed patched `v0.1.22` commit and installs Gemini CLI `0.40.0-preview.3`;
- deterministic validation in `scripts/validate_ai_triage_output.py` enforces a closed JSON schema, bounded output size, trusted candidate issue numbers, trusted repository label allowlists, deduplication, and case-insensitive protected/control-label rejection for P0/security/triage-marker variants;
- label writes are additive (`addLabels`) and only remove `status/needs-triage` after a valid decision, so unrelated human labels are preserved;
- scheduled triage is chunked to at most five candidate issues per run and rotates the candidate window by `GITHUB_RUN_NUMBER` so low-confidence early candidates cannot permanently starve later issues.

If Gemini returns concrete repository findings, those findings still require normal engineering treatment: reproduce, fix, test, and document the response in the PR.

## Future hardening not closed by #51

Issue #51 establishes package metadata, clean-wheel smoke, optional-profile smoke, lock/audit/SBOM evidence, and package topology gates. Successor issues continue to own:

- minimum-supported versus latest-compatible numerical dependency matrices beyond Python 3.12;
- full repository lint/type debt repayment beyond the smoke gates;
- benchmark-regression budgets and performance artifacts;
- maintained frontend dependency and vulnerability policy if the frontend is promoted from optional example to deliverable.

The architecture contract gate (`python scripts/check_architecture_contract.py` and `lint-imports`) must remain in blocking CI beside `pytest -q tests/architecture tests/test_packaging_contract.py --no-cov`; `docs/architecture_contract.toml` is the reviewed topology source of truth.


## Resolver marker scope for the optional dependency repair

The refreshed native lock makes Secretstorage's Cryptography and Jeepney child edges unconditional within that package. Its parent Keyring edge still selects Secretstorage only when `sys_platform == 'linux'`; this is the complete dependency-path boundary, rather than an inferred Windows or Pyodide installation result. HTTPX2's new jsfetch transport is likewise conditional on Emscripten. Current release acceptance is Linux Python 3.12. No Windows, Emscripten or Pyodide runtime acceptance is inferred from the lock's graph or successful Linux checks.

## Complete configured lint acceptance (issue #188)

The issue #188 release gate runs `ruff check .` with the complete committed rule set, in addition to the narrower blocking CI static smoke. The repair preserves the existing imported compatibility attributes using explicit same-name aliases; it does not remove those exports or add lint ignores. Benchmark callbacks explicitly bind their loop arrays/factors/right-hand sides, and the discarded timing-loop assignment retains the same solver call. Existing callback execution is synchronous, so the old diagnostic does not establish incorrect historical timings or numerical results.

Run the full format/source/compatibility gates and the cached-LAPACK `--quick` contract smoke, then verify fresh normal-wheel numerical v0/v1 replay. Quick timing samples are not a performance-promotion claim. Runtime byte identities legitimately change in the four import-declaration modules; retain historical evidence with its original hashes and generate new current identity-bound artifacts. Compiler-schema v1 and broader scientific acceptance remain separate obligations. No solver arithmetic, fixture, tolerance, public signature, dependency/lock, capability maturity, or workflow enforcement is changed by this repair.

### Incidental import-attribute removal boundary

Five pre-existing 0.1.x namespace attributes are preserved during lint cleanup.
They are not advertised public API, a new compatibility facade, or additional
solver capability. The absence of known in-repository callers does not prove
that all installed consumers can tolerate deleting them.
`tests/integration/test_legacy_import_attributes.py` characterizes the direct
consumer imports and their identity with the existing owner objects:

| Retained import location | Attribute | Canonical owner |
|---|---|---|
| `integrations._compiled_pde_validation` | `EXPECTED_PROBLEM_ID` | `integrations._compiled_pde_contracts` |
| `validation.fd_evidence.grid_metrics` | `_solve_compiled_black_scholes_grid` | `integrations.compiled_pde_black_scholes_route` |
| `validation.fd_evidence.perturbations` | `_solve_compiled_black_scholes_grid` | `integrations.compiled_pde_black_scholes_route` |
| `validation.fd_verification` | `_solve_compiled_black_scholes_grid` | `integrations.compiled_pde_black_scholes_route` |
| `validation.fd_verification` | `_upper_call_boundary` | `integrations.compiled_pde_black_scholes_route` |

All locations use the `finite_difference_options.` prefix. Private owner paths
in this table identify current implementations; they are not recommended new
public imports. New callers use the documented compiled-adapter and verification
APIs. The removal-review milestone is the first deliberate distribution-major
namespace audit, **no earlier than 1.0.0**. That review must audit repository and
known downstream callers, record an explicit keep/remove disposition and migration
evidence, and update these guards in the same change. This is a review trigger,
not scheduled deletion. If a supported public consumer is found, removal first
requires the replacement, warning version, removal version/date and migration
example required by AGENTS.md section 18. No public deprecation is announced by
this lint repair.

Run the five source cases with
`python -m pytest -q tests/integration/test_legacy_import_attributes.py --no-cov`.
The same dependency-free test file can run from an unrelated directory with
`<normal-core-env>/bin/python -I <absolute-test-path>`; its imports must resolve
to the installed wheel. Release evidence also removes each retained attribute
in a disposable child process and verifies that its corresponding case fails.
These negative controls prove the guard detects deletion without mutating the
package on disk. Neither the guards nor the aliases add numerical behavior.

Primary rule semantics: [Ruff explicit re-exports](https://docs.astral.sh/ruff/rules/unused-import/) and [Ruff loop-variable binding](https://docs.astral.sh/ruff/rules/function-uses-loop-variable/).


## Registered compiler fixtures in normal wheel acceptance (issue179)

The package job runs the registered compiler fixture regression file with the
clean normal-wheel interpreter in isolated mode outside the checkout. It first
requires actual installed package origin and noneditable distribution metadata.
Both packaged compiler records then run through both numerical solver APIs,
with unchanged analytical price/Delta/Gamma and convergence limits, alongside
unknown-version, inconsistent-hash and semantic-mutation refusal controls.
Source collection alone cannot substitute for this functional wheel gate.
The packaging contract independently requires both legacy and current compiler
JSON members. A controlled omission of the real compiler-v1 wheel member was
accepted by the preceding contract and is now rejected. The legacy default and
numerical algorithms are preserved; these public-synthetic gates do not claim
general symbolic compilation, market calibration or wider scientific release.


## October 2026 declared lock security refresh

Both optional development locks exclude the installed vulnerable Certifi,
Filelock, GitPython, Msgpack, Pillow and Virtualenv releases observed by the
unsuppressed 2026-10-31 audit. Existing direct ranges require
GitPython>=3.2.1,<4, Virtualenv>=21.15.2,<22 and Streamlit>=1.66.1,<2.
Streamlit1.66.1 natively admits Pillow13 (<14); earlier1.66.0 capped it below13,
so no resolver override is used. Virtualenv requires Packaging>=26.3 and
Python-discovery>=1.6.1. Both locks use supported patched releases and preserve
Python3.12 plus all numerical package pins. Streamlit's unused transitive
Blinker, Cachetools, Httptools, Tenacity and Toml packages leave the development
lock through ordinary dependency resolution. No numerical implementation,
coefficient, fixture, tolerance, capability or mandatory core metadata changes.

Run `tests/architecture/test_october_dependency_repair.py`, the existing source
gates and normal wheel/profile checks. Independently install each frozen lock,
check coherence, audit its entire installed inventory without skips or ignores,
and retain its SBOM; historical fixed-version hints are not current audit proof.
An installed vulnerable-version finding does not establish a reachable live
exploit in FDO. Pillow's direct repository consumer is the public-synthetic
README figure generator; optional UI/visualization compatibility stays tested.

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
