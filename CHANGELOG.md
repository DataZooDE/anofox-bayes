# Changelog

All notable changes to anofox-bayes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning is **CalVer**,
`YYYY.MM.DD`, matching the other DataZoo extensions. The **draws schema**
(`docs/DRAWS_CONTRACT.md`) is versioned separately — and stays a plain integer — so
that draw tables persisted by a customer remain readable across extension upgrades.

A dated version makes no compatibility claim, so anything that would have been a
breaking change under semver has to be stated here in words. The draws schema is
where compatibility is actually promised.

## [Unreleased]

### Fixed

- Telemetry obeys `enable_external_access = false`, and a telemetry server that hangs up no longer ends the process
  (SIGPIPE on Linux and macOS). Nothing is sent from CI.

## [2026.10.24]

### Added — DuckDB 2.0

- **Supports DuckDB 2.0.0.** Binaries for DuckDB v2.0.0 are published to
  `get.erpl.io` next to the v1.5.6 ones, so `INSTALL 'anofox_bayes' FROM
  'http://get.erpl.io'` works from either DuckDB version.
- Builds and tests on **DuckDB 2.0.0** and **v1.5.6** from one source tree, through the
  `duckdb-compat` header library (no version checks at call sites). macOS links the
  `Security` framework that DuckDB 2.0's HTTP client needs. CI builds the 2.0 line on
  every platform and smoke-loads the artifact. The draws schema is unchanged.
- On DuckDB 1.5.6, give named arguments in the documented order.

### Removed

- Dropped DuckDB 1.4.x LTS support; the v1.4.5 build, smoke-test and deploy jobs are
  gone from CI. Supported: DuckDB 1.5.6 and 2.0.

### Fixed

- On DuckDB 2.0 the group and parameter name vectors behind `anofox_bayes_fit`'s
  dictionary output are now sized, so DuckDB knows the dictionary size instead of
  treating it as unknown.

## [2026.08.10]

### Changed — releases are dated (CalVer), not semantic

Tags become `vYYYY.MM.DD`, matching `erpl`, `erpl-idoc`, `erpl-tunnel`, `gdrive` and
the rest of the fleet.

- **`anofox_bayes_version()` now returns the release date**, e.g. `2026.08.10`. It is
  still read through the FFI, so it still proves the Rust core is linked in.
- **The version no longer comes from `Cargo.toml`.** Cargo parses the manifest version
  as semver and rejects `2026.08.10` outright — *invalid leading zero in minor version
  number*. Only the zero-stripped `2026.8.10` would parse, and that is a different
  string from the tag. The release version is therefore a constant in
  `crates/anofox-bayes-core/src/lib.rs`; the manifest keeps a semver number that is
  crate metadata and deliberately not the release identity.
- **`scripts/check_version.sh` guards the three copies** — Rust constant, C++ fallback,
  banner — and on a tag build the tag itself. A stale constant is otherwise invisible:
  the extension builds and loads while reporting the previous release.

### Added

- Per-platform smoke tests: the shipped artifact is installed into a stock DuckDB CLI,
  loaded, and asked to run a real query on Linux, macOS and Windows.

## [0.1.0] — 2026-08-07

The last release under semantic versioning. The entries below were recorded under
*Unreleased* and never moved when the tag was cut; every commit they describe is an
ancestor of `v0.1.0`.

### Changed — the F2 bridge takes its curvature from `anofox-statistics`

`bridge.rs` loses **326 lines** and gains 136. What goes is a duplicate of work the
upstream crate was already doing.

- **`observed_information` walked every observation** rebuilding the AFT Hessian from
  `AftDistribution`'s first two derivatives, and **`aligned_priors` re-implemented that
  crate's private `build_penalty`** so a prior landed on the same coordinate. Both
  existed for one reason: `fit_aft` computed the matrix and threw it away before
  returning. `ROADMAP.md` §3.1b already conceded the point — *"roughly a third of the
  work was assembling a matrix from public primitives that already existed as a private
  local variable one crate over."*
- **It reports both now.** `AftInference` carries the penalised observed information
  and its inverse in design order (DataZooDE/anofox-statistics#120 and #126), so the
  bridge reads them instead of re-deriving them. Its own `laplace::inference` call goes
  too — the import is no longer needed at all.
- **The deletion was licensed by measurement.**
  `the_published_covariance_is_the_one_anofox_stats_core_reports` was written *first*
  and shows the two matrices agreeing entry for entry to `SE_AGREEMENT_TOLERANCE`
  across Weibull, lognormal and log-logistic, on a covariate held away from zero so the
  off-diagonal was not incidentally zero.
- **The seam is still checked**, and the check now means something different: not that
  arithmetic done here is right, but that the pinned revision still means the same
  thing by this likelihood. A revision that changed it fails loudly rather than
  publishing a different posterior under the same name.
- **Three tests were removed with their subject** — the finite-difference check on the
  rebuilt Hessian and the two prior-alignment tests. What replaces them is not nothing:
  `a_gaussian_prior_narrows_the_bridged_posterior_and_not_only_the_mode` is now what
  proves the curvature handed over is the *penalised* one, since a likelihood-only
  curvature would move the mode and leave the width alone.

Every refusal path was verified individually rather than by a suite total, because
three of them originated in the deleted code: an empty cohort, a rank-deficient design,
and a failed mode search each still arrive as the verdict they did before.

### Changed — `model_id` is added once per chunk instead of once per row

A 12 % cut in the time to materialise a draws table, measured on a 5 000-group
`conjugate_anomaly` fit emitting 5 000 011 rows: **1.10-1.14 s before, 0.96-1.00 s
after**, three runs each.

`model_id` is one value for an entire fit, and at 16 hex characters it is past the 12
bytes `string_t` inlines -- so the emit loop heap-copied the same string once per row.
It is now added to the chunk once.

**`group_id` and `param` are deliberately left alone, because caching them was
measured and was slower**: 1.17-1.20 s, worse than doing nothing. A 2048-row chunk
spans more distinct groups than a small pointer-keyed cache holds, so most rows paid a
full scan *and* still called `AddString`, and both columns are usually short enough to
inline in the first place. The roadmap's suggestion to attack all three string columns
was right about `model_id` and wrong about the other two.

### Added — the counterfactual suite runs, instead of reporting a pass for skipping

`test/sql/scenario_counterfactual.test` was a specification that never executed. It is
now a test: **57 assertions**, run by `make test_scenario` in the Validation workflow,
which had already paid for `make release`.

- **The recorded blocker is gone.** It read *"signed anofox-scenario binaries, or a
  `test/unittest` that permits unsigned extensions -- neither in this repository"*.
  anofox-scenario is published in the DuckDB community repository, so
  `INSTALL ... FROM community` yields a signed binary and `LOAD anofox_scenario`
  succeeds inside `test/unittest` with no `-unsigned` anywhere. The Makefile's note
  that the community repository "silently does nothing" for it was out of date.
- **Signing was not the whole story.** `require anofox_scenario` skips even when the
  extension is installed and loadable, because `require` answers "is this statically
  linked" rather than "can this be loaded" -- and a skipped suite reports as a pass.
  The suite now guards on `require-env ANOFOX_SCENARIO` and loads explicitly, so a
  developer without the extension still skips the file while CI gets a real run.
- **What it buys.** BR-9's composition is checked rather than hand-verified: the draws
  are asserted bit-identical inside every branch, and `model_id` is asserted to diverge
  because the data fingerprint covers the branch's rows.

### Changed — WASM archs are excluded from the distribution matrix

The three `wasm_*` builds have failed on every run for a while, and a permanently-red
pipeline hides the day it goes red for a new reason. They are now excluded and the
reason is written down.

- **The blocker is upstream and exact.** `extension-ci-tools` pins the WASM job to
  `dtolnay/rust-toolchain@1.86.0`; `argmin 0.11`, reached transitively through
  `anofox-regression`, calls `is_multiple_of`, stable only from 1.87. Four `E0658`s,
  none in this repository.
- **This extension is WASM-ready.** `cargo check -p anofox-bayes-core --target
  wasm32-unknown-emscripten` on 1.97.1 compiles clean. Deleting one `exclude_archs`
  entry is the whole fix once upstream bumps the pin.
- **`engines/nuts.rs` now selects a sequential chain loop under
  `#[cfg(target_family = "wasm")]`**, matching what `parallel.rs` has always done:
  rayon cannot spawn a worker on `wasm32-unknown-emscripten`. Same chunking, same
  order, same draws.

### Added — seven demo TUIs, one per model family

`demo/` — a uv workspace with a shared Textual shell and one runnable demo per agent
concept. Each opens a real DuckDB, loads this extension, generates a deterministic
fixture and runs real fits; `--headless` prints the whole run instead.

- **The screen is an SQL pipeline you step through.** Every step shows the prose that
  says why it exists, the SQL verbatim, the real result rows and a plain-language
  verdict. Exactly one step per pipeline calls `anofox_bayes_fit`; everything after it
  re-reads the same draws table, and the activity log timestamps each statement so the
  "a second question costs no second fit" claim is checkable rather than asserted.
- **Refusal is on screen in four of the seven.** The intervention demo refuses a donor
  pool with no parallel pre-trend, the price round names the segment whose prices never
  moved, dunning quarantines a segment with too little churn to model, and cash runway
  refuses a ledger that does not reconcile.
- **Fixtures are deterministic and drawn from the model.** Built in SQL from
  `anofox_bayes_uniform` / `anofox_bayes_std_normal`, which are pure functions of
  `(seed, key, draw)` — no `setseed()`, no `random()`, the same rows on every machine,
  and several drawn from the family's own likelihood by inverse CDF so the data really
  is from the model the fit inverts.
- **Long fits report progress.** The F1 fit in the safety-stock demo takes about three
  and a half minutes; steps announce themselves before running, a ticker shows a spinner
  and live elapsed, and the fit step says what the sampler is doing — read out of the
  SQL rather than duplicated in prose.
- Tested three ways: every pipeline step executes, the claims hold (one fit, questions
  cheaper than fitting, the advertised family matches the draws table, every what-if
  moves an answer, every fixture reproducible, every rendered string valid markup), and
  seven pilot-driven journeys drive the real app through its real bindings, workers and
  modals.

### Fixed — two refusal-contract violations

Both were found by driving the extension with realistic data and probing its own
documented guarantees. They are the same class of failure, and it is the one the
refusal machinery exists to prevent: a fit that cannot answer must say so **on a
`__status__` row**, not by raising and not by claiming success.

- **`varying_variance_gaussian` raised an internal error instead of refusing.** On a
  constant response `assess` correctly returned `Readiness::degenerate` — but a verdict
  only decides the status row, and the engine still ran. NUTS cannot find a usable
  starting point on a likelihood with no interior maximum, so the call failed with
  *"internal error: NUTS could not find a usable starting point for chain 0"* and there
  was no table for an agent to branch on. Fixed with the `refuses()` short-circuit
  `hier_negbin` documents: a refusing model exposes a trivially-explorable standard
  normal whose `constrain` yields NaN, so the refusal travels as data. Pinned by
  `a_constant_response_is_refused_through_the_status_row_rather_than_an_error`.

- **`censored_aft` reported `converged` on a fit over zero rows.** A non-finite value in
  the `time` column leaves every row unusable, so the per-group loop produced no
  verdicts — and `Readiness::worst` folds from `Converged`, making the worst of *nothing*
  a pass. The draws table came back with `__n_obs__ = 0`, `__n_groups__ = 0` and
  **`anofox_bayes_is_actionable` reporting `true`**: an agent would have acted on a fit
  of nothing. Every other family in the catalog raises `InsufficientData` on the same
  input. Fixed by spelling out the empty case, as `conjugate_anomaly` already does.
  Pinned by `a_fit_over_no_usable_rows_refuses_rather_than_reporting_converged`.

### Fixed — `dist: 'exponential'` no longer condemns itself on a scale it never estimates

Reported as a known limitation before, on the grounds that the fix was a contract
decision rather than a patch. The decision is taken here, and it is the narrower of
the two options that were on the table.

- **The defect.** Under `exponential` the AFT scale is held at 1 *by the definition of
  the distribution*, so its posterior standard deviation is exactly zero and `ess`
  returns `0.0`. The gate saw a dead parameter and graded the whole fit `degenerate`
  while every coefficient was estimated correctly and the other three distributions
  converged on the same data. An agent reading `anofox_bayes_is_actionable` was told to
  ignore a fit that was fine.
- **Not fixed by looking at the draws.** `ess` returning zero for a parameter that never
  moves is deliberate — it is what stops a genuinely stuck sampler passing an
  `ess >= 400` gate — and a stuck chain is indistinguishable from a constant one by its
  values alone. Inferring "structurally fixed" from the draws would have handed the
  stuck chain the same exemption.
- **The family declares it instead.** `CompiledModel::fixed_params` names the parameters
  a model reports but does not estimate; `censored_aft` returns `sigma` under
  `exponential` and nothing under the other three, so a scale that genuinely fails to
  mix still condemns the fit it belongs to. The default is empty, so a family that
  declares nothing gets no exemption.
- **Nothing moves in the draws contract.** `sigma` is still published, still exactly 1,
  so a consumer joining on `param = 'sigma'` need not branch on `dist` — which is why
  the alternative, omitting the row, was rejected.
- **The scope is asserted, not described.**
  `declaring_a_parameter_fixed_exempts_that_parameter_and_no_other` grades a posterior
  with two dead parameters three ways: exempting neither condemns, exempting `sigma`
  still condemns for `beta` and names only `beta`, exempting both converges.

### Changed — NUTS runs its chains in parallel

A four-chain fit used one core and left the rest of the machine idle. Chains are
independent by construction, so this was pure waste — and `parallel.rs` already
described "chains under NUTS" as one of this crate's parallel sites, which it was not.

- **Measured, end to end, on the same binary.** `test/sql/f1_hier_negbin.test`'s
  spare-parts fixture (14 SKUs, 4 chains × 2000 draws) takes **12.71 s** under
  `SET threads = 1` and **3.35 s** under `SET threads = 4` — a **3.8× speedup**. Eight
  threads buys nothing further: four chains is the ceiling this axis has, and the
  larger units of parallelism remain groups and fits.
- **Not a new thread pool.** The chains run on the rayon pool
  `parallel::with_thread_budget` already sizes from DuckDB's `SET threads` /
  `SET anofox_bayes_threads`, so an operator who caps the process at one thread still
  gets one thread — asserted by `a_single_thread_budget_runs_chains_one_at_a_time`.
  `nuts-rs`'s own `parallel` feature stays off.
- **Draws are unchanged, bit for bit.** Chain *c* seeds from
  `BayesRng::for_chain(seed, c)` and writes only into slices it alone owns, so its
  output is a function of `(seed, c)` and of nothing the scheduler decides. The
  invariants were committed as failing-if-broken tests *before* the change: identical
  digests across thread budgets and across repeated runs, each chain's draws in its own
  block in chain order, and statistics still aligned with their chain. `stats` is now
  pre-sized and indexed rather than pushed, which is what makes the last of those true.
- **Errors are reported by chain index, not by whichever failed first**, so the message
  a failing fit produces does not depend on machine timing.
- **A note for anyone timing this.** `pooled_gaussian` reduces to sufficient statistics
  at compile time, so its log density costs the same at 400 rows as at 60 000 and its
  fits are too fast to show any of this. The speedup is real only where the likelihood
  walks the data on every gradient evaluation, which is every hierarchical family.

### Added — F4 `payment_delay`, the hierarchical duration GLM (roadmap gap 8)

Agent 04, cash runway, is unblocked. `docs/THEORY.md` has the model and
`test/sql/f4_cash_runway.test` the run a treasury team would make.

- **The roadmap's own objection was right about the facts and wrong about their
  weight.** Gap 8 read: *"a native Gamma-delay family buys the Gamma branch and little
  else."* True — and the Gamma branch is the whole question. A CFO asks
  `P(cash ≥ obligation on date X)`, which is a tail, and a lognormal and a Gamma with
  the same mean and the same coefficient of variation diverge there without bound.
  Measured on the shipped fixture: the two branches' posterior mean delays agree to
  within **5 %** on all six segments, and the lognormal's **99th percentile** for the
  slowest segment overshoots the Gamma's by **more than 10 %**. `ROADMAP.md` §3.5.
- **`log mu = intercept + x'beta + tau·z_g`, `z ~ N(0,1)`**, with
  `delay ~ Gamma(shape, shape/mu)` or a mean-preserving lognormal under `dist`. Both
  branches parameterise the *mean*, so a `dist` switch leaves the coefficients meaning
  the same thing and the two fits directly comparable.
- **NUTS only**, non-centred, `target_accept` 0.95 — the same geometry `hier_negbin`
  refuses `laplace` on, with the same explanation rather than a silently worse answer.
- **`prior.tau.scale` carries a concrete default (half-normal 1.0)**, unlike
  `hier_negbin`'s flat one, and `THEORY.md` §3's objection does not bite: `tau` is the
  spread of a *log* mean and is dimensionless, so one log unit means the same thing in
  euros, days and kilograms. Flat is proper and measurably worse — the upper tail is
  where the sampler diverges and every divergence is a refusal.
- **Two deliberate non-features, both documented in the family description and the
  refusal table.** Dispersion is *pooled*: a ledger whose segments differ in spread
  rather than level is `varying_variance_gaussian`'s. And there is no censoring: an
  unpaid open item is a right-censored duration belonging to `censored_aft`.
- **The clock is named in the error.** A delay measured from the *due* date goes
  negative whenever a customer pays early; fitting the positive rows only would keep
  exactly the late payers and bias a cash forecast in the direction that matters most.
  A non-positive `y` is therefore a request error that names the invoice-date clock and
  both alternative families, not a filter.
- **Both log-densities pinned against a hand-written closed form**, and both analytic
  gradients against finite differences *away from the mode* — including on a dataset the
  family refuses, where a refusing model exposes a standard normal and the check would
  otherwise be vacuous. The `+ log tau` Jacobian is isolated and asserted to be
  detectable; the dispersion prior is asserted to carry **no** Jacobian, since it is
  declared on the coordinate it is sampled on.
- **SBC under NUTS**, 1024 replications, against a gate of 37.7: chi-squared **23.3**
  (`intercept`), **24.9** (`tau`), **19.9** (`shape`) and **16.6** on
  `delay_marginal_sd` — a function of all three at once, which is the assertion a
  per-parameter suite structurally cannot make. The same pipeline with every draw
  pulled 40 % toward its posterior mean scores 485/691/371/891 and is rejected.
- **`FamilyCode` 4** is now `payment_delay`, with the matching
  `anofox_bayes_family_text` arm. The BRD's F1–F7 grid is one family from complete.

### Added — F6 `hier_elasticity`, sign-constrained price elasticity (roadmap gap 9)

Agent 06, the price-increase simulator, is unblocked. **This gap had been closed
without building it**, and was reopened on the trigger the closure itself named.
`ROADMAP.md` §3.4 keeps both halves of that argument, because the case for closing it is
still the right case against the family that was *not* built.

- **What changed.** §3.4 closed gap 9 on the grounds that `pooled_gaussian` with
  `random_slopes` *is* hierarchical elasticity — which is true — and ended: *"what would
  change this: a customer needing elasticity on a likelihood `pooled_gaussian` does not
  have — count data with a log link, say, where the response cannot be logged because it
  is sometimes zero."* Agent 06's brief requires exactly that, plus a per-segment
  refusal `pooled_gaussian` has no verdict to report.
- **`log mu = intercept + eta_g + b_g·logprice + x'beta`**, with
  `b_g = -exp(psi + tau·z_g)` and `eta_g = tau_level·v_g`. Two non-centred hierarchies;
  negative binomial or Gamma likelihood; NUTS only, `target_accept` 0.95.
- **The sign is a constraint, not a tail probability.** Across every segment and all
  8 000 draws of the shipped fixture, **zero** non-negative elasticities — a property of
  the transform, so one would be a bug. And it does not hide a genuine disagreement: on
  data generated with volume *rising* in price the posterior piles against zero (mean
  above −0.25) rather than reporting a confident wrong magnitude.
- **There is no `unconstrained` slot**, deliberately. A switch turning the constraint
  off would make this family and `pooled_gaussian` + `random_slopes` the same model
  under two names, which is the `model_id`-splitting objection §3.4 was right about.
  The two remain genuinely distinct models, and each family's description points at the
  other.
- **`group_elasticity` is reported whole, not as an offset.** `pooled_gaussian`'s
  equivalent requires joining `beta[log_price]` to `group_slope[log_price]` on
  `(chain, draw)` and returns a wrong answer if that join is forgotten.
- **A segment whose prices never moved is named, not quietly pooled.** It is still
  fitted — its elasticity is the pooled prior, with a visibly wider interval — and it
  appears on its own `__group_status__` row with `__n_groups_unready__` counting it, so
  an agent quarantines one row rather than the whole table. That is the *"keine Aussage
  möglich, die Preise waren konstant"* PARTIAL the Entscheidungsvorlage has to carry.
  A panel where *no* segment's price moved is `degenerate` with `NULL` draws.
- **A concrete prior default on the elasticity magnitude** — lognormal, centred at unit
  elasticity, one log unit of spread. Admissible for the same reason as F4's `tau`: an
  elasticity is dimensionless. The resulting 95 % prior interval of roughly `[0.14, 7]`
  contains every published elasticity and excludes where a three-price-point segment
  would otherwise wander.
- **Both log-densities pinned against a hand-written closed form; both gradients against
  finite differences away from the mode.** *Both* `+ log tau` Jacobians are isolated and
  asserted detectable — this family has two chances to lose one — and the elasticity
  prior is asserted to carry **none**, since it is declared on `psi` directly.
- **SBC under NUTS**, 1024 replications, against a gate of 37.7: chi-squared
  **25.6** (`intercept`), **21.3** (`elasticity`), **20.4** (`tau`) and **22.9** on
  `volume_ratio_at_5pct` — the expected volume response to a +5 % move for a
  randomly chosen segment, evaluated by quadrature over the segment distribution.
  That fourth entry reads `psi` and `tau` jointly, so a posterior with the right
  marginals and the wrong correlation fails there and nowhere else. The same
  pipeline with every draw pulled 40 % toward its posterior mean scores
  498/401/871/395 and is rejected, so the gate is a gate.
- **`FamilyCode` 6** is now `hier_elasticity`, with the matching
  `anofox_bayes_family_text` arm. **The BRD's F1–F7 grid is complete.**

### Added — F1 `hier_negbin`, the hierarchical count GLM (roadmap gap 7)

Agent 01, C-parts safety stock, is unblocked. `docs/THEORY.md` has the model and
`test/sql/f1_hier_negbin.test` the scenario a planner would run.

- **The bridge was tested before the family was built, and rejected.** The roadmap
  deferred F1 on the expectation that a `negbinomial` GLMM through
  `anofox-statistics` would cover agent 01. Measured on 40 SKUs of four periods, the
  bridged 90 % credible interval for a SKU's own demand rate covers **0.76** where 0.90
  is nominal, and **0.41** at a higher demand level; the native family covers **0.90**.
  Handing the bridge the true dispersion for free moves 0.41 to 0.81, which shows the
  dispersion error propagating into the pooling scale (fitted `tau` 0.17 against a true
  0.6) rather than merely widening an interval. Upstream's own dispersion loop
  (`fit_negbinomial` with `alpha: None`) did not converge on 20 of 20 panels, and
  `GlmmResult` carries no standard error for `var_group` at all. `ROADMAP.md` §3.4 and
  `catalog::f1_hier_negbin::bridge_comparison`.
- **`y ~ NegBin(mu, phi)`, `log mu = intercept + x'beta + tau·z_g + log(exposure)`,
  `z ~ N(0,1)`.** Optional population-level covariates, optional exposure offset, and
  `likelihood: 'poisson'` for data that genuinely is Poisson.
- **Non-centred, and not as a config slot.** Measured on the same data, same sampler,
  same seed: `tau` reaches ESS 634 with R̂ 1.004 non-centred, against ESS 196 and
  R̂ 1.016 centred — the centred version fails this extension's own convergence gate.
- **NUTS only.** `laplace` is refused with an explanation rather than served: a Laplace
  posterior is a Gaussian at the joint mode, and a non-centred hierarchy has none —
  when every `z` is zero the likelihood does not depend on `tau` at all, so the mode
  search climbs a ridge that carries no posterior mass. Under a proper half-normal(1)
  it converges to a mean `tau` of 1.63 where the truth is 0.5, and grades itself
  `degenerate`.
- **Scale-free priors that do not presuppose the answer.** `tau` defaults to uniform on
  `tau` (proper posterior for ≥ 3 groups); `phi` defaults to uniform on the
  overdispersion `1/phi`, which is flat exactly at the Poisson limit. Both are declared
  on the natural scale, so the density carries `+ log tau` and `- log phi`
  **log-Jacobians**, pinned directly against the closed form — no engine-agreement test
  can see a missing one.
- **Overdispersion is detected and not invented.** On overdispersed data a 95 % reorder
  point achieves 95.4 % under the negative binomial and 87.4 % under Poisson; on
  genuinely Poisson data the negative binomial widens the interval by 6 % and its
  posterior for `1/phi` has a median of 0.027.
- **SBC under NUTS**, 1024 replications: chi-squared 8.1 (`intercept`), 17.3 (`tau`),
  21.3 (`phi`) and 14.3 on `marginal_sd` — a **function of all three at once**, which
  is the assertion a per-parameter suite structurally cannot make. The same pipeline
  with every draw pulled 40 % toward its posterior mean scores 502/630/490/616 and is
  rejected, so the gate is a gate.
- **`FamilyCode` 1** is now `hier_negbin` (append-only, as the contract requires), with
  the matching `anofox_bayes_family_text` arm.
- `BayesRng::poisson` added, for the count families' simulators.

### Added — `varying_variance_gaussian`, a residual scale per group and a learned pooling scale

Roadmap gap 5 and the learned-scale half of gap 4. Agent 04's tail question — "how much
buffer does *this* segment need?" — had no path through this extension, because
`pooled_gaussian` has one residual scale for the whole design and therefore gives two
segments with the same mean the same predictive interval whatever the data says.

- **A new family, not a mode of `pooled_gaussian`** (`ROADMAP.md` §3.3). Per-group
  `sigma` and a learned `pool_scale` each destroy conjugacy; folding either into F3
  would have made one family exact under some configurations and sampled under others,
  with `__engine__` varying by config slot under a single name.
- **The name was decided rather than defaulted.** `hierarchical_gaussian` was rejected
  because `pooled_gaussian` is hierarchical too and the pair would give a caller nothing
  to choose on; `heteroscedastic_gaussian` because the word has two accepted spellings
  and a family id is a string a caller types. `FamilyCode` is **8** — outside the BRD's
  F1–F7 grid, because this family is the substrate F4 and F6 will be built on rather
  than either of them. Append-only, so nothing already persisted moves.
- **Non-centred, and not optional.** `eta_g = tau * z_g`, `log sigma_g = mu_s + tau_s
  w_g`. The centred form is Neal's funnel and no step size explores it. There is no
  `centred` slot: the closed catalog's premise is that a caller cannot select a bad
  parameterisation.
- **`pool_scale` is now a parameter with a posterior.** Its own uncertainty widens every
  group effect, and a panel whose groups sit on top of each other learns to pool hard
  while one whose groups genuinely differ learns to leave them alone.
- **NUTS is the default, and SBC per engine is why.** Under `nuts` all fourteen ranked
  parameters are calibrated (χ² 6.3–24.6 against a 37.7 threshold at 1 024
  replications). Under `laplace` **none** are: `pool_scale` 3 942, `sigma_spread` 4 403,
  and the mode search does not converge at all on 3.1 % of replications. That is the
  expected result, reported rather than tuned away; `laplace` stays reachable and stays
  uncertified. `docs/THEORY.md` §5 carries the table.
- **Two findings worth carrying to the next hierarchical family.** A flat prior on `tau`
  is proper but its upper tail generates divergences (34 in 8 000 draws), and any
  divergence is a refusal — so the default hyperprior is a half-Normal at the response's
  own standard deviation, which is scale-free in the sense `THEORY.md` §3 demands. And
  non-centring fixes the funnel but not the intercept-versus-group-effects ridge the
  NUTS track reported for `pooled_gaussian`; that costs effective sample size, so budget
  `draws` above the 1000 default.
- **New seam: `LogPosterior::target_accept`**, defaulted to `nuts-rs`'s 0.8 so every
  existing family is bit-for-bit unchanged. This family declares 0.95 — the same dial as
  Stan's `adapt_delta`, raised for the same models — which takes divergences to zero on
  the test fixtures. Family-declared, not reachable from SQL.
- Tests: the log density checked against its closed form directly, including a test per
  transform that isolates its log-Jacobian and asserts the mutation would be visible;
  the analytic gradient against finite differences **away from the mode**; parameter
  recovery of known per-group sigmas and a known level spread; the tail question
  asserted against `pooled_gaussian` fitted to the same data as a control; and the
  required assertion on a *function of several parameters at once* — a group's level
  `intercept + group_effect`, whose joint posterior sd matches `sigma_g/sqrt(n_g)` while
  adding the marginal variances overstates it twenty-three-fold.
- `test/sql/f8_segment_spread.test` is the customer-facing scenario: a payment-delay
  buffer per segment, with `pooled_gaussian` fitted alongside to show what it cannot say.

### Added — `pooled_gaussian` random slopes

Roadmap gap 4, first half. `docs/ROADMAP.md` §3.3 scoped it and the scope held: random
slopes at a *fixed* `pool_scale` are a design-matrix change and nothing else, so the
family keeps its closed-form warranty. A per-group `sigma` and a *learned* `pool_scale`
break conjugacy and are not here.

- **`random_slopes`** — a predictor or list of predictors, each of which gains one
  column per group under the same `N(0, sigma^2 * pool_scale^2)` prior as a group
  intercept. Emitted as `group_slope[<column>]`, one parameter name carried across
  `group_id` exactly as `group_effect` is, so `GROUP BY param` stays meaningful at
  hundreds of groups and an existing downstream query keeps working.
- **An entry must also appear in `x`.** A random slope is a deviation *from* a
  population slope; without one the group slopes would be shrunk toward zero, which
  asserts the predictor has no effect — the claim `docs/ROADMAP.md` criticises
  `beta_scale` for making. Refused with a message naming the column.
- **The ridge closed form still holds exactly** on a design containing group slopes
  (agreement to `1e-9` against an independently assembled and solved system), and
  `exact`, `laplace` and `nuts` still agree on such a design.
- **The design is rank deficient by construction and the prior is what fixes it.** A
  predictor's group-slope columns sum to its fixed column — the intercept-plus-group-
  dummies trap one level up. `X'X + P` is positive definite exactly when the
  *unpenalised* columns are independent; rank deficiency there is still refused.
- **Laplace understates `sigma` by more as the design widens.** Each random slope adds
  columns without adding observations, and the mode-to-mean ratio
  `sqrt((2(a_n-1))/(2 a_n + p))` falls with `p`. Measured 2.3 % at n = 240, p = 10.
  The engine-agreement test pins the predicted ratio rather than loosening a tolerance.
- New SBC suite `f3_random_slopes_are_calibrated_under_the_exact_engine` (χ² 18.5–26.7
  at 15 df against a 37.7 threshold) and a `test/sql/f3_price_elasticity.test` scenario.
- **Non-breaking.** A fit without `random_slopes` is unchanged, parameter for parameter
  and draw for draw; `__schema_version__` and `ALGORITHM_VERSION` do not move.

### Changed — `conjugate_anomaly` fits its groups in parallel

Roadmap gap 14, first of three. `docs/SCALABILITY.md` carries the measurements.

- **Group parallelism.** Sampling and diagnostics now run one rayon task per group and
  per parameter. Crate-side wall time at 5 000 groups × 1 000 draws falls from 1 904 ms
  to 229 ms (8x); the BRD BR-1 acceptance case falls from 4.4 s to 2.8 s end to end
  (1.6x — the fit is now a minority of the query, and `SCALABILITY.md` says where the
  rest goes). `pooled_gaussian` is untouched: a pooled fit is one joint system.
- **Diagnostics were the bottleneck, not sampling** — 1 422 ms of the 1 904 ms above.
  That was not what `SCALABILITY.md` predicted, and it is why the biggest single
  improvement here is in `diagnostics::diagnose` rather than in the sampler.
- **⚠ `conjugate_anomaly` draws have changed, and `ALGORITHM_VERSION` is now 3.** Each
  group draws from a stream keyed on the group's **own identity**
  (`BayesRng::for_group(seed, chain, key)`) rather than from a shared sequential
  stream. That is what makes the parallelism safe, and it is a strictly better
  property than the one it replaces: a group's draws no longer depend on its position
  in the input relation, so re-ordering the rows, batching a wide group set, or
  fitting a group alone all reproduce the same numbers. A fit re-run on this build
  gets a *different* `model_id` from the same request on the previous build, rather
  than silently serving old draws under a new identity.
- **Row partitioning is ~6x faster** (`DataView::group_rows`, 113 ms → 18 ms at
  520 000 rows): one hash lookup per row instead of two ordered `BTreeMap` probes.
  First-seen group order — which fixes the parameter order and therefore the emission
  order — is preserved exactly.
- **Per-group *fitting* is deliberately still serial.** Running it on rayon was tried
  and measured *slower*; the conjugate update is one pass over sufficient statistics
  and the per-task allocation costs more than the arithmetic.
- `validation/bench.py --threads` now varies both thread axes (`SET threads` and
  `RAYON_NUM_THREADS`) and asserts the draws digest is identical across all four
  configurations. `cargo run --release --example scale_profile` reports the crate-side
  phase breakdown the numbers above come from.

### Added — `censored_aft` (F2), bridged onto anofox-statistics

Roadmap gap 2, and the first time HLD §3's "reuse before rebuild" has actually been
exercised.

- **`censored_aft` (F2)** — accelerated failure time regression with right censoring,
  in Weibull, lognormal, log-logistic and exponential form, optionally per group.
  The delivery-promise / time-to-event family. Worked example in
  `test/sql/f2_delivery_promise.test`; reference in `docs/API_REFERENCE.md` §2.3.
- **The bridge** (`crates/anofox-bayes-core/src/bridge.rs`) — anofox-bayes now takes a
  Cargo git dependency on `anofox-stats-core`, **pinned to an exact revision**, and
  calls its censored AFT fit in-process. No SQL round trip and no serialised matrix,
  which is what lets a fit performed in another crate participate in `model_id`: the
  data fingerprint is computed over the rows this crate selected, and the bridge
  refuses outright if the upstream fit read a different number of them.
- **The full covariance matrix, not the diagonal.** `fit_aft` returns only slices of
  the diagonal (`std_errors`), but the pieces the matrix is made of are public, so the
  observed information is reassembled at the returned mode and inverted by
  `anofox-statistics`' own routine. The reassembly is *checked*, not trusted: its
  diagonal must reproduce the reported standard errors, which it does to the last bit,
  and a mismatch is an error rather than a number to publish.
  Sampling from the diagonal instead would have inflated a predictive interval by a
  factor of ~25 on a correlated design, with every diagnostic still green.
- **`GaussianApproximation` / `GaussianBlock`** — a new catalog capability for a model
  that arrives already fitted, consumed by the Laplace engine. It carries the full
  precision matrix by construction, so the next bridged likelihood cannot accidentally
  reintroduce a diagonal. Blocks are independent, so a per-group model is naturally
  block diagonal and a refused group simply contributes no block.
- **Refusal semantics are mapped, not inherited.** `anofox-stats-core`'s error
  vocabulary is translated into `FitStatus` with a test per row: every-row-censored →
  `degenerate`, too few rows → `insufficient_data`, rank-deficient → `degenerate`,
  non-convergence → `failed`; a non-positive duration or non-binary event indicator
  stays a *request error* naming the column, because it is a malformed request rather
  than weak evidence. An unmapped upstream variant reports itself instead of being
  graded.
- **SBC suites for the bridged likelihood**, because bridging is not an escape from the
  calibration bar. `f2_exponential_is_calibrated` is a complete certificate (χ² 13.0 /
  12.8 against a 37.7 threshold); the Weibull suite certifies the coefficients only and
  says so in its name, because the upstream fit admits no prior on the scale and an
  improper prior cannot be sampled from. **`sigma` is therefore not SBC-certified for
  the distributions that estimate it** — recorded in `docs/THEORY.md` §5 rather than
  left to be discovered, and closable by a one-field change upstream.
- **`__family__` gains code `2`**, decoded by `anofox_bayes_family_text`. Append-only;
  `__schema_version__` does not move.

**C++ changes required by this work, for the central build:** exactly one —
`anofox_bayes_family_text` in `src/macros/bayes_macros.cpp` gains
`WHEN 2 THEN 'censored_aft'`, which is included here. Nothing else on the C++ side
enumerates families: `anofox_bayes_fit` passes the family name through the FFI as a
string and the catalog resolves it, so a new family needs no binding, no type and no
registration. The Rust workspace, `cargo fmt` and `cargo clippy` are clean; the
sqllogictest suite (`test/sql/f2_delivery_promise.test`) has **not** been executed
here because it needs the full extension build — its fixture and every threshold in it
were instead reproduced against `anofox-bayes-core` directly and checked to hold with
margin.

Also recorded, in `docs/THEORY.md` §8: replacing the posterior precision with its own
diagonal leaves 219 of 220 unit tests **and all six SBC suites** green. A per-parameter
check cannot certify a covariance, so every family now needs one assertion on a linear
combination of its parameters.

### Added — initial release, HLD phase 0.1

**SQL surface**

- `anofox_bayes_fit(relation, family, config)` — a pure table in-out function
  returning posterior draws. It materialises nothing itself; persistence is the
  caller's `CREATE TABLE ... AS SELECT`.
- `anofox_bayes_rhat`, `anofox_bayes_ess_bulk`, `anofox_bayes_ess_tail` — convergence
  diagnostics as aggregates over `(value, chain, draw)`, for `GROUP BY param`.
- Decision macros: `anofox_bayes_credible_interval` / `_lower` / `_upper`,
  `anofox_bayes_prob_greater` / `_less`, `anofox_bayes_service_level_quantile`,
  `anofox_bayes_status_text`, `anofox_bayes_is_actionable`,
  `anofox_bayes_family_text`.
- `anofox_bayes_version()`, `anofox_bayes_draws_schema_version()`.

**Draws contract**

- `__family__` — which catalog family produced the table, as its BRD F-number
  (`2` = `censored_aft`, `3` = `pooled_gaussian`, `7` = `conjugate_anomaly`). The `value` column is `DOUBLE`,
  (`3` = `pooled_gaussian`, `5` = `payer_alive`, `7` = `conjugate_anomaly`). The
  `value` column is `DOUBLE`,
  so the name cannot travel; reusing the existing F-numbering rather than minting a
  second one keeps one identity per family. Append-only, like `FitStatus` and
  `EngineKind`.
- `__n_groups_unready__` — how many of `__n_groups__` failed their own readiness check.
  `__status__` remains the collapsed worst-case verdict; this says how much of the fit
  that verdict is about.
- Both are new `__`-prefixed metadata rows and therefore **not** breaking:
  `__schema_version__` stays at 1. A consumer that assumed the metadata block was
  exactly eight rows long was relying on something the contract already said not to.
- `__data_fingerprint__` was considered and **not** shipped: a hex digest has no
  lossless home in a `DOUBLE`, and a fingerprint that silently collides is worse than
  an absent one. See `docs/DRAWS_CONTRACT.md`.

**Model catalog**

- **F7 `conjugate_anomaly`** — closed-form Normal-Inverse-Gamma and Gamma-Poisson
  posteriors per group, for anomaly questions answered as posterior tail
  probabilities. Serves the freight-audit agent.
- **F3 `pooled_gaussian`** — conjugate Gaussian linear model with optional partial
  pooling by group; the inference layer for difference-in-differences and interrupted
  time series. Serves the intervention-evaluation agent.
- **F5 `payer_alive`** — BG/NBD buy-till-you-die over per-customer
  `(frequency, recency, age)` statistics, estimating four population parameters.
  Serves the collections agent. Its `P(alive)` is closed form and **expressible in
  SQL**, so a fitted model rescores any customer list with a join and no re-fit —
  which is why the family is BG/NBD and not Pareto/NBD, whose `P(alive)` needs a
  hypergeometric function no database has (roadmap §3.2, §5).

  Boundary solutions are a documented hazard of this likelihood: where no repeat
  buyer has been seen to go quiet, it has no interior maximum. The family therefore
  finds its own mode at compile time and applies four checks to it — admissible
  range, stationarity, positive-definite curvature, and a marginal narrow enough to
  be an interval — reporting `degenerate` with `NULL` draws rather than an interval
  derived from curvature that is not a posterior.

**Engines**

- `exact` — closed-form sampling for conjugate families; the default for both.
- `laplace` — MAP plus curvature on an unconstrained scale, available on **both**
  families. Neither needs it, since both are conjugate; it is there because checking
  it against the exact posterior is the strongest correctness gate in the suite, two
  independent derivations of one distribution. On `conjugate_anomaly` the size of the
  disagreement is itself closed form (`1 - sqrt((n-3)/n)` on the spread of `mu`, per
  group), and the measurement matches it to four digits.
- `laplace` — MAP plus curvature on an unconstrained scale, available on
  every family, and the only engine for `payer_alive` and `censored_aft`. On the
  conjugate families it is checked against the exact posterior, which is the strongest
  correctness gate in the suite: two independent derivations of one distribution.
- `nuts` — the No-U-Turn Sampler, as a thin adapter over a pinned
  [`nuts-rs`](https://github.com/pymc-devs/nuts-rs) `=0.18.3` (pymc-devs; the sampler
  behind nutpie). Available on `pooled_gaussian`. No MCMC kernel is written here — the
  whole seam is one file, so an upstream bump is a review of one file. It exists for
  the families that have no closed form and for which a Gaussian at the mode is not
  honest; certifying it now against a family whose answer is known is the point of
  landing it before them.
  - Checked against the exact conjugate posterior at a tolerance **derived from the
    Monte Carlo standard error** (`sd/sqrt(ESS)`, with ESS measured from the draws
    rather than assumed), not from a round number that happened to pass.
  - Its own SBC suite, plus a fixture — the same pipeline with every draw pulled 40 %
    toward its posterior mean — that the suite is required to reject.
  - Deterministic: same seed, byte-identical draws, whatever the chain count and
    whatever DuckDB's thread layout. Chains are seeded from `(seed, chain)` and run
    sequentially; `nuts-rs`'s `parallel` feature is switched off deliberately.
  - `chains` defaults to **4** under this engine, and `warmup` (default 1000) is a new
    common config slot whose draws are discarded.
- The Newton search gained two globalisations, both found by building F5 and both
  fixing behaviour that was wrong rather than merely absent:
  - a **trust region** on the step. A backtracking line search only shrinks a step
    that made things worse, so a step landing in a distant *local* optimum was
    accepted. Measured: from `a = b = 1`, F5's first step moved `ln a` by +14.6 onto a
    flat ridge whose density was 248 lower than the true mode.
  - a **relative stopping rule** on the improvement in log density. The absolute
    `1e-8` gradient tolerance is unreachable for a likelihood summed over thousands of
    rows, where rounding error alone exceeds it, so a good fit exhausted its iteration
    budget and reported a convergence failure. F5's stationarity check scales with the
    number of customers for the same reason.

**Validation**

- Simulation-based calibration per family and per engine, with fixtures proving the
  harness rejects overconfident and biased posteriors before any real family runs.
- PyMC golden-run parity suite (`validation/`, uv + pytest), run in CI.
- 153 Rust unit tests, 181 sqllogictest assertions, 32 PyMC parity tests.

### Fixed

- **F3's residual-scale posterior was over-confident.** The Normal-Inverse-Gamma
  shape `a0 + n/2` is correct only when the coefficient prior is proper and
  sigma-scaled; under the default flat prior the textbook shape is `a0 + (n - k)/2`
  for `k` freely estimated coefficients. Every F3 credible interval was too narrow by
  `sqrt((n - k)/n)` — ~2 % on typical designs, growing with `k/n`. Found by the PyMC
  parity suite, which is the only harness that could have: SBC must draw its truth
  from a proper prior, and so only ever exercised the case where the old formula was
  right.

### Notes

- Under `exact` and `laplace`, sampling defaults to one chain, so `anofox_bayes_rhat`
  is `NULL` unless `{'chains': n}` is set. R̂ detects a Markov chain that has not
  mixed, and those engines draw independently — a second chain would buy an R̂ of 1.0
  that means nothing. **Their gate is ESS**, and tail ESS is its binding half. Under
  `nuts` the default is four chains and R̂ is computed and load-bearing.
- **The reserved sampler statistics are now populated.** `__lp__`, `__divergent__`,
  `__energy__` and `__step_size__` appear on a `nuts` draws table, one row per kept
  draw. They remain absent for the other engines rather than being written as zeros.
  `__schema_version__` does **not** move: the contract has always required consumers
  to filter on the reserved names they know.
- **Any divergence makes a fit `degenerate`.** Not a warning and not a budget: the
  draws around a divergent trajectory are not from the posterior.
- One consequence of a diagonal mass matrix, measured rather than assumed:
  `pooled_gaussian` with a `group` column has an intercept/group-effect ridge that
  NUTS mixes slowly along. The diagnostics report it as a low ESS and an R̂ above 1.01
  and the fit is refused, which is the correct outcome — `exact` remains the default
  for this family for exactly this reason.
- Draws schema version **1**.
- Licensed BSL 1.1 (Licensor DataZoo GmbH, Change License MPL 2.0).

### Not yet implemented

Families F1/F2/F4–F6, `anofox_bayes_predict` (posterior- and
prior-predictive), `anofox_scenario` catalog integration, async/job-style fit. See
[docs/BRD.md](docs/BRD.md) §7 and [docs/HLD.md](docs/HLD.md) §9 for phasing.
