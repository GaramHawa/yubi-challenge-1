# Problem 1 - High-Precision Bond Pricing Engine
Candidate Name: Changela Vivek Vimalbhai
Institution & Roll Identifier: VIT-AP | 23BCE8743
GitHub Repository Link: https://github.com/GaramHawa/yubi-challenge-1
Target Commit Hash: bd4e00953f3de3352a0d9697affeca6d7fb630ed

## 1. Problem Definition
Build a deterministic, high-throughput bond pricing engine handling market data, complex term-sheet conventions, day-count fractions, cash-flow schedules, and price elasticity of demand. We implement "price elasticity of demand" primarily economically—estimating how order-book/historical demand responds to price (`%dQ/%dp`) to derive clearing prices, revenue-maximising prices, and allotments—plus rate-sensitivity elasticity (`-D_mod * y`) in risk measures.

## 2. Solution Approach with use case
Workflow: (1) load term sheet and market snapshot; (2) validate ISO dates, `Decimal` inputs, and registries; (3) generate schedules with stubs, EOM, step-up, amortising, or floating rules; (4) compute prices, yields, or Z-spreads in `reference` or `fast` mode; (5) inspect risk measures, scenarios, and calculation trace; (6) analyse bid-book elasticity and what-if demand; (7) run chunked batch valuations with CSV/JSON downloads. Trade-offs: dual engines separate exact `Decimal` auditability from vectorised `float64` speed; fixed `2048`-bond chunks guarantee worker-independent hashes; registries allow live extension.

## 3. User Interface Design
Offline server-rendered Jinja2 UI (works with JS disabled; zero CDNs, gradients, shadows, or rounded corners) across five pages: `/` (Price: form, risk metrics, scenarios, cash flows, explain trace); `/batch` (Batch: CSV/JSON upload, paginated sortable results, downloads); `/market` (Market data: snapshot info, SVG curve chart, quote flags, JSON replacement); `/demand` (Demand: summary, SVG step/proceeds charts, elasticities, clearing, allotment, what-if); `/verify` (Verify: self-check runner and benchmark summary).

## 4. System Architecture & Technical Approach
Pricing follows `P_dirty = sum_k CF_k * (1 + y/f)^(-t_k)` (with simple interest `CF / (1 + w*y/f)` in the final period), `A = DCF(prev_coupon, settle) * c * outstanding`, and curve Z-spread `P = sum_k CF_k * DF(t_k) * exp(-z * t_k)`. The reference engine uses `Decimal(prec=40)`, `Fraction` day counts, and safeguarded Newton-Raphson; the fast engine flattens schedules into CSR structure-of-arrays (`offsets`, `bond_idx`, `t_periods`, `t_years`, `cf_total`) evaluated via `np.log1p`, `np.exp`, and `np.bincount`. Market snapshots are immutable and content-addressed (`SHA-256`). Conventions live in typed `Registry` instances exposed at `/api/v1/conventions`. Demand runs log-log OLS (`ln Q = a + e ln p`) with seeded `PCG64` 2,000-resample percentile bootstrap CIs alongside linear OLS and whole-lot largest-remainder allotment.

## 5. Invariants, Concurrency & Edge Conditions
Automated suites enforce `INV-01..20`: cross-process determinism (`PYTHONHASHSEED`), order/worker/chunk independence, fast-vs-reference parity (`<=1e-8` clean, `<=1e-10` yield), yield/Z-spread round-trips, par identity, yield monotonicity, exact `dirty=clean+accrued`, principal conservation, schedule/day-count/curve invariants, risk finite-difference consistency, allotment conservation, zero silent failures (`len(results)+len(errors)==len(inputs)`), demand recovery, static no-clock/no-float AST guards, cache transparency, 64-request concurrent `Decimal` context isolation (Trap T1), repo pinning hygiene, and CSS/template banned-list rules. Edge tests target Feb-29/EOM stubs, ICMA quasi-periods, negative/1000% yields, ex-coupon, options/floaters, bad quotes, <3 price levels, traversal, BOM CSVs, and simulated worker crashes.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11 (`Python 3.12.12`, `NumPy 2.5.5`, 12-core AMD64, seeded synthetic book, `bench --quick` / `run-sample`):

| Metric | Measured | Target |
| --- | --- | --- |
| Reference 40-CF single p99 | `4.98 ms` | `<= 10 ms` |
| Fast prebuilt price-from-yield | `2,441,347 b/s` | `>= 200k` |
| Fast prebuilt yield-from-price | `53,543 b/s` | `>= 20k` |
| Fast vs reference speed-up | `4,357.6x` | `>= 50x` |
| End-to-end 1k / 20k (1 core) | `2,623 / 2,309 b/s` | `>= 2k` |
| CSR memory per cashflow row | `32.04 bytes` | `<= 200 B` |
| Web UI single-bond POST p95 | `7.10 ms` | `<= 300 ms` |
| 20k audit parity max diff | `0.000000000000` | `<= 1e-8` |

## 7. Trade-Off Analysis & Scalability Limits
Using `Decimal` in schedule generation sacrifices raw ingestion speed for exact principal/accrued conservation; `cProfile` (`1.67s` on 2k bonds) shows `generate_schedule` (`0.95s`, 53%) dominates end-to-end batch time, followed by `sha256_canonical` (`0.22s`, 12%) and `TermSheet.from_dict` (`0.20s`, 11%). On 4k bonds with Windows `spawn`, scaling saturates at 2–4 workers (`1.46x`) due to subprocess startup overhead. At 10x scale, remediation replaces per-bond Python schedule objects with vectorised/cached date generation, columnar Arrow/Parquet I/O, `multiprocessing.shared_memory`, and streaming 64k chunks.

## 8. AI Assistance Audit Log
**Tools**: Antigravity (Gemini 4 Hydrogen High) for code/tests; Claude chat for specification drafting.
**Defect 1**: `generate_schedule` passed `frequency=None` for zero-coupon bonds using `ACT/ACT ICMA`, raising `VALIDATION_ERROR`; test sums of 40-digit `equal_installments` also leaked into Python's 28-digit default context (`99.9999...`). Caught by `test_inv_08_cashflow_conservation`; fixed with `freq_arg=1` fallback and `localcontext`.
**Defect 2**: `_solve_zspread_single_fast` returned midpoint `0.5*(lo+hi)` instead of `z` on residual convergence (`520.18` vs `40.35 bps`), caught by `test_inv_03_curve_parity`.
**Defect 3**: Multipart handlers checked `isinstance(upload, fastapi.UploadFile)`, rejecting Starlette `UploadFile` (`test_api_market_batch_and_demand`).
