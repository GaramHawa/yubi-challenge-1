# Problem 1 - High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income pricing library with three offline front doors (CLI, FastAPI JSON API, and server-rendered web UI) that validates bond term sheets and market snapshots, constructs day-count-exact cash-flow schedules, computes clean/dirty prices, yields, Z-spreads, analytic and scenario risk measures, and analyses order-book price elasticity of demand using dual-engine numerical parity between an exact 40-digit `Decimal` reference engine and a vectorised NumPy CSR fast engine.

## 1. One-Command Run

```bash
make run
```

* **Expected duration**: ~44 seconds on an ordinary laptop (excluding initial Docker base-image pull).
* **What it executes**: Prints Python/NumPy/environment fingerprint, runs the fast invariant `selfcheck`, prices `data/sample/bonds_sample.json` in both engines, prices a seeded 20,000-bond synthetic book with 1% reference audit, runs demand elasticity on `data/sample/demand_sample.csv`, runs a quick benchmark (`out/bench/bench_summary.json`), checks cross-worker determinism, writes all artifacts to `out/`, and prints `ALL CHECKS PASSED` (exit 0).
* **Outputs**: `out/prices.csv`, `out/prices.json`, `out/errors.json`, `out/summary.json`, `out/manifest.json`, `out/demand_summary.json`, `out/bench/bench_summary.json`.
* **Docker equivalent (without `make`)**:
  ```bash
  docker build -t yubi-bond . && docker run --rm -v "$PWD/out:/app/out" yubi-bond run-sample
  ```
* **No-Docker fallback** (used when Docker is unavailable on the host):
  ```bash
  pip install --require-hashes -r requirements.lock && python -m bondengine run-sample
  ```

## 2. Architecture and Execution Flow

```text
Pricing flow:
  TermSheet + MarketSnapshot (JSON/CSV)
    --> Strict Parser & Validator (ISO dates, Decimal parse_float, registries)
    --> Schedule Generator (backwards month math, stubs, EOM, ScheduleCache SHA-256)
    --> [Reference Engine: Decimal(prec=40) + Fraction DCF + Safeguarded Newton]
    --> [Fast Engine: CSR Structure-of-Arrays (float64) + Vectorised Newton + bincount]
    --> Risk Analytics (D_mac, D_mod, Convexity, DV01, Scenarios) & Parity Audit
    --> Canonical JSON/CSV Output (RoundingPolicy + input_hash/output_hash)

Demand elasticity flow:
  Bid Book / History (yield or price bids)
    --> Yield-to-Price Conversion (via pricing engine)
    --> Cumulative Demand Step Curve Q(p) & Proceeds R(p)
    --> Arc Elasticity + Log-Log OLS (PCG64 2000-resample Bootstrap CI) + Linear OLS
    --> Clearing Price p*, Cut-off Yield, Whole-Lot Largest-Remainder Allotment, What-If
```

**Dual-engine design and parity**: The `reference` engine (`Decimal` precision 40, per-call `localcontext`, exact `Fraction` day-count ratios, zero binary `float`s) is the audit ground truth. The `fast` engine flattens remaining cash flows into contiguous CSR NumPy arrays (`bond_idx`, `t_periods`, `t_years`, `cf_total` at 32.04 bytes/cashflow) and uses `np.log1p` + `np.exp` + `np.bincount` segmented sums with vectorised safeguarded Newton-Raphson. On every batch, `1%` of rows plus all warning rows are audited against `reference` (`INV-03`: clean price difference `<= 1e-8`, yield difference `<= 1e-10`).

## 3. Running UI, CLI, Tests, and Benchmarks

* **Web UI (`make ui`)**:
  ```bash
  make ui
  # or: python -m bondengine serve --port 8000
  ```
  Open `http://127.0.0.1:8000` (pages: `/` Price, `/batch` Batch, `/market` Market data, `/demand` Demand, `/verify` Verify). Works completely offline with JavaScript disabled.
* **CLI examples**:
  ```bash
  python -m bondengine price --bond data/sample/bonds_sample.json --mode price_from_yield --value 7.90 --settle 2026-06-18 --engine both --explain
  python -m bondengine batch --bonds data/sample/bonds_sample.csv --market data/sample/market_sample.json --out out --workers 2 --audit-pct 100
  python -m bondengine demand --book data/sample/demand_sample.csv --issue-size 1500 --out out
  python -m bondengine selfcheck
  ```
* **Tests & quality gates (`make test`)**: Runs `ruff`, `mypy --strict` on core packages (`calendars`, `daycount`, `schedule`, `pricing`, `market`, `demand`), and `pytest` with `>= 90%` core coverage gate.
* **Benchmarks**: `make bench` (quick, `out/bench/`) or `make bench-full` (10k latency reps, 100k parity/throughput).

## 4. Input Schemas and External Data Execution

**Docker command for external evaluation data**:
```bash
docker run --rm -v /path/in:/in -v /path/out:/out yubi-bond batch --bonds /in/bonds.json --market /in/market.json --out /out
```

### Term Sheet + Valuation JSON (`POST /api/v1/price` or batch `.json`)
```json
{
  "bond": {
    "instrument_id": "EXAMPLE-NCD-2031",
    "kind": "fixed",
    "currency": "INR",
    "face_value": "100",
    "issue_date": "2024-03-15",
    "maturity_date": "2031-03-15",
    "coupon_rate": "8.25",
    "frequency": 2,
    "day_count": "30/360 US",
    "business_day_convention": "following",
    "maturity_business_day_convention": "preceding",
    "calendar": "sample-weekends-only",
    "end_of_month": false,
    "redemption_pct": "100"
  },
  "valuation": {
    "settlement_date": "2026-06-18",
    "mode": "price_from_yield",
    "yield_pct": "7.90",
    "compounding": "semi_annual"
  },
  "explain": true
}
```
Optional `TermSheet` fields: `first_coupon_date`, `penultimate_coupon_date`, `coupon_schedule` (`[{from_date, rate}]`), `amortization` (`[{date, pct_of_original_face}]` or `{"equal_installments": n}`), `equal_installments`, `accrual_adjustment` (`unadjusted`|`adjusted`), `ex_coupon_days`, `floating` (`{index, spread_bps, floor, cap, fixing_lag_days}`), `options` (`[{type, date, price}]`), `settlement_lag_days`.

### Batch CSV Columns (`data/sample/bonds_sample.csv`)
`instrument_id,kind,currency,face_value,issue_date,maturity_date,coupon_rate,frequency,day_count,business_day_convention,maturity_business_day_convention,calendar,end_of_month,redemption_pct,settlement_date,mode,value,compounding` (optional: `first_coupon_date`, `penultimate_coupon_date`, `trade_date`, `settlement_lag_days`, `final_period_simple_interest`, `equal_installments`).

### Market Snapshot JSON (`data/sample/market_sample.json`)
Requires `as_of` (`YYYY-MM-DD`) and `curves` (`{name: {compounding, day_count, interpolation, nodes: [{tenor_years|date, rate|rate_pct}]}}`); curve node `rate` is decimal (e.g. `"0.065"` for 6.50%) or supply `rate_pct`. Optional: `quotes`, `fixings`, `credit_spreads`, `max_quote_age_days`, `min_yield_pct`, `max_yield_pct`.

### Order Book / Demand CSV (`data/sample/demand_sample.csv`)
Bid book columns: `bidder_id,timestamp,yield_pct|price,quantity_face`. History columns: `date,price,quantity`.

## 5. Supported Conventions

| Category | Registered Keys |
| --- | --- |
| `instrument_kinds` | `fixed`, `zero`, `step_up`, `amortizing`, `floating` |
| `day_counts` | `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, `ACT/ACT ICMA`, `30/360 US`, `30E/360`, `30E/360 ISDA`, `30/360 Bond Basis` |
| `business_day_conventions` | `following`, `modified_following`, `preceding`, `modified_preceding`, `unadjusted` |
| `calendars` | `sample-weekends-only`, `weekend-fri-sat`, `no-weekends` (plus inline JSON & joint `+` calendars) |
| `frequencies` | `0`, `1`, `2`, `4`, `12` |
| `compounding` | `street`, `annual`, `semi_annual`, `quarterly`, `monthly`, `continuous` |
| `interpolators` | `linear_zero`, `loglinear_df` |

## 6. Determinism Guarantee and Scope (DET-6)

* The `reference` engine is bit-identical across any OS and CPU architecture (`Decimal` precision 40, per-call `localcontext`, no wall-clock calls, no unseeded RNG, sorted canonical serialization).
* The `fast` engine is bit-identical on the same container image and CPU architecture (`PYTHONHASHSEED=0`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, fixed chunk size `2048` independent of worker count). Across different CPU SIMD widths, NumPy `exp`/`log` can differ by ~1 ULP while remaining well inside `INV-03` (`1e-8`). Use `--engine reference` for authoritative bit-identical values.

## 7. Assumptions, Limitations, and Demand Elasticity Interpretation

* **Defaults (configurable per request)**: INR flavour, `T+1` business-day settlement lag, ISO-8601 dates `[1900-01-01, 2200-12-31]`, prices per 100 of current outstanding principal, street compounding, simple interest in the final coupon period (`final_period_simple_interest=true`), unadjusted accrual dates with independently configurable coupon and maturity payment rules, synthetic/illustrative sample data and calendars.
* **Out of scope**: Live market feeds, databases, authentication, tax/withholding, stochastic credit/OAS models, multi-curve OIS/projection discounting, and FX conversion.
* **Price elasticity of demand (2.3)**: Both interpretations are implemented and labelled: (1) **Economic (primary)**: order-book/history demand elasticity `(%ΔQ)/(%Δp)`, arc elasticity, constant-elasticity OLS (`ln Q = a + e ln p` with seeded PCG64 2000-resample 95% bootstrap CI), linear OLS, clearing price, proceeds-maximising price, whole-lot allotment; (2) **Rate-sensitivity (supporting)**: `-D_mod * y` reported in bond risk measures.

## 8. Repository Layout & Extension Recipe

```text
yubi-challenge-1/
├── README.md               # Architecture, schemas, run commands, results
├── SUBMISSION.md           # <= 800-word technical write-up
├── Dockerfile              # Multi-stage base -> test -> runtime (non-root)
├── Makefile                # run, ui, test, bench, check-submission, freeze
├── pyproject.toml          # Exact == pins, ruff/mypy/pytest/coverage config
├── requirements.lock       # Hash-locked runtime dependencies
├── requirements-dev.lock   # Hash-locked dev/test/QuantLib dependencies
├── AI_AUDIT_NOTES.md       # Honest log of real AI defects detected and fixed
├── data/sample/            # Synthetic illustrative sample bonds, curves, bids
├── scripts/                # gen_synthetic_book, make_golden, check_submission, freeze
├── src/bondengine/         # domain, calendars, daycount, schedule, market, pricing, demand, batch, io, bench, api, web, cli
└── tests/                  # unit, edge, invariants, property, golden, api, ui
```

**Adding a new convention**: (1) Add a subclass implementing the base ABC (e.g. `DayCountConvention` in `src/bondengine/daycount/conventions.py`), (2) register it on the module's `Registry` (`DAYCOUNT_REGISTRY.register(...)`), (3) add a unit test. `GET /api/v1/conventions` and UI dropdowns update automatically.

## 9. Measured Results (2026-12-06, Windows 11, Python 3.12.12, NumPy 2.5.5, AMD64 12 logical cores)

From `python -m bondengine run-sample` (`out/bench/bench_summary.json`, quick mode):
* **Reference single-bond (40 CF, `n=300`)**: p50 `3.21 ms`, p99 `4.98 ms` (`PERF-1` target `<= 10 ms`).
* **Fast single-bond (40 CF, `n=300`)**: p50 `0.75 ms`, p99 `1.53 ms`.
* **Prebuilt CSR throughput (20k book, 3 trials)**: `price_from_yield` median `2,441,347 bonds/s` (`PERF-2 >= 200k`); `yield_from_price` median `53,543 bonds/s` (`PERF-3 >= 20k`); fast vs reference speed-up `4,357.6x` (`PERF-5 >= 50x`).
* **End-to-end throughput (1 core)**: `2,623 bonds/s` (1k), `2,328 bonds/s` (5k), `2,309 bonds/s` (20k `run-sample`) (`PERF-4 >= 2,000`).
* **CSR memory footprint**: `32.04 bytes/cashflow row` (`PERF-6 <= 200`).
* **Web UI single-bond POST (`n=30`)**: p95 `7.10 ms` (`PERF-7 <= 300 ms`).
* **Worker scaling (4k bonds, spawn)**: 1w `2,175 b/s` (`1.0x`), 2w `3,172 b/s` (`1.46x`), 4w `3,178 b/s` (`1.46x`); identical `output_hash` across all worker counts.
* **Parity**: `0` failures across 18 sample bonds, 200 audited rows of 20k book, and 100 audited rows of quick bench (`max_abs_clean_diff = 0.000000000000`).
* **Quality gates**: `92 passed` (1 slow deselected) in `9.23 s`, `91.62%` core line coverage, `ruff` & `mypy --strict` clean; `run-sample` wall time `43.92 s`.
