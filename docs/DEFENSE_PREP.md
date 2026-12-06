# Technical Defence Preparation Guide (Appendix D)

> Note: Generated from Appendix D of the specification to help the candidate prepare for live defence. May be kept in `docs/` or removed before submission.

## Live-Change Drills (2-5 Minutes Each)

### 1. Add a new day count (e.g. `NL/365` or `ACT/365L`)
- **Where it goes**: Create a subclass of `DayCountConvention` in `src/bondengine/daycount/conventions.py` implementing `day_count()` and `year_fraction()` (returning `Fraction`, no floats), and register it with `DAYCOUNT_REGISTRY.register("NL/365", NL365(), "Actual/365 No Leap")`.
- **Vectorised parity**: Optionally add a vectorised branch in `src/bondengine/daycount/vectorized.py` (otherwise the generic fallback calls scalar automatically).
- **UI & API auto-discovery**: `GET /api/v1/conventions` and the Price UI dropdown read `DAYCOUNT_REGISTRY.entries()`, so `"NL/365"` appears automatically everywhere.
- **Test**: Add known-value + split/leap-year test in `tests/unit/test_daycount.py`.

### 2. Change weekend to Friday/Saturday, or settlement to T+0 / T+2
- **Weekend**: Pass `"calendar": "weekend-fri-sat"` (registered in `CALENDAR_REGISTRY`) or inline `{"name": "custom", "weekend_days": [4, 5], "holidays": []}`.
- **Settlement lag**: Set `settlement_lag_days` on `TermSheet` (or `ValuationRequest`) to `0` or `2` (or edit `DEFAULT_SETTLEMENT_LAG_DAYS` in `src/bondengine/config.py`).

### 3. Quote yields as annual-effective or continuous instead of street compounding
- Set `valuation.compounding` to `"annual"` or `"continuous"` (handled by `quoted_to_street_yield` / `street_to_quoted_yield` in `src/bondengine/pricing/prep.py` and vectorised equivalents in `src/bondengine/pricing/fast.py`).

### 4. Redeem on the next business day instead of the previous (maturity rule only)
- Set `"maturity_business_day_convention": "following"` independently of `"business_day_convention"` (checked by `generate_schedule` in `src/bondengine/schedule/generator.py` for the final cash flow).

### 5. Allow negative yields; show the solver bracket and monotonicity
- `safeguarded_newton_decimal` in `src/bondengine/pricing/solver.py` brackets down to `lower_bound_exclusive = -f` (where `1 + y/f > 0`). Because `CF_k >= 0` and `t_k > 0`, `P'(y) = -sum t_k CF_k (1+y/f)^(-t_k-1) / f < 0` and `P''(y) > 0` across the entire domain `y > -f`.

### 6. Add a new instrument kind (e.g. one-time bullet put)
- Register in `INSTRUMENT_KIND_REGISTRY` (`src/bondengine/domain/enums.py`), validate in `TermSheet.from_dict`, and handle via `options: [{"type": "put", "date": ..., "price": ...}]` in `src/bondengine/pricing/options.py`.

### 7. Change clearing rule from uniform price to pay-as-bid
- In `src/bondengine/demand/analyzer.py`, `proceeds` currently uses `p * min(Q(p), T)`. For pay-as-bid, integrate bid proceeds over filled bids `sum(p_i * allotted_i / 100)` inside `_compute_allotments` and `analyze_demand`.

## Key Defence Questions

1. **Why two engines?** Exact `Decimal(prec=40)` reference engine eliminates binary float contamination (`0.1`) and serves as legal/audit ground truth; vectorised NumPy CSR fast engine delivers >2.4M bonds/s on prebuilt tables and >2,300 bonds/s end-to-end. Parity (`INV-03`) proves clean price within `1e-8` and yield within `1e-10`.
2. **Determinism scope (`DET-6`)**: Reference engine is bit-identical across any OS/CPU. Fast engine is bit-identical on the same container image and CPU architecture; across different CPU SIMD widths (AVX2 vs NEON), `exp`/`log` can differ by ~1 ULP (`~1e-15`), still orders of magnitude inside `1e-8`.
3. **Why `Decimal` prec=40 + per-call `localcontext`?** Prevents global thread-context mutation (Trap T1: proven by `test_inv_18` setting `getcontext().prec = 6` concurrently).
4. **Why unadjusted accrual dates with adjusted payment dates?** Standard fixed-income convention (e.g. ICMA/ISDA fixed bonds): coupon amounts stay fixed per regular period while cash moves to the next/previous business day; maturity can follow a separate rule (e.g. `preceding` on NCDs).
5. **10x scale bottleneck**: `cProfile` shows `generate_schedule` (~52% of runtime) followed by canonical JSON hashing (~12%) and `TermSheet.from_dict` (~11%). Remediation: vectorised/persisted schedule store, Arrow/Parquet columnar I/O, `multiprocessing.shared_memory`, streaming 64k chunks.
