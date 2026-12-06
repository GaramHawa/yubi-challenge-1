# AI Assistance Audit Notes

Append-only log of genuine defects detected in AI-written code during development and testing.

Format per entry:
- **Date**: YYYY-MM-DD
- **Tool & Model**: ...
- **Context / What was generated**: ...
- **Defect**: ...
- **How detected**: ...
- **Root cause**: ...
- **Fix**: ...

## Entry 1 — Zero-coupon ACT/ACT ICMA frequency and Decimal context leakage
- **Date**: 2026-12-06
- **Tool & Model**: Antigravity (Gemini 4 Hydrogen High)
- **Context / What was generated**: `generate_schedule` in `src/bondengine/schedule/generator.py` and `equal_installments` tests in `tests/unit/test_schedule.py` and `tests/invariants/test_inv_08_09_10.py`.
- **Defect**: (1) Zero-coupon bonds (`frequency=0`) configured with `day_count="ACT/ACT ICMA"` raised `VALIDATION_ERROR` because `generate_schedule` passed `frequency=None` to `ActActICMA.year_fraction`. (2) Summing 40-digit `Decimal` principal installments outside `localcontext(make_decimal_context())` used Python's default 28-digit thread context and rounded `100` to `99.99999999999999999999999999`.
- **How detected**: Hypothesis property tests `test_inv_08_cashflow_conservation`, `test_inv_09_schedule_validity`, and `test_step_up_and_amortizing_equal_installments`.
- **Root cause**: `generate_schedule` mapped `frequency == 0` to `None` instead of fallback `1` for period day-count calculation, and test assertions used `sum()` in the default 28-digit `Decimal` context.
- **Fix**: Passed `freq_arg = bond.frequency if bond.frequency > 0 else 1` in `generate_schedule` and wrapped exact 40-digit `Decimal` summations in `localcontext(make_decimal_context())`.

## Entry 2 — Safeguarded Z-spread Newton solver returning unshrunk bracket midpoint
- **Date**: 2026-12-06
- **Tool & Model**: Antigravity (Gemini 4 Hydrogen High)
- **Context / What was generated**: `_solve_zspread_single_fast` in `src/bondengine/pricing/fast_single.py`.
- **Defect**: When `abs(fz - target_dirty) <= FAST_PRICE_TOL`, the early exit returned the bracket midpoint `0.5 * (lo + hi)` instead of the converged Newton iterate `z`. Because `hi` remained at its initial upper bracket `0.10`, the returned Z-spread was `520.17 bps` instead of `40.35 bps`.
- **How detected**: Parity invariant test `test_inv_03_curve_parity` comparing reference vs fast Z-spread on `spread_from_price`.
- **Root cause**: Combined residual tolerance (`abs(diff) <= FAST_PRICE_TOL`) and bracket-width tolerance (`(hi - lo) <= 1e-13`) into a single branch returning `0.5 * (lo + hi)`.
- **Fix**: Split the exit condition to return `z` immediately when `abs(diff) <= FAST_PRICE_TOL`, and `0.5 * (lo + hi)` only when `(hi - lo) <= 1e-13`.

## Entry 3 — Multipart file upload check failing with `fastapi.UploadFile`
- **Date**: 2026-12-06
- **Tool & Model**: Antigravity (Gemini 4 Hydrogen High)
- **Context / What was generated**: Multipart upload handlers in `src/bondengine/api/routes.py`, `src/bondengine/web/router.py`, and `src/bondengine/web/router_extra.py`.
- **Defect**: `isinstance(form.get("file"), fastapi.UploadFile)` evaluated to `False` on valid multipart uploads, returning HTTP 400 `VALIDATION_ERROR`.
- **How detected**: API integration test `tests/api/test_api.py::test_api_market_batch_and_demand`.
- **Root cause**: `request.form()` returns `starlette.datastructures.UploadFile`, which is the superclass of `fastapi.UploadFile`, not a subclass.
- **Fix**: Changed the `UploadFile` import to `from starlette.datastructures import UploadFile` across API and UI multipart handlers.
