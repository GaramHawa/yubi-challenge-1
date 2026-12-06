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
