# Problem 1 - High-Precision Bond Pricing Engine

Deterministic, high-throughput bond pricing engine with exact `Decimal` reference pricing, vectorised NumPy batch pricing, day-count and business-day convention registries, market curve/Z-spread valuation, price-elasticity demand analysis, CLI, HTTP API, and an offline web UI.

## One-Command Run

```bash
make run
```

Docker equivalent:

```bash
docker build -t yubi-bond . && docker run --rm -v "$PWD/out:/app/out" yubi-bond run-sample
```

No-Docker fallback:

```bash
pip install --require-hashes -r requirements.lock && python -m bondengine run-sample
```
