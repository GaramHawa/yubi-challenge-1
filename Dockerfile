# Multi-stage Dockerfile for Problem 1 - High-Precision Bond Pricing Engine
FROM python:3.12.16-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TZ=UTC \
    LC_ALL=C.UTF-8 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --only-binary=:all: --require-hashes -r /app/requirements.lock

COPY src /app/src
COPY data /app/data
COPY pyproject.toml /app/pyproject.toml

RUN printf '#!/usr/bin/env python3\nimport sys\nfrom bondengine.cli import main\nsys.exit(main())\n' > /usr/local/bin/bondengine && \
    chmod +x /usr/local/bin/bondengine

FROM base AS test
COPY requirements-dev.lock /app/requirements-dev.lock
RUN pip install --no-cache-dir --only-binary=:all: --require-hashes -r /app/requirements-dev.lock
COPY tests /app/tests
COPY scripts /app/scripts
COPY README.md SUBMISSION.md AI_AUDIT_NOTES.md /app/
CMD ["pytest"]

FROM base AS runtime
RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid appuser --shell /bin/false --create-home appuser && \
    mkdir -p /app/out && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=2)"]

ENTRYPOINT ["bondengine"]
CMD ["run-sample"]
