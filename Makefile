IMAGE ?= yubi-bond
PYTHON ?= .venv/Scripts/python.exe
ifeq ($(wildcard $(PYTHON)),)
PYTHON := python3
endif

.PHONY: run ui test test-fast bench bench-full lint lock check-submission freeze clean

run:
	docker build -t $(IMAGE) .
	mkdir -p out
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE) run-sample

ui:
	$(PYTHON) -m bondengine serve --port 8000

test:
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m mypy src/bondengine/calendars src/bondengine/daycount src/bondengine/schedule src/bondengine/pricing src/bondengine/market src/bondengine/demand
	$(PYTHON) -m pytest -m "not slow" --cov=bondengine.calendars --cov=bondengine.daycount --cov=bondengine.schedule --cov=bondengine.pricing --cov=bondengine.demand --cov=bondengine.market --cov-fail-under=90 --cov-report=term-missing

test-fast:
	$(PYTHON) -m pytest -m "not slow"

bench:
	$(PYTHON) -m bondengine bench --quick --out out/bench

bench-full:
	$(PYTHON) -m bondengine bench --full --out out/bench

lint:
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m mypy src/bondengine/calendars src/bondengine/daycount src/bondengine/schedule src/bondengine/pricing src/bondengine/demand

lock:
	uv pip compile --universal --python-version 3.12 --generate-hashes pyproject.toml -o requirements.lock
	uv pip compile --universal --python-version 3.12 --extra dev --generate-hashes pyproject.toml -o requirements-dev.lock

check-submission:
	$(PYTHON) scripts/check_submission.py

freeze:
	bash scripts/freeze.sh

clean:
	rm -rf out .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
