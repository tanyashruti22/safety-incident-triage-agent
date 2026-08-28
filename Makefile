.PHONY: setup test eval eval-report eval-regression lint typecheck fmt run api docker-up docker-down migrate ingest fixtures

VENV := .venv
PY := $(VENV)/bin/python
ifeq ($(OS),Windows_NT)
	PY := $(VENV)/Scripts/python.exe
endif

setup:
	python -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"
	$(PY) -m alembic upgrade head
	$(PY) scripts/ingest_sops.py
	$(PY) scripts/generate_fixture_clips.py
	cp -n .env.example .env || true

migrate:
	$(PY) -m alembic upgrade head

ingest:
	$(PY) scripts/ingest_sops.py

fixtures:
	$(PY) scripts/generate_fixture_clips.py

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src evals scripts tests

fmt:
	$(PY) -m ruff format src evals scripts tests

typecheck:
	$(PY) -m mypy src evals

eval:
	$(PY) -m evals.runner --agent-version v2

eval-report:
	$(PY) -m evals.runner --agent-version v2
	@echo "Report written under evals/reports/ -- see docs/evaluation.md for the published table."

eval-regression:
	$(PY) -m evals.regression --baseline evals/baselines/v2.json --current $$(ls -t evals/reports/v2_*.json | head -1)

run:
	$(PY) -m safety_agent.cli.main run --incident fixtures/incidents/incident_001.json

api:
	$(PY) -m uvicorn safety_agent.api.app:app --reload --port 8000

docker-up:
	docker compose up --build

docker-down:
	docker compose down -v
