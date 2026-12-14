# ReelShift - Milestones 0 to 5. `make help` lists exactly what is implemented.
SHELL := /bin/bash
.DEFAULT_GOAL := help
export UV_LINK_MODE := copy

DATA ?= fixture
ARCHIVE ?= local/raw/ml-1m.zip
PY := .venv/bin/python
ML1M_URL := https://files.grouplens.org/datasets/movielens/ml-1m.zip

ifeq ($(DATA),ml-1m)
ARCHIVE_ARG := --archive "$(ARCHIVE)"
endif

.PHONY: help setup test lint check fixture prepare baselines train retrieve-eval ranker validate release rollback verify-release pipeline serve web-setup web e2e demo benchmark freeze final-test report screenshot clean-copy trace handcheck download-ml1m clean

help: ## Show implemented targets
	@echo "ReelShift (Milestones 0-5 implemented)"
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-14s %s\n", $$1, $$2}'
	@echo "Variables: DATA=fixture|ml-1m (default fixture), ARCHIVE=path/to/ml-1m.zip"

setup: ## Create .venv from the committed uv.lock (Python 3.12, CPU only)
	uv sync --locked

test: ## Run the offline test suite (fixture only, no network, no MovieLens)
	$(PY) -m pytest

lint: ## Ruff lint
	$(PY) -m ruff check src tests

check: lint test ## Lint + tests

fixture: ## Regenerate fixtures/demo deterministically (seed 42)
	$(PY) -m reelshift fixture

prepare: ## Ingest, validate, profile and split: make prepare DATA=fixture|ml-1m [ARCHIVE=...]
	$(PY) -m reelshift prepare --data $(DATA) $(ARCHIVE_ARG)

baselines: ## Fit baselines on A and write the window-C report to reports/$(DATA)/
	$(PY) -m reelshift baselines --data $(DATA)

train: ## Train two-tower variants on window A and export bundles to local/$(DATA)/models/
	$(PY) -m reelshift train --data $(DATA)

retrieve-eval: ## Evaluate towers + fused retrieval vs baselines on window C (reports/$(DATA)/)
	$(PY) -m reelshift retrieve-eval --data $(DATA)

ranker: ## Fit XGBoost rankers on window B over the tower's candidates (needs make train)
	$(PY) -m reelshift ranker --data $(DATA)

validate: ## Ranker vs references, ablations, taste-shift slice on window C (reports/$(DATA)/)
	$(PY) -m reelshift validate --data $(DATA)

handcheck: ## Print the worked metric example from the build prompt
	$(PY) -m reelshift handcheck

release: ## Snapshot tower + chosen ranker into a verified release and promote it to CURRENT
	$(PY) -m reelshift release --data $(DATA)

rollback: ## Point CURRENT back at the previous verified release
	$(PY) -m reelshift rollback --data $(DATA)

verify-release: ## Check every file and component of the CURRENT release (exit 2 if degraded)
	$(PY) -m reelshift verify-release --data $(DATA)

pipeline: ## Fixture only: prepare + train + ranker + release in one go (about 30 s on CPU)
	@test "$(DATA)" = fixture || { echo "pipeline is fixture-only; run the ml-1m steps explicitly"; exit 2; }
	$(PY) -m reelshift prepare --data fixture
	$(PY) -m reelshift train --data fixture
	$(PY) -m reelshift ranker --data fixture
	$(PY) -m reelshift release --data fixture

_ensure-release:
	@test -f local/$(DATA)/releases/CURRENT || { \
	  if [ "$(DATA)" = fixture ]; then $(MAKE) --no-print-directory pipeline; \
	  else echo "no release for $(DATA): run train, ranker and release first"; exit 2; fi; }

serve: _ensure-release ## Run the API + built web UI on http://127.0.0.1:8765 (PORT=... to change)
	$(PY) -m reelshift serve --data $(DATA)

web-setup: ## Install the web UI's npm dependencies from package-lock.json
	cd web && npm ci --no-audit --no-fund

web: ## Type-check and build the React UI into web/dist (served by `make serve`)
	cd web && npm run build

e2e: _ensure-release web ## Playwright end-to-end tests (fixture, real server, desktop + mobile)
	cd web && npx playwright test --project=desktop --project=mobile

demo: _ensure-release ## Scripted 60-90 s product demo against the API; verifies every state change
	$(PY) -m reelshift demo --data $(DATA)

benchmark: _ensure-release ## HTTP load test: 50 warm-up, 500 requests at concurrency 1 and 4
	$(PY) -m reelshift benchmark --data $(DATA)

freeze: ## Lock the C-selected pipeline, comparators and planned comparisons (does not read D)
	$(PY) -m reelshift freeze --data $(DATA) $(if $(filter 1,$(FORCE)),--force,)

final-test: ## Evaluate the frozen pipeline on the locked window D ONCE: needs CONFIRM=1
	@test "$(CONFIRM)" = 1 || { echo "refusing: the locked test runs once and needs CONFIRM=1"; exit 2; }
	$(PY) -m reelshift final-test --data $(DATA) --confirm $(if $(FORCE_RERUN),--force-rerun "$(FORCE_RERUN)",)

report: ## reports/metrics.json + evaluation.md (ml-1m if present; validation-only until D is opened)
	$(PY) -m reelshift report $(if $(filter command line,$(origin DATA)),--data $(DATA),)

screenshot: _ensure-release web ## Regenerate the README product screenshot (fixture, Playwright)
	cd web && npx playwright test --project=screenshot

clean-copy: ## Copy the repo without local data and run setup, check, demo and e2e from scratch
	bash scripts/clean_copy_check.sh

trace: ## Milestone 1 baseline trace for fictional profiles (CLI, no server)
	$(PY) -m reelshift trace

download-ml1m: ## Explicit opt-in: download the official ml-1m.zip (+ .md5) into local/raw/
	@mkdir -p local/raw
	@echo "Downloading MovieLens 1M from GroupLens. Read the terms first:"
	@echo "  https://files.grouplens.org/datasets/movielens/ml-1m-README.txt"
	curl -fL --retry 2 -o local/raw/ml-1m.zip $(ML1M_URL)
	curl -fL --retry 2 -o local/raw/ml-1m.zip.md5 $(ML1M_URL).md5 || echo "(no publisher md5 available)"

clean: ## Remove caches and web build output (keeps local/ data and reports)
	rm -rf .pytest_cache .ruff_cache web/dist web/test-results
	find src tests -name __pycache__ -type d -prune -exec rm -rf {} +
