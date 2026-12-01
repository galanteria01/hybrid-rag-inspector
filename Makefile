# Hybrid GraphRAG Engine — Makefile
# Usage: `make help` for targets.

SHELL := bash
.DEFAULT_GOAL := help

# ---------- config ----------
DC        := docker compose
BACKEND   := backend
FRONTEND  := frontend
PY        ?= python3
NPX       ?= npm
ENV_FILE  ?= .env

# ---------- help ----------
.PHONY: help
help: ## Show this help (default)
	@grep -E '^[a-zA-Z0-9_.-]+:.*?## ' $(MAKEFILE_LIST) \
	| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-20s\033[0m %s\n",$$1,$$2}'

# ---------- setup ----------
.PHONY: setup setup-env install install-backend install-frontend
setup: setup-env install ## One-shot local setup: copy env + install deps
	@echo "Run 'make dev' to start both services, or 'make docker-up' for compose."

setup-env: ## Copy .env.example to .env if missing (root + backend)
	@test -f .env || (cp .env.example .env && echo "Created .env — fill OPENAI_API_KEY.")
	@test -f backend/.env || (cp backend/.env.example backend/.env 2>/dev/null || cp .env.example backend/.env; echo "Created backend/.env")

install: install-backend install-frontend ## Install backend + frontend dependencies

install-backend: ## pip install backend (editable) + test extras
	cd $(BACKEND) && $(PY) -m pip install -e ".[test]"

install-frontend: ## npm install frontend
	cd $(FRONTEND) && npm install

# ---------- dev ----------
.PHONY: dev dev-backend dev-frontend
dev: ## Run backend + frontend concurrently (requires GNU parallel or two terminals note)
	@echo "Starting backend on :8000 and frontend on :4200 ..."
	@$(MAKE) -j2 dev-backend dev-frontend

dev-backend: ## Run FastAPI with reload (reads $(ENV_FILE) via python-dotenv/pydantic-settings)
	cd $(BACKEND) && QDRANT_URL=$${QDRANT_URL:-memory} $(PY) -m uvicorn app.main:app --reload --port 8000

dev-frontend: ## Run Vite dev server with /api → :8000 proxy
	cd $(FRONTEND) && npm run dev

# ---------- docker ----------
.PHONY: docker-build docker-up docker-down docker-logs docker-ps
docker-build: ## Build all compose images
	$(DC) build

docker-up: ## Start compose stack (qdrant + backend + frontend)
	$(DC) up -d --build
	@echo "Backend:  http://localhost:8000/health"
	@echo "Frontend: http://localhost:4200"

docker-down: ## Stop compose stack and remove orphans
	$(DC) down --remove-orphans

docker-logs: ## Tail compose logs
	$(DC) logs -f --tail=100

docker-ps: ## List compose services
	$(DC) ps

# ---------- quality ----------
.PHONY: test test-backend lint lint-backend lint-frontend build build-frontend format
test: test-backend ## Run all tests

test-backend: ## pytest (uses QDRANT_URL=memory; set SKIP_SPARSE=1 to skip BM25 download)
	cd $(BACKEND) && QDRANT_URL=memory SKIP_SPARSE=1 $(PY) -m pytest -q

lint: lint-backend lint-frontend ## Lint backend + frontend

lint-backend: ## ruff check backend if installed, else skip
	@which ruff >/dev/null 2>&1 && ruff check $(BACKEND)/app || echo "ruff not installed — skipping backend lint"

lint-frontend: ## eslint frontend
	cd $(FRONTEND) && npm run lint

build: build-frontend ## Build frontend for production

build-frontend: ## tsc + vite build
	cd $(FRONTEND) && npm run build

format: ## Format backend (ruff) + frontend (prettier if present)
	@which ruff >/dev/null 2>&1 && ruff format $(BACKEND)/app || true
	@which prettier >/dev/null 2>&1 && prettier --write "$(FRONTEND)/src/**/*.{ts,tsx,css}" || true

# ---------- evals ----------
.PHONY: eval eval-ablation
eval: eval-ablation ## Run eval harness (alias)

eval-ablation: ## Run 4-config ablation study; writes backend/evals/results.json + .md
	cd $(BACKEND) && QDRANT_URL=memory SKIP_SPARSE=1 $(PY) evals/run_ablation.py \
		--dataset evals/golden_dataset.json --out evals/results.json
	@cat $(BACKEND)/evals/results.md 2>/dev/null || cat $(BACKEND)/evals/results.json | head -n 60

# ---------- health / smoke ----------
.PHONY: health ingest-smoke query-smoke smoke
health: ## curl /health (expects backend running on :8000)
	curl -s http://localhost:8000/health | python3 -m json.tool

ingest-smoke: ## POST a tiny text file to /ingest (expects backend on :8000)
	echo "Quantum entanglement links particles across space." | \
	curl -s -F "files=@-;filename=smoke.txt" http://localhost:8000/ingest | python3 -m json.tool

query-smoke: ## POST a query to /query non-streaming (expects ingested data)
	curl -s -X POST http://localhost:8000/query \
		-H 'Content-Type: application/json' \
		-d '{"query":"What links particles?","top_k":3,"stream":false}' | python3 -m json.tool | head -n 80

smoke: health ingest-smoke query-smoke ## Run health → ingest → query smoke sequence

# ---------- clean ----------
.PHONY: clean clean-backend clean-frontend clean-data
clean: clean-backend clean-frontend ## Remove caches and build outputs

clean-backend: ## Remove backend caches
	rm -rf $(BACKEND)/.pytest_cache $(BACKEND)/__pycache__ $(BACKEND)/app/__pycache__ .pytest_cache
	find $(BACKEND) -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

clean-frontend: ## Remove frontend build outputs
	rm -rf $(FRONTEND)/dist $(FRONTEND)/node_modules/.vite

clean-data: ## Remove persisted Qdrant storage and graph (irreversible)
	rm -rf $(BACKEND)/data/qdrant_storage data/qdrant_storage
	rm -f $(BACKEND)/data/graph.json data/graph.json
