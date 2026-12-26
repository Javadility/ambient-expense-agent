.PHONY: help install playground serve test

HOST ?= 127.0.0.1
PORT ?= 8000
AMBIENT_PORT ?= 8080
AGENTS_DIR ?= expense_agent

help:
	@echo "Targets:"
	@echo "  make install     Install project and dev dependencies with uv"
	@echo "  make playground  Launch the ADK 2.0 Web UI (default: http://$(HOST):$(PORT))"
	@echo "  make serve       Launch the ambient Pub/Sub FastAPI service (default: http://$(HOST):$(AMBIENT_PORT))"
	@echo "  make test        Run deterministic unit tests"

install:
	uv sync --dev

playground:
	uv run adk web $(AGENTS_DIR) --host $(HOST) --port $(PORT)

serve:
	uv run uvicorn expense_agent.fast_api_app:app --host $(HOST) --port $(AMBIENT_PORT)

test:
	uv run pytest tests/unit
