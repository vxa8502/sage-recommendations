.DEFAULT_GOAL := help

.PHONY: help fmt lint typecheck test ci ci-fresh serve

PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

help:
	@printf "Make targets:\n"
	@printf "  make serve     Run the API on port 8000\n"
	@printf "  make fmt       Format with ruff\n"
	@printf "  make lint      Lint and format-check with ruff\n"
	@printf "  make typecheck Run mypy on sage/\n"
	@printf "  make test      Run pytest\n"
	@printf "  make ci        lint + typecheck + test\n"
	@printf "  make ci-fresh  Recreate .venv, then run ci\n"

fmt:
	$(PYTHON) -m ruff format sage/ scripts/ tests/
	$(PYTHON) -m ruff check --fix sage/ scripts/ tests/

lint:
	$(PYTHON) -m ruff check sage/ scripts/ tests/
	$(PYTHON) -m ruff format --check sage/ scripts/ tests/

typecheck:
	$(PYTHON) -m mypy sage/ --ignore-missing-imports

test:
	$(PYTHON) -m pytest tests/ -q

ci: lint typecheck test

serve:
	$(PYTHON) -m sage.api.run --port 8000

ci-fresh:
	rm -rf .venv
	python3 -m venv .venv
	.venv/bin/python -m pip install -e ".[dev,pipeline,api,anthropic,openai]"
	$(MAKE) ci PYTHON=.venv/bin/python
