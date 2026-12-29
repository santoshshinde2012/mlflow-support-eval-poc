PYTHON ?= .venv/bin/python
export MLFLOW_DISABLE_AGENT_HINT = 1
export MLFLOW_GENAI_EVAL_MAX_WORKERS ?= 2

.PHONY: setup run benchmark ui test lint format check all clean

setup:
	uv venv .venv
	uv pip install --python .venv/bin/python -e . --group dev

run:
	$(PYTHON) -m support_eval --work-dir . --output-dir output

benchmark:
	$(PYTHON) scripts/run_all.py --work-dir . --output-dir output

all:
	$(PYTHON) scripts/run_all.py --work-dir . --output-dir output

ui:
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

test:
	$(PYTHON) -m pytest -q

lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

format:
	.venv/bin/ruff format .
	.venv/bin/ruff check --fix .

check: lint test

clean:
	rm -rf output mlruns mlflow.db mlflow.db-* .pytest_cache .ruff_cache
