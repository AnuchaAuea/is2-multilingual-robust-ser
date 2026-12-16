PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff

.PHONY: setup-dev setup-hf test lint trackio-ui clean

setup-dev:
	$(PIP) install -e ".[dev]"

setup-hf:
	$(PIP) install -e ".[ml,hf]"

test:
	$(PYTEST) -v

lint:
	$(RUFF) check src scripts tests

trackio-ui:
	.venv/bin/trackio show

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info src/*.egg-info
