.PHONY: setup splits grid label-sweep plots reproduce test lint format

PYTHON ?= python

setup:
	$(PYTHON) -m pip install -r requirements.txt

splits:
	$(PYTHON) scripts/make_splits.py

grid:
	$(PYTHON) scripts/grid_search.py --skip_test

label-sweep:
	$(PYTHON) scripts/label_sweep.py --best_json results/grid/best_by_val.json

plots:
	$(PYTHON) scripts/plot_results.py

reproduce: splits grid label-sweep plots

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests

lint:
	PYTHONPATH=src ruff check src scripts tests

format:
	black src scripts tests
	ruff check --fix src scripts tests
