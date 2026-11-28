PYTHON ?= python3

.PHONY: verify figures all prepare train-breakpfn train-qpican

all: verify figures

verify:
	$(PYTHON) -B scripts/verify_paper_results.py

figures:
	$(PYTHON) -B scripts/build_figures.py

prepare:
	$(PYTHON) -B scripts/prepare_benchmark_data.py --raw-dir ./data/raw --cache-dir ./data/cache

train-breakpfn:
	$(PYTHON) -B scripts/train_eval_breakpfn.py

train-qpican:
	$(PYTHON) -B scripts/train_eval_qpican.py
