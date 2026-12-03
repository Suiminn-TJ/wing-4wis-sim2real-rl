PYTHON ?= .venv/bin/python
V2_RUN_ROOT ?= $(HOME)/wing_mujoco_runs/v2-fast-minimal-verified
export V2_RUN_ROOT
V2_LIBS = $(V2_RUN_ROOT)/test-libs
export PYTHONPATH := $(V2_LIBS):$(CURDIR)
export PYTHONDONTWRITEBYTECODE := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1

.PHONY: regression invariants golden smoke-four smoke-b2 acceptance test-deps
test-deps:
	$(PYTHON) -m pip install --target "$(V2_LIBS)" -r tests/requirements-v2.txt

invariants:
	$(PYTHON) -m pytest -p no:cacheprovider -q tests/test_invariants.py

golden:
	$(PYTHON) -m pytest -p no:cacheprovider -q tests/test_golden_regression.py

regression:
	$(PYTHON) -m bench.v2_regression

smoke-four:
	$(PYTHON) -m pytest -p no:cacheprovider -q tests/test_four_conditions.py::test_four_condition_full_route

smoke-b2:
	$(PYTHON) -m pytest -p no:cacheprovider -q tests/test_four_conditions.py::test_b2_four_condition_full_route

acceptance:
	$(PYTHON) -m bench.v2_acceptance $(if $(RUN),"$(RUN)")
