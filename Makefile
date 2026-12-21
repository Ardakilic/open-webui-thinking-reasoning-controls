PYTHON ?= python3

.PHONY: install test smoke check

install:
	$(PYTHON) -m pip install --quiet "pydantic>=2,<3"

test:
	$(PYTHON) -m unittest -v

smoke:
	$(PYTHON) owui_reasoning_controls.py

check: smoke test
