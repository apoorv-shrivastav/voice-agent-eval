PY ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: setup models quick demo claude test report clean

setup:            ## create a virtualenv and install the package
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -q --upgrade pip
	$(BIN)/pip install -q -e ".[dev]"

models:           ## download the open speech models the demo needs (~900 MB)
	$(BIN)/vae models --config configs/demo.yaml --download

quick:            ## ~1 minute smoke test
	$(BIN)/vae run --config configs/quick.yaml --out runs/quick

demo:             ## full offline demo, no API key (~15 min on a laptop CPU)
	$(BIN)/vae run --config configs/demo.yaml --out runs/demo

claude:           ## compare Claude agents + LLM judge (needs ANTHROPIC_API_KEY)
	$(BIN)/vae run --config configs/claude.yaml --out runs/claude

test:
	$(BIN)/pytest -q

clean:
	rm -rf runs/quick runs/demo runs/claude runs/smoke
