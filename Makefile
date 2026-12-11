PYTHON ?= python3
PIP    ?= $(PYTHON) -m pip

.PHONY: install test lint run demo scrape enrich ask brief insights progress reset doctor models deploy

install:
	$(PIP) install -e ".[dev]"
	$(PIP) install -r requirements.txt

test:
	$(PYTHON) -m pytest -q

run:
	$(PYTHON) -m streamlit run src/tapal/app.py

demo:
	$(PYTHON) -m tapal.cli demo

scrape:
	$(PYTHON) -m tapal.cli scrape

enrich:
	$(PYTHON) -m tapal.cli enrich

ask:
	$(PYTHON) -m tapal.cli ask "$(q)"

brief:
	$(PYTHON) -m tapal.cli brief --lang en

insights:
	$(PYTHON) -m tapal.cli insights

progress:
	$(PYTHON) -m tapal.cli progress

models:
	$(PYTHON) -m tapal.cli providers

doctor:
	$(PYTHON) -m tapal.cli doctor

reset:
	$(PYTHON) -m tapal.cli reset --yes
