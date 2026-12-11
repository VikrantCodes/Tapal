PYTHON ?= python3
PIP    ?= $(PYTHON) -m pip

.PHONY: install test lint run demo scrape enrich ask brief insights reset doctor models relevance deploy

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

relevance:
	$(PYTHON) -m tapal.cli relevance --all

models:
	$(PYTHON) -m tapal.cli providers

doctor:
	$(PYTHON) -m tapal.cli doctor

reset:
	$(PYTHON) -m tapal.cli reset --yes
