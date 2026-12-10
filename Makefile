.PHONY: install test lint run scrape enrich ask brief docker-up

install:
	pip install -e ".[dev]"
	pip install -r requirements.txt

test:
	pytest

run:
	streamlit run src/tapal/app.py

scrape:
	tapal scrape

enrich:
	tapal enrich

ask:
	tapal ask "$(q)"

brief:
	tapal brief --lang en

docker-up:
	docker compose up
