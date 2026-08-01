.PHONY: help build-dump extract-methods embed-dump load up down test lint demo

help:
	@echo "build-dump      Collect papers and citation edges from arXiv + Semantic Scholar (no LLM key)"
	@echo "extract-methods Extract method entities from abstracts (needs an LLM key, cached)"
	@echo "embed-dump      Build embeddings.f32.npy (needs an LLM key, repeatable per provider)"
	@echo "load            Load data/graph/* into a running Neo4j"
	@echo "up / down       Start / stop the whole stack"
	@echo "test / lint     Run the test suite / ruff"

build-dump:
	python scripts/build_dump.py

extract-methods:
	python scripts/extract_methods.py

embed-dump:
	python scripts/embed_dump.py

# Regenerate vectors with a different provider without re-crawling arXiv and S2.
reingest: embed-dump load

load:
	python scripts/load_dump.py

up:
	docker compose up -d

down:
	docker compose down

test:
	pytest

lint:
	ruff check .
