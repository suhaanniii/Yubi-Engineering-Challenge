PYTHON := python3

.PHONY: help install test run dashboard docker-build docker-run clean

help:
	@echo "Problem 3 — Adversarial Market-Making Agent"
	@echo "  make install      Install pinned dependencies"
	@echo "  make test         Run full pytest + Hypothesis invariant suite"
	@echo "  make run          Run tests + end-to-end simulation & multi-regime benchmarks"
	@echo "  make dashboard    Launch Streamlit interactive dashboard"
	@echo "  make docker-build Build Docker image (Python 3.11)"
	@echo "  make docker-run   Run end-to-end solution inside Docker"
	@echo "  make clean        Remove caches and generated output artifacts"

install:
	$(PYTHON) -m pip install --no-cache-dir -r requirements.txt

test:
	$(PYTHON) -m pytest -v

run:
	$(PYTHON) -m pytest -q
	$(PYTHON) -m src.main

dashboard:
	$(PYTHON) -m streamlit run dashboard.py

docker-build:
	docker build -t yubi-problem3-mm:latest .

docker-run:
	docker run --rm yubi-problem3-mm:latest

clean:
	rm -rf __pycache__ src/__pycache__ tests/__pycache__ .pytest_cache .hypothesis outputs
