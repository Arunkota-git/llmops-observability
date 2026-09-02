.PHONY: install lint fmt test run docker clean

install:          ## install with dev extras
	pip install -e ".[dev]"

lint:             ## ruff lint + format check
	ruff check src tests
	ruff format --check src tests

fmt:              ## autoformat
	ruff format src tests
	ruff check --fix src tests

test:             ## run the test suite
	pytest --cov=llmops --cov-report=term-missing

run:              ## run locally
	uvicorn llmops.api:app --reload --app-dir src

docker:           ## build the image
	docker build -t llmops-observability:local .

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
