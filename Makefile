.PHONY: install test lint prepare loop report status rollback repro

install:
	uv sync

test:
	uv run pytest --cov=retrain_loop --cov-report=term-missing

lint:
	uv run ruff check src tests && uv run ruff format --check src tests

prepare:
	uv run retrain-loop prepare

loop:
	uv run retrain-loop run

report:
	uv run retrain-loop report

status:
	uv run retrain-loop status

rollback:
	uv run retrain-loop rollback

repro:
	uv run dvc repro

mlflow-ui:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
