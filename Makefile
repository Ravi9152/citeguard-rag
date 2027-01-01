.PHONY: up down test eval lint build-ui

up:
	docker compose up --build

down:
	docker compose down

test:
	cd backend && .venv/bin/pytest -v

eval:
	cd backend && .venv/bin/python ../eval/run_eval.py

eval-ragas:
	cd backend && .venv/bin/python ../eval/run_eval.py --use-ragas

build-ui:
	cd frontend && npm run build

lint:
	cd frontend && npm run lint
