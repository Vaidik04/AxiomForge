.PHONY: boot down lint typecheck test

boot:
	./scripts/boot.sh

down:
	docker compose -f infra/compose.yaml down

lint:
	ruff check .
	ruff format --check .
	lint-imports

typecheck:
	mypy packages/engine/src packages/eval/src apps/backend/src

test:
	pytest
