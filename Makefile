.PHONY: dev-backend dev-frontend test lint build check

VENV_PYTHON := $(CURDIR)/backend/.venv/bin/python
PYTHON := $(if $(wildcard $(VENV_PYTHON)),$(VENV_PYTHON),python3)

dev-backend:
	cd backend && $(PYTHON) -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

dev-frontend:
	cd frontend && npm run dev

test:
	$(PYTHON) -m unittest discover -s backend/tests -v

lint:
	cd frontend && npm run lint

build:
	cd frontend && npm run build

check: test lint build
