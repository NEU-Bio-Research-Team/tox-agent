# Developer entry point for the whole repository. Operators use bin/toxagent;
# this file is for changing the code. Each target delegates to the service's
# own tooling, so CI and a workstation run the same commands.
#
#   make lint            ruff (blocking rules) + frontend ESLint
#   make lint-report     wider ruff rule set, report only
#   make typecheck       mypy (report only) + frontend tsc
#   make test            every suite; narrow with SERVICE=control|predictor|ocr|frontend|devops
#   make check           docs links, stray workspace roots, handoff surface
#   make lock            re-resolve each service's requirements.lock (needs uv)
#   make openapi         regenerate openapi.json and the frontend's API types
#
# Python tools come from the active environment (`pip install -e
# 'backend/control[dev]'` provides ruff and mypy). Override with RUFF=… MYPY=…

PYTHON ?= python3
RUFF ?= ruff
MYPY ?= mypy
NPM ?= npm
SERVICE ?= all

PY_DIRS := backend devops

.PHONY: lint lint-report fmt typecheck test check lock openapi \
        test-control test-predictor test-ocr test-frontend test-devops

lint:
	$(RUFF) check $(PY_DIRS)
	cd frontend && $(NPM) run lint

## Import order, pyupgrade and formatting drift — what `lint` will block on next.
lint-report:
	-$(RUFF) check $(PY_DIRS) --extend-select I,UP --statistics
	-$(RUFF) format --check $(PY_DIRS) --quiet

## Format only the files you name: FILES="path/a.py path/b.py". Formatting the
## whole tree at once would bury structural moves in the diff.
fmt:
	@test -n "$(FILES)" || { echo 'usage: make fmt FILES="path/a.py ..."'; exit 2; }
	$(RUFF) format $(FILES)
	$(RUFF) check --fix $(FILES)

typecheck:
	-cd backend/control && $(MYPY) src/toxagent
	-cd backend/predictor && $(MYPY) src/toxpred
	cd frontend && $(NPM) run typecheck

ifeq ($(SERVICE),all)
test: test-control test-predictor test-ocr test-frontend test-devops
else
test: test-$(SERVICE)
endif

test-control:
	$(MAKE) -C backend/control test

test-predictor:
	cd backend/predictor && $(PYTHON) -m pytest -q

test-ocr:
	cd backend/ocr && $(PYTHON) -m pytest -q

test-frontend:
	cd frontend && $(NPM) run typecheck && $(NPM) test

test-devops:
	$(PYTHON) -m pytest -q devops/tests

check:
	$(PYTHON) devops/checks/check_docs.py
	$(PYTHON) devops/checks/check_workspace.py
	$(PYTHON) devops/release/handoff.py --check

## Each service's pyproject.toml declares; requirements.lock pins, and the
## image installs from it. uv keeps existing pins unless UPGRADE=--upgrade.
## torch is installed by each Dockerfile from the PyTorch index for its
## TORCH_VARIANT, so it is resolved against the CPU index and left out of the
## lock; toxocr's torchvision stays the PyPI build its image has always used.
## control and predictor resolve for the Python their images run (3.12, decision H8); the
## OCR image stays on 3.10 until MolScribe's own old pins (timm 0.4.12, albumentations 1.1.0, numpy<2) are
## checked on 3.12; torch itself (2.13.0) no longer holds it there.
LOCK_FLAGS = --python-platform x86_64-manylinux_2_28 \
	--quiet --no-annotate --custom-compile-command "make lock" $(UPGRADE)
LOCK_PY = --python-version 3.12
LOCK_PY_OCR = --python-version 3.10
TORCH_CPU = --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match

lock:
	cd backend/control && uv pip compile pyproject.toml --extra postgres $(LOCK_PY) $(LOCK_FLAGS) -o requirements.lock
	cd backend/predictor && uv pip compile pyproject.toml --extra smilesgnn $(LOCK_PY) $(LOCK_FLAGS) $(TORCH_CPU) \
		--no-emit-package torch -o requirements.lock
	cd backend/ocr && uv pip compile pyproject.toml $(LOCK_PY_OCR) $(LOCK_FLAGS) $(TORCH_CPU) \
		--override overrides.txt --no-emit-package torch -o requirements.lock \
		&& sed -i 's/^torchvision==\(.*\)+cpu$$/torchvision==\1/' requirements.lock

## The control plane's response models (api/responses/) -> openapi.json ->
## the frontend's generated types. CI fails when either file is stale.
openapi:
	$(PYTHON) backend/control/scripts/export_openapi.py
	cd frontend && $(NPM) run openapi:types
