CARGO ?= cargo
RUN_USER ?= $(shell id -un)
override RUN_UID := 1000
override RUN_GID := 1000
APP_HOME ?= $(CURDIR)
BIN_DIR ?= $(HOME)/.local/bin
USER_UNIT ?= $(HOME)/.config/systemd/user/aiecosystem.service
OPT_HOME ?= /opt/aiecosystem
OPT_AIECO := $(OPT_HOME)/target/release/aieco
OPT_AIECO_BRAIN := $(OPT_HOME)/target/release/aieco-brain
OPT_AIECO_API := $(OPT_HOME)/target/release/aieco-api
OPT_AIECO_SETUP := $(OPT_HOME)/target/release/aieco-setup
SUDO ?= sudo
AIECO := $(APP_HOME)/target/release/aieco
AIECO_BRAIN := $(APP_HOME)/target/release/aieco-brain
AIECO_API := $(APP_HOME)/target/release/aieco-api
AIECO_SETUP := $(APP_HOME)/target/release/aieco-setup

.DEFAULT_GOAL := help
.PHONY: all help check build ocr-runtime onnx-runtime optional-runtimes clean-old install init-config install-service install-service-unit prod run stop start hardware-update status python-test python-install uninstall clean

all: build

help:
	@echo "AIEcosystem local brain service (runs as $(RUN_USER), UID:GID $(RUN_UID):$(RUN_GID)):"
	@echo "  make check            - Check the Rust service offline"
	@echo "  make build            - Build multi-binary release (aieco, aieco-brain, aieco-api, aieco-setup)"
	@echo "  make ocr-runtime      - Build the pinned llama.cpp patch for Unlimited OCR 2"
	@echo "  make onnx-runtime     - Prepare the pinned native ONNX Runtime library"
	@echo "  make install          - Install the brain, every model, and all model runtimes under $(OPT_HOME)"
	@echo "  make install-service  - Install and start the user-level API service"
	@echo "  make run              - Run the API service in the foreground"
	@echo "  make stop|start       - Stop or start the user service"
	@echo "  make status           - Show local model and API endpoint status"
	@echo "  make python-test      - Run Python SDK unit tests"
	@echo "  make python-install   - Register the aiecosystem Python package offline"
	@echo "  make uninstall        - Remove the /opt app and user service; preserve project data"

check-user:
	@if [ "$$(id -u)" != "$(RUN_UID)" ] || [ "$$(id -g)" != "$(RUN_GID)" ]; then \
		echo "Refusing to run AIEcosystem build/tool commands as $$(id -u):$$(id -g). Required UID:GID $(RUN_UID):$(RUN_GID)." >&2; exit 1; \
	fi

check: check-user
	$(CARGO) check --offline

build: check-user
	$(CARGO) build --release --offline --bins

ocr-runtime: check-user build
	$(AIECO_SETUP) --home "$(APP_HOME)" build-ocr-runtime --output "$(APP_HOME)/runtimes/llama.cpp/llama-ocr2"

onnx-runtime: check-user build
	$(AIECO_SETUP) --home "$(APP_HOME)" prepare-onnx-runtime

optional-runtimes: check-user build
	$(AIECO_SETUP) --home "$(APP_HOME)" build-ocr-runtime --if-needed --output "$(APP_HOME)/runtimes/llama.cpp/llama-ocr2"
	$(AIECO_SETUP) --home "$(APP_HOME)" prepare-onnx-runtime --if-needed

clean-old: check-user
	-systemctl --user disable --now aiecosystem.service 2>/dev/null || true
	@if [ -e "$(USER_UNIT)" ] || [ -L "$(USER_UNIT)" ]; then rm -f "$(USER_UNIT)"; fi
	-systemctl --user daemon-reload 2>/dev/null || true
	@rm -f "$(BIN_DIR)/aieco" "$(BIN_DIR)/aieco-brain" "$(BIN_DIR)/aieco-api" "$(BIN_DIR)/aieco-setup"

install: build optional-runtimes
	@command -v rsync >/dev/null || { echo "rsync is required to install the brain assets." >&2; exit 1; }
	$(SUDO) install -d -m 755 "$(OPT_HOME)"
	$(SUDO) rsync -a --delete \
		--exclude='/.git/' --exclude='/.codex/' --exclude='/.aws/' \
		--exclude='/target/' --exclude='/data/' --exclude='/models/' --exclude='/runtimes/' \
		--exclude='/skills/' --exclude='/plugins/' \
		--exclude='/config/users.json' --exclude='/config/hardware_profile.toml' \
		"$(APP_HOME)/" "$(OPT_HOME)/"
	$(SUDO) rm -rf "$(OPT_HOME)/skills" "$(OPT_HOME)/plugins"
	$(SUDO) install -d -m 755 "$(OPT_HOME)/models" "$(OPT_HOME)/runtimes"
	$(SUDO) install -d -m 755 "$(OPT_HOME)/target/release"
	$(SUDO) rsync -a --delete --delete-excluded "$(APP_HOME)/models/" "$(OPT_HOME)/models/"
	$(SUDO) rsync -a --delete --delete-excluded "$(APP_HOME)/runtimes/" "$(OPT_HOME)/runtimes/"
	$(SUDO) install -m 755 "$(AIECO)" "$(OPT_AIECO)"
	$(SUDO) install -m 755 "$(AIECO_BRAIN)" "$(OPT_AIECO_BRAIN)"
	$(SUDO) install -m 755 "$(AIECO_API)" "$(OPT_AIECO_API)"
	$(SUDO) install -m 755 "$(AIECO_SETUP)" "$(OPT_AIECO_SETUP)"
	$(SUDO) chown -R "$(RUN_UID):$(RUN_GID)" "$(OPT_HOME)"
	"$(OPT_AIECO_SETUP)" --home "$(OPT_HOME)" prepare-install --source "$(APP_HOME)" --install-home "$(OPT_HOME)"
	install -d -m 755 "$(BIN_DIR)"
	install -m 755 "$(OPT_AIECO)" "$(BIN_DIR)/aieco"
	install -m 755 "$(OPT_AIECO_BRAIN)" "$(BIN_DIR)/aieco-brain"
	install -m 755 "$(OPT_AIECO_API)" "$(BIN_DIR)/aieco-api"
	install -m 755 "$(OPT_AIECO_SETUP)" "$(BIN_DIR)/aieco-setup"
	$(MAKE) --no-print-directory PYTHON_PKG_DIR="$(OPT_HOME)/python" python-install
	@if [ -f "$(USER_UNIT)" ]; then \
		$(MAKE) --no-print-directory install-service-unit; \
		systemctl --user try-restart aiecosystem.service 2>/dev/null || true; \
	fi
	@echo "Installed the API engine, all configured models, and their model runtimes under $(OPT_HOME)."
	@echo "The user service runs as $(RUN_USER), UID:GID $(RUN_UID):$(RUN_GID)."

init-config: install
	"$(OPT_AIECO)" --home "$(OPT_HOME)" --config "$(OPT_HOME)/config/config.json" --hardware-update status

install-service-unit: check-user
	@test -x "$(OPT_AIECO_SETUP)" || { echo "Installed binaries missing; run make install first." >&2; exit 1; }
	"$(OPT_AIECO_SETUP)" --home "$(OPT_HOME)" write-service-unit --install-home "$(OPT_HOME)" --unit-path "$(USER_UNIT)"
	systemctl --user daemon-reload

install-service: install install-service-unit
	systemctl --user enable --now aiecosystem.service
	@echo "Enabled the user API service for $(RUN_USER)."

prod: install-service

run: build optional-runtimes
	"$(AIECO)" --home "$(APP_HOME)" serve

stop: check-user
	-systemctl --user stop aiecosystem.service 2>/dev/null || true

start: check-user
	systemctl --user start aiecosystem.service

hardware-update: build
	"$(AIECO)" --home "$(APP_HOME)" --hardware-update status

status: build
	"$(AIECO)" --home "$(APP_HOME)" status
	-systemctl --user --no-pager --full status aiecosystem.service

python-test:
	PYTHONPATH="$(APP_HOME)/python" python3 -m unittest discover -s "$(APP_HOME)/python/tests" -v

PYTHON_PKG_DIR ?= $(OPT_HOME)/python
python-install:
	@if [ "$(PYTHON_PKG_DIR)" = "$(OPT_HOME)/python" ]; then \
		$(SUDO) install -d -m 755 "$(OPT_HOME)/python"; \
		if command -v rsync >/dev/null 2>&1; then \
			$(SUDO) rsync -a --delete --exclude='__pycache__/' --exclude='*.pyc' "$(APP_HOME)/python/" "$(OPT_HOME)/python/"; \
		else \
			$(SUDO) cp -a "$(APP_HOME)/python/." "$(OPT_HOME)/python/"; \
		fi; \
	fi
	-pip3 uninstall -y aiecosystem >/dev/null 2>&1 || true
	@USER_SITE="$$(python3 -m site --user-site)"; \
	install -d -m 755 "$$USER_SITE"; \
	if command -v pip3 >/dev/null 2>&1 && pip3 install --no-build-isolation --no-deps --user -e "$(PYTHON_PKG_DIR)" >/dev/null 2>&1; then \
		echo "Registered aiecosystem Python package via pip (--user -e $(PYTHON_PKG_DIR))."; \
	else \
		printf '%s\n' "$(PYTHON_PKG_DIR)" > "$$USER_SITE/aiecosystem.pth"; \
		echo "Registered aiecosystem Python package via $$USER_SITE/aiecosystem.pth -> $(PYTHON_PKG_DIR)."; \
	fi

uninstall: check-user
	-systemctl --user disable --now aiecosystem.service 2>/dev/null || true
	rm -f "$(USER_UNIT)" "$(BIN_DIR)/aieco" "$(BIN_DIR)/aieco-brain" "$(BIN_DIR)/aieco-api" "$(BIN_DIR)/aieco-setup"
	@USER_SITE="$$(python3 -m site --user-site 2>/dev/null || true)"; \
	if [ -n "$$USER_SITE" ]; then rm -f "$$USER_SITE/aiecosystem.pth"; fi
	-pip3 uninstall -y aiecosystem >/dev/null 2>&1 || true
	$(SUDO) rm -rf "$(OPT_HOME)"
	-systemctl --user daemon-reload 2>/dev/null || true
	@echo "Removed the /opt brain service. Project model and config data remain in the checkout."

clean: check-user
	$(CARGO) clean
