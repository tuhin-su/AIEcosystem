CARGO ?= cargo
override RUN_USER := master
override RUN_UID := 1000
override RUN_GID := 1000
APP_HOME ?= $(CURDIR)
BIN_DIR ?= $(HOME)/.local/bin
USER_UNIT ?= $(HOME)/.config/systemd/user/aiecosystem.service
OPT_HOME ?= /opt/aiecosystem
OPT_AIECO := $(OPT_HOME)/target/release/aieco
SUDO ?= sudo
AIECO := $(APP_HOME)/target/release/aieco

.DEFAULT_GOAL := help
.PHONY: all help check build ocr-runtime onnx-runtime optional-runtimes clean-old install init-config install-service install-service-unit prod run stop start hardware-update status uninstall clean

all: build

help:
	@echo "AIEcosystem local brain service (runs as $(RUN_USER), UID:GID $(RUN_UID):$(RUN_GID)):"
	@echo "  make check            - Check the Rust service offline"
	@echo "  make build            - Build target/release/aieco"
	@echo "  make ocr-runtime      - Build the pinned llama.cpp patch for Unlimited OCR 2"
	@echo "  make onnx-runtime     - Prepare the pinned native ONNX Runtime library"
	@echo "  make install          - Install the brain, every model, and all model runtimes under $(OPT_HOME)"
	@echo "  make install-service  - Install and start the user-level MCP brain service"
	@echo "  make run              - Run the MCP brain service in the foreground"
	@echo "  make stop|start       - Stop or start the user service"
	@echo "  make status           - Show local model and MCP endpoint status"
	@echo "  make uninstall        - Remove the /opt app and user service; preserve project data"

check-user:
	@if [ "$$(id -u)" != "$(RUN_UID)" ] || [ "$$(id -g)" != "$(RUN_GID)" ] || [ "$$(id -un)" != "$(RUN_USER)" ]; then \
		echo "Refusing to run AIEcosystem build/tool commands as $$(id -u):$$(id -un). Required: $(RUN_UID):$(RUN_USER) (gid $(RUN_GID))." >&2; exit 1; \
	fi

check: check-user
	$(CARGO) check --offline

build: check-user
	$(CARGO) build --release --offline

ocr-runtime: check-user build
	$(AIECO) --home "$(APP_HOME)" build-ocr-runtime --output "$(APP_HOME)/runtimes/llama.cpp/llama-ocr2"

onnx-runtime: check-user build
	$(AIECO) --home "$(APP_HOME)" prepare-onnx-runtime

optional-runtimes: check-user build
	$(AIECO) --home "$(APP_HOME)" build-ocr-runtime --if-needed --output "$(APP_HOME)/runtimes/llama.cpp/llama-ocr2"
	$(AIECO) --home "$(APP_HOME)" prepare-onnx-runtime --if-needed

clean-old: check-user
	-systemctl --user disable --now aiecosystem.service 2>/dev/null || true
	@if [ -e "$(USER_UNIT)" ] || [ -L "$(USER_UNIT)" ]; then rm -f "$(USER_UNIT)"; fi
	-systemctl --user daemon-reload 2>/dev/null || true
	@if [ -e "$(BIN_DIR)/aieco" ] || [ -L "$(BIN_DIR)/aieco" ]; then rm -f "$(BIN_DIR)/aieco"; fi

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
	$(SUDO) chown -R "$(RUN_UID):$(RUN_GID)" "$(OPT_HOME)"
	"$(OPT_AIECO)" --home "$(OPT_HOME)" prepare-install --source "$(APP_HOME)" --install-home "$(OPT_HOME)"
	install -d -m 755 "$(BIN_DIR)"
	install -m 755 "$(OPT_AIECO)" "$(BIN_DIR)/aieco"
	@if [ -f "$(USER_UNIT)" ]; then \
		$(MAKE) --no-print-directory install-service-unit; \
		systemctl --user try-restart aiecosystem.service 2>/dev/null || true; \
	fi
	@echo "Installed the MCP brain, all configured models, and their model runtimes under $(OPT_HOME)."
	@echo "The user service runs as $(RUN_USER), UID:GID $(RUN_UID):$(RUN_GID)."

init-config: install
	"$(OPT_AIECO)" --home "$(OPT_HOME)" --config "$(OPT_HOME)/config/config.json" --hardware-update status

install-service-unit: check-user
	@test -x "$(OPT_AIECO)" || { echo "Installed binary missing; run make install first." >&2; exit 1; }
	"$(OPT_AIECO)" --home "$(OPT_HOME)" write-service-unit --install-home "$(OPT_HOME)" --unit-path "$(USER_UNIT)"
	systemctl --user daemon-reload

install-service: install install-service-unit
	systemctl --user enable --now aiecosystem.service
	@echo "Enabled the user MCP brain service for $(RUN_USER)."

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

uninstall: check-user
	-systemctl --user disable --now aiecosystem.service 2>/dev/null || true
	rm -f "$(USER_UNIT)" "$(BIN_DIR)/aieco"
	$(SUDO) rm -rf "$(OPT_HOME)"
	-systemctl --user daemon-reload 2>/dev/null || true
	@echo "Removed the /opt brain service. Project model and config data remain in the checkout."

clean: check-user
	$(CARGO) clean
