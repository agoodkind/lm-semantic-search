# BEGIN go-makefile managed header
# `make help` is the canonical source of truth for every target this repo
# supports. Run it before adding anything new. Lint, build, test, deadcode,
# release, baseline, and service-install all live in the central go-makefile
# pipeline fetched at parse time. Do NOT add project-local lint, deadcode,
# audit, fmt, vet, or staticcheck targets here. They duplicate the central
# pipeline and let agents bypass strict rules.
#
# Getting started:
#   make help                        List every target and baseline command
#   make build                       Run vet, full lint checks, and compile
#   make test                        Run tests
#   make fmt                         Apply shared formatting
#   make help-examples RULE=<rule>   Show examples for a failing lint rule
#
# Pitfalls to avoid:
#   - Do not override build, test, fmt, vet, lint, or check in this Makefile.
#   - Do not call go build or golangci-lint directly; run make build instead.
#   - Do not add a local .golangci.yml or commit a go.work file.
#   - Set BINARY, CMD, LIBRARY, and GO_MK_MODULES before include bootstrap.mk.
#   - Set static module flags in *_FLAGS; pass caller or CI flags in *_RUN_FLAGS.
#   - In multi-module repos, include ../bootstrap.mk from child Makefiles and
#     run make -C <module> build and make -C <module> test for each module.
# END go-makefile managed header

# Identity. This repo has no own version package; it cross-stamps gklog/version.
BINARY := lm-semantic-search-daemon
CMD    := ./cmd/lm-semantic-search-daemon
GKLOG_VPKG := goodkind.io/gklog/version
CLI_BINARY := lm-semantic-search
CLI_CMD := ./cmd/$(CLI_BINARY)
MCP_BINARY := lm-semantic-search-mcp
MCP_CMD := ./cmd/$(MCP_BINARY)

INSTALL_DIR ?= $(or $(XDG_BIN_HOME),$(HOME)/.local/bin)
override INSTALL_TARGETS := install deploy

# Check the destination before bootstrap downloads build tools.
ifneq ($(filter $(INSTALL_TARGETS),$(MAKECMDGOALS)),)
    override install_check := $(shell bash ./install.sh --check-development \
        "$(INSTALL_DIR)" \
        "$(origin SWITCH_TO_DEVELOPMENT)" \
        '$(subst ','"'"',$(value SWITCH_TO_DEVELOPMENT))')

    ifneq ($(install_check),allowed)
        $(error Installation refused)
    endif
endif

# make install builds and installs the daemon plus both client binaries.
INSTALL_BINS := $(BINARY):$(CMD) $(CLI_BINARY):$(CLI_CMD) $(MCP_BINARY):$(MCP_CMD)
RELEASE_BINS := $(INSTALL_BINS)
# The go-makefile compile matrix sets RELEASE_PLATFORMS per job to that job's
# single target, so use ?= to defer to that environment value. A plain := would
# override it and make every job rebuild all listed platforms with one
# toolchain, so the Linux job would cross-build darwin with gcc and fail on the
# Darwin-only -arch flag. This default drives local make release.
# CI and release use the same platform list.
RELEASE_PLATFORMS ?= darwin/arm64 linux/amd64 linux/arm64
# Only release builds may start the automatic update scheduler.
# The shared workflow invokes release-compile directly.
release-compile release: export GOFLAGS := $(strip $(GOFLAGS) -tags=lmsrelease)

# go-makefile resolves codesign and quill through PATH. These generated command
# adapters add the daemon entitlement without applying it to either client.
# The release package job runs quill on Linux, so this path must not depend on
# the build host operating system.
SIGNING_WRAPPER_DIR := $(CURDIR)/.gomk/signing-bin
export PATH := $(SIGNING_WRAPPER_DIR):$(PATH)

# Pipeline modules. Add go-service.mk if this binary ships as a daemon and
# set LAUNCHD_LABEL, SYSTEMD_UNIT, LOG_PATH before -include $(GO_MK).
GO_MK_MODULES := go-build.mk go-release.mk go-service.mk
export GO_MK_PLATFORM_STUB_OPTIONAL := \
	goodkind.io/lm-semantic-search/internal/platformactivity \
	goodkind.io/lm-semantic-search/internal/networkcost/platform
BUILD_CHECKS := true
STATICCHECK_EXTRA_FLAGS = $(STATICCHECK_EXTRA_CORE_FLAGS) $(STATICCHECK_EXTRA_STRICT_FLAGS)
# Cold Linux runners need more than the generated three-minute default.
GOLANGCI_LINT_RUN_FLAGS = $(GOLANGCI_LINT_FLAGS) --allow-parallel-runners --timeout=10m \
	$(if $(filter-out 0 auto,$(strip $(LINT_CONCURRENCY))),--concurrency=$(LINT_CONCURRENCY))
# go.mk owns the rest of the cgo contract: the per-target GO_MK_CGO_PREFIX with
# its host fallback, the PKG_CONFIG_PATH export, the go-mk-cgo-deps prerequisite
# on every compile-bearing target, and the GO_MK_CC/GO_MK_CXX toolchain
# resolution into CC/CXX for the dep recipe.
GO_MK_CGO_DEPS := cbm onnxruntime tokenizers
# CI can read the pinned commit from the index before initializing the submodule.
GO_MK_CGO_CACHE_VERSIONS := \
	cbm=$(or $(shell git rev-parse --verify :third_party/cbm),$(error Cannot read the third_party/cbm gitlink)) \
	onnxruntime=1.32.0 tokenizers=1.27.0-no-llvm-bitcode
GO_MK_CGO_CACHE_INPUTS := cmd/onnxruntime-dep internal/onnxruntimedist cmd/tokenizers-dep internal/tokenizersdist \
	scripts/setup-cgo-cbm.sh scripts/cbm-lib.mk scripts/cbm-call-resolution.patch
export CGO_LDFLAGS_ALLOW := -Wl,-rpath,@loader_path
ifeq ($(shell uname),Darwin)
GO_MK_INSTALL_POST_CMD = \
	if [ -w "$(INSTALL_DIR)" ]; then \
		cp -P "$(GO_MK_CGO_PREFIX)/lib/libonnxruntime.1.32.0.dylib" \
			"$(GO_MK_CGO_PREFIX)/lib/libonnxruntime.1.dylib" \
			"$(GO_MK_CGO_PREFIX)/lib/libonnxruntime.dylib" "$(INSTALL_DIR)/"; \
	else \
		sudo cp -P "$(GO_MK_CGO_PREFIX)/lib/libonnxruntime.1.32.0.dylib" \
			"$(GO_MK_CGO_PREFIX)/lib/libonnxruntime.1.dylib" \
			"$(GO_MK_CGO_PREFIX)/lib/libonnxruntime.dylib" "$(INSTALL_DIR)/"; \
	fi
endif
ifeq ($(shell uname),Linux)
GO_MK_INSTALL_POST_CMD = \
	if [ -w "$(INSTALL_DIR)" ]; then \
		cp -P "$(GO_MK_CGO_PREFIX)/lib/libonnxruntime.so.1.32.0" \
			"$(GO_MK_CGO_PREFIX)/lib/libonnxruntime.so.1" \
			"$(GO_MK_CGO_PREFIX)/lib/libonnxruntime.so" "$(INSTALL_DIR)/"; \
	else \
		sudo cp -P "$(GO_MK_CGO_PREFIX)/lib/libonnxruntime.so.1.32.0" \
			"$(GO_MK_CGO_PREFIX)/lib/libonnxruntime.so.1" \
			"$(GO_MK_CGO_PREFIX)/lib/libonnxruntime.so" "$(INSTALL_DIR)/"; \
	fi
endif

LAUNCHD_LABEL := io.goodkind.lm-semantic-search-daemon
SYSTEMD_UNIT := lm-semantic-search-daemon.service
# macOS launchd captures the daemon's stderr to this file; Linux logs to journald
# (the systemd unit sets no file path), so LOG_PATH there is only a harmless default.
ifeq ($(shell uname),Darwin)
LOG_PATH := $(HOME)/Library/Logs/lm-semantic-search-daemon.log
else
LOG_PATH := $(HOME)/.lm-semantic-search/logs/lm-semantic-search-daemon.log
endif

daemon-entitlements-signer:
	@mkdir -p "$(SIGNING_WRAPPER_DIR)"
	go build -o "$(SIGNING_WRAPPER_DIR)/codesign" ./cmd/daemon-entitlements-signer
	@ln -sf codesign "$(SIGNING_WRAPPER_DIR)/quill"

go-mk-cgo-dep-cbm: scripts/setup-cgo-cbm.sh scripts/cbm-lib.mk scripts/cbm-call-resolution.patch third_party/cbm/Makefile.cbm
	"$(CURDIR)/scripts/setup-cgo-cbm.sh"

go-mk-cgo-dep-onnxruntime:
	CGO_ENABLED=0 go run ./cmd/onnxruntime-dep

go-mk-cgo-dep-tokenizers:
	CGO_ENABLED=0 go run ./cmd/tokenizers-dep

# BEGIN go-makefile managed include
# Load the shared go-makefile targets from the repository root.
# Refresh bootstrap.mk with `go-mk scaffold`.
include bootstrap.mk
# END go-makefile managed include

# Distinguish local builds from releases even at a release tag.
GO_BUILD_LDFLAGS += -X $(GKLOG_VPKG).Version=dev-$(GIT_VERSION)

build install release release-sign: | daemon-entitlements-signer

# Check the compiled daemon before signing and the archives before publication.
.PHONY: verify-release-binaries verify-release-archives
release-package: verify-release-binaries
release-publish: verify-release-archives

verify-release-binaries:
	CGO_ENABLED=0 go run ./cmd/verify-release binaries "$(DIST_DIR)" $(RELEASE_PLATFORMS)

verify-release-archives:
	CGO_ENABLED=0 go run ./cmd/verify-release archives "$(DIST_DIR)" $(RELEASE_PLATFORMS)

.DEFAULT_GOAL := help

# ---------------------------------------------------------------------------
# Project-local
# ---------------------------------------------------------------------------

.PHONY: daemon-entitlements-signer go-mk-cgo-dep-cbm go-mk-cgo-dep-onnxruntime go-mk-cgo-dep-tokenizers deploy deploy-service daemon-wait daemon-status kill-orphans live offline-live install-live milvus-integration service-activity-live restart-acceptance-unit restart-acceptance proto

# live runs the opt-in conversation-marker validation suite against a real local
# Milvus, fully isolated from the operator's daemon (build tag `live`). It reuses
# the go.mk order-only prerequisites to build the cgo libraries before the suite
# compiles. Milvus must be reachable; when
# it is not, each test skips with an environment note rather than failing.
live: | $(GO_MK_PREREQS)
	go test -tags live -count=1 ./test/live/

# offline-live runs the self-contained offline-profile acceptance suite against
# an isolated in-process daemon, embedded vector store, and embedded ONNX model.
offline-live: | $(GO_MK_PREREQS)
	go test -tags offlinelive -count=1 ./test/offlinelive/

# milvus-integration runs the opt-in suite that proves the daemon's collection
# load controls against a real Milvus. Each test starts its own throwaway
# Milvus stack in Docker, with a unique compose project, containers, volumes,
# and loopback ports. The suite requires docker and the cached etcd, MinIO, and
# Milvus images. No test addresses the operator's stack. The suite skips unless
# LMS_MILVUS_INTEGRATION is set; this target sets it.
milvus-integration: | $(GO_MK_PREREQS)
	LMS_MILVUS_INTEGRATION=1 go test -tags milvusintegration -count=1 -timeout 60m ./test/milvusintegration/

# install-live builds the CLI and runs its install command against the latest
# GitHub release and the pinned ONNX Runtime archive. It also runs update apply
# from a CLI stamped with an old version against the newest release. It writes
# only into test temporary directories and always passes --no-service. The
# operator's installed binaries and daemon service are never written. It needs
# network access, and the CI workflow runs it on every push.
install-live: | $(GO_MK_PREREQS)
	go test -tags installlive -count=1 ./test/installlive/

# update-live builds the daemon with and without the release build tag, runs
# both builds as installed daemons and the tagged build as a sandbox against
# local release API servers, and checks that only the installed tagged daemon
# asks for releases. It writes only into test
# temporary directories and waits for the scheduler's first check, which takes
# about a minute. The CI workflow runs it on every push.
.PHONY: update-live
update-live: | $(GO_MK_PREREQS)
	go test -tags updatelive -count=1 -timeout 10m ./test/updatelive/

# service-activity-live reads the default installed daemon only. It never starts
# a replacement process or writes operator indexing state.
service-activity-live: | $(GO_MK_PREREQS)
	go test -tags serviceactivitylive -count=1 ./test/serviceactivity/

# restart-acceptance-unit runs the deterministic restart acceptance tests.
restart-acceptance-unit: | $(GO_MK_PREREQS)
	go test -tags restartacceptance -count=1 ./test/restartacceptance/

# restart-acceptance runs the opt-in acceptance harness only against the restored clone.
restart-acceptance: | $(GO_MK_PREREQS)
	@test "$$LMS_RESTART_ACCEPTANCE_CONFIRM" = "isolated-clone" || { \
		echo 'restart-acceptance: LMS_RESTART_ACCEPTANCE_CONFIRM must equal "isolated-clone"' >&2; \
		exit 1; \
	}
	go test -timeout=2h -tags 'restartacceptance restartacceptancelive' -count=1 -run '^TestRestartAcceptance$$' ./test/restartacceptance/
# daemon-status and daemon-wait call the installed CLI; kill-orphans matches the
# installed MCP binary by name.
CLI_INSTALL_BIN := $(INSTALL_DIR)/$(CLI_BINARY)

# ---------------------------------------------------------------------------
# Protobuf
# ---------------------------------------------------------------------------
# proto regenerates the Go bindings under gen/go from proto/lmsemanticsearch/v1,
# using the module declared in buf.yaml and the plugins declared in
# buf.gen.yaml. It is a manual target, run by hand after editing a .proto file,
# not a GO_MK_GENERATE prerequisite: gen/go is committed rather than produced by
# every build, lint, and test run, so wiring codegen in there would run buf on
# every target for no reason. Commit the regenerated files under gen/go after
# running this; nothing under gen/ is hand-edited.
#
# This fails loudly instead of silently doing nothing when buf is missing,
# because a no-op codegen target would let stale generated code pass as
# regenerated.
proto:
	@command -v buf >/dev/null 2>&1 || { \
		echo "proto: buf is not installed on PATH; install it (for example: brew install bufbuild/buf/buf) and re-run make proto" >&2; \
		exit 1; \
	}
	buf generate

# install runs as the inherited `deploy: install` prerequisite from
# go-build.mk; repeating it here as a recipe line runs the whole
# build-check + codesign pipeline a second time in a fresh sub-make.
deploy:
	$(MAKE) deploy-service
	$(MAKE) daemon-wait
	$(MAKE) daemon-status

# Probe loadedness silently instead of letting service-restart fail with
# a make error on a host where the service is not installed yet.
deploy-service:
	@if [ "$$(uname)" = "Darwin" ]; then \
		if launchctl print "$(LAUNCHD_DOMAIN)/$(LAUNCHD_LABEL)" >/dev/null 2>&1; then \
			$(MAKE) service-restart; \
		else \
			echo "deploy-service: $(LAUNCHD_LABEL) not loaded; installing user service"; \
			launchctl enable "$(LAUNCHD_DOMAIN)/$(LAUNCHD_LABEL)" >/dev/null 2>&1 || true; \
			$(MAKE) service-install; \
		fi; \
	else \
		if systemctl --user cat "$(SYSTEMD_UNIT)" >/dev/null 2>&1; then \
			$(MAKE) service-restart; \
		else \
			echo "deploy-service: $(SYSTEMD_UNIT) not installed; installing user service"; \
			$(MAKE) service-install; \
		fi; \
	fi

daemon-status:
	"$(CLI_INSTALL_BIN)" daemon status

daemon-wait:
	@for attempt in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do \
		if status_output="$$( "$(CLI_INSTALL_BIN)" daemon status )"; then \
			exit 0; \
		fi; \
		sleep 0.25; \
	done; \
	"$(CLI_INSTALL_BIN)" daemon status

# kill-orphans walks every running lm-semantic-search-mcp process and sends
# SIGKILL when its parent PID is 1 (init). Active sessions with a live parent
# stay untouched. This is the mitigation for the orphan-pile failure mode
# (199 zombies on the host pushing system load to 28) that bit the upstream
# TS adapter; the Go adapter avoids this by exiting on stdin EOF, PPID poll,
# and panic recovery, but this target stays as a paranoia cleanup.
kill-orphans:
	@killed=0; preserved=0; \
	for pid in $$(pgrep -x $(MCP_BINARY) || true); do \
		parent=$$(ps -o ppid= -p "$$pid" | tr -d ' '); \
		if [ "$$parent" = "1" ]; then \
			echo "kill-orphans: SIGKILL pid=$$pid (orphan, ppid=1)"; \
			kill -9 "$$pid" && killed=$$((killed + 1)); \
		else \
			parent_command=$$(ps -o comm= -p "$$parent" 2>&1 | head -n1); \
			echo "kill-orphans: preserve pid=$$pid (ppid=$$parent $$parent_command)"; \
			preserved=$$((preserved + 1)); \
		fi; \
	done; \
	echo "kill-orphans: killed $$killed orphan(s), preserved $$preserved live adapter(s)"
