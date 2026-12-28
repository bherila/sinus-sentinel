.PHONY: help build test

# Keep the first target free of side effects, especially Simulator launches.
help:
	@echo 'make build                Build the native macOS app on Mac, Rust workspace elsewhere'
	@echo 'make test                 Test the Rust workspace and, on Mac, Swift models'
	@echo 'make apple-macos-build    Build the macOS app without launching it'
	@echo 'make apple-macos-run      Build and launch the macOS app'
	@echo 'make apple-ios-build      Build for iOS Simulator without launching it'
	@echo 'make apple-ios-run        Build, install and launch in iOS Simulator'
	@echo 'make apple-test           Run just the Swift model tests'
	@echo 'make apple-bindings-check Regenerate the tracked Swift bindings'

# Homebrew can link rustup alone while keeping Cargo beside its real binary.
# Respect a configured Cargo, and never add an empty directory to PATH.
CARGO := cargo
ifeq ($(shell command -v cargo 2>/dev/null),)
RUSTUP_BIN := $(dir $(realpath $(shell command -v rustup 2>/dev/null)))
ifneq ($(wildcard $(addsuffix cargo,$(RUSTUP_BIN))),)
CARGO := $(RUSTUP_BIN)cargo
export PATH := $(PATH):$(RUSTUP_BIN)
endif
endif

HOST_OS := $(shell uname -s)
# The tray client requires a desktop stack absent on headless Linux.
ifeq ($(HOST_OS),Linux)
WORKSPACE_FLAGS := --exclude sinus-desktop
endif

ifeq ($(HOST_OS),Darwin)
build: apple-macos-build
else
build:
	$(CARGO) build --workspace --locked $(WORKSPACE_FLAGS)
endif

test:
	$(CARGO) test --workspace --locked $(WORKSPACE_FLAGS)
ifeq ($(HOST_OS),Darwin)
	$(MAKE) apple-test
endif

.PHONY: apple-ios-run apple-ios-build apple-macos-run apple-macos-build apple-bindings-check apple-test

# Builds the Rust dependency, regenerates Swift bindings, compiles an app bundle,
# boots/selects an iOS Simulator, installs the app, and launches it.
apple-ios-run:
	./scripts/apple-dev.sh ios

apple-ios-build:
	./scripts/apple-dev.sh ios build

# Builds the same Rust dependency and launches the native macOS SwiftUI shell.
apple-macos-run:
	./scripts/apple-dev.sh macos

apple-macos-build:
	./scripts/apple-dev.sh macos build

# Builds the same Rust dependency, then compiles and runs the no-XCTest Swift
# test binary under apps/apple/Tests/ — model-layer coverage that does not
# need a Simulator or a signed app bundle.
apple-test:
	./scripts/apple-test.sh

# Regenerate the committed bindings from the cdylib and normalize them. Runs on
# Linux (CI's drift gate) and on a Mac (where the same command must reproduce
# byte-identical output, or the gate would only ever be satisfiable in CI) — hence
# resolving the platform's shared-library extension rather than hardcoding `.so`.
UNIFFI_LIB_EXT := $(if $(filter Darwin,$(HOST_OS)),dylib,so)
UNIFFI_LIB := target/debug/libsinus_apple.$(UNIFFI_LIB_EXT)
BINDGEN := target/debug/uniffi-bindgen-swift

apple-bindings-check:
	$(CARGO) build --locked -p sinus-apple
	$(CARGO) build --locked -p uniffi-bindgen-swift
	$(BINDGEN) --swift-sources $(UNIFFI_LIB) apps/apple/Generated/Swift
	$(BINDGEN) --headers $(UNIFFI_LIB) apps/apple/Generated/Headers
	$(BINDGEN) --modulemap --xcframework --module-name SinusAppleFFI --modulemap-filename module.modulemap $(UNIFFI_LIB) apps/apple/Generated/Modules
	./scripts/normalize-apple-bindings.sh apps/apple/Generated
