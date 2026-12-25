#!/usr/bin/env bash
set -euo pipefail

# PocketRS Mobile & Cross-Platform Build Script (macOS / Linux / Android Termux / iOS)
# Usage:
#   ./scripts/build-mobile.sh android-termux   # ARM64 TUI binary for Android Termux
#   ./scripts/build-mobile.sh android-lib      # ARM64 libpocket_ffi.so for Android apps
#   ./scripts/build-mobile.sh ios              # ARM64 libpocket_ffi.a for iOS (macOS host)
#   ./scripts/build-mobile.sh macos            # Apple Silicon + Intel release TUI

MODE="${1:-android-termux}"

case "$MODE" in
  android-termux)
    echo "[PocketRS] Building ARM64 TUI binary (aarch64-linux-android) with NEON..."
    rustup target add aarch64-linux-android
    cargo build --release -p pocket-tui --target aarch64-linux-android
    echo "Binary: target/aarch64-linux-android/release/pocket"
    echo "Push to phone: adb push target/aarch64-linux-android/release/pocket /data/local/tmp/pocket && adb shell chmod +x /data/local/tmp/pocket"
    ;;
  android-lib)
    echo "[PocketRS] Building ARM64 Android shared library (libpocket_ffi.so)..."
    rustup target add aarch64-linux-android
    cargo build --release -p pocket-ffi --target aarch64-linux-android
    echo "Library: target/aarch64-linux-android/release/libpocket_ffi.so"
    ;;
  ios)
    echo "[PocketRS] Building iOS ARM64 static library (libpocket_ffi.a)..."
    rustup target add aarch64-apple-ios aarch64-apple-ios-sim
    cargo build --release -p pocket-ffi --target aarch64-apple-ios
    cargo build --release -p pocket-ffi --target aarch64-apple-ios-sim
    echo "iOS device lib: target/aarch64-apple-ios/release/libpocket_ffi.a"
    echo "Header: crates/pocket-ffi/include/pocket_ffi.h"
    ;;
  macos)
    echo "[PocketRS] Building macOS release TUI..."
    cargo build --release -p pocket-tui
    echo "Binary: target/release/pocket"
    ;;
  *)
    echo "Unknown mode: $MODE (use android-termux | android-lib | ios | macos)"
    exit 1
    ;;
esac
