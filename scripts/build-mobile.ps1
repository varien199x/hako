param(
    [ValidateSet("windows", "android-termux", "android-lib")]
    [string]$Mode = "windows"
)

$ErrorActionPreference = "Stop"

switch ($Mode) {
    "windows" {
        Write-Host "[PocketRS] Building Windows release binary (AVX2+FMA runtime-dispatched)..."
        cargo build --release -p pocket-tui
        Write-Host "Binary: target\release\pocket.exe"
    }
    "android-termux" {
        Write-Host "[PocketRS] Building Android ARM64 TUI binary (requires Android NDK linker in CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER)..."
        rustup target add aarch64-linux-android
        cargo build --release -p pocket-tui --target aarch64-linux-android
        Write-Host "Binary: target\aarch64-linux-android\release\pocket"
    }
    "android-lib" {
        Write-Host "[PocketRS] Building Android ARM64 FFI shared library..."
        rustup target add aarch64-linux-android
        cargo build --release -p pocket-ffi --target aarch64-linux-android
        Write-Host "Library: target\aarch64-linux-android\release\libpocket_ffi.so"
    }
}
