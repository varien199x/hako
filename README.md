# Hako (`pocketrs`)

A pure-Rust, **zero-`llama.cpp`** on-device LLM inference engine, cross-platform terminal UI (`pocket`), and **3.56 MB universal Android APK** (`hako.apk`) built for **Android**, **Windows**, **macOS**, and **Linux**.

Everything runs locally on device — no `llama.cpp`, no `candle`, no `burn`, no React Native/Compose bloat, and no cloud telemetry.

[![Hako v0.5.0 vs PocketPal AI v1.25.1 — Pixel 10 Pro XL 1.0x Real-Time Comparison](docs/hako-vs-pocketpal-poster.png)](https://github.com/varien199x/hako/releases/download/v0.5.0/hako-vs-pocketpal-pixel10.mp4)

**[▶ Watch / Download `hako-vs-pocketpal-pixel10.mp4` (1080p, 1.0× real time)](https://github.com/varien199x/hako/releases/download/v0.5.0/hako-vs-pocketpal-pixel10.mp4)** · **[⬇ Download `hako.apk` v0.5.0 (3.17 MB)](https://github.com/varien199x/hako/releases/download/v0.5.0/hako.apk)**

---

## Head-to-Head vs. PocketPal AI (`llama.cpp`) on Pixel 10 Pro XL

Measured on the exact same **Google Pixel 10 Pro XL** (Tensor G5, 16 GB RAM, Android 16), exact same **`Qwen3-4B-Q4_K_M.gguf`** (`2.33 GiB`), and exact same prompt (`In two short sentences, explain why zero-copy memory mapping makes on-device LLMs boot instantly.`):

| Metric | **PocketPal AI `v1.25.1`** (`llama.cpp` + React Native) | **Hako `v0.5.0`** (100% Pure Rust) | **Hako Delta** |
|---|---:|---:|---:|
| **Installed APK Size** (`pm path`) | `209 MB` (`54 MB` base + `155 MB` arm64) | **`3.17 MB`** (dual-ABI `arm64` + `x86_64`) | **`66× smaller`** |
| **Model Load Time** (`2.33 GiB` GGUF) | `~5.76 s` | **`428.5 ms`** cold / `166 ms` warm (`mmap`) | **`13.4× faster`** |
| **Private Dirty RAM** (`dumpsys meminfo`) | `3,329 MB` (`3.03 GiB` Native Heap) | **`174.2 MB`** (`86.9 MB` Native Heap; `2.33 GiB` clean file-backed `mmap`) | **`19.1× less dirty RAM`** |
| **Total PSS RAM** (`dumpsys meminfo`) | `3,399 MB` (`3.24 GiB`) | **`2,627 MB`** (`2.51 GiB`) | **`-772 MB` (`-23%`)** |
| **Decode Speed** (full reasoning + 2-sentence answer) | `8.67 tok/s` (`115 ms/tok`) | **`8.9 tok/s`** (`112 ms/tok`, `292 tok`; `9.4 tok/s` first 64 tok) | **`+2.7% faster`** |
| **26.4B Looped MoE + Lossless DSpark** (`Inkling 2 Mini`) | Not supported | **`7.07 tok/s`** code · **`5.5 tok/s`** prose (`2.1 s` disk-KV TTFT) | **Native in Hako** |

> *Notes:* Both apps ran on CPU (`ARMv9.2 i8mm` for Hako; `llama.rn` default CPU backend for PocketPal AI v1.25.1) with the other app force-stopped beforehand. On Tensor G5, Hako's opt-in PowerVR Vulkan hybrid backend (`9.7 tok/s` prefill / `4.4 tok/s` decode) is `2.1–2.5×` slower than ARMv9.2 `i8mm` CPU, so CPU remains the default on Pixel 10.

---

## Recommended Default Models

Hako ships a curated three-tier model lineup tuned and verified on real mobile hardware (Google Pixel 10 Pro XL, Tensor G5, 16 GB RAM):

| Tier | Model | Quant & Size | Pixel 10 Pro XL Speed | Memory (PSS) | Objective Quality | Best For |
|---|---|---|---:|---:|---:|---|
| **Universal Default** *(out-of-the-box)* | **`Qwen3 4B Instruct 2507`** (`qwen3-4b-instruct-2507`) | `Q4_K_M` · `2.33 GiB` | `9.15–9.8 tok/s` (`1.12 s` TTFT) | `2.45 GB` | **`13/13` (`100%`)** | Everyday assistant, coding, JSON & tool use on 8–16 GB phones; instant direct replies with zero `<think>` stall |
| **Fast / Low-RAM / Battery Default** | **`LFM3 1.7B`** (`lfm3-1.7b`) | `QAD Q4_0` · `1,001 MiB` | **`15.1–22.7 tok/s`** (`14.23 tok/s` 5-min sustained, `-2.8%` thermal drop) | **`1.06 GB`** | `11/13` (`84.6%`) | 4–8 GB devices, long battery-conscious sessions, `24.5×` cold-restart prefix restore |
| **1B-Active MoE (OEM-Clamp Resilient)** | **`LFM2.5 8B A1B`** (`lfm2.5-8b-a1b`, `lfm2moe`) | `Q4_0` · `4.51 GiB` | *(1.5B active / 32 experts top-4)* | `~4.7 GB` | — | Devices with aggressive OEM CPU frequency clamps (e.g. RedMagic / Snapdragon 8 Elite 1 GHz caps) |
| **Flagship 16 GB+ Power-User** | **`MiniCPM5 15B`** (`minicpm5-15b`, `A2.5B` MoE) | `Q4_K_M` · `8.49 GiB` | `8.1–12.6 tok/s` (**`7.46 tok/s`** 5-min sustained, `+44%` vs. 4B) | `7.27 GB` (`36 MB` dirty) | **`12/13` (`92.3%`)** | 16 GB+ flagship phones; 15B sparse MoE (160 experts + shared), `29.8 MiB` 2k KV, opt-in `/think` mode |

> Hako's Android onboarding and `pocket devices` automatically recommend **`Qwen3 4B Instruct 2507`** on devices with `≥ 6.5 GiB` RAM and **`LFM3 1.7B`** on `4–6 GiB` devices.

---

## Verified Pixel 10 Pro XL Benchmarks (Tensor G5, 16 GB RAM, ARMv9.2 `i8mm` + `DotProd`)

| Workload / Model | Size | Cold `mmap` Boot | Prefill | Decode | Notes |
|---|---:|---:|---:|---:|---|
| **LFM3 1.7B** (`QAD-Q4_0`, 24L Hybrid Short-Conv + SWA-256 + Full-Attn) | `1,001 MiB` | **`283 ms`** | **`61.2–84.6 tok/s`** | **`15.1–22.7 tok/s`** (`14.2` 5-min sust.) | `1.06 GB` PSS, `24.5×` disk-KV restart TTFT speedup, `11/13` quality |
| **Qwen3 4B Instruct 2507** (`Q4_K_M`, direct non-thinking) | `2.33 GiB` | `1,120 ms` (`257 ms` warm) | `22.4 tok/s` | **`9.15 tok/s`** (`5.17` 5-min sust.) | **`13/13` (`100%`) quality**, `1.12 s` TTVAT (no `<think>` wait vs. orig Qwen3) |
| **MiniCPM5 15B** (`A2.5B`, `Q4_K_M`, 160-expert MoE + shared + gated attn) | `8.49 GiB` | **`300 ms`** | `11.8–21.2 tok/s` | **`8.10–12.62 tok/s`** (`7.46` 5-min sust.) | `7.27 GB` PSS (`36 MB` dirty), `5.94×` disk-KV restart speedup, **`12/13` (`92.3%`) quality** |
| **Inkling 2 Mini** (`GSQ-RCO-IQ2_S`, 26.4B / 3.4B active Looped MoE) + **DSpark** (`Q8_0`) — Code | `8.36 GiB` + `385 MB` | `~375 ms` | `10.9–11.4 tok/s` | **`7.07 tok/s`** | `83.1%` lossless DSpark acceptance |
| **Inkling 2 Mini** + **DSpark** (`IQ4_XS` compact drafter) — Code | `8.36 GiB` + `199 MB` | `~375 ms` | `11.0–11.4 tok/s` | **`6.99 tok/s`** | `76.0%` acceptance, `6.74 tok/s` at `ctx=2048` |
| **Inkling 2 Mini** + **Adaptive DSpark** + **ADPF** — Live In-App Prose (Turn 1 cold) | `8.36 GiB` + `385 MB` | `~375 ms` | `6.8 s` TTFT | **`4.8 tok/s`** | Up from `3.3 tok/s` pre-ADPF/adaptive |
| **Inkling 2 Mini** + **Adaptive DSpark** + **KV Prefix Cache** — Live In-App Prose (Turn 2 / Cold Restart) | `8.36 GiB` + `385 MB` | `~375 ms` | **`12.6 tok/s` (`2.1 s` TTFT)** | **`5.5 tok/s`** | `31` system-prompt tokens restored (`3.76×` faster TTFT), sparkline `3.6–7.7 tok/s` |
| **Inkling 2 Mini** bare-metal (`BLOCK=0`, no drafter) | `8.36 GiB` | `~375 ms` | `11.3–11.7 tok/s` | `5.56–6.02 tok/s` | `Q8_0` KV cache (`51 MB` @ `ctx=512`, `-46.9%` vs F16) |
| **Qwen3 4B Instruct** (original `Q4_K_M`, ARMv9.2 `i8mm` CPU) | `2.33 GiB` | `426 ms` | **`24.3 tok/s`** | **`9.4 tok/s`** | Exact parity vs. opt-in PowerVR Vulkan (`9.7` pf / `4.4` dec; CPU `i8mm` wins `2.1–2.5×` on Tensor G5) |
| **Inkling 2 Mini** `pocket repack` (BF16 embd → Q6_K, 16 KB aligned) | `8.56 GB → 8.04 GB` | `~375 ms` | — | — | `-518 MB` saved, `24/24` exact greedy token match |

Full serialized Pixel 10 Pro XL context scaling (32–4,848 tokens), 5-minute thermal/sustained runs, memory/page-fault telemetry, and 13-task objective quality evaluations are documented in [**BENCHMARKS.md**](BENCHMARKS.md) with raw JSON traces under `benchmarks/pixel10-pro-xl/`.

---

## Architecture & Engineering Highlights

### 1. Pure-Rust Inference Core (`crates/pocket-engine`)
- **Zero-Copy GGUF v2/v3 Loader (`gguf.rs`, `mmap.rs`)**: Direct OS `mmap` / `MapViewOfFile` with span-indexed metadata parsing — maps multi-GB models in `~375 ms` without heap copies.
- **Hand-Tuned SIMD Kernels (`simd.rs`, `quant.rs`, `iq_grids.rs`)**:
  - **25 GGML formats**: `F32`, `F16`, `BF16`, `Q2_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`.
  - **ARMv9.2 `i8mm` (`SMMLA`) + `DotProd` (`SDOT`) + NEON** runtime dispatch for Tensor / Snapdragon / Dimensity / Apple Silicon.
  - **x86_64 AVX-512BW+VL+F16C** and **AVX2+FMA+F16C** kernels for Windows / Linux desktops.
  - **Deterministic grouped MoE batching** (`moe_inkling2_grouped_batch`), bit-exact across thread counts.
- **Adaptive Lossless Speculative Decoding (`dspark.rs`, `dflash.rs`, `lib.rs`)**:
  - Native **DSpark** (3-layer block-diffusion + rank-256 RNN Markov head) for `inkling2_loop` and **DFlash-2** for `muse-glimmer`.
  - `AdaptiveSpecController` scales draft block length up on structured spans (code/JSON/tables), scales down on prose, and bypasses drafting with a periodic re-engagement probe when acceptance drops — using a fast `B=1` tapped forward path so bypass steps run at bare-metal speed.
- **Memory & Latency Discipline**:
  - **`Q8_0` quantized KV cache** (`model.rs`) — `-46.9%` KV RAM vs. F16 with automatic `head_dim % 32 == 0` guard.
  - **In-memory + Disk-backed System-Prompt KV Prefix Cache (`HAKOKV01`)**: Captures exact KV + Inkling-2 48-slot recurrent short-conv history + DSpark/DFlash-2 feature KV at the system-prompt boundary and persists atomically to `files/kv_cache/` with model/context/quant fingerprinting — surviving both `+ New chat` and full app restarts.
  - **Clamp-aware CPU pinning, live clock telemetry & Android ADPF (`pool.rs`, `device.rs`)**: On big.LITTLE SoCs (Tensor G5), pins workers onto performance cores (`cpu2..cpu7`); on all-big Prime+Perf SoCs (Snapdragon 8 Elite `2× 4.32 GHz + 6× 3.53 GHz`), defaults to the uniform Performance cluster to avoid tripping OEM non-game power clamps (e.g., RedMagic 1 GHz caps at cool temps; override via `POCKET_CPUS` / `POCKET_INCLUDE_PRIME=1` / `POCKET_NO_ADPF=1`). Reads live `scaling_max_freq` vs. `cpuinfo_max_freq` to surface OEM frequency clamps directly in the Engine sheet and `pocket devices`.
  - **Vulkan 1.2+ Compute Hybrid (`vulkan.rs`)**: Zero-dependency `dlopen("libvulkan.so")` SoA compute shaders (`IQ2_S` + `Q4_K`), including paired single-submit batched prefill (`submit_matmat_pair`) for `(w_gate, w_up)`, `(wk, wv)`, and `(wq, attn_gate)` (`POCKET_VK_PREFILL=1` / `POCKET_VK_SPLIT=0.50`).
- **Broad Model Architecture Support (Strict Gating)**:
  - `minicpm5_moe` (**MiniCPM5-15B-A2.5B**: 160 routed experts top-16 + shared expert, auxiliary-loss-free sigmoid router, gated attention, 16:1 GQA, single-barrier fused MoE SwiGLU, thinking & non-thinking modes)
  - `lfm3` / `lfm2` / `lfm2moe` (**Liquid AI LFM3-1.7B**, **LFM2.5-8B-A1B** & **LFM2-8B-A1B** 1B-active 32-expert top-4 MoE, **LFM2-24B-A2B**: gated causal short-conv + SWA/full-attention, compact attention-only KV cache, serializable conv+KV prefix snapshots, opt-in DFlash-2 support)
  - `inkling2` / `inkling2_loop` (Looped MoE + Block Attention Residuals + short-conv + NoPE relative-bias + SITU)
  - `muse-glimmer` (hybrid SWA + sigmoid `attn_gate` + ATEM template)
  - `gemma` / `gemma2` / `gemma3` (dual local-SWA `10k` vs. global `1M` RoPE + linear RoPE scaling + `query_pre_attn_scalar` + GeGLU + softcapping)
  - `llama`, `mistral`, `smollm` / `smollm3`, `qwen2`, `qwen3` (including native non-thinking **Qwen3-4B-Instruct-2507**), `phi3` / `phi4`
  - Unknown architectures fail explicitly with `UnsupportedArch` (zero silent Llama fallback)

### 2. Native Android App — Hako ("Sumi × Sigil", `android-app/`)
- **3.56 MB universal APK** (`arm64-v8a` + `x86_64`, 16 KB page-aligned for Android 15/16/17, uncompressed `.so` for direct `mmap`).
- Custom chamfered `Sumi × Sigil` UI built directly on Android Canvas/Views with subsetted `Instrument Sans` + `IBM Plex Mono` (`69.8 KB` compressed).
- Real chunk-level prefill progress (`Reading your prompt · tok/s · ETA`), live decode sparkline, `Engine` inspector (context length, max tokens, threads, temperature, speculative toggle, system prompt editor), persistent `Logs` chat history (`files/chats`), and 4-stream resumable Hugging Face downloader with foreground `InferenceService` notifications and calibrated live RAM-fit classification.

### 3. Cross-Platform Terminal UI & CLI (`crates/pocket-tui`)
- Double-buffered truecolor TUI (`pocket`), headless streaming runner (`pocket run`), Hugging Face puller (`pocket pull`), device inspector (`pocket devices`), and streaming mobile GGUF repacker (`pocket repack`).

---

## Quick Start (Windows / macOS / Linux)

```bash
# Build release CLI + TUI
cargo build --release -p pocket-tui

# Inspect CPU, SIMD ISA, and live RAM tier
./target/release/pocket devices

# Pull a model from Hugging Face (`lfm3-1.7b`, `qwen3-4b-instruct-2507`, `minicpm5-15b`, `qwen3-4b`, etc.)
./target/release/pocket pull qwen3-4b-instruct-2507

# Run real-prompt benchmarks with monotonic TTFT/TTVAT/sustained/multi-turn metrics
./target/release/pocket real-bench ./models/LFM3-1.7B-QAD-Q4_0.gguf --prompt "Explain zero-copy mmap in 2 sentences."

# Launch interactive TUI or run headlessly
./target/release/pocket
./target/release/pocket run ./models/Qwen3-4B-Q4_K_M.gguf -p "Explain zero-copy mmap in 2 sentences."

# Repack BF16 embeddings to Q6_K with 16 KB alignment (saves ~518 MB on Inkling-2-Mini)
./target/release/pocket repack input.gguf output-mobile.gguf --embed-quant q6_k
```

## Build & Install Android APK

```powershell
# 1. Cross-compile arm64-v8a & x86_64 Rust JNI libraries (16 KB ELF page-aligned)
$ndkBin = "$env:LOCALAPPDATA\Android\Sdk\ndk\27.0.12077973\toolchains\llvm\prebuilt\windows-x86_64\bin"
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = "$ndkBin\aarch64-linux-android35-clang.cmd"
$env:CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER  = "$ndkBin\x86_64-linux-android35-clang.cmd"
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS = "-C link-arg=-Wl,-z,max-page-size=16384"
$env:CARGO_TARGET_X86_64_LINUX_ANDROID_RUSTFLAGS  = "-C link-arg=-Wl,-z,max-page-size=16384"
cargo build --release --target-dir target-android --target aarch64-linux-android -p pocket-ffi
cargo build --release --target-dir target-android --target x86_64-linux-android  -p pocket-ffi

# 2. Package, 16 KB zipalign, and sign Hako APK
.\android-app\build-apk.ps1

# 3. Install to device
adb install -r .\android-app\dist\hako.apk
```

## Running Tests

```bash
# Full host workspace test suite (39 tests)
cargo test --workspace
```

---

## Open Community Effort

Hako is built as a small, readable, hackable pure-Rust inference lab designed to evolve alongside mobile silicon. Contributions are welcome across:

- **Next-gen mobile kernels:** ARMv9 `SME2`, Snapdragon Adreno OpenCL/Vulkan & Hexagon NPU, Apple Silicon Metal, Mali/Immortalis compute shaders.
- **Quantization & speculative drafters:** New 1–4 bit GGUF quant formats, block-diffusion drafters, and memory-bandwidth optimizations.
- **iOS frontend:** Extending the existing C-ABI (`crates/pocket-ffi/include/pocket_ffi.h` + `swift/PocketEngine.swift`) into a thin SwiftUI shell.
- **Real-device benchmarks:** Open a PR with `pocket devices` + real phone `tok/s`, load time, and `dumpsys meminfo` numbers for your SoC.

## License

MIT — see [LICENSE](LICENSE).
