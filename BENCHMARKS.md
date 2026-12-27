# Hako Pixel 10 Pro XL Benchmarks (`MiniCPM5 15B`, `LFM3 1.7B`, `Qwen3 4B Instruct 2507`)

All device measurements below were collected **serialized on a physical Google Pixel 10 Pro XL** (`mustang`, Tensor G5, 16 GB RAM, Android 17, Linux `6.12.81`, ARMv9.2 `i8mm` + `DotProd`, PowerVR GPU) using Hako's **100% pure-Rust** inference engine (`pocket real-bench`, zero `llama.cpp`/`ggml`/Candle/Burn/ONNX/C++ inference dependencies).

Raw per-run JSON traces, `/proc/<pid>/smaps_rollup` memory samples, page-fault counters, CPU frequencies, battery/thermal telemetry, SHA-256 manifests, and full 13-task quality outputs are archived under [`benchmarks/pixel10-pro-xl/`](benchmarks/pixel10-pro-xl/).

---

## 1. Exact Verified Checkpoints (`model_manifest.json`)

| Catalog ID | Display Name | HF Repo & Revision | File | Quant | Exact Size | SHA-256 |
|---|---|---|---|---|---:|---|
| `minicpm5-15b` | **MiniCPM5 15B** | `openbmb/MiniCPM5-15B-A2.5B-GGUF` @ `b88a7997` | `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | `Q4_K_M` | `9,115,883,936 B` (`8.49 GiB`) | `658e7b69...06cf523` |
| `lfm3-1.7b` | **LFM3 1.7B** | `LiquidAI/LFM3-1.7B-GGUF` @ `cd0c74c5` | `LFM3-1.7B-QAD-Q4_0.gguf` | `QAD Q4_0` | `1,049,615,680 B` (`1001 MiB`) | `43a7d09a...72a7452` |
| `qwen3-4b-instruct-2507` | **Qwen3 4B Instruct 2507** | `unsloth/Qwen3-4B-Instruct-2507-GGUF` @ `a06e946b` | `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | `Q4_K_M` | `2,497,281,120 B` (`2.33 GiB`) | `3605803b...c67e597` |
| *(opt-in drafter)* | `LFM3-1.7B-DFlash2` | `LiquidAI/LFM3-1.7B-DFlash2-GGUF` @ `main` | `LFM3-1.7B-DFlash2-Q4_0.gguf` | `Q4_0` | `231,948,000 B` (`221 MiB`) | `21f902ad...dd63707` |
| *(regression)* | `Qwen3 4B Instruct` (orig) | local on-device baseline | `Qwen3-4B-Q4_K_M.gguf` | `Q4_K_M` | `2,497,280,256 B` (`2.33 GiB`) | — |

---

## 2. Headline Comparison — Physical Google Pixel 10 Pro XL

> All models evaluated with greedy decoding (`temp = 0.0`), `Q8_0` KV cache, zero-copy `mmap`, and optimal Tensor G5 thread counts (`5T` for LFM3, `4T` for Qwen3-2507 and MiniCPM5). Workload A reports median [min–max] across 1 warm-up + 3 measured reps; cool-state peak decode from the thread sweep is also shown where thermal status was `0`.

| Model | Quant | Fresh / Warm Load | WL-A TTFT / TTVAT | WL-A Prefill | WL-A Decode (Cool Peak) | 5-Min Sustained (WL-E) | Peak PSS (WL-A / WL-D) | Private Dirty (WL-A) | 13-Task Quality |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LFM3 1.7B** | `QAD Q4_0` | `283 / 285 ms` | **`426 / 426 ms`** | **`61.2 t/s`** (`84.6` cool) | **`15.1 t/s`** (`22.7` cool) | **`14.23 t/s`** (`-2.8%` deg) | **`1,060 / 1,113 MB`** | `53.3 MB` | `11/13` (`84.6%`) |
| **Qwen3 4B Instruct 2507** | `Q4_K_M` | `1,120 / 257 ms` | **`1,117 / 1,117 ms`** | `22.4 t/s` | **`9.15 t/s`** (`9.21` peak) | `5.17 t/s` (`21.2%` deg) | `2,448 / 2,807 MB` | `60.5 MB` | **`13/13` (`100.0%`)** |
| **MiniCPM5 15B** (`A2.5B`) | `Q4_K_M` | **`300 / 732 ms`** | `2,652 / 2,652 ms` | `11.8 t/s` (`21.2` cool) | **`8.10 t/s`** (`13.56` peak) | **`7.46 t/s`** (`27.7%` deg) | `7,270 / 8,419 MB` | **`36.1 MB`** | **`12/13` (`92.3%`)** |
| *Qwen3 4B (original)* | `Q4_K_M` | `904 / 623 ms` | `1,446 ms` / **none in 128 tok** | `17.3 t/s` | `6.40 t/s` | — | `~2,448 MB` | — | *(burns `<think>`)* |

### Key Takeaways
- **`Qwen3-4B-Instruct-2507` vs. Original `Qwen3-4B`**: Identical 398-tensor graph and byte size (`+864 B` metadata delta), but native non-thinking ChatML eliminates the `<think>` delay completely. On identical Pixel Workload A (`max_tokens=128`), original `Qwen3-4B` spent all `128` tokens (`21.3 s`) inside `<think>` with zero visible answer emitted (`TTVAT = null`), whereas `Qwen3-4B-Instruct-2507` delivered the first visible answer token in **`1.12 s`** (`10.9×` faster host TTVAT: `946 ms` vs `10,283 ms`).
- **`MiniCPM5-15B-A2.5B` outperforms dense 4B `Qwen3-2507` on sustained and long-context speed**: Thanks to 2.5B active parameters, single-barrier fused 16-expert SwiGLU (`moe_swiglu_gate_up`), 16:1 GQA (`2` KV heads → `29.8 MiB` KV at 2k ctx vs `153 MiB` for Qwen3), and tiered `madvise` (cold experts demand-paged cleanly without OOM), a **15B MoE** sustained **`7.46 t/s`** over 5 continuous minutes (`+44%` faster than `Qwen3-2507`'s `5.17 t/s`) and hit **`12.62–13.56 t/s`** cool peak decode.
- **`LFM3-1.7B` dominates responsiveness, memory, and thermal stability**: Only `1.06 GB` PSS, `23.4 MiB` KV at 2k ctx (11 attention layers out of 24), `31.8–61.2 t/s` prefill even at 4.4k context, and **`14.23 t/s` stabilized 5-minute sustained decode** with virtually zero thermal degradation (`-2.8%`).

---

## 3. Thread Scaling & Tensor G5 Optimization Sweep

Pixel 10 Pro XL Tensor G5 CPU topology verified from `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`:
- `cpu0–1`: `2.25 GHz` (2× little Cortex-A520)
- `cpu2–6`: `3.05 GHz` (5× big Cortex-A725)
- `cpu7`: `3.78 GHz` (1× prime Cortex-X4)

| Model | `2T` (Prefill / Decode) | `4T` (Prefill / Decode) | `5T` (Prefill / Decode) | `6T` (Prefill / Decode) | `8T` (Prefill / Decode) | Optimal |
|---|---:|---:|---:|---:|---:|---|
| **LFM3 1.7B** | `46.7 / 15.1 t/s` | `68.4 / 20.4 t/s` | **`84.6 / 22.7 t/s`** (`24.0` peak) | `76.7 / 18.0 t/s` (`21.5` pinned `cpu2-7`) | `61.4 / 10.7 t/s` | **`5T`** (leaves 1 big core for OS) |
| **Qwen3 4B 2507** | `15.8 / 7.20 t/s` | **`22.4 / 8.75 t/s`** | — | `19.8 / 3.97 t/s` | `15.9 / 3.53 t/s` | **`4T`** |
| **MiniCPM5 15B** | `13.7 / 9.64 t/s` | **`21.2 / 12.62 t/s`** | — | `14.2 / 6.91 t/s` | `2.58 / 3.23 t/s` | **`4T`** |

### Speculative Decoding Evaluation (`LFM3-1.7B-DFlash2-Q4_0.gguf`)
Wired and verified **100% lossless greedy token-for-token parity** with `LFM3Model::forward_batch_with_taps` + `Lfm3State::restore_conv_step` (`target_layers = [3, 7, 11, 19, 23]`). Measured on Pixel 10 Pro XL Tensor G5 (`4T`, Prompt A):
- **Base `LFM3-1.7B` (`POCKET_DFLASH=0`)**: **`20.98 t/s`** decode (`373 ms` TTFT)
- **`LFM3-1.7B` + `DFlash-2` Auto**: `16.63 t/s` (`1.17 tok/step`, `-20.7%`)
- **`LFM3-1.7B` + `DFlash-2` Block 4 / Block 6**: `12.32 t/s` (`1.58 tok/step`) / `7.57 t/s` (`1.56 tok/step`)
- **Bottleneck**: `LFM3-1.7B-DFlash2` (`232 MB`) is 23% the size of the 1.0 GB target, and both draft and verify passes execute the `215 MB` `Q6_K` 128k tied `lm_head`. Per engineering policy, `LFM3-DFlash2` is **disabled by default** and retained strictly as an explicit opt-in via `POCKET_DFLASH=/path/to/LFM3-1.7B-DFlash2-Q4_0.gguf`.

### Kernel Optimizations Landed & Verified
1. **Paired 2-row ARM64 NEON DotProd `Q4_0 × Q8_0` (`neon_dotprod_vec_dot_q4_0_q8_0_pair`)** with 4-block software prefetch (`PRFM`) and vector FMA accumulation (eliminating per-block `vaddvq_s32` scalar stalls) — pushes `LFM3-1.7B` to `~23.8 GB/s` effective DRAM bandwidth on 5 cores.
2. **Paired 2-row ARM64 NEON DotProd `Q6_K × Q8_K` (`neon_dotprod_vec_dot_q6_k_q8_k_pair`)** — accelerates LFM3's `215 MB` tied `Q6_K` `lm_head`, MiniCPM5's 42 `Q6_K` tensors, and Qwen3's `Q6_K` `V`/`down`/`lm_head` layers.
3. **Single-barrier fused MoE SwiGLU (`moe_swiglu_gate_up`)** + `Q4_K`/`Q6_K` paired down-projection (`moe_inkling2_down_weighted_sum`) — eliminates **405 thread-pool barriers and 405 redundant `Q8_K` activation quantizations per token** on `MiniCPM5-15B`.
4. **Tiered `madvise` for 9 GiB MoE** (`MADV_RANDOM` on `token_embd`, `MADV_WILLNEED` on dense attention/routers/shared experts/`lm_head`, `MADV_NORMAL` demand-paging on 160-expert 3D banks) — keeps peak PSS at `7.27–8.42 GB` with only `36–67 MB` private dirty RAM.

---

## 4. Full Workload Breakdown (A–G on Pixel 10 Pro XL)

### Workloads A–D (Context Scaling)

| Model | Workload | Prompt Tok | Reps | TTFT Median | Prefill t/s | Decode t/s | KV Cache (`Q8_0`) | Peak PSS | Private Dirty | Major Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LFM3 1.7B** | A (short) | `50` | 1+3 | `425.9 ms` | `61.21` | `15.10` | `23.4 MiB` | `1,060 MB` | `53.3 MB` | `0` |
| **LFM3 1.7B** | B (std) | `813` | 1+3 | `18.84 s` | `41.89` | `12.80` | `23.4 MiB` | `1,079 MB` | `72.7 MB` | `0` |
| **LFM3 1.7B** | C (2k) | `2,257` | 1+3 | `55.51 s` | `40.23` | `11.92` | `35.1 MiB` | `1,086 MB` | `79.4 MB` | `0` |
| **LFM3 1.7B** | D (4k) | `4,457` | 1+3 | `139.37 s` | `31.81` | `10.93` | `58.4 MiB` | `1,113 MB` | `106.6 MB` | `0` |
| **Qwen3 4B 2507** | A (short) | `48` | 1+3 | `1,116.7 ms` | `22.41` | `9.15` | `153.0 MiB` | `2,448 MB` | `60.5 MB` | `956` |
| **Qwen3 4B 2507** | B (std) | `783` | 1+3 | `62.02 s` | `12.25` | `3.92` | `153.0 MiB` | `2,524 MB` | `135.9 MB` | `0` |
| **Qwen3 4B 2507** | C (2k) | `2,448` | 1+1 | `305.39 s` | `7.94` | `3.95` | `229.5 MiB` | `2,629 MB` | `241.3 MB` | `0` |
| **Qwen3 4B 2507** | D (4k) | `4,848` | 0+1 | `962.80 s` | `5.04` | `1.94` | `382.5 MiB` | `2,807 MB` | `420.1 MB` | `0` |
| **MiniCPM5 15B** | A (short) | `52` | 1+3 | `2,652.1 ms` | `11.81` | `8.10` | `29.8 MiB` | `7,270 MB` | `36.1 MB` | `24,252` |
| **MiniCPM5 15B** | B (std) | `762` | 1+3 | `80.26 s` | `9.20` | `4.06` | `29.8 MiB` | `7,833 MB` | `51.9 MB` | `174,625` |
| **MiniCPM5 15B** | C (2k) | `2,183` | 1+1 | `258.90 s` | `8.34` | `4.42` | `44.6 MiB` | `8,237 MB` | `47.7 MB` | `75,721` |
| **MiniCPM5 15B** | D (4k) | `4,303` | 0+1 | `708.98 s` | `6.07` | `3.10` | `74.4 MiB` | `8,419 MB` | `67.4 MB` | `42,087` |

> *Notes on page cache & thermals:* Fresh-process load times are measured on freshly spawned processes without root `drop_caches`; non-zero major faults on `MiniCPM5` (`24k–175k`) reflect real UFS 4.0 demand-paging of cold routed experts under the 16 GB RAM budget. `Qwen3-2507` Workloads B/C/D ran under Android `THERMAL_STATUS_LIGHT` (`1`), explaining the delta vs. `WL-A` (`THERMAL_STATUS_NONE`).

### Workload E — 5-Minute Continuous Sustained Generation

| Model | Duration | Total Tokens | Intervals | Initial Decode | Peak Decode | Stabilized Decode | Min Decode | Thermal Degradation | Battery Temp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LFM3 1.7B** | `308.9 s` | `3,840` | `15` | `13.84 t/s` | `20.37 t/s` | **`14.23 t/s`** | `9.48 t/s` | **`-2.8%`** | `35.0 °C` |
| **Qwen3 4B 2507** | `334.1 s` | `1,536` | `6` | `6.56 t/s` | `6.56 t/s` | `5.17 t/s` | `4.73 t/s` | `21.2%` | `36.0 → 36.9 °C` |
| **MiniCPM5 15B** | `304.5 s` | `2,048` | `8` | `10.32 t/s` | `10.83 t/s` | **`7.46 t/s`** | `6.82 t/s` | `27.7%` | `36.3 → 37.7 °C` |

### Workload F (5-Turn Multi-Turn Reuse) & Workload G (App Restart Disk Prefix Cache `HAKOKV01`)

| Model | Turn 5 Prompt / Cached | Turn 5 Reuse % | Restart Disk Tokens Restored | Save TTFT → Restore TTFT | Restart Speedup | Exact Greedy Match |
|---|---:|---:|---:|---:|---:|---|
| **LFM3 1.7B** | `391 / 354` | **`90.5%`** | `625` (KV + 13-layer conv) | `17,061 ms → 696 ms` | **`24.50×`** | `True` |
| **Qwen3 4B 2507** | `346 / 311` | **`89.9%`** | `173` (`< 24 MiB` cap)* | `23,086 ms → 8,800 ms` | **`2.62×`** | `True` |
| **MiniCPM5 15B** | `428 / 298` | `69.6%` (`87.9%` T4) | `580` (2-KV-head GQA) | `61,265 ms → 10,306 ms` | **`5.94×`** | `True` |

> *\*`Qwen3-4B`'s 36-layer × 8-KV-head `Q8_0` KV footprint (`~78 KB/tok`) exceeds Hako's `24 MiB` `MAX_PREFIX_CACHE_BYTES` cap above `~310` system tokens (`625` tokens = `~49 MiB`, cleanly skipped with `exact_match=True`). Both `LFM3` (11 KV layers) and `MiniCPM5` (2 KV heads) fit 600+ system tokens well under `10 MiB`.*

---

## 5. Real-World 13-Task Objective Quality Evaluation

Identical greedy prompts graded objectively via `json.loads`, `rustc` compile+run, `python` assertions, exact math/extraction/needle verification, and 5-gram repetition ratio ([`scripts/quality_eval.py`](scripts/quality_eval.py), raw outputs in [`benchmarks/pixel10-pro-xl/quality/`](benchmarks/pixel10-pro-xl/quality/)).

| # | Category | **LFM3 1.7B** (`QAD Q4_0`) | **Qwen3 4B 2507** (`Q4_K_M`) | **MiniCPM5 15B** (`Q4_K_M`, direct) |
|---|---|---:|---:|---:|
| 01 | General conversation | PASS | PASS | PASS |
| 02 | Strict instruction following | PASS | PASS | PASS |
| 03 | JSON schema adherence (`json.loads`) | PASS | PASS | PASS |
| 04 | Rust codegen (`rustc` + unit tests) | FAIL *(Option deref)* | **PASS** | FAIL *(`let mut [a,b]`)* |
| 05 | Python codegen (`python` + unit tests) | PASS | PASS | PASS |
| 06 | Debugging (`binary_search` assertions) | FAIL *(2-elem edge)* | **PASS** | **PASS** |
| 07 | Mathematical reasoning (`16`, `10.4`) | PASS | PASS | PASS |
| 08 | Quantitative summarization | PASS | PASS | PASS |
| 09 | JSON information extraction | PASS | PASS | PASS |
| 10 | Japanese → English translation | PASS | PASS | PASS |
| 11 | Long-context needle retrieval | PASS | PASS | PASS |
| 12 | 3-turn memory recall | PASS | PASS | PASS |
| 13 | Repetition & degeneration (`5-gram ≥ 0.90`) | PASS (`1.000`) | PASS (`1.000`) | PASS (`1.000`) |
| | **Total Objective Score** | **11/13 (`84.6%`)** | **13/13 (`100.0%`)** | **12/13 (`92.3%`)** |

---

## 6. Correctness & Regression Verification

- **Workspace Rust test suite (`cargo test --workspace`)**: **39 / 39 passed** (`20` core engine/SIMD/KV/repack tests, `6` LFM3 tests, `7` MiniCPM5 tests incl. independent FP32 reference `cos > 0.99999`, `4` Qwen3-2507 + strict architecture gating tests, `1` FFI C-ABI test, `1` TUI layout test).
- **Real-GGUF host parity suite (`scripts/verify_host_parity.py` → `benchmarks/pixel10-pro-xl/correctness_host.json`)**:
  - Exact `1T == 4T == 8T` greedy determinism across all 3 real GGUFs.
  - Exact disk `HAKOKV01` save/restore greedy parity across all 3 real GGUFs (including LFM3 short-conv state).
  - Exact `LFM3` base vs. `LFM3 + DFlash-2` lossless greedy parity.
  - Exact `MiniCPM5` non-thinking (`<think>\n\n</think>\n\n`) vs. thinking (`POCKET_THINK=1` → `<think>\n`) mode toggle.
- **APK footprint**: `3.17 MB` (`3,319,209 B`) → **`3.51 MB` (`3,683,753 B`, `+356 KB`)** universal `arm64-v8a` + `x86_64`, 16 KB page-aligned, zero C/C++ or external inference dependencies.

---

## 7. Known Limitations & Next Optimization Opportunities

1. **`Q6_K` batched prefill (`matmat`)**: `simd.rs` currently runs `aarch64_i8mm_matmat_q8k` for `Q4_K` and `aarch64_i8mm_matmat_q8_0` for `Q4_0`, while `Q6_K` falls back to per-token `vec_dot_q6_k_q8_k` loops during batched prefill. Adding an `i8mm` `Q6_K` `matmat` tile would directly speed up `Qwen3-4B` (`72` `Q6_K` tensors) and `MiniCPM5` (`42` `Q6_K` tensors) long-context prefill.
2. **24 MiB system-prompt disk-cache cap (`MAX_PREFIX_CACHE_BYTES`)**: Protects mobile RAM on dense multi-KV-head models like `Qwen3-4B`, limiting cached system prompts to `~300` tokens on `Qwen3-4B` (while `LFM3` and `MiniCPM5` easily cache `600+` tokens).
3. **Thermal throttling on sustained dense 4B**: Tensor G5 enters `THERMAL_STATUS_LIGHT` around `36 °C` during continuous multi-minute 4B/15B workloads; `LFM3-1.7B` stays essentially unthrottled (`-2.8%` over 5 min).
