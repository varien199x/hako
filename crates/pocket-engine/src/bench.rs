use std::path::Path;
use std::time::Instant;

use serde::Serialize;

use crate::device::DeviceProfile;
use crate::error::Result;
use crate::gguf::{GgmlType, GgufWriter, WriterMeta};
use crate::quant::{encode_f16, encode_f32, encode_q4_0, encode_q4_k, encode_q6_k, encode_q8_0};
use crate::{ChatMessage, EngineConfig, PocketEngine, SamplingParams, StreamEvent};

#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    pub model_name: String,
    pub architecture: String,
    pub quantization: String,
    pub file_size_mb: f64,
    pub load_time_ms: f64,
    pub prefill_tokens: usize,
    pub prefill_tps: f64,
    pub decode_tokens: usize,
    pub decode_tps: f64,
    pub ttft_ms: f64,
    pub est_bandwidth_gb_s: f64,
    pub simd_isa: String,
    pub threads: usize,
}

/// Run a real prefill + decode throughput benchmark on an already-loaded `PocketEngine`.
pub fn benchmark_engine(
    engine: &mut PocketEngine,
    prompt_tokens: usize,
    decode_tokens: usize,
) -> Result<BenchReport> {
    let summary = engine.summary();
    let device = DeviceProfile::detect();

    engine.reset_kv();
    let vocab = engine.vocab_size().max(4) as u32;
    let prompt: Vec<u32> = (0..prompt_tokens)
        .map(|i| ((i as u32 * 13 + 3) % (vocab - 1)).max(1))
        .collect();

    let t0 = Instant::now();
    engine.eval_batch(&prompt, 0, true)?;
    let prefill_dur = t0.elapsed();
    let prefill_tps = prompt_tokens as f64 / prefill_dur.as_secs_f64().max(1e-6);
    let ttft_ms = prefill_dur.as_secs_f64() * 1000.0;

    let greedy = SamplingParams {
        temperature: 0.0,
        max_tokens: decode_tokens,
        ..SamplingParams::default()
    };

    let t1 = Instant::now();
    let mut pos = prompt.len();
    let mut next_tok = engine.sample_current(&greedy);
    for _ in 0..decode_tokens {
        engine.eval_token(next_tok, pos, true)?;
        next_tok = engine.sample_current(&greedy);
        pos += 1;
    }
    let decode_dur = t1.elapsed();
    let decode_tps = decode_tokens as f64 / decode_dur.as_secs_f64().max(1e-6);

    let file_size_gb = summary.file_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let est_bandwidth_gb_s = file_size_gb * decode_tps;

    Ok(BenchReport {
        model_name: summary.model_name,
        architecture: summary.architecture,
        quantization: summary.quantization,
        file_size_mb: summary.file_size_bytes as f64 / (1024.0 * 1024.0),
        load_time_ms: summary.load_time_ms,
        prefill_tokens: prompt_tokens,
        prefill_tps,
        decode_tokens,
        decode_tps,
        ttft_ms,
        est_bandwidth_gb_s,
        simd_isa: device.simd_isa,
        threads: engine.threads(),
    })
}

/// Generate a valid synthetic GGUF v3 Llama model on disk with deterministic weights.
/// Used for unit tests, quantization accuracy checks, and offline zero-model demos/benchmarks.
pub fn write_synthetic_llama_gguf(
    path: &Path,
    quant: GgmlType,
    n_layer: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_head_kv: usize,
    vocab_size: usize,
) -> Result<()> {
    let mut writer = GgufWriter::new();
    writer.add_meta("general.architecture", WriterMeta::Str("llama".into()));
    writer.add_meta(
        "general.name",
        WriterMeta::Str(format!("PocketRS-Synthetic-{}L-{}", n_layer, quant.name())),
    );
    writer.add_meta("llama.context_length", WriterMeta::U32(512));
    writer.add_meta("llama.embedding_length", WriterMeta::U32(n_embd as u32));
    writer.add_meta("llama.block_count", WriterMeta::U32(n_layer as u32));
    writer.add_meta("llama.attention.head_count", WriterMeta::U32(n_head as u32));
    writer.add_meta(
        "llama.attention.head_count_kv",
        WriterMeta::U32(n_head_kv as u32),
    );
    writer.add_meta("llama.feed_forward_length", WriterMeta::U32(n_ff as u32));
    writer.add_meta(
        "llama.attention.layer_norm_rms_epsilon",
        WriterMeta::F32(1e-5),
    );
    writer.add_meta("llama.rope.freq_base", WriterMeta::F32(10000.0));
    writer.add_meta("tokenizer.ggml.model", WriterMeta::Str("llama".into()));
    writer.add_meta("tokenizer.ggml.bos_token_id", WriterMeta::U32(1));
    writer.add_meta("tokenizer.ggml.eos_token_id", WriterMeta::U32(2));

    let base_words = [
        "<unk>", "<s>", "</s>", "\u{2581}", "\u{2581}hello", "\u{2581}world", "\u{2581}pocket",
        "\u{2581}rust", "\u{2581}fast", "\u{2581}engine", "\u{2581}phone", "\u{2581}gguf",
        "\u{2581}simd", "\u{2581}local", "\u{2581}ai", "\u{2581}model", ".", ",", "!", "?", "\n",
    ];
    let mut tokens = Vec::with_capacity(vocab_size);
    let mut scores = Vec::with_capacity(vocab_size);
    let mut types = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size {
        if i < base_words.len() {
            tokens.push(base_words[i].to_owned());
            types.push(if i < 3 { 3 } else { 1 });
        } else if i < base_words.len() + 95 {
            let ch = (32u8 + (i - base_words.len()) as u8) as char;
            tokens.push(ch.to_string());
            types.push(1);
        } else {
            tokens.push(format!("\u{2581}tok{i}"));
            types.push(1);
        }
        scores.push(-(i as f32) * 0.01);
    }
    writer.add_meta("tokenizer.ggml.tokens", WriterMeta::StrArray(tokens));
    writer.add_meta("tokenizer.ggml.scores", WriterMeta::F32Array(scores));
    writer.add_meta("tokenizer.ggml.token_type", WriterMeta::I32Array(types));

    let mut seed = 42u64;
    let mut next_vec = |n: usize, scale: f32| -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((seed >> 33) as i32) as f32) / (i32::MAX as f32);
            v.push(f * scale);
        }
        v
    };

    let encode_mat = |vals: &[f32], q: GgmlType| -> Vec<u8> {
        match q {
            GgmlType::F32 => encode_f32(vals),
            GgmlType::F16 => encode_f16(vals),
            GgmlType::Q8_0 => encode_q8_0(vals),
            GgmlType::Q4_0 => encode_q4_0(vals),
            GgmlType::Q4K => encode_q4_k(vals),
            GgmlType::Q6K => encode_q6_k(vals),
            _ => encode_f32(vals),
        }
    };

    let head_dim = n_embd / n_head;
    let kv_dim = n_head_kv * head_dim;

    let emb = next_vec(vocab_size * n_embd, 0.25);
    writer.add_tensor(
        "token_embd.weight",
        &[n_embd, vocab_size],
        quant,
        encode_mat(&emb, quant),
    );
    let ones = vec![1.0f32; n_embd];
    writer.add_tensor("output_norm.weight", &[n_embd], GgmlType::F32, encode_f32(&ones));

    let out_w = next_vec(vocab_size * n_embd, 0.25);
    writer.add_tensor(
        "output.weight",
        &[n_embd, vocab_size],
        quant,
        encode_mat(&out_w, quant),
    );

    for l in 0..n_layer {
        writer.add_tensor(
            format!("blk.{l}.attn_norm.weight"),
            &[n_embd],
            GgmlType::F32,
            encode_f32(&ones),
        );
        writer.add_tensor(
            format!("blk.{l}.attn_q.weight"),
            &[n_embd, n_embd],
            quant,
            encode_mat(&next_vec(n_embd * n_embd, 0.12), quant),
        );
        writer.add_tensor(
            format!("blk.{l}.attn_k.weight"),
            &[n_embd, kv_dim],
            quant,
            encode_mat(&next_vec(kv_dim * n_embd, 0.12), quant),
        );
        writer.add_tensor(
            format!("blk.{l}.attn_v.weight"),
            &[n_embd, kv_dim],
            quant,
            encode_mat(&next_vec(kv_dim * n_embd, 0.12), quant),
        );
        writer.add_tensor(
            format!("blk.{l}.attn_output.weight"),
            &[n_embd, n_embd],
            quant,
            encode_mat(&next_vec(n_embd * n_embd, 0.12), quant),
        );
        writer.add_tensor(
            format!("blk.{l}.ffn_norm.weight"),
            &[n_embd],
            GgmlType::F32,
            encode_f32(&ones),
        );
        writer.add_tensor(
            format!("blk.{l}.ffn_gate.weight"),
            &[n_embd, n_ff],
            quant,
            encode_mat(&next_vec(n_ff * n_embd, 0.12), quant),
        );
        writer.add_tensor(
            format!("blk.{l}.ffn_up.weight"),
            &[n_embd, n_ff],
            quant,
            encode_mat(&next_vec(n_ff * n_embd, 0.12), quant),
        );
        writer.add_tensor(
            format!("blk.{l}.ffn_down.weight"),
            &[n_ff, n_embd],
            quant,
            encode_mat(&next_vec(n_embd * n_ff, 0.12), quant),
        );
    }

    writer.write_to_file(path)
}

/// Convenience helper: create a temporary synthetic model and run a self-benchmark.
pub fn run_synthetic_benchmark(quant: GgmlType, threads: Option<usize>) -> Result<BenchReport> {
    let tmp = std::env::temp_dir().join(format!("pocketrs_bench_{}.gguf", quant.name()));
    write_synthetic_llama_gguf(&tmp, quant, 4, 512, 1024, 8, 4, 256)?;
    let mut engine = PocketEngine::load(
        &tmp,
        EngineConfig {
            context_length: Some(256),
            threads,
            prefetch_mmap: false,
        },
    )?;
    let report = benchmark_engine(&mut engine, 32, 32)?;
    let _ = std::fs::remove_file(&tmp);
    Ok(report)
}

/// Real-prompt benchmark result with monotonic clocks separating prefill, TTFT, TTVAT, and steady decode.
#[derive(Debug, Clone, Serialize)]
pub struct RealPromptBenchResult {
    pub model_name: String,
    pub architecture: String,
    pub quantization: String,
    pub file_size_bytes: u64,
    pub load_time_ms: f64,
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub evaluated_prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub prefill_tps: f64,
    /// Monotonic time from start of generation to first generated token emitted.
    pub ttft_ms: f64,
    /// Monotonic time from start of generation to first visible non-whitespace answer token
    /// outside any `<think>...</think>` block (`None` if no visible answer token was emitted).
    pub ttvat_ms: Option<f64>,
    pub decode_ms: f64,
    /// Steady-state decode rate (`(generated - 1) / (end - first_tok)` when `generated > 1`).
    pub decode_tps: f64,
    pub total_ms: f64,
    pub kv_cache_bytes: usize,
    pub kv_quant: String,
    pub threads: usize,
    pub max_ctx: usize,
    pub stopped_by_eos: bool,
    pub speculative_mode: Option<String>,
    pub speculative_acceptance_pct: Option<f64>,
    pub avg_tok_per_step: Option<f64>,
    pub output_text: String,
}

/// Run a real chat/prompt benchmark on `engine` using monotonic clocks and exact first-token delivery.
pub fn benchmark_real_prompt(
    engine: &mut PocketEngine,
    messages: &[ChatMessage],
    params: &SamplingParams,
    raw_prompt: Option<&str>,
    reset_before: bool,
) -> Result<RealPromptBenchResult> {
    if reset_before {
        engine.reset_kv();
    }
    let summary = engine.summary();
    let t_start = Instant::now();
    let mut prefill_done_ms = 0.0f64;
    let mut first_tok_ms: Option<f64> = None;
    let mut first_visible_ms: Option<f64> = None;
    let mut last_tok_ms: Option<f64> = None;
    let mut acc_text = String::new();
    let mut in_think = false;

    let mut on_ev = |ev: StreamEvent| match ev {
        StreamEvent::PrefillDone { ttft_ms, .. } => {
            prefill_done_ms = ttft_ms;
        }
        StreamEvent::Token { text, .. } => {
            let now_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            if first_tok_ms.is_none() {
                first_tok_ms = Some(now_ms);
            }
            last_tok_ms = Some(now_ms);
            acc_text.push_str(&text);
            if first_visible_ms.is_none() {
                // Track `<think>...</think>` boundaries so TTVAT measures first visible answer token.
                if acc_text.contains("<think>") && !acc_text.contains("</think>") {
                    in_think = true;
                } else if in_think && acc_text.contains("</think>") {
                    in_think = false;
                }
                if !in_think {
                    let visible_part = if let Some(idx) = acc_text.rfind("</think>") {
                        &acc_text[idx + 8..]
                    } else {
                        &acc_text[..]
                    };
                    if !visible_part.trim().is_empty() {
                        first_visible_ms = Some(now_ms);
                    }
                }
            }
        }
        _ => {}
    };

    let (output_text, stats) = if let Some(raw) = raw_prompt {
        let add_bos = engine.tokenizer().add_bos;
        engine.generate_prompt(raw, add_bos, params, None, &mut on_ev)?
    } else {
        engine.generate_chat(messages, params, None, &mut on_ev)?
    };
    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    let ttft_ms = first_tok_ms.unwrap_or(prefill_done_ms.max(total_ms));
    let evaluated = stats.prompt_tokens.saturating_sub(stats.cached_prefix_tokens);
    let prefill_tps = if prefill_done_ms > 1e-3 {
        evaluated as f64 / (prefill_done_ms / 1000.0)
    } else {
        stats.prefill_tps
    };
    let (decode_ms, decode_tps) = match (first_tok_ms, last_tok_ms) {
        (Some(ft), Some(lt)) if stats.generated_tokens > 1 && lt > ft => {
            let dms = lt - ft;
            (dms, (stats.generated_tokens - 1) as f64 / (dms / 1000.0))
        }
        _ => (
            (total_ms - ttft_ms).max(0.0),
            stats.decode_tps,
        ),
    };

    Ok(RealPromptBenchResult {
        model_name: summary.model_name,
        architecture: summary.architecture,
        quantization: summary.quantization,
        file_size_bytes: summary.file_size_bytes,
        load_time_ms: summary.load_time_ms,
        prompt_tokens: stats.prompt_tokens,
        cached_prefix_tokens: stats.cached_prefix_tokens,
        evaluated_prompt_tokens: evaluated,
        generated_tokens: stats.generated_tokens,
        prefill_ms: prefill_done_ms,
        prefill_tps,
        ttft_ms,
        ttvat_ms: first_visible_ms,
        decode_ms,
        decode_tps,
        total_ms,
        kv_cache_bytes: stats.kv_cache_bytes,
        kv_quant: engine.kv_quant_mode().to_owned(),
        threads: engine.threads(),
        max_ctx: engine.kv_max(),
        stopped_by_eos: stats.stopped_by_eos,
        speculative_mode: stats.speculative_mode,
        speculative_acceptance_pct: stats.speculative_acceptance_pct,
        avg_tok_per_step: stats.avg_tok_per_step,
        output_text,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct SustainedInterval {
    pub elapsed_sec: f64,
    pub iteration: usize,
    pub generated_tokens: usize,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub ttft_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SustainedBenchReport {
    pub model_name: String,
    pub architecture: String,
    pub duration_sec: f64,
    pub total_generated_tokens: usize,
    pub initial_decode_tps: f64,
    pub stabilized_decode_tps: f64,
    pub min_decode_tps: f64,
    pub max_decode_tps: f64,
    pub degradation_pct: f64,
    pub intervals: Vec<SustainedInterval>,
}

/// Continuously generate tokens for `duration_secs` (resetting context cleanly between iterations)
/// to measure thermal throttling and stabilized throughput.
pub fn benchmark_sustained(
    engine: &mut PocketEngine,
    messages: &[ChatMessage],
    max_tokens_per_iter: usize,
    duration_secs: f64,
) -> Result<SustainedBenchReport> {
    let summary = engine.summary();
    let params = SamplingParams {
        temperature: 0.0,
        max_tokens: max_tokens_per_iter,
        ..SamplingParams::default()
    };
    let start = Instant::now();
    let mut intervals = Vec::new();
    let mut total_gen = 0usize;
    let mut iter_idx = 0usize;

    while start.elapsed().as_secs_f64() < duration_secs {
        iter_idx += 1;
        let res = benchmark_real_prompt(engine, messages, &params, None, true)?;
        total_gen += res.generated_tokens;
        let elapsed_sec = start.elapsed().as_secs_f64();
        eprintln!(
            "[sustained {:>5.1}s] iter={} gen={} decode={:.2} tok/s prefill={:.2} tok/s ttft={:.0}ms",
            elapsed_sec, iter_idx, res.generated_tokens, res.decode_tps, res.prefill_tps, res.ttft_ms
        );
        intervals.push(SustainedInterval {
            elapsed_sec,
            iteration: iter_idx,
            generated_tokens: res.generated_tokens,
            decode_tps: res.decode_tps,
            prefill_tps: res.prefill_tps,
            ttft_ms: res.ttft_ms,
        });
    }

    let initial = intervals.first().map_or(0.0, |i| i.decode_tps);
    let tail_n = (intervals.len() / 3).max(1);
    let stabilized = if intervals.is_empty() {
        0.0
    } else {
        let slice = &intervals[intervals.len() - tail_n..];
        slice.iter().map(|i| i.decode_tps).sum::<f64>() / slice.len() as f64
    };
    let min_tps = intervals.iter().map(|i| i.decode_tps).fold(f64::INFINITY, f64::min);
    let max_tps = intervals.iter().map(|i| i.decode_tps).fold(0.0, f64::max);
    let degradation_pct = if initial > 1e-6 {
        ((initial - stabilized) / initial) * 100.0
    } else {
        0.0
    };

    Ok(SustainedBenchReport {
        model_name: summary.model_name,
        architecture: summary.architecture,
        duration_sec: start.elapsed().as_secs_f64(),
        total_generated_tokens: total_gen,
        initial_decode_tps: initial,
        stabilized_decode_tps: stabilized,
        min_decode_tps: if min_tps.is_finite() { min_tps } else { 0.0 },
        max_decode_tps: max_tps,
        degradation_pct,
        intervals,
    })
}
