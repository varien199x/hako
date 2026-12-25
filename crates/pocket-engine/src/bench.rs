use std::path::Path;
use std::time::Instant;

use serde::Serialize;

use crate::device::DeviceProfile;
use crate::error::Result;
use crate::gguf::{GgmlType, GgufWriter, WriterMeta};
use crate::quant::{encode_f16, encode_f32, encode_q4_0, encode_q4_k, encode_q6_k, encode_q8_0};
use crate::{EngineConfig, PocketEngine, SamplingParams};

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
