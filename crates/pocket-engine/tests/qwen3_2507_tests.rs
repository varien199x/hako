use std::path::{Path, PathBuf};

use pocket_engine::gguf::{GgmlType, GgufFile, GgufWriter, WriterMeta};
use pocket_engine::model::{ArchKind, FfnActivation, ModelConfig, RopeStyle};
use pocket_engine::quant::{encode_f32, encode_q4_k, encode_q6_k};
use pocket_engine::simd::dot_f32;
use pocket_engine::{
    ChatMessage, ChatTemplate, EngineConfig, PocketEngine, PocketError, SamplingParams, Tokenizer,
};

const QWEN3_2507_CHAT_TEMPLATE: &str = r##"{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0].role == 'system' %}
        {{- messages[0].content + '\n\n' }}
    {%- endif %}
    {{- "# Tools\n\n<tools></tools><|im_end|>\n" }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}"##;

fn det_vec(len: usize, seed_init: u64, scale: f32) -> Vec<f32> {
    let mut s = seed_init;
    let mut v = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let f = (((s >> 33) as i32) as f32) / (i32::MAX as f32);
        v.push(f * scale);
    }
    v
}

fn det_norm_vec(len: usize, seed_init: u64) -> Vec<f32> {
    det_vec(len, seed_init, 0.25)
        .into_iter()
        .map(|x| 1.0 + x)
        .collect()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let dot = dot_f32(a, b);
    let na = dot_f32(a, a).sqrt();
    let nb = dot_f32(b, b).sqrt();
    dot / (na * nb).max(1e-12)
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "pocketrs_{label}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Build a synthetic Byte-BPE vocabulary with all 256 GPT-2 byte tokens + Qwen3 control/special tokens
/// so `Tokenizer::encode` / `decode` work cleanly on arbitrary ASCII prompts without `<unk>`.
fn build_qwen3_byte_bpe_vocab() -> (Vec<String>, Vec<i32>, u32, u32, u32, u32, u32) {
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }

    let mut tokens = Vec::with_capacity(264);
    let mut types = Vec::with_capacity(264);
    let mut next_cp = 256u32;
    for b in 0..=255u8 {
        let ch = if is_direct[b as usize] {
            b as char
        } else {
            let c = char::from_u32(next_cp).unwrap();
            next_cp += 1;
            c
        };
        tokens.push(ch.to_string());
        types.push(1);
    }

    let endoftext_id = tokens.len() as u32;
    tokens.push("<|endoftext|>".into());
    types.push(3);

    let im_start_id = tokens.len() as u32;
    tokens.push("<|im_start|>".into());
    types.push(3);

    let im_end_id = tokens.len() as u32;
    tokens.push("<|im_end|>".into());
    types.push(3);

    let think_id = tokens.len() as u32;
    tokens.push("<think>".into());
    types.push(4);

    let end_think_id = tokens.len() as u32;
    tokens.push("</think>".into());
    types.push(4);

    (
        tokens,
        types,
        endoftext_id,
        im_start_id,
        im_end_id,
        think_id,
        end_think_id,
    )
}

/// Write a synthetic Qwen3 GGUF matching the exact architectural contract of
/// `unsloth/Qwen3-4B-Instruct-2507-GGUF` (`Qwen3-4B-Instruct-2507-Q4_K_M.gguf`):
/// - `general.architecture = "qwen3"` (or custom override for rejection testing)
/// - GQA `32/8` with `head_dim = 128` (`q_dim = 4096 != n_embd`, `kv_dim = 1024`)
/// - Per-head Q/K RMSNorm (`blk.*.attn_q_norm.weight`, `blk.*.attn_k_norm.weight`, `[128]` F32)
/// - Tied embeddings (`token_embd.weight` in `Q6_K`, `output.weight` omitted)
/// - Mixed `Q4_K` / `Q6_K` layer weights (layer 0 `attn_v` & `ffn_down` in `Q6_K`, layer 1 all `Q4_K`)
/// - Configurable `rope.freq_base` (`5_000_000.0` for 2507 vs `1_000_000.0` for original Qwen3-4B)
/// - Configurable `context_length` (`262_144` for 2507 vs `40_960` for original Qwen3-4B)
#[allow(clippy::too_many_arguments)]
fn write_synthetic_qwen3_gguf(
    path: &Path,
    arch: &str,
    model_name: &str,
    rope_freq_base: f32,
    context_length: u32,
    include_bos_meta: bool,
    extra_meta: &[(&str, &str)],
    seed: u64,
) {
    let n_layer = 2usize;
    let n_embd = 256usize;
    let n_ff = 512usize;
    let n_head = 32usize;
    let n_head_kv = 8usize;
    let head_dim = 128usize;
    let q_dim = n_head * head_dim; // 4096
    let kv_dim = n_head_kv * head_dim; // 1024

    let (tokens, token_types, endoftext_id, _im_start_id, im_end_id, _think_id, _end_think_id) =
        build_qwen3_byte_bpe_vocab();
    let vocab_size = tokens.len();

    let mut w = GgufWriter::new();
    w.add_meta("general.architecture", WriterMeta::Str(arch.into()));
    w.add_meta("general.name", WriterMeta::Str(model_name.into()));
    for &(k, v) in extra_meta {
        w.add_meta(k, WriterMeta::Str(v.into()));
    }

    let key = |suffix: &str| format!("{arch}.{suffix}");
    w.add_meta(key("block_count"), WriterMeta::U32(n_layer as u32));
    w.add_meta(key("context_length"), WriterMeta::U32(context_length));
    w.add_meta(key("embedding_length"), WriterMeta::U32(n_embd as u32));
    w.add_meta(key("feed_forward_length"), WriterMeta::U32(n_ff as u32));
    w.add_meta(key("attention.head_count"), WriterMeta::U32(n_head as u32));
    w.add_meta(
        key("attention.head_count_kv"),
        WriterMeta::U32(n_head_kv as u32),
    );
    w.add_meta(key("attention.key_length"), WriterMeta::U32(head_dim as u32));
    w.add_meta(
        key("attention.value_length"),
        WriterMeta::U32(head_dim as u32),
    );
    w.add_meta(
        key("attention.layer_norm_rms_epsilon"),
        WriterMeta::F32(1e-6),
    );
    w.add_meta(key("rope.freq_base"), WriterMeta::F32(rope_freq_base));

    w.add_meta("tokenizer.ggml.model", WriterMeta::Str("gpt2".into()));
    w.add_meta("tokenizer.ggml.pre", WriterMeta::Str("qwen2".into()));
    w.add_meta("tokenizer.ggml.add_bos_token", WriterMeta::Bool(false));
    if include_bos_meta {
        w.add_meta("tokenizer.ggml.bos_token_id", WriterMeta::U32(endoftext_id));
    }
    w.add_meta("tokenizer.ggml.eos_token_id", WriterMeta::U32(im_end_id));
    w.add_meta("tokenizer.ggml.tokens", WriterMeta::StrArray(tokens));
    w.add_meta(
        "tokenizer.ggml.token_type",
        WriterMeta::I32Array(token_types),
    );
    w.add_meta(
        "tokenizer.chat_template",
        WriterMeta::Str(QWEN3_2507_CHAT_TEMPLATE.into()),
    );

    // Tied embeddings in Q6_K (no `output.weight`, matching real Qwen3-4B-Instruct-2507)
    w.add_tensor(
        "token_embd.weight",
        &[n_embd, vocab_size],
        GgmlType::Q6K,
        encode_q6_k(&det_vec(vocab_size * n_embd, seed + 1, 0.20)),
    );
    w.add_tensor(
        "output_norm.weight",
        &[n_embd],
        GgmlType::F32,
        encode_f32(&det_norm_vec(n_embd, seed + 2)),
    );

    for l in 0..n_layer {
        let ls = seed + 1000 + (l as u64) * 97;
        w.add_tensor(
            format!("blk.{l}.attn_norm.weight"),
            &[n_embd],
            GgmlType::F32,
            encode_f32(&det_norm_vec(n_embd, ls + 1)),
        );
        w.add_tensor(
            format!("blk.{l}.attn_q_norm.weight"),
            &[head_dim],
            GgmlType::F32,
            encode_f32(&det_norm_vec(head_dim, ls + 2)),
        );
        w.add_tensor(
            format!("blk.{l}.attn_k_norm.weight"),
            &[head_dim],
            GgmlType::F32,
            encode_f32(&det_norm_vec(head_dim, ls + 3)),
        );
        w.add_tensor(
            format!("blk.{l}.attn_q.weight"),
            &[n_embd, q_dim],
            GgmlType::Q4K,
            encode_q4_k(&det_vec(q_dim * n_embd, ls + 4, 0.08)),
        );
        w.add_tensor(
            format!("blk.{l}.attn_k.weight"),
            &[n_embd, kv_dim],
            GgmlType::Q4K,
            encode_q4_k(&det_vec(kv_dim * n_embd, ls + 5, 0.08)),
        );
        // Layer 0 uses Q6_K for attn_v and ffn_down, Layer 1 uses Q4_K (exact Q4_K_M mix)
        if l == 0 {
            w.add_tensor(
                format!("blk.{l}.attn_v.weight"),
                &[n_embd, kv_dim],
                GgmlType::Q6K,
                encode_q6_k(&det_vec(kv_dim * n_embd, ls + 6, 0.08)),
            );
        } else {
            w.add_tensor(
                format!("blk.{l}.attn_v.weight"),
                &[n_embd, kv_dim],
                GgmlType::Q4K,
                encode_q4_k(&det_vec(kv_dim * n_embd, ls + 6, 0.08)),
            );
        }
        w.add_tensor(
            format!("blk.{l}.attn_output.weight"),
            &[q_dim, n_embd],
            GgmlType::Q4K,
            encode_q4_k(&det_vec(n_embd * q_dim, ls + 7, 0.06)),
        );
        w.add_tensor(
            format!("blk.{l}.ffn_norm.weight"),
            &[n_embd],
            GgmlType::F32,
            encode_f32(&det_norm_vec(n_embd, ls + 8)),
        );
        w.add_tensor(
            format!("blk.{l}.ffn_gate.weight"),
            &[n_embd, n_ff],
            GgmlType::Q4K,
            encode_q4_k(&det_vec(n_ff * n_embd, ls + 9, 0.08)),
        );
        w.add_tensor(
            format!("blk.{l}.ffn_up.weight"),
            &[n_embd, n_ff],
            GgmlType::Q4K,
            encode_q4_k(&det_vec(n_ff * n_embd, ls + 10, 0.08)),
        );
        if l == 0 {
            w.add_tensor(
                format!("blk.{l}.ffn_down.weight"),
                &[n_ff, n_embd],
                GgmlType::Q6K,
                encode_q6_k(&det_vec(n_embd * n_ff, ls + 11, 0.08)),
            );
        } else {
            w.add_tensor(
                format!("blk.{l}.ffn_down.weight"),
                &[n_ff, n_embd],
                GgmlType::Q4K,
                encode_q4_k(&det_vec(n_embd * n_ff, ls + 11, 0.08)),
            );
        }
    }

    w.write_to_file(path).unwrap();
}

#[test]
fn qwen3_2507_config_forward_batch_parity_and_thread_determinism() {
    let dir = unique_temp_dir("qwen3_2507_parity");
    let path = dir.join("Qwen3-4B-Instruct-2507-Q4_K_M.gguf");
    write_synthetic_qwen3_gguf(
        &path,
        "qwen3",
        "Qwen3-4B-Instruct-2507",
        5_000_000.0,
        262_144,
        false,
        &[("general.version", "2507"), ("general.quantized_by", "Unsloth")],
        0x2507_0001,
    );

    // 1. Default context length must cap 262,144 -> 4096 for mobile-safe KV RAM.
    let gguf = GgufFile::open(&path).unwrap();
    let default_cfg = ModelConfig::from_gguf(&gguf, None).unwrap();
    assert_eq!(default_cfg.arch, ArchKind::Qwen3);
    assert_eq!(default_cfg.rope_style, RopeStyle::NeoX);
    assert_eq!(default_cfg.ffn_act, FfnActivation::SiLU);
    assert_eq!(default_cfg.n_head, 32);
    assert_eq!(default_cfg.n_head_kv, 8);
    assert_eq!(default_cfg.head_dim, 128);
    assert_eq!(default_cfg.q_dim(), 4096);
    assert_eq!(default_cfg.kv_dim(), 1024);
    assert!((default_cfg.rope_freq_base - 5_000_000.0).abs() < 1.0);
    assert!((default_cfg.rms_norm_eps - 1e-6).abs() < 1e-9);
    assert_eq!(default_cfg.max_ctx, 4096);

    // 2. forward_token vs forward_batch parity on mixed Q4_K / Q6_K + tied Q6_K lm_head.
    let mut eng_tok = PocketEngine::load(
        &path,
        EngineConfig {
            context_length: Some(128),
            threads: Some(1),
            prefetch_mmap: false,
        },
    )
    .unwrap();
    assert_eq!(eng_tok.kv_quant_mode(), "Q8_0");

    let seq: Vec<u32> = vec![10, 42, 73, 19, 88, 5, 120, 33, 64];
    for (pos, &tid) in seq.iter().enumerate() {
        eng_tok
            .eval_token(tid, pos, pos + 1 == seq.len())
            .unwrap();
    }
    let logits_tok = eng_tok.logits().to_vec();
    assert!(logits_tok.iter().all(|v| v.is_finite()));

    let mut eng_bat = PocketEngine::load(
        &path,
        EngineConfig {
            context_length: Some(128),
            threads: Some(1),
            prefetch_mmap: false,
        },
    )
    .unwrap();
    eng_bat.eval_batch(&seq, 0, true).unwrap();
    let logits_bat_1t = eng_bat.logits().to_vec();
    assert!(logits_bat_1t.iter().all(|v| v.is_finite()));

    let cos = cosine_sim(&logits_tok, &logits_bat_1t);
    assert!(
        cos >= 0.999,
        "Qwen3-2507 forward_token vs forward_batch logits diverged: cosine={cos:.6}"
    );

    // 3. Thread-count determinism: 1 thread vs 4 threads must produce bit-identical logits & greedy output.
    let params = SamplingParams {
        temperature: 0.0,
        max_tokens: 12,
        repeat_penalty: 1.0,
        ..SamplingParams::default()
    };
    eng_bat.reset_kv();
    let (gen_1t, st_1t) = eng_bat
        .generate_prompt("Hello Qwen3 2507!", false, &params, None, |_| {})
        .unwrap();
    assert!(st_1t.generated_tokens > 0);

    let mut eng_4t = PocketEngine::load(
        &path,
        EngineConfig {
            context_length: Some(128),
            threads: Some(4),
            prefetch_mmap: false,
        },
    )
    .unwrap();
    eng_4t.eval_batch(&seq, 0, true).unwrap();
    let logits_bat_4t = eng_4t.logits().to_vec();
    for (i, (&a, &b)) in logits_bat_1t.iter().zip(logits_bat_4t.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Qwen3-2507 logits differed between 1T and 4T at idx {i}: {a} vs {b}"
        );
    }

    eng_4t.reset_kv();
    let (gen_4t, _) = eng_4t
        .generate_prompt("Hello Qwen3 2507!", false, &params, None, |_| {})
        .unwrap();
    assert_eq!(
        gen_1t, gen_4t,
        "Qwen3-2507 greedy generation diverged between 1T and 4T"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn strict_architecture_gating_rejects_unknown_arch_even_with_standard_tensors() {
    let dir = unique_temp_dir("unknown_arch_reject");
    let path = dir.join("FutureModel-Q4_K_M.gguf");
    // Contains full conventional `blk.0.attn_q.weight` / `attn_k` / `attn_v` / `ffn_*` tensors,
    // which previously bypassed architecture validation via the silent Llama fallback!
    write_synthetic_qwen3_gguf(
        &path,
        "unknown_future_arch",
        "FutureModel-7B",
        1_000_000.0,
        32_768,
        false,
        &[],
        0xDEAD_BEEF,
    );

    let gguf = GgufFile::open(&path).unwrap();
    assert!(
        gguf.tensor_info("blk.0.attn_q.weight").is_some(),
        "test fixture must include standard blk.0.attn_q.weight tensor"
    );

    let cfg_err = ModelConfig::from_gguf(&gguf, Some(64))
        .expect_err("ModelConfig::from_gguf must reject unknown_future_arch instead of falling back to Llama");
    match &cfg_err {
        PocketError::UnsupportedArch(arch) => assert_eq!(arch, "unknown_future_arch"),
        other => panic!("expected PocketError::UnsupportedArch, got {other:?}"),
    }
    let cfg_msg = cfg_err.to_string().to_ascii_lowercase();
    assert!(
        cfg_msg.contains("unsupported architecture") && cfg_msg.contains("unknown_future_arch"),
        "unexpected error message: {cfg_err}"
    );

    let load_err = PocketEngine::load(
        &path,
        EngineConfig {
            context_length: Some(64),
            threads: Some(1),
            prefetch_mmap: false,
        },
    )
    .err()
    .expect("PocketEngine::load must reject unknown_future_arch");
    match &load_err {
        PocketError::UnsupportedArch(arch) => assert_eq!(arch, "unknown_future_arch"),
        other => panic!("expected PocketError::UnsupportedArch from PocketEngine::load, got {other:?}"),
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qwen3_2507_chatml_direct_non_thinking_format_and_stop_tokens() {
    let dir = unique_temp_dir("qwen3_2507_chatml");
    let path = dir.join("Qwen3-4B-Instruct-2507-Q4_K_M.gguf");
    write_synthetic_qwen3_gguf(
        &path,
        "qwen3",
        "Qwen3-4B-Instruct-2507",
        5_000_000.0,
        262_144,
        false,
        &[],
        0x2507_0002,
    );

    let gguf = GgufFile::open(&path).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();

    assert_eq!(tok.chat_template, ChatTemplate::ChatMl);
    assert_eq!(
        tok.bos_id, None,
        "Unsloth Qwen3-4B-Instruct-2507 GGUF omits bos_token_id"
    );
    assert!(!tok.add_bos);

    let (_, _, endoftext_id, im_start_id, im_end_id, think_id, end_think_id) =
        build_qwen3_byte_bpe_vocab();
    assert_eq!(tok.eos_id, im_end_id);
    assert!(tok.is_stop_token(im_end_id), "<|im_end|> must be a stop token");
    assert!(
        tok.is_stop_token(endoftext_id),
        "<|endoftext|> must be a stop token"
    );
    assert!(!tok.is_stop_token(im_start_id));
    assert!(!tok.is_stop_token(think_id));
    assert!(!tok.is_stop_token(end_think_id));

    let msgs = vec![
        ChatMessage {
            role: "system".into(),
            content: "You are Hako.".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "What is 2+2?".into(),
        },
    ];
    let formatted = tok.format_chat(&msgs);
    assert_eq!(
        formatted,
        "<|im_start|>system\nYou are Hako.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n"
    );
    assert!(
        !formatted.contains("<think>") && !formatted.contains("</think>"),
        "Qwen3-4B-Instruct-2507 prompt must use direct non-thinking ChatML without <think> tags"
    );

    let encoded = tok.encode(&formatted, tok.add_bos);
    assert_eq!(encoded.first().copied(), Some(im_start_id));
    assert_eq!(
        encoded.iter().filter(|&&id| id == im_start_id).count(),
        3,
        "expected 3 <|im_start|> control tokens"
    );
    assert_eq!(
        encoded.iter().filter(|&&id| id == im_end_id).count(),
        2,
        "expected 2 <|im_end|> control tokens"
    );
    // Control delimiters strip to empty on decode; <think>/<\/think> pass through if ever emitted.
    assert_eq!(tok.decode(&[im_start_id, im_end_id, endoftext_id]), "");
    assert_eq!(tok.decode(&[think_id, end_think_id]), "<think></think>");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn prefix_cache_strictly_isolated_between_qwen3_revisions() {
    let dir = unique_temp_dir("qwen3_kv_isolation");
    let kv_dir = dir.join("kv_cache");
    let orig_path = dir.join("Qwen3-4B-Q4_K_M.gguf");
    let rev2507_path = dir.join("Qwen3-4B-Instruct-2507-Q4_K_M.gguf");

    // Revision 1: Original Qwen3-4B (rope_theta = 1M, ctx = 40,960, seed A)
    write_synthetic_qwen3_gguf(
        &orig_path,
        "qwen3",
        "Qwen3 4B Instruct Awq",
        1_000_000.0,
        40_960,
        true,
        &[],
        0x1111_2222,
    );
    // Revision 2: Qwen3-4B-Instruct-2507 (rope_theta = 5M, ctx = 262,144, seed B, extra Unsloth metadata)
    write_synthetic_qwen3_gguf(
        &rev2507_path,
        "qwen3",
        "Qwen3-4B-Instruct-2507",
        5_000_000.0,
        262_144,
        false,
        &[
            ("general.version", "2507"),
            ("general.quantized_by", "Unsloth"),
            (
                "quantize.imatrix.dataset",
                "unsloth_calibration_Qwen3-4B-Instruct-2507.txt",
            ),
        ],
        0x3333_4444,
    );

    let cfg = EngineConfig {
        context_length: Some(128),
        threads: Some(2),
        prefetch_mmap: false,
    };
    let params = SamplingParams {
        temperature: 0.0,
        max_tokens: 10,
        repeat_penalty: 1.0,
        ..SamplingParams::default()
    };
    let sys = ChatMessage {
        role: "system".into(),
        content: "You are Hako, a private local assistant.".into(),
    };

    // 1. Populate disk KV prefix cache for original Qwen3-4B
    {
        let mut eng_orig = PocketEngine::load(&orig_path, cfg.clone()).unwrap();
        assert_eq!(eng_orig.set_kv_cache_dir(&kv_dir), 0);
        let (_, st) = eng_orig
            .generate_chat(
                &[
                    sys.clone(),
                    ChatMessage {
                        role: "user".into(),
                        content: "Warm original cache".into(),
                    },
                ],
                &params,
                None,
                |_| {},
            )
            .unwrap();
        assert_eq!(st.cached_prefix_tokens, 0);
    }

    // 2. Loading Qwen3-4B-Instruct-2507 against the SAME kv_cache_dir MUST be a cold miss (0 preloaded)
    {
        let mut eng_2507 = PocketEngine::load(&rev2507_path, cfg.clone()).unwrap();
        assert_eq!(
            eng_2507.set_kv_cache_dir(&kv_dir),
            0,
            "Qwen3-4B-Instruct-2507 must not reuse Qwen3-4B's disk KV cache"
        );
        let (_, st) = eng_2507
            .generate_chat(
                &[
                    sys.clone(),
                    ChatMessage {
                        role: "user".into(),
                        content: "Warm 2507 cache".into(),
                    },
                ],
                &params,
                None,
                |_| {},
            )
            .unwrap();
        assert_eq!(st.cached_prefix_tokens, 0);
    }

    // Verify both distinct HAKOKV01 cache files exist side-by-side
    let orig_kv_file = kv_dir.join("Qwen3-4B-Q4_K_M.gguf.Q8_0.hakokv");
    let rev2507_kv_file = kv_dir.join("Qwen3-4B-Instruct-2507-Q4_K_M.gguf.Q8_0.hakokv");
    assert!(orig_kv_file.is_file(), "missing {}", orig_kv_file.display());
    assert!(
        rev2507_kv_file.is_file(),
        "missing {}",
        rev2507_kv_file.display()
    );

    // 3. Cold reload both models against shared kv_cache_dir and verify exact parity with uncached runs
    let query = vec![
        sys.clone(),
        ChatMessage {
            role: "user".into(),
            content: "Compare revisions".into(),
        },
    ];

    let mut eng_orig_cached = PocketEngine::load(&orig_path, cfg.clone()).unwrap();
    let orig_preloaded = eng_orig_cached.set_kv_cache_dir(&kv_dir);
    assert!(orig_preloaded >= 4);
    let (orig_cached_txt, orig_cached_st) = eng_orig_cached
        .generate_chat(&query, &params, None, |_| {})
        .unwrap();
    assert_eq!(orig_cached_st.cached_prefix_tokens, orig_preloaded);

    let mut eng_orig_cold = PocketEngine::load(&orig_path, cfg.clone()).unwrap();
    let (orig_cold_txt, _) = eng_orig_cold
        .generate_chat(&query, &params, None, |_| {})
        .unwrap();
    assert_eq!(
        orig_cached_txt, orig_cold_txt,
        "original Qwen3-4B cached output diverged from cold boot"
    );

    let mut eng_2507_cached = PocketEngine::load(&rev2507_path, cfg.clone()).unwrap();
    let rev2507_preloaded = eng_2507_cached.set_kv_cache_dir(&kv_dir);
    assert!(rev2507_preloaded >= 4);
    let (rev2507_cached_txt, rev2507_cached_st) = eng_2507_cached
        .generate_chat(&query, &params, None, |_| {})
        .unwrap();
    assert_eq!(rev2507_cached_st.cached_prefix_tokens, rev2507_preloaded);

    let mut eng_2507_cold = PocketEngine::load(&rev2507_path, cfg).unwrap();
    let (rev2507_cold_txt, _) = eng_2507_cold
        .generate_chat(&query, &params, None, |_| {})
        .unwrap();
    assert_eq!(
        rev2507_cached_txt, rev2507_cold_txt,
        "Qwen3-4B-Instruct-2507 cached output diverged from cold boot"
    );

    // Ensure the two HAKOKV01 files have distinct serialized contents and distinct logits
    assert_ne!(
        std::fs::read(&orig_kv_file).unwrap(),
        std::fs::read(&rev2507_kv_file).unwrap(),
        "distinct Qwen3 revisions must not produce identical HAKOKV01 cache files"
    );
    let max_logit_diff = eng_orig_cached
        .logits()
        .iter()
        .zip(eng_2507_cached.logits().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_logit_diff > 0.05,
        "distinct Qwen3 revisions unexpectedly produced nearly identical logits (max_diff={max_logit_diff:.6})"
    );

    // 4. Even if someone manually copies original Qwen3-4B's .hakokv over 2507's path,
    // HAKOKV01 header fingerprinting (file_size mismatch) must reject it cleanly (0 preloaded).
    std::fs::copy(&orig_kv_file, &rev2507_kv_file).unwrap();
    let mut eng_2507_mismatch = PocketEngine::load(&rev2507_path, EngineConfig {
        context_length: Some(128),
        threads: Some(2),
        prefetch_mmap: false,
    })
    .unwrap();
    assert_eq!(
        eng_2507_mismatch.set_kv_cache_dir(&kv_dir),
        0,
        "HAKOKV01 fingerprint check must reject a cache file copied from the other Qwen3 revision"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
