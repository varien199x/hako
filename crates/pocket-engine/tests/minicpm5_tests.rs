use std::path::{Path, PathBuf};

use pocket_engine::error::PocketError;
use pocket_engine::gguf::{GgmlType, GgufFile, GgufWriter, WriterMeta};
use pocket_engine::minicpm5::{route_topk, MiniCpm5GatingFunc, MiniCpm5Model};
use pocket_engine::model::{KvPrefixSnapshot, KvQuantMode};
use pocket_engine::pool;
use pocket_engine::quant::{encode_f16, encode_f32, encode_q4_0, encode_q4_k, encode_q6_k, encode_q8_0};
use pocket_engine::simd::dot_f32;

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

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let dot = dot_f32(a, b);
    let na = dot_f32(a, a).sqrt();
    let nb = dot_f32(b, b).sqrt();
    dot / (na * nb).max(1e-12)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn encode_mat(vals: &[f32], q: GgmlType) -> Vec<u8> {
    match q {
        GgmlType::F32 => encode_f32(vals),
        GgmlType::F16 => encode_f16(vals),
        GgmlType::Q8_0 => encode_q8_0(vals),
        GgmlType::Q4_0 => encode_q4_0(vals),
        GgmlType::Q4K => encode_q4_k(vals),
        GgmlType::Q6K => encode_q6_k(vals),
        _ => encode_f32(vals),
    }
}

struct SyntheticMiniCpm5Spec {
    n_layer: usize,
    n_layer_dense_lead: usize,
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_ff_dense: usize,
    n_expert: usize,
    n_expert_used: usize,
    n_ff_exp: usize,
    n_expert_shared: usize,
    vocab_size: usize,
    weight_quant: GgmlType,
    down_quant: GgmlType,
    corrupt_shape_layer: Option<usize>,
}

impl Default for SyntheticMiniCpm5Spec {
    fn default() -> Self {
        // Multiples of 256 so Q4_K / Q6_K super-blocks are natively exercised!
        Self {
            n_layer: 3,            // layer 0 dense + layers 1, 2 sparse MoE + shared expert
            n_layer_dense_lead: 1, // matches real MiniCPM5-15B-A2.5B
            n_embd: 256,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 64,          // q_dim=256, kv_dim=128 (multiple of 32 for Q8_0 KV!)
            n_ff_dense: 512,
            n_expert: 8,
            n_expert_used: 3,
            n_ff_exp: 256,
            n_expert_shared: 1,
            vocab_size: 128,
            weight_quant: GgmlType::Q4K,
            down_quant: GgmlType::Q6K,
            corrupt_shape_layer: None,
        }
    }
}

fn write_synthetic_minicpm5_gguf(path: &Path, spec: &SyntheticMiniCpm5Spec) {
    let mut w = GgufWriter::new();
    w.add_meta("general.architecture", WriterMeta::Str("minicpm5_moe".into()));
    w.add_meta("general.name", WriterMeta::Str("MiniCPM5-Synthetic-Test".into()));
    w.add_meta("minicpm5_moe.block_count", WriterMeta::U32(spec.n_layer as u32));
    w.add_meta("minicpm5_moe.context_length", WriterMeta::U32(512));
    w.add_meta("minicpm5_moe.embedding_length", WriterMeta::U32(spec.n_embd as u32));
    w.add_meta("minicpm5_moe.feed_forward_length", WriterMeta::U32(spec.n_ff_dense as u32));
    w.add_meta("minicpm5_moe.attention.head_count", WriterMeta::U32(spec.n_head as u32));
    w.add_meta(
        "minicpm5_moe.attention.head_count_kv",
        WriterMeta::U32(spec.n_head_kv as u32),
    );
    w.add_meta("minicpm5_moe.attention.key_length", WriterMeta::U32(spec.head_dim as u32));
    w.add_meta("minicpm5_moe.attention.value_length", WriterMeta::U32(spec.head_dim as u32));
    w.add_meta("minicpm5_moe.rope.dimension_count", WriterMeta::U32(spec.head_dim as u32));
    w.add_meta("minicpm5_moe.rope.freq_base", WriterMeta::F32(5_000_000.0));
    w.add_meta("minicpm5_moe.attention.layer_norm_rms_epsilon", WriterMeta::F32(1e-6));
    w.add_meta("minicpm5_moe.leading_dense_block_count", WriterMeta::U32(spec.n_layer_dense_lead as u32));
    w.add_meta("minicpm5_moe.expert_count", WriterMeta::U32(spec.n_expert as u32));
    w.add_meta("minicpm5_moe.expert_used_count", WriterMeta::U32(spec.n_expert_used as u32));
    w.add_meta("minicpm5_moe.expert_feed_forward_length", WriterMeta::U32(spec.n_ff_exp as u32));
    w.add_meta("minicpm5_moe.expert_shared_count", WriterMeta::U32(spec.n_expert_shared as u32));
    w.add_meta("minicpm5_moe.expert_weights_norm", WriterMeta::Bool(true));
    w.add_meta("minicpm5_moe.expert_weights_scale", WriterMeta::F32(3.66));
    w.add_meta("minicpm5_moe.expert_gating_func", WriterMeta::U32(2));

    let q_dim = spec.n_head * spec.head_dim;
    let kv_dim = spec.n_head_kv * spec.head_dim;
    let n_ff_shexp = spec.n_ff_exp * spec.n_expert_shared;

    let mut seed = 0x51A5_C0DE_u64;
    let mut next_vec = |n: usize, scale: f32| -> Vec<f32> {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        det_vec(n, seed, scale)
    };

    let ones = vec![1.0f32; spec.n_embd];
    w.add_tensor(
        "token_embd.weight",
        &[spec.n_embd, spec.vocab_size],
        spec.weight_quant,
        encode_mat(&next_vec(spec.vocab_size * spec.n_embd, 0.25), spec.weight_quant),
    );
    w.add_tensor("output_norm.weight", &[spec.n_embd], GgmlType::F32, encode_f32(&ones));
    w.add_tensor(
        "output.weight",
        &[spec.n_embd, spec.vocab_size],
        spec.down_quant,
        encode_mat(&next_vec(spec.vocab_size * spec.n_embd, 0.20), spec.down_quant),
    );

    for l in 0..spec.n_layer {
        w.add_tensor(
            format!("blk.{l}.attn_norm.weight"),
            &[spec.n_embd],
            GgmlType::F32,
            encode_f32(&ones),
        );
        let q_rows = if spec.corrupt_shape_layer == Some(l) {
            q_dim / 2
        } else {
            q_dim
        };
        w.add_tensor(
            format!("blk.{l}.attn_q.weight"),
            &[spec.n_embd, q_rows],
            spec.weight_quant,
            encode_mat(&next_vec(q_rows * spec.n_embd, 0.12), spec.weight_quant),
        );
        w.add_tensor(
            format!("blk.{l}.attn_k.weight"),
            &[spec.n_embd, kv_dim],
            spec.weight_quant,
            encode_mat(&next_vec(kv_dim * spec.n_embd, 0.12), spec.weight_quant),
        );
        w.add_tensor(
            format!("blk.{l}.attn_v.weight"),
            &[spec.n_embd, kv_dim],
            spec.down_quant,
            encode_mat(&next_vec(kv_dim * spec.n_embd, 0.12), spec.down_quant),
        );
        w.add_tensor(
            format!("blk.{l}.attn_gate.weight"),
            &[spec.n_embd, q_dim],
            spec.weight_quant,
            encode_mat(&next_vec(q_dim * spec.n_embd, 0.15), spec.weight_quant),
        );
        w.add_tensor(
            format!("blk.{l}.attn_output.weight"),
            &[q_dim, spec.n_embd],
            spec.weight_quant,
            encode_mat(&next_vec(spec.n_embd * q_dim, 0.12), spec.weight_quant),
        );
        w.add_tensor(
            format!("blk.{l}.ffn_norm.weight"),
            &[spec.n_embd],
            GgmlType::F32,
            encode_f32(&ones),
        );

        if l < spec.n_layer_dense_lead {
            w.add_tensor(
                format!("blk.{l}.ffn_gate.weight"),
                &[spec.n_embd, spec.n_ff_dense],
                spec.weight_quant,
                encode_mat(&next_vec(spec.n_ff_dense * spec.n_embd, 0.12), spec.weight_quant),
            );
            w.add_tensor(
                format!("blk.{l}.ffn_up.weight"),
                &[spec.n_embd, spec.n_ff_dense],
                spec.weight_quant,
                encode_mat(&next_vec(spec.n_ff_dense * spec.n_embd, 0.12), spec.weight_quant),
            );
            w.add_tensor(
                format!("blk.{l}.ffn_down.weight"),
                &[spec.n_ff_dense, spec.n_embd],
                spec.down_quant,
                encode_mat(&next_vec(spec.n_embd * spec.n_ff_dense, 0.12), spec.down_quant),
            );
        } else {
            w.add_tensor(
                format!("blk.{l}.ffn_gate_inp.weight"),
                &[spec.n_embd, spec.n_expert],
                GgmlType::F32,
                encode_f32(&next_vec(spec.n_expert * spec.n_embd, 0.25)),
            );
            w.add_tensor(
                format!("blk.{l}.exp_probs_b.bias"),
                &[spec.n_expert],
                GgmlType::F32,
                encode_f32(&next_vec(spec.n_expert, 0.08)),
            );
            w.add_tensor(
                format!("blk.{l}.ffn_gate_exps.weight"),
                &[spec.n_embd, spec.n_ff_exp, spec.n_expert],
                spec.weight_quant,
                encode_mat(
                    &next_vec(spec.n_expert * spec.n_ff_exp * spec.n_embd, 0.12),
                    spec.weight_quant,
                ),
            );
            w.add_tensor(
                format!("blk.{l}.ffn_up_exps.weight"),
                &[spec.n_embd, spec.n_ff_exp, spec.n_expert],
                spec.weight_quant,
                encode_mat(
                    &next_vec(spec.n_expert * spec.n_ff_exp * spec.n_embd, 0.12),
                    spec.weight_quant,
                ),
            );
            w.add_tensor(
                format!("blk.{l}.ffn_down_exps.weight"),
                &[spec.n_ff_exp, spec.n_embd, spec.n_expert],
                spec.down_quant,
                encode_mat(
                    &next_vec(spec.n_expert * spec.n_embd * spec.n_ff_exp, 0.12),
                    spec.down_quant,
                ),
            );
            if n_ff_shexp > 0 {
                w.add_tensor(
                    format!("blk.{l}.ffn_gate_shexp.weight"),
                    &[spec.n_embd, n_ff_shexp],
                    spec.weight_quant,
                    encode_mat(&next_vec(n_ff_shexp * spec.n_embd, 0.12), spec.weight_quant),
                );
                w.add_tensor(
                    format!("blk.{l}.ffn_up_shexp.weight"),
                    &[spec.n_embd, n_ff_shexp],
                    spec.weight_quant,
                    encode_mat(&next_vec(n_ff_shexp * spec.n_embd, 0.12), spec.weight_quant),
                );
                w.add_tensor(
                    format!("blk.{l}.ffn_down_shexp.weight"),
                    &[n_ff_shexp, spec.n_embd],
                    spec.down_quant,
                    encode_mat(&next_vec(spec.n_embd * n_ff_shexp, 0.12), spec.down_quant),
                );
            }
        }
    }

    w.write_to_file(path).expect("write synthetic minicpm5 gguf");
}

fn temp_gguf_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "pocketrs_minicpm5_test_{}_{}.gguf",
        tag,
        std::process::id()
    ))
}

#[test]
fn minicpm5_load_and_shape_validation() {
    let ok_path = temp_gguf_path("valid");
    let spec = SyntheticMiniCpm5Spec::default();
    write_synthetic_minicpm5_gguf(&ok_path, &spec);

    let gguf = GgufFile::open(&ok_path).expect("open valid gguf");
    let model = MiniCpm5Model::from_gguf(&gguf, Some(128)).expect("load valid MiniCPM5");
    assert_eq!(model.info().arch_name, "minicpm5_moe");
    assert_eq!(model.info().n_layer, 3);
    assert_eq!(model.info().n_layer_dense_lead, 1);
    assert_eq!(model.info().n_expert, 8);
    assert_eq!(model.info().n_expert_used, 3);
    assert_eq!(model.info().n_ff_shexp, 256);
    assert!((model.info().expert_weights_scale - 3.66).abs() < 1e-5);
    assert_eq!(model.info().expert_gating_func, MiniCpm5GatingFunc::Sigmoid);
    let _ = std::fs::remove_file(&ok_path);

    // Corrupt shape must return a clean ShapeMismatch error instead of panicking.
    let bad_path = temp_gguf_path("bad_shape");
    let bad_spec = SyntheticMiniCpm5Spec {
        corrupt_shape_layer: Some(1),
        ..Default::default()
    };
    write_synthetic_minicpm5_gguf(&bad_path, &bad_spec);
    let bad_gguf = GgufFile::open(&bad_path).expect("open bad-shape gguf");
    let err = match MiniCpm5Model::from_gguf(&bad_gguf, Some(128)) {
        Ok(_) => panic!("expected ShapeMismatch error for corrupted attn_q shape"),
        Err(e) => e,
    };
    assert!(
        matches!(err, PocketError::ShapeMismatch { .. }),
        "expected ShapeMismatch, got {err:?}"
    );
    let _ = std::fs::remove_file(&bad_path);
}

#[test]
fn minicpm5_single_token_vs_batched_parity() {
    for (w_q, d_q) in [
        (GgmlType::F32, GgmlType::F32),
        (GgmlType::Q4K, GgmlType::Q6K),
    ] {
        let path = temp_gguf_path(&format!("parity_{}_{}", w_q.name(), d_q.name()));
        let spec = SyntheticMiniCpm5Spec {
            weight_quant: w_q,
            down_quant: d_q,
            ..Default::default()
        };
        write_synthetic_minicpm5_gguf(&path, &spec);

        let gguf = GgufFile::open(&path).unwrap();
        let model = MiniCpm5Model::from_gguf(&gguf, Some(128)).unwrap();
        let tokens: [u32; 7] = [3, 17, 42, 5, 91, 12, 64];
        let vocab = model.info().vocab_size;

        // 1. Sequential single-token forward pass
        let mut kv_seq = model.new_kv_cache_with_mode(KvQuantMode::F16);
        let mut st_seq = model.new_state();
        let mut logits_seq_all = vec![0.0f32; tokens.len() * vocab];
        for (i, &tok) in tokens.iter().enumerate() {
            model
                .forward_token(
                    &gguf,
                    tok,
                    i,
                    &mut kv_seq,
                    &mut st_seq,
                    Some(&mut logits_seq_all[i * vocab..(i + 1) * vocab]),
                )
                .unwrap();
        }
        assert_eq!(model.current_pos(&kv_seq), tokens.len());

        // 2. Batched forward pass (last logits)
        let mut kv_bat = model.new_kv_cache_with_mode(KvQuantMode::F16);
        let mut st_bat = model.new_state();
        let mut logits_bat_last = vec![0.0f32; vocab];
        model
            .forward_batch(&gguf, &tokens, 0, &mut kv_bat, &mut st_bat, Some(&mut logits_bat_last))
            .unwrap();
        assert_eq!(model.current_pos(&kv_bat), tokens.len());

        // 3. Batched forward pass (all logits)
        let mut kv_all = model.new_kv_cache_with_mode(KvQuantMode::F16);
        let mut st_all = model.new_state();
        let mut logits_bat_all = vec![0.0f32; tokens.len() * vocab];
        model
            .forward_batch_logits(&gguf, &tokens, 0, &mut kv_all, &mut st_all, &mut logits_bat_all)
            .unwrap();

        let last_seq = &logits_seq_all[(tokens.len() - 1) * vocab..];
        assert!(logits_bat_last.iter().all(|v| v.is_finite()));
        let cos_last = cosine_sim(last_seq, &logits_bat_last);
        let diff_last = max_abs_diff(last_seq, &logits_bat_last);
        assert!(
            cos_last > 0.99999 && diff_last < 1e-3,
            "single vs batched last-logit mismatch ({}/{}): cos={cos_last:.6} max_diff={diff_last:.6}",
            w_q.name(),
            d_q.name()
        );

        for pos in 0..tokens.len() {
            let a = &logits_seq_all[pos * vocab..(pos + 1) * vocab];
            let b = &logits_bat_all[pos * vocab..(pos + 1) * vocab];
            let cos = cosine_sim(a, b);
            let diff = max_abs_diff(a, b);
            assert!(
                cos > 0.99999 && diff < 1e-3,
                "single vs batched all-logits mismatch at pos={pos} ({}/{}): cos={cos:.6} max_diff={diff:.6}",
                w_q.name(),
                d_q.name()
            );
        }

        // Also verify continuation decode after batched prefill matches sequential decode!
        let mut next_seq = vec![0.0f32; vocab];
        let mut next_bat = vec![0.0f32; vocab];
        model
            .forward_token(&gguf, 77, tokens.len(), &mut kv_seq, &mut st_seq, Some(&mut next_seq))
            .unwrap();
        model
            .forward_token(&gguf, 77, tokens.len(), &mut kv_bat, &mut st_bat, Some(&mut next_bat))
            .unwrap();
        assert!(
            cosine_sim(&next_seq, &next_bat) > 0.99999 && max_abs_diff(&next_seq, &next_bat) < 1e-3,
            "post-prefill continuation diverged"
        );

        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn minicpm5_determinism_across_thread_counts() {
    let path = temp_gguf_path("threads");
    write_synthetic_minicpm5_gguf(&path, &SyntheticMiniCpm5Spec::default());

    let gguf = GgufFile::open(&path).unwrap();
    let model = MiniCpm5Model::from_gguf(&gguf, Some(128)).unwrap();
    let tokens: [u32; 6] = [1, 14, 29, 55, 8, 100];
    let vocab = model.info().vocab_size;

    let run_with_threads = |n_threads: usize| -> (Vec<f32>, Vec<f32>) {
        pool::configure(n_threads);
        let mut kv = model.new_kv_cache();
        let mut st = model.new_state();
        let mut prefill_logits = vec![0.0f32; vocab];
        model
            .forward_batch(&gguf, &tokens, 0, &mut kv, &mut st, Some(&mut prefill_logits))
            .unwrap();
        let mut decode_logits = vec![0.0f32; vocab];
        model
            .forward_token(&gguf, 33, tokens.len(), &mut kv, &mut st, Some(&mut decode_logits))
            .unwrap();
        (prefill_logits, decode_logits)
    };

    let (p1, d1) = run_with_threads(1);
    let (p4, d4) = run_with_threads(4);

    assert_eq!(
        max_abs_diff(&p1, &p4),
        0.0,
        "batched prefill logits not bit-exact across 1 vs 4 threads"
    );
    assert_eq!(
        max_abs_diff(&d1, &d4),
        0.0,
        "single-token decode logits not bit-exact across 1 vs 4 threads"
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn minicpm5_q8_0_vs_f16_kv_cache_parity() {
    let path = temp_gguf_path("kv_q8_vs_f16");
    write_synthetic_minicpm5_gguf(&path, &SyntheticMiniCpm5Spec::default());

    let gguf = GgufFile::open(&path).unwrap();
    let model = MiniCpm5Model::from_gguf(&gguf, Some(128)).unwrap();
    let tokens: [u32; 10] = [2, 9, 18, 27, 36, 45, 54, 63, 72, 81];
    let vocab = model.info().vocab_size;

    let mut kv_f16 = model.new_kv_cache_with_mode(KvQuantMode::F16);
    let mut kv_q8 = model.new_kv_cache_with_mode(KvQuantMode::Q8_0);
    assert_eq!(kv_f16.quant_mode(), KvQuantMode::F16);
    assert_eq!(kv_q8.quant_mode(), KvQuantMode::Q8_0);
    assert!(model.kv_cache_bytes(&kv_q8) < model.kv_cache_bytes(&kv_f16));

    let mut st_f16 = model.new_state();
    let mut st_q8 = model.new_state();
    let mut lo_f16 = vec![0.0f32; vocab];
    let mut lo_q8 = vec![0.0f32; vocab];

    model
        .forward_batch(&gguf, &tokens, 0, &mut kv_f16, &mut st_f16, Some(&mut lo_f16))
        .unwrap();
    model
        .forward_batch(&gguf, &tokens, 0, &mut kv_q8, &mut st_q8, Some(&mut lo_q8))
        .unwrap();

    // Decode 2 additional tokens so cached K/V entries are heavily attended to.
    for (step, &tok) in [11u32, 99u32].iter().enumerate() {
        model
            .forward_token(&gguf, tok, tokens.len() + step, &mut kv_f16, &mut st_f16, Some(&mut lo_f16))
            .unwrap();
        model
            .forward_token(&gguf, tok, tokens.len() + step, &mut kv_q8, &mut st_q8, Some(&mut lo_q8))
            .unwrap();
    }

    let cos = cosine_sim(&lo_f16, &lo_q8);
    assert!(
        cos > 0.999,
        "Q8_0 vs F16 KV cache cosine similarity too low: {cos:.6}"
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn minicpm5_snapshot_restore_exact_match() {
    let path = temp_gguf_path("snapshot");
    write_synthetic_minicpm5_gguf(&path, &SyntheticMiniCpm5Spec::default());

    let gguf = GgufFile::open(&path).unwrap();
    let model = MiniCpm5Model::from_gguf(&gguf, Some(128)).unwrap();
    let prefix: [u32; 5] = [0, 12, 34, 56, 78];
    let suffix: [u32; 3] = [90, 21, 43];
    let vocab = model.info().vocab_size;

    let mut kv = model.new_kv_cache();
    let mut st = model.new_state();

    // 1. Prefill prefix and capture snapshot (also verify binary round-trip for HAKOKV01 persistence!)
    model
        .forward_batch(&gguf, &prefix, 0, &mut kv, &mut st, None)
        .unwrap();
    assert_eq!(model.current_pos(&kv), prefix.len());
    let snap = model
        .snapshot_prefix(&kv, prefix.len())
        .expect("snapshot prefix");

    let mut serialized = Vec::new();
    snap.write_to(&mut serialized).expect("serialize snapshot");
    let snap_rt = KvPrefixSnapshot::read_from(&mut serialized.as_slice())
        .expect("deserialize snapshot");

    // 2. Continue with suffix from live KV
    let mut logits_live = vec![0.0f32; vocab];
    for (i, &tok) in suffix.iter().enumerate() {
        model
            .forward_token(
                &gguf,
                tok,
                prefix.len() + i,
                &mut kv,
                &mut st,
                Some(&mut logits_live),
            )
            .unwrap();
    }

    // 3. Reset KV, overwrite slots with unrelated tokens, reset again, then restore snapshot!
    model.reset_kv(&mut kv);
    assert_eq!(model.current_pos(&kv), 0);
    model
        .forward_batch(&gguf, &[111, 112, 113, 114, 115], 0, &mut kv, &mut st, None)
        .unwrap();
    model.reset_kv(&mut kv);
    assert!(model.restore_prefix(&mut kv, &snap_rt));
    assert_eq!(model.current_pos(&kv), prefix.len());

    // 4. Re-run suffix — logits MUST be bit-exact identical to live run!
    let mut logits_restored = vec![0.0f32; vocab];
    for (i, &tok) in suffix.iter().enumerate() {
        model
            .forward_token(
                &gguf,
                tok,
                prefix.len() + i,
                &mut kv,
                &mut st,
                Some(&mut logits_restored),
            )
            .unwrap();
    }

    assert_eq!(
        logits_live, logits_restored,
        "snapshot/restore did not produce bit-exact identical logits"
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn minicpm5_routing_math_matches_pytorch_reference() {
    // Reference check against `MiniCPM5MoeTopkRouter.forward` (`modeling_minicpm5_moe.py` L258-279):
    //   scores = sigmoid(logits)
    //   scores_for_choice = scores + e_score_correction_bias
    //   topk_idx = topk(scores_for_choice, k=3)
    //   topk_w = scores[topk_idx]   # UNBIASED!
    //   topk_w = (topk_w / (sum(topk_w) + 1e-20)) * 3.66
    let logits = [0.2f32, -1.5, 0.8, 0.0, 2.0, -0.3];
    // Give expert 1 a huge positive bias so it gets SELECTED despite low raw logit (-1.5),
    // verifying bias affects selection ONLY and does NOT contaminate the final combination weight!
    let bias = [0.0f32, 0.90, 0.0, 0.10, -0.50, 0.0];

    let scores: Vec<f32> = logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
    // Manual check of scores + bias:
    // e0: sig(0.2)=0.549834, sel=0.549834
    // e1: sig(-1.5)=0.1824255, sel=1.0824255  <-- #1 selected!
    // e2: sig(0.8)=0.6899745, sel=0.6899745   <-- #2 selected!
    // e3: sig(0.0)=0.5000000, sel=0.6000000   <-- #3 selected!
    // e4: sig(2.0)=0.8807971, sel=0.3807971   (pushed out by negative bias -0.50)
    // e5: sig(-0.3)=0.4255575, sel=0.4255575

    let mut out_idx = [0usize; 3];
    let mut out_sel = [0.0f32; 3];
    let mut out_w = [0.0f32; 3];
    route_topk(
        &logits,
        Some(&bias),
        3,
        MiniCpm5GatingFunc::Sigmoid,
        true,
        3.66,
        &mut out_idx,
        &mut out_sel,
        &mut out_w,
    );

    assert_eq!(out_idx, [1, 2, 3]);

    // Expected weights from UNBIASED scores[1], scores[2], scores[3]
    let raw_sum = scores[1] + scores[2] + scores[3] + 1e-20;
    let exp_w = [
        scores[1] / raw_sum * 3.66,
        scores[2] / raw_sum * 3.66,
        scores[3] / raw_sum * 3.66,
    ];
    for j in 0..3 {
        assert!(
            (out_w[j] - exp_w[j]).abs() < 1e-6,
            "weight[{j}] mismatch: got {}, expected {}",
            out_w[j],
            exp_w[j]
        );
    }
    let total_w: f32 = out_w.iter().sum();
    assert!((total_w - 3.66).abs() < 1e-5, "sum of weights should equal 3.66, got {total_w}");
}

#[test]
fn minicpm5_end_to_end_matches_independent_f32_reference() {
    // Independent pure-FP32 PyTorch-equivalent reference over a 2-layer F32 fixture
    // (layer 0 dense + layer 1 MoE+shared) to verify every single equation:
    // RMSNorm, Q/K/V/gate, NeoX split-half RoPE (theta=5e6), causal GQA, sigmoid gate BEFORE o_proj,
    // dense SwiGLU, auxiliary-loss-free sigmoid router + unbiased normalized weights * 3.66,
    // shared expert addition, and final norm + lm_head.
    let spec = SyntheticMiniCpm5Spec {
        n_layer: 2,
        n_layer_dense_lead: 1,
        n_embd: 64,
        n_head: 4,
        n_head_kv: 2,
        head_dim: 16,
        n_ff_dense: 128,
        n_expert: 6,
        n_expert_used: 2,
        n_ff_exp: 64,
        n_expert_shared: 1,
        vocab_size: 32,
        weight_quant: GgmlType::F32,
        down_quant: GgmlType::F32,
        corrupt_shape_layer: None,
    };
    let path = temp_gguf_path("f32_ref");
    write_synthetic_minicpm5_gguf(&path, &spec);

    let gguf = GgufFile::open(&path).unwrap();
    let model = MiniCpm5Model::from_gguf(&gguf, Some(64)).unwrap();

    let read_f32 = |name: &str| -> Vec<f32> {
        let (_, bytes) = gguf.require_tensor(name).unwrap();
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let matvec_ref = |w: &[f32], nrows: usize, ncols: usize, x: &[f32]| -> Vec<f32> {
        (0..nrows)
            .map(|r| dot_f32(&w[r * ncols..(r + 1) * ncols], x))
            .collect()
    };
    let rms_ref = |x: &[f32], w: &[f32], eps: f32| -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        x.iter().zip(w.iter()).map(|(v, g)| v * inv * g).collect()
    };
    let rope_neox_ref = |v: &mut [f32], n_h: usize, hd: usize, pos: usize| {
        let half = hd / 2;
        for h in 0..n_h {
            for i in 0..half {
                let freq = 1.0 / (5_000_000.0f64).powf((2 * i) as f64 / hd as f64);
                let th = (pos as f64) * freq;
                let c = th.cos() as f32;
                let s = th.sin() as f32;
                let a = v[h * hd + i];
                let b = v[h * hd + i + half];
                v[h * hd + i] = a * c - b * s;
                v[h * hd + i + half] = a * s + b * c;
            }
        }
    };
    let silu = |x: f32| x / (1.0 + (-x).exp());

    let tokens = [4u32, 19u32, 7u32];
    let n_embd = spec.n_embd;
    let q_dim = spec.n_head * spec.head_dim;
    let kv_dim = spec.n_head_kv * spec.head_dim;
    let tok_embd = read_f32("token_embd.weight");
    let out_norm = read_f32("output_norm.weight");
    let out_w = read_f32("output.weight");

    let mut k_cache = vec![vec![vec![0.0f32; kv_dim]; tokens.len()]; spec.n_layer];
    let mut v_cache = vec![vec![vec![0.0f32; kv_dim]; tokens.len()]; spec.n_layer];
    let mut ref_logits = Vec::new();

    for (pos, &tok) in tokens.iter().enumerate() {
        let mut x = tok_embd[(tok as usize) * n_embd..(tok as usize + 1) * n_embd].to_vec();
        for l in 0..spec.n_layer {
            let xn = rms_ref(&x, &read_f32(&format!("blk.{l}.attn_norm.weight")), 1e-6);
            let mut q = matvec_ref(&read_f32(&format!("blk.{l}.attn_q.weight")), q_dim, n_embd, &xn);
            let mut k = matvec_ref(&read_f32(&format!("blk.{l}.attn_k.weight")), kv_dim, n_embd, &xn);
            let v = matvec_ref(&read_f32(&format!("blk.{l}.attn_v.weight")), kv_dim, n_embd, &xn);
            let g = matvec_ref(&read_f32(&format!("blk.{l}.attn_gate.weight")), q_dim, n_embd, &xn);

            rope_neox_ref(&mut q, spec.n_head, spec.head_dim, pos);
            rope_neox_ref(&mut k, spec.n_head_kv, spec.head_dim, pos);
            k_cache[l][pos] = k;
            v_cache[l][pos] = v;

            let mut att = vec![0.0f32; q_dim];
            let gqa = spec.n_head / spec.n_head_kv;
            let scale = 1.0 / (spec.head_dim as f32).sqrt();
            for h in 0..spec.n_head {
                let kvh = h / gqa;
                let qh = &q[h * spec.head_dim..(h + 1) * spec.head_dim];
                let mut scores: Vec<f32> = (0..=pos)
                    .map(|p| {
                        let kh = &k_cache[l][p][kvh * spec.head_dim..(kvh + 1) * spec.head_dim];
                        dot_f32(qh, kh) * scale
                    })
                    .collect();
                let ms = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|&s| (s - ms).exp()).collect();
                let se: f32 = exps.iter().sum();
                for p in 0..=pos {
                    let w = exps[p] / se;
                    let vh = &v_cache[l][p][kvh * spec.head_dim..(kvh + 1) * spec.head_dim];
                    for d in 0..spec.head_dim {
                        att[h * spec.head_dim + d] += w * vh[d];
                    }
                }
                let _ = &mut scores;
            }
            // Gated attention BEFORE o_proj
            for i in 0..q_dim {
                att[i] *= 1.0 / (1.0 + (-g[i]).exp());
            }
            let ao = matvec_ref(&read_f32(&format!("blk.{l}.attn_output.weight")), n_embd, q_dim, &att);
            for i in 0..n_embd {
                x[i] += ao[i];
            }

            let fn_in = rms_ref(&x, &read_f32(&format!("blk.{l}.ffn_norm.weight")), 1e-6);
            let ffn_out = if l < spec.n_layer_dense_lead {
                let fg = matvec_ref(&read_f32(&format!("blk.{l}.ffn_gate.weight")), spec.n_ff_dense, n_embd, &fn_in);
                let fu = matvec_ref(&read_f32(&format!("blk.{l}.ffn_up.weight")), spec.n_ff_dense, n_embd, &fn_in);
                let h: Vec<f32> = fg.iter().zip(fu.iter()).map(|(&a, &b)| silu(a) * b).collect();
                matvec_ref(&read_f32(&format!("blk.{l}.ffn_down.weight")), n_embd, spec.n_ff_dense, &h)
            } else {
                let rlog = matvec_ref(&read_f32(&format!("blk.{l}.ffn_gate_inp.weight")), spec.n_expert, n_embd, &fn_in);
                let bias = read_f32(&format!("blk.{l}.exp_probs_b.bias"));
                let mut idx = vec![0usize; spec.n_expert_used];
                let mut sel = vec![0.0f32; spec.n_expert_used];
                let mut wts = vec![0.0f32; spec.n_expert_used];
                route_topk(
                    &rlog,
                    Some(&bias),
                    spec.n_expert_used,
                    MiniCpm5GatingFunc::Sigmoid,
                    true,
                    3.66,
                    &mut idx,
                    &mut sel,
                    &mut wts,
                );
                let g_all = read_f32(&format!("blk.{l}.ffn_gate_exps.weight"));
                let u_all = read_f32(&format!("blk.{l}.ffn_up_exps.weight"));
                let d_all = read_f32(&format!("blk.{l}.ffn_down_exps.weight"));
                let mut acc = vec![0.0f32; n_embd];
                for j in 0..spec.n_expert_used {
                    let e = idx[j];
                    let ge = &g_all[e * spec.n_ff_exp * n_embd..(e + 1) * spec.n_ff_exp * n_embd];
                    let ue = &u_all[e * spec.n_ff_exp * n_embd..(e + 1) * spec.n_ff_exp * n_embd];
                    let de = &d_all[e * n_embd * spec.n_ff_exp..(e + 1) * n_embd * spec.n_ff_exp];
                    let fg = matvec_ref(ge, spec.n_ff_exp, n_embd, &fn_in);
                    let fu = matvec_ref(ue, spec.n_ff_exp, n_embd, &fn_in);
                    let h: Vec<f32> = fg.iter().zip(fu.iter()).map(|(&a, &b)| silu(a) * b).collect();
                    let out = matvec_ref(de, n_embd, spec.n_ff_exp, &h);
                    for i in 0..n_embd {
                        acc[i] += wts[j] * out[i];
                    }
                }
                let sg = matvec_ref(&read_f32(&format!("blk.{l}.ffn_gate_shexp.weight")), spec.n_ff_exp, n_embd, &fn_in);
                let su = matvec_ref(&read_f32(&format!("blk.{l}.ffn_up_shexp.weight")), spec.n_ff_exp, n_embd, &fn_in);
                let sh: Vec<f32> = sg.iter().zip(su.iter()).map(|(&a, &b)| silu(a) * b).collect();
                let so = matvec_ref(&read_f32(&format!("blk.{l}.ffn_down_shexp.weight")), n_embd, spec.n_ff_exp, &sh);
                for i in 0..n_embd {
                    acc[i] += so[i];
                }
                acc
            };
            for i in 0..n_embd {
                x[i] += ffn_out[i];
            }
        }
        let xn = rms_ref(&x, &out_norm, 1e-6);
        ref_logits = matvec_ref(&out_w, spec.vocab_size, n_embd, &xn);
    }

    // Compare against MiniCpm5Model (F16 KV cache introduces ~1e-3 f16 rounding on K/V)
    let mut kv = model.new_kv_cache_with_mode(KvQuantMode::F16);
    let mut st = model.new_state();
    let mut got_logits = vec![0.0f32; spec.vocab_size];
    model
        .forward_batch(&gguf, &tokens, 0, &mut kv, &mut st, Some(&mut got_logits))
        .unwrap();

    let cos = cosine_sim(&ref_logits, &got_logits);
    let diff = max_abs_diff(&ref_logits, &got_logits);
    assert!(
        cos > 0.99999 && diff < 2e-3,
        "MiniCpm5Model diverged from independent PyTorch-equivalent F32 reference: cos={cos:.7} max_diff={diff:.6}"
    );

    let _ = std::fs::remove_file(&path);
}
