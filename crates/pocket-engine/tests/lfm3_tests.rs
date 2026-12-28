use std::io::Cursor;
use std::path::{Path, PathBuf};

use pocket_engine::error::PocketError;
use pocket_engine::gguf::{GgmlType, GgufFile, GgufWriter, WriterMeta};
use pocket_engine::lfm3::{Lfm3LayerKind, Lfm3Model, Lfm3PrefixSnapshot, Lfm3State};
use pocket_engine::model::{KvCache, KvQuantMode};
use pocket_engine::pool;
use pocket_engine::quant::{encode_f32, encode_q4_0, encode_q6_k};

struct SyntheticLfm3Spec {
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_head_kv: usize,
    vocab_size: usize,
    conv_l_cache: usize,
    swa_window: usize,
    layer_kinds: Vec<Lfm3LayerKind>,
    quant: GgmlType,
    embd_quant: GgmlType,
    include_rope_freqs: bool,
    rope_freq_base_full: f32,
    corrupt_shape_layer: Option<usize>,
}

fn encode_weights(vals: &[f32], q: GgmlType) -> Vec<u8> {
    match q {
        GgmlType::F32 => encode_f32(vals),
        GgmlType::Q4_0 => encode_q4_0(vals),
        GgmlType::Q6K => encode_q6_k(vals),
        _ => encode_f32(vals),
    }
}

fn write_synthetic_lfm3_gguf(path: &Path, spec: &SyntheticLfm3Spec) {
    let n_layer = spec.layer_kinds.len();
    let head_dim = spec.n_embd / spec.n_head;
    let kv_dim = spec.n_head_kv * head_dim;

    let mut writer = GgufWriter::new();
    writer.add_meta("general.architecture", WriterMeta::Str("lfm3".into()));
    writer.add_meta("general.name", WriterMeta::Str("LFM3-Synthetic-Test".into()));
    writer.add_meta("lfm3.block_count", WriterMeta::U32(n_layer as u32));
    writer.add_meta("lfm3.context_length", WriterMeta::U32(512));
    writer.add_meta("lfm3.embedding_length", WriterMeta::U32(spec.n_embd as u32));
    writer.add_meta("lfm3.feed_forward_length", WriterMeta::U32(spec.n_ff as u32));
    writer.add_meta(
        "lfm3.attention.head_count",
        WriterMeta::U32(spec.n_head as u32),
    );
    let kv_arr: Vec<i32> = spec
        .layer_kinds
        .iter()
        .map(|k| match k {
            Lfm3LayerKind::ShortConv => 0,
            Lfm3LayerKind::SlidingAttention | Lfm3LayerKind::FullAttention => spec.n_head_kv as i32,
        })
        .collect();
    writer.add_meta("lfm3.attention.head_count_kv", WriterMeta::I32Array(kv_arr));
    let swa_arr: Vec<i32> = spec
        .layer_kinds
        .iter()
        .map(|k| i32::from(*k == Lfm3LayerKind::SlidingAttention))
        .collect();
    writer.add_meta(
        "lfm3.attention.sliding_window_pattern",
        WriterMeta::I32Array(swa_arr),
    );
    writer.add_meta(
        "lfm3.attention.sliding_window",
        WriterMeta::U32(spec.swa_window as u32),
    );
    writer.add_meta("lfm3.attention.key_length", WriterMeta::U32(head_dim as u32));
    writer.add_meta(
        "lfm3.attention.value_length",
        WriterMeta::U32(head_dim as u32),
    );
    writer.add_meta("lfm3.rope.dimension_count", WriterMeta::U32(head_dim as u32));
    writer.add_meta("lfm3.rope.freq_base", WriterMeta::F32(spec.rope_freq_base_full));
    writer.add_meta("lfm3.rope.freq_base_swa", WriterMeta::F32(10_000.0));
    writer.add_meta("lfm3.attention.layer_norm_rms_epsilon", WriterMeta::F32(1e-5));
    writer.add_meta(
        "lfm3.shortconv.l_cache",
        WriterMeta::U32(spec.conv_l_cache as u32),
    );

    // Deterministic LCG weights
    let mut seed = 0x517C_C1B7_2722_0A95u64;
    let mut next_vec = |n: usize, scale: f32| -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let f = (((seed >> 32) as i32) as f32) / (i32::MAX as f32);
            v.push(f * scale);
        }
        v
    };

    // Tied token embeddings (no output.weight, matching real LFM3-1.7B-QAD-Q4_0.gguf)
    writer.add_tensor(
        "token_embd.weight",
        &[spec.n_embd, spec.vocab_size],
        spec.embd_quant,
        encode_weights(&next_vec(spec.vocab_size * spec.n_embd, 0.3), spec.embd_quant),
    );
    writer.add_tensor(
        "output_norm.weight",
        &[spec.n_embd],
        GgmlType::F32,
        encode_f32(&vec![1.0f32; spec.n_embd]),
    );
    if spec.include_rope_freqs {
        let half = head_dim / 2;
        let mut rf = vec![1.0f32; half];
        for v in rf.iter_mut().skip(half / 2) {
            *v = 1e30;
        }
        writer.add_tensor("rope_freqs.weight", &[half], GgmlType::F32, encode_f32(&rf));
    }

    let ones_embd = vec![1.0f32; spec.n_embd];
    let ones_head = vec![1.0f32; head_dim];

    for (l, &kind) in spec.layer_kinds.iter().enumerate() {
        writer.add_tensor(
            format!("blk.{l}.attn_norm.weight"),
            &[spec.n_embd],
            GgmlType::F32,
            encode_f32(&ones_embd),
        );
        writer.add_tensor(
            format!("blk.{l}.post_attention_norm.weight"),
            &[spec.n_embd],
            GgmlType::F32,
            encode_f32(&ones_embd),
        );
        writer.add_tensor(
            format!("blk.{l}.ffn_norm.weight"),
            &[spec.n_embd],
            GgmlType::F32,
            encode_f32(&ones_embd),
        );
        writer.add_tensor(
            format!("blk.{l}.post_ffw_norm.weight"),
            &[spec.n_embd],
            GgmlType::F32,
            encode_f32(&ones_embd),
        );
        writer.add_tensor(
            format!("blk.{l}.ffn_gate.weight"),
            &[spec.n_embd, spec.n_ff],
            spec.quant,
            encode_weights(&next_vec(spec.n_ff * spec.n_embd, 0.15), spec.quant),
        );
        writer.add_tensor(
            format!("blk.{l}.ffn_up.weight"),
            &[spec.n_embd, spec.n_ff],
            spec.quant,
            encode_weights(&next_vec(spec.n_ff * spec.n_embd, 0.15), spec.quant),
        );
        writer.add_tensor(
            format!("blk.{l}.ffn_down.weight"),
            &[spec.n_ff, spec.n_embd],
            spec.quant,
            encode_weights(&next_vec(spec.n_embd * spec.n_ff, 0.15), spec.quant),
        );

        match kind {
            Lfm3LayerKind::ShortConv => {
                let in_rows = if spec.corrupt_shape_layer == Some(l) {
                    2 * spec.n_embd // deliberately wrong (expected 3 * n_embd)
                } else {
                    3 * spec.n_embd
                };
                writer.add_tensor(
                    format!("blk.{l}.shortconv.in_proj.weight"),
                    &[spec.n_embd, in_rows],
                    spec.quant,
                    encode_weights(&next_vec(in_rows * spec.n_embd, 0.18), spec.quant),
                );
                writer.add_tensor(
                    format!("blk.{l}.shortconv.conv.weight"),
                    &[spec.conv_l_cache, spec.n_embd],
                    GgmlType::F32,
                    encode_f32(&next_vec(spec.n_embd * spec.conv_l_cache, 0.4)),
                );
                writer.add_tensor(
                    format!("blk.{l}.shortconv.out_proj.weight"),
                    &[spec.n_embd, spec.n_embd],
                    spec.quant,
                    encode_weights(&next_vec(spec.n_embd * spec.n_embd, 0.15), spec.quant),
                );
            }
            Lfm3LayerKind::SlidingAttention | Lfm3LayerKind::FullAttention => {
                writer.add_tensor(
                    format!("blk.{l}.attn_q.weight"),
                    &[spec.n_embd, spec.n_embd],
                    spec.quant,
                    encode_weights(&next_vec(spec.n_embd * spec.n_embd, 0.15), spec.quant),
                );
                writer.add_tensor(
                    format!("blk.{l}.attn_k.weight"),
                    &[spec.n_embd, kv_dim],
                    spec.quant,
                    encode_weights(&next_vec(kv_dim * spec.n_embd, 0.15), spec.quant),
                );
                writer.add_tensor(
                    format!("blk.{l}.attn_v.weight"),
                    &[spec.n_embd, kv_dim],
                    spec.quant,
                    encode_weights(&next_vec(kv_dim * spec.n_embd, 0.15), spec.quant),
                );
                writer.add_tensor(
                    format!("blk.{l}.attn_gate.weight"),
                    &[spec.n_embd, spec.n_head],
                    spec.quant,
                    encode_weights(&next_vec(spec.n_head * spec.n_embd, 0.2), spec.quant),
                );
                writer.add_tensor(
                    format!("blk.{l}.attn_q_norm.weight"),
                    &[head_dim],
                    GgmlType::F32,
                    encode_f32(&ones_head),
                );
                writer.add_tensor(
                    format!("blk.{l}.attn_k_norm.weight"),
                    &[head_dim],
                    GgmlType::F32,
                    encode_f32(&ones_head),
                );
                writer.add_tensor(
                    format!("blk.{l}.attn_output.weight"),
                    &[spec.n_embd, spec.n_embd],
                    spec.quant,
                    encode_weights(&next_vec(spec.n_embd * spec.n_embd, 0.15), spec.quant),
                );
            }
        }
    }

    writer.write_to_file(path).expect("write synthetic LFM3 GGUF");
}

fn temp_gguf_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "pocketrs_lfm3_{tag}_{}.gguf",
        std::process::id()
    ))
}

fn default_hybrid_spec(quant: GgmlType, embd_quant: GgmlType) -> SyntheticLfm3Spec {
    SyntheticLfm3Spec {
        n_embd: 256,
        n_ff: 512,
        n_head: 4,
        n_head_kv: 2,
        vocab_size: 64,
        conv_l_cache: 7,
        swa_window: 6,
        layer_kinds: vec![
            Lfm3LayerKind::ShortConv,
            Lfm3LayerKind::ShortConv,
            Lfm3LayerKind::FullAttention,
            Lfm3LayerKind::ShortConv,
            Lfm3LayerKind::SlidingAttention,
            Lfm3LayerKind::ShortConv,
        ],
        quant,
        embd_quant,
        include_rope_freqs: true,
        rope_freq_base_full: 1_000_000.0,
        corrupt_shape_layer: None,
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn lfm3_gguf_load_and_strict_tensor_validation() {
    let valid_path = temp_gguf_path("valid");
    write_synthetic_lfm3_gguf(&valid_path, &default_hybrid_spec(GgmlType::Q4_0, GgmlType::Q6K));

    let gguf = GgufFile::open(&valid_path).expect("open valid LFM3 GGUF");
    let model = Lfm3Model::from_gguf(&gguf, Some(128)).expect("load valid LFM3 model");
    assert_eq!(model.config.n_layer, 6);
    assert_eq!(model.config.n_conv_layers, 4);
    assert_eq!(model.config.n_attn_layers, 2);
    assert_eq!(model.kv_layer_count(), 2);
    assert_eq!(model.config.conv_l_cache, 7);
    assert_eq!(model.config.swa_window, 6);
    assert!(model.config.tied_embeddings);
    let _ = std::fs::remove_file(&valid_path);

    // Corrupt shortconv.in_proj shape must be rejected with ShapeMismatch
    let bad_path = temp_gguf_path("bad_shape");
    let mut bad_spec = default_hybrid_spec(GgmlType::F32, GgmlType::F32);
    bad_spec.corrupt_shape_layer = Some(0);
    write_synthetic_lfm3_gguf(&bad_path, &bad_spec);

    let bad_gguf = GgufFile::open(&bad_path).expect("open bad-shape GGUF");
    let err = Lfm3Model::from_gguf(&bad_gguf, Some(128))
        .err()
        .expect("expected ShapeMismatch error");
    assert!(
        matches!(err, PocketError::ShapeMismatch { ref tensor, .. } if tensor == "blk.0.shortconv.in_proj.weight"),
        "unexpected error variant: {err:?}"
    );
    let _ = std::fs::remove_file(&bad_path);
}

#[test]
fn lfm3_single_token_vs_batched_exact_parity() {
    pool::configure(2);
    for (tag, quant, embd_quant, tol) in [
        ("parity_f32", GgmlType::F32, GgmlType::F32, 1e-4f32),
        ("parity_q4_0_q6k", GgmlType::Q4_0, GgmlType::Q6K, 2e-3f32),
    ] {
        let path = temp_gguf_path(tag);
        write_synthetic_lfm3_gguf(&path, &default_hybrid_spec(quant, embd_quant));
        let gguf = GgufFile::open(&path).unwrap();
        let model = Lfm3Model::from_gguf(&gguf, Some(128)).unwrap();

        // Span > conv_l_cache (7), > swa_window (6), and > CHUNK_B (16) -> 21 tokens!
        let tokens: Vec<u32> = (0..21).map(|i| ((i * 7 + 3) % 64) as u32).collect();
        let vocab = model.config.vocab_size;

        // 1. Token-by-token reference path
        let mut kv_seq = KvCache::with_mode_checked(
            model.kv_layer_count(),
            model.config.max_ctx,
            model.config.kv_dim(),
            model.config.head_dim,
            KvQuantMode::F16,
        );
        let mut st_seq = Lfm3State::new(&model.config);
        let mut all_logits_seq = vec![0.0f32; tokens.len() * vocab];
        let taps = [2usize, 4, 6];
        let mut all_taps_seq = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let mut step_tap = Vec::new();
            model
                .forward_token_with_taps(
                    &gguf,
                    tok,
                    pos,
                    &mut kv_seq,
                    &mut st_seq,
                    Some(&mut all_logits_seq[pos * vocab..(pos + 1) * vocab]),
                    &taps,
                    Some(&mut step_tap),
                    false,
                )
                .unwrap();
            all_taps_seq.extend_from_slice(&step_tap);
        }

        // 2. Batched prefill / all-logits + taps path
        let mut kv_bat = KvCache::with_mode_checked(
            model.kv_layer_count(),
            model.config.max_ctx,
            model.config.kv_dim(),
            model.config.head_dim,
            KvQuantMode::F16,
        );
        let mut st_bat = Lfm3State::new(&model.config);
        let mut all_logits_bat = vec![0.0f32; tokens.len() * vocab];
        let mut all_taps_bat = Vec::new();
        model
            .forward_batch_with_taps(
                &gguf,
                &tokens,
                0,
                &mut kv_bat,
                &mut st_bat,
                true,
                true,
                Some(&mut all_logits_bat),
                &taps,
                Some(&mut all_taps_bat),
                true,
            )
            .unwrap();

        assert!(all_logits_bat.iter().all(|v| v.is_finite()));
        let logit_diff = max_abs_diff(&all_logits_seq, &all_logits_bat);
        assert!(
            logit_diff <= tol,
            "{tag}: token vs batch logit max_abs_diff={logit_diff:.6} > {tol}"
        );
        let conv_diff = max_abs_diff(st_seq.conv_hist(), st_bat.conv_hist());
        assert!(
            conv_diff <= tol,
            "{tag}: token vs batch conv_hist max_abs_diff={conv_diff:.6} > {tol}"
        );
        let tap_diff = max_abs_diff(&all_taps_seq, &all_taps_bat);
        assert!(
            tap_diff <= tol,
            "{tag}: token vs batch tapped hidden states max_abs_diff={tap_diff:.6} > {tol}"
        );

        // 3. Continue decoding 3 more tokens from both states and verify exact continuation parity
        let mut next_seq = vec![0.0f32; vocab];
        let mut next_bat = vec![0.0f32; vocab];
        for step in 0..3 {
            let tok = ((step * 11 + 5) % 64) as u32;
            let pos = tokens.len() + step;
            model
                .forward_token(&gguf, tok, pos, &mut kv_seq, &mut st_seq, Some(&mut next_seq))
                .unwrap();
            model
                .forward_token(&gguf, tok, pos, &mut kv_bat, &mut st_bat, Some(&mut next_bat))
                .unwrap();
            let cont_diff = max_abs_diff(&next_seq, &next_bat);
            assert!(
                cont_diff <= tol,
                "{tag}: post-prefill decode step {step} diverged: {cont_diff:.6} > {tol}"
            );
        }

        // 4. Verify `restore_conv_step` rewinds accurately to an intermediate step (n_acc = 9)
        let n_acc = 9usize;
        let mut kv_ref = KvCache::with_mode_checked(
            model.kv_layer_count(),
            model.config.max_ctx,
            model.config.kv_dim(),
            model.config.head_dim,
            KvQuantMode::F16,
        );
        let mut st_ref = Lfm3State::new(&model.config);
        model
            .forward_batch(&gguf, &tokens[..n_acc], 0, &mut kv_ref, &mut st_ref, None)
            .unwrap();
        assert!(st_bat.restore_conv_step(n_acc));
        let rewind_diff = max_abs_diff(st_ref.conv_hist(), st_bat.conv_hist());
        assert!(
            rewind_diff <= tol,
            "{tag}: restore_conv_step({n_acc}) diverged: {rewind_diff:.6} > {tol}"
        );

        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn lfm3_determinism_across_thread_counts() {
    let path = temp_gguf_path("threads");
    write_synthetic_lfm3_gguf(&path, &default_hybrid_spec(GgmlType::Q4_0, GgmlType::Q6K));
    let gguf = GgufFile::open(&path).unwrap();
    let model = Lfm3Model::from_gguf(&gguf, Some(128)).unwrap();
    let prompt: Vec<u32> = vec![1, 5, 12, 27, 4, 19, 33, 8, 41, 2];
    let vocab = model.config.vocab_size;

    let run_with_threads = |n_threads: usize| -> (Vec<f32>, Vec<f32>) {
        pool::configure(n_threads);
        let mut kv = KvCache::new_checked(
            model.kv_layer_count(),
            model.config.max_ctx,
            model.config.kv_dim(),
            model.config.head_dim,
        );
        let mut st = Lfm3State::new(&model.config);
        let mut logits = vec![0.0f32; vocab];
        model
            .forward_batch(&gguf, &prompt[..8], 0, &mut kv, &mut st, None)
            .unwrap();
        model
            .forward_token(&gguf, prompt[8], 8, &mut kv, &mut st, None)
            .unwrap();
        model
            .forward_token(&gguf, prompt[9], 9, &mut kv, &mut st, Some(&mut logits))
            .unwrap();
        (logits, st.snapshot_conv_hist())
    };

    let (logits_1, conv_1) = run_with_threads(1);
    let (logits_4, conv_4) = run_with_threads(4);
    assert_eq!(
        logits_1, logits_4,
        "logits differed between 1 thread and 4 threads"
    );
    assert_eq!(
        conv_1, conv_4,
        "conv_hist differed between 1 thread and 4 threads"
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn lfm3_prefix_snapshot_serialize_restore_exact() {
    pool::configure(2);
    let path = temp_gguf_path("snapshot");
    write_synthetic_lfm3_gguf(&path, &default_hybrid_spec(GgmlType::Q4_0, GgmlType::Q6K));
    let gguf = GgufFile::open(&path).unwrap();
    let model = Lfm3Model::from_gguf(&gguf, Some(128)).unwrap();
    let vocab = model.config.vocab_size;

    let prefix: Vec<u32> = vec![2, 9, 14, 23, 31, 4, 17, 50, 6, 11];
    let suffix_a: Vec<u32> = vec![7, 18, 29, 3];
    let suffix_b: Vec<u32> = vec![44, 15, 22, 60];

    for kv_mode in [KvQuantMode::Q8_0, KvQuantMode::F16] {
        // 1. Prefill prefix and capture snapshot
        let mut kv = KvCache::with_mode_checked(
            model.kv_layer_count(),
            model.config.max_ctx,
            model.config.kv_dim(),
            model.config.head_dim,
            kv_mode,
        );
        let mut st = Lfm3State::new(&model.config);
        model
            .forward_batch(&gguf, &prefix, 0, &mut kv, &mut st, None)
            .unwrap();
        let snap = st
            .snapshot_prefix(&kv, prefix.len())
            .expect("capture Lfm3PrefixSnapshot");
        assert_eq!(snap.prefix_len(), prefix.len());
        assert!(snap.byte_size() > 0);

        // Round-trip through binary wire serialization (`write_to` / `read_from`)
        let mut wire = Vec::new();
        snap.write_to(&mut wire).expect("serialize Lfm3PrefixSnapshot");
        let restored_snap =
            Lfm3PrefixSnapshot::read_from(&mut Cursor::new(&wire)).expect("deserialize snapshot");
        assert_eq!(restored_snap.prefix_len(), prefix.len());
        assert_eq!(restored_snap.conv_hist, snap.conv_hist);

        // 2. Continue turn A directly without resetting
        let mut logits_a_direct = vec![0.0f32; vocab];
        for (i, &tok) in suffix_a.iter().enumerate() {
            let out = if i + 1 == suffix_a.len() {
                Some(logits_a_direct.as_mut_slice())
            } else {
                None
            };
            model
                .forward_token(&gguf, tok, prefix.len() + i, &mut kv, &mut st, out)
                .unwrap();
        }

        // 3. Reset KV + conv state, restore serialized snapshot, and run turn A -> MUST be bit-exact!
        Lfm3Model::reset_kv(&mut kv, &mut st);
        assert_eq!(kv.len, 0);
        assert!(st.conv_hist().iter().all(|&v| v == 0.0));
        assert!(st.restore_prefix(&mut kv, &restored_snap));
        assert_eq!(kv.len, prefix.len());

        let mut logits_a_restored = vec![0.0f32; vocab];
        for (i, &tok) in suffix_a.iter().enumerate() {
            let out = if i + 1 == suffix_a.len() {
                Some(logits_a_restored.as_mut_slice())
            } else {
                None
            };
            model
                .forward_token(&gguf, tok, prefix.len() + i, &mut kv, &mut st, out)
                .unwrap();
        }
        assert_eq!(
            logits_a_direct, logits_a_restored,
            "restored snapshot diverged on turn A for KV mode {:?}",
            kv_mode
        );

        // 4. Multi-turn branch B: restore snapshot again and compare against fresh full prefill [prefix ++ suffix_b]
        Lfm3Model::reset_kv(&mut kv, &mut st);
        assert!(st.restore_prefix(&mut kv, &restored_snap));
        let mut logits_b_restored = vec![0.0f32; vocab];
        for (i, &tok) in suffix_b.iter().enumerate() {
            let out = if i + 1 == suffix_b.len() {
                Some(logits_b_restored.as_mut_slice())
            } else {
                None
            };
            model
                .forward_token(&gguf, tok, prefix.len() + i, &mut kv, &mut st, out)
                .unwrap();
        }

        let mut kv_fresh = KvCache::with_mode_checked(
            model.kv_layer_count(),
            model.config.max_ctx,
            model.config.kv_dim(),
            model.config.head_dim,
            kv_mode,
        );
        let mut st_fresh = Lfm3State::new(&model.config);
        let mut full_b = prefix.clone();
        full_b.extend_from_slice(&suffix_b);
        let mut logits_b_fresh = vec![0.0f32; vocab];
        for (pos, &tok) in full_b.iter().enumerate() {
            let out = if pos + 1 == full_b.len() {
                Some(logits_b_fresh.as_mut_slice())
            } else {
                None
            };
            model
                .forward_token(&gguf, tok, pos, &mut kv_fresh, &mut st_fresh, out)
                .unwrap();
        }
        let b_diff = max_abs_diff(&logits_b_restored, &logits_b_fresh);
        assert!(
            b_diff <= 1e-3,
            "multi-turn branch B diverged from fresh run for KV mode {:?}: {b_diff:.6}",
            kv_mode
        );
    }

    let _ = std::fs::remove_file(&path);
}

#[test]
fn lfm3_sliding_window_eviction_boundary() {
    pool::configure(2);
    let swa_window = 4usize;

    // Helper: build a 2-layer model (ShortConv + either SlidingAttention or FullAttention),
    // run positions `0..6` (past `swa_window = 4`), then perturb KV entry at `pos = 0`
    // (which is outside window `[3..=6]` when decoding at `pos = 6`) and compare `pos = 6` logits!
    let measure_pos0_sensitivity = |attn_kind: Lfm3LayerKind, tag: &str| -> f32 {
        let path = temp_gguf_path(tag);
        let spec = SyntheticLfm3Spec {
            n_embd: 256,
            n_ff: 512,
            n_head: 4,
            n_head_kv: 2,
            vocab_size: 64,
            conv_l_cache: 4,
            swa_window,
            layer_kinds: vec![Lfm3LayerKind::ShortConv, attn_kind],
            quant: GgmlType::F32,
            embd_quant: GgmlType::F32,
            include_rope_freqs: true,
            rope_freq_base_full: 1_000_000.0,
            corrupt_shape_layer: None,
        };
        write_synthetic_lfm3_gguf(&path, &spec);
        let gguf = GgufFile::open(&path).unwrap();
        let model = Lfm3Model::from_gguf(&gguf, Some(64)).unwrap();

        let prompt: Vec<u32> = vec![3, 11, 22, 7, 19, 5]; // positions 0..=5
        let mut kv_clean = KvCache::with_mode_checked(
            model.kv_layer_count(),
            model.config.max_ctx,
            model.config.kv_dim(),
            model.config.head_dim,
            KvQuantMode::F16,
        );
        let mut st_clean = Lfm3State::new(&model.config);
        model
            .forward_batch(&gguf, &prompt, 0, &mut kv_clean, &mut st_clean, None)
            .unwrap();

        let snap = st_clean.snapshot_prefix(&kv_clean, prompt.len()).unwrap();
        let mut kv_perturbed = KvCache::with_mode_checked(
            model.kv_layer_count(),
            model.config.max_ctx,
            model.config.kv_dim(),
            model.config.head_dim,
            KvQuantMode::F16,
        );
        let mut st_perturbed = Lfm3State::new(&model.config);
        assert!(st_perturbed.restore_prefix(&mut kv_perturbed, &snap));

        // Strongly perturb KV entry at `pos = 0` (outside SWA window [3..=6], inside Full window [0..=6]).
        let noise = vec![50.0f32; model.config.kv_dim()];
        kv_perturbed.write_kv(0, 0, &noise, &noise);

        let mut logits_clean = vec![0.0f32; model.config.vocab_size];
        let mut logits_perturbed = vec![0.0f32; model.config.vocab_size];
        model
            .forward_token(&gguf, 13, 6, &mut kv_clean, &mut st_clean, Some(&mut logits_clean))
            .unwrap();
        model
            .forward_token(
                &gguf,
                13,
                6,
                &mut kv_perturbed,
                &mut st_perturbed,
                Some(&mut logits_perturbed),
            )
            .unwrap();

        let _ = std::fs::remove_file(&path);
        max_abs_diff(&logits_clean, &logits_perturbed)
    };

    // SWA layer at pos=6 with window=4 attends ONLY [3, 4, 5, 6] -> pos=0 perturbation MUST have 0.0 effect!
    let swa_diff = measure_pos0_sensitivity(Lfm3LayerKind::SlidingAttention, "swa_evict");
    assert_eq!(
        swa_diff, 0.0,
        "SWA layer attended evicted position 0 beyond window={swa_window} (diff={swa_diff})"
    );

    // FullAttention layer at pos=6 attends ALL [0..=6] -> pos=0 perturbation MUST noticeably change logits!
    let full_diff = measure_pos0_sensitivity(Lfm3LayerKind::FullAttention, "full_attend");
    assert!(
        full_diff > 1e-3,
        "FullAttention layer unexpectedly ignored position 0 (diff={full_diff})"
    );
}

#[test]
fn lfm3_error_bounds_and_partial_rope_effect() {
    pool::configure(2);
    let path_partial = temp_gguf_path("rope_partial");
    let path_full = temp_gguf_path("rope_full");

    let mut spec_partial = default_hybrid_spec(GgmlType::F32, GgmlType::F32);
    spec_partial.include_rope_freqs = true;
    spec_partial.rope_freq_base_full = 100.0;
    write_synthetic_lfm3_gguf(&path_partial, &spec_partial);

    let mut spec_full = default_hybrid_spec(GgmlType::F32, GgmlType::F32);
    spec_full.include_rope_freqs = false;
    spec_full.rope_freq_base_full = 100.0;
    write_synthetic_lfm3_gguf(&path_full, &spec_full);

    let g_partial = GgufFile::open(&path_partial).unwrap();
    let m_partial = Lfm3Model::from_gguf(&g_partial, Some(64)).unwrap();
    let g_full = GgufFile::open(&path_full).unwrap();
    let m_full = Lfm3Model::from_gguf(&g_full, Some(64)).unwrap();

    let prompt = [4u32, 12, 25, 31, 9, 17, 2, 41];
    let mut kv_p = KvCache::with_mode_checked(
        m_partial.kv_layer_count(),
        m_partial.config.max_ctx,
        m_partial.config.kv_dim(),
        m_partial.config.head_dim,
        KvQuantMode::F16,
    );
    let mut st_p = Lfm3State::new(&m_partial.config);
    let mut log_p = vec![0.0f32; m_partial.config.vocab_size];
    m_partial
        .forward_batch(&g_partial, &prompt, 0, &mut kv_p, &mut st_p, Some(&mut log_p))
        .unwrap();

    let mut kv_f = KvCache::with_mode_checked(
        m_full.kv_layer_count(),
        m_full.config.max_ctx,
        m_full.config.kv_dim(),
        m_full.config.head_dim,
        KvQuantMode::F16,
    );
    let mut st_f = Lfm3State::new(&m_full.config);
    let mut log_f = vec![0.0f32; m_full.config.vocab_size];
    m_full
        .forward_batch(&g_full, &prompt, 0, &mut kv_f, &mut st_f, Some(&mut log_f))
        .unwrap();

    // `rope_freqs.weight` zero-tail partial rotary MUST produce measurably distinct logits vs full RoPE
    let diff = max_abs_diff(&log_p, &log_f);
    assert!(
        diff > 1e-4,
        "partial RoPE (`rope_freqs.weight`) had no measurable effect (diff={diff})"
    );

    // ContextExceeded guard
    let err = m_partial
        .forward_token(&g_partial, 1, m_partial.config.max_ctx, &mut kv_p, &mut st_p, None)
        .unwrap_err();
    assert!(matches!(err, PocketError::ContextExceeded { .. }));

    // Corrupt snapshot magic rejected cleanly
    let bad_wire = b"NOTLFM3!\x01\x00\x00\x00";
    assert!(Lfm3PrefixSnapshot::read_from(&mut Cursor::new(bad_wire)).is_err());

    let _ = std::fs::remove_file(&path_partial);
    let _ = std::fs::remove_file(&path_full);
}

#[test]
fn lfm2moe_end_to_end_parity_determinism_and_snapshot() {
    // Synthetic `lfm2moe` model matching `LiquidAI/LFM2-8B-A1B-GGUF` structure:
    // - 4 layers: [ShortConv (dense), FullAttention (MoE), ShortConv (MoE), FullAttention (MoE)]
    // - `leading_dense_block_count = 1`, `expert_count = 8`, `expert_used_count = 4`, `gating_func = 2` (sigmoid + exp_probs_b)
    // - `shortconv.l_cache = 3`, `token_embd_norm.weight` as final output norm, tied embeddings, Q4_0 weights
    let path = temp_gguf_path("lfm2moe_e2e");
    let n_layer = 4usize;
    let n_embd = 64usize;
    let n_ff = 128usize;
    let n_ff_exp = 64usize;
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 16usize;
    let vocab = 48usize;
    let conv_l = 3usize;
    let n_expert = 8usize;
    let n_expert_used = 4usize;
    let kv_counts: Vec<i32> = vec![0, n_head_kv as i32, 0, n_head_kv as i32];

    let mut w = GgufWriter::new();
    w.add_meta("general.architecture", WriterMeta::Str("lfm2moe".into()));
    w.add_meta("lfm2moe.block_count", WriterMeta::U32(n_layer as u32));
    w.add_meta("lfm2moe.embedding_length", WriterMeta::U32(n_embd as u32));
    w.add_meta("lfm2moe.feed_forward_length", WriterMeta::U32(n_ff as u32));
    w.add_meta("lfm2moe.expert_feed_forward_length", WriterMeta::U32(n_ff_exp as u32));
    w.add_meta("lfm2moe.expert_count", WriterMeta::U32(n_expert as u32));
    w.add_meta("lfm2moe.expert_used_count", WriterMeta::U32(n_expert_used as u32));
    w.add_meta("lfm2moe.leading_dense_block_count", WriterMeta::U32(1));
    w.add_meta("lfm2moe.expert_gating_func", WriterMeta::U32(2));
    w.add_meta("lfm2moe.attention.head_count", WriterMeta::U32(n_head as u32));
    w.add_meta("lfm2moe.attention.head_count_kv", WriterMeta::I32Array(kv_counts.clone()));
    w.add_meta("lfm2moe.attention.key_length", WriterMeta::U32(head_dim as u32));
    w.add_meta("lfm2moe.shortconv.l_cache", WriterMeta::U32(conv_l as u32));
    w.add_meta("lfm2moe.context_length", WriterMeta::U32(128));
    w.add_meta("lfm2moe.rope.freq_base", WriterMeta::F32(1_000_000.0));
    w.add_meta("lfm2moe.attention.layer_norm_rms_epsilon", WriterMeta::F32(1e-5));

    let mut rng = 0x51A9_2B3Cu64;
    let mut fill = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((rng >> 33) as f32) / (u32::MAX as f32) - 0.5;
                u * scale
            })
            .collect()
    };

    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    w.add_tensor("token_embd.weight", &[n_embd, vocab], GgmlType::Q4_0, encode_q4_0(&fill(vocab * n_embd, 0.2)));
    w.add_tensor("token_embd_norm.weight", &[n_embd], GgmlType::F32, encode_f32(&vec![1.0f32; n_embd]));

    for i in 0..n_layer {
        w.add_tensor(&format!("blk.{i}.attn_norm.weight"), &[n_embd], GgmlType::F32, encode_f32(&vec![1.0f32; n_embd]));
        w.add_tensor(&format!("blk.{i}.ffn_norm.weight"), &[n_embd], GgmlType::F32, encode_f32(&vec![1.0f32; n_embd]));
        if kv_counts[i] == 0 {
            w.add_tensor(&format!("blk.{i}.shortconv.in_proj.weight"), &[n_embd, 3 * n_embd], GgmlType::Q4_0, encode_q4_0(&fill(3 * n_embd * n_embd, 0.15)));
            w.add_tensor(&format!("blk.{i}.shortconv.out_proj.weight"), &[n_embd, n_embd], GgmlType::Q4_0, encode_q4_0(&fill(n_embd * n_embd, 0.15)));
            w.add_tensor(&format!("blk.{i}.shortconv.conv.weight"), &[conv_l, n_embd], GgmlType::F32, encode_f32(&fill(conv_l * n_embd, 0.25)));
        } else {
            w.add_tensor(&format!("blk.{i}.attn_q.weight"), &[n_embd, q_dim], GgmlType::Q4_0, encode_q4_0(&fill(q_dim * n_embd, 0.15)));
            w.add_tensor(&format!("blk.{i}.attn_k.weight"), &[n_embd, kv_dim], GgmlType::Q4_0, encode_q4_0(&fill(kv_dim * n_embd, 0.15)));
            w.add_tensor(&format!("blk.{i}.attn_v.weight"), &[n_embd, kv_dim], GgmlType::Q4_0, encode_q4_0(&fill(kv_dim * n_embd, 0.15)));
            w.add_tensor(&format!("blk.{i}.attn_output.weight"), &[q_dim, n_embd], GgmlType::Q4_0, encode_q4_0(&fill(n_embd * q_dim, 0.15)));
            w.add_tensor(&format!("blk.{i}.attn_q_norm.weight"), &[head_dim], GgmlType::F32, encode_f32(&vec![1.0f32; head_dim]));
            w.add_tensor(&format!("blk.{i}.attn_k_norm.weight"), &[head_dim], GgmlType::F32, encode_f32(&vec![1.0f32; head_dim]));
        }
        if i == 0 {
            w.add_tensor(&format!("blk.{i}.ffn_gate.weight"), &[n_embd, n_ff], GgmlType::Q4_0, encode_q4_0(&fill(n_ff * n_embd, 0.15)));
            w.add_tensor(&format!("blk.{i}.ffn_up.weight"), &[n_embd, n_ff], GgmlType::Q4_0, encode_q4_0(&fill(n_ff * n_embd, 0.15)));
            w.add_tensor(&format!("blk.{i}.ffn_down.weight"), &[n_ff, n_embd], GgmlType::Q4_0, encode_q4_0(&fill(n_embd * n_ff, 0.15)));
        } else {
            w.add_tensor(&format!("blk.{i}.ffn_gate_inp.weight"), &[n_embd, n_expert], GgmlType::F32, encode_f32(&fill(n_expert * n_embd, 0.3)));
            w.add_tensor(&format!("blk.{i}.exp_probs_b.bias"), &[n_expert], GgmlType::F32, encode_f32(&fill(n_expert, 0.1)));
            w.add_tensor(&format!("blk.{i}.ffn_gate_exps.weight"), &[n_embd, n_ff_exp, n_expert], GgmlType::Q4_0, encode_q4_0(&fill(n_expert * n_ff_exp * n_embd, 0.15)));
            w.add_tensor(&format!("blk.{i}.ffn_up_exps.weight"), &[n_embd, n_ff_exp, n_expert], GgmlType::Q4_0, encode_q4_0(&fill(n_expert * n_ff_exp * n_embd, 0.15)));
            w.add_tensor(&format!("blk.{i}.ffn_down_exps.weight"), &[n_ff_exp, n_embd, n_expert], GgmlType::Q4_0, encode_q4_0(&fill(n_expert * n_embd * n_ff_exp, 0.15)));
        }
    }
    w.write_to_file(&path).unwrap();

    let gguf = GgufFile::open(&path).unwrap();
    let model = Lfm3Model::from_gguf(&gguf, Some(128)).unwrap();
    assert_eq!(model.kv_layer_count(), 2);
    assert_eq!(model.config.n_conv_layers, 2);
    assert_eq!(model.config.n_expert, 8);
    assert_eq!(model.config.n_expert_used, 4);
    assert_eq!(model.config.n_layer_dense_lead, 1);
    assert!(model.config.layer_kinds.iter().all(|k| *k != Lfm3LayerKind::SlidingAttention));

    let prompt = [1u32, 7, 14, 29, 3, 19, 41, 8, 22, 5];

    // 1. Single-token vs batched prefill parity
    let mut kv_seq = KvCache::with_mode_checked(2, 128, kv_dim, head_dim, KvQuantMode::F16);
    let mut st_seq = Lfm3State::new(&model.config);
    let mut log_seq = vec![0.0f32; vocab];
    for (p, &tok) in prompt.iter().enumerate() {
        let out = if p + 1 == prompt.len() { Some(log_seq.as_mut_slice()) } else { None };
        model.forward_token(&gguf, tok, p, &mut kv_seq, &mut st_seq, out).unwrap();
    }

    let mut kv_bat = KvCache::with_mode_checked(2, 128, kv_dim, head_dim, KvQuantMode::F16);
    let mut st_bat = Lfm3State::new(&model.config);
    let mut log_bat = vec![0.0f32; vocab];
    model.forward_batch(&gguf, &prompt, 0, &mut kv_bat, &mut st_bat, Some(&mut log_bat)).unwrap();
    let diff = max_abs_diff(&log_seq, &log_bat);
    assert!(diff < 2e-3, "lfm2moe seq vs batch diverged: {diff}");

    // 2. Thread determinism (1T == 4T)
    pool::configure(1);
    let mut kv1 = KvCache::new_checked(2, 128, kv_dim, head_dim);
    let mut st1 = Lfm3State::new(&model.config);
    let mut log1 = vec![0.0f32; vocab];
    model.forward_batch(&gguf, &prompt[..8], 0, &mut kv1, &mut st1, None).unwrap();
    model.forward_token(&gguf, prompt[8], 8, &mut kv1, &mut st1, None).unwrap();
    model.forward_token(&gguf, prompt[9], 9, &mut kv1, &mut st1, Some(&mut log1)).unwrap();

    pool::configure(4);
    let mut kv4 = KvCache::new_checked(2, 128, kv_dim, head_dim);
    let mut st4 = Lfm3State::new(&model.config);
    let mut log4 = vec![0.0f32; vocab];
    model.forward_batch(&gguf, &prompt[..8], 0, &mut kv4, &mut st4, None).unwrap();
    model.forward_token(&gguf, prompt[8], 8, &mut kv4, &mut st4, None).unwrap();
    model.forward_token(&gguf, prompt[9], 9, &mut kv4, &mut st4, Some(&mut log4)).unwrap();
    assert_eq!(log1, log4, "lfm2moe logits must be bit-exact across 1T and 4T");

    // 3. Snapshot serialize + restore exact continuation
    let snap = st1.snapshot_prefix(&kv1, prompt.len()).unwrap();
    let mut wire = Vec::new();
    snap.write_to(&mut wire).unwrap();
    let restored = Lfm3PrefixSnapshot::read_from(&mut Cursor::new(&wire)).unwrap();
    let mut kv_r = KvCache::new_checked(2, 128, kv_dim, head_dim);
    let mut st_r = Lfm3State::new(&model.config);
    assert!(st_r.restore_prefix(&mut kv_r, &restored));
    let mut next_a = vec![0.0f32; vocab];
    let mut next_b = vec![0.0f32; vocab];
    model.forward_token(&gguf, 11, prompt.len(), &mut kv1, &mut st1, Some(&mut next_a)).unwrap();
    model.forward_token(&gguf, 11, prompt.len(), &mut kv_r, &mut st_r, Some(&mut next_b)).unwrap();
    assert_eq!(next_a, next_b, "lfm2moe restored prefix continuation must match bit-for-bit");

    let _ = std::fs::remove_file(&path);
}
