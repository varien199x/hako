use std::path::Path;

use pocket_engine::bench::write_synthetic_llama_gguf;
use pocket_engine::gguf::{GgmlType, GgufFile};
use pocket_engine::quant::{
    dequantize_row, encode_f16, encode_f32, encode_q4_0, encode_q4_k, encode_q5_0, encode_q6_k,
    encode_q8_0, f16_to_f32, f32_to_f16,
};
use pocket_engine::simd::{dot_f32, matvec, ActivationCache};
use pocket_engine::{EngineConfig, PocketEngine, SamplingParams, Tokenizer};

fn det_vec(len: usize, seed_init: u64, scale: f32) -> Vec<f32> {
    let mut s = seed_init;
    let mut v = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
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

#[test]
fn f16_roundtrip_accuracy() {
    let cases = [0.0f32, -0.0, 1.0, -1.0, 0.5, -0.125, 3.140625, 65504.0, 1e-4, -1e-4, 6.1e-5];
    for &x in &cases {
        let h = f32_to_f16(x);
        let y = f16_to_f32(h);
        let tol = x.abs() * 2e-3 + 1e-5;
        assert!(
            (x - y).abs() <= tol,
            "f16 roundtrip failed for {x}: got {y} (bits=0x{h:04x})"
        );
    }
}

#[test]
fn quantized_simd_matvec_matches_reference() {
    let nrows = 72; // > 64 to exercise thread-pool parallel path as well
    let ncols = 512; // multiple of 256 for K-quants
    let w = det_vec(nrows * ncols, 12345, 1.5);
    let x = det_vec(ncols, 67890, 1.2);

    let mut exact = vec![0.0f32; nrows];
    for r in 0..nrows {
        exact[r] = dot_f32(&w[r * ncols..(r + 1) * ncols], &x);
    }

    let cases: &[(GgmlType, Vec<u8>, f32)] = &[
        (GgmlType::F32, encode_f32(&w), 0.999999),
        (GgmlType::F16, encode_f16(&w), 0.99999),
        (GgmlType::Q8_0, encode_q8_0(&w), 0.9998),
        (GgmlType::Q6K, encode_q6_k(&w), 0.9995),
        (GgmlType::Q5_0, encode_q5_0(&w), 0.998),
        (GgmlType::Q4K, encode_q4_k(&w), 0.995),
        (GgmlType::Q4_0, encode_q4_0(&w), 0.992),
    ];

    let mut cache = ActivationCache::default();
    let mut out = vec![0.0f32; nrows];

    for (ty, bytes, min_cos) in cases {
        matvec(*ty, bytes, nrows, ncols, &x, &mut out, &mut cache);
        let cos = cosine_sim(&exact, &out);
        assert!(
            cos >= *min_cos,
            "matvec {} cosine similarity too low: {:.6} < {:.6}",
            ty.name(),
            cos,
            min_cos
        );

        // Also verify matvec agrees closely with dequantize_row + dot_f32
        let row_bytes = (ncols / ty.block_size()) * ty.type_size();
        let mut deq_row = vec![0.0f32; ncols];
        let mut ref_deq = vec![0.0f32; nrows];
        for r in 0..nrows {
            dequantize_row(*ty, &bytes[r * row_bytes..(r + 1) * row_bytes], &mut deq_row);
            ref_deq[r] = dot_f32(&deq_row, &x);
        }
        let cos_deq = cosine_sim(&ref_deq, &out);
        assert!(
            cos_deq >= 0.9995,
            "matvec {} diverged from its own dequantize_row: {:.6}",
            ty.name(),
            cos_deq
        );
    }
}

#[test]
fn synthetic_gguf_forward_and_kv_prefix_reuse_exact() {
    for quant in [GgmlType::F32, GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4K, GgmlType::Q6K] {
        let path = std::env::temp_dir().join(format!("pocketrs_test_{}.gguf", quant.name()));
        write_synthetic_llama_gguf(&path, quant, 2, 256, 512, 4, 2, 256).unwrap();

        let mut eng = PocketEngine::load(
            &path,
            EngineConfig {
                context_length: Some(128),
                threads: Some(2),
                prefetch_mmap: false,
            },
        )
        .unwrap();

        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 10,
            repeat_penalty: 1.0,
            ..SamplingParams::default()
        };

        let (text1, stats1) = eng
            .generate_prompt("hello pocket rust", true, &params, None, |_| {})
            .unwrap();
        assert_eq!(stats1.generated_tokens, 10);
        assert!(eng.logits().iter().all(|v| v.is_finite()));

        // Extending the prompt should reuse the KV prefix cleanly
        let (text2, stats2) = eng
            .generate_prompt("hello pocket rust fast engine", true, &params, None, |_| {})
            .unwrap();
        assert!(
            stats2.cached_prefix_tokens >= 2,
            "expected KV prefix reuse, got {}",
            stats2.cached_prefix_tokens
        );

        // Fresh run without KV cache must produce identical greedy output!
        eng.reset_kv();
        let (text2_fresh, stats2_fresh) = eng
            .generate_prompt("hello pocket rust fast engine", true, &params, None, |_| {})
            .unwrap();
        assert_eq!(stats2_fresh.cached_prefix_tokens, 0);
        assert_eq!(
            text2, text2_fresh,
            "KV prefix reuse changed greedy output for {}! ({text1:?})",
            quant.name()
        );

        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn real_upstream_gguf_vocabs_load_fast_and_roundtrip() {
    // Workspace contains real upstream GGUF vocab fixtures in ../actual-cpp/models
    let models_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("actual-cpp")
        .join("models");

    if !models_dir.is_dir() {
        return;
    }

    let fixtures = [
        ("ggml-vocab-llama-bpe.gguf", "Hello, PocketRS! Rust runs fast on phones 🚀"),
        ("ggml-vocab-llama-spm.gguf", "Hello, PocketRS! Rust runs fast on phones."),
        ("ggml-vocab-qwen2.gguf", "<|im_start|>user\nWrite a Rust function.<|im_end|>\n"),
        ("ggml-vocab-mistral-7b.gguf", "Rust GGUF inference engine without llama.cpp."),
        ("ggml-vocab-phi-3.gguf", "Fast zero-copy mmap loading."),
        ("ggml-vocab-muse-glimmer.gguf", "Muse Glimmer 30B runs natively in PocketRS!"),
    ];

    for (fname, sample) in fixtures {
        let p = models_dir.join(fname);
        if !p.exists() {
            continue;
        }
        let gguf = GgufFile::open(&p).unwrap_or_else(|e| panic!("failed to open {fname}: {e}"));
        let load_ms = gguf.load_duration.as_secs_f64() * 1000.0;
        assert!(
            load_ms < 250.0,
            "{fname} zero-copy open took unexpectedly long: {load_ms:.1} ms"
        );

        let tok = Tokenizer::from_gguf(&gguf).unwrap_or_else(|e| panic!("tokenizer {fname}: {e}"));
        let ids = tok.encode(sample, false);
        assert!(!ids.is_empty(), "{fname} produced 0 tokens");
        let decoded = tok.decode(&ids);

        // Strip special tokens when comparing plain text round-trip
        let expected_clean = sample
            .replace("<|im_start|>", "")
            .replace("<|im_end|>", "");
        assert_eq!(
            decoded.trim(),
            expected_clean.trim(),
            "tokenizer round-trip mismatch on {fname}: ids={ids:?}"
        );
    }
}

#[test]
fn iq2_s_iq2_xs_iq3_s_dot_matches_dequantize_row() {
    let ncols = 512;
    let nrows = 8;
    let x = det_vec(ncols, 99991, 1.3);
    let mut cache = ActivationCache::default();
    let mut out = vec![0.0f32; nrows];

    for (ty, row_bytes) in [
        (GgmlType::IQ2S, 2 * 82),
        (GgmlType::IQ2XS, 2 * 74),
        (GgmlType::IQ3S, 2 * 110),
    ] {
        // Fill deterministic valid blocks (d = f16(0.5) = 0x3800, arbitrary valid indices/signs/scales)
        let mut raw = vec![0u8; nrows * row_bytes];
        let mut s = 0x1234_5678u64;
        for r in 0..nrows {
            let blk_sz = row_bytes / 2;
            for b in 0..2 {
                let off = r * row_bytes + b * blk_sz;
                raw[off] = 0x00;
                raw[off + 1] = 0x38; // f16 0.5
                for k in 2..blk_sz {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    raw[off + k] = (s >> 56) as u8;
                }
            }
        }

        matvec(ty, &raw, nrows, ncols, &x, &mut out, &mut cache);
        let mut deq = vec![0.0f32; ncols];
        let mut ref_out = vec![0.0f32; nrows];
        for r in 0..nrows {
            dequantize_row(ty, &raw[r * row_bytes..(r + 1) * row_bytes], &mut deq);
            ref_out[r] = dot_f32(&deq, &x);
        }
        let cos = cosine_sim(&ref_out, &out);
        assert!(
            cos > 0.999,
            "{} vec_dot diverged from dequantize_row: cosine={cos:.6}",
            ty.name()
        );
    }
}

#[test]
fn inkling2_quants_dot_matches_dequantize_row() {
    let ncols = 512;
    let nrows = 8;
    let x = det_vec(ncols, 77713, 1.4);
    let mut cache = ActivationCache::default();
    let mut out = vec![0.0f32; nrows];

    for ty in [
        GgmlType::Q2_0,
        GgmlType::Q5K,
        GgmlType::IQ4NL,
        GgmlType::IQ4XS,
        GgmlType::IQ2XXS,
        GgmlType::IQ1S,
        GgmlType::IQ1M,
    ] {
        let nb = ncols / ty.block_size();
        let blk_sz = ty.type_size();
        let row_bytes = nb * blk_sz;
        let mut raw = vec![0u8; nrows * row_bytes];
        let mut s = 0x5678_9ABCu64;
        for r in 0..nrows {
            for b in 0..nb {
                let off = r * row_bytes + b * blk_sz;
                for k in 0..blk_sz {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    raw[off + k] = (s >> 56) as u8;
                }
                if ty == GgmlType::IQ1M {
                    // Valid f16 d = 0.5 (0x3800) split across top nibbles of scales[0..8] (sc[0..4])
                    raw[off + 49] &= 0x0F;
                    raw[off + 51] &= 0x0F;
                    raw[off + 53] = (raw[off + 53] & 0x0F) | 0x80;
                    raw[off + 55] = (raw[off + 55] & 0x0F) | 0x30;
                } else if ty == GgmlType::Q5K {
                    raw[off] = 0x00;
                    raw[off + 1] = 0x38; // f16 d = 0.5
                    raw[off + 2] = 0x00;
                    raw[off + 3] = 0x34; // f16 dmin = 0.25
                } else {
                    raw[off] = 0x00;
                    raw[off + 1] = 0x38; // f16 0.5
                }
            }
        }

        matvec(ty, &raw, nrows, ncols, &x, &mut out, &mut cache);
        let mut deq = vec![0.0f32; ncols];
        let mut ref_out = vec![0.0f32; nrows];
        for r in 0..nrows {
            dequantize_row(ty, &raw[r * row_bytes..(r + 1) * row_bytes], &mut deq);
            ref_out[r] = dot_f32(&deq, &x);
        }
        let cos = cosine_sim(&ref_out, &out);
        assert!(
            cos > 0.999,
            "{} vec_dot diverged from dequantize_row: cosine={cos:.6}",
            ty.name()
        );
    }
}

#[test]
fn q8_0_kv_cache_halves_memory_and_matches_f16_accuracy() {
    use pocket_engine::model::{KvCache, KvQuantMode};

    let n_layer = 4;
    let max_ctx = 64;
    let n_head_kv = 4;
    let head_dim = 64;
    let kv_dim = n_head_kv * head_dim;

    let mut kv_f16 = KvCache::with_mode(n_layer, max_ctx, kv_dim, KvQuantMode::F16);
    let mut kv_q8 = KvCache::with_mode(n_layer, max_ctx, kv_dim, KvQuantMode::Q8_0);

    // Verify ~47% memory savings (1.0625 B/elem vs 2.0 B/elem)
    assert!(
        kv_q8.byte_size() * 100 <= kv_f16.byte_size() * 55,
        "Q8_0 KV ({}) should be <= 55% of F16 KV ({})",
        kv_q8.byte_size(),
        kv_f16.byte_size()
    );

    let k = det_vec(kv_dim, 12345, 2.0);
    let v = det_vec(kv_dim, 54321, 1.5);
    let q = det_vec(head_dim, 98765, 1.0);
    kv_f16.write_kv(1, 7, &k, &v);
    kv_q8.write_kv(1, 7, &k, &v);

    for h in 0..n_head_kv {
        let dot_f16 = kv_f16.dot_k_head(1, 7, h, head_dim, &q);
        let dot_q8 = kv_q8.dot_k_head(1, 7, h, head_dim, &q);
        let err = (dot_f16 - dot_q8).abs();
        assert!(
            err < 0.08 * dot_f16.abs().max(1.0),
            "head {h} Q8_0 KV dot error too high: f16={dot_f16} q8={dot_q8} err={err}"
        );

        let mut out_f16 = vec![0.0f32; head_dim];
        let mut out_q8 = vec![0.0f32; head_dim];
        kv_f16.axpy_v_head(1, 7, h, head_dim, &mut out_f16, 0.37);
        kv_q8.axpy_v_head(1, 7, h, head_dim, &mut out_q8, 0.37);
        let cos = cosine_sim(&out_f16, &out_q8);
        assert!(
            cos > 0.9995,
            "head {h} Q8_0 KV axpy diverged from F16: cosine={cos:.6}"
        );
    }
}

#[test]
fn q8_0_kv_cache_falls_back_to_f16_for_non_multiple_32_head_dim() {
    use pocket_engine::model::{KvCache, KvQuantMode};

    // n_head_kv=2, head_dim=80 => kv_dim=160 (divisible by 32!), head_dim=80 (NOT divisible by 32!)
    let n_head_kv = 2;
    let head_dim = 80;
    let kv_dim = n_head_kv * head_dim;
    let mut kv = KvCache::new_checked(2, 16, kv_dim, head_dim);
    assert_eq!(kv.quant_mode(), KvQuantMode::F16);

    let k = det_vec(kv_dim, 11111, 1.5);
    let v = det_vec(kv_dim, 22222, 1.2);
    let q = det_vec(head_dim, 33333, 1.0);
    kv.write_kv(0, 3, &k, &v);

    for h in 0..n_head_kv {
        let exact_dot = dot_f32(&q, &k[h * head_dim..(h + 1) * head_dim]);
        let got_dot = kv.dot_k_head(0, 3, h, head_dim, &q);
        assert!(
            (exact_dot - got_dot).abs() < 0.05 * exact_dot.abs().max(1.0),
            "head {h} non-32 head_dim dot mismatch: exact={exact_dot} got={got_dot}"
        );
        let mut out = vec![0.0f32; head_dim];
        kv.axpy_v_head(0, 3, h, head_dim, &mut out, 0.5);
        let expected_v: Vec<f32> = v[h * head_dim..(h + 1) * head_dim].iter().map(|&x| 0.5 * x).collect();
        let cos = cosine_sim(&expected_v, &out);
        assert!(cos > 0.9999, "head {h} non-32 head_dim axpy cosine={cos:.6}");
    }
}

#[test]
fn matmat_batched_all_i8mm_quant_types_match_reference() {
    use pocket_engine::repack::{
        quantize_row_iq4_xs_bytes, quantize_row_q4_0_bytes, quantize_row_q4_k_bytes,
        quantize_row_q8_0_bytes,
    };
    use pocket_engine::simd::matmat;

    let ncols = 512;
    let nrows = 7; // odd nrows tests both 2-row i8mm pairs AND odd tail row!
    let w_f32 = det_vec(nrows * ncols, 314159, 0.8);

    for ty in [
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q2_0,
        GgmlType::IQ4NL,
        GgmlType::Q4K,
        GgmlType::IQ2S,
        GgmlType::IQ3S,
        GgmlType::IQ4XS,
    ] {
        let nb = ncols / ty.block_size();
        let blk_sz = ty.type_size();
        let row_bytes = nb * blk_sz;
        let mut w_raw = vec![0u8; nrows * row_bytes];
        match ty {
            GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4K | GgmlType::IQ4XS => {
                for r in 0..nrows {
                    let src = &w_f32[r * ncols..(r + 1) * ncols];
                    let dst = &mut w_raw[r * row_bytes..(r + 1) * row_bytes];
                    match ty {
                        GgmlType::Q8_0 => quantize_row_q8_0_bytes(src, dst),
                        GgmlType::Q4_0 => quantize_row_q4_0_bytes(src, dst),
                        GgmlType::Q4K => quantize_row_q4_k_bytes(src, dst),
                        GgmlType::IQ4XS => quantize_row_iq4_xs_bytes(src, dst),
                        _ => unreachable!(),
                    }
                }
            }
            GgmlType::Q2_0 | GgmlType::IQ4NL | GgmlType::IQ2S | GgmlType::IQ3S => {
                // Deterministic valid blocks with f16 d = 0.5 (0x3800)
                let mut s = 0xCAFE_BABE_u64 ^ (ty as u64);
                for r in 0..nrows {
                    for b in 0..nb {
                        let off = r * row_bytes + b * blk_sz;
                        w_raw[off] = 0x00;
                        w_raw[off + 1] = 0x38;
                        for k in 2..blk_sz {
                            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                            w_raw[off + k] = (s >> 56) as u8;
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
        // Reference dequantized weights
        let mut w_deq = vec![0.0f32; nrows * ncols];
        for r in 0..nrows {
            dequantize_row(ty, &w_raw[r * row_bytes..(r + 1) * row_bytes], &mut w_deq[r * ncols..(r + 1) * ncols]);
        }

        for batch in [1usize, 2, 3, 4, 5, 6, 8, 9] {
            let xs = det_vec(batch * ncols, 271828 + batch as u64, 1.2);
            let mut outs = vec![0.0f32; batch * nrows];
            matmat(ty, &w_raw, nrows, ncols, batch, &xs, &mut outs);

            let mut ref_outs = vec![0.0f32; batch * nrows];
            for t in 0..batch {
                for r in 0..nrows {
                    ref_outs[t * nrows + r] = dot_f32(&w_deq[r * ncols..(r + 1) * ncols], &xs[t * ncols..(t + 1) * ncols]);
                }
            }
            let cos = cosine_sim(&ref_outs, &outs);
            assert!(
                cos > 0.998,
                "{} matmat(B={batch}) diverged from dequant ref: cosine={cos:.6}",
                ty.name()
            );
        }
    }
}

#[test]
fn moe_inkling2_grouped_batch_matches_reference() {
    use pocket_engine::simd::moe_inkling2_grouped_batch;

    let n_embd = 256;
    let n_ff = 256; // multiple of 256 for both IQ4_XS and Q2_0
    let n_experts = 3;
    let beta = 4.0f32;
    let linear_beta = 25.0f32;

    let make_valid_tensor = |ty: GgmlType, total_rows: usize, ncols: usize, seed: u64| -> Vec<u8> {
        let nb = ncols / ty.block_size();
        let blk_sz = ty.type_size();
        let row_bytes = nb * blk_sz;
        let mut raw = vec![0u8; total_rows * row_bytes];
        let mut s = seed;
        for r in 0..total_rows {
            for b in 0..nb {
                let off = r * row_bytes + b * blk_sz;
                raw[off] = 0x00;
                raw[off + 1] = 0x34; // f16 0.25
                for k in 2..blk_sz {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    raw[off + k] = (s >> 56) as u8;
                }
            }
        }
        raw
    };

    for (gu_ty, dn_ty) in [
        (GgmlType::IQ2S, GgmlType::IQ4NL),
        (GgmlType::IQ4XS, GgmlType::Q2_0),
        (GgmlType::IQ4XS, GgmlType::IQ4XS),
    ] {
        let gu_row_bytes = (n_embd / gu_ty.block_size()) * gu_ty.type_size();
        let gu_exp_bytes = (2 * n_ff) * gu_row_bytes;
        let dn_row_bytes = (n_ff / dn_ty.block_size()) * dn_ty.type_size();
        let dn_exp_bytes = n_embd * dn_row_bytes;

        let w_gu = make_valid_tensor(gu_ty, n_experts * 2 * n_ff, n_embd, 0x1111 + gu_ty as u64);
        let w_dn = make_valid_tensor(dn_ty, n_experts * n_embd, n_ff, 0x2222 + dn_ty as u64);

        let batch = 8;
        let x_batch = det_vec(batch * n_embd, 991122, 0.5);
        // Expert 0 gets 8 tokens (P=4), Expert 1 gets 5 tokens (P=3), Expert 2 gets 2 tokens (P=1)
        let active: Vec<(usize, Vec<(usize, f32)>)> = vec![
            (0, (0..8).map(|t| (t, 0.6 + 0.05 * t as f32)).collect()),
            (1, vec![(0, 0.4), (2, 0.3), (3, 0.5), (5, 0.2), (7, 0.7)]),
            (2, vec![(1, 0.8), (6, 0.9)]),
        ];

        let mut got = vec![0.0f32; batch * n_embd];
        moe_inkling2_grouped_batch(
            gu_ty, &w_gu, gu_exp_bytes, gu_row_bytes, None,
            dn_ty, &w_dn, dn_exp_bytes, dn_row_bytes, None,
            n_embd, n_ff, beta, linear_beta,
            batch, &x_batch, &active, &mut got,
        );

        // Scalar reference using dequantize_row
        let mut expected = vec![0.0f32; batch * n_embd];
        let mut row_f = vec![0.0f32; n_embd.max(n_ff)];
        for (e, toks) in &active {
            let gu_base = e * gu_exp_bytes;
            let dn_base = e * dn_exp_bytes;
            let mut situ = vec![0.0f32; toks.len() * n_ff];
            for r in 0..n_ff {
                dequantize_row(gu_ty, &w_gu[gu_base + r * gu_row_bytes..gu_base + (r + 1) * gu_row_bytes], &mut row_f[..n_embd]);
                let g_w = row_f[..n_embd].to_vec();
                dequantize_row(gu_ty, &w_gu[gu_base + (n_ff + r) * gu_row_bytes..gu_base + (n_ff + r + 1) * gu_row_bytes], &mut row_f[..n_embd]);
                let u_w = &row_f[..n_embd];
                for (ti, &(tok, _)) in toks.iter().enumerate() {
                    let x = &x_batch[tok * n_embd..(tok + 1) * n_embd];
                    let g = dot_f32(&g_w, x);
                    let u = dot_f32(u_w, x);
                    let act_g = beta * (g / beta).tanh() / (1.0 + (-g).exp());
                    let act_u = linear_beta * (u / linear_beta).tanh();
                    situ[ti * n_ff + r] = act_g * act_u;
                }
            }
            for r in 0..n_embd {
                dequantize_row(dn_ty, &w_dn[dn_base + r * dn_row_bytes..dn_base + (r + 1) * dn_row_bytes], &mut row_f[..n_ff]);
                for (ti, &(tok, w_tok)) in toks.iter().enumerate() {
                    let d = dot_f32(&row_f[..n_ff], &situ[ti * n_ff..(ti + 1) * n_ff]);
                    expected[tok * n_embd + r] += w_tok * d;
                }
            }
        }

        let cos = cosine_sim(&expected, &got);
        assert!(
            cos > 0.997,
            "moe_inkling2_grouped_batch({}, {}) diverged from ref: cosine={cos:.6}",
            gu_ty.name(),
            dn_ty.name()
        );
    }
}

#[test]
fn repack_quantizers_and_mobile_gguf_roundtrip() {
    use pocket_engine::gguf::{GgufWriter, WriterMeta};
    use pocket_engine::quant::f32_to_f16;
    use pocket_engine::repack::{
        quantize_row_iq4_xs_bytes, quantize_row_q4_0_bytes, quantize_row_q4_k_bytes,
        quantize_row_q6_k_bytes, quantize_row_q8_0_bytes, repack_gguf, RepackOptions,
    };

    // 1. Verify quantizer roundtrip cosine similarity on realistic Gaussian-like weights
    let row = det_vec(512, 424242, 0.5);
    for (ty, min_cos) in [
        (GgmlType::Q8_0, 0.9998),
        (GgmlType::Q6K, 0.9992),
        (GgmlType::IQ4XS, 0.992),
        (GgmlType::Q4K, 0.992),
        (GgmlType::Q4_0, 0.985),
    ] {
        let mut qbuf = vec![0u8; (512 / ty.block_size()) * ty.type_size()];
        match ty {
            GgmlType::Q8_0 => quantize_row_q8_0_bytes(&row, &mut qbuf),
            GgmlType::Q6K => quantize_row_q6_k_bytes(&row, &mut qbuf),
            GgmlType::IQ4XS => quantize_row_iq4_xs_bytes(&row, &mut qbuf),
            GgmlType::Q4K => quantize_row_q4_k_bytes(&row, &mut qbuf),
            GgmlType::Q4_0 => quantize_row_q4_0_bytes(&row, &mut qbuf),
            _ => unreachable!(),
        }
        let mut deq = vec![0.0f32; 512];
        dequantize_row(ty, &qbuf, &mut deq);
        let cos = cosine_sim(&row, &deq);
        assert!(
            cos > min_cos,
            "{} quantizer roundtrip cosine {cos:.6} < {min_cos}",
            ty.name()
        );
    }

    // 2. Full GGUF repack roundtrip: cold F16 token_embd -> Q6_K + temperature reorder + 16KB align
    let src_path = std::env::temp_dir().join("pocketrs_repack_in.gguf");
    let dst_path = std::env::temp_dir().join("pocketrs_repack_out.gguf");
    let mut w = GgufWriter::new();
    w.add_meta("general.architecture", WriterMeta::Str("dflash".into()));
    w.add_meta("general.name", WriterMeta::Str("SyntheticRepackTest".into()));

    let mut emb_f16 = Vec::with_capacity(4 * 256 * 2);
    for v in det_vec(4 * 256, 101, 0.3) {
        emb_f16.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    let mut proj_q8 = vec![0u8; 4 * (256 / 32) * 34];
    let proj_f = det_vec(4 * 256, 202, 0.4);
    for r in 0..4 {
        quantize_row_q8_0_bytes(&proj_f[r * 256..(r + 1) * 256], &mut proj_q8[r * 272..(r + 1) * 272]);
    }
    let exp_bytes = vec![0u8; 256 * 4];
    let norm_bytes: Vec<u8> = det_vec(256, 303, 1.0)
        .into_iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();

    // Intentionally insert in cold-first order to verify temperature reordering!
    w.add_tensor("token_embd.weight", &[256, 4], GgmlType::F16, emb_f16);
    w.add_tensor("blk.0.ffn_gate_exps.weight", &[256], GgmlType::F32, exp_bytes);
    w.add_tensor("blk.0.attn_q.weight", &[256, 4], GgmlType::Q8_0, proj_q8);
    w.add_tensor("blk.0.attn_norm.weight", &[256], GgmlType::F32, norm_bytes);
    w.write_to_file(&src_path).unwrap();

    let opts = RepackOptions {
        embd_quant: Some(GgmlType::Q6K),
        drafter_quant: Some(GgmlType::IQ4XS),
        quantize_markov: true,
        reorder_mobile: true,
        alignment: 16384,
    };
    let rep = repack_gguf(&src_path, &dst_path, &opts).unwrap();
    assert_eq!(rep.tensors_total, 4);
    assert_eq!(rep.tensors_quantized, 2); // token_embd -> Q6_K, attn_q -> IQ4_XS

    let reopened = GgufFile::open(&dst_path).unwrap();
    assert_eq!(reopened.alignment, 16384);
    assert_eq!(reopened.tensor_info("token_embd.weight").unwrap().ggml_type, GgmlType::Q6K);
    assert_eq!(reopened.tensor_info("blk.0.attn_q.weight").unwrap().ggml_type, GgmlType::IQ4XS);
    assert_eq!(reopened.tensor_info("blk.0.attn_norm.weight").unwrap().ggml_type, GgmlType::F32);
    // Verify temperature ordering: hot dense first, experts middle, cold token_embd last!
    let names = reopened.tensor_names();
    assert_eq!(names.last().unwrap(), "token_embd.weight");
    assert_eq!(names[2], "blk.0.ffn_gate_exps.weight");

    let _ = std::fs::remove_file(&src_path);
    let _ = std::fs::remove_file(&dst_path);
}

#[test]
fn repack_bf16_token_embd_to_q6_k_and_mobile_layout_roundtrip() {
    use pocket_engine::gguf::{GgufWriter, WriterMeta};
    use pocket_engine::repack::{quantize_row_q8_0_bytes, repack_gguf, RepackOptions};

    let encode_bf16 = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = v.to_bits();
            // IEEE BF16 round-to-nearest-even
            let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
            out.extend_from_slice(&((rounded >> 16) as u16).to_le_bytes());
        }
        out
    };

    let n_embd = 512usize;
    let vocab = 16usize;

    // 1. Inkling-2-Mini-like GGUF with BF16 token_embd.weight + MoE experts + hot dense tensors
    let src_path = std::env::temp_dir().join("pocketrs_repack_bf16_in.gguf");
    let dst_path = std::env::temp_dir().join("pocketrs_repack_bf16_out.gguf");

    let mut w = GgufWriter::new();
    w.add_meta("general.architecture", WriterMeta::Str("inkling2".into()));
    w.add_meta("general.name", WriterMeta::Str("SyntheticInkling2Bf16Embd".into()));

    let mut emb_f32 = det_vec(vocab * n_embd, 77701, 0.35);
    // Include an exact all-zero row to exercise zero-block handling in Q6_K quantizer
    for x in &mut emb_f32[..n_embd] {
        *x = 0.0;
    }
    let emb_bf16 = encode_bf16(&emb_f32);

    let make_q8_mat = |rows: usize, cols: usize, seed: u64| -> Vec<u8> {
        let row_bytes = (cols / 32) * 34;
        let f = det_vec(rows * cols, seed, 0.4);
        let mut out = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            quantize_row_q8_0_bytes(
                &f[r * cols..(r + 1) * cols],
                &mut out[r * row_bytes..(r + 1) * row_bytes],
            );
        }
        out
    };

    let gate_up_exps = make_q8_mat(4, n_embd, 88801);
    let down_exps = make_q8_mat(4, 256, 88802);
    let embd_norm = encode_f32(&vec![1.0f32; n_embd]);
    let attn_norm = encode_f32(&det_vec(n_embd, 88803, 1.0));
    let attn_q = make_q8_mat(4, n_embd, 88804);
    let output_w = make_q8_mat(8, n_embd, 88805);

    // Intentionally write cold embedding first, then MoE experts, then hot dense last
    w.add_tensor("token_embd.weight", &[n_embd, vocab], GgmlType::BF16, emb_bf16.clone());
    w.add_tensor("blk.0.ffn_gate_up_exps.weight", &[n_embd, 4], GgmlType::Q8_0, gate_up_exps.clone());
    w.add_tensor("blk.0.ffn_down_exps.weight", &[256, 4], GgmlType::Q8_0, down_exps.clone());
    w.add_tensor("token_embd_norm.weight", &[n_embd], GgmlType::F32, embd_norm.clone());
    w.add_tensor("blk.0.attn_norm.weight", &[n_embd], GgmlType::F32, attn_norm.clone());
    w.add_tensor("blk.0.attn_q.weight", &[n_embd, 4], GgmlType::Q8_0, attn_q.clone());
    w.add_tensor("output.weight", &[n_embd, 8], GgmlType::Q8_0, output_w.clone());
    w.write_to_file(&src_path).unwrap();

    let opts = RepackOptions::default(); // embd_quant=Q6K, reorder_mobile=true, alignment=16384
    let rep = repack_gguf(&src_path, &dst_path, &opts).unwrap();
    assert_eq!(rep.tensors_total, 7);
    assert_eq!(rep.tensors_quantized, 1, "only BF16 token_embd.weight should be quantized on non-drafter");
    assert!(rep.reordered);
    assert_eq!(rep.alignment, 16384);

    let reopened = GgufFile::open(&dst_path).unwrap();
    assert_eq!(reopened.alignment, 16384);
    assert_eq!(reopened.tensor_data_offset % 16384, 0, "tensor_data_offset must be 16KB aligned");

    // Verify every tensor is 16KB-aligned in both relative and absolute file offsets
    for name in reopened.tensor_names() {
        let info = reopened.tensor_info(name).unwrap();
        let rel_offset = info.abs_offset - reopened.tensor_data_offset;
        assert_eq!(rel_offset % 16384, 0, "{name} relative offset not 16KB aligned");
        assert_eq!(info.abs_offset % 16384, 0, "{name} absolute file offset not 16KB aligned");
    }

    // Verify strict [hot dense] -> [MoE experts] -> [cold token_embd] ordering
    let names = reopened.tensor_names();
    assert_eq!(names.len(), 7);
    let hot_names = &names[0..4];
    let exp_names = &names[4..6];
    let cold_name = &names[6];
    for expected_hot in [
        "token_embd_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_q.weight",
        "output.weight",
    ] {
        assert!(
            hot_names.iter().any(|n| n == expected_hot),
            "expected {expected_hot} in hot dense prefix {hot_names:?}"
        );
    }
    assert_eq!(exp_names, &["blk.0.ffn_gate_up_exps.weight", "blk.0.ffn_down_exps.weight"]);
    assert_eq!(cold_name, "token_embd.weight");

    let hot_max_off = hot_names
        .iter()
        .map(|n| reopened.tensor_info(n).unwrap().abs_offset)
        .max()
        .unwrap();
    let exp_min_off = exp_names
        .iter()
        .map(|n| reopened.tensor_info(n).unwrap().abs_offset)
        .min()
        .unwrap();
    let exp_max_off = exp_names
        .iter()
        .map(|n| reopened.tensor_info(n).unwrap().abs_offset)
        .max()
        .unwrap();
    let embd_info = reopened.tensor_info("token_embd.weight").unwrap();
    assert!(hot_max_off < exp_min_off, "hot dense must precede MoE experts");
    assert!(exp_max_off < embd_info.abs_offset, "MoE experts must precede cold token_embd");

    // Verify BF16 -> Q6_K conversion and size reduction (~59% smaller)
    assert_eq!(embd_info.ggml_type, GgmlType::Q6K);
    assert_eq!(embd_info.dims[..2], [n_embd, vocab]);
    let q6k_row_bytes = (n_embd / 256) * 210;
    assert_eq!(embd_info.byte_len, vocab * q6k_row_bytes);
    assert!(embd_info.byte_len * 2 < emb_bf16.len());

    // Verify roundtrip embedding accuracy row-by-row against original BF16 rows
    let q6k_bytes = reopened.tensor_bytes(embd_info);
    let mut ref_row = vec![0.0f32; n_embd];
    let mut got_row = vec![0.0f32; n_embd];
    for r in 0..vocab {
        dequantize_row(
            GgmlType::BF16,
            &emb_bf16[r * n_embd * 2..(r + 1) * n_embd * 2],
            &mut ref_row,
        );
        dequantize_row(
            GgmlType::Q6K,
            &q6k_bytes[r * q6k_row_bytes..(r + 1) * q6k_row_bytes],
            &mut got_row,
        );
        assert!(got_row.iter().all(|v| v.is_finite()), "row {r} has non-finite value");
        if r == 0 {
            assert!(
                got_row.iter().all(|&v| v == 0.0),
                "all-zero BF16 row should roundtrip to exact zero"
            );
        } else {
            let cos = cosine_sim(&ref_row, &got_row);
            let max_err = ref_row
                .iter()
                .zip(got_row.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                cos > 0.9992,
                "row {r} BF16->Q6_K embedding cosine too low: {cos:.6} (max_err={max_err:.5})"
            );
            assert!(
                max_err < 0.02,
                "row {r} BF16->Q6_K embedding max abs error too high: {max_err:.5}"
            );
        }
    }

    // Verify all non-quantized hot dense and MoE tensors are preserved byte-for-byte
    for (name, ty, orig) in [
        ("blk.0.ffn_gate_up_exps.weight", GgmlType::Q8_0, &gate_up_exps),
        ("blk.0.ffn_down_exps.weight", GgmlType::Q8_0, &down_exps),
        ("token_embd_norm.weight", GgmlType::F32, &embd_norm),
        ("blk.0.attn_norm.weight", GgmlType::F32, &attn_norm),
        ("blk.0.attn_q.weight", GgmlType::Q8_0, &attn_q),
        ("output.weight", GgmlType::Q8_0, &output_w),
    ] {
        let info = reopened.tensor_info(name).unwrap();
        assert_eq!(info.ggml_type, ty, "{name} type should remain unchanged");
        assert_eq!(reopened.tensor_bytes(info), orig.as_slice(), "{name} bytes changed");
    }

    // 2. End-to-end PocketEngine::load roundtrip on a synthetic Llama model with BF16 token_embd -> Q6_K
    let llama_src = std::env::temp_dir().join("pocketrs_repack_bf16_llama_in.gguf");
    let llama_dst = std::env::temp_dir().join("pocketrs_repack_bf16_llama_out.gguf");
    {
        let mut lw = GgufWriter::new();
        let emb_dim = 256usize;
        let ff_dim = 512usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let kv_dim = (emb_dim / n_head) * n_head_kv;
        let lvocab = 32usize;

        lw.add_meta("general.architecture", WriterMeta::Str("llama".into()));
        lw.add_meta("general.name", WriterMeta::Str("SyntheticLlamaBf16Embd".into()));
        lw.add_meta("llama.context_length", WriterMeta::U32(128));
        lw.add_meta("llama.embedding_length", WriterMeta::U32(emb_dim as u32));
        lw.add_meta("llama.block_count", WriterMeta::U32(1));
        lw.add_meta("llama.attention.head_count", WriterMeta::U32(n_head as u32));
        lw.add_meta("llama.attention.head_count_kv", WriterMeta::U32(n_head_kv as u32));
        lw.add_meta("llama.feed_forward_length", WriterMeta::U32(ff_dim as u32));
        lw.add_meta("llama.attention.layer_norm_rms_epsilon", WriterMeta::F32(1e-5));
        lw.add_meta("llama.rope.freq_base", WriterMeta::F32(10000.0));
        lw.add_meta("tokenizer.ggml.model", WriterMeta::Str("llama".into()));
        lw.add_meta("tokenizer.ggml.bos_token_id", WriterMeta::U32(1));
        lw.add_meta("tokenizer.ggml.eos_token_id", WriterMeta::U32(2));
        let tokens: Vec<String> = (0..lvocab)
            .map(|i| match i {
                0 => "<unk>".into(),
                1 => "<s>".into(),
                2 => "</s>".into(),
                _ => format!("\u{2581}w{i}"),
            })
            .collect();
        let scores: Vec<f32> = (0..lvocab).map(|i| -(i as f32) * 0.01).collect();
        let types: Vec<i32> = (0..lvocab).map(|i| if i < 3 { 3 } else { 1 }).collect();
        lw.add_meta("tokenizer.ggml.tokens", WriterMeta::StrArray(tokens));
        lw.add_meta("tokenizer.ggml.scores", WriterMeta::F32Array(scores));
        lw.add_meta("tokenizer.ggml.token_type", WriterMeta::I32Array(types));

        let ones = encode_f32(&vec![1.0f32; emb_dim]);
        lw.add_tensor(
            "token_embd.weight",
            &[emb_dim, lvocab],
            GgmlType::BF16,
            encode_bf16(&det_vec(lvocab * emb_dim, 55501, 0.25)),
        );
        lw.add_tensor("output_norm.weight", &[emb_dim], GgmlType::F32, ones.clone());
        lw.add_tensor("output.weight", &[emb_dim, lvocab], GgmlType::Q8_0, make_q8_mat(lvocab, emb_dim, 55502));
        lw.add_tensor("blk.0.attn_norm.weight", &[emb_dim], GgmlType::F32, ones.clone());
        lw.add_tensor("blk.0.attn_q.weight", &[emb_dim, emb_dim], GgmlType::Q8_0, make_q8_mat(emb_dim, emb_dim, 55503));
        lw.add_tensor("blk.0.attn_k.weight", &[emb_dim, kv_dim], GgmlType::Q8_0, make_q8_mat(kv_dim, emb_dim, 55504));
        lw.add_tensor("blk.0.attn_v.weight", &[emb_dim, kv_dim], GgmlType::Q8_0, make_q8_mat(kv_dim, emb_dim, 55505));
        lw.add_tensor("blk.0.attn_output.weight", &[emb_dim, emb_dim], GgmlType::Q8_0, make_q8_mat(emb_dim, emb_dim, 55506));
        lw.add_tensor("blk.0.ffn_norm.weight", &[emb_dim], GgmlType::F32, ones);
        lw.add_tensor("blk.0.ffn_gate.weight", &[emb_dim, ff_dim], GgmlType::Q8_0, make_q8_mat(ff_dim, emb_dim, 55507));
        lw.add_tensor("blk.0.ffn_up.weight", &[emb_dim, ff_dim], GgmlType::Q8_0, make_q8_mat(ff_dim, emb_dim, 55508));
        lw.add_tensor("blk.0.ffn_down.weight", &[ff_dim, emb_dim], GgmlType::Q8_0, make_q8_mat(emb_dim, ff_dim, 55509));
        lw.write_to_file(&llama_src).unwrap();
    }

    let lrep = repack_gguf(&llama_src, &llama_dst, &opts).unwrap();
    assert_eq!(lrep.tensors_quantized, 1);

    let cfg = EngineConfig {
        context_length: Some(64),
        threads: Some(2),
        prefetch_mmap: false,
    };
    let mut orig_eng = PocketEngine::load(&llama_src, cfg.clone()).unwrap();
    let mut rep_eng = PocketEngine::load(&llama_dst, cfg).unwrap();

    let prompt_toks = [1u32, 4, 7, 11, 15];
    orig_eng.eval_batch(&prompt_toks, 0, true).unwrap();
    rep_eng.eval_batch(&prompt_toks, 0, true).unwrap();
    assert!(rep_eng.logits().iter().all(|v| v.is_finite()));
    let logit_cos = cosine_sim(orig_eng.logits(), rep_eng.logits());
    assert!(
        logit_cos > 0.999,
        "repacked BF16->Q6_K model logits diverged from BF16 original: cosine={logit_cos:.6}"
    );

    let _ = std::fs::remove_file(&src_path);
    let _ = std::fs::remove_file(&dst_path);
    let _ = std::fs::remove_file(&llama_src);
    let _ = std::fs::remove_file(&llama_dst);
}

#[test]
fn repack_guards_inplace_clobber_unsupported_quant_and_small_magnitude_blocks() {
    use pocket_engine::gguf::{GgufWriter, WriterMeta};
    use pocket_engine::repack::{
        quantize_row_iq4_xs_bytes, quantize_row_q4_k_bytes, quantize_row_q6_k_bytes, repack_gguf,
        requantize_tensor, RepackOptions,
    };

    // 1. Small-magnitude non-zero blocks (amax = 1e-4, where max_abs_d / 127 < f16 min subnormal)
    // must NOT silently flush to zero in Q6_K, IQ4_XS, or Q4_K.
    let tiny_row = det_vec(512, 90909, 1e-4);
    for (ty, min_cos) in [
        (GgmlType::Q6K, 0.995),
        (GgmlType::IQ4XS, 0.985),
        (GgmlType::Q4K, 0.985),
    ] {
        let mut qbuf = vec![0u8; (512 / ty.block_size()) * ty.type_size()];
        match ty {
            GgmlType::Q6K => quantize_row_q6_k_bytes(&tiny_row, &mut qbuf),
            GgmlType::IQ4XS => quantize_row_iq4_xs_bytes(&tiny_row, &mut qbuf),
            GgmlType::Q4K => quantize_row_q4_k_bytes(&tiny_row, &mut qbuf),
            _ => unreachable!(),
        }
        let mut deq = vec![0.0f32; 512];
        dequantize_row(ty, &qbuf, &mut deq);
        let max_deq = deq.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(
            max_deq > 5e-5,
            "{} silently zeroed small-magnitude block (max_deq={max_deq})",
            ty.name()
        );
        let cos = cosine_sim(&tiny_row, &deq);
        assert!(
            cos > min_cos,
            "{} small-magnitude cosine too low: {cos:.6} < {min_cos}",
            ty.name()
        );
    }

    // 2. Same-path in-place repack must error cleanly without truncating or corrupting the input file.
    let src_path = std::env::temp_dir().join("pocketrs_repack_guard_in.gguf");
    let dst_path = std::env::temp_dir().join("pocketrs_repack_guard_out.gguf");
    let _ = std::fs::remove_file(&dst_path);

    let mut w = GgufWriter::new();
    w.add_meta("general.architecture", WriterMeta::Str("inkling2".into()));
    w.add_tensor("token_embd.weight", &[256, 2], GgmlType::F32, encode_f32(&det_vec(512, 123, 0.2)));
    w.write_to_file(&src_path).unwrap();
    let orig_bytes = std::fs::read(&src_path).unwrap();

    let inplace_err = repack_gguf(&src_path, &src_path, &RepackOptions::default());
    assert!(inplace_err.is_err(), "in-place repack_gguf(p, p) must fail instead of truncating source");
    assert_eq!(
        std::fs::read(&src_path).unwrap(),
        orig_bytes,
        "source file was modified after rejected in-place repack"
    );

    // 3. Unsupported target quant types must return Err(UnsupportedQuant) cleanly (no worker panic, no output file).
    let bad_opts = RepackOptions {
        embd_quant: Some(GgmlType::IQ2S),
        ..RepackOptions::default()
    };
    assert!(
        repack_gguf(&src_path, &dst_path, &bad_opts).is_err(),
        "repack_gguf must reject unsupported embd_quant"
    );
    assert!(
        !dst_path.exists(),
        "rejected repack_gguf should not create a partial output file"
    );
    let raw_f32 = encode_f32(&det_vec(512, 456, 0.2));
    assert!(
        requantize_tensor(GgmlType::F32, &raw_f32, &[256, 2], GgmlType::F16).is_err(),
        "requantize_tensor must return Err for unsupported dst_type instead of panicking"
    );

    let _ = std::fs::remove_file(&src_path);
    let _ = std::fs::remove_file(&dst_path);
}

#[test]
fn moe_inkling2_grouped_batch_is_bit_exact_deterministic_across_thread_counts() {
    use pocket_engine::pool;
    use pocket_engine::simd::moe_inkling2_grouped_batch;

    let n_embd = 256;
    let n_ff = 256;
    let n_experts = 6;
    let gu_ty = GgmlType::IQ2S;
    let dn_ty = GgmlType::IQ4NL;
    let gu_row_bytes = (n_embd / gu_ty.block_size()) * gu_ty.type_size();
    let gu_exp_bytes = (2 * n_ff) * gu_row_bytes;
    let dn_row_bytes = (n_ff / dn_ty.block_size()) * dn_ty.type_size();
    let dn_exp_bytes = n_embd * dn_row_bytes;

    let make_tensor = |ty: GgmlType, total_rows: usize, ncols: usize, seed: u64| -> Vec<u8> {
        let nb = ncols / ty.block_size();
        let blk_sz = ty.type_size();
        let row_bytes = nb * blk_sz;
        let mut raw = vec![0u8; total_rows * row_bytes];
        let mut s = seed;
        for r in 0..total_rows {
            for b in 0..nb {
                let off = r * row_bytes + b * blk_sz;
                raw[off] = 0x00;
                raw[off + 1] = 0x34;
                for k in 2..blk_sz {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    raw[off + k] = (s >> 56) as u8;
                }
            }
        }
        raw
    };

    let w_gu = make_tensor(gu_ty, n_experts * 2 * n_ff, n_embd, 0xABCD);
    let w_dn = make_tensor(dn_ty, n_experts * n_embd, n_ff, 0xDCBA);
    let batch = 4;
    let x_batch = det_vec(batch * n_embd, 44444, 0.5);
    let active: Vec<(usize, Vec<(usize, f32)>)> = (0..n_experts)
        .map(|e| (e, (0..batch).map(|t| (t, 0.1 + 0.07 * ((e + t) as f32))).collect()))
        .collect();

    let prev_threads = pool::num_threads();
    pool::configure(1);
    let mut ref_bits = vec![0.0f32; batch * n_embd];
    moe_inkling2_grouped_batch(
        gu_ty, &w_gu, gu_exp_bytes, gu_row_bytes, None,
        dn_ty, &w_dn, dn_exp_bytes, dn_row_bytes, None,
        n_embd, n_ff, 4.0, 25.0, batch, &x_batch, &active, &mut ref_bits,
    );

    pool::configure(4);
    for run in 0..4 {
        let mut got = vec![0.0f32; batch * n_embd];
        moe_inkling2_grouped_batch(
            gu_ty, &w_gu, gu_exp_bytes, gu_row_bytes, None,
            dn_ty, &w_dn, dn_exp_bytes, dn_row_bytes, None,
            n_embd, n_ff, 4.0, 25.0, batch, &x_batch, &active, &mut got,
        );
        for (i, (&a, &b)) in ref_bits.iter().zip(got.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "run {run} idx {i} bit-exact mismatch between 1T and 4T: {a} vs {b}"
            );
        }
    }
    pool::configure(prev_threads);
}

#[test]
fn adaptive_spec_controller_scales_up_down_and_bypasses() {
    use pocket_engine::AdaptiveSpecController;

    let mut ctrl = AdaptiveSpecController::new(2, 1, 3, 4);
    assert_eq!(ctrl.current_k(), 2);

    // Sustained high acceptance (code/JSON) scales k_draft up to max_k = 3
    for _ in 0..4 {
        let k = ctrl.next_draft_len(3);
        assert!(k >= 2);
        ctrl.observe(k, k);
    }
    assert_eq!(ctrl.current_k(), 3);

    // Consecutive zero-accept steps trigger cooldown bypass (k = 0 for probe_interval steps)
    for _ in 0..3 {
        let k = ctrl.next_draft_len(3);
        assert!(k > 0);
        ctrl.observe(k, 0);
    }
    assert_eq!(ctrl.current_k(), 1);
    for _ in 0..4 {
        assert_eq!(ctrl.next_draft_len(3), 0);
    }
    assert_eq!(ctrl.total_bypassed_steps, 4);

    // Probe step after cooldown re-engages with k = 1, then scales back up on hits
    let probe = ctrl.next_draft_len(3);
    assert_eq!(probe, 1);
    for _ in 0..6 {
        let k = ctrl.next_draft_len(3);
        ctrl.observe(k, k);
    }
    assert!(ctrl.current_k() >= 2);
}

#[test]
fn system_prompt_kv_prefix_cache_survives_reset_exact() {
    use pocket_engine::ChatMessage;

    let path = std::env::temp_dir().join("pocketrs_test_sys_prefix_cache.gguf");
    write_synthetic_llama_gguf(&path, GgmlType::Q8_0, 2, 256, 512, 4, 2, 256).unwrap();

    let mut eng = PocketEngine::load(
        &path,
        EngineConfig {
            context_length: Some(128),
            threads: Some(2),
            prefetch_mmap: false,
        },
    )
    .unwrap();
    let params = SamplingParams {
        temperature: 0.0,
        max_tokens: 8,
        repeat_penalty: 1.0,
        ..SamplingParams::default()
    };

    let sys = ChatMessage {
        role: "system".into(),
        content: "You are Hako, a fast private local assistant on Android.".into(),
    };

    // Turn 1 populates the pinned system-prompt KV prefix snapshot
    let (_, st1) = eng
        .generate_chat(
            &[
                sys.clone(),
                ChatMessage { role: "user".into(), content: "Hello world".into() },
            ],
            &params,
            None,
            |_| {},
        )
        .unwrap();
    assert_eq!(st1.cached_prefix_tokens, 0);
    assert!(eng.prefix_cache_entries() >= 1);

    // Simulate `+ New chat` (`reset_kv`): pinned system-prompt KV snapshot MUST survive!
    eng.reset_kv();
    let msgs2 = vec![
        sys.clone(),
        ChatMessage { role: "user".into(), content: "Explain memory mapping".into() },
    ];
    let (cached_text, st2) = eng.generate_chat(&msgs2, &params, None, |_| {}).unwrap();
    assert!(
        st2.cached_prefix_tokens >= 4,
        "expected system-prompt KV cache hit after reset_kv, got {}",
        st2.cached_prefix_tokens
    );

    // Verify exact parity against a cold engine with empty prefix cache
    eng.clear_prefix_cache();
    eng.reset_kv();
    let (cold_text, st_cold) = eng.generate_chat(&msgs2, &params, None, |_| {}).unwrap();
    assert_eq!(st_cold.cached_prefix_tokens, 0);
    assert_eq!(cached_text, cold_text, "KV prefix cache output diverged from cold eval");

    let _ = std::fs::remove_file(&path);
}

#[test]
fn iq3_xxs_dequant_matvec_and_matmat_parity() {
    use pocket_engine::simd::matmat;

    assert_eq!(GgmlType::from_u32(18).unwrap(), GgmlType::IQ3XXS);
    assert_eq!(GgmlType::IQ3XXS.block_size(), 256);
    assert_eq!(GgmlType::IQ3XXS.type_size(), 98);

    let nrows = 72;
    let ncols = 512;
    let nblk = ncols / 256;
    let row_bytes = nblk * 98;
    let mut w_bytes = vec![0u8; nrows * row_bytes];
    let mut state = 0x517C_C1B7_2722_0A95u64;
    for r in 0..nrows {
        for b in 0..nblk {
            let off = r * row_bytes + b * 98;
            // Realistic positive f16 scale `d`
            let d_bits = f32_to_f16(0.02 + ((r + b) % 7) as f32 * 0.005).to_le_bytes();
            w_bytes[off] = d_bits[0];
            w_bytes[off + 1] = d_bits[1];
            for k in 2..98 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                w_bytes[off + k] = (state >> 24) as u8;
            }
        }
    }

    let batch = 5;
    let xs = det_vec(batch * ncols, 0xCAFE_BABE, 1.3);
    let mut deq_row = vec![0.0f32; ncols];
    let mut ref_mat = vec![0.0f32; batch * nrows];
    for r in 0..nrows {
        dequantize_row(
            GgmlType::IQ3XXS,
            &w_bytes[r * row_bytes..(r + 1) * row_bytes],
            &mut deq_row,
        );
        for t in 0..batch {
            ref_mat[t * nrows + r] = dot_f32(&deq_row, &xs[t * ncols..(t + 1) * ncols]);
        }
    }

    let mut cache = ActivationCache::default();
    let mut mv_out = vec![0.0f32; nrows];
    matvec(GgmlType::IQ3XXS, &w_bytes, nrows, ncols, &xs[..ncols], &mut mv_out, &mut cache);
    let cos_mv = cosine_sim(&ref_mat[..nrows], &mv_out);
    assert!(cos_mv >= 0.9995, "IQ3_XXS matvec cosine too low: {cos_mv:.6}");

    let mut mm_out = vec![0.0f32; batch * nrows];
    matmat(GgmlType::IQ3XXS, &w_bytes, nrows, ncols, batch, &xs, &mut mm_out);
    for t in 0..batch {
        let cos_t = cosine_sim(&ref_mat[t * nrows..(t + 1) * nrows], &mm_out[t * nrows..(t + 1) * nrows]);
        assert!(cos_t >= 0.9995, "IQ3_XXS matmat token {t} cosine too low: {cos_t:.6}");
    }
}

#[test]
fn gemma3_dual_rope_swa_and_query_scale_batch_parity() {
    use pocket_engine::gguf::{GgufWriter, WriterMeta};
    use pocket_engine::model::{ArchKind, KvCache, Scratchpad, TransformerModel};
    use pocket_engine::ChatTemplate;

    let path = std::env::temp_dir().join("pocketrs_test_gemma3.gguf");
    let n_layer = 6usize; // 5 local SWA + 1 global layer (index 5)
    let n_embd = 64usize;
    let n_ff = 128usize;
    let n_head = 2usize;
    let n_head_kv = 1usize;
    let head_dim = 32usize;
    let vocab = 64usize;

    let mut w = GgufWriter::new();
    w.add_meta("general.architecture", WriterMeta::Str("gemma3".into()));
    w.add_meta("general.name", WriterMeta::Str("synthetic-gemma3".into()));
    w.add_meta("gemma3.block_count", WriterMeta::U32(n_layer as u32));
    w.add_meta("gemma3.embedding_length", WriterMeta::U32(n_embd as u32));
    w.add_meta("gemma3.feed_forward_length", WriterMeta::U32(n_ff as u32));
    w.add_meta("gemma3.attention.head_count", WriterMeta::U32(n_head as u32));
    w.add_meta("gemma3.attention.head_count_kv", WriterMeta::U32(n_head_kv as u32));
    w.add_meta("gemma3.attention.key_length", WriterMeta::U32(head_dim as u32));
    w.add_meta("gemma3.attention.layer_norm_rms_epsilon", WriterMeta::F32(1e-6));
    w.add_meta("gemma3.attention.query_pre_attn_scalar", WriterMeta::F32(256.0));
    w.add_meta("gemma3.attention.sliding_window", WriterMeta::U32(4));
    w.add_meta("gemma3.attention.sliding_window_pattern", WriterMeta::U32(6));
    w.add_meta("gemma3.rope.freq_base", WriterMeta::F32(1_000_000.0));
    w.add_meta("gemma3.rope.freq_base_swa", WriterMeta::F32(10_000.0));
    w.add_meta("gemma3.rope.scaling.factor", WriterMeta::F32(8.0));
    w.add_meta("gemma3.context_length", WriterMeta::U32(128));
    w.add_meta("tokenizer.ggml.model", WriterMeta::Str("llama".into()));
    let mut toks = vec!["<unk>".into(), "<bos>".into(), "<eos>".into(), "<start_of_turn>".into(), "<end_of_turn>".into()];
    for i in toks.len()..vocab {
        toks.push(format!("▁t{i}"));
    }
    w.add_meta("tokenizer.ggml.tokens", WriterMeta::StrArray(toks));
    w.add_meta("tokenizer.ggml.scores", WriterMeta::F32Array(vec![0.0; vocab]));
    w.add_meta("tokenizer.ggml.token_type", WriterMeta::I32Array(vec![1; vocab]));
    w.add_meta("tokenizer.ggml.bos_token_id", WriterMeta::U32(1));
    w.add_meta("tokenizer.ggml.eos_token_id", WriterMeta::U32(2));

    let ones = |n: usize| encode_f32(&vec![1.0f32; n]);
    let mat = |rows: usize, cols: usize, seed: u64| encode_f32(&det_vec(rows * cols, seed, 0.08));

    w.add_tensor("token_embd.weight", &[n_embd, vocab], GgmlType::F32, mat(vocab, n_embd, 10));
    w.add_tensor("output_norm.weight", &[n_embd], GgmlType::F32, ones(n_embd));
    for l in 0..n_layer {
        let s = 100 + (l as u64) * 31;
        w.add_tensor(format!("blk.{l}.attn_norm.weight"), &[n_embd], GgmlType::F32, ones(n_embd));
        w.add_tensor(format!("blk.{l}.attn_q.weight"), &[n_embd, n_head * head_dim], GgmlType::F32, mat(n_head * head_dim, n_embd, s + 1));
        w.add_tensor(format!("blk.{l}.attn_k.weight"), &[n_embd, n_head_kv * head_dim], GgmlType::F32, mat(n_head_kv * head_dim, n_embd, s + 2));
        w.add_tensor(format!("blk.{l}.attn_v.weight"), &[n_embd, n_head_kv * head_dim], GgmlType::F32, mat(n_head_kv * head_dim, n_embd, s + 3));
        w.add_tensor(format!("blk.{l}.attn_q_norm.weight"), &[head_dim], GgmlType::F32, ones(head_dim));
        w.add_tensor(format!("blk.{l}.attn_k_norm.weight"), &[head_dim], GgmlType::F32, ones(head_dim));
        w.add_tensor(format!("blk.{l}.attn_output.weight"), &[n_head * head_dim, n_embd], GgmlType::F32, mat(n_embd, n_head * head_dim, s + 4));
        w.add_tensor(format!("blk.{l}.post_attention_norm.weight"), &[n_embd], GgmlType::F32, ones(n_embd));
        w.add_tensor(format!("blk.{l}.ffn_norm.weight"), &[n_embd], GgmlType::F32, ones(n_embd));
        w.add_tensor(format!("blk.{l}.ffn_gate.weight"), &[n_embd, n_ff], GgmlType::F32, mat(n_ff, n_embd, s + 5));
        w.add_tensor(format!("blk.{l}.ffn_up.weight"), &[n_embd, n_ff], GgmlType::F32, mat(n_ff, n_embd, s + 6));
        w.add_tensor(format!("blk.{l}.ffn_down.weight"), &[n_ff, n_embd], GgmlType::F32, mat(n_embd, n_ff, s + 7));
        w.add_tensor(format!("blk.{l}.post_ffw_norm.weight"), &[n_embd], GgmlType::F32, ones(n_embd));
    }
    w.write_to_file(&path).unwrap();

    let gguf = GgufFile::open(&path).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();
    assert_eq!(tok.chat_template, ChatTemplate::Gemma);

    let model = TransformerModel::from_gguf(&gguf, Some(64)).unwrap();
    assert_eq!(model.config.arch, ArchKind::Gemma3);
    assert_eq!(model.config.swa_pattern, vec![true, true, true, true, true, false]);
    assert!((model.config.attn_scale - (1.0 / 16.0)).abs() < 1e-6);
    assert!((model.config.rope_freq_scale - 0.125).abs() < 1e-6);

    let seq = [1u32, 7, 12, 19, 25, 31, 40];
    let mut kv_tok = KvCache::new_checked(n_layer, 64, model.config.kv_dim(), head_dim);
    let mut s_tok = Scratchpad::new(&model.config);
    for (i, &tid) in seq.iter().enumerate() {
        model.forward_token(&gguf, tid, i, &mut kv_tok, &mut s_tok, i + 1 == seq.len()).unwrap();
    }

    let mut kv_bat = KvCache::new_checked(n_layer, 64, model.config.kv_dim(), head_dim);
    let mut s_bat = Scratchpad::new(&model.config);
    model.forward_batch(&gguf, &seq, 0, &mut kv_bat, &mut s_bat, true).unwrap();

    let cos = cosine_sim(&s_tok.logits, &s_bat.logits);
    assert!(cos >= 0.9999, "Gemma 3 batch vs token logits mismatch: {cos:.6}");

    let _ = std::fs::remove_file(&path);
}

#[test]
fn disk_kv_prefix_cache_survives_cold_reload_exact() {
    use pocket_engine::ChatMessage;

    let path = std::env::temp_dir().join("pocketrs_test_disk_kv.gguf");
    let kv_dir = std::env::temp_dir().join("pocketrs_test_disk_kv_dir");
    let _ = std::fs::remove_dir_all(&kv_dir);
    write_synthetic_llama_gguf(&path, GgmlType::Q8_0, 2, 256, 512, 4, 2, 256).unwrap();

    let params = SamplingParams {
        temperature: 0.0,
        max_tokens: 8,
        repeat_penalty: 1.0,
        ..SamplingParams::default()
    };
    let sys = ChatMessage {
        role: "system".into(),
        content: "You are Hako, a fast private local assistant on Android.".into(),
    };

    // Process 1: cold run saves pinned system-prompt KV snapshot to disk
    {
        let mut eng1 = PocketEngine::load(
            &path,
            EngineConfig {
                context_length: Some(128),
                threads: Some(2),
                prefetch_mmap: false,
            },
        )
        .unwrap();
        assert_eq!(eng1.set_kv_cache_dir(&kv_dir), 0);
        let (_, st1) = eng1
            .generate_chat(
                &[
                    sys.clone(),
                    ChatMessage { role: "user".into(), content: "First cold prompt".into() },
                ],
                &params,
                None,
                |_| {},
            )
            .unwrap();
        assert_eq!(st1.cached_prefix_tokens, 0);
    }

    // Process 2: brand-new PocketEngine loads disk KV snapshot on boot and hits cache on Turn 1!
    let msgs2 = vec![
        sys.clone(),
        ChatMessage { role: "user".into(), content: "Second prompt after app restart".into() },
    ];
    let restored_text = {
        let mut eng2 = PocketEngine::load(
            &path,
            EngineConfig {
                context_length: Some(128),
                threads: Some(2),
                prefetch_mmap: false,
            },
        )
        .unwrap();
        let preloaded = eng2.set_kv_cache_dir(&kv_dir);
        assert!(preloaded >= 4, "expected disk KV reload >= 4 tokens, got {preloaded}");
        let (txt, st2) = eng2.generate_chat(&msgs2, &params, None, |_| {}).unwrap();
        assert_eq!(st2.cached_prefix_tokens, preloaded);
        txt
    };

    // Compare against completely cold run (no disk cache)
    let cold_text = {
        let mut eng3 = PocketEngine::load(
            &path,
            EngineConfig {
                context_length: Some(128),
                threads: Some(2),
                prefetch_mmap: false,
            },
        )
        .unwrap();
        let (txt, st3) = eng3.generate_chat(&msgs2, &params, None, |_| {}).unwrap();
        assert_eq!(st3.cached_prefix_tokens, 0);
        txt
    };

    assert_eq!(restored_text, cold_text, "disk KV cache output diverged from cold boot");
    let _ = std::fs::remove_dir_all(&kv_dir);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn tokenizer_preserves_think_delimiters_even_when_control() {
    let path = std::env::temp_dir().join(format!(
        "pocket_think_tok_{}.gguf",
        std::process::id()
    ));
    let vocab = [
        "<|endoftext|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "Hello",
        "world",
    ];
    // Mark control tokens with token_type = 3 (CONTROL), including <think> and </think> as Qwen3 does.
    let ttypes: [i32; 6] = [3, 3, 3, 3, 1, 1];

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes()); // version 3
    bytes.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
    bytes.extend_from_slice(&5u64.to_le_bytes()); // 5 metadata KVs
    // 1. general.architecture = "qwen3" (type 8 = STRING)
    push_str(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut bytes, "qwen3");
    // 2. tokenizer.ggml.model = "gpt2"
    push_str(&mut bytes, "tokenizer.ggml.model");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut bytes, "gpt2");
    // 3. tokenizer.ggml.tokens (type 9 = ARRAY of 8 = STRING)
    push_str(&mut bytes, "tokenizer.ggml.tokens");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&8u32.to_le_bytes());
    bytes.extend_from_slice(&(vocab.len() as u64).to_le_bytes());
    for v in &vocab {
        push_str(&mut bytes, v);
    }
    // 4. tokenizer.ggml.token_type (type 9 = ARRAY of 5 = INT32)
    push_str(&mut bytes, "tokenizer.ggml.token_type");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&5u32.to_le_bytes());
    bytes.extend_from_slice(&(ttypes.len() as u64).to_le_bytes());
    for t in &ttypes {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    // 5. tokenizer.ggml.eos_token_id = 1 (type 4 = UINT32)
    push_str(&mut bytes, "tokenizer.ggml.eos_token_id");
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes());

    std::fs::write(&path, bytes).unwrap();

    let gguf = GgufFile::open(&path).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();
    // Control tokens <|endoftext|> and <|im_end|> stay stripped, while <think> and </think> pass through.
    assert_eq!(tok.decode(&[0, 1]), "");
    assert_eq!(tok.decode(&[2, 4, 3, 5]), "<think>Hello</think>world");
    let _ = std::fs::remove_file(&path);
}
