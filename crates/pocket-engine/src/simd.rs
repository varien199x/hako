use crate::gguf::GgmlType;
use crate::iq_grids::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    KVALUES_IQ4NL,
};
use crate::pool;
use crate::quant::{
    bf16_to_f32, f16_to_f32, get_scale_min_k4, quantize_row_q8_0, quantize_row_q8_k, read_f16_le,
    unpack_q3k_scales, BlockQ8K, BlockQ8_0,
};

#[inline(always)]
pub fn uses_q8_0(t: GgmlType) -> bool {
    matches!(
        t,
        GgmlType::Q2_0 | GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::IQ4NL
    )
}

#[inline(always)]
pub fn uses_q8_k(t: GgmlType) -> bool {
    matches!(
        t,
        GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::IQ3XXS
            | GgmlType::IQ3S
            | GgmlType::IQ4XS
            | GgmlType::IQ1S
            | GgmlType::IQ1M
    )
}

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}
impl SyncMutPtr {
    #[inline(always)]
    fn ptr(self) -> *mut f32 {
        self.0
    }
}

/// Pre-quantized activation scratchpad reused across matvecs for a single vector `x`.
#[derive(Default)]
pub struct ActivationCache {
    pub q8_0: Vec<BlockQ8_0>,
    pub q8_k: Vec<BlockQ8K>,
}

/// Fused Q + K + V (+ optional Muse-Glimmer `attn_gate`) matvec sharing ONE input `x`:
/// Quantizes `x` ONCE and dispatches all 3 or 4 projections across ONE single thread-pool barrier!
#[allow(clippy::too_many_arguments)]
pub fn matvec_qkv_opt_gate(
    tq: GgmlType,
    wq: &[u8],
    rq: usize,
    tk: GgmlType,
    wk: &[u8],
    rk: usize,
    tv: GgmlType,
    wv: &[u8],
    rv: usize,
    gate: Option<(GgmlType, &[u8], &mut [f32])>,
    ncols: usize,
    x: &[f32],
    out_q: &mut [f32],
    out_k: &mut [f32],
    out_v: &mut [f32],
    act_cache: &mut ActivationCache,
) {
    let tg = gate.as_ref().map(|g| g.0);
    let need_q8_0 = uses_q8_0(tq) || uses_q8_0(tk) || uses_q8_0(tv) || tg.is_some_and(uses_q8_0);
    let need_q8_k = uses_q8_k(tq) || uses_q8_k(tk) || uses_q8_k(tv) || tg.is_some_and(uses_q8_k);
    if need_q8_0 {
        quantize_row_q8_0(x, &mut act_cache.q8_0);
    }
    if need_q8_k {
        quantize_row_q8_k(x, &mut act_cache.q8_k);
    }
    let q8_0 = &act_cache.q8_0;
    let q8_k = &act_cache.q8_k;

    let rb_q = (ncols / tq.block_size()) * tq.type_size();
    let rb_k = (ncols / tk.block_size()) * tk.type_size();
    let rb_v = (ncols / tv.block_size()) * tv.type_size();
    let rg = gate.as_ref().map(|g| g.2.len()).unwrap_or(0);
    let total_rows = rq + rk + rv + rg;

    let pq = SyncMutPtr(out_q.as_mut_ptr());
    let pk = SyncMutPtr(out_k.as_mut_ptr());
    let pv = SyncMutPtr(out_v.as_mut_ptr());
    let (t_ag, w_ag, rb_ag, pag) = match gate {
        Some((t, w, out)) => (
            t,
            w,
            (ncols / t.block_size()) * t.type_size(),
            SyncMutPtr(out.as_mut_ptr()),
        ),
        None => (tq, &[][..], 0, SyncMutPtr(std::ptr::null_mut())),
    };

    pool::parallel_for_range(total_rows, 32, 2, |start, end| {
        // Dispatch disjoint sub-ranges across Q, K, V, and optional attn_gate in ONE spin barrier!
        let q_end = rq;
        let k_end = q_end + rk;
        let v_end = k_end + rv;

        if start < q_end {
            let s = start;
            let e = end.min(q_end);
            let out_sl = unsafe { std::slice::from_raw_parts_mut(pq.ptr().add(s), e - s) };
            eval_chunk_prequant(tq, wq, rb_q, s, out_sl, x, q8_0, q8_k);
        }
        if start < k_end && end > q_end {
            let s = start.saturating_sub(q_end);
            let e = end.min(k_end) - q_end;
            let out_sl = unsafe { std::slice::from_raw_parts_mut(pk.ptr().add(s), e - s) };
            eval_chunk_prequant(tk, wk, rb_k, s, out_sl, x, q8_0, q8_k);
        }
        if start < v_end && end > k_end {
            let s = start.saturating_sub(k_end);
            let e = end.min(v_end) - k_end;
            let out_sl = unsafe { std::slice::from_raw_parts_mut(pv.ptr().add(s), e - s) };
            eval_chunk_prequant(tv, wv, rb_v, s, out_sl, x, q8_0, q8_k);
        }
        if rg > 0 && end > v_end {
            let s = start.saturating_sub(v_end);
            let e = end.min(total_rows) - v_end;
            let out_sl = unsafe { std::slice::from_raw_parts_mut(pag.ptr().add(s), e - s) };
            eval_chunk_prequant(t_ag, w_ag, rb_ag, s, out_sl, x, q8_0, q8_k);
        }
    });
}

/// Fused FFN `gate` + `up` + gated activation (`SwiGLU` or `GeGLU`) in ONE single thread-pool pass!
/// Eliminates the second barrier, eliminates all `hb2` write/read memory traffic,
/// parallelizes all `expf`/`tanhf` activations across threads, and reuses L1-hot `x` across both rows!
#[allow(clippy::too_many_arguments)]
pub fn matvec_ffn_gated(
    t_gate: GgmlType,
    w_gate: &[u8],
    t_up: GgmlType,
    w_up: &[u8],
    nrows: usize,
    ncols: usize,
    x: &[f32],
    out_hb: &mut [f32],
    is_gelu: bool,
    act_cache: &mut ActivationCache,
) {
    debug_assert_eq!(out_hb.len(), nrows);
    let need_q8_0 = matches!(t_gate, GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0)
        || matches!(t_up, GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0);
    let need_q8_k = matches!(
        t_gate,
        GgmlType::Q4K | GgmlType::Q6K | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ3S
    ) || matches!(
        t_up,
        GgmlType::Q4K | GgmlType::Q6K | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ3S
    );
    if need_q8_0 {
        quantize_row_q8_0(x, &mut act_cache.q8_0);
    }
    if need_q8_k {
        quantize_row_q8_k(x, &mut act_cache.q8_k);
    }
    let q8_0 = &act_cache.q8_0;
    let q8_k = &act_cache.q8_k;
    let rb_g = (ncols / t_gate.block_size()) * t_gate.type_size();
    let rb_u = (ncols / t_up.block_size()) * t_up.type_size();

    #[cfg(target_arch = "x86_64")]
    let has_avx512 = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("f16c");
    #[cfg(target_arch = "aarch64")]
    let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

    let phb = SyncMutPtr(out_hb.as_mut_ptr());
    pool::parallel_for_range(nrows, 32, 1, |start, end| {
        for r in start..end {
            let rg = &w_gate[r * rb_g..(r + 1) * rb_g];
            let ru = &w_up[r * rb_u..(r + 1) * rb_u];

            let (g, u) = {
                #[cfg(target_arch = "x86_64")]
                {
                    if has_avx512 && t_gate == GgmlType::IQ2S && t_up == GgmlType::IQ2S {
                        unsafe { avx512_vec_dot_iq2_s_q8_k_pair(rg, ru, q8_k) }
                    } else if has_avx512 && t_gate == GgmlType::Q4K && t_up == GgmlType::Q4K {
                        unsafe { avx512_vec_dot_q4_k_q8_k_pair(rg, ru, q8_k) }
                    } else {
                        (
                            eval_row_prequant(t_gate, rg, x, q8_0, q8_k),
                            eval_row_prequant(t_up, ru, x, q8_0, q8_k),
                        )
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    if has_dotprod && t_gate == GgmlType::IQ2S && t_up == GgmlType::IQ2S {
                        unsafe { neon_dotprod_vec_dot_iq2_s_q8_k_pair(rg, ru, q8_k) }
                    } else if has_dotprod && t_gate == GgmlType::IQ2XS && t_up == GgmlType::IQ2XS {
                        unsafe { neon_dotprod_vec_dot_iq2_xs_q8_k_pair(rg, ru, q8_k) }
                    } else if has_dotprod && t_gate == GgmlType::Q4K && t_up == GgmlType::Q4K {
                        unsafe { neon_dotprod_vec_dot_q4_k_q8_k_pair(rg, ru, q8_k) }
                    } else if has_dotprod && t_gate == GgmlType::Q6K && t_up == GgmlType::Q6K {
                        unsafe { neon_dotprod_vec_dot_q6_k_q8_k_pair(rg, ru, q8_k) }
                    } else if has_dotprod && t_gate == GgmlType::Q4_0 && t_up == GgmlType::Q4_0 {
                        unsafe { neon_dotprod_vec_dot_q4_0_q8_0_pair(rg, ru, q8_0) }
                    } else {
                        (
                            eval_row_prequant(t_gate, rg, x, q8_0, q8_k),
                            eval_row_prequant(t_up, ru, x, q8_0, q8_k),
                        )
                    }
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                {
                    (
                        eval_row_prequant(t_gate, rg, x, q8_0, q8_k),
                        eval_row_prequant(t_up, ru, x, q8_0, q8_k),
                    )
                }
            };

            let val = if is_gelu {
                const SQRT_2_OVER_PI: f32 = 0.7978845608;
                let inner = SQRT_2_OVER_PI * (g + 0.044715 * g * g * g);
                (0.5 * g * (1.0 + inner.tanh())) * u
            } else {
                (g / (1.0 + (-g).exp())) * u
            };
            unsafe {
                *phb.ptr().add(r) = val;
            }
        }
    });
}

#[inline]
fn eval_row_prequant(
    w_type: GgmlType,
    row: &[u8],
    x: &[f32],
    q8_0: &[BlockQ8_0],
    q8_k: &[BlockQ8K],
) -> f32 {
    match w_type {
        GgmlType::Q2_0 => vec_dot_q2_0_q8_0(row, q8_0),
        GgmlType::Q4_0 => vec_dot_q4_0_q8_0(row, q8_0),
        GgmlType::Q8_0 => vec_dot_q8_0_q8_0(row, q8_0),
        GgmlType::Q5_0 => vec_dot_q5_0_q8_0(row, q8_0),
        GgmlType::IQ4NL => vec_dot_iq4_nl_q8_0(row, q8_0),
        GgmlType::Q4K => vec_dot_q4_k_q8_k(row, q8_k),
        GgmlType::Q5K => vec_dot_q5_k_q8_k(row, q8_k),
        GgmlType::Q6K => vec_dot_q6_k_q8_k(row, q8_k),
        GgmlType::IQ2XXS => vec_dot_iq2_xxs_q8_k(row, q8_k),
        GgmlType::IQ2S => vec_dot_iq2_s_q8_k(row, q8_k),
        GgmlType::IQ2XS => vec_dot_iq2_xs_q8_k(row, q8_k),
        GgmlType::IQ3XXS => vec_dot_iq3_xxs_q8_k(row, q8_k),
        GgmlType::IQ3S => vec_dot_iq3_s_q8_k(row, q8_k),
        GgmlType::IQ4XS => vec_dot_iq4_xs_q8_k(row, q8_k),
        GgmlType::IQ1S => vec_dot_iq1_s_q8_k(row, q8_k),
        GgmlType::IQ1M => vec_dot_iq1_m_q8_k(row, q8_k),
        GgmlType::F32 => vec_dot_f32_bytes(row, x),
        GgmlType::F16 => vec_dot_f16_bytes(row, x),
        GgmlType::BF16 => vec_dot_bf16_bytes(row, x),
        GgmlType::Q4_1 => vec_dot_q4_1_f32(row, x),
        GgmlType::Q5_1 => vec_dot_q5_1_f32(row, x),
        GgmlType::Q2K => vec_dot_q2_k_f32(row, x),
        GgmlType::Q3K => vec_dot_q3_k_f32(row, x),
        GgmlType::Q8_1 => vec_dot_q8_1_f32(row, x),
        GgmlType::Q8K => vec_dot_q8_k_f32(row, x),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_chunk_prequant(
    w_type: GgmlType,
    w_bytes: &[u8],
    row_bytes: usize,
    row_base: usize,
    out_chunk: &mut [f32],
    x: &[f32],
    q8_0: &[BlockQ8_0],
    q8_k: &[BlockQ8K],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(w_type, GgmlType::IQ2S | GgmlType::Q4K)
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            let n = out_chunk.len();
            let mut i = 0;
            while i + 2 <= n {
                let s0 = (row_base + i) * row_bytes;
                let s1 = s0 + row_bytes;
                let (v0, v1) = if w_type == GgmlType::IQ2S {
                    unsafe {
                        avx512_vec_dot_iq2_s_q8_k_pair(
                            &w_bytes[s0..s0 + row_bytes],
                            &w_bytes[s1..s1 + row_bytes],
                            q8_k,
                        )
                    }
                } else {
                    unsafe {
                        avx512_vec_dot_q4_k_q8_k_pair(
                            &w_bytes[s0..s0 + row_bytes],
                            &w_bytes[s1..s1 + row_bytes],
                            q8_k,
                        )
                    }
                };
                out_chunk[i] = v0;
                out_chunk[i + 1] = v1;
                i += 2;
            }
            if i < n {
                let s0 = (row_base + i) * row_bytes;
                out_chunk[i] = eval_row_prequant(w_type, &w_bytes[s0..s0 + row_bytes], x, q8_0, q8_k);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(
            w_type,
            GgmlType::IQ2S
                | GgmlType::IQ2XS
                | GgmlType::IQ3S
                | GgmlType::Q4K
                | GgmlType::Q6K
                | GgmlType::Q4_0
                | GgmlType::IQ4XS
        ) && std::arch::is_aarch64_feature_detected!("dotprod")
        {
            let n = out_chunk.len();
            let mut i = 0;
            while i + 2 <= n {
                let s0 = (row_base + i) * row_bytes;
                let s1 = s0 + row_bytes;
                let (v0, v1) = match w_type {
                    GgmlType::IQ2S => unsafe {
                        neon_dotprod_vec_dot_iq2_s_q8_k_pair(
                            &w_bytes[s0..s0 + row_bytes],
                            &w_bytes[s1..s1 + row_bytes],
                            q8_k,
                        )
                    },
                    GgmlType::IQ2XS => unsafe {
                        neon_dotprod_vec_dot_iq2_xs_q8_k_pair(
                            &w_bytes[s0..s0 + row_bytes],
                            &w_bytes[s1..s1 + row_bytes],
                            q8_k,
                        )
                    },
                    GgmlType::IQ3S => unsafe {
                        neon_dotprod_vec_dot_iq3_s_q8_k_pair(
                            &w_bytes[s0..s0 + row_bytes],
                            &w_bytes[s1..s1 + row_bytes],
                            q8_k,
                        )
                    },
                    GgmlType::IQ4XS => unsafe {
                        neon_dotprod_vec_dot_iq4_xs_q8_k_pair(
                            &w_bytes[s0..s0 + row_bytes],
                            &w_bytes[s1..s1 + row_bytes],
                            q8_k,
                        )
                    },
                    GgmlType::Q6K => unsafe {
                        neon_dotprod_vec_dot_q6_k_q8_k_pair(
                            &w_bytes[s0..s0 + row_bytes],
                            &w_bytes[s1..s1 + row_bytes],
                            q8_k,
                        )
                    },
                    GgmlType::Q4_0 => unsafe {
                        neon_dotprod_vec_dot_q4_0_q8_0_pair(
                            &w_bytes[s0..s0 + row_bytes],
                            &w_bytes[s1..s1 + row_bytes],
                            q8_0,
                        )
                    },
                    _ => unsafe {
                        neon_dotprod_vec_dot_q4_k_q8_k_pair(
                            &w_bytes[s0..s0 + row_bytes],
                            &w_bytes[s1..s1 + row_bytes],
                            q8_k,
                        )
                    },
                };
                out_chunk[i] = v0;
                out_chunk[i + 1] = v1;
                i += 2;
            }
            if i < n {
                let s0 = (row_base + i) * row_bytes;
                out_chunk[i] = eval_row_prequant(w_type, &w_bytes[s0..s0 + row_bytes], x, q8_0, q8_k);
            }
            return;
        }
    }
    for (i, slot) in out_chunk.iter_mut().enumerate() {
        let start = (row_base + i) * row_bytes;
        *slot = eval_row_prequant(w_type, &w_bytes[start..start + row_bytes], x, q8_0, q8_k);
    }
}

/// Fused pair of matvecs sharing the same input vector `x` (e.g. FFN gate + up).
/// Quantizes `x` ONCE and dispatches all rows across a single thread-pool pass.
pub fn matvec_pair(
    t1: GgmlType,
    w1: &[u8],
    r1: usize,
    t2: GgmlType,
    w2: &[u8],
    r2: usize,
    ncols: usize,
    x: &[f32],
    out1: &mut [f32],
    out2: &mut [f32],
    act_cache: &mut ActivationCache,
) {
    let need_q8_0 = uses_q8_0(t1) || uses_q8_0(t2);
    let need_q8_k = uses_q8_k(t1) || uses_q8_k(t2);
    if need_q8_0 {
        quantize_row_q8_0(x, &mut act_cache.q8_0);
    }
    if need_q8_k {
        quantize_row_q8_k(x, &mut act_cache.q8_k);
    }
    let q8_0 = &act_cache.q8_0;
    let q8_k = &act_cache.q8_k;
    // Run sequentially with shared pre-quantized activations so every thread streams one matrix
    // contiguously without nested fork-join contention or L2 cache thrashing.
    matvec_with_prequant(t1, w1, r1, ncols, x, q8_0, q8_k, out1);
    matvec_with_prequant(t2, w2, r2, ncols, x, q8_0, q8_k, out2);
}

/// Fused triple matvec sharing the same input vector `x` (e.g. attention Q, K, V).
/// Quantizes `x` ONCE and runs Q, K, V contiguously across the thread pool.
#[allow(clippy::too_many_arguments)]
pub fn matvec_triple(
    t1: GgmlType,
    w1: &[u8],
    r1: usize,
    t2: GgmlType,
    w2: &[u8],
    r2: usize,
    t3: GgmlType,
    w3: &[u8],
    r3: usize,
    ncols: usize,
    x: &[f32],
    out1: &mut [f32],
    out2: &mut [f32],
    out3: &mut [f32],
    act_cache: &mut ActivationCache,
) {
    let need_q8_0 = uses_q8_0(t1) || uses_q8_0(t2) || uses_q8_0(t3);
    let need_q8_k = uses_q8_k(t1) || uses_q8_k(t2) || uses_q8_k(t3);
    if need_q8_0 {
        quantize_row_q8_0(x, &mut act_cache.q8_0);
    }
    if need_q8_k {
        quantize_row_q8_k(x, &mut act_cache.q8_k);
    }
    let q8_0 = &act_cache.q8_0;
    let q8_k = &act_cache.q8_k;
    matvec_with_prequant(t1, w1, r1, ncols, x, q8_0, q8_k, out1);
    matvec_with_prequant(t2, w2, r2, ncols, x, q8_0, q8_k, out2);
    matvec_with_prequant(t3, w3, r3, ncols, x, q8_0, q8_k, out3);
}

/// Matrix-vector multiplication: `out[r] = dot(W[r, ..], x)`
/// where `W` has shape `[nrows, ncols]` stored row-major in GGML quantized format.
pub fn matvec(
    w_type: GgmlType,
    w_bytes: &[u8],
    nrows: usize,
    ncols: usize,
    x: &[f32],
    out: &mut [f32],
    act_cache: &mut ActivationCache,
) {
    debug_assert_eq!(x.len(), ncols);
    debug_assert_eq!(out.len(), nrows);

    if uses_q8_0(w_type) {
        quantize_row_q8_0(x, &mut act_cache.q8_0);
    } else if uses_q8_k(w_type) {
        quantize_row_q8_k(x, &mut act_cache.q8_k);
    }
    matvec_with_prequant(
        w_type,
        w_bytes,
        nrows,
        ncols,
        x,
        &act_cache.q8_0,
        &act_cache.q8_k,
        out,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn matvec_with_prequant(
    w_type: GgmlType,
    w_bytes: &[u8],
    nrows: usize,
    ncols: usize,
    x: &[f32],
    q8_0: &[BlockQ8_0],
    q8_k: &[BlockQ8K],
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), nrows);
    let row_bytes = (ncols / w_type.block_size()) * w_type.type_size();

    match w_type {
        GgmlType::Q4K
        | GgmlType::Q6K
        | GgmlType::Q4_0
        | GgmlType::IQ2S
        | GgmlType::IQ2XS
        | GgmlType::IQ3S
        | GgmlType::IQ4XS => {
            #[cfg(target_arch = "x86_64")]
            {
                if matches!(w_type, GgmlType::Q4K | GgmlType::IQ2S)
                    && std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                    && std::arch::is_x86_feature_detected!("f16c")
                {
                    if nrows < 64 || row_bytes * nrows < 32_768 {
                        eval_chunk_prequant(w_type, w_bytes, row_bytes, 0, out, x, q8_0, q8_k);
                    } else {
                        let pout = SyncMutPtr(out.as_mut_ptr());
                        pool::parallel_for_range(nrows, 32, 2, |start, end| {
                            let out_chunk = unsafe {
                                std::slice::from_raw_parts_mut(pout.ptr().add(start), end - start)
                            };
                            eval_chunk_prequant(
                                w_type,
                                w_bytes,
                                row_bytes,
                                start,
                                out_chunk,
                                x,
                                q8_0,
                                q8_k,
                            );
                        });
                    }
                    return;
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    if nrows < 64 || row_bytes * nrows < 32_768 {
                        eval_chunk_prequant(w_type, w_bytes, row_bytes, 0, out, x, q8_0, q8_k);
                    } else {
                        let pout = SyncMutPtr(out.as_mut_ptr());
                        pool::parallel_for_range(nrows, 32, 2, |start, end| {
                            let out_chunk = unsafe {
                                std::slice::from_raw_parts_mut(pout.ptr().add(start), end - start)
                            };
                            eval_chunk_prequant(
                                w_type,
                                w_bytes,
                                row_bytes,
                                start,
                                out_chunk,
                                x,
                                q8_0,
                                q8_k,
                            );
                        });
                    }
                    return;
                }
            }
            if w_type == GgmlType::Q4K {
                par_rows(out, w_bytes, row_bytes, |row| vec_dot_q4_k_q8_k(row, q8_k));
            } else if w_type == GgmlType::Q6K {
                par_rows(out, w_bytes, row_bytes, |row| vec_dot_q6_k_q8_k(row, q8_k));
            } else if w_type == GgmlType::Q4_0 {
                par_rows(out, w_bytes, row_bytes, |row| vec_dot_q4_0_q8_0(row, q8_0));
            } else if w_type == GgmlType::IQ2S {
                par_rows(out, w_bytes, row_bytes, |row| vec_dot_iq2_s_q8_k(row, q8_k));
            } else if w_type == GgmlType::IQ2XS {
                par_rows(out, w_bytes, row_bytes, |row| vec_dot_iq2_xs_q8_k(row, q8_k));
            } else if w_type == GgmlType::IQ4XS {
                par_rows(out, w_bytes, row_bytes, |row| vec_dot_iq4_xs_q8_k(row, q8_k));
            } else {
                par_rows(out, w_bytes, row_bytes, |row| vec_dot_iq3_s_q8_k(row, q8_k));
            }
        }
        GgmlType::Q2_0 => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_q2_0_q8_0(row, q8_0));
        }
        GgmlType::Q8_0 => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_q8_0_q8_0(row, q8_0));
        }
        GgmlType::Q5_0 => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_q5_0_q8_0(row, q8_0));
        }
        GgmlType::IQ4NL => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_iq4_nl_q8_0(row, q8_0));
        }
        GgmlType::Q5K => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_q5_k_q8_k(row, q8_k));
        }
        GgmlType::IQ2XXS => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_iq2_xxs_q8_k(row, q8_k));
        }
        GgmlType::IQ3XXS => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_iq3_xxs_q8_k(row, q8_k));
        }
        GgmlType::IQ1S => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_iq1_s_q8_k(row, q8_k));
        }
        GgmlType::IQ1M => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_iq1_m_q8_k(row, q8_k));
        }
        GgmlType::F32 => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_f32_bytes(row, x));
        }
        GgmlType::F16 => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_f16_bytes(row, x));
        }
        GgmlType::BF16 => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_bf16_bytes(row, x));
        }
        GgmlType::Q4_1 => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_q4_1_f32(row, x));
        }
        GgmlType::Q5_1 => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_q5_1_f32(row, x));
        }
        GgmlType::Q2K => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_q2_k_f32(row, x));
        }
        GgmlType::Q3K => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_q3_k_f32(row, x));
        }
        GgmlType::Q8_1 => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_q8_1_f32(row, x));
        }
        GgmlType::Q8K => {
            par_rows(out, w_bytes, row_bytes, |row| vec_dot_q8_k_f32(row, x));
        }
    }
}

/// Batched matrix-matrix multiplication for fast prompt prefill:
/// Computes `outs[t][r] = dot(W[r, ..], xs[t])` for `t in 0..batch`, reading each quantized weight
/// row from RAM **once** across all `batch` tokens (up to 8x-16x lower prefill memory traffic).
/// `xs` has length `batch * ncols` (`xs[t*ncols..(t+1)*ncols]`).
/// `outs` has length `batch * nrows` (`outs[t*nrows + r]`).
pub fn matmat(
    w_type: GgmlType,
    w_bytes: &[u8],
    nrows: usize,
    ncols: usize,
    batch: usize,
    xs: &[f32],
    outs: &mut [f32],
) {
    debug_assert_eq!(xs.len(), batch * ncols);
    debug_assert_eq!(outs.len(), batch * nrows);
    if batch == 1 {
        let mut cache = ActivationCache::default();
        matvec(w_type, w_bytes, nrows, ncols, xs, outs, &mut cache);
        return;
    }

    let row_bytes = (ncols / w_type.block_size()) * w_type.type_size();
    // Reuse a thread-local row-major scratch `[nrows * batch]` to avoid 400+ heap/mmap
    // allocations & Linux zero-page faults per speculative step (especially on 202k lm_head!).
    thread_local! {
        static ROW_MAJOR_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    ROW_MAJOR_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let need = nrows * batch;
        if guard.len() < need {
            guard.resize(need, 0.0);
        }
        let row_major = &mut guard[..need];

    match w_type {
        GgmlType::Q2_0 | GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::IQ4NL => {
            let mut xq: Vec<Vec<BlockQ8_0>> = Vec::with_capacity(batch);
            for t in 0..batch {
                let mut v = Vec::new();
                quantize_row_q8_0(&xs[t * ncols..(t + 1) * ncols], &mut v);
                xq.push(v);
            }
            #[cfg(target_arch = "aarch64")]
            {
                if matches!(
                    w_type,
                    GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q2_0 | GgmlType::IQ4NL
                ) && batch >= 2
                    && std::arch::is_aarch64_feature_detected!("i8mm")
                {
                    unsafe {
                        aarch64_i8mm_matmat_q8_0(
                            w_type,
                            w_bytes,
                            row_bytes,
                            nrows,
                            batch,
                            &xq,
                            row_major,
                        );
                    }
                    for t in 0..batch {
                        let out_t = &mut outs[t * nrows..(t + 1) * nrows];
                        for r in 0..nrows {
                            out_t[r] = row_major[r * batch + t];
                        }
                    }
                    return;
                }
            }
            par_rows_batch(row_major, batch, w_bytes, row_bytes, |row, dst| {
                match w_type {
                    GgmlType::Q2_0 => {
                        for t in 0..batch {
                            dst[t] = vec_dot_q2_0_q8_0(row, &xq[t]);
                        }
                    }
                    GgmlType::Q4_0 => {
                        for t in 0..batch {
                            dst[t] = vec_dot_q4_0_q8_0(row, &xq[t]);
                        }
                    }
                    GgmlType::Q5_0 => {
                        for t in 0..batch {
                            dst[t] = vec_dot_q5_0_q8_0(row, &xq[t]);
                        }
                    }
                    GgmlType::IQ4NL => {
                        for t in 0..batch {
                            dst[t] = vec_dot_iq4_nl_q8_0(row, &xq[t]);
                        }
                    }
                    _ => {
                        #[cfg(target_arch = "aarch64")]
                        {
                            if std::arch::is_aarch64_feature_detected!("dotprod") {
                                unsafe { neon_dotprod_matmat_q8_0_row(row, &xq, dst) };
                                return;
                            }
                        }
                        for t in 0..batch {
                            dst[t] = vec_dot_q8_0_q8_0(row, &xq[t]);
                        }
                    }
                }
            });
        }
        GgmlType::Q4K
        | GgmlType::Q5K
        | GgmlType::Q6K
        | GgmlType::IQ2XXS
        | GgmlType::IQ2XS
        | GgmlType::IQ2S
        | GgmlType::IQ3XXS
        | GgmlType::IQ3S
        | GgmlType::IQ4XS
        | GgmlType::IQ1S
        | GgmlType::IQ1M => {
            let mut xq: Vec<Vec<BlockQ8K>> = Vec::with_capacity(batch);
            for t in 0..batch {
                let mut v = Vec::new();
                quantize_row_q8_k(&xs[t * ncols..(t + 1) * ncols], &mut v);
                xq.push(v);
            }
            #[cfg(target_arch = "aarch64")]
            {
                if matches!(
                    w_type,
                    GgmlType::IQ2S | GgmlType::IQ3S | GgmlType::Q4K | GgmlType::IQ4XS
                ) && batch >= 2
                    && std::arch::is_aarch64_feature_detected!("i8mm")
                {
                    unsafe {
                        aarch64_i8mm_matmat_q8k(
                            w_type,
                            w_bytes,
                            row_bytes,
                            nrows,
                            batch,
                            &xq,
                            row_major,
                        );
                    }
                    for t in 0..batch {
                        let out_t = &mut outs[t * nrows..(t + 1) * nrows];
                        for r in 0..nrows {
                            out_t[r] = row_major[r * batch + t];
                        }
                    }
                    return;
                }
            }
            par_rows_batch(row_major, batch, w_bytes, row_bytes, |row, dst| {
                match w_type {
                    GgmlType::Q4K => {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if std::arch::is_x86_feature_detected!("avx512f")
                                && std::arch::is_x86_feature_detected!("avx512bw")
                                && std::arch::is_x86_feature_detected!("avx512vl")
                                && std::arch::is_x86_feature_detected!("f16c")
                            {
                                unsafe { avx512_matmat_q4_k_row(row, &xq, dst) };
                                return;
                            }
                        }
                        #[cfg(target_arch = "aarch64")]
                        {
                            if std::arch::is_aarch64_feature_detected!("dotprod") {
                                unsafe { neon_dotprod_matmat_q4_k_row(row, &xq, dst) };
                                return;
                            }
                        }
                        for t in 0..batch {
                            dst[t] = vec_dot_q4_k_q8_k(row, &xq[t]);
                        }
                    }
                    GgmlType::Q5K => {
                        for t in 0..batch {
                            dst[t] = vec_dot_q5_k_q8_k(row, &xq[t]);
                        }
                    }
                    GgmlType::Q6K => {
                        for t in 0..batch {
                            dst[t] = vec_dot_q6_k_q8_k(row, &xq[t]);
                        }
                    }
                    GgmlType::IQ4XS => {
                        #[cfg(target_arch = "aarch64")]
                        {
                            if std::arch::is_aarch64_feature_detected!("dotprod") {
                                unsafe { neon_dotprod_matmat_iq4_xs_row(row, &xq, dst) };
                                return;
                            }
                        }
                        for t in 0..batch {
                            dst[t] = vec_dot_iq4_xs_q8_k(row, &xq[t]);
                        }
                    }
                    GgmlType::IQ2XXS => {
                        for t in 0..batch {
                            dst[t] = vec_dot_iq2_xxs_q8_k(row, &xq[t]);
                        }
                    }
                    GgmlType::IQ1S => {
                        for t in 0..batch {
                            dst[t] = vec_dot_iq1_s_q8_k(row, &xq[t]);
                        }
                    }
                    GgmlType::IQ1M => {
                        for t in 0..batch {
                            dst[t] = vec_dot_iq1_m_q8_k(row, &xq[t]);
                        }
                    }
                    GgmlType::IQ2S => {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if std::arch::is_x86_feature_detected!("avx512f")
                                && std::arch::is_x86_feature_detected!("avx512bw")
                                && std::arch::is_x86_feature_detected!("avx512vl")
                                && std::arch::is_x86_feature_detected!("f16c")
                            {
                                unsafe { avx512_matmat_iq2_s_row(row, &xq, dst) };
                                return;
                            }
                        }
                        #[cfg(target_arch = "aarch64")]
                        {
                            if std::arch::is_aarch64_feature_detected!("dotprod") {
                                unsafe { neon_dotprod_matmat_iq2_s_row(row, &xq, dst) };
                                return;
                            }
                        }
                        for t in 0..batch {
                            dst[t] = vec_dot_iq2_s_q8_k(row, &xq[t]);
                        }
                    }
                    GgmlType::IQ2XS => {
                        #[cfg(target_arch = "aarch64")]
                        {
                            if std::arch::is_aarch64_feature_detected!("dotprod") {
                                unsafe { neon_dotprod_matmat_iq2_xs_row(row, &xq, dst) };
                                return;
                            }
                        }
                        for t in 0..batch {
                            dst[t] = vec_dot_iq2_xs_q8_k(row, &xq[t]);
                        }
                    }
                    GgmlType::IQ3XXS => {
                        for t in 0..batch {
                            dst[t] = vec_dot_iq3_xxs_q8_k(row, &xq[t]);
                        }
                    }
                    _ => {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if std::arch::is_x86_feature_detected!("avx512f")
                                && std::arch::is_x86_feature_detected!("avx512bw")
                                && std::arch::is_x86_feature_detected!("avx512vl")
                                && std::arch::is_x86_feature_detected!("f16c")
                            {
                                unsafe { avx512_matmat_iq3_s_row(row, &xq, dst) };
                                return;
                            }
                        }
                        #[cfg(target_arch = "aarch64")]
                        {
                            if std::arch::is_aarch64_feature_detected!("dotprod") {
                                unsafe { neon_dotprod_matmat_iq3_s_row(row, &xq, dst) };
                                return;
                            }
                        }
                        for t in 0..batch {
                            dst[t] = vec_dot_iq3_s_q8_k(row, &xq[t]);
                        }
                    }
                }
            });
        }
        GgmlType::BF16 => {
            par_rows_batch(row_major, batch, w_bytes, row_bytes, |row, dst| {
                matmat_bf16_row(row, xs, ncols, batch, dst);
            });
        }
        _ => {
            par_rows_batch(row_major, batch, w_bytes, row_bytes, |row, dst| {
                for t in 0..batch {
                    let x = &xs[t * ncols..(t + 1) * ncols];
                    dst[t] = match w_type {
                        GgmlType::F32 => vec_dot_f32_bytes(row, x),
                        GgmlType::F16 => vec_dot_f16_bytes(row, x),
                        GgmlType::BF16 => vec_dot_bf16_bytes(row, x),
                        GgmlType::Q4_1 => vec_dot_q4_1_f32(row, x),
                        GgmlType::Q5_1 => vec_dot_q5_1_f32(row, x),
                        GgmlType::Q5K => vec_dot_q5_k_f32(row, x),
                        GgmlType::Q2K => vec_dot_q2_k_f32(row, x),
                        GgmlType::Q3K => vec_dot_q3_k_f32(row, x),
                        GgmlType::Q8_1 => vec_dot_q8_1_f32(row, x),
                        GgmlType::Q8K => vec_dot_q8_k_f32(row, x),
                        _ => 0.0,
                    };
                }
            });
        }
    }

    // Transpose `[nrows, batch]` -> `[batch, nrows]`
    for t in 0..batch {
        let out_t = &mut outs[t * nrows..(t + 1) * nrows];
        for r in 0..nrows {
            out_t[r] = row_major[r * batch + t];
        }
    }
    });
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_matmat_bf16_row_k<const K: usize>(
    w_row: &[u8],
    xs: &[f32],
    ncols: usize,
    tok_off: usize,
    dst: &mut [f32],
) {
    use std::arch::aarch64::*;
    let mut acc = [vdupq_n_f32(0.0); K];
    let mut x_ptrs = [std::ptr::null::<f32>(); K];
    for t in 0..K {
        x_ptrs[t] = xs.as_ptr().add((tok_off + t) * ncols);
    }
    let wp = w_row.as_ptr() as *const u16;
    let mut c = 0usize;
    while c + 8 <= ncols {
        let raw = vld1q_u16(wp.add(c));
        let w0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(raw)));
        let w1 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(raw)));
        for t in 0..K {
            let xp = x_ptrs[t].add(c);
            acc[t] = vfmaq_f32(acc[t], w0, vld1q_f32(xp));
            acc[t] = vfmaq_f32(acc[t], w1, vld1q_f32(xp.add(4)));
        }
        c += 8;
    }
    for t in 0..K {
        let mut s = vaddvq_f32(acc[t]);
        let mut cc = c;
        while cc < ncols {
            let w = f32::from_bits((*wp.add(cc) as u32) << 16);
            s += w * *x_ptrs[t].add(cc);
            cc += 1;
        }
        dst[tok_off + t] = s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn avx2_matmat_bf16_row_k<const K: usize>(
    w_row: &[u8],
    xs: &[f32],
    ncols: usize,
    tok_off: usize,
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); K];
    let mut x_ptrs = [std::ptr::null::<f32>(); K];
    for t in 0..K {
        x_ptrs[t] = xs.as_ptr().add((tok_off + t) * ncols);
    }
    let wp = w_row.as_ptr();
    let mut c = 0usize;
    while c + 8 <= ncols {
        let raw16 = _mm_loadu_si128(wp.add(c * 2) as *const __m128i);
        let w = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(raw16)));
        for t in 0..K {
            let xv = _mm256_loadu_ps(x_ptrs[t].add(c));
            acc[t] = _mm256_fmadd_ps(w, xv, acc[t]);
        }
        c += 8;
    }
    for t in 0..K {
        let mut s = hsum256_ps(acc[t]);
        let mut cc = c;
        while cc < ncols {
            let w = f32::from_bits((u16::from_le_bytes([*wp.add(cc * 2), *wp.add(cc * 2 + 1)]) as u32) << 16);
            s += w * *x_ptrs[t].add(cc);
            cc += 1;
        }
        dst[tok_off + t] = s;
    }
}

#[inline]
fn matmat_bf16_row(w_row: &[u8], xs: &[f32], ncols: usize, batch: usize, dst: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        let mut off = 0usize;
        while off + 8 <= batch {
            unsafe { neon_matmat_bf16_row_k::<8>(w_row, xs, ncols, off, dst) };
            off += 8;
        }
        let rem = batch - off;
        match rem {
            7 => unsafe { neon_matmat_bf16_row_k::<7>(w_row, xs, ncols, off, dst) },
            6 => unsafe { neon_matmat_bf16_row_k::<6>(w_row, xs, ncols, off, dst) },
            5 => unsafe { neon_matmat_bf16_row_k::<5>(w_row, xs, ncols, off, dst) },
            4 => unsafe { neon_matmat_bf16_row_k::<4>(w_row, xs, ncols, off, dst) },
            3 => unsafe { neon_matmat_bf16_row_k::<3>(w_row, xs, ncols, off, dst) },
            2 => unsafe { neon_matmat_bf16_row_k::<2>(w_row, xs, ncols, off, dst) },
            1 => unsafe { neon_matmat_bf16_row_k::<1>(w_row, xs, ncols, off, dst) },
            _ => {}
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            let mut off = 0usize;
            while off + 8 <= batch {
                unsafe { avx2_matmat_bf16_row_k::<8>(w_row, xs, ncols, off, dst) };
                off += 8;
            }
            let rem = batch - off;
            match rem {
                7 => unsafe { avx2_matmat_bf16_row_k::<7>(w_row, xs, ncols, off, dst) },
                6 => unsafe { avx2_matmat_bf16_row_k::<6>(w_row, xs, ncols, off, dst) },
                5 => unsafe { avx2_matmat_bf16_row_k::<5>(w_row, xs, ncols, off, dst) },
                4 => unsafe { avx2_matmat_bf16_row_k::<4>(w_row, xs, ncols, off, dst) },
                3 => unsafe { avx2_matmat_bf16_row_k::<3>(w_row, xs, ncols, off, dst) },
                2 => unsafe { avx2_matmat_bf16_row_k::<2>(w_row, xs, ncols, off, dst) },
                1 => unsafe { avx2_matmat_bf16_row_k::<1>(w_row, xs, ncols, off, dst) },
                _ => {}
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        let mut off = 0usize;
        while off + 4 <= batch {
            let mut acc = [0.0f32; 4];
            let x0 = &xs[off * ncols..];
            let x1 = &xs[(off + 1) * ncols..];
            let x2 = &xs[(off + 2) * ncols..];
            let x3 = &xs[(off + 3) * ncols..];
            for c in 0..ncols {
                let w = f32::from_bits((u16::from_le_bytes([w_row[2 * c], w_row[2 * c + 1]]) as u32) << 16);
                acc[0] += w * x0[c];
                acc[1] += w * x1[c];
                acc[2] += w * x2[c];
                acc[3] += w * x3[c];
            }
            dst[off..off + 4].copy_from_slice(&acc);
            off += 4;
        }
        while off < batch {
            dst[off] = vec_dot_bf16_bytes(w_row, &xs[off * ncols..(off + 1) * ncols]);
            off += 1;
        }
    }
}

#[inline]
fn par_rows_batch<F>(row_major: &mut [f32], batch: usize, w_bytes: &[u8], row_bytes: usize, f: F)
where
    F: Fn(&[u8], &mut [f32]) + Sync,
{
    let nrows = row_major.len() / batch;
    if nrows < 64 {
        for r in 0..nrows {
            let start = r * row_bytes;
            f(&w_bytes[start..start + row_bytes], &mut row_major[r * batch..(r + 1) * batch]);
        }
    } else {
        let pm = SyncMutPtr(row_major.as_mut_ptr());
        pool::parallel_for_range(nrows, 16, 1, |start, end| {
            for r in start..end {
                let w_start = r * row_bytes;
                let dst = unsafe { std::slice::from_raw_parts_mut(pm.ptr().add(r * batch), batch) };
                f(&w_bytes[w_start..w_start + row_bytes], dst);
            }
        });
    }
}

/// Parallel row dispatcher over the persistent lock-free spin-wait pool (~40ns barrier, zero futex/VM exits).
#[inline]
fn par_rows<F>(out: &mut [f32], w_bytes: &[u8], row_bytes: usize, f: F)
where
    F: Fn(&[u8]) -> f32 + Sync,
{
    let nrows = out.len();
    if nrows < 64 || row_bytes * nrows < 32_768 {
        for (r, slot) in out.iter_mut().enumerate() {
            let start = r * row_bytes;
            *slot = f(&w_bytes[start..start + row_bytes]);
        }
    } else {
        let pout = SyncMutPtr(out.as_mut_ptr());
        let min_r = if nrows <= 256 { 8 } else { 32 };
        pool::parallel_for_range(nrows, min_r, 1, |start, end| {
            for r in start..end {
                let w_start = r * row_bytes;
                let v = f(&w_bytes[w_start..w_start + row_bytes]);
                unsafe {
                    *pout.ptr().add(r) = v;
                }
            }
        });
    }
}

/// Fast f32 dot product with runtime AVX2+FMA / NEON acceleration.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { avx2_dot_f32(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon_dot_f32(a, b) };
    }
    scalar_dot_f32(a, b)
}

#[inline]
fn scalar_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = a.len();
    let chunks = n / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        sum += a[i] * b[i];
    }
    sum
}

/// Direct f32 · f16 dot product (eliminates temporary KV-cache dequant buffers in attention).
#[inline]
pub fn dot_f32_f16(q: &[f32], k_f16: &[u16]) -> f32 {
    debug_assert_eq!(q.len(), k_f16.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            let bytes = unsafe {
                std::slice::from_raw_parts(k_f16.as_ptr() as *const u8, k_f16.len() * 2)
            };
            return unsafe { avx2_dot_f16(bytes, q) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("fp16") {
            return unsafe { neon_fp16_dot_f32_f16(q, k_f16) };
        }
    }
    let mut sum = 0.0f32;
    for (&qv, &kh) in q.iter().zip(k_f16.iter()) {
        sum += qv * crate::quant::f16_to_f32(kh);
    }
    sum
}

/// Direct `out[i] += scale * f16_to_f32(v_f16[i])` for attention value accumulation.
#[inline]
pub fn axpy_f32_f16(out: &mut [f32], v_f16: &[u16], scale: f32) {
    debug_assert_eq!(out.len(), v_f16.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            unsafe { avx2_axpy_f32_f16(out, v_f16, scale) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("fp16") {
            unsafe { neon_fp16_axpy_f32_f16(out, v_f16, scale) };
            return;
        }
    }
    for (o, &vh) in out.iter_mut().zip(v_f16.iter()) {
        *o += scale * crate::quant::f16_to_f32(vh);
    }
}

/// Compute `out[i] += scale * src[i]` (used in attention weighted value accumulation).
#[inline]
pub fn axpy_f32(out: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(out.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { avx2_axpy_f32(out, src, scale) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon_axpy_f32(out, src, scale) };
        return;
    }
    for (o, &s) in out.iter_mut().zip(src.iter()) {
        *o += scale * s;
    }
}

/// RMSNorm: `out[i] = x[i] * inv_rms * w[i]`.
pub fn rms_norm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ss = dot_f32(x, x);
    let inv_rms = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * w[i];
    }
}

/// Vector dot of raw little-endian f32 bytes against f32 slice.
#[inline]
fn vec_dot_f32_bytes(row: &[u8], x: &[f32]) -> f32 {
    // Fast aligned cast if pointer is 4-byte aligned (always true for GGUF aligned tensors).
    if row.as_ptr() as usize % std::mem::align_of::<f32>() == 0 {
        let w = unsafe { std::slice::from_raw_parts(row.as_ptr() as *const f32, x.len()) };
        return dot_f32(w, x);
    }
    let mut sum = 0.0f32;
    for (chunk, &xv) in row.chunks_exact(4).zip(x.iter()) {
        sum += f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * xv;
    }
    sum
}

#[inline]
fn vec_dot_f16_bytes(row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { avx2_dot_f16(row, x) };
        }
    }
    let mut sum = 0.0f32;
    for (chunk, &xv) in row.chunks_exact(2).zip(x.iter()) {
        sum += read_f16_le(chunk) * xv;
    }
    sum
}

#[inline]
fn vec_dot_bf16_bytes(row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        let mut out = [0.0f32; 1];
        unsafe { neon_matmat_bf16_row_k::<1>(row, x, x.len(), 0, &mut out) };
        return out[0];
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            let mut out = [0.0f32; 1];
            unsafe { avx2_matmat_bf16_row_k::<1>(row, x, x.len(), 0, &mut out) };
            return out[0];
        }
    }
    #[allow(unreachable_code)]
    {
        let mut sum = 0.0f32;
        for (chunk, &xv) in row.chunks_exact(2).zip(x.iter()) {
            sum += bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])) * xv;
        }
        sum
    }
}

/// Fast quantized dot product: `Q4_0` weights × `Q8_0` activations.
#[inline]
pub fn vec_dot_q4_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { avx2_vec_dot_q4_0_q8_0(w_row, xq) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_q4_0_q8_0(w_row, xq) };
        }
        return unsafe { neon_vec_dot_q4_0_q8_0(w_row, xq) };
    }
    scalar_vec_dot_q4_0_q8_0(w_row, xq)
}

#[inline]
fn scalar_vec_dot_q4_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(18).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let qs = &blk[2..18];
        let mut sumi = 0i32;
        for j in 0..16 {
            let b = qs[j];
            let v0 = (b & 0x0F) as i32 - 8;
            let v1 = (b >> 4) as i32 - 8;
            sumi += v0 * (xb.qs[j] as i32) + v1 * (xb.qs[j + 16] as i32);
        }
        sumf += d * sumi as f32;
    }
    sumf
}

/// Fast quantized dot product: `Q8_0` weights × `Q8_0` activations.
#[inline]
pub fn vec_dot_q8_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { avx2_vec_dot_q8_0_q8_0(w_row, xq) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_q8_0_q8_0(w_row, xq) };
        }
        return unsafe { neon_vec_dot_q8_0_q8_0(w_row, xq) };
    }
    scalar_vec_dot_q8_0_q8_0(w_row, xq)
}

#[inline]
fn scalar_vec_dot_q8_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(34).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let qs = &blk[2..34];
        let mut sumi = 0i32;
        for j in 0..32 {
            sumi += (qs[j] as i8 as i32) * (xb.qs[j] as i32);
        }
        sumf += d * sumi as f32;
    }
    sumf
}

/// Fast quantized dot product: `Q4_K` weights × `Q8_K` activations.
#[inline]
pub fn vec_dot_q4_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { avx512_vec_dot_q4_k_q8_k(w_row, xq) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { avx2_vec_dot_q4_k_q8_k(w_row, xq) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_q4_k_q8_k(w_row, xq) };
        }
        return unsafe { neon_vec_dot_q4_k_q8_k(w_row, xq) };
    }
    scalar_vec_dot_q4_k_q8_k(w_row, xq)
}

#[inline]
fn scalar_vec_dot_q4_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(144).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let dmin = read_f16_le(&blk[2..4]) * xb.d;
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        let mut sum_pos = 0i32;
        let mut sum_min = 0i32;
        for c in 0..4 {
            let is = c * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);

            sum_min += (m1 as i32) * (xb.bsums[is * 2] as i32 + xb.bsums[is * 2 + 1] as i32)
                + (m2 as i32) * (xb.bsums[(is + 1) * 2] as i32 + xb.bsums[(is + 1) * 2 + 1] as i32);

            let q = &qs[c * 32..(c + 1) * 32];
            let x_lo = &xb.qs[c * 64..c * 64 + 32];
            let x_hi = &xb.qs[c * 64 + 32..c * 64 + 64];
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                s1 += ((q[l] & 0x0F) as i32) * (x_lo[l] as i32);
                s2 += ((q[l] >> 4) as i32) * (x_hi[l] as i32);
            }
            sum_pos += (sc1 as i32) * s1 + (sc2 as i32) * s2;
        }
        sumf += d * (sum_pos as f32) - dmin * (sum_min as f32);
    }
    sumf
}

/// Fast quantized dot product: `Q6_K` weights × `Q8_K` activations.
#[inline]
pub fn vec_dot_q6_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { avx512_vec_dot_q6_k_q8_k(w_row, xq) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { avx2_vec_dot_q6_k_q8_k(w_row, xq) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_q6_k_q8_k(w_row, xq) };
        }
        return unsafe { neon_vec_dot_q6_k_q8_k(w_row, xq) };
    }
    scalar_vec_dot_q6_k_q8_k(w_row, xq)
}

#[inline]
fn scalar_vec_dot_q6_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(210).zip(xq.iter()) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = read_f16_le(&blk[208..210]) * xb.d;

        let mut isum = 0i32;
        for h in 0..2 {
            let ql_h = &ql[h * 64..(h + 1) * 64];
            let qh_h = &qh[h * 32..(h + 1) * 32];
            let sc_h = &scales[h * 8..(h + 1) * 8];
            let x_h = &xb.qs[h * 128..(h + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_h[l] & 0x0F) | (((qh_h[l] >> 0) & 3) << 4)) as i32) - 32;
                let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32) - 32;

                isum += (sc_h[is] as i8 as i32) * q1 * (x_h[l] as i32)
                    + (sc_h[is + 2] as i8 as i32) * q2 * (x_h[l + 32] as i32)
                    + (sc_h[is + 4] as i8 as i32) * q3 * (x_h[l + 64] as i32)
                    + (sc_h[is + 6] as i8 as i32) * q4 * (x_h[l + 96] as i32);
            }
        }
        sumf += d * isum as f32;
    }
    sumf
}

/// Fast integer quantized dot product: `IQ2_S` weights × `Q8_K` activations (Muse Glimmer IQ2_M).
#[inline]
pub fn vec_dot_iq2_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { avx512_vec_dot_iq2_s_q8_k(w_row, xq) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { avx2_vec_dot_iq2_s_q8_k(w_row, xq) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_iq2_s_q8_k(w_row, xq) };
        }
        return unsafe { neon_vec_dot_iq2_s_q8_k(w_row, xq) };
    }
    scalar_vec_dot_iq2_s_q8_k(w_row, xq)
}

#[inline]
fn scalar_vec_dot_iq2_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(82).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d * 0.125;
        let qs_all = &blk[2..34];
        let signs_all = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];

        let mut isum = 0i32;
        for ib32 in 0..8 {
            let sc0 = 1 + 2 * (scales[ib32] & 0x0F) as i32;
            let sc1 = 1 + 2 * (scales[ib32] >> 4) as i32;
            let qs = &qs_all[ib32 * 4..ib32 * 4 + 4];
            let signs = &signs_all[ib32 * 4..ib32 * 4 + 4];
            let qhb = qh[ib32] as usize;
            let x_base = ib32 * 32;

            let mut s0 = 0i32;
            for l in 0..2 {
                let g = IQ2S_GRID[(qs[l] as usize) | ((qhb << (8 - 2 * l)) & 0x300)].to_le_bytes();
                let sb = signs[l];
                let xs = &xb.qs[x_base + l * 8..x_base + l * 8 + 8];
                for j in 0..8 {
                    let v = (g[j] as i32) * (xs[j] as i32);
                    s0 += if (sb & (1u8 << j)) != 0 { -v } else { v };
                }
            }
            let mut s1 = 0i32;
            for l in 2..4 {
                let g = IQ2S_GRID[(qs[l] as usize) | ((qhb << (8 - 2 * l)) & 0x300)].to_le_bytes();
                let sb = signs[l];
                let xs = &xb.qs[x_base + l * 8..x_base + l * 8 + 8];
                for j in 0..8 {
                    let v = (g[j] as i32) * (xs[j] as i32);
                    s1 += if (sb & (1u8 << j)) != 0 { -v } else { v };
                }
            }
            isum += sc0 * s0 + sc1 * s1;
        }
        sumf += d * (isum as f32);
    }
    sumf
}


/// Fast integer quantized dot product: `IQ2_XS` weights × `Q8_K` activations.
#[inline]
pub fn vec_dot_iq2_xs_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { avx512_vec_dot_iq2_xs_q8_k(w_row, xq) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { avx2_vec_dot_iq2_xs_q8_k(w_row, xq) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_iq2_xs_q8_k(w_row, xq) };
        }
        return unsafe { neon_vec_dot_iq2_xs_q8_k(w_row, xq) };
    }
    scalar_vec_dot_iq2_xs_q8_k(w_row, xq)
}

#[inline]
fn scalar_vec_dot_iq2_xs_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(74).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d * 0.125;
        let qs_bytes = &blk[2..66];
        let scales = &blk[66..74];

        let mut isum = 0i32;
        for ib32 in 0..8 {
            let sc0 = 1 + 2 * (scales[ib32] & 0x0F) as i32;
            let sc1 = 1 + 2 * (scales[ib32] >> 4) as i32;
            let x_base = ib32 * 32;

            let mut s0 = 0i32;
            for l in 0..2 {
                let qi = (4 * ib32 + l) * 2;
                let q16 = u16::from_le_bytes([qs_bytes[qi], qs_bytes[qi + 1]]);
                let g = IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                let sb = KSIGNS_IQ2XS[(q16 >> 9) as usize];
                let xs = &xb.qs[x_base + l * 8..x_base + l * 8 + 8];
                for j in 0..8 {
                    let v = (g[j] as i32) * (xs[j] as i32);
                    s0 += if (sb & (1u8 << j)) != 0 { -v } else { v };
                }
            }
            let mut s1 = 0i32;
            for l in 2..4 {
                let qi = (4 * ib32 + l) * 2;
                let q16 = u16::from_le_bytes([qs_bytes[qi], qs_bytes[qi + 1]]);
                let g = IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                let sb = KSIGNS_IQ2XS[(q16 >> 9) as usize];
                let xs = &xb.qs[x_base + l * 8..x_base + l * 8 + 8];
                for j in 0..8 {
                    let v = (g[j] as i32) * (xs[j] as i32);
                    s1 += if (sb & (1u8 << j)) != 0 { -v } else { v };
                }
            }
            isum += sc0 * s0 + sc1 * s1;
        }
        sumf += d * (isum as f32);
    }
    sumf
}


/// Fast integer quantized dot product: `IQ3_S` weights × `Q8_K` activations.
#[inline]
pub fn vec_dot_iq3_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { avx512_vec_dot_iq3_s_q8_k(w_row, xq) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { avx2_vec_dot_iq3_s_q8_k(w_row, xq) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_iq3_s_q8_k(w_row, xq) };
        }
        return unsafe { neon_vec_dot_iq3_s_q8_k(w_row, xq) };
    }
    scalar_vec_dot_iq3_s_q8_k(w_row, xq)
}

#[inline]
fn vec_dot_iq3_xxs_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(98).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let qs_all = &blk[2..66];
        let scales_and_signs = &blk[66..98];
        let mut isum = 0i32;
        for ib32 in 0..8 {
            let s_off = ib32 * 4;
            let aux32 = u32::from_le_bytes([
                scales_and_signs[s_off],
                scales_and_signs[s_off + 1],
                scales_and_signs[s_off + 2],
                scales_and_signs[s_off + 3],
            ]);
            let sc = 1 + 2 * ((aux32 >> 28) as i32);
            let qs = &qs_all[ib32 * 8..ib32 * 8 + 8];
            let x_base = ib32 * 32;
            let mut s = 0i32;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
                let xs = &xb.qs[x_base + l * 8..x_base + l * 8 + 8];
                for j in 0..4 {
                    let v1 = (g1[j] as i32) * (xs[j] as i32);
                    let v2 = (g2[j] as i32) * (xs[j + 4] as i32);
                    s += if (signs & (1u8 << j)) != 0 { -v1 } else { v1 };
                    s += if (signs & (1u8 << (j + 4))) != 0 { -v2 } else { v2 };
                }
            }
            isum += sc * s;
        }
        sumf += 0.25 * d * (isum as f32);
    }
    sumf
}

#[inline]
fn scalar_vec_dot_iq3_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(110).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let qs_all = &blk[2..66];
        let qh_all = &blk[66..74];
        let signs_all = &blk[74..106];
        let scales = &blk[106..110];

        let mut isum = 0i32;
        for g in 0..4 {
            let sc = [
                1 + 2 * (scales[g] & 0x0F) as i32,
                1 + 2 * (scales[g] >> 4) as i32,
            ];
            for half in 0..2 {
                let ib32 = g * 2 + half;
                let qs = &qs_all[ib32 * 8..ib32 * 8 + 8];
                let signs = &signs_all[ib32 * 4..ib32 * 4 + 4];
                let qhb = qh_all[ib32] as usize;
                let x_base = ib32 * 32;
                let mut s = 0i32;
                for l in 0..4 {
                    let g1 = IQ3S_GRID[(qs[2 * l] as usize) | ((qhb << (8 - 2 * l)) & 256)].to_le_bytes();
                    let g2 = IQ3S_GRID[(qs[2 * l + 1] as usize) | ((qhb << (7 - 2 * l)) & 256)].to_le_bytes();
                    let sb = signs[l];
                    let xs = &xb.qs[x_base + l * 8..x_base + l * 8 + 8];
                    for j in 0..4 {
                        let v1 = (g1[j] as i32) * (xs[j] as i32);
                        let v2 = (g2[j] as i32) * (xs[j + 4] as i32);
                        s += if (sb & (1u8 << j)) != 0 { -v1 } else { v1 };
                        s += if (sb & (1u8 << (j + 4))) != 0 { -v2 } else { v2 };
                    }
                }
                isum += sc[half] * s;
            }
        }
        sumf += d * (isum as f32);
    }
    sumf
}


fn vec_dot_q4_1_f32(w_row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(20).zip(x.chunks_exact(32)) {
        let d = read_f16_le(&blk[0..2]);
        let m = read_f16_le(&blk[2..4]);
        let qs = &blk[4..20];
        let mut s_q = 0.0f32;
        let mut s_x = 0.0f32;
        for j in 0..16 {
            let b = qs[j];
            s_q += ((b & 0x0F) as f32) * xb[j] + ((b >> 4) as f32) * xb[j + 16];
            s_x += xb[j] + xb[j + 16];
        }
        sum += d * s_q + m * s_x;
    }
    sum
}

/// Fast quantized dot product: `Q5_0` weights × `Q8_0` activations.
#[inline]
pub fn vec_dot_q5_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { avx2_vec_dot_q5_0_q8_0(w_row, xq) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon_vec_dot_q5_0_q8_0(w_row, xq) };
    }
    scalar_vec_dot_q5_0_q8_0(w_row, xq)
}

#[inline]
fn scalar_vec_dot_q5_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(22).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let mut sumi = 0i32;
        for j in 0..16 {
            let xh0 = (((qh >> j) & 1) << 4) as i32;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
            let v0 = ((qs[j] & 0x0F) as i32 | xh0) - 16;
            let v1 = ((qs[j] >> 4) as i32 | xh1) - 16;
            sumi += v0 * (xb.qs[j] as i32) + v1 * (xb.qs[j + 16] as i32);
        }
        sumf += d * sumi as f32;
    }
    sumf
}

fn vec_dot_q5_1_f32(w_row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(24).zip(x.chunks_exact(32)) {
        let d = read_f16_le(&blk[0..2]);
        let m = read_f16_le(&blk[2..4]);
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let mut s_q = 0.0f32;
        let mut s_x = 0.0f32;
        for j in 0..16 {
            let xh0 = (((qh >> j) & 1) << 4) as u32;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as u32;
            let v0 = (qs[j] & 0x0F) as u32 | xh0;
            let v1 = (qs[j] >> 4) as u32 | xh1;
            s_q += (v0 as f32) * xb[j] + (v1 as f32) * xb[j + 16];
            s_x += xb[j] + xb[j + 16];
        }
        sum += d * s_q + m * s_x;
    }
    sum
}

fn vec_dot_q5_k_f32(w_row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(176).zip(x.chunks_exact(256)) {
        let d = read_f16_le(&blk[0..2]);
        let dmin = read_f16_le(&blk[2..4]);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for c in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;
            let q = &qs[c * 32..(c + 1) * 32];
            let base = c * 64;
            let mut s1 = 0.0f32;
            let mut x1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut x2 = 0.0f32;
            for l in 0..32 {
                let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                s1 += ((q[l] & 0x0F) + hi1) as f32 * xb[base + l];
                x1 += xb[base + l];
                s2 += ((q[l] >> 4) + hi2) as f32 * xb[base + 32 + l];
                x2 += xb[base + 32 + l];
            }
            sum += d1 * s1 - min1 * x1 + d2 * s2 - min2 * x2;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    sum
}

fn vec_dot_q2_k_f32(w_row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(84).zip(x.chunks_exact(256)) {
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = read_f16_le(&blk[80..82]);
        let dmin = read_f16_le(&blk[82..84]);

        let mut x_idx = 0;
        let mut is = 0;
        for n in 0..2 {
            let q = &qs[n * 32..(n + 1) * 32];
            let mut shift = 0u32;
            for _j in 0..4 {
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = dmin * (sc >> 4) as f32;
                let mut sq = 0.0f32;
                let mut sx = 0.0f32;
                for l in 0..16 {
                    let xv = xb[x_idx];
                    sq += ((q[l] >> shift) & 3) as f32 * xv;
                    sx += xv;
                    x_idx += 1;
                }
                sum += dl * sq - ml * sx;

                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = dmin * (sc >> 4) as f32;
                let mut sq = 0.0f32;
                let mut sx = 0.0f32;
                for l in 0..16 {
                    let xv = xb[x_idx];
                    sq += ((q[l + 16] >> shift) & 3) as f32 * xv;
                    sx += xv;
                    x_idx += 1;
                }
                sum += dl * sq - ml * sx;
                shift += 2;
            }
        }
    }
    sum
}

fn vec_dot_q3_k_f32(w_row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(110).zip(x.chunks_exact(256)) {
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sc_raw = &blk[96..108];
        let d_all = read_f16_le(&blk[108..110]);
        let scales = unpack_q3k_scales(sc_raw);

        let mut x_idx = 0;
        let mut is = 0;
        let mut m = 1u8;
        for n in 0..2 {
            let q = &qs[n * 32..(n + 1) * 32];
            let mut shift = 0u32;
            for _j in 0..4 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                let mut s = 0.0f32;
                for l in 0..16 {
                    let low = ((q[l] >> shift) & 3) as i32;
                    let hi = if (hmask[l] & m) != 0 { 0 } else { 4 };
                    s += (low - hi) as f32 * xb[x_idx];
                    x_idx += 1;
                }
                sum += dl * s;

                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                let mut s = 0.0f32;
                for l in 0..16 {
                    let low = ((q[l + 16] >> shift) & 3) as i32;
                    let hi = if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                    s += (low - hi) as f32 * xb[x_idx];
                    x_idx += 1;
                }
                sum += dl * s;
                shift += 2;
                m <<= 1;
            }
        }
    }
    sum
}

fn vec_dot_q8_1_f32(w_row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(36).zip(x.chunks_exact(32)) {
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[4..36];
        let mut s = 0.0f32;
        for i in 0..32 {
            s += (qs[i] as i8 as f32) * xb[i];
        }
        sum += d * s;
    }
    sum
}

fn vec_dot_q8_k_f32(w_row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(292).zip(x.chunks_exact(256)) {
        let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let qs = &blk[4..260];
        let mut s = 0.0f32;
        for i in 0..256 {
            s += (qs[i] as i8 as f32) * xb[i];
        }
        sum += d * s;
    }
    sum
}

// ============================================================================
// x86_64 AVX2 + FMA (+ F16C) SIMD kernels
// ============================================================================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn avx2_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 16 <= n {
        let a0 = _mm256_loadu_ps(ap.add(i));
        let b0 = _mm256_loadu_ps(bp.add(i));
        let a1 = _mm256_loadu_ps(ap.add(i + 8));
        let b1 = _mm256_loadu_ps(bp.add(i + 8));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let a0 = _mm256_loadu_ps(ap.add(i));
        let b0 = _mm256_loadu_ps(bp.add(i));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn avx2_axpy_f32(out: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = out.len();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0;
    let op = out.as_mut_ptr();
    let sp = src.as_ptr();
    while i + 8 <= n {
        let o = _mm256_loadu_ps(op.add(i));
        let s = _mm256_loadu_ps(sp.add(i));
        _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(s, vs, o));
        i += 8;
    }
    while i < n {
        *op.add(i) += scale * *sp.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn avx2_axpy_f32_f16(out: &mut [f32], v_f16: &[u16], scale: f32) {
    use std::arch::x86_64::*;
    let n = out.len();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0;
    let op = out.as_mut_ptr();
    let vp = v_f16.as_ptr();
    while i + 8 <= n {
        let h = _mm_loadu_si128(vp.add(i) as *const __m128i);
        let vf = _mm256_cvtph_ps(h);
        let o = _mm256_loadu_ps(op.add(i));
        _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(vf, vs, o));
        i += 8;
    }
    while i < n {
        *op.add(i) += scale * crate::quant::f16_to_f32(*vp.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn f16c_read_pair(ptr: *const u8) -> (f32, f32) {
    use std::arch::x86_64::*;
    let raw = std::ptr::read_unaligned(ptr as *const u32);
    let v = _mm_cvtph_ps(_mm_cvtsi32_si128(raw as i32));
    let d0 = _mm_cvtss_f32(v);
    let d1 = f32::from_bits(_mm_extract_ps::<1>(v) as u32);
    (d0, d1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn f16c_read_one(ptr: *const u8) -> f32 {
    use std::arch::x86_64::*;
    let raw = std::ptr::read_unaligned(ptr as *const u16);
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(raw as i32)))
}

#[inline(always)]
fn unpack_q4k_scales_mins_branchless(scales: &[u8]) -> ([u8; 8], [u8; 8]) {
    let w0 = u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
    let w1 = u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]);
    let w2 = u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]);

    let sc_lo = (w0 & 0x3f3f_3f3f).to_le_bytes();
    let mn_lo = (w1 & 0x3f3f_3f3f).to_le_bytes();
    let sc_hi = ((w2 & 0x0f0f_0f0f) | ((w0 & 0xc0c0_c0c0) >> 2)).to_le_bytes();
    let mn_hi = (((w2 >> 4) & 0x0f0f_0f0f) | ((w1 & 0xc0c0_c0c0) >> 2)).to_le_bytes();

    (
        [
            sc_lo[0], sc_lo[1], sc_lo[2], sc_lo[3], sc_hi[0], sc_hi[1], sc_hi[2], sc_hi[3],
        ],
        [
            mn_lo[0], mn_lo[1], mn_lo[2], mn_lo[3], mn_hi[0], mn_hi[1], mn_hi[2], mn_hi[3],
        ],
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn avx2_dot_f16(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    let rp = row.as_ptr();
    let xp = x.as_ptr();
    while i + 8 <= n {
        let h = _mm_loadu_si128(rp.add(i * 2) as *const __m128i);
        let wf = _mm256_cvtph_ps(h);
        let xf = _mm256_loadu_ps(xp.add(i));
        acc = _mm256_fmadd_ps(wf, xf, acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += read_f16_le(&row[i * 2..i * 2 + 2]) * *xp.add(i);
        i += 1;
    }
    sum
}

/// Signed i8 × i8 32-lane dot product using AVX2 sign-flip trick (`_mm256_sign_epi8` + `_mm256_maddubs_epi16`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_mul_sum_i8_pairs(
    x: std::arch::x86_64::__m256i,
    y: std::arch::x86_64::__m256i,
    ones: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    let p16 = _mm256_maddubs_epi16(ax, sy);
    _mm256_madd_epi16(p16, ones)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn avx2_vec_dot_q8_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for (blk, xb) in w_row.chunks_exact(34).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let qx = _mm256_loadu_si256(blk[2..34].as_ptr() as *const __m256i);
        let qy = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let q32 = avx2_mul_sum_i8_pairs(qx, qy, ones);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(q32), acc);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn avx2_vec_dot_q4_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mask_lo = _mm256_set1_epi8(0x0F);
    let off8 = _mm256_set1_epi8(8);
    let mut acc = _mm256_setzero_ps();

    for (blk, xb) in w_row.chunks_exact(18).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        // Load 16 packed bytes into lower 128b, shift right 4 into upper 128b -> 32 nibbles matching GGML order!
        let packed128 = _mm_loadu_si128(blk[2..18].as_ptr() as *const __m128i);
        let hi128 = _mm_srli_epi16(packed128, 4);
        let combined = _mm256_set_m128i(hi128, packed128);
        let q4 = _mm256_sub_epi8(_mm256_and_si256(combined, mask_lo), off8);
        let qy = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let q32 = avx2_mul_sum_i8_pairs(q4, qy, ones);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(q32), acc);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn avx2_vec_dot_q5_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mask_lo = _mm256_set1_epi8(0x0F);
    let bit_mask = _mm256_set_epi8(
        -128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1,
        -128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1,
    );
    let shuf_qh = _mm256_set_epi8(
        3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let neg16 = _mm256_set1_epi8(-16);
    let mut acc = _mm256_setzero_ps();

    for (blk, xb) in w_row.chunks_exact(22).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]) as i32;
        // Expand 32 high bits into 32 byte lanes: 0x00 if bit=1, 0xF0 (-16) if bit=0 -> adding low nibble gives [-16..15]!
        let qh_bcast = _mm256_set1_epi32(qh);
        let qh_bytes = _mm256_shuffle_epi8(qh_bcast, shuf_qh);
        let hi_is_zero = _mm256_cmpeq_epi8(_mm256_and_si256(qh_bytes, bit_mask), _mm256_setzero_si256());
        let hi_offset = _mm256_and_si256(hi_is_zero, neg16);

        let packed128 = _mm_loadu_si128(blk[6..22].as_ptr() as *const __m128i);
        let hi128 = _mm_srli_epi16(packed128, 4);
        let nibs = _mm256_and_si256(_mm256_set_m128i(hi128, packed128), mask_lo);
        // If high bit == 1 -> nib + 0 (0..15); if high bit == 0 -> nib - 16 (-16..-1)
        let q5 = _mm256_add_epi8(nibs, hi_offset);

        let qy = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
        let q32 = avx2_mul_sum_i8_pairs(q5, qy, ones);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(q32), acc);
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn avx2_vec_dot_q4_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mut acc_f = _mm256_setzero_ps();
    let mut sum_min_f = 0.0f32;
    let nb = xq.len();
    let base_ptr = w_row.as_ptr();

    for b in 0..nb {
        let blk_ptr = base_ptr.add(b * 144);
        if b + 1 < nb {
            _mm_prefetch(blk_ptr.add(144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk_ptr.add(208) as *const i8, _MM_HINT_T0);
        }
        let xb = xq.get_unchecked(b);
        let (d_raw, dmin_raw) = f16c_read_pair(blk_ptr);
        let d = d_raw * xb.d;
        let dmin = dmin_raw * xb.d;
        let scales = std::slice::from_raw_parts(blk_ptr.add(4), 12);
        let (sc, mn) = unpack_q4k_scales_mins_branchless(scales);
        let qs_ptr = blk_ptr.add(16);

        let sum_min = (mn[0] as i32) * (xb.bsums[0] as i32 + xb.bsums[1] as i32)
            + (mn[1] as i32) * (xb.bsums[2] as i32 + xb.bsums[3] as i32)
            + (mn[2] as i32) * (xb.bsums[4] as i32 + xb.bsums[5] as i32)
            + (mn[3] as i32) * (xb.bsums[6] as i32 + xb.bsums[7] as i32)
            + (mn[4] as i32) * (xb.bsums[8] as i32 + xb.bsums[9] as i32)
            + (mn[5] as i32) * (xb.bsums[10] as i32 + xb.bsums[11] as i32)
            + (mn[6] as i32) * (xb.bsums[12] as i32 + xb.bsums[13] as i32)
            + (mn[7] as i32) * (xb.bsums[14] as i32 + xb.bsums[15] as i32);

        let mut acc_pos = _mm256_setzero_si256();
        for c in 0..4 {
            let is = c * 2;
            let q_vec = _mm256_loadu_si256(qs_ptr.add(c * 32) as *const __m256i);
            let q_lo = _mm256_and_si256(q_vec, mask_lo);
            let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_vec, 4), mask_lo);

            let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
            let x_hi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);

            // Direct maddubs_epi16 -> madd_epi16(scale_i16): ZERO mullo_epi32!
            let p16_lo = _mm256_maddubs_epi16(q_lo, x_lo);
            let p16_hi = _mm256_maddubs_epi16(q_hi, x_hi);
            let p32_lo = _mm256_madd_epi16(p16_lo, _mm256_set1_epi16(sc[is] as i16));
            let p32_hi = _mm256_madd_epi16(p16_hi, _mm256_set1_epi16(sc[is + 1] as i16));
            acc_pos = _mm256_add_epi32(acc_pos, _mm256_add_epi32(p32_lo, p32_hi));
        }

        acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_pos), acc_f);
        sum_min_f += dmin * (sum_min as f32);
    }
    hsum256_ps(acc_f) - sum_min_f
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
unsafe fn avx512_vec_dot_q4_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mut acc_f = _mm512_setzero_ps();
    let mut sum_min_f = 0.0f32;
    let nb = xq.len();
    let base_ptr = w_row.as_ptr();

    for b in 0..nb {
        let blk_ptr = base_ptr.add(b * 144);
        if b + 1 < nb {
            _mm_prefetch(blk_ptr.add(144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk_ptr.add(208) as *const i8, _MM_HINT_T0);
        }
        let xb = xq.get_unchecked(b);
        let (d_raw, dmin_raw) = f16c_read_pair(blk_ptr);
        let d = d_raw * xb.d;
        let dmin = dmin_raw * xb.d;
        let scales = std::slice::from_raw_parts(blk_ptr.add(4), 12);
        let (sc, mn) = unpack_q4k_scales_mins_branchless(scales);
        let qs_ptr = blk_ptr.add(16);

        let sum_min = (mn[0] as i32) * (xb.bsums[0] as i32 + xb.bsums[1] as i32)
            + (mn[1] as i32) * (xb.bsums[2] as i32 + xb.bsums[3] as i32)
            + (mn[2] as i32) * (xb.bsums[4] as i32 + xb.bsums[5] as i32)
            + (mn[3] as i32) * (xb.bsums[6] as i32 + xb.bsums[7] as i32)
            + (mn[4] as i32) * (xb.bsums[8] as i32 + xb.bsums[9] as i32)
            + (mn[5] as i32) * (xb.bsums[10] as i32 + xb.bsums[11] as i32)
            + (mn[6] as i32) * (xb.bsums[12] as i32 + xb.bsums[13] as i32)
            + (mn[7] as i32) * (xb.bsums[14] as i32 + xb.bsums[15] as i32);

        let mut acc_pos = _mm512_setzero_si512();
        for c in 0..4 {
            let is = c * 2;
            let q_vec = _mm256_loadu_si256(qs_ptr.add(c * 32) as *const __m256i);
            let q_lo = _mm256_and_si256(q_vec, mask_lo);
            let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_vec, 4), mask_lo);
            let q64 = _mm512_inserti64x4(_mm512_castsi256_si512(q_lo), q_hi, 1);
            let x64 = _mm512_loadu_epi8(xb.qs.as_ptr().add(c * 64));

            // Direct vpmaddubsw + vpmaddwd: 64 MACs scaled with ZERO vpmulld!
            let p16 = _mm512_maddubs_epi16(q64, x64);
            let vsc_lo = _mm256_set1_epi16(sc[is] as i16);
            let vsc_hi = _mm256_set1_epi16(sc[is + 1] as i16);
            let vsc = _mm512_inserti64x4(_mm512_castsi256_si512(vsc_lo), vsc_hi, 1);
            acc_pos = _mm512_add_epi32(acc_pos, _mm512_madd_epi16(p16, vsc));
        }

        acc_f = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(acc_pos), acc_f);
        sum_min_f += dmin * (sum_min as f32);
    }
    _mm512_reduce_add_ps(acc_f) - sum_min_f
}

/// 2-row AVX-512 `Q4_K × Q8_K` dot product: loads `x64` ONCE across 2 rows (32 ZMM registers -> 0 spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
unsafe fn avx512_vec_dot_q4_k_q8_k_pair(w_a: &[u8], w_b: &[u8], xq: &[BlockQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mut acc_fa = _mm512_setzero_ps();
    let mut acc_fb = _mm512_setzero_ps();
    let mut sum_min_fa = 0.0f32;
    let mut sum_min_fb = 0.0f32;
    let nb = xq.len();
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    for b in 0..nb {
        let ba = ptr_a.add(b * 144);
        let bb = ptr_b.add(b * 144);
        if b + 1 < nb {
            _mm_prefetch(ba.add(144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(ba.add(208) as *const i8, _MM_HINT_T0);
            _mm_prefetch(bb.add(144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(bb.add(208) as *const i8, _MM_HINT_T0);
        }
        let xb = xq.get_unchecked(b);
        let (da_raw, dmina_raw) = f16c_read_pair(ba);
        let (db_raw, dminb_raw) = f16c_read_pair(bb);
        let da = da_raw * xb.d;
        let dmina = dmina_raw * xb.d;
        let db = db_raw * xb.d;
        let dminb = dminb_raw * xb.d;

        let (sca, mna) = unpack_q4k_scales_mins_branchless(std::slice::from_raw_parts(ba.add(4), 12));
        let (scb, mnb) = unpack_q4k_scales_mins_branchless(std::slice::from_raw_parts(bb.add(4), 12));

        let b0 = xb.bsums[0] as i32 + xb.bsums[1] as i32;
        let b1 = xb.bsums[2] as i32 + xb.bsums[3] as i32;
        let b2 = xb.bsums[4] as i32 + xb.bsums[5] as i32;
        let b3 = xb.bsums[6] as i32 + xb.bsums[7] as i32;
        let b4 = xb.bsums[8] as i32 + xb.bsums[9] as i32;
        let b5 = xb.bsums[10] as i32 + xb.bsums[11] as i32;
        let b6 = xb.bsums[12] as i32 + xb.bsums[13] as i32;
        let b7 = xb.bsums[14] as i32 + xb.bsums[15] as i32;

        let sum_mina = (mna[0] as i32) * b0 + (mna[1] as i32) * b1 + (mna[2] as i32) * b2 + (mna[3] as i32) * b3
            + (mna[4] as i32) * b4 + (mna[5] as i32) * b5 + (mna[6] as i32) * b6 + (mna[7] as i32) * b7;
        let sum_minb = (mnb[0] as i32) * b0 + (mnb[1] as i32) * b1 + (mnb[2] as i32) * b2 + (mnb[3] as i32) * b3
            + (mnb[4] as i32) * b4 + (mnb[5] as i32) * b5 + (mnb[6] as i32) * b6 + (mnb[7] as i32) * b7;

        let qsa = ba.add(16);
        let qsb = bb.add(16);
        let mut acc_a = _mm512_setzero_si512();
        let mut acc_b = _mm512_setzero_si512();
        for c in 0..4 {
            let is = c * 2;
            let x64 = _mm512_loadu_epi8(xb.qs.as_ptr().add(c * 64));

            let qa = _mm256_loadu_si256(qsa.add(c * 32) as *const __m256i);
            let qa64 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(qa, mask_lo)),
                _mm256_and_si256(_mm256_srli_epi16(qa, 4), mask_lo),
                1,
            );
            let qb = _mm256_loadu_si256(qsb.add(c * 32) as *const __m256i);
            let qb64 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(qb, mask_lo)),
                _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask_lo),
                1,
            );

            let p16a = _mm512_maddubs_epi16(qa64, x64);
            let p16b = _mm512_maddubs_epi16(qb64, x64);
            let vsca = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(sca[is] as i16)),
                _mm256_set1_epi16(sca[is + 1] as i16),
                1,
            );
            let vscb = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(scb[is] as i16)),
                _mm256_set1_epi16(scb[is + 1] as i16),
                1,
            );
            acc_a = _mm512_add_epi32(acc_a, _mm512_madd_epi16(p16a, vsca));
            acc_b = _mm512_add_epi32(acc_b, _mm512_madd_epi16(p16b, vscb));
        }

        acc_fa = _mm512_fmadd_ps(_mm512_set1_ps(da), _mm512_cvtepi32_ps(acc_a), acc_fa);
        acc_fb = _mm512_fmadd_ps(_mm512_set1_ps(db), _mm512_cvtepi32_ps(acc_b), acc_fb);
        sum_min_fa += dmina * (sum_mina as f32);
        sum_min_fb += dminb * (sum_minb as f32);
    }
    (
        _mm512_reduce_add_ps(acc_fa) - sum_min_fa,
        _mm512_reduce_add_ps(acc_fb) - sum_min_fb,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn avx2_vec_dot_q6_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_2b = _mm256_set1_epi8(0x03);
    let mut acc_f = _mm256_setzero_ps();
    let mut bias_f = 0.0f32;
    let nb = xq.len();
    let base_ptr = w_row.as_ptr();

    for b in 0..nb {
        let blk_ptr = base_ptr.add(b * 210);
        if b + 1 < nb {
            _mm_prefetch(blk_ptr.add(210) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk_ptr.add(274) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk_ptr.add(338) as *const i8, _MM_HINT_T0);
        }
        let xb = xq.get_unchecked(b);
        let ql = blk_ptr;
        let qh = blk_ptr.add(128);
        let scales = std::slice::from_raw_parts(blk_ptr.add(192), 16);
        let d = f16c_read_one(blk_ptr.add(208)) * xb.d;

        // Exact unsigned (q_u6 - 32) bias term via precomputed xb.bsums[0..16]:
        // eliminates ALL 16 sign_epi8 instructions AND ALL 8 mullo_epi32 instructions per block!
        let mut bsum_sc = 0i32;
        for g in 0..16 {
            bsum_sc += (scales[g] as i8 as i32) * (xb.bsums[g] as i32);
        }

        let mut acc = _mm256_setzero_si256();
        for h in 0..2 {
            let ql0 = _mm256_loadu_si256(ql.add(h * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(ql.add(h * 64 + 32) as *const __m256i);
            let qhv = _mm256_loadu_si256(qh.add(h * 32) as *const __m256i);

            // Unsigned 6-bit values in [0..63]
            let q1 = _mm256_or_si256(
                _mm256_and_si256(ql0, mask_lo),
                _mm256_slli_epi16(_mm256_and_si256(qhv, mask_2b), 4),
            );
            let q2 = _mm256_or_si256(
                _mm256_and_si256(ql1, mask_lo),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_2b), 4),
            );
            let q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask_2b), 4),
            );
            let q4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask_2b), 4),
            );

            let x_base = xb.qs.as_ptr().add(h * 128);
            let x1 = _mm256_loadu_si256(x_base as *const __m256i);
            let x2 = _mm256_loadu_si256(x_base.add(32) as *const __m256i);
            let x3 = _mm256_loadu_si256(x_base.add(64) as *const __m256i);
            let x4 = _mm256_loadu_si256(x_base.add(96) as *const __m256i);

            let sc_h = &scales[h * 8..(h + 1) * 8];
            let s1 = _mm256_set_m128i(
                _mm_set1_epi16(sc_h[1] as i8 as i16),
                _mm_set1_epi16(sc_h[0] as i8 as i16),
            );
            let s2 = _mm256_set_m128i(
                _mm_set1_epi16(sc_h[3] as i8 as i16),
                _mm_set1_epi16(sc_h[2] as i8 as i16),
            );
            let s3 = _mm256_set_m128i(
                _mm_set1_epi16(sc_h[5] as i8 as i16),
                _mm_set1_epi16(sc_h[4] as i8 as i16),
            );
            let s4 = _mm256_set_m128i(
                _mm_set1_epi16(sc_h[7] as i8 as i16),
                _mm_set1_epi16(sc_h[6] as i8 as i16),
            );

            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), s1);
            let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x2), s2);
            let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x3), s3);
            let p4 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, x4), s4);

            acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_add_epi32(p1, p2), _mm256_add_epi32(p3, p4)));
        }
        acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc), acc_f);
        bias_f += d * ((32 * bsum_sc) as f32);
    }
    hsum256_ps(acc_f) - bias_f
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
unsafe fn avx512_vec_dot_q6_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_2b = _mm256_set1_epi8(0x03);
    let mut acc_f = _mm512_setzero_ps();
    let mut bias_f = 0.0f32;
    let nb = xq.len();
    let base_ptr = w_row.as_ptr();

    for b in 0..nb {
        let blk_ptr = base_ptr.add(b * 210);
        if b + 1 < nb {
            _mm_prefetch(blk_ptr.add(210) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk_ptr.add(274) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk_ptr.add(338) as *const i8, _MM_HINT_T0);
        }
        let xb = xq.get_unchecked(b);
        let ql = blk_ptr;
        let qh = blk_ptr.add(128);
        let scales = std::slice::from_raw_parts(blk_ptr.add(192), 16);
        let d = f16c_read_one(blk_ptr.add(208)) * xb.d;

        let mut bsum_sc = 0i32;
        for g in 0..16 {
            bsum_sc += (scales[g] as i8 as i32) * (xb.bsums[g] as i32);
        }

        let mut acc = _mm512_setzero_si512();
        for h in 0..2 {
            let ql0 = _mm256_loadu_si256(ql.add(h * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(ql.add(h * 64 + 32) as *const __m256i);
            let qhv = _mm256_loadu_si256(qh.add(h * 32) as *const __m256i);

            let q1 = _mm256_or_si256(
                _mm256_and_si256(ql0, mask_lo),
                _mm256_slli_epi16(_mm256_and_si256(qhv, mask_2b), 4),
            );
            let q2 = _mm256_or_si256(
                _mm256_and_si256(ql1, mask_lo),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_2b), 4),
            );
            let q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask_2b), 4),
            );
            let q4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask_2b), 4),
            );

            let q12 = _mm512_inserti64x4(_mm512_castsi256_si512(q1), q2, 1);
            let q34 = _mm512_inserti64x4(_mm512_castsi256_si512(q3), q4, 1);

            let x_base = xb.qs.as_ptr().add(h * 128);
            let x12 = _mm512_loadu_epi8(x_base);
            let x34 = _mm512_loadu_epi8(x_base.add(64));

            // max |2 * 63 * 127| = 16002 <= 32767 -> exact in i16 with ZERO vpmulld!
            let p12 = _mm512_maddubs_epi16(q12, x12);
            let p34 = _mm512_maddubs_epi16(q34, x34);

            let sc_h = &scales[h * 8..(h + 1) * 8];
            let s1 = _mm256_set_m128i(
                _mm_set1_epi16(sc_h[1] as i8 as i16),
                _mm_set1_epi16(sc_h[0] as i8 as i16),
            );
            let s2 = _mm256_set_m128i(
                _mm_set1_epi16(sc_h[3] as i8 as i16),
                _mm_set1_epi16(sc_h[2] as i8 as i16),
            );
            let s3 = _mm256_set_m128i(
                _mm_set1_epi16(sc_h[5] as i8 as i16),
                _mm_set1_epi16(sc_h[4] as i8 as i16),
            );
            let s4 = _mm256_set_m128i(
                _mm_set1_epi16(sc_h[7] as i8 as i16),
                _mm_set1_epi16(sc_h[6] as i8 as i16),
            );
            let s12 = _mm512_inserti64x4(_mm512_castsi256_si512(s1), s2, 1);
            let s34 = _mm512_inserti64x4(_mm512_castsi256_si512(s3), s4, 1);

            acc = _mm512_add_epi32(
                acc,
                _mm512_add_epi32(_mm512_madd_epi16(p12, s12), _mm512_madd_epi16(p34, s34)),
            );
        }
        acc_f = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(acc), acc_f);
        bias_f += d * ((32 * bsum_sc) as f32);
    }
    _mm512_reduce_add_ps(acc_f) - bias_f
}

// ============================================================================
// x86_64 AVX2 & AVX-512 IQ2_S / IQ2_XS / IQ3_S kernels (Muse Glimmer 30B!)
// ============================================================================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn avx2_vec_dot_iq2_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let shuf_signs = _mm256_set_epi8(
        3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let bit_mask = _mm256_set_epi8(
        -128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1,
        -128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1,
    );
    let ones_i8 = _mm256_set1_epi8(1);
    let mut acc_f = _mm256_setzero_ps();
    let nb = xq.len();
    let base_ptr = w_row.as_ptr();

    for b in 0..nb {
        let blk_ptr = base_ptr.add(b * 82);
        if b + 1 < nb {
            _mm_prefetch(blk_ptr.add(82) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk_ptr.add(146) as *const i8, _MM_HINT_T0);
        }
        let xb = xq.get_unchecked(b);
        let d = f16c_read_one(blk_ptr) * xb.d * 0.125;
        let qs_all = blk_ptr.add(2);
        let signs_all = blk_ptr.add(34);
        let qh = blk_ptr.add(66);
        let scales = blk_ptr.add(74);

        let mut acc = _mm256_setzero_si256();
        for ib32 in 0..8 {
            let sb_sc = *scales.add(ib32);
            let sc0 = 1 + 2 * (sb_sc & 0x0F) as i16;
            let sc1 = 1 + 2 * (sb_sc >> 4) as i16;
            let qp = qs_all.add(ib32 * 4);
            let qhb = *qh.add(ib32) as usize;

            let g0 = *IQ2S_GRID.get_unchecked((*qp as usize) | ((qhb << 8) & 0x300));
            let g1 = *IQ2S_GRID.get_unchecked((*qp.add(1) as usize) | ((qhb << 6) & 0x300));
            let g2 = *IQ2S_GRID.get_unchecked((*qp.add(2) as usize) | ((qhb << 4) & 0x300));
            let g3 = *IQ2S_GRID.get_unchecked((*qp.add(3) as usize) | ((qhb << 2) & 0x300));
            let g_vec = _mm256_set_epi64x(g3 as i64, g2 as i64, g1 as i64, g0 as i64);

            let s32 = std::ptr::read_unaligned(signs_all.add(ib32 * 4) as *const i32);
            let s_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(s32), shuf_signs);
            let neg_mask = _mm256_cmpeq_epi8(_mm256_and_si256(s_bytes, bit_mask), bit_mask);
            let sign_mask = _mm256_or_si256(neg_mask, ones_i8);

            let x_vec = _mm256_loadu_si256(xb.qs.as_ptr().add(ib32 * 32) as *const __m256i);
            let x_signed = _mm256_sign_epi8(x_vec, sign_mask);
            let p16 = _mm256_maddubs_epi16(g_vec, x_signed);
            let sc_vec = _mm256_set_m128i(_mm_set1_epi16(sc1), _mm_set1_epi16(sc0));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, sc_vec));
        }
        acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc), acc_f);
    }
    hsum256_ps(acc_f)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
#[inline]
unsafe fn avx512_iq2s_scale_perms() -> [std::arch::x86_64::__m512i; 4] {
    use std::arch::x86_64::*;
    let p0 = _mm512_set_epi16(
        3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let p1 = _mm512_set_epi16(
        7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6,
        5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4,
    );
    let p2 = _mm512_set_epi16(
        11, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10, 10, 10, 10, 10,
        9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 8, 8,
    );
    let p3 = _mm512_set_epi16(
        15, 15, 15, 15, 15, 15, 15, 15, 14, 14, 14, 14, 14, 14, 14, 14,
        13, 13, 13, 13, 13, 13, 13, 13, 12, 12, 12, 12, 12, 12, 12, 12,
    );
    [p0, p1, p2, p3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
#[inline]
unsafe fn avx512_unpack_iq2s_scales_zmm(
    scales_ptr: *const u8,
    mask_0f_128: std::arch::x86_64::__m128i,
    ones_i16_256: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let sc_raw = _mm_loadl_epi64(scales_ptr as *const __m128i);
    let sc_lo = _mm_and_si128(sc_raw, mask_0f_128);
    let sc_hi = _mm_and_si128(_mm_srli_epi16(sc_raw, 4), mask_0f_128);
    let sc16_u8 = _mm_unpacklo_epi8(sc_lo, sc_hi);
    let sc16_i16 = _mm256_add_epi16(_mm256_slli_epi16(_mm256_cvtepu8_epi16(sc16_u8), 1), ones_i16_256);
    _mm512_castsi256_si512(sc16_i16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
unsafe fn avx512_vec_dot_iq2_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let zero512 = _mm512_setzero_si512();
    let qh_shifts = _mm256_set_epi32(2, 4, 6, 8, 2, 4, 6, 8);
    let mask_0x300 = _mm256_set1_epi32(0x300);
    let mask_0f_128 = _mm_set1_epi8(0x0F);
    let ones_i16_256 = _mm256_set1_epi16(1);
    let perms = avx512_iq2s_scale_perms();
    let grid_ptr = IQ2S_GRID.as_ptr() as *const i64;

    let mut acc_f = _mm512_setzero_ps();
    let nb = xq.len();
    let base_ptr = w_row.as_ptr();

    for b in 0..nb {
        let blk_ptr = base_ptr.add(b * 82);
        if b + 1 < nb {
            _mm_prefetch(blk_ptr.add(82) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk_ptr.add(146) as *const i8, _MM_HINT_T0);
        }
        let xb = xq.get_unchecked(b);
        let d = f16c_read_one(blk_ptr) * xb.d * 0.125;
        let qs_all = blk_ptr.add(2);
        let signs_all = blk_ptr.add(34);
        let qh = blk_ptr.add(66);
        let sc_zmm = avx512_unpack_iq2s_scales_zmm(blk_ptr.add(74), mask_0f_128, ones_i16_256);

        let mut acc = _mm512_setzero_si512();
        for p in 0..4 {
            let ib_a = p * 2;
            let q8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs_all.add(p * 8) as *const __m128i));
            let qh_v = _mm256_set_m128i(
                _mm_set1_epi32(*qh.add(ib_a + 1) as i32),
                _mm_set1_epi32(*qh.add(ib_a) as i32),
            );
            let idx8 = _mm256_or_si256(q8, _mm256_and_si256(_mm256_sllv_epi32(qh_v, qh_shifts), mask_0x300));
            let g64 = _mm512_i32gather_epi64::<8>(idx8, grid_ptr);

            let s64 = std::ptr::read_unaligned(signs_all.add(p * 8) as *const u64);
            let x64 = _mm512_loadu_epi8(xb.qs.as_ptr().add(p * 64));
            let x_signed = _mm512_mask_sub_epi8(x64, s64, zero512, x64);

            let p16 = _mm512_maddubs_epi16(g64, x_signed);
            let sc64 = _mm512_permutexvar_epi16(*perms.get_unchecked(p), sc_zmm);
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p16, sc64));
        }
        acc_f = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(acc), acc_f);
    }
    _mm512_reduce_add_ps(acc_f)
}

/// 2-row AVX-512 `IQ2_S × Q8_K` dot product using hardware `vpgatherdq` + `vpermw`:
/// Zero GPR->XMM `vpinsrq` bottlenecks; loads `x64` ONCE for both rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
unsafe fn avx512_vec_dot_iq2_s_q8_k_pair(w_a: &[u8], w_b: &[u8], xq: &[BlockQ8K]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let zero512 = _mm512_setzero_si512();
    let qh_shifts = _mm256_set_epi32(2, 4, 6, 8, 2, 4, 6, 8);
    let mask_0x300 = _mm256_set1_epi32(0x300);
    let mask_0f_128 = _mm_set1_epi8(0x0F);
    let ones_i16_256 = _mm256_set1_epi16(1);
    let perms = avx512_iq2s_scale_perms();
    let grid_ptr = IQ2S_GRID.as_ptr() as *const i64;

    let mut acc_fa = _mm512_setzero_ps();
    let mut acc_fb = _mm512_setzero_ps();
    let nb = xq.len();
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    for b in 0..nb {
        let ba = ptr_a.add(b * 82);
        let bb = ptr_b.add(b * 82);
        if b + 1 < nb {
            _mm_prefetch(ba.add(82) as *const i8, _MM_HINT_T0);
            _mm_prefetch(ba.add(146) as *const i8, _MM_HINT_T0);
            _mm_prefetch(bb.add(82) as *const i8, _MM_HINT_T0);
            _mm_prefetch(bb.add(146) as *const i8, _MM_HINT_T0);
        }
        let xb = xq.get_unchecked(b);
        let da = f16c_read_one(ba) * xb.d * 0.125;
        let db = f16c_read_one(bb) * xb.d * 0.125;
        let qsa = ba.add(2);
        let signsa = ba.add(34);
        let qha = ba.add(66);
        let sca_zmm = avx512_unpack_iq2s_scales_zmm(ba.add(74), mask_0f_128, ones_i16_256);

        let qsb = bb.add(2);
        let signsb = bb.add(34);
        let qhb = bb.add(66);
        let scb_zmm = avx512_unpack_iq2s_scales_zmm(bb.add(74), mask_0f_128, ones_i16_256);

        let mut acc_a = _mm512_setzero_si512();
        let mut acc_b = _mm512_setzero_si512();
        for p in 0..4 {
            let ib_0 = p * 2;
            let perm = *perms.get_unchecked(p);
            let x64 = _mm512_loadu_epi8(xb.qs.as_ptr().add(p * 64));

            // Row A: 1 vpgatherdq + 1 masked sub + 1 vpmaddubsw + 1 vpermw + 1 vpmaddwd!
            let q8a = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qsa.add(p * 8) as *const __m128i));
            let qhva = _mm256_set_m128i(
                _mm_set1_epi32(*qha.add(ib_0 + 1) as i32),
                _mm_set1_epi32(*qha.add(ib_0) as i32),
            );
            let idx8a = _mm256_or_si256(q8a, _mm256_and_si256(_mm256_sllv_epi32(qhva, qh_shifts), mask_0x300));
            let ga64 = _mm512_i32gather_epi64::<8>(idx8a, grid_ptr);
            let s64a = std::ptr::read_unaligned(signsa.add(p * 8) as *const u64);
            let x_sa = _mm512_mask_sub_epi8(x64, s64a, zero512, x64);
            let p16a = _mm512_maddubs_epi16(ga64, x_sa);
            let sca64 = _mm512_permutexvar_epi16(perm, sca_zmm);
            acc_a = _mm512_add_epi32(acc_a, _mm512_madd_epi16(p16a, sca64));

            // Row B (reusing x64 already in ZMM!)
            let q8b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qsb.add(p * 8) as *const __m128i));
            let qhvb = _mm256_set_m128i(
                _mm_set1_epi32(*qhb.add(ib_0 + 1) as i32),
                _mm_set1_epi32(*qhb.add(ib_0) as i32),
            );
            let idx8b = _mm256_or_si256(q8b, _mm256_and_si256(_mm256_sllv_epi32(qhvb, qh_shifts), mask_0x300));
            let gb64 = _mm512_i32gather_epi64::<8>(idx8b, grid_ptr);
            let s64b = std::ptr::read_unaligned(signsb.add(p * 8) as *const u64);
            let x_sb = _mm512_mask_sub_epi8(x64, s64b, zero512, x64);
            let p16b = _mm512_maddubs_epi16(gb64, x_sb);
            let scb64 = _mm512_permutexvar_epi16(perm, scb_zmm);
            acc_b = _mm512_add_epi32(acc_b, _mm512_madd_epi16(p16b, scb64));
        }
        acc_fa = _mm512_fmadd_ps(_mm512_set1_ps(da), _mm512_cvtepi32_ps(acc_a), acc_fa);
        acc_fb = _mm512_fmadd_ps(_mm512_set1_ps(db), _mm512_cvtepi32_ps(acc_b), acc_fb);
    }
    (_mm512_reduce_add_ps(acc_fa), _mm512_reduce_add_ps(acc_fb))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
unsafe fn avx512_matmat_iq2_s_tile<const K: usize>(
    w_row: &[u8],
    xq: &[Vec<BlockQ8K>],
    tile_off: usize,
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = xq[0].len();
    let zero512 = _mm512_setzero_si512();
    let qh_shifts = _mm256_set_epi32(2, 4, 6, 8, 2, 4, 6, 8);
    let mask_0x300 = _mm256_set1_epi32(0x300);
    let mask_0f_128 = _mm_set1_epi8(0x0F);
    let ones_i16_256 = _mm256_set1_epi16(1);
    let perms = avx512_iq2s_scale_perms();
    let grid_ptr = IQ2S_GRID.as_ptr() as *const i64;
    let base_ptr = w_row.as_ptr();

    let mut x_ptrs = [std::ptr::null::<BlockQ8K>(); K];
    for t in 0..K {
        x_ptrs[t] = xq.get_unchecked(tile_off + t).as_ptr();
    }
    let mut acc_f = [0.0f32; K];

    for b in 0..nb {
        let blk_ptr = base_ptr.add(b * 82);
        if b + 1 < nb {
            _mm_prefetch(blk_ptr.add(82) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk_ptr.add(146) as *const i8, _MM_HINT_T0);
        }
        let d_w = f16c_read_one(blk_ptr) * 0.125;
        let qs_all = blk_ptr.add(2);
        let signs_all = blk_ptr.add(34);
        let qh = blk_ptr.add(66);
        let sc_zmm = avx512_unpack_iq2s_scales_zmm(blk_ptr.add(74), mask_0f_128, ones_i16_256);

        let mut acc_i = [zero512; K];
        for p in 0..4 {
            let ib_a = p * 2;
            let q8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs_all.add(p * 8) as *const __m128i));
            let qh_v = _mm256_set_m128i(
                _mm_set1_epi32(*qh.add(ib_a + 1) as i32),
                _mm_set1_epi32(*qh.add(ib_a) as i32),
            );
            let idx8 = _mm256_or_si256(q8, _mm256_and_si256(_mm256_sllv_epi32(qh_v, qh_shifts), mask_0x300));
            let g64 = _mm512_i32gather_epi64::<8>(idx8, grid_ptr);
            let s64 = std::ptr::read_unaligned(signs_all.add(p * 8) as *const u64);
            let sc64 = _mm512_permutexvar_epi16(*perms.get_unchecked(p), sc_zmm);

            let x_off = p * 64;
            for t in 0..K {
                let x64 = _mm512_loadu_epi8((*x_ptrs[t].add(b)).qs.as_ptr().add(x_off));
                let x_signed = _mm512_mask_sub_epi8(x64, s64, zero512, x64);
                let p16 = _mm512_maddubs_epi16(g64, x_signed);
                acc_i[t] = _mm512_add_epi32(acc_i[t], _mm512_madd_epi16(p16, sc64));
            }
        }
        for t in 0..K {
            let d = d_w * (*x_ptrs[t].add(b)).d;
            acc_f[t] += d * (_mm512_reduce_add_epi32(acc_i[t]) as f32);
        }
    }
    for t in 0..K {
        dst[tile_off + t] = acc_f[t];
    }
}

/// Zero-spill const-tiled AVX-512 batched kernel for `IQ2_S`.
#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
unsafe fn avx512_matmat_iq2_s_row(w_row: &[u8], xq: &[Vec<BlockQ8K>], dst: &mut [f32]) {
    let batch = xq.len();
    let mut off = 0usize;
    while off + 8 <= batch {
        avx512_matmat_iq2_s_tile::<8>(w_row, xq, off, dst);
        off += 8;
    }
    if off + 4 <= batch {
        avx512_matmat_iq2_s_tile::<4>(w_row, xq, off, dst);
        off += 4;
    }
    if off + 2 <= batch {
        avx512_matmat_iq2_s_tile::<2>(w_row, xq, off, dst);
        off += 2;
    }
    if off < batch {
        dst[off] = avx512_vec_dot_iq2_s_q8_k(w_row, &xq[off]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
unsafe fn avx512_matmat_q4_k_tile<const K: usize>(
    w_row: &[u8],
    xq: &[Vec<BlockQ8K>],
    tile_off: usize,
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = xq[0].len();
    let mask_0f = _mm512_set1_epi8(0x0F);
    let zero512 = _mm512_setzero_si512();
    let base_ptr = w_row.as_ptr();

    let mut x_ptrs = [std::ptr::null::<BlockQ8K>(); K];
    for t in 0..K {
        x_ptrs[t] = xq.get_unchecked(tile_off + t).as_ptr();
    }
    let mut acc_f = [0.0f32; K];

    for b in 0..nb {
        let blk = base_ptr.add(b * 144);
        if b + 1 < nb {
            _mm_prefetch(blk.add(144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk.add(208) as *const i8, _MM_HINT_T0);
        }
        let d_w = f16c_read_one(blk);
        let dmin_w = f16c_read_one(blk.add(2));
        let (sc, mn) = unpack_q4k_scales_mins_branchless(std::slice::from_raw_parts(blk.add(4), 12));
        let qs = blk.add(16);

        let mut acc_i = [zero512; K];
        for c in 0..4usize {
            let is = c * 2;
            let raw32 = _mm256_loadu_si256(qs.add(c * 32) as *const __m256i);
            let lo32 = _mm256_and_si256(raw32, _mm256_set1_epi8(0x0F));
            let hi32 = _mm256_and_si256(_mm256_srli_epi16(raw32, 4), _mm256_set1_epi8(0x0F));
            let w64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo32), hi32, 1);
            let sc64 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(sc[is] as i16)),
                _mm256_set1_epi16(sc[is + 1] as i16),
                1,
            );
            let _ = mask_0f;
            let x_off = c * 64;
            for t in 0..K {
                let x64 = _mm512_loadu_epi8((*x_ptrs[t].add(b)).qs.as_ptr().add(x_off));
                let p16 = _mm512_maddubs_epi16(w64, x64);
                acc_i[t] = _mm512_add_epi32(acc_i[t], _mm512_madd_epi16(p16, sc64));
            }
        }
        for t in 0..K {
            let xb = &*x_ptrs[t].add(b);
            let sum_min = (mn[0] as i32) * (xb.bsums[0] as i32 + xb.bsums[1] as i32)
                + (mn[1] as i32) * (xb.bsums[2] as i32 + xb.bsums[3] as i32)
                + (mn[2] as i32) * (xb.bsums[4] as i32 + xb.bsums[5] as i32)
                + (mn[3] as i32) * (xb.bsums[6] as i32 + xb.bsums[7] as i32)
                + (mn[4] as i32) * (xb.bsums[8] as i32 + xb.bsums[9] as i32)
                + (mn[5] as i32) * (xb.bsums[10] as i32 + xb.bsums[11] as i32)
                + (mn[6] as i32) * (xb.bsums[12] as i32 + xb.bsums[13] as i32)
                + (mn[7] as i32) * (xb.bsums[14] as i32 + xb.bsums[15] as i32);
            acc_f[t] += (d_w * xb.d) * (_mm512_reduce_add_epi32(acc_i[t]) as f32)
                - (dmin_w * xb.d) * (sum_min as f32);
        }
    }
    for t in 0..K {
        dst[tile_off + t] = acc_f[t];
    }
}

/// Zero-spill const-tiled AVX-512 batched kernel for `Q4_K` (accelerates `wo`, `lm_head`, and all 5 DFlash2 layers!).
#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
unsafe fn avx512_matmat_q4_k_row(w_row: &[u8], xq: &[Vec<BlockQ8K>], dst: &mut [f32]) {
    let batch = xq.len();
    let mut off = 0usize;
    while off + 8 <= batch {
        avx512_matmat_q4_k_tile::<8>(w_row, xq, off, dst);
        off += 8;
    }
    if off + 4 <= batch {
        avx512_matmat_q4_k_tile::<4>(w_row, xq, off, dst);
        off += 4;
    }
    if off + 2 <= batch {
        avx512_matmat_q4_k_tile::<2>(w_row, xq, off, dst);
        off += 2;
    }
    if off < batch {
        dst[off] = avx512_vec_dot_q4_k_q8_k(w_row, &xq[off]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
unsafe fn avx512_matmat_iq3_s_tile<const K: usize>(
    w_row: &[u8],
    xq: &[Vec<BlockQ8K>],
    tile_off: usize,
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = xq[0].len();
    let zero512 = _mm512_setzero_si512();
    let grid_ptr = IQ3S_GRID.as_ptr() as *const i32;
    let base_ptr = w_row.as_ptr();

    let mut x_ptrs = [std::ptr::null::<BlockQ8K>(); K];
    for t in 0..K {
        x_ptrs[t] = xq.get_unchecked(tile_off + t).as_ptr();
    }
    let mut acc_f = [0.0f32; K];

    for b in 0..nb {
        let blk = base_ptr.add(b * 110);
        if b + 1 < nb {
            _mm_prefetch(blk.add(110) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk.add(174) as *const i8, _MM_HINT_T0);
        }
        let d_w = f16c_read_one(blk);
        let qs_all = blk.add(2);
        let qh_all = blk.add(66);
        let signs_all = blk.add(74);
        let scales = blk.add(106);

        let mut acc_i = [zero512; K];
        for p in 0..4usize {
            let ib_a = p * 2;
            let ib_b = ib_a + 1;
            let qha = *qh_all.add(ib_a) as usize;
            let qhb = *qh_all.add(ib_b) as usize;
            let qa = qs_all.add(ib_a * 8);
            let qb = qs_all.add(ib_b * 8);
            let idx16 = _mm512_set_epi32(
                ((*qb.add(7) as usize) | ((qhb << 1) & 256)) as i32,
                ((*qb.add(6) as usize) | ((qhb << 2) & 256)) as i32,
                ((*qb.add(5) as usize) | ((qhb << 3) & 256)) as i32,
                ((*qb.add(4) as usize) | ((qhb << 4) & 256)) as i32,
                ((*qb.add(3) as usize) | ((qhb << 5) & 256)) as i32,
                ((*qb.add(2) as usize) | ((qhb << 6) & 256)) as i32,
                ((*qb.add(1) as usize) | ((qhb << 7) & 256)) as i32,
                ((*qb.add(0) as usize) | ((qhb << 8) & 256)) as i32,
                ((*qa.add(7) as usize) | ((qha << 1) & 256)) as i32,
                ((*qa.add(6) as usize) | ((qha << 2) & 256)) as i32,
                ((*qa.add(5) as usize) | ((qha << 3) & 256)) as i32,
                ((*qa.add(4) as usize) | ((qha << 4) & 256)) as i32,
                ((*qa.add(3) as usize) | ((qha << 5) & 256)) as i32,
                ((*qa.add(2) as usize) | ((qha << 6) & 256)) as i32,
                ((*qa.add(1) as usize) | ((qha << 7) & 256)) as i32,
                ((*qa.add(0) as usize) | ((qha << 8) & 256)) as i32,
            );
            let g64 = _mm512_i32gather_epi32::<4>(idx16, grid_ptr);
            let s64 = std::ptr::read_unaligned(signs_all.add(p * 8) as *const u64);
            let sc_b = *scales.add(p);
            let sc64 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(1 + 2 * (sc_b & 0x0F) as i16)),
                _mm256_set1_epi16(1 + 2 * (sc_b >> 4) as i16),
                1,
            );

            let x_off = p * 64;
            for t in 0..K {
                let x64 = _mm512_loadu_epi8((*x_ptrs[t].add(b)).qs.as_ptr().add(x_off));
                let x_signed = _mm512_mask_sub_epi8(x64, s64, zero512, x64);
                let p16 = _mm512_maddubs_epi16(g64, x_signed);
                acc_i[t] = _mm512_add_epi32(acc_i[t], _mm512_madd_epi16(p16, sc64));
            }
        }
        for t in 0..K {
            let d = d_w * (*x_ptrs[t].add(b)).d;
            acc_f[t] += d * (_mm512_reduce_add_epi32(acc_i[t]) as f32);
        }
    }
    for t in 0..K {
        dst[tile_off + t] = acc_f[t];
    }
}

/// Zero-spill const-tiled AVX-512 batched kernel for `IQ3_S`.
#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
unsafe fn avx512_matmat_iq3_s_row(w_row: &[u8], xq: &[Vec<BlockQ8K>], dst: &mut [f32]) {
    let batch = xq.len();
    let mut off = 0usize;
    while off + 8 <= batch {
        avx512_matmat_iq3_s_tile::<8>(w_row, xq, off, dst);
        off += 8;
    }
    if off + 4 <= batch {
        avx512_matmat_iq3_s_tile::<4>(w_row, xq, off, dst);
        off += 4;
    }
    if off + 2 <= batch {
        avx512_matmat_iq3_s_tile::<2>(w_row, xq, off, dst);
        off += 2;
    }
    if off < batch {
        dst[off] = avx512_vec_dot_iq3_s_q8_k(w_row, &xq[off]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn avx2_vec_dot_iq2_xs_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let shuf_signs = _mm256_set_epi8(
        3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let bit_mask = _mm256_set_epi8(
        -128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1,
        -128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1,
    );
    let ones_i8 = _mm256_set1_epi8(1);
    let mut acc_f = _mm256_setzero_ps();
    let nb = xq.len();
    let base_ptr = w_row.as_ptr();

    for b in 0..nb {
        let blk_ptr = base_ptr.add(b * 74);
        if b + 1 < nb {
            _mm_prefetch(blk_ptr.add(74) as *const i8, _MM_HINT_T0);
        }
        let xb = xq.get_unchecked(b);
        let d = f16c_read_one(blk_ptr) * xb.d * 0.125;
        let qs_ptr = blk_ptr.add(2);
        let scales = blk_ptr.add(66);

        let mut acc = _mm256_setzero_si256();
        for ib32 in 0..8 {
            let sb_sc = *scales.add(ib32);
            let sc0 = 1 + 2 * (sb_sc & 0x0F) as i16;
            let sc1 = 1 + 2 * (sb_sc >> 4) as i16;
            let qp = qs_ptr.add(ib32 * 8) as *const u16;
            let q0 = std::ptr::read_unaligned(qp) as usize;
            let q1 = std::ptr::read_unaligned(qp.add(1)) as usize;
            let q2 = std::ptr::read_unaligned(qp.add(2)) as usize;
            let q3 = std::ptr::read_unaligned(qp.add(3)) as usize;

            let g0 = *IQ2XS_GRID.get_unchecked(q0 & 511);
            let g1 = *IQ2XS_GRID.get_unchecked(q1 & 511);
            let g2 = *IQ2XS_GRID.get_unchecked(q2 & 511);
            let g3 = *IQ2XS_GRID.get_unchecked(q3 & 511);
            let g_vec = _mm256_set_epi64x(g3 as i64, g2 as i64, g1 as i64, g0 as i64);

            let s32 = u32::from_le_bytes([
                *KSIGNS_IQ2XS.get_unchecked(q0 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q1 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q2 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q3 >> 9),
            ]) as i32;
            let s_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(s32), shuf_signs);
            let neg_mask = _mm256_cmpeq_epi8(_mm256_and_si256(s_bytes, bit_mask), bit_mask);
            let sign_mask = _mm256_or_si256(neg_mask, ones_i8);

            let x_vec = _mm256_loadu_si256(xb.qs.as_ptr().add(ib32 * 32) as *const __m256i);
            let x_signed = _mm256_sign_epi8(x_vec, sign_mask);
            let p16 = _mm256_maddubs_epi16(g_vec, x_signed);
            let sc_vec = _mm256_set_m128i(_mm_set1_epi16(sc1), _mm_set1_epi16(sc0));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, sc_vec));
        }
        acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc), acc_f);
    }
    hsum256_ps(acc_f)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
unsafe fn avx512_vec_dot_iq2_xs_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let zero512 = _mm512_setzero_si512();
    let mut acc_f = _mm512_setzero_ps();
    let nb = xq.len();
    let base_ptr = w_row.as_ptr();

    for b in 0..nb {
        let blk_ptr = base_ptr.add(b * 74);
        if b + 1 < nb {
            _mm_prefetch(blk_ptr.add(74) as *const i8, _MM_HINT_T0);
        }
        let xb = xq.get_unchecked(b);
        let d = f16c_read_one(blk_ptr) * xb.d * 0.125;
        let qs_ptr = blk_ptr.add(2);
        let scales = blk_ptr.add(66);

        let mut acc = _mm512_setzero_si512();
        for p in 0..4 {
            let ib_a = p * 2;
            let ib_b = ib_a + 1;
            let qp = qs_ptr.add(p * 16) as *const u16;
            let q0 = std::ptr::read_unaligned(qp) as usize;
            let q1 = std::ptr::read_unaligned(qp.add(1)) as usize;
            let q2 = std::ptr::read_unaligned(qp.add(2)) as usize;
            let q3 = std::ptr::read_unaligned(qp.add(3)) as usize;
            let q4 = std::ptr::read_unaligned(qp.add(4)) as usize;
            let q5 = std::ptr::read_unaligned(qp.add(5)) as usize;
            let q6 = std::ptr::read_unaligned(qp.add(6)) as usize;
            let q7 = std::ptr::read_unaligned(qp.add(7)) as usize;

            let g_lo = _mm256_set_epi64x(
                *IQ2XS_GRID.get_unchecked(q3 & 511) as i64,
                *IQ2XS_GRID.get_unchecked(q2 & 511) as i64,
                *IQ2XS_GRID.get_unchecked(q1 & 511) as i64,
                *IQ2XS_GRID.get_unchecked(q0 & 511) as i64,
            );
            let g_hi = _mm256_set_epi64x(
                *IQ2XS_GRID.get_unchecked(q7 & 511) as i64,
                *IQ2XS_GRID.get_unchecked(q6 & 511) as i64,
                *IQ2XS_GRID.get_unchecked(q5 & 511) as i64,
                *IQ2XS_GRID.get_unchecked(q4 & 511) as i64,
            );
            let g64 = _mm512_inserti64x4(_mm512_castsi256_si512(g_lo), g_hi, 1);

            let s64 = u64::from_le_bytes([
                *KSIGNS_IQ2XS.get_unchecked(q0 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q1 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q2 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q3 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q4 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q5 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q6 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q7 >> 9),
            ]);
            let x64 = _mm512_loadu_epi8(xb.qs.as_ptr().add(p * 64));
            let x_signed = _mm512_mask_sub_epi8(x64, s64, zero512, x64);

            let p16 = _mm512_maddubs_epi16(g64, x_signed);
            let sa = *scales.add(ib_a);
            let sb = *scales.add(ib_b);
            let sc_lo = _mm256_set_m128i(
                _mm_set1_epi16(1 + 2 * (sa >> 4) as i16),
                _mm_set1_epi16(1 + 2 * (sa & 0x0F) as i16),
            );
            let sc_hi = _mm256_set_m128i(
                _mm_set1_epi16(1 + 2 * (sb >> 4) as i16),
                _mm_set1_epi16(1 + 2 * (sb & 0x0F) as i16),
            );
            let sc64 = _mm512_inserti64x4(_mm512_castsi256_si512(sc_lo), sc_hi, 1);
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p16, sc64));
        }
        acc_f = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(acc), acc_f);
    }
    _mm512_reduce_add_ps(acc_f)
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn avx2_vec_dot_iq3_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let shuf_signs = _mm256_set_epi8(
        3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let bit_mask = _mm256_set_epi8(
        -128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1,
        -128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1,
    );
    let ones_i8 = _mm256_set1_epi8(1);
    let mut acc_f = _mm256_setzero_ps();
    let nb = xq.len();
    let base_ptr = w_row.as_ptr();

    for b in 0..nb {
        let blk_ptr = base_ptr.add(b * 110);
        if b + 1 < nb {
            _mm_prefetch(blk_ptr.add(110) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk_ptr.add(174) as *const i8, _MM_HINT_T0);
        }
        let xb = xq.get_unchecked(b);
        let d = f16c_read_one(blk_ptr) * xb.d;
        let qs_all = blk_ptr.add(2);
        let qh_all = blk_ptr.add(66);
        let signs_all = blk_ptr.add(74);
        let scales = blk_ptr.add(106);

        let mut acc = _mm256_setzero_si256();
        for ib32 in 0..8 {
            let sc_byte = *scales.add(ib32 >> 1);
            let sc = if (ib32 & 1) == 0 {
                1 + 2 * (sc_byte & 0x0F) as i16
            } else {
                1 + 2 * (sc_byte >> 4) as i16
            };
            let qp = qs_all.add(ib32 * 8);
            let qhb = *qh_all.add(ib32) as usize;

            let g0 = *IQ3S_GRID.get_unchecked((*qp as usize) | ((qhb << 8) & 256));
            let g1 = *IQ3S_GRID.get_unchecked((*qp.add(1) as usize) | ((qhb << 7) & 256));
            let g2 = *IQ3S_GRID.get_unchecked((*qp.add(2) as usize) | ((qhb << 6) & 256));
            let g3 = *IQ3S_GRID.get_unchecked((*qp.add(3) as usize) | ((qhb << 5) & 256));
            let g4 = *IQ3S_GRID.get_unchecked((*qp.add(4) as usize) | ((qhb << 4) & 256));
            let g5 = *IQ3S_GRID.get_unchecked((*qp.add(5) as usize) | ((qhb << 3) & 256));
            let g6 = *IQ3S_GRID.get_unchecked((*qp.add(6) as usize) | ((qhb << 2) & 256));
            let g7 = *IQ3S_GRID.get_unchecked((*qp.add(7) as usize) | ((qhb << 1) & 256));
            let g_vec = _mm256_set_epi32(
                g7 as i32, g6 as i32, g5 as i32, g4 as i32,
                g3 as i32, g2 as i32, g1 as i32, g0 as i32,
            );

            let s32 = std::ptr::read_unaligned(signs_all.add(ib32 * 4) as *const i32);
            let s_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(s32), shuf_signs);
            let neg_mask = _mm256_cmpeq_epi8(_mm256_and_si256(s_bytes, bit_mask), bit_mask);
            let sign_mask = _mm256_or_si256(neg_mask, ones_i8);

            let x_vec = _mm256_loadu_si256(xb.qs.as_ptr().add(ib32 * 32) as *const __m256i);
            let x_signed = _mm256_sign_epi8(x_vec, sign_mask);
            let p16 = _mm256_maddubs_epi16(g_vec, x_signed);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, _mm256_set1_epi16(sc)));
        }
        acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc), acc_f);
    }
    hsum256_ps(acc_f)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "f16c"
)]
unsafe fn avx512_vec_dot_iq3_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let zero512 = _mm512_setzero_si512();
    let mut acc_f = _mm512_setzero_ps();
    let nb = xq.len();
    let base_ptr = w_row.as_ptr();

    for b in 0..nb {
        let blk_ptr = base_ptr.add(b * 110);
        if b + 1 < nb {
            _mm_prefetch(blk_ptr.add(110) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk_ptr.add(174) as *const i8, _MM_HINT_T0);
        }
        let xb = xq.get_unchecked(b);
        let d = f16c_read_one(blk_ptr) * xb.d;
        let qs_all = blk_ptr.add(2);
        let qh_all = blk_ptr.add(66);
        let signs_all = blk_ptr.add(74);
        let scales = blk_ptr.add(106);

        let mut acc = _mm512_setzero_si512();
        for p in 0..4 {
            let ib_a = p * 2;
            let ib_b = ib_a + 1;
            let qp_a = qs_all.add(ib_a * 8);
            let qp_b = qs_all.add(ib_b * 8);
            let qh_a = *qh_all.add(ib_a) as usize;
            let qh_b = *qh_all.add(ib_b) as usize;

            let g_lo = _mm256_set_epi32(
                *IQ3S_GRID.get_unchecked((*qp_a.add(7) as usize) | ((qh_a << 1) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_a.add(6) as usize) | ((qh_a << 2) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_a.add(5) as usize) | ((qh_a << 3) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_a.add(4) as usize) | ((qh_a << 4) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_a.add(3) as usize) | ((qh_a << 5) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_a.add(2) as usize) | ((qh_a << 6) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_a.add(1) as usize) | ((qh_a << 7) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_a as usize) | ((qh_a << 8) & 256)) as i32,
            );
            let g_hi = _mm256_set_epi32(
                *IQ3S_GRID.get_unchecked((*qp_b.add(7) as usize) | ((qh_b << 1) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_b.add(6) as usize) | ((qh_b << 2) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_b.add(5) as usize) | ((qh_b << 3) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_b.add(4) as usize) | ((qh_b << 4) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_b.add(3) as usize) | ((qh_b << 5) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_b.add(2) as usize) | ((qh_b << 6) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_b.add(1) as usize) | ((qh_b << 7) & 256)) as i32,
                *IQ3S_GRID.get_unchecked((*qp_b as usize) | ((qh_b << 8) & 256)) as i32,
            );
            let g64 = _mm512_inserti64x4(_mm512_castsi256_si512(g_lo), g_hi, 1);

            let s64 = std::ptr::read_unaligned(signs_all.add(p * 8) as *const u64);
            let x64 = _mm512_loadu_epi8(xb.qs.as_ptr().add(p * 64));
            let x_signed = _mm512_mask_sub_epi8(x64, s64, zero512, x64);

            let p16 = _mm512_maddubs_epi16(g64, x_signed);
            let sc_byte = *scales.add(p);
            let sc_lo = _mm256_set1_epi16(1 + 2 * (sc_byte & 0x0F) as i16);
            let sc_hi = _mm256_set1_epi16(1 + 2 * (sc_byte >> 4) as i16);
            let sc64 = _mm512_inserti64x4(_mm512_castsi256_si512(sc_lo), sc_hi, 1);
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p16, sc64));
        }
        acc_f = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(acc), acc_f);
    }
    _mm512_reduce_add_ps(acc_f)
}


// ============================================================================
// ARM64 NEON SIMD kernels (Apple Silicon macOS, Android ARM64, iOS)
// ============================================================================
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn neon_fp16_dot_f32_f16(q: &[f32], k_f16: &[u16]) -> f32 {
    use std::arch::aarch64::*;
    let n = q.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    let qp = q.as_ptr();
    let kp = k_f16.as_ptr();
    while i + 8 <= n {
        let mut kf0: float32x4_t;
        let mut kf1: float32x4_t;
        core::arch::asm!(
            "ldr q0, [{kp}]",
            "fcvtl {kf0:v}.4s, v0.4h",
            "fcvtl2 {kf1:v}.4s, v0.8h",
            kp = in(reg) kp.add(i),
            kf0 = out(vreg) kf0,
            kf1 = out(vreg) kf1,
            out("v0") _,
            options(pure, readonly, nostack),
        );
        acc0 = vfmaq_f32(acc0, vld1q_f32(qp.add(i)), kf0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(qp.add(i + 4)), kf1);
        i += 8;
    }
    let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        sum += *qp.add(i) * crate::quant::f16_to_f32(*kp.add(i));
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn neon_fp16_axpy_f32_f16(out: &mut [f32], v_f16: &[u16], scale: f32) {
    use std::arch::aarch64::*;
    let n = out.len();
    let vs = vdupq_n_f32(scale);
    let mut i = 0usize;
    let op = out.as_mut_ptr();
    let vp = v_f16.as_ptr();
    while i + 8 <= n {
        let mut vf0: float32x4_t;
        let mut vf1: float32x4_t;
        core::arch::asm!(
            "ldr q0, [{vp}]",
            "fcvtl {vf0:v}.4s, v0.4h",
            "fcvtl2 {vf1:v}.4s, v0.8h",
            vp = in(reg) vp.add(i),
            vf0 = out(vreg) vf0,
            vf1 = out(vreg) vf1,
            out("v0") _,
            options(pure, readonly, nostack),
        );
        vst1q_f32(op.add(i), vfmaq_f32(vld1q_f32(op.add(i)), vf0, vs));
        vst1q_f32(op.add(i + 4), vfmaq_f32(vld1q_f32(op.add(i + 4)), vf1, vs));
        i += 8;
    }
    while i < n {
        *op.add(i) += scale * crate::quant::f16_to_f32(*vp.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 8 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
        i += 8;
    }
    while i + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_axpy_f32(out: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::aarch64::*;
    let n = out.len();
    let vs = vdupq_n_f32(scale);
    let mut i = 0;
    let op = out.as_mut_ptr();
    let sp = src.as_ptr();
    while i + 4 <= n {
        let o = vld1q_f32(op.add(i));
        let s = vld1q_f32(sp.add(i));
        vst1q_f32(op.add(i), vfmaq_f32(o, s, vs));
        i += 4;
    }
    while i < n {
        *op.add(i) += scale * *sp.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_dot_i8x16(a: std::arch::aarch64::int8x16_t, b: std::arch::aarch64::int8x16_t) -> i32 {
    use std::arch::aarch64::*;
    let lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    let hi = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    let sum32 = vaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi));
    vaddvq_s32(sum32)
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_vec_dot_q8_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    use std::arch::aarch64::*;
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(34).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let wp = blk[2..34].as_ptr() as *const i8;
        let xp = xb.qs.as_ptr();
        let s0 = neon_dot_i8x16(vld1q_s8(wp), vld1q_s8(xp));
        let s1 = neon_dot_i8x16(vld1q_s8(wp.add(16)), vld1q_s8(xp.add(16)));
        sumf += d * (s0 + s1) as f32;
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_vec_dot_q4_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    use std::arch::aarch64::*;
    let mask = vdupq_n_u8(0x0F);
    let off = vdupq_n_s8(8);
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(18).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let raw = vld1q_u8(blk[2..18].as_ptr());
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), off);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), off);
        let xp = xb.qs.as_ptr();
        let s0 = neon_dot_i8x16(lo, vld1q_s8(xp));
        let s1 = neon_dot_i8x16(hi, vld1q_s8(xp.add(16)));
        sumf += d * (s0 + s1) as f32;
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_vec_dot_q5_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    use std::arch::aarch64::*;
    let mask = vdupq_n_u8(0x0F);
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(22).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let raw = vld1q_u8(blk[6..22].as_ptr());
        let mut h0 = [0i8; 16];
        let mut h1 = [0i8; 16];
        for j in 0..16 {
            h0[j] = if ((qh >> j) & 1) != 0 { 0 } else { -16 };
            h1[j] = if ((qh >> (j + 16)) & 1) != 0 { 0 } else { -16 };
        }
        let lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), vld1q_s8(h0.as_ptr()));
        let hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), vld1q_s8(h1.as_ptr()));
        let xp = xb.qs.as_ptr();
        let s0 = neon_dot_i8x16(lo, vld1q_s8(xp));
        let s1 = neon_dot_i8x16(hi, vld1q_s8(xp.add(16)));
        sumf += d * (s0 + s1) as f32;
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_vec_dot_q4_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let mask = vdupq_n_u8(0x0F);
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(144).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let dmin = read_f16_le(&blk[2..4]) * xb.d;
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut sum_pos = 0i32;
        let mut sum_min = 0i32;
        for c in 0..4 {
            let is = c * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            sum_min += (m1 as i32) * (xb.bsums[is * 2] as i32 + xb.bsums[is * 2 + 1] as i32)
                + (m2 as i32) * (xb.bsums[(is + 1) * 2] as i32 + xb.bsums[(is + 1) * 2 + 1] as i32);

            let qp = qs.as_ptr().add(c * 32);
            let xp = xb.qs.as_ptr().add(c * 64);

            let r0 = vld1q_u8(qp);
            let r1 = vld1q_u8(qp.add(16));
            let lo0 = vreinterpretq_s8_u8(vandq_u8(r0, mask));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(r1, mask));
            let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r0));
            let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r1));

            let s1 = neon_dot_i8x16(lo0, vld1q_s8(xp)) + neon_dot_i8x16(lo1, vld1q_s8(xp.add(16)));
            let s2 = neon_dot_i8x16(hi0, vld1q_s8(xp.add(32)))
                + neon_dot_i8x16(hi1, vld1q_s8(xp.add(48)));
            sum_pos += (sc1 as i32) * s1 + (sc2 as i32) * s2;
        }
        sumf += d * (sum_pos as f32) - dmin * (sum_min as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_vec_dot_q6_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let mask_lo = vdupq_n_u8(0x0F);
    let mask_2b = vdupq_n_u8(0x03);
    let off32 = vdupq_n_s8(32);
    let mut sumf = 0.0f32;

    for (blk, xb) in w_row.chunks_exact(210).zip(xq.iter()) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = read_f16_le(&blk[208..210]) * xb.d;

        let mut isum = 0i32;
        for h in 0..2 {
            let ql_p = ql.as_ptr().add(h * 64);
            let qh_p = qh.as_ptr().add(h * 32);
            let sc_h = &scales[h * 8..(h + 1) * 8];
            let x_p = xb.qs.as_ptr().add(h * 128);

            // Process two 16-element sub-blocks (is = 0, is = 1) per half
            for sub in 0..2usize {
                let off = sub * 16;
                let ql0 = vld1q_u8(ql_p.add(off));
                let ql1 = vld1q_u8(ql_p.add(32 + off));
                let qhv = vld1q_u8(qh_p.add(off));

                let q1 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql0, mask_lo),
                        vshlq_n_u8::<4>(vandq_u8(qhv, mask_2b)),
                    )),
                    off32,
                );
                let q2 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql1, mask_lo),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qhv), mask_2b)),
                    )),
                    off32,
                );
                let q3 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql0),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qhv), mask_2b)),
                    )),
                    off32,
                );
                let q4 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql1),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<6>(qhv), mask_2b)),
                    )),
                    off32,
                );

                isum += (sc_h[sub] as i8 as i32) * neon_dot_i8x16(q1, vld1q_s8(x_p.add(off)))
                    + (sc_h[sub + 2] as i8 as i32) * neon_dot_i8x16(q2, vld1q_s8(x_p.add(32 + off)))
                    + (sc_h[sub + 4] as i8 as i32) * neon_dot_i8x16(q3, vld1q_s8(x_p.add(64 + off)))
                    + (sc_h[sub + 6] as i8 as i32) * neon_dot_i8x16(q4, vld1q_s8(x_p.add(96 + off)));
            }
        }
        sumf += d * (isum as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_apply_signs_16(x: std::arch::aarch64::int8x16_t, s0: u8, s1: u8, bit_mask: std::arch::aarch64::uint8x16_t) -> std::arch::aarch64::int8x16_t {
    use std::arch::aarch64::*;
    let sb = vcombine_u8(vdup_n_u8(s0), vdup_n_u8(s1));
    let neg_mask = vtstq_u8(sb, bit_mask);
    vbslq_s8(neg_mask, vnegq_s8(x), x)
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_vec_dot_iq2_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let bits: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit_mask = vld1q_u8(bits.as_ptr());
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(82).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d * 0.125;
        let qs_all = blk.as_ptr().add(2);
        let signs_all = blk.as_ptr().add(34);
        let qh = blk.as_ptr().add(66);
        let scales = blk.as_ptr().add(74);
        let mut isum = 0i32;
        for ib32 in 0..8 {
            let sc_b = *scales.add(ib32);
            let sc0 = 1 + 2 * (sc_b & 0x0F) as i32;
            let sc1 = 1 + 2 * (sc_b >> 4) as i32;
            let qp = qs_all.add(ib32 * 4);
            let sp = signs_all.add(ib32 * 4);
            let qhb = *qh.add(ib32) as usize;
            let xp = xb.qs.as_ptr().add(ib32 * 32);

            let g01 = [
                *IQ2S_GRID.get_unchecked((*qp as usize) | ((qhb << 8) & 0x300)),
                *IQ2S_GRID.get_unchecked((*qp.add(1) as usize) | ((qhb << 6) & 0x300)),
            ];
            let g23 = [
                *IQ2S_GRID.get_unchecked((*qp.add(2) as usize) | ((qhb << 4) & 0x300)),
                *IQ2S_GRID.get_unchecked((*qp.add(3) as usize) | ((qhb << 2) & 0x300)),
            ];
            let gv0 = vreinterpretq_s8_u64(vld1q_u64(g01.as_ptr()));
            let gv1 = vreinterpretq_s8_u64(vld1q_u64(g23.as_ptr()));
            let x0 = neon_apply_signs_16(vld1q_s8(xp), *sp, *sp.add(1), bit_mask);
            let x1 = neon_apply_signs_16(vld1q_s8(xp.add(16)), *sp.add(2), *sp.add(3), bit_mask);
            isum += sc0 * neon_dot_i8x16(gv0, x0) + sc1 * neon_dot_i8x16(gv1, x1);
        }
        sumf += d * (isum as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_vec_dot_iq2_xs_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let bits: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit_mask = vld1q_u8(bits.as_ptr());
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(74).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d * 0.125;
        let qs_ptr = blk.as_ptr().add(2);
        let scales = blk.as_ptr().add(66);
        let mut isum = 0i32;
        for ib32 in 0..8 {
            let sc_b = *scales.add(ib32);
            let sc0 = 1 + 2 * (sc_b & 0x0F) as i32;
            let sc1 = 1 + 2 * (sc_b >> 4) as i32;
            let qp = qs_ptr.add(ib32 * 8) as *const u16;
            let q0 = std::ptr::read_unaligned(qp) as usize;
            let q1 = std::ptr::read_unaligned(qp.add(1)) as usize;
            let q2 = std::ptr::read_unaligned(qp.add(2)) as usize;
            let q3 = std::ptr::read_unaligned(qp.add(3)) as usize;
            let g01 = [*IQ2XS_GRID.get_unchecked(q0 & 511), *IQ2XS_GRID.get_unchecked(q1 & 511)];
            let g23 = [*IQ2XS_GRID.get_unchecked(q2 & 511), *IQ2XS_GRID.get_unchecked(q3 & 511)];
            let gv0 = vreinterpretq_s8_u64(vld1q_u64(g01.as_ptr()));
            let gv1 = vreinterpretq_s8_u64(vld1q_u64(g23.as_ptr()));
            let xp = xb.qs.as_ptr().add(ib32 * 32);
            let x0 = neon_apply_signs_16(
                vld1q_s8(xp),
                *KSIGNS_IQ2XS.get_unchecked(q0 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q1 >> 9),
                bit_mask,
            );
            let x1 = neon_apply_signs_16(
                vld1q_s8(xp.add(16)),
                *KSIGNS_IQ2XS.get_unchecked(q2 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q3 >> 9),
                bit_mask,
            );
            isum += sc0 * neon_dot_i8x16(gv0, x0) + sc1 * neon_dot_i8x16(gv1, x1);
        }
        sumf += d * (isum as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_vec_dot_iq3_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let bits: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit_mask = vld1q_u8(bits.as_ptr());
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(110).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let qs_all = blk.as_ptr().add(2);
        let qh_all = blk.as_ptr().add(66);
        let signs_all = blk.as_ptr().add(74);
        let scales = blk.as_ptr().add(106);
        let mut isum = 0i32;
        for ib32 in 0..8 {
            let sc_b = *scales.add(ib32 >> 1);
            let sc = if (ib32 & 1) == 0 {
                1 + 2 * (sc_b & 0x0F) as i32
            } else {
                1 + 2 * (sc_b >> 4) as i32
            };
            let qp = qs_all.add(ib32 * 8);
            let sp = signs_all.add(ib32 * 4);
            let qhb = *qh_all.add(ib32) as usize;
            let xp = xb.qs.as_ptr().add(ib32 * 32);

            let g03 = [
                *IQ3S_GRID.get_unchecked((*qp as usize) | ((qhb << 8) & 256)),
                *IQ3S_GRID.get_unchecked((*qp.add(1) as usize) | ((qhb << 7) & 256)),
                *IQ3S_GRID.get_unchecked((*qp.add(2) as usize) | ((qhb << 6) & 256)),
                *IQ3S_GRID.get_unchecked((*qp.add(3) as usize) | ((qhb << 5) & 256)),
            ];
            let g47 = [
                *IQ3S_GRID.get_unchecked((*qp.add(4) as usize) | ((qhb << 4) & 256)),
                *IQ3S_GRID.get_unchecked((*qp.add(5) as usize) | ((qhb << 3) & 256)),
                *IQ3S_GRID.get_unchecked((*qp.add(6) as usize) | ((qhb << 2) & 256)),
                *IQ3S_GRID.get_unchecked((*qp.add(7) as usize) | ((qhb << 1) & 256)),
            ];
            let gv0 = vreinterpretq_s8_u32(vld1q_u32(g03.as_ptr()));
            let gv1 = vreinterpretq_s8_u32(vld1q_u32(g47.as_ptr()));
            let x0 = neon_apply_signs_16(vld1q_s8(xp), *sp, *sp.add(1), bit_mask);
            let x1 = neon_apply_signs_16(vld1q_s8(xp.add(16)), *sp.add(2), *sp.add(3), bit_mask);
            isum += sc * (neon_dot_i8x16(gv0, x0) + neon_dot_i8x16(gv1, x1));
        }
        sumf += d * (isum as f32);
    }
    sumf
}

// ============================================================================
// ARM64 NEON + DotProd (`sdot`) kernels for modern Android flagships & Apple Silicon
// ============================================================================
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_q8_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    use std::arch::aarch64::*;
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(34).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let wp = blk[2..34].as_ptr() as *const i8;
        let xp = xb.qs.as_ptr();
        let acc = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wp), vld1q_s8(xp));
        let acc = vdotq_s32(acc, vld1q_s8(wp.add(16)), vld1q_s8(xp.add(16)));
        sumf += d * (vaddvq_s32(acc) as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_q4_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    use std::arch::aarch64::*;
    let mask = vdupq_n_u8(0x0F);
    let off = vdupq_n_s8(8);
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(18).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let raw = vld1q_u8(blk[2..18].as_ptr());
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), off);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), off);
        let xp = xb.qs.as_ptr();
        let acc = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(xp));
        let acc = vdotq_s32(acc, hi, vld1q_s8(xp.add(16)));
        sumf += d * (vaddvq_s32(acc) as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_q4_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let mask = vdupq_n_u8(0x0F);
    let mut acc_f = vdupq_n_f32(0.0);
    let mut sum_min_f = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(144).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let dmin = read_f16_le(&blk[2..4]) * xb.d;
        let (sc, mn) = unpack_q4k_scales_mins_branchless(&blk[4..16]);
        let qs = blk.as_ptr().add(16);

        let sum_min = (mn[0] as i32) * (xb.bsums[0] as i32 + xb.bsums[1] as i32)
            + (mn[1] as i32) * (xb.bsums[2] as i32 + xb.bsums[3] as i32)
            + (mn[2] as i32) * (xb.bsums[4] as i32 + xb.bsums[5] as i32)
            + (mn[3] as i32) * (xb.bsums[6] as i32 + xb.bsums[7] as i32)
            + (mn[4] as i32) * (xb.bsums[8] as i32 + xb.bsums[9] as i32)
            + (mn[5] as i32) * (xb.bsums[10] as i32 + xb.bsums[11] as i32)
            + (mn[6] as i32) * (xb.bsums[12] as i32 + xb.bsums[13] as i32)
            + (mn[7] as i32) * (xb.bsums[14] as i32 + xb.bsums[15] as i32);

        let mut acc_pos = vdupq_n_s32(0);
        for c in 0..4 {
            let is = c * 2;
            let qp = qs.add(c * 32);
            let xp = xb.qs.as_ptr().add(c * 64);

            let r0 = vld1q_u8(qp);
            let r1 = vld1q_u8(qp.add(16));
            let lo0 = vreinterpretq_s8_u8(vandq_u8(r0, mask));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(r1, mask));
            let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r0));
            let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r1));

            let p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(xp)), lo1, vld1q_s8(xp.add(16)));
            let p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(xp.add(32))), hi1, vld1q_s8(xp.add(48)));
            acc_pos = vmlaq_s32(acc_pos, p1, vdupq_n_s32(sc[is] as i32));
            acc_pos = vmlaq_s32(acc_pos, p2, vdupq_n_s32(sc[is + 1] as i32));
        }
        acc_f = vfmaq_f32(acc_f, vdupq_n_f32(d), vcvtq_f32_s32(acc_pos));
        sum_min_f += dmin * (sum_min as f32);
    }
    vaddvq_f32(acc_f) - sum_min_f
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_q6_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let mask_lo = vdupq_n_u8(0x0F);
    let mask_2b = vdupq_n_u8(0x03);
    let mut acc_f = vdupq_n_f32(0.0);
    let mut bias_f = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(210).zip(xq.iter()) {
        let ql = blk.as_ptr();
        let qh = blk.as_ptr().add(128);
        let scales = &blk[192..208];
        let d = read_f16_le(&blk[208..210]) * xb.d;

        let mut bsum_sc = 0i32;
        for g in 0..16 {
            bsum_sc += (scales[g] as i8 as i32) * (xb.bsums[g] as i32);
        }

        let mut acc = vdupq_n_s32(0);
        for h in 0..2 {
            let ql_p = ql.add(h * 64);
            let qh_p = qh.add(h * 32);
            let sc_h = &scales[h * 8..(h + 1) * 8];
            let x_p = xb.qs.as_ptr().add(h * 128);
            for sub in 0..2usize {
                let off = sub * 16;
                let ql0 = vld1q_u8(ql_p.add(off));
                let ql1 = vld1q_u8(ql_p.add(32 + off));
                let qhv = vld1q_u8(qh_p.add(off));

                // Unsigned [0..63] fits in positive i8 — exact with bsum_sc bias subtraction!
                let q1 = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql0, mask_lo),
                    vshlq_n_u8::<4>(vandq_u8(qhv, mask_2b)),
                ));
                let q2 = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql1, mask_lo),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qhv), mask_2b)),
                ));
                let q3 = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(ql0),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qhv), mask_2b)),
                ));
                let q4 = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(ql1),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<6>(qhv), mask_2b)),
                ));

                acc = vmlaq_s32(acc, vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(x_p.add(off))), vdupq_n_s32(sc_h[sub] as i8 as i32));
                acc = vmlaq_s32(acc, vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(x_p.add(32 + off))), vdupq_n_s32(sc_h[sub + 2] as i8 as i32));
                acc = vmlaq_s32(acc, vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(x_p.add(64 + off))), vdupq_n_s32(sc_h[sub + 4] as i8 as i32));
                acc = vmlaq_s32(acc, vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(x_p.add(96 + off))), vdupq_n_s32(sc_h[sub + 6] as i8 as i32));
            }
        }
        acc_f = vfmaq_f32(acc_f, vdupq_n_f32(d), vcvtq_f32_s32(acc));
        bias_f += d * ((32 * bsum_sc) as f32);
    }
    vaddvq_f32(acc_f) - bias_f
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq2_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let bits: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit_mask = vld1q_u8(bits.as_ptr());
    let mut acc_f = vdupq_n_f32(0.0);
    for (blk, xb) in w_row.chunks_exact(82).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d * 0.125;
        let qs_all = blk.as_ptr().add(2);
        let signs_all = blk.as_ptr().add(34);
        let qh = blk.as_ptr().add(66);
        let scales = blk.as_ptr().add(74);
        let mut acc = vdupq_n_s32(0);
        for ib32 in 0..8 {
            let sc_b = *scales.add(ib32);
            let sc0 = 1 + 2 * (sc_b & 0x0F) as i32;
            let sc1 = 1 + 2 * (sc_b >> 4) as i32;
            let qp = qs_all.add(ib32 * 4);
            let sp = signs_all.add(ib32 * 4);
            let qhb = *qh.add(ib32) as usize;
            let xp = xb.qs.as_ptr().add(ib32 * 32);

            let g0 = *IQ2S_GRID.get_unchecked((*qp as usize) | ((qhb << 8) & 0x300));
            let g1 = *IQ2S_GRID.get_unchecked((*qp.add(1) as usize) | ((qhb << 6) & 0x300));
            let g2 = *IQ2S_GRID.get_unchecked((*qp.add(2) as usize) | ((qhb << 4) & 0x300));
            let g3 = *IQ2S_GRID.get_unchecked((*qp.add(3) as usize) | ((qhb << 2) & 0x300));
            let gv0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(g0), vcreate_u64(g1)));
            let gv1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(g2), vcreate_u64(g3)));
            let x0 = neon_apply_signs_16(vld1q_s8(xp), *sp, *sp.add(1), bit_mask);
            let x1 = neon_apply_signs_16(vld1q_s8(xp.add(16)), *sp.add(2), *sp.add(3), bit_mask);
            acc = vmlaq_s32(acc, vdotq_s32(vdupq_n_s32(0), gv0, x0), vdupq_n_s32(sc0));
            acc = vmlaq_s32(acc, vdotq_s32(vdupq_n_s32(0), gv1, x1), vdupq_n_s32(sc1));
        }
        acc_f = vfmaq_f32(acc_f, vdupq_n_f32(d), vcvtq_f32_s32(acc));
    }
    vaddvq_f32(acc_f)
}



#[cfg(target_arch = "aarch64")]
static SIGN_MASK_LUT: [u64; 256] = {
    let mut lut = [0u64; 256];
    let mut s = 0usize;
    while s < 256 {
        let mut v = 0u64;
        let mut j = 0usize;
        while j < 8 {
            if (s & (1 << j)) != 0 {
                v |= 0xFFu64 << (j * 8);
            }
            j += 1;
        }
        lut[s] = v;
        s += 1;
    }
    lut
};

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn aarch64_prfm(ptr: *const u8) {
    std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
}

/// 2-row ARM64 `dotprod` `IQ2_S × Q8_K` kernel (zero-spill, zero GPR->NEON stalls, 4x fewer `mla.4s`):
/// - `vextq_u8::<4>` rotates block-loaded signs using ONLY 2 `tbl` constants (`t01`, `t23`) -> <= 22 NEON regs (0 spills!)
/// - Direct `vld1_u64` grid loads + `vqtbl1q_u8` + `vtstq_u8` (0 GPR->NEON `vdup_n_u8` stalls)
/// - `vpaddq_s32` packs 4 sub-block dots into 1 `vmlaq_s32` (4x fewer `mla.4s` ops on Cortex-A725)
/// - `prfm pldl1keep` 2-block prefetch
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq2_s_q8_k_pair(w_a: &[u8], w_b: &[u8], xq: &[BlockQ8K]) -> (f32, f32) {
    use std::arch::aarch64::*;
    let bits: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let tbl_01: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    let tbl_23: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let bit_mask = vld1q_u8(bits.as_ptr());
    let t01 = vld1q_u8(tbl_01.as_ptr());
    let t23 = vld1q_u8(tbl_23.as_ptr());
    let mask_0f = vdup_n_u8(0x0F);
    let ones_u8 = vdup_n_u8(1);
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ2S_GRID.as_ptr();

    let mut acc_fa = vdupq_n_f32(0.0);
    let mut acc_fb = vdupq_n_f32(0.0);
    let nb = xq.len();
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    for b in 0..nb {
        let ba = ptr_a.add(b * 82);
        let bb = ptr_b.add(b * 82);
        if b + 2 < nb {
            aarch64_prfm(ba.add(164));
            aarch64_prfm(ba.add(228));
            aarch64_prfm(bb.add(164));
            aarch64_prfm(bb.add(228));
        }
        let xb = xq.get_unchecked(b);
        let da = read_f16_le(std::slice::from_raw_parts(ba, 2)) * xb.d * 0.125;
        let db = read_f16_le(std::slice::from_raw_parts(bb, 2)) * xb.d * 0.125;

        let qsa = ba.add(2);
        let qha = ba.add(66);
        let qsb = bb.add(2);
        let qhb = bb.add(66);

        let sca_raw = vld1_u8(ba.add(74));
        let sca_z = vzip_u8(
            vadd_u8(vshl_n_u8::<1>(vand_u8(sca_raw, mask_0f)), ones_u8),
            vadd_u8(vshl_n_u8::<1>(vshr_n_u8::<4>(sca_raw)), ones_u8),
        );
        let sca_16_0 = vmovl_u8(sca_z.0);
        let sca_16_1 = vmovl_u8(sca_z.1);

        let scb_raw = vld1_u8(bb.add(74));
        let scb_z = vzip_u8(
            vadd_u8(vshl_n_u8::<1>(vand_u8(scb_raw, mask_0f)), ones_u8),
            vadd_u8(vshl_n_u8::<1>(vshr_n_u8::<4>(scb_raw)), ones_u8),
        );
        let scb_16_0 = vmovl_u8(scb_z.0);
        let scb_16_1 = vmovl_u8(scb_z.1);

        let mut acc_a = zero;
        let mut acc_b = zero;

        let mut sa_reg = vld1q_u8(ba.add(34));
        let mut sb_reg = vld1q_u8(bb.add(34));

        for p in 0..4usize {
            if p == 2 {
                sa_reg = vld1q_u8(ba.add(50));
                sb_reg = vld1q_u8(bb.add(50));
            }
            let ib0 = p * 2;
            let ib1 = ib0 + 1;

            // --- ib0 ---
            let xp0 = xb.qs.as_ptr().add(ib0 * 32);
            let xv0 = vld1q_s8(xp0);
            let xv1 = vld1q_s8(xp0.add(16));
            let xv0_neg = vnegq_s8(xv0);
            let xv1_neg = vnegq_s8(xv1);

            let qa = std::ptr::read_unaligned(qsa.add(ib0 * 4) as *const u32) as usize;
            let qha0 = *qha.add(ib0) as usize;
            let gva0 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add((qa & 0xFF) | ((qha0 << 8) & 0x300))),
                vld1_u64(grid_ptr.add(((qa >> 8) & 0xFF) | ((qha0 << 6) & 0x300))),
            ));
            let gva1 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add(((qa >> 16) & 0xFF) | ((qha0 << 4) & 0x300))),
                vld1_u64(grid_ptr.add(((qa >> 24) & 0xFF) | ((qha0 << 2) & 0x300))),
            ));
            let ma0 = vtstq_u8(vqtbl1q_u8(sa_reg, t01), bit_mask);
            let ma1 = vtstq_u8(vqtbl1q_u8(sa_reg, t23), bit_mask);
            sa_reg = vextq_u8::<4>(sa_reg, sa_reg);
            let pa01 = vpaddq_s32(
                vdotq_s32(zero, gva0, vbslq_s8(ma0, xv0_neg, xv0)),
                vdotq_s32(zero, gva1, vbslq_s8(ma1, xv1_neg, xv1)),
            );

            let qb = std::ptr::read_unaligned(qsb.add(ib0 * 4) as *const u32) as usize;
            let qhb0 = *qhb.add(ib0) as usize;
            let gvb0 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add((qb & 0xFF) | ((qhb0 << 8) & 0x300))),
                vld1_u64(grid_ptr.add(((qb >> 8) & 0xFF) | ((qhb0 << 6) & 0x300))),
            ));
            let gvb1 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add(((qb >> 16) & 0xFF) | ((qhb0 << 4) & 0x300))),
                vld1_u64(grid_ptr.add(((qb >> 24) & 0xFF) | ((qhb0 << 2) & 0x300))),
            ));
            let mb0 = vtstq_u8(vqtbl1q_u8(sb_reg, t01), bit_mask);
            let mb1 = vtstq_u8(vqtbl1q_u8(sb_reg, t23), bit_mask);
            sb_reg = vextq_u8::<4>(sb_reg, sb_reg);
            let pb01 = vpaddq_s32(
                vdotq_s32(zero, gvb0, vbslq_s8(mb0, xv0_neg, xv0)),
                vdotq_s32(zero, gvb1, vbslq_s8(mb1, xv1_neg, xv1)),
            );

            // --- ib1 ---
            let xp1 = xb.qs.as_ptr().add(ib1 * 32);
            let xv2 = vld1q_s8(xp1);
            let xv3 = vld1q_s8(xp1.add(16));
            let xv2_neg = vnegq_s8(xv2);
            let xv3_neg = vnegq_s8(xv3);

            let qa = std::ptr::read_unaligned(qsa.add(ib1 * 4) as *const u32) as usize;
            let qha1 = *qha.add(ib1) as usize;
            let gva2 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add((qa & 0xFF) | ((qha1 << 8) & 0x300))),
                vld1_u64(grid_ptr.add(((qa >> 8) & 0xFF) | ((qha1 << 6) & 0x300))),
            ));
            let gva3 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add(((qa >> 16) & 0xFF) | ((qha1 << 4) & 0x300))),
                vld1_u64(grid_ptr.add(((qa >> 24) & 0xFF) | ((qha1 << 2) & 0x300))),
            ));
            let ma2 = vtstq_u8(vqtbl1q_u8(sa_reg, t01), bit_mask);
            let ma3 = vtstq_u8(vqtbl1q_u8(sa_reg, t23), bit_mask);
            sa_reg = vextq_u8::<4>(sa_reg, sa_reg);
            let pa23 = vpaddq_s32(
                vdotq_s32(zero, gva2, vbslq_s8(ma2, xv2_neg, xv2)),
                vdotq_s32(zero, gva3, vbslq_s8(ma3, xv3_neg, xv3)),
            );

            let qb = std::ptr::read_unaligned(qsb.add(ib1 * 4) as *const u32) as usize;
            let qhb1 = *qhb.add(ib1) as usize;
            let gvb2 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add((qb & 0xFF) | ((qhb1 << 8) & 0x300))),
                vld1_u64(grid_ptr.add(((qb >> 8) & 0xFF) | ((qhb1 << 6) & 0x300))),
            ));
            let gvb3 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add(((qb >> 16) & 0xFF) | ((qhb1 << 4) & 0x300))),
                vld1_u64(grid_ptr.add(((qb >> 24) & 0xFF) | ((qhb1 << 2) & 0x300))),
            ));
            let mb2 = vtstq_u8(vqtbl1q_u8(sb_reg, t01), bit_mask);
            let mb3 = vtstq_u8(vqtbl1q_u8(sb_reg, t23), bit_mask);
            sb_reg = vextq_u8::<4>(sb_reg, sb_reg);
            let pb23 = vpaddq_s32(
                vdotq_s32(zero, gvb2, vbslq_s8(mb2, xv2_neg, xv2)),
                vdotq_s32(zero, gvb3, vbslq_s8(mb3, xv3_neg, xv3)),
            );

            let sca_v = match p {
                0 => vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sca_16_0))),
                1 => vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sca_16_0))),
                2 => vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sca_16_1))),
                _ => vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sca_16_1))),
            };
            let scb_v = match p {
                0 => vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scb_16_0))),
                1 => vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scb_16_0))),
                2 => vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scb_16_1))),
                _ => vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scb_16_1))),
            };
            acc_a = vmlaq_s32(acc_a, vpaddq_s32(pa01, pa23), sca_v);
            acc_b = vmlaq_s32(acc_b, vpaddq_s32(pb01, pb23), scb_v);
        }

        acc_fa = vfmaq_f32(acc_fa, vdupq_n_f32(da), vcvtq_f32_s32(acc_a));
        acc_fb = vfmaq_f32(acc_fb, vdupq_n_f32(db), vcvtq_f32_s32(acc_b));
    }
    (vaddvq_f32(acc_fa), vaddvq_f32(acc_fb))
}

/// 2-row ARM64 `dotprod` `IQ3_S × Q8_K` kernel (accelerates Muse Glimmer `ffn_dn` IQ3_S layers!):
/// Direct `vld1_u32` grid loads (0 stack spills) + `SIGN_MASK_LUT` + `vpaddq_s32` 4-way scale MLA.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq3_s_q8_k_pair(w_a: &[u8], w_b: &[u8], xq: &[BlockQ8K]) -> (f32, f32) {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ3S_GRID.as_ptr();
    let sign_ptr = SIGN_MASK_LUT.as_ptr();

    let mut acc_fa = vdupq_n_f32(0.0);
    let mut acc_fb = vdupq_n_f32(0.0);
    let nb = xq.len();
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    for b in 0..nb {
        let ba = ptr_a.add(b * 110);
        let bb = ptr_b.add(b * 110);
        if b + 2 < nb {
            aarch64_prfm(ba.add(220));
            aarch64_prfm(ba.add(284));
            aarch64_prfm(bb.add(220));
            aarch64_prfm(bb.add(284));
        }
        let xb = xq.get_unchecked(b);
        let da = read_f16_le(std::slice::from_raw_parts(ba, 2)) * xb.d;
        let db = read_f16_le(std::slice::from_raw_parts(bb, 2)) * xb.d;

        let qsa = ba.add(2);
        let qha = ba.add(66);
        let signsa = ba.add(74);
        let scalesa = ba.add(106);

        let qsb = bb.add(2);
        let qhb = bb.add(66);
        let signsb = bb.add(74);
        let scalesb = bb.add(106);

        let mut acc_a = zero;
        let mut acc_b = zero;

        for h in 0..2usize {
            let ib_base = h * 4;
            let mut da_arr = [zero; 4];
            let mut db_arr = [zero; 4];
            for k in 0..4usize {
                let ib32 = ib_base + k;
                let xp = xb.qs.as_ptr().add(ib32 * 32);
                let xv0 = vld1q_s8(xp);
                let xv1 = vld1q_s8(xp.add(16));
                let xv0_neg = vnegq_s8(xv0);
                let xv1_neg = vnegq_s8(xv1);

                // Row A
                let qa = std::ptr::read_unaligned(qsa.add(ib32 * 8) as *const u64) as usize;
                let sa = std::ptr::read_unaligned(signsa.add(ib32 * 4) as *const u32) as usize;
                let qh_a = *qha.add(ib32) as usize;
                let mut gva0 = vdupq_n_u32(0);
                gva0 = vld1q_lane_u32::<0>(grid_ptr.add((qa & 0xFF) | ((qh_a << 8) & 256)), gva0);
                gva0 = vld1q_lane_u32::<1>(grid_ptr.add(((qa >> 8) & 0xFF) | ((qh_a << 7) & 256)), gva0);
                gva0 = vld1q_lane_u32::<2>(grid_ptr.add(((qa >> 16) & 0xFF) | ((qh_a << 6) & 256)), gva0);
                gva0 = vld1q_lane_u32::<3>(grid_ptr.add(((qa >> 24) & 0xFF) | ((qh_a << 5) & 256)), gva0);
                let mut gva1 = vdupq_n_u32(0);
                gva1 = vld1q_lane_u32::<0>(grid_ptr.add(((qa >> 32) & 0xFF) | ((qh_a << 4) & 256)), gva1);
                gva1 = vld1q_lane_u32::<1>(grid_ptr.add(((qa >> 40) & 0xFF) | ((qh_a << 3) & 256)), gva1);
                gva1 = vld1q_lane_u32::<2>(grid_ptr.add(((qa >> 48) & 0xFF) | ((qh_a << 2) & 256)), gva1);
                gva1 = vld1q_lane_u32::<3>(grid_ptr.add(((qa >> 56) & 0xFF) | ((qh_a << 1) & 256)), gva1);
                let ma0 = vreinterpretq_u8_u64(vcombine_u64(
                    vld1_u64(sign_ptr.add(sa & 0xFF)),
                    vld1_u64(sign_ptr.add((sa >> 8) & 0xFF)),
                ));
                let ma1 = vreinterpretq_u8_u64(vcombine_u64(
                    vld1_u64(sign_ptr.add((sa >> 16) & 0xFF)),
                    vld1_u64(sign_ptr.add((sa >> 24) & 0xFF)),
                ));
                da_arr[k] = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u32(gva0), vbslq_s8(ma0, xv0_neg, xv0)),
                    vreinterpretq_s8_u32(gva1),
                    vbslq_s8(ma1, xv1_neg, xv1),
                );

                // Row B
                let qb = std::ptr::read_unaligned(qsb.add(ib32 * 8) as *const u64) as usize;
                let sb = std::ptr::read_unaligned(signsb.add(ib32 * 4) as *const u32) as usize;
                let qh_b = *qhb.add(ib32) as usize;
                let mut gvb0 = vdupq_n_u32(0);
                gvb0 = vld1q_lane_u32::<0>(grid_ptr.add((qb & 0xFF) | ((qh_b << 8) & 256)), gvb0);
                gvb0 = vld1q_lane_u32::<1>(grid_ptr.add(((qb >> 8) & 0xFF) | ((qh_b << 7) & 256)), gvb0);
                gvb0 = vld1q_lane_u32::<2>(grid_ptr.add(((qb >> 16) & 0xFF) | ((qh_b << 6) & 256)), gvb0);
                gvb0 = vld1q_lane_u32::<3>(grid_ptr.add(((qb >> 24) & 0xFF) | ((qh_b << 5) & 256)), gvb0);
                let mut gvb1 = vdupq_n_u32(0);
                gvb1 = vld1q_lane_u32::<0>(grid_ptr.add(((qb >> 32) & 0xFF) | ((qh_b << 4) & 256)), gvb1);
                gvb1 = vld1q_lane_u32::<1>(grid_ptr.add(((qb >> 40) & 0xFF) | ((qh_b << 3) & 256)), gvb1);
                gvb1 = vld1q_lane_u32::<2>(grid_ptr.add(((qb >> 48) & 0xFF) | ((qh_b << 2) & 256)), gvb1);
                gvb1 = vld1q_lane_u32::<3>(grid_ptr.add(((qb >> 56) & 0xFF) | ((qh_b << 1) & 256)), gvb1);
                let mb0 = vreinterpretq_u8_u64(vcombine_u64(
                    vld1_u64(sign_ptr.add(sb & 0xFF)),
                    vld1_u64(sign_ptr.add((sb >> 8) & 0xFF)),
                ));
                let mb1 = vreinterpretq_u8_u64(vcombine_u64(
                    vld1_u64(sign_ptr.add((sb >> 16) & 0xFF)),
                    vld1_u64(sign_ptr.add((sb >> 24) & 0xFF)),
                ));
                db_arr[k] = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u32(gvb0), vbslq_s8(mb0, xv0_neg, xv0)),
                    vreinterpretq_s8_u32(gvb1),
                    vbslq_s8(mb1, xv1_neg, xv1),
                );
            }
            let sa0 = *scalesa.add(h * 2);
            let sa1 = *scalesa.add(h * 2 + 1);
            let sca_v = vld1q_s32([
                1 + 2 * (sa0 & 0x0F) as i32,
                1 + 2 * (sa0 >> 4) as i32,
                1 + 2 * (sa1 & 0x0F) as i32,
                1 + 2 * (sa1 >> 4) as i32,
            ].as_ptr());
            let sb0 = *scalesb.add(h * 2);
            let sb1 = *scalesb.add(h * 2 + 1);
            let scb_v = vld1q_s32([
                1 + 2 * (sb0 & 0x0F) as i32,
                1 + 2 * (sb0 >> 4) as i32,
                1 + 2 * (sb1 & 0x0F) as i32,
                1 + 2 * (sb1 >> 4) as i32,
            ].as_ptr());

            let suma = vpaddq_s32(vpaddq_s32(da_arr[0], da_arr[1]), vpaddq_s32(da_arr[2], da_arr[3]));
            let sumb = vpaddq_s32(vpaddq_s32(db_arr[0], db_arr[1]), vpaddq_s32(db_arr[2], db_arr[3]));
            acc_a = vmlaq_s32(acc_a, suma, sca_v);
            acc_b = vmlaq_s32(acc_b, sumb, scb_v);
        }
        acc_fa = vfmaq_f32(acc_fa, vdupq_n_f32(da), vcvtq_f32_s32(acc_a));
        acc_fb = vfmaq_f32(acc_fb, vdupq_n_f32(db), vcvtq_f32_s32(acc_b));
    }
    (vaddvq_f32(acc_fa), vaddvq_f32(acc_fb))
}

/// 2-row ARM64 `dotprod` `Q4_K × Q8_K` kernel (accelerates Muse Glimmer lm_head + Qwen3 on ARM64!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_q4_k_q8_k_pair(w_a: &[u8], w_b: &[u8], xq: &[BlockQ8K]) -> (f32, f32) {
    use std::arch::aarch64::*;
    let mask = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut acc_fa = vdupq_n_f32(0.0);
    let mut acc_fb = vdupq_n_f32(0.0);
    let mut sum_min_fa = 0.0f32;
    let mut sum_min_fb = 0.0f32;
    let nb = xq.len();
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    for b in 0..nb {
        let ba = ptr_a.add(b * 144);
        let bb = ptr_b.add(b * 144);
        if b + 2 < nb {
            aarch64_prfm(ba.add(288));
            aarch64_prfm(ba.add(352));
            aarch64_prfm(bb.add(288));
            aarch64_prfm(bb.add(352));
        }
        let xb = xq.get_unchecked(b);
        let da = read_f16_le(std::slice::from_raw_parts(ba, 2)) * xb.d;
        let dmina = read_f16_le(std::slice::from_raw_parts(ba.add(2), 2)) * xb.d;
        let db = read_f16_le(std::slice::from_raw_parts(bb, 2)) * xb.d;
        let dminb = read_f16_le(std::slice::from_raw_parts(bb.add(2), 2)) * xb.d;

        let (sca, mna) = unpack_q4k_scales_mins_branchless(std::slice::from_raw_parts(ba.add(4), 12));
        let (scb, mnb) = unpack_q4k_scales_mins_branchless(std::slice::from_raw_parts(bb.add(4), 12));

        let b0 = xb.bsums[0] as i32 + xb.bsums[1] as i32;
        let b1 = xb.bsums[2] as i32 + xb.bsums[3] as i32;
        let b2 = xb.bsums[4] as i32 + xb.bsums[5] as i32;
        let b3 = xb.bsums[6] as i32 + xb.bsums[7] as i32;
        let b4 = xb.bsums[8] as i32 + xb.bsums[9] as i32;
        let b5 = xb.bsums[10] as i32 + xb.bsums[11] as i32;
        let b6 = xb.bsums[12] as i32 + xb.bsums[13] as i32;
        let b7 = xb.bsums[14] as i32 + xb.bsums[15] as i32;

        let sum_mina = (mna[0] as i32) * b0 + (mna[1] as i32) * b1 + (mna[2] as i32) * b2 + (mna[3] as i32) * b3
            + (mna[4] as i32) * b4 + (mna[5] as i32) * b5 + (mna[6] as i32) * b6 + (mna[7] as i32) * b7;
        let sum_minb = (mnb[0] as i32) * b0 + (mnb[1] as i32) * b1 + (mnb[2] as i32) * b2 + (mnb[3] as i32) * b3
            + (mnb[4] as i32) * b4 + (mnb[5] as i32) * b5 + (mnb[6] as i32) * b6 + (mnb[7] as i32) * b7;

        let qsa = ba.add(16);
        let qsb = bb.add(16);
        let mut acc_a0 = zero;
        let mut acc_a1 = zero;
        let mut acc_b0 = zero;
        let mut acc_b1 = zero;
        for c in 0..4 {
            let is = c * 2;
            let xp = xb.qs.as_ptr().add(c * 64);
            let x0 = vld1q_s8(xp);
            let x1 = vld1q_s8(xp.add(16));
            let x2 = vld1q_s8(xp.add(32));
            let x3 = vld1q_s8(xp.add(48));

            let ra0 = vld1q_u8(qsa.add(c * 32));
            let ra1 = vld1q_u8(qsa.add(c * 32 + 16));
            let pa1 = vdotq_s32(vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(ra0, mask)), x0), vreinterpretq_s8_u8(vandq_u8(ra1, mask)), x1);
            let pa2 = vdotq_s32(vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8::<4>(ra0)), x2), vreinterpretq_s8_u8(vshrq_n_u8::<4>(ra1)), x3);
            acc_a0 = vmlaq_s32(acc_a0, pa1, vdupq_n_s32(sca[is] as i32));
            acc_a1 = vmlaq_s32(acc_a1, pa2, vdupq_n_s32(sca[is + 1] as i32));

            let rb0 = vld1q_u8(qsb.add(c * 32));
            let rb1 = vld1q_u8(qsb.add(c * 32 + 16));
            let pb1 = vdotq_s32(vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(rb0, mask)), x0), vreinterpretq_s8_u8(vandq_u8(rb1, mask)), x1);
            let pb2 = vdotq_s32(vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8::<4>(rb0)), x2), vreinterpretq_s8_u8(vshrq_n_u8::<4>(rb1)), x3);
            acc_b0 = vmlaq_s32(acc_b0, pb1, vdupq_n_s32(scb[is] as i32));
            acc_b1 = vmlaq_s32(acc_b1, pb2, vdupq_n_s32(scb[is + 1] as i32));
        }
        acc_fa = vfmaq_f32(acc_fa, vdupq_n_f32(da), vcvtq_f32_s32(vaddq_s32(acc_a0, acc_a1)));
        acc_fb = vfmaq_f32(acc_fb, vdupq_n_f32(db), vcvtq_f32_s32(vaddq_s32(acc_b0, acc_b1)));
        sum_min_fa += dmina * (sum_mina as f32);
        sum_min_fb += dminb * (sum_minb as f32);
    }
    (vaddvq_f32(acc_fa) - sum_min_fa, vaddvq_f32(acc_fb) - sum_min_fb)
}

/// 2-row ARM64 `dotprod` `Q4_0 × Q8_0` kernel (accelerates LFM3-1.7B QAD + DFlash2 on Tensor G5!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_q4_0_q8_0_pair(w_a: &[u8], w_b: &[u8], xq: &[BlockQ8_0]) -> (f32, f32) {
    use std::arch::aarch64::*;
    let mask = vdupq_n_u8(0x0F);
    let off = vdupq_n_s8(8);
    let zero = vdupq_n_s32(0);
    let mut acc_fa = vdupq_n_f32(0.0);
    let mut acc_fb = vdupq_n_f32(0.0);
    let nb = xq.len();
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    for b in 0..nb {
        let ba = ptr_a.add(b * 18);
        let bb = ptr_b.add(b * 18);
        if b + 4 < nb {
            aarch64_prfm(ba.add(72));
            aarch64_prfm(bb.add(72));
        }
        let xb = xq.get_unchecked(b);
        let da = read_f16_le(std::slice::from_raw_parts(ba, 2)) * xb.d;
        let db = read_f16_le(std::slice::from_raw_parts(bb, 2)) * xb.d;
        let xp = xb.qs.as_ptr();
        let x0 = vld1q_s8(xp);
        let x1 = vld1q_s8(xp.add(16));

        let ra = vld1q_u8(ba.add(2));
        let la = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(ra, mask)), off);
        let ha = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(ra)), off);
        let pa = vdotq_s32(vdotq_s32(zero, la, x0), ha, x1);
        acc_fa = vfmaq_f32(acc_fa, vdupq_n_f32(da), vcvtq_f32_s32(pa));

        let rb = vld1q_u8(bb.add(2));
        let lb = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(rb, mask)), off);
        let hb = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(rb)), off);
        let pb = vdotq_s32(vdotq_s32(zero, lb, x0), hb, x1);
        acc_fb = vfmaq_f32(acc_fb, vdupq_n_f32(db), vcvtq_f32_s32(pb));
    }
    (vaddvq_f32(acc_fa), vaddvq_f32(acc_fb))
}

/// 2-row ARM64 `dotprod` `Q6_K × Q8_K` kernel (accelerates LFM3 tied lm_head + MiniCPM5 + Qwen3 on ARM64!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_q6_k_q8_k_pair(w_a: &[u8], w_b: &[u8], xq: &[BlockQ8K]) -> (f32, f32) {
    use std::arch::aarch64::*;
    let mask_lo = vdupq_n_u8(0x0F);
    let mask_2b = vdupq_n_u8(0x03);
    let zero = vdupq_n_s32(0);
    let mut acc_fa = vdupq_n_f32(0.0);
    let mut acc_fb = vdupq_n_f32(0.0);
    let mut bias_fa = 0.0f32;
    let mut bias_fb = 0.0f32;
    let nb = xq.len();
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    for b in 0..nb {
        let ba = ptr_a.add(b * 210);
        let bb = ptr_b.add(b * 210);
        if b + 2 < nb {
            aarch64_prfm(ba.add(420));
            aarch64_prfm(ba.add(484));
            aarch64_prfm(ba.add(548));
            aarch64_prfm(bb.add(420));
            aarch64_prfm(bb.add(484));
            aarch64_prfm(bb.add(548));
        }
        let xb = xq.get_unchecked(b);
        let sc_a = std::slice::from_raw_parts(ba.add(192), 16);
        let sc_b = std::slice::from_raw_parts(bb.add(192), 16);
        let da = read_f16_le(std::slice::from_raw_parts(ba.add(208), 2)) * xb.d;
        let db = read_f16_le(std::slice::from_raw_parts(bb.add(208), 2)) * xb.d;

        let mut bsum_sca = 0i32;
        let mut bsum_scb = 0i32;
        for g in 0..16 {
            let bs = xb.bsums[g] as i32;
            bsum_sca += (sc_a[g] as i8 as i32) * bs;
            bsum_scb += (sc_b[g] as i8 as i32) * bs;
        }

        let qla = ba;
        let qha = ba.add(128);
        let qlb = bb;
        let qhb = bb.add(128);
        let mut acc_a = zero;
        let mut acc_b = zero;

        for h in 0..2 {
            let qla_p = qla.add(h * 64);
            let qha_p = qha.add(h * 32);
            let qlb_p = qlb.add(h * 64);
            let qhb_p = qhb.add(h * 32);
            let sca_h = &sc_a[h * 8..(h + 1) * 8];
            let scb_h = &sc_b[h * 8..(h + 1) * 8];
            let x_p = xb.qs.as_ptr().add(h * 128);
            for sub in 0..2usize {
                let off = sub * 16;
                let x0 = vld1q_s8(x_p.add(off));
                let x1 = vld1q_s8(x_p.add(32 + off));
                let x2 = vld1q_s8(x_p.add(64 + off));
                let x3 = vld1q_s8(x_p.add(96 + off));

                let ql0a = vld1q_u8(qla_p.add(off));
                let ql1a = vld1q_u8(qla_p.add(32 + off));
                let qhva = vld1q_u8(qha_p.add(off));
                let q1a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0a, mask_lo), vshlq_n_u8::<4>(vandq_u8(qhva, mask_2b))));
                let q2a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1a, mask_lo), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qhva), mask_2b))));
                let q3a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0a), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qhva), mask_2b))));
                let q4a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1a), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<6>(qhva), mask_2b))));
                acc_a = vmlaq_s32(acc_a, vdotq_s32(zero, q1a, x0), vdupq_n_s32(sca_h[sub] as i8 as i32));
                acc_a = vmlaq_s32(acc_a, vdotq_s32(zero, q2a, x1), vdupq_n_s32(sca_h[sub + 2] as i8 as i32));
                acc_a = vmlaq_s32(acc_a, vdotq_s32(zero, q3a, x2), vdupq_n_s32(sca_h[sub + 4] as i8 as i32));
                acc_a = vmlaq_s32(acc_a, vdotq_s32(zero, q4a, x3), vdupq_n_s32(sca_h[sub + 6] as i8 as i32));

                let ql0b = vld1q_u8(qlb_p.add(off));
                let ql1b = vld1q_u8(qlb_p.add(32 + off));
                let qhvb = vld1q_u8(qhb_p.add(off));
                let q1b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0b, mask_lo), vshlq_n_u8::<4>(vandq_u8(qhvb, mask_2b))));
                let q2b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1b, mask_lo), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qhvb), mask_2b))));
                let q3b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0b), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qhvb), mask_2b))));
                let q4b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1b), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<6>(qhvb), mask_2b))));
                acc_b = vmlaq_s32(acc_b, vdotq_s32(zero, q1b, x0), vdupq_n_s32(scb_h[sub] as i8 as i32));
                acc_b = vmlaq_s32(acc_b, vdotq_s32(zero, q2b, x1), vdupq_n_s32(scb_h[sub + 2] as i8 as i32));
                acc_b = vmlaq_s32(acc_b, vdotq_s32(zero, q3b, x2), vdupq_n_s32(scb_h[sub + 4] as i8 as i32));
                acc_b = vmlaq_s32(acc_b, vdotq_s32(zero, q4b, x3), vdupq_n_s32(scb_h[sub + 6] as i8 as i32));
            }
        }
        acc_fa = vfmaq_f32(acc_fa, vdupq_n_f32(da), vcvtq_f32_s32(acc_a));
        acc_fb = vfmaq_f32(acc_fb, vdupq_n_f32(db), vcvtq_f32_s32(acc_b));
        bias_fa += da * ((32 * bsum_sca) as f32);
        bias_fb += db * ((32 * bsum_scb) as f32);
    }
    (vaddvq_f32(acc_fa) - bias_fa, vaddvq_f32(acc_fb) - bias_fb)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_iq2_s_tile<const K: usize>(
    w_row: &[u8],
    xq: &[Vec<BlockQ8K>],
    tile_off: usize,
    dst: &mut [f32],
) {
    use std::arch::aarch64::*;
    let nb = xq[0].len();
    let bits: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let tbl_01: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    let tbl_23: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let bit_mask = vld1q_u8(bits.as_ptr());
    let t01 = vld1q_u8(tbl_01.as_ptr());
    let t23 = vld1q_u8(tbl_23.as_ptr());
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ2S_GRID.as_ptr();
    let base_ptr = w_row.as_ptr();

    let mut x_ptrs = [std::ptr::null::<BlockQ8K>(); K];
    for t in 0..K {
        x_ptrs[t] = xq.get_unchecked(tile_off + t).as_ptr();
    }
    let mut acc_f = [0.0f32; K];

    for b in 0..nb {
        let blk = base_ptr.add(b * 82);
        if b + 2 < nb {
            aarch64_prfm(blk.add(164));
            aarch64_prfm(blk.add(228));
        }
        let d_w = read_f16_le(std::slice::from_raw_parts(blk, 2)) * 0.125;
        let qs_all = blk.add(2);
        let qh = blk.add(66);
        let scales = blk.add(74);

        let mut acc_i = [zero; K];
        let mut s_reg = vld1q_u8(blk.add(34));

        for ib32 in 0..8usize {
            if ib32 == 4 {
                s_reg = vld1q_u8(blk.add(50));
            }
            let sc_b = *scales.add(ib32);
            let sc0 = 1 + 2 * (sc_b & 0x0F) as i32;
            let sc1 = 1 + 2 * (sc_b >> 4) as i32;
            let vsc01 = vcombine_s32(vdup_n_s32(sc0), vdup_n_s32(sc1));

            let q = std::ptr::read_unaligned(qs_all.add(ib32 * 4) as *const u32) as usize;
            let qhb = *qh.add(ib32) as usize;
            let gv0 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add((q & 0xFF) | ((qhb << 8) & 0x300))),
                vld1_u64(grid_ptr.add(((q >> 8) & 0xFF) | ((qhb << 6) & 0x300))),
            ));
            let gv1 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add(((q >> 16) & 0xFF) | ((qhb << 4) & 0x300))),
                vld1_u64(grid_ptr.add(((q >> 24) & 0xFF) | ((qhb << 2) & 0x300))),
            ));
            let m0 = vtstq_u8(vqtbl1q_u8(s_reg, t01), bit_mask);
            let m1 = vtstq_u8(vqtbl1q_u8(s_reg, t23), bit_mask);
            s_reg = vextq_u8::<4>(s_reg, s_reg);

            let g0_signed = vbslq_s8(m0, vnegq_s8(gv0), gv0);
            let g1_signed = vbslq_s8(m1, vnegq_s8(gv1), gv1);

            let x_off = ib32 * 32;
            for t in 0..K {
                let xp = (*x_ptrs[t].add(b)).qs.as_ptr().add(x_off);
                let p0 = vdotq_s32(zero, g0_signed, vld1q_s8(xp));
                let p1 = vdotq_s32(zero, g1_signed, vld1q_s8(xp.add(16)));
                acc_i[t] = vmlaq_s32(acc_i[t], vpaddq_s32(p0, p1), vsc01);
            }
        }
        for t in 0..K {
            let d = d_w * (*x_ptrs[t].add(b)).d;
            acc_f[t] += d * (vaddvq_s32(acc_i[t]) as f32);
        }
    }
    for t in 0..K {
        dst[tile_off + t] = acc_f[t];
    }
}

/// Zero-spill const-tiled fused batched kernel for `IQ2_S` on ARM64 `dotprod`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_iq2_s_row(w_row: &[u8], xq: &[Vec<BlockQ8K>], dst: &mut [f32]) {
    let batch = xq.len();
    let mut off = 0usize;
    while off + 8 <= batch {
        neon_dotprod_matmat_iq2_s_tile::<8>(w_row, xq, off, dst);
        off += 8;
    }
    if off + 4 <= batch {
        neon_dotprod_matmat_iq2_s_tile::<4>(w_row, xq, off, dst);
        off += 4;
    }
    if off + 2 <= batch {
        neon_dotprod_matmat_iq2_s_tile::<2>(w_row, xq, off, dst);
        off += 2;
    }
    if off < batch {
        dst[off] = neon_dotprod_vec_dot_iq2_s_q8_k(w_row, &xq[off]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_iq3_s_tile<const K: usize>(
    w_row: &[u8],
    xq: &[Vec<BlockQ8K>],
    tile_off: usize,
    dst: &mut [f32],
) {
    use std::arch::aarch64::*;
    let nb = xq[0].len();
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ3S_GRID.as_ptr();
    let sign_ptr = SIGN_MASK_LUT.as_ptr();
    let base_ptr = w_row.as_ptr();

    let mut x_ptrs = [std::ptr::null::<BlockQ8K>(); K];
    for t in 0..K {
        x_ptrs[t] = xq.get_unchecked(tile_off + t).as_ptr();
    }
    let mut acc_f = [0.0f32; K];

    for b in 0..nb {
        let blk = base_ptr.add(b * 110);
        if b + 2 < nb {
            aarch64_prfm(blk.add(220));
            aarch64_prfm(blk.add(284));
        }
        let d_w = read_f16_le(std::slice::from_raw_parts(blk, 2));
        let qs_all = blk.add(2);
        let qh_all = blk.add(66);
        let signs_all = blk.add(74);
        let scales = blk.add(106);

        let mut acc_i = [zero; K];
        for ib32 in 0..8usize {
            let sc_b = *scales.add(ib32 >> 1);
            let sc = if (ib32 & 1) == 0 {
                1 + 2 * (sc_b & 0x0F) as i32
            } else {
                1 + 2 * (sc_b >> 4) as i32
            };
            let vsc = vdupq_n_s32(sc);

            let q = std::ptr::read_unaligned(qs_all.add(ib32 * 8) as *const u64) as usize;
            let s = std::ptr::read_unaligned(signs_all.add(ib32 * 4) as *const u32) as usize;
            let qh = *qh_all.add(ib32) as usize;

            let mut gv0 = vdupq_n_u32(0);
            gv0 = vld1q_lane_u32::<0>(grid_ptr.add((q & 0xFF) | ((qh << 8) & 256)), gv0);
            gv0 = vld1q_lane_u32::<1>(grid_ptr.add(((q >> 8) & 0xFF) | ((qh << 7) & 256)), gv0);
            gv0 = vld1q_lane_u32::<2>(grid_ptr.add(((q >> 16) & 0xFF) | ((qh << 6) & 256)), gv0);
            gv0 = vld1q_lane_u32::<3>(grid_ptr.add(((q >> 24) & 0xFF) | ((qh << 5) & 256)), gv0);
            let mut gv1 = vdupq_n_u32(0);
            gv1 = vld1q_lane_u32::<0>(grid_ptr.add(((q >> 32) & 0xFF) | ((qh << 4) & 256)), gv1);
            gv1 = vld1q_lane_u32::<1>(grid_ptr.add(((q >> 40) & 0xFF) | ((qh << 3) & 256)), gv1);
            gv1 = vld1q_lane_u32::<2>(grid_ptr.add(((q >> 48) & 0xFF) | ((qh << 2) & 256)), gv1);
            gv1 = vld1q_lane_u32::<3>(grid_ptr.add(((q >> 56) & 0xFF) | ((qh << 1) & 256)), gv1);

            let m0 = vreinterpretq_u8_u64(vcombine_u64(
                vld1_u64(sign_ptr.add(s & 0xFF)),
                vld1_u64(sign_ptr.add((s >> 8) & 0xFF)),
            ));
            let m1 = vreinterpretq_u8_u64(vcombine_u64(
                vld1_u64(sign_ptr.add((s >> 16) & 0xFF)),
                vld1_u64(sign_ptr.add((s >> 24) & 0xFF)),
            ));
            let g0_s = vbslq_s8(m0, vnegq_s8(vreinterpretq_s8_u32(gv0)), vreinterpretq_s8_u32(gv0));
            let g1_s = vbslq_s8(m1, vnegq_s8(vreinterpretq_s8_u32(gv1)), vreinterpretq_s8_u32(gv1));

            let x_off = ib32 * 32;
            for t in 0..K {
                let xp = (*x_ptrs[t].add(b)).qs.as_ptr().add(x_off);
                let p = vdotq_s32(
                    vdotq_s32(zero, g0_s, vld1q_s8(xp)),
                    g1_s,
                    vld1q_s8(xp.add(16)),
                );
                acc_i[t] = vmlaq_s32(acc_i[t], p, vsc);
            }
        }
        for t in 0..K {
            let d = d_w * (*x_ptrs[t].add(b)).d;
            acc_f[t] += d * (vaddvq_s32(acc_i[t]) as f32);
        }
    }
    for t in 0..K {
        dst[tile_off + t] = acc_f[t];
    }
}

/// Zero-spill const-tiled fused batched kernel for `IQ3_S` on ARM64 `dotprod`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_iq3_s_row(w_row: &[u8], xq: &[Vec<BlockQ8K>], dst: &mut [f32]) {
    let batch = xq.len();
    let mut off = 0usize;
    while off + 8 <= batch {
        neon_dotprod_matmat_iq3_s_tile::<8>(w_row, xq, off, dst);
        off += 8;
    }
    if off + 4 <= batch {
        neon_dotprod_matmat_iq3_s_tile::<4>(w_row, xq, off, dst);
        off += 4;
    }
    if off + 2 <= batch {
        neon_dotprod_matmat_iq3_s_tile::<2>(w_row, xq, off, dst);
        off += 2;
    }
    if off < batch {
        dst[off] = neon_dotprod_vec_dot_iq3_s_q8_k(w_row, &xq[off]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_q4_k_tile<const K: usize>(
    w_row: &[u8],
    xq: &[Vec<BlockQ8K>],
    tile_off: usize,
    dst: &mut [f32],
) {
    use std::arch::aarch64::*;
    let nb = xq[0].len();
    let mask = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let base_ptr = w_row.as_ptr();

    let mut x_ptrs = [std::ptr::null::<BlockQ8K>(); K];
    for t in 0..K {
        x_ptrs[t] = xq.get_unchecked(tile_off + t).as_ptr();
    }
    let mut acc_f = [0.0f32; K];

    for b in 0..nb {
        let blk = base_ptr.add(b * 144);
        if b + 2 < nb {
            aarch64_prfm(blk.add(288));
            aarch64_prfm(blk.add(352));
        }
        let d_w = read_f16_le(std::slice::from_raw_parts(blk, 2));
        let dmin_w = read_f16_le(std::slice::from_raw_parts(blk.add(2), 2));
        let (sc, mn) = unpack_q4k_scales_mins_branchless(std::slice::from_raw_parts(blk.add(4), 12));
        let qs = blk.add(16);

        let mut acc_i = [zero; K];
        for c in 0..4usize {
            let is = c * 2;
            let r0 = vld1q_u8(qs.add(c * 32));
            let r1 = vld1q_u8(qs.add(c * 32 + 16));
            let lo0 = vreinterpretq_s8_u8(vandq_u8(r0, mask));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(r1, mask));
            let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r0));
            let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(r1));
            let vsc = vcombine_s32(vdup_n_s32(sc[is] as i32), vdup_n_s32(sc[is + 1] as i32));

            let x_off = c * 64;
            for t in 0..K {
                let xp = (*x_ptrs[t].add(b)).qs.as_ptr().add(x_off);
                let p_lo = vdotq_s32(vdotq_s32(zero, lo0, vld1q_s8(xp)), lo1, vld1q_s8(xp.add(16)));
                let p_hi = vdotq_s32(vdotq_s32(zero, hi0, vld1q_s8(xp.add(32))), hi1, vld1q_s8(xp.add(48)));
                acc_i[t] = vmlaq_s32(acc_i[t], vpaddq_s32(p_lo, p_hi), vsc);
            }
        }
        for t in 0..K {
            let xb = &*x_ptrs[t].add(b);
            let sum_min = (mn[0] as i32) * (xb.bsums[0] as i32 + xb.bsums[1] as i32)
                + (mn[1] as i32) * (xb.bsums[2] as i32 + xb.bsums[3] as i32)
                + (mn[2] as i32) * (xb.bsums[4] as i32 + xb.bsums[5] as i32)
                + (mn[3] as i32) * (xb.bsums[6] as i32 + xb.bsums[7] as i32)
                + (mn[4] as i32) * (xb.bsums[8] as i32 + xb.bsums[9] as i32)
                + (mn[5] as i32) * (xb.bsums[10] as i32 + xb.bsums[11] as i32)
                + (mn[6] as i32) * (xb.bsums[12] as i32 + xb.bsums[13] as i32)
                + (mn[7] as i32) * (xb.bsums[14] as i32 + xb.bsums[15] as i32);
            acc_f[t] += (d_w * xb.d) * (vaddvq_s32(acc_i[t]) as f32)
                - (dmin_w * xb.d) * (sum_min as f32);
        }
    }
    for t in 0..K {
        dst[tile_off + t] = acc_f[t];
    }
}

/// Zero-spill const-tiled fused batched kernel for `Q4_K` on ARM64 `dotprod`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_q4_k_row(w_row: &[u8], xq: &[Vec<BlockQ8K>], dst: &mut [f32]) {
    let batch = xq.len();
    let mut off = 0usize;
    while off + 8 <= batch {
        neon_dotprod_matmat_q4_k_tile::<8>(w_row, xq, off, dst);
        off += 8;
    }
    if off + 4 <= batch {
        neon_dotprod_matmat_q4_k_tile::<4>(w_row, xq, off, dst);
        off += 4;
    }
    if off + 2 <= batch {
        neon_dotprod_matmat_q4_k_tile::<2>(w_row, xq, off, dst);
        off += 2;
    }
    if off < batch {
        dst[off] = neon_dotprod_vec_dot_q4_k_q8_k(w_row, &xq[off]);
    }
}

// ============================================================================
// ARMv9.2 I8MM (`smmla`) 2-row × 2P-token batched microkernels (Pixel 10 Tensor G5!)
// Each `smmla` computes a 2×8 × 8×2 = 2×2 INT8 matrix multiply (32 MACs/instr, 2x sdot!).
// Pre-packs activation pairs `[t0[k..k+8], t1[k..k+8]]` ONCE for 100% sequential L1D loads.
// ============================================================================
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "i8mm")]
unsafe fn aarch64_smmla(
    mut acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    core::arch::asm!(
        "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack)
    );
    acc
}

/// Pre-packed pair of Q8_K activation vectors for contiguous `smmla` loads:
/// For each 256-weight block `b`, `qs_pairs` stores 32 contiguous 16-byte chunks
/// `[x0[k..k+8], x1[k..k+8]]` (512 bytes/block, 100% sequential!).
#[cfg(target_arch = "aarch64")]
struct PackedQ8KPair {
    qs: Vec<i8>,
    d0: Vec<f32>,
    d1: Vec<f32>,
    bsums0: Vec<[i32; 8]>,
    bsums1: Vec<[i32; 8]>,
}

#[cfg(target_arch = "aarch64")]
fn pack_q8k_pair(x0: &[BlockQ8K], x1: Option<&[BlockQ8K]>) -> PackedQ8KPair {
    let nb = x0.len();
    let mut qs = vec![0i8; nb * 512];
    let mut d0 = Vec::with_capacity(nb);
    let mut d1 = Vec::with_capacity(nb);
    let mut bsums0 = Vec::with_capacity(nb);
    let mut bsums1 = Vec::with_capacity(nb);
    for b in 0..nb {
        let b0 = &x0[b];
        d0.push(b0.d);
        let mut s0 = [0i32; 8];
        for i in 0..8 {
            s0[i] = b0.bsums[2 * i] as i32 + b0.bsums[2 * i + 1] as i32;
        }
        bsums0.push(s0);
        if let Some(x1s) = x1 {
            let b1 = &x1s[b];
            d1.push(b1.d);
            let mut s1 = [0i32; 8];
            for i in 0..8 {
                s1[i] = b1.bsums[2 * i] as i32 + b1.bsums[2 * i + 1] as i32;
            }
            bsums1.push(s1);
            for k in 0..32 {
                let dst_off = b * 512 + k * 16;
                qs[dst_off..dst_off + 8].copy_from_slice(&b0.qs[k * 8..k * 8 + 8]);
                qs[dst_off + 8..dst_off + 16].copy_from_slice(&b1.qs[k * 8..k * 8 + 8]);
            }
        } else {
            d1.push(0.0);
            bsums1.push([0i32; 8]);
            for k in 0..32 {
                let dst_off = b * 512 + k * 16;
                qs[dst_off..dst_off + 8].copy_from_slice(&b0.qs[k * 8..k * 8 + 8]);
            }
        }
    }
    PackedQ8KPair {
        qs,
        d0,
        d1,
        bsums0,
        bsums1,
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn aarch64_i8mm_matmat_q8k(
    w_type: GgmlType,
    w_bytes: &[u8],
    row_bytes: usize,
    nrows: usize,
    batch: usize,
    xq: &[Vec<BlockQ8K>],
    row_major: &mut [f32],
) {
    let n_pairs = (batch + 1) / 2;
    let mut pairs: Vec<PackedQ8KPair> = Vec::with_capacity(n_pairs);
    for p in 0..n_pairs {
        let t0 = p * 2;
        let t1 = if t0 + 1 < batch { Some(xq[t0 + 1].as_slice()) } else { None };
        pairs.push(pack_q8k_pair(&xq[t0], t1));
    }

    let pm = SyncMutPtr(row_major.as_mut_ptr());
    let run_range = |start: usize, end: usize| {
        let mut r = start;
        while r + 2 <= end {
            let wa = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
            let wb = &w_bytes[(r + 1) * row_bytes..(r + 2) * row_bytes];
            let da = unsafe { std::slice::from_raw_parts_mut(pm.ptr().add(r * batch), batch) };
            let db = unsafe { std::slice::from_raw_parts_mut(pm.ptr().add((r + 1) * batch), batch) };
            let mut p_off = 0usize;
            while p_off + 4 <= n_pairs {
                match w_type {
                    GgmlType::IQ2S => unsafe { i8mm_iq2s_2x2p::<4>(wa, wb, &pairs[p_off..p_off + 4], p_off * 2, da, db) },
                    GgmlType::IQ3S => unsafe { i8mm_iq3s_2x2p::<4>(wa, wb, &pairs[p_off..p_off + 4], p_off * 2, da, db) },
                    GgmlType::IQ4XS => unsafe { i8mm_iq4xs_2x2p::<4>(wa, wb, &pairs[p_off..p_off + 4], p_off * 2, da, db) },
                    _ => unsafe { i8mm_q4k_2x2p::<4>(wa, wb, &pairs[p_off..p_off + 4], p_off * 2, da, db) },
                }
                p_off += 4;
            }
            if p_off + 3 <= n_pairs {
                match w_type {
                    GgmlType::IQ2S => unsafe { i8mm_iq2s_2x2p::<3>(wa, wb, &pairs[p_off..p_off + 3], p_off * 2, da, db) },
                    GgmlType::IQ3S => unsafe { i8mm_iq3s_2x2p::<3>(wa, wb, &pairs[p_off..p_off + 3], p_off * 2, da, db) },
                    GgmlType::IQ4XS => unsafe { i8mm_iq4xs_2x2p::<3>(wa, wb, &pairs[p_off..p_off + 3], p_off * 2, da, db) },
                    _ => unsafe { i8mm_q4k_2x2p::<3>(wa, wb, &pairs[p_off..p_off + 3], p_off * 2, da, db) },
                }
                p_off += 3;
            }
            if p_off + 2 <= n_pairs {
                match w_type {
                    GgmlType::IQ2S => unsafe { i8mm_iq2s_2x2p::<2>(wa, wb, &pairs[p_off..p_off + 2], p_off * 2, da, db) },
                    GgmlType::IQ3S => unsafe { i8mm_iq3s_2x2p::<2>(wa, wb, &pairs[p_off..p_off + 2], p_off * 2, da, db) },
                    GgmlType::IQ4XS => unsafe { i8mm_iq4xs_2x2p::<2>(wa, wb, &pairs[p_off..p_off + 2], p_off * 2, da, db) },
                    _ => unsafe { i8mm_q4k_2x2p::<2>(wa, wb, &pairs[p_off..p_off + 2], p_off * 2, da, db) },
                }
                p_off += 2;
            }
            if p_off < n_pairs {
                match w_type {
                    GgmlType::IQ2S => unsafe { i8mm_iq2s_2x2p::<1>(wa, wb, &pairs[p_off..p_off + 1], p_off * 2, da, db) },
                    GgmlType::IQ3S => unsafe { i8mm_iq3s_2x2p::<1>(wa, wb, &pairs[p_off..p_off + 1], p_off * 2, da, db) },
                    GgmlType::IQ4XS => unsafe { i8mm_iq4xs_2x2p::<1>(wa, wb, &pairs[p_off..p_off + 1], p_off * 2, da, db) },
                    _ => unsafe { i8mm_q4k_2x2p::<1>(wa, wb, &pairs[p_off..p_off + 1], p_off * 2, da, db) },
                }
            }
            r += 2;
        }
        if r < end {
            let wr = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
            let dr = unsafe { std::slice::from_raw_parts_mut(pm.ptr().add(r * batch), batch) };
            match w_type {
                GgmlType::IQ2S => unsafe { neon_dotprod_matmat_iq2_s_row(wr, xq, dr) },
                GgmlType::IQ3S => unsafe { neon_dotprod_matmat_iq3_s_row(wr, xq, dr) },
                GgmlType::IQ4XS => unsafe { neon_dotprod_matmat_iq4_xs_row(wr, xq, dr) },
                _ => unsafe { neon_dotprod_matmat_q4_k_row(wr, xq, dr) },
            }
        }
    };

    if nrows < 64 {
        run_range(0, nrows);
    } else {
        pool::parallel_for_range(nrows, 32, 2, run_range);
    }
}

/// ARMv9.2 `smmla` 2-row × `2*P`-token `IQ2_S` kernel:
/// Directly builds `2×8` `smmla` tiles `[rowA_8, rowB_8]` from `IQ2S_GRID` + `SIGN_MASK_LUT`
/// (zero `vzip`, zero `vqtbl1q`, zero `vtstq`, zero `vextq`, zero GPR->NEON scale stalls!)
/// with ONLY `P` NEON accumulator registers (4 regs for 16 outputs at `B=8`!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn i8mm_iq2s_2x2p<const P: usize>(
    w_a: &[u8],
    w_b: &[u8],
    pairs: &[PackedQ8KPair],
    tok_off: usize,
    dst_a: &mut [f32],
    dst_b: &mut [f32],
) {
    use std::arch::aarch64::*;
    let nb = pairs[0].d0.len();
    let zero = vdupq_n_s32(0);
    let mask_0f = vdup_n_u8(0x0F);
    let ones_u8 = vdup_n_u8(1);
    let grid_ptr = IQ2S_GRID.as_ptr();
    let sign_ptr = SIGN_MASK_LUT.as_ptr();
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    let mut q_ptrs = [std::ptr::null::<i8>(); P];
    for p in 0..P {
        q_ptrs[p] = pairs[p].qs.as_ptr();
    }
    let mut fa = [[0.0f32; 2]; P];
    let mut fb = [[0.0f32; 2]; P];

    for b in 0..nb {
        let ba = ptr_a.add(b * 82);
        let bb = ptr_b.add(b * 82);
        if b + 2 < nb {
            aarch64_prfm(ba.add(164));
            aarch64_prfm(ba.add(228));
            aarch64_prfm(bb.add(164));
            aarch64_prfm(bb.add(228));
        }
        let da_w = read_f16_le(std::slice::from_raw_parts(ba, 2)) * 0.125;
        let db_w = read_f16_le(std::slice::from_raw_parts(bb, 2)) * 0.125;

        let qsa = ba.add(2);
        let signsa = ba.add(34);
        let qha = ba.add(66);
        let qsb = bb.add(2);
        let signsb = bb.add(34);
        let qhb = bb.add(66);

        // Pre-unpack all 8 low/high scales for Row A and Row B purely in NEON (0 GPR->NEON stalls!)
        let sca_raw = vld1_u8(ba.add(74));
        let scb_raw = vld1_u8(bb.add(74));
        let sca_lo = vmovl_u8(vadd_u8(vshl_n_u8::<1>(vand_u8(sca_raw, mask_0f)), ones_u8));
        let sca_hi = vmovl_u8(vadd_u8(vshl_n_u8::<1>(vshr_n_u8::<4>(sca_raw)), ones_u8));
        let scb_lo = vmovl_u8(vadd_u8(vshl_n_u8::<1>(vand_u8(scb_raw, mask_0f)), ones_u8));
        let scb_hi = vmovl_u8(vadd_u8(vshl_n_u8::<1>(vshr_n_u8::<4>(scb_raw)), ones_u8));
        let sca_lo0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sca_lo)));
        let sca_lo1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sca_lo)));
        let scb_lo0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scb_lo)));
        let scb_lo1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scb_lo)));
        let sca_hi0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sca_hi)));
        let sca_hi1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sca_hi)));
        let scb_hi0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scb_hi)));
        let scb_hi1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scb_hi)));

        let mut acc = [zero; P];
        let b_qoff = b * 512;

        for ib32 in 0..8usize {
            let vsc0 = match ib32 {
                0 => vcombine_s32(vdup_laneq_s32::<0>(sca_lo0), vdup_laneq_s32::<0>(scb_lo0)),
                1 => vcombine_s32(vdup_laneq_s32::<1>(sca_lo0), vdup_laneq_s32::<1>(scb_lo0)),
                2 => vcombine_s32(vdup_laneq_s32::<2>(sca_lo0), vdup_laneq_s32::<2>(scb_lo0)),
                3 => vcombine_s32(vdup_laneq_s32::<3>(sca_lo0), vdup_laneq_s32::<3>(scb_lo0)),
                4 => vcombine_s32(vdup_laneq_s32::<0>(sca_lo1), vdup_laneq_s32::<0>(scb_lo1)),
                5 => vcombine_s32(vdup_laneq_s32::<1>(sca_lo1), vdup_laneq_s32::<1>(scb_lo1)),
                6 => vcombine_s32(vdup_laneq_s32::<2>(sca_lo1), vdup_laneq_s32::<2>(scb_lo1)),
                _ => vcombine_s32(vdup_laneq_s32::<3>(sca_lo1), vdup_laneq_s32::<3>(scb_lo1)),
            };
            let vsc1 = match ib32 {
                0 => vcombine_s32(vdup_laneq_s32::<0>(sca_hi0), vdup_laneq_s32::<0>(scb_hi0)),
                1 => vcombine_s32(vdup_laneq_s32::<1>(sca_hi0), vdup_laneq_s32::<1>(scb_hi0)),
                2 => vcombine_s32(vdup_laneq_s32::<2>(sca_hi0), vdup_laneq_s32::<2>(scb_hi0)),
                3 => vcombine_s32(vdup_laneq_s32::<3>(sca_hi0), vdup_laneq_s32::<3>(scb_hi0)),
                4 => vcombine_s32(vdup_laneq_s32::<0>(sca_hi1), vdup_laneq_s32::<0>(scb_hi1)),
                5 => vcombine_s32(vdup_laneq_s32::<1>(sca_hi1), vdup_laneq_s32::<1>(scb_hi1)),
                6 => vcombine_s32(vdup_laneq_s32::<2>(sca_hi1), vdup_laneq_s32::<2>(scb_hi1)),
                _ => vcombine_s32(vdup_laneq_s32::<3>(sca_hi1), vdup_laneq_s32::<3>(scb_hi1)),
            };

            let qa = std::ptr::read_unaligned(qsa.add(ib32 * 4) as *const u32) as usize;
            let sa = std::ptr::read_unaligned(signsa.add(ib32 * 4) as *const u32) as usize;
            let qha_v = *qha.add(ib32) as usize;
            let qb = std::ptr::read_unaligned(qsb.add(ib32 * 4) as *const u32) as usize;
            let sb = std::ptr::read_unaligned(signsb.add(ib32 * 4) as *const u32) as usize;
            let qhb_v = *qhb.add(ib32) as usize;

            let off = b_qoff + ib32 * 64;

            // First 16 weights (scale vsc0): build w0=[ga0,gb0], w1=[ga1,gb1] directly (no vzip!)
            {
                let u0 = vreinterpretq_s8_u64(vcombine_u64(
                    vld1_u64(grid_ptr.add((qa & 0xFF) | ((qha_v << 8) & 0x300))),
                    vld1_u64(grid_ptr.add((qb & 0xFF) | ((qhb_v << 8) & 0x300))),
                ));
                let m0 = vreinterpretq_u8_u64(vcombine_u64(
                    vld1_u64(sign_ptr.add(sa & 0xFF)),
                    vld1_u64(sign_ptr.add(sb & 0xFF)),
                ));
                let w0 = vbslq_s8(m0, vnegq_s8(u0), u0);

                let u1 = vreinterpretq_s8_u64(vcombine_u64(
                    vld1_u64(grid_ptr.add(((qa >> 8) & 0xFF) | ((qha_v << 6) & 0x300))),
                    vld1_u64(grid_ptr.add(((qb >> 8) & 0xFF) | ((qhb_v << 6) & 0x300))),
                ));
                let m1 = vreinterpretq_u8_u64(vcombine_u64(
                    vld1_u64(sign_ptr.add((sa >> 8) & 0xFF)),
                    vld1_u64(sign_ptr.add((sb >> 8) & 0xFF)),
                ));
                let w1 = vbslq_s8(m1, vnegq_s8(u1), u1);

                for p in 0..P {
                    let xp = q_ptrs[p].add(off);
                    let mut d0 = aarch64_smmla(zero, w0, vld1q_s8(xp));
                    d0 = aarch64_smmla(d0, w1, vld1q_s8(xp.add(16)));
                    acc[p] = vmlaq_s32(acc[p], d0, vsc0);
                }
            }

            // Second 16 weights (scale vsc1): build w2=[ga2,gb2], w3=[ga3,gb3] directly
            {
                let u2 = vreinterpretq_s8_u64(vcombine_u64(
                    vld1_u64(grid_ptr.add(((qa >> 16) & 0xFF) | ((qha_v << 4) & 0x300))),
                    vld1_u64(grid_ptr.add(((qb >> 16) & 0xFF) | ((qhb_v << 4) & 0x300))),
                ));
                let m2 = vreinterpretq_u8_u64(vcombine_u64(
                    vld1_u64(sign_ptr.add((sa >> 16) & 0xFF)),
                    vld1_u64(sign_ptr.add((sb >> 16) & 0xFF)),
                ));
                let w2 = vbslq_s8(m2, vnegq_s8(u2), u2);

                let u3 = vreinterpretq_s8_u64(vcombine_u64(
                    vld1_u64(grid_ptr.add(((qa >> 24) & 0xFF) | ((qha_v << 2) & 0x300))),
                    vld1_u64(grid_ptr.add(((qb >> 24) & 0xFF) | ((qhb_v << 2) & 0x300))),
                ));
                let m3 = vreinterpretq_u8_u64(vcombine_u64(
                    vld1_u64(sign_ptr.add((sa >> 24) & 0xFF)),
                    vld1_u64(sign_ptr.add((sb >> 24) & 0xFF)),
                ));
                let w3 = vbslq_s8(m3, vnegq_s8(u3), u3);

                for p in 0..P {
                    let xp = q_ptrs[p].add(off + 32);
                    let mut d1 = aarch64_smmla(zero, w2, vld1q_s8(xp));
                    d1 = aarch64_smmla(d1, w3, vld1q_s8(xp.add(16)));
                    acc[p] = vmlaq_s32(acc[p], d1, vsc1);
                }
            }
        }

        for p in 0..P {
            let mut lanes = [0i32; 4];
            vst1q_s32(lanes.as_mut_ptr(), acc[p]);
            let xd0 = *pairs[p].d0.get_unchecked(b);
            let xd1 = *pairs[p].d1.get_unchecked(b);
            fa[p][0] += (da_w * xd0) * (lanes[0] as f32);
            fa[p][1] += (da_w * xd1) * (lanes[1] as f32);
            fb[p][0] += (db_w * xd0) * (lanes[2] as f32);
            fb[p][1] += (db_w * xd1) * (lanes[3] as f32);
        }
    }

    let n = dst_a.len();
    for p in 0..P {
        let t0 = tok_off + p * 2;
        if t0 < n {
            dst_a[t0] = fa[p][0];
            dst_b[t0] = fb[p][0];
        }
        if t0 + 1 < n {
            dst_a[t0 + 1] = fa[p][1];
            dst_b[t0 + 1] = fb[p][1];
        }
    }
}


/// ARMv9.2 `smmla` 2-row × `2*P`-token `IQ3_S` kernel:
/// All 32 weights per `ib32` share 1 scale -> 4 `smmla` + ONLY 1 `vmlaq_s32` per 128 MACs!
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn i8mm_iq3s_2x2p<const P: usize>(
    w_a: &[u8],
    w_b: &[u8],
    pairs: &[PackedQ8KPair],
    tok_off: usize,
    dst_a: &mut [f32],
    dst_b: &mut [f32],
) {
    use std::arch::aarch64::*;
    let nb = pairs[0].d0.len();
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ3S_GRID.as_ptr();
    let sign_ptr = SIGN_MASK_LUT.as_ptr();
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    let mut q_ptrs = [std::ptr::null::<i8>(); P];
    for p in 0..P {
        q_ptrs[p] = pairs[p].qs.as_ptr();
    }
    let mut fa = [[0.0f32; 2]; P];
    let mut fb = [[0.0f32; 2]; P];

    for b in 0..nb {
        let ba = ptr_a.add(b * 110);
        let bb = ptr_b.add(b * 110);
        if b + 2 < nb {
            aarch64_prfm(ba.add(220));
            aarch64_prfm(ba.add(284));
            aarch64_prfm(bb.add(220));
            aarch64_prfm(bb.add(284));
        }
        let da_w = read_f16_le(std::slice::from_raw_parts(ba, 2));
        let db_w = read_f16_le(std::slice::from_raw_parts(bb, 2));

        let qsa = ba.add(2);
        let qha = ba.add(66);
        let signsa = ba.add(74);
        let scalesa = ba.add(106);

        let qsb = bb.add(2);
        let qhb = bb.add(66);
        let signsb = bb.add(74);
        let scalesb = bb.add(106);

        let mut acc = [zero; P];
        let b_qoff = b * 512;

        for ib32 in 0..8usize {
            let sa_b = *scalesa.add(ib32 >> 1);
            let sb_b = *scalesb.add(ib32 >> 1);
            let sca = if (ib32 & 1) == 0 { 1 + 2 * (sa_b & 0x0F) as i32 } else { 1 + 2 * (sa_b >> 4) as i32 };
            let scb = if (ib32 & 1) == 0 { 1 + 2 * (sb_b & 0x0F) as i32 } else { 1 + 2 * (sb_b >> 4) as i32 };
            let vsc = vcombine_s32(vdup_n_s32(sca), vdup_n_s32(scb));

            // Row A
            let qa = std::ptr::read_unaligned(qsa.add(ib32 * 8) as *const u64) as usize;
            let sa = std::ptr::read_unaligned(signsa.add(ib32 * 4) as *const u32) as usize;
            let qh_a = *qha.add(ib32) as usize;
            let mut gva0 = vdupq_n_u32(0);
            gva0 = vld1q_lane_u32::<0>(grid_ptr.add((qa & 0xFF) | ((qh_a << 8) & 256)), gva0);
            gva0 = vld1q_lane_u32::<1>(grid_ptr.add(((qa >> 8) & 0xFF) | ((qh_a << 7) & 256)), gva0);
            gva0 = vld1q_lane_u32::<2>(grid_ptr.add(((qa >> 16) & 0xFF) | ((qh_a << 6) & 256)), gva0);
            gva0 = vld1q_lane_u32::<3>(grid_ptr.add(((qa >> 24) & 0xFF) | ((qh_a << 5) & 256)), gva0);
            let mut gva1 = vdupq_n_u32(0);
            gva1 = vld1q_lane_u32::<0>(grid_ptr.add(((qa >> 32) & 0xFF) | ((qh_a << 4) & 256)), gva1);
            gva1 = vld1q_lane_u32::<1>(grid_ptr.add(((qa >> 40) & 0xFF) | ((qh_a << 3) & 256)), gva1);
            gva1 = vld1q_lane_u32::<2>(grid_ptr.add(((qa >> 48) & 0xFF) | ((qh_a << 2) & 256)), gva1);
            gva1 = vld1q_lane_u32::<3>(grid_ptr.add(((qa >> 56) & 0xFF) | ((qh_a << 1) & 256)), gva1);
            let ma0 = vreinterpretq_u8_u64(vcombine_u64(
                vld1_u64(sign_ptr.add(sa & 0xFF)),
                vld1_u64(sign_ptr.add((sa >> 8) & 0xFF)),
            ));
            let ma1 = vreinterpretq_u8_u64(vcombine_u64(
                vld1_u64(sign_ptr.add((sa >> 16) & 0xFF)),
                vld1_u64(sign_ptr.add((sa >> 24) & 0xFF)),
            ));
            let ga0 = vreinterpretq_u64_s8(vbslq_s8(ma0, vnegq_s8(vreinterpretq_s8_u32(gva0)), vreinterpretq_s8_u32(gva0)));
            let ga1 = vreinterpretq_u64_s8(vbslq_s8(ma1, vnegq_s8(vreinterpretq_s8_u32(gva1)), vreinterpretq_s8_u32(gva1)));

            // Row B
            let qb = std::ptr::read_unaligned(qsb.add(ib32 * 8) as *const u64) as usize;
            let sb = std::ptr::read_unaligned(signsb.add(ib32 * 4) as *const u32) as usize;
            let qh_b = *qhb.add(ib32) as usize;
            let mut gvb0 = vdupq_n_u32(0);
            gvb0 = vld1q_lane_u32::<0>(grid_ptr.add((qb & 0xFF) | ((qh_b << 8) & 256)), gvb0);
            gvb0 = vld1q_lane_u32::<1>(grid_ptr.add(((qb >> 8) & 0xFF) | ((qh_b << 7) & 256)), gvb0);
            gvb0 = vld1q_lane_u32::<2>(grid_ptr.add(((qb >> 16) & 0xFF) | ((qh_b << 6) & 256)), gvb0);
            gvb0 = vld1q_lane_u32::<3>(grid_ptr.add(((qb >> 24) & 0xFF) | ((qh_b << 5) & 256)), gvb0);
            let mut gvb1 = vdupq_n_u32(0);
            gvb1 = vld1q_lane_u32::<0>(grid_ptr.add(((qb >> 32) & 0xFF) | ((qh_b << 4) & 256)), gvb1);
            gvb1 = vld1q_lane_u32::<1>(grid_ptr.add(((qb >> 40) & 0xFF) | ((qh_b << 3) & 256)), gvb1);
            gvb1 = vld1q_lane_u32::<2>(grid_ptr.add(((qb >> 48) & 0xFF) | ((qh_b << 2) & 256)), gvb1);
            gvb1 = vld1q_lane_u32::<3>(grid_ptr.add(((qb >> 56) & 0xFF) | ((qh_b << 1) & 256)), gvb1);
            let mb0 = vreinterpretq_u8_u64(vcombine_u64(
                vld1_u64(sign_ptr.add(sb & 0xFF)),
                vld1_u64(sign_ptr.add((sb >> 8) & 0xFF)),
            ));
            let mb1 = vreinterpretq_u8_u64(vcombine_u64(
                vld1_u64(sign_ptr.add((sb >> 16) & 0xFF)),
                vld1_u64(sign_ptr.add((sb >> 24) & 0xFF)),
            ));
            let gb0 = vreinterpretq_u64_s8(vbslq_s8(mb0, vnegq_s8(vreinterpretq_s8_u32(gvb0)), vreinterpretq_s8_u32(gvb0)));
            let gb1 = vreinterpretq_u64_s8(vbslq_s8(mb1, vnegq_s8(vreinterpretq_s8_u32(gvb1)), vreinterpretq_s8_u32(gvb1)));

            let w0 = vreinterpretq_s8_u64(vzip1q_u64(ga0, gb0));
            let w1 = vreinterpretq_s8_u64(vzip2q_u64(ga0, gb0));
            let w2 = vreinterpretq_s8_u64(vzip1q_u64(ga1, gb1));
            let w3 = vreinterpretq_s8_u64(vzip2q_u64(ga1, gb1));

            let off = b_qoff + ib32 * 64;
            for p in 0..P {
                let xp = q_ptrs[p].add(off);
                let mut d = aarch64_smmla(zero, w0, vld1q_s8(xp));
                d = aarch64_smmla(d, w1, vld1q_s8(xp.add(16)));
                d = aarch64_smmla(d, w2, vld1q_s8(xp.add(32)));
                d = aarch64_smmla(d, w3, vld1q_s8(xp.add(48)));
                acc[p] = vmlaq_s32(acc[p], d, vsc);
            }
        }

        for p in 0..P {
            let mut lanes = [0i32; 4];
            vst1q_s32(lanes.as_mut_ptr(), acc[p]);
            let xd0 = *pairs[p].d0.get_unchecked(b);
            let xd1 = *pairs[p].d1.get_unchecked(b);
            fa[p][0] += (da_w * xd0) * (lanes[0] as f32);
            fa[p][1] += (da_w * xd1) * (lanes[1] as f32);
            fb[p][0] += (db_w * xd0) * (lanes[2] as f32);
            fb[p][1] += (db_w * xd1) * (lanes[3] as f32);
        }
    }

    let n = dst_a.len();
    for p in 0..P {
        let t0 = tok_off + p * 2;
        if t0 < n {
            dst_a[t0] = fa[p][0];
            dst_b[t0] = fb[p][0];
        }
        if t0 + 1 < n {
            dst_a[t0 + 1] = fa[p][1];
            dst_b[t0 + 1] = fb[p][1];
        }
    }
}


/// ARMv9.2 `smmla` 2-row × `2*P`-token `Q4_K` kernel:
/// Accelerates Muse Glimmer `wo`/`lm_head` AND all 5 layers of `DFlash2` Q4_K!
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn i8mm_q4k_2x2p<const P: usize>(
    w_a: &[u8],
    w_b: &[u8],
    pairs: &[PackedQ8KPair],
    tok_off: usize,
    dst_a: &mut [f32],
    dst_b: &mut [f32],
) {
    use std::arch::aarch64::*;
    let nb = pairs[0].d0.len();
    let mask = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    let mut q_ptrs = [std::ptr::null::<i8>(); P];
    for p in 0..P {
        q_ptrs[p] = pairs[p].qs.as_ptr();
    }
    let mut fa = [[0.0f32; 2]; P];
    let mut fb = [[0.0f32; 2]; P];

    for b in 0..nb {
        let ba = ptr_a.add(b * 144);
        let bb = ptr_b.add(b * 144);
        if b + 2 < nb {
            aarch64_prfm(ba.add(288));
            aarch64_prfm(ba.add(352));
            aarch64_prfm(bb.add(288));
            aarch64_prfm(bb.add(352));
        }
        let da_w = read_f16_le(std::slice::from_raw_parts(ba, 2));
        let dmina_w = read_f16_le(std::slice::from_raw_parts(ba.add(2), 2));
        let db_w = read_f16_le(std::slice::from_raw_parts(bb, 2));
        let dminb_w = read_f16_le(std::slice::from_raw_parts(bb.add(2), 2));
        let (sca, mna) = unpack_q4k_scales_mins_branchless(std::slice::from_raw_parts(ba.add(4), 12));
        let (scb, mnb) = unpack_q4k_scales_mins_branchless(std::slice::from_raw_parts(bb.add(4), 12));
        let qsa = ba.add(16);
        let qsb = bb.add(16);

        let mut acc = [zero; P];
        let b_qoff = b * 512;

        for c in 0..4usize {
            let is = c * 2;
            let ra0 = vld1q_u8(qsa.add(c * 32));
            let ra1 = vld1q_u8(qsa.add(c * 32 + 16));
            let rb0 = vld1q_u8(qsb.add(c * 32));
            let rb1 = vld1q_u8(qsb.add(c * 32 + 16));
            let off = b_qoff + c * 128;

            // Low nibbles (32 weights, scale is) — complete before unpacking highs to keep peak NEON regs <= 18
            {
                let la0 = vreinterpretq_u64_u8(vandq_u8(ra0, mask));
                let la1 = vreinterpretq_u64_u8(vandq_u8(ra1, mask));
                let lb0 = vreinterpretq_u64_u8(vandq_u8(rb0, mask));
                let lb1 = vreinterpretq_u64_u8(vandq_u8(rb1, mask));
                let wl0 = vreinterpretq_s8_u64(vzip1q_u64(la0, lb0));
                let wl1 = vreinterpretq_s8_u64(vzip2q_u64(la0, lb0));
                let wl2 = vreinterpretq_s8_u64(vzip1q_u64(la1, lb1));
                let wl3 = vreinterpretq_s8_u64(vzip2q_u64(la1, lb1));
                let vsc_lo = vcombine_s32(vdup_n_s32(sca[is] as i32), vdup_n_s32(scb[is] as i32));
                for p in 0..P {
                    let xp = q_ptrs[p].add(off);
                    let mut dl = aarch64_smmla(zero, wl0, vld1q_s8(xp));
                    dl = aarch64_smmla(dl, wl1, vld1q_s8(xp.add(16)));
                    dl = aarch64_smmla(dl, wl2, vld1q_s8(xp.add(32)));
                    dl = aarch64_smmla(dl, wl3, vld1q_s8(xp.add(48)));
                    acc[p] = vmlaq_s32(acc[p], dl, vsc_lo);
                }
            }

            // High nibbles (32 weights, scale is+1)
            {
                let ha0 = vreinterpretq_u64_u8(vshrq_n_u8::<4>(ra0));
                let ha1 = vreinterpretq_u64_u8(vshrq_n_u8::<4>(ra1));
                let hb0 = vreinterpretq_u64_u8(vshrq_n_u8::<4>(rb0));
                let hb1 = vreinterpretq_u64_u8(vshrq_n_u8::<4>(rb1));
                let wh0 = vreinterpretq_s8_u64(vzip1q_u64(ha0, hb0));
                let wh1 = vreinterpretq_s8_u64(vzip2q_u64(ha0, hb0));
                let wh2 = vreinterpretq_s8_u64(vzip1q_u64(ha1, hb1));
                let wh3 = vreinterpretq_s8_u64(vzip2q_u64(ha1, hb1));
                let vsc_hi = vcombine_s32(vdup_n_s32(sca[is + 1] as i32), vdup_n_s32(scb[is + 1] as i32));
                for p in 0..P {
                    let xp = q_ptrs[p].add(off + 64);
                    let mut dh = aarch64_smmla(zero, wh0, vld1q_s8(xp));
                    dh = aarch64_smmla(dh, wh1, vld1q_s8(xp.add(16)));
                    dh = aarch64_smmla(dh, wh2, vld1q_s8(xp.add(32)));
                    dh = aarch64_smmla(dh, wh3, vld1q_s8(xp.add(48)));
                    acc[p] = vmlaq_s32(acc[p], dh, vsc_hi);
                }
            }
        }

        for p in 0..P {
            let mut lanes = [0i32; 4];
            vst1q_s32(lanes.as_mut_ptr(), acc[p]);
            let xd0 = *pairs[p].d0.get_unchecked(b);
            let xd1 = *pairs[p].d1.get_unchecked(b);
            let bs0 = pairs[p].bsums0.get_unchecked(b);
            let bs1 = pairs[p].bsums1.get_unchecked(b);
            let mut m_a0 = 0i32;
            let mut m_a1 = 0i32;
            let mut m_b0 = 0i32;
            let mut m_b1 = 0i32;
            for i in 0..8 {
                m_a0 += (mna[i] as i32) * bs0[i];
                m_a1 += (mna[i] as i32) * bs1[i];
                m_b0 += (mnb[i] as i32) * bs0[i];
                m_b1 += (mnb[i] as i32) * bs1[i];
            }
            fa[p][0] += (da_w * xd0) * (lanes[0] as f32) - (dmina_w * xd0) * (m_a0 as f32);
            fa[p][1] += (da_w * xd1) * (lanes[1] as f32) - (dmina_w * xd1) * (m_a1 as f32);
            fb[p][0] += (db_w * xd0) * (lanes[2] as f32) - (dminb_w * xd0) * (m_b0 as f32);
            fb[p][1] += (db_w * xd1) * (lanes[3] as f32) - (dminb_w * xd1) * (m_b1 as f32);
        }
    }

    let n = dst_a.len();
    for p in 0..P {
        let t0 = tok_off + p * 2;
        if t0 < n {
            dst_a[t0] = fa[p][0];
            dst_b[t0] = fb[p][0];
        }
        if t0 + 1 < n {
            dst_a[t0 + 1] = fa[p][1];
            dst_b[t0 + 1] = fb[p][1];
        }
    }
}

/// ARMv9.2 `smmla` 2-row × `2*P`-token `IQ4_XS` kernel:
/// Accelerates Inkling-2 `output.weight` (202k lm_head), DSpark shared lm_head, and `IQ4_XS` drafter!
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn i8mm_iq4xs_2x2p<const P: usize>(
    w_a: &[u8],
    w_b: &[u8],
    pairs: &[PackedQ8KPair],
    tok_off: usize,
    dst_a: &mut [f32],
    dst_b: &mut [f32],
) {
    use std::arch::aarch64::*;
    let nb = pairs[0].d0.len();
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    let mut q_ptrs = [std::ptr::null::<i8>(); P];
    for p in 0..P {
        q_ptrs[p] = pairs[p].qs.as_ptr();
    }
    let mut fa = [[0.0f32; 2]; P];
    let mut fb = [[0.0f32; 2]; P];

    for b in 0..nb {
        let ba = ptr_a.add(b * 136);
        let bb = ptr_b.add(b * 136);
        if b + 2 < nb {
            aarch64_prfm(ba.add(272));
            aarch64_prfm(ba.add(336));
            aarch64_prfm(bb.add(272));
            aarch64_prfm(bb.add(336));
        }
        let da_w = read_f16_le(std::slice::from_raw_parts(ba, 2));
        let db_w = read_f16_le(std::slice::from_raw_parts(bb, 2));
        let sha = u16::from_le_bytes([*ba.add(2), *ba.add(3)]);
        let shb = u16::from_le_bytes([*bb.add(2), *bb.add(3)]);
        let sla = ba.add(4);
        let slb = bb.add(4);
        let qsa = ba.add(8);
        let qsb = bb.add(8);

        let mut acc = [zero; P];
        let b_qoff = b * 512;

        for ib in 0..8usize {
            let lsa = (((*sla.add(ib / 2) >> (4 * (ib % 2))) & 0x0F) as u16
                | (((sha >> (2 * ib)) & 3) << 4)) as i32
                - 32;
            let lsb = (((*slb.add(ib / 2) >> (4 * (ib % 2))) & 0x0F) as u16
                | (((shb >> (2 * ib)) & 3) << 4)) as i32
                - 32;
            let vsc = vcombine_s32(vdup_n_s32(lsa), vdup_n_s32(lsb));

            let ra = vld1q_u8(qsa.add(ib * 16));
            let rb = vld1q_u8(qsb.add(ib * 16));
            let loa = vreinterpretq_u64_s8(vqtbl1q_s8(lut, vandq_u8(ra, mask)));
            let hia = vreinterpretq_u64_s8(vqtbl1q_s8(lut, vshrq_n_u8::<4>(ra)));
            let lob = vreinterpretq_u64_s8(vqtbl1q_s8(lut, vandq_u8(rb, mask)));
            let hib = vreinterpretq_u64_s8(vqtbl1q_s8(lut, vshrq_n_u8::<4>(rb)));

            let w0 = vreinterpretq_s8_u64(vzip1q_u64(loa, lob));
            let w1 = vreinterpretq_s8_u64(vzip2q_u64(loa, lob));
            let w2 = vreinterpretq_s8_u64(vzip1q_u64(hia, hib));
            let w3 = vreinterpretq_s8_u64(vzip2q_u64(hia, hib));

            let off = b_qoff + ib * 64;
            for p in 0..P {
                let xp = q_ptrs[p].add(off);
                let mut d = aarch64_smmla(zero, w0, vld1q_s8(xp));
                d = aarch64_smmla(d, w1, vld1q_s8(xp.add(16)));
                d = aarch64_smmla(d, w2, vld1q_s8(xp.add(32)));
                d = aarch64_smmla(d, w3, vld1q_s8(xp.add(48)));
                acc[p] = vmlaq_s32(acc[p], d, vsc);
            }
        }

        for p in 0..P {
            let mut lanes = [0i32; 4];
            vst1q_s32(lanes.as_mut_ptr(), acc[p]);
            let xd0 = *pairs[p].d0.get_unchecked(b);
            let xd1 = *pairs[p].d1.get_unchecked(b);
            fa[p][0] += (da_w * xd0) * (lanes[0] as f32);
            fa[p][1] += (da_w * xd1) * (lanes[1] as f32);
            fb[p][0] += (db_w * xd0) * (lanes[2] as f32);
            fb[p][1] += (db_w * xd1) * (lanes[3] as f32);
        }
    }

    let n = dst_a.len();
    for p in 0..P {
        let t0 = tok_off + p * 2;
        if t0 < n {
            dst_a[t0] = fa[p][0];
            dst_b[t0] = fb[p][0];
        }
        if t0 + 1 < n {
            dst_a[t0 + 1] = fa[p][1];
            dst_b[t0 + 1] = fb[p][1];
        }
    }
}

/// Pre-packed pair of `Q8_0` activation vectors for contiguous `smmla` loads:
/// For each 32-weight block `b`, `qs` stores 4 contiguous 16-byte chunks
/// `[x0[k..k+8], x1[k..k+8]]` (64 bytes/block, 100% sequential!).
#[cfg(target_arch = "aarch64")]
struct PackedQ8_0Pair {
    qs: Vec<i8>,
    d0: Vec<f32>,
    d1: Vec<f32>,
}

#[cfg(target_arch = "aarch64")]
fn pack_q8_0_pair(x0: &[BlockQ8_0], x1: Option<&[BlockQ8_0]>) -> PackedQ8_0Pair {
    let nb = x0.len();
    let mut qs = vec![0i8; nb * 64];
    let mut d0 = Vec::with_capacity(nb);
    let mut d1 = Vec::with_capacity(nb);
    for b in 0..nb {
        let b0 = &x0[b];
        d0.push(b0.d);
        if let Some(x1s) = x1 {
            let b1 = &x1s[b];
            d1.push(b1.d);
            for k in 0..4 {
                let dst_off = b * 64 + k * 16;
                qs[dst_off..dst_off + 8].copy_from_slice(&b0.qs[k * 8..k * 8 + 8]);
                qs[dst_off + 8..dst_off + 16].copy_from_slice(&b1.qs[k * 8..k * 8 + 8]);
            }
        } else {
            d1.push(0.0);
            for k in 0..4 {
                let dst_off = b * 64 + k * 16;
                qs[dst_off..dst_off + 8].copy_from_slice(&b0.qs[k * 8..k * 8 + 8]);
            }
        }
    }
    PackedQ8_0Pair { qs, d0, d1 }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn aarch64_i8mm_matmat_q8_0(
    w_type: GgmlType,
    w_bytes: &[u8],
    row_bytes: usize,
    nrows: usize,
    batch: usize,
    xq: &[Vec<BlockQ8_0>],
    row_major: &mut [f32],
) {
    let n_pairs = (batch + 1) / 2;
    let mut pairs: Vec<PackedQ8_0Pair> = Vec::with_capacity(n_pairs);
    for p in 0..n_pairs {
        let t0 = p * 2;
        let t1 = if t0 + 1 < batch { Some(xq[t0 + 1].as_slice()) } else { None };
        pairs.push(pack_q8_0_pair(&xq[t0], t1));
    }

    let pm = SyncMutPtr(row_major.as_mut_ptr());
    let run_range = |start: usize, end: usize| {
        let mut r = start;
        while r + 2 <= end {
            let wa = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
            let wb = &w_bytes[(r + 1) * row_bytes..(r + 2) * row_bytes];
            let da = unsafe { std::slice::from_raw_parts_mut(pm.ptr().add(r * batch), batch) };
            let db = unsafe { std::slice::from_raw_parts_mut(pm.ptr().add((r + 1) * batch), batch) };
            let mut p_off = 0usize;
            while p_off + 4 <= n_pairs {
                match w_type {
                    GgmlType::Q8_0 => unsafe { i8mm_q8_0_2x2p::<4>(wa, wb, &pairs[p_off..p_off + 4], p_off * 2, da, db) },
                    GgmlType::Q4_0 => unsafe { i8mm_q4_0_2x2p::<4>(wa, wb, &pairs[p_off..p_off + 4], p_off * 2, da, db) },
                    GgmlType::IQ4NL => unsafe { i8mm_iq4_nl_2x2p::<4>(wa, wb, &pairs[p_off..p_off + 4], p_off * 2, da, db) },
                    _ => unsafe { i8mm_q2_0_2x2p::<4>(wa, wb, &pairs[p_off..p_off + 4], p_off * 2, da, db) },
                }
                p_off += 4;
            }
            if p_off + 3 <= n_pairs {
                match w_type {
                    GgmlType::Q8_0 => unsafe { i8mm_q8_0_2x2p::<3>(wa, wb, &pairs[p_off..p_off + 3], p_off * 2, da, db) },
                    GgmlType::Q4_0 => unsafe { i8mm_q4_0_2x2p::<3>(wa, wb, &pairs[p_off..p_off + 3], p_off * 2, da, db) },
                    GgmlType::IQ4NL => unsafe { i8mm_iq4_nl_2x2p::<3>(wa, wb, &pairs[p_off..p_off + 3], p_off * 2, da, db) },
                    _ => unsafe { i8mm_q2_0_2x2p::<3>(wa, wb, &pairs[p_off..p_off + 3], p_off * 2, da, db) },
                }
                p_off += 3;
            }
            if p_off + 2 <= n_pairs {
                match w_type {
                    GgmlType::Q8_0 => unsafe { i8mm_q8_0_2x2p::<2>(wa, wb, &pairs[p_off..p_off + 2], p_off * 2, da, db) },
                    GgmlType::Q4_0 => unsafe { i8mm_q4_0_2x2p::<2>(wa, wb, &pairs[p_off..p_off + 2], p_off * 2, da, db) },
                    GgmlType::IQ4NL => unsafe { i8mm_iq4_nl_2x2p::<2>(wa, wb, &pairs[p_off..p_off + 2], p_off * 2, da, db) },
                    _ => unsafe { i8mm_q2_0_2x2p::<2>(wa, wb, &pairs[p_off..p_off + 2], p_off * 2, da, db) },
                }
                p_off += 2;
            }
            if p_off < n_pairs {
                match w_type {
                    GgmlType::Q8_0 => unsafe { i8mm_q8_0_2x2p::<1>(wa, wb, &pairs[p_off..p_off + 1], p_off * 2, da, db) },
                    GgmlType::Q4_0 => unsafe { i8mm_q4_0_2x2p::<1>(wa, wb, &pairs[p_off..p_off + 1], p_off * 2, da, db) },
                    GgmlType::IQ4NL => unsafe { i8mm_iq4_nl_2x2p::<1>(wa, wb, &pairs[p_off..p_off + 1], p_off * 2, da, db) },
                    _ => unsafe { i8mm_q2_0_2x2p::<1>(wa, wb, &pairs[p_off..p_off + 1], p_off * 2, da, db) },
                }
            }
            r += 2;
        }
        if r < end {
            let wr = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
            let dr = unsafe { std::slice::from_raw_parts_mut(pm.ptr().add(r * batch), batch) };
            match w_type {
                GgmlType::Q8_0 => unsafe { neon_dotprod_matmat_q8_0_row(wr, xq, dr) },
                GgmlType::Q4_0 => {
                    for t in 0..batch {
                        dr[t] = vec_dot_q4_0_q8_0(wr, &xq[t]);
                    }
                }
                GgmlType::IQ4NL => {
                    let refs: Vec<&[BlockQ8_0]> = xq.iter().map(|v| v.as_slice()).collect();
                    unsafe { neon_dotprod_matmat_iq4_nl_row(wr, &refs, dr) };
                }
                _ => {
                    let refs: Vec<&[BlockQ8_0]> = xq.iter().map(|v| v.as_slice()).collect();
                    unsafe { neon_dotprod_matmat_q2_0_row(wr, &refs, dr) };
                }
            }
        }
    };

    if nrows < 64 {
        run_range(0, nrows);
    } else {
        pool::parallel_for_range(nrows, 32, 2, run_range);
    }
}

/// ARMv9.2 `smmla` 2-row × `2*P`-token `Q8_0` kernel (accelerates DSpark + Inkling-2 attn projections).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn i8mm_q8_0_2x2p<const P: usize>(
    w_a: &[u8],
    w_b: &[u8],
    pairs: &[PackedQ8_0Pair],
    tok_off: usize,
    dst_a: &mut [f32],
    dst_b: &mut [f32],
) {
    use std::arch::aarch64::*;
    let nb = pairs[0].d0.len();
    let zero = vdupq_n_s32(0);
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    let mut q_ptrs = [std::ptr::null::<i8>(); P];
    for p in 0..P {
        q_ptrs[p] = pairs[p].qs.as_ptr();
    }
    let mut fa = [[0.0f32; 2]; P];
    let mut fb = [[0.0f32; 2]; P];

    for b in 0..nb {
        let ba = ptr_a.add(b * 34);
        let bb = ptr_b.add(b * 34);
        if b + 4 < nb {
            aarch64_prfm(ba.add(136));
            aarch64_prfm(bb.add(136));
        }
        let da_w = read_f16_le(std::slice::from_raw_parts(ba, 2));
        let db_w = read_f16_le(std::slice::from_raw_parts(bb, 2));

        let ra0 = vreinterpretq_u64_s8(vld1q_s8(ba.add(2) as *const i8));
        let ra1 = vreinterpretq_u64_s8(vld1q_s8(ba.add(18) as *const i8));
        let rb0 = vreinterpretq_u64_s8(vld1q_s8(bb.add(2) as *const i8));
        let rb1 = vreinterpretq_u64_s8(vld1q_s8(bb.add(18) as *const i8));

        let w0 = vreinterpretq_s8_u64(vzip1q_u64(ra0, rb0));
        let w1 = vreinterpretq_s8_u64(vzip2q_u64(ra0, rb0));
        let w2 = vreinterpretq_s8_u64(vzip1q_u64(ra1, rb1));
        let w3 = vreinterpretq_s8_u64(vzip2q_u64(ra1, rb1));

        let off = b * 64;
        for p in 0..P {
            let xp = q_ptrs[p].add(off);
            let mut d = aarch64_smmla(zero, w0, vld1q_s8(xp));
            d = aarch64_smmla(d, w1, vld1q_s8(xp.add(16)));
            d = aarch64_smmla(d, w2, vld1q_s8(xp.add(32)));
            d = aarch64_smmla(d, w3, vld1q_s8(xp.add(48)));
            let mut lanes = [0i32; 4];
            vst1q_s32(lanes.as_mut_ptr(), d);
            let xd0 = *pairs[p].d0.get_unchecked(b);
            let xd1 = *pairs[p].d1.get_unchecked(b);
            fa[p][0] += (da_w * xd0) * (lanes[0] as f32);
            fa[p][1] += (da_w * xd1) * (lanes[1] as f32);
            fb[p][0] += (db_w * xd0) * (lanes[2] as f32);
            fb[p][1] += (db_w * xd1) * (lanes[3] as f32);
        }
    }

    let n = dst_a.len();
    for p in 0..P {
        let t0 = tok_off + p * 2;
        if t0 < n {
            dst_a[t0] = fa[p][0];
            dst_b[t0] = fb[p][0];
        }
        if t0 + 1 < n {
            dst_a[t0 + 1] = fa[p][1];
            dst_b[t0 + 1] = fb[p][1];
        }
    }
}

/// ARMv9.2 `smmla` 2-row × `2*P`-token `Q4_0` kernel.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn i8mm_q4_0_2x2p<const P: usize>(
    w_a: &[u8],
    w_b: &[u8],
    pairs: &[PackedQ8_0Pair],
    tok_off: usize,
    dst_a: &mut [f32],
    dst_b: &mut [f32],
) {
    use std::arch::aarch64::*;
    let nb = pairs[0].d0.len();
    let mask = vdupq_n_u8(0x0F);
    let v8 = vdupq_n_s8(8);
    let zero = vdupq_n_s32(0);
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    let mut q_ptrs = [std::ptr::null::<i8>(); P];
    for p in 0..P {
        q_ptrs[p] = pairs[p].qs.as_ptr();
    }
    let mut fa = [[0.0f32; 2]; P];
    let mut fb = [[0.0f32; 2]; P];

    for b in 0..nb {
        let ba = ptr_a.add(b * 18);
        let bb = ptr_b.add(b * 18);
        let da_w = read_f16_le(std::slice::from_raw_parts(ba, 2));
        let db_w = read_f16_le(std::slice::from_raw_parts(bb, 2));

        let ra = vld1q_u8(ba.add(2));
        let rb = vld1q_u8(bb.add(2));
        let loa = vreinterpretq_u64_s8(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(ra, mask)), v8));
        let hia = vreinterpretq_u64_s8(vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(ra)), v8));
        let lob = vreinterpretq_u64_s8(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(rb, mask)), v8));
        let hib = vreinterpretq_u64_s8(vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(rb)), v8));

        let w0 = vreinterpretq_s8_u64(vzip1q_u64(loa, lob));
        let w1 = vreinterpretq_s8_u64(vzip2q_u64(loa, lob));
        let w2 = vreinterpretq_s8_u64(vzip1q_u64(hia, hib));
        let w3 = vreinterpretq_s8_u64(vzip2q_u64(hia, hib));

        let off = b * 64;
        for p in 0..P {
            let xp = q_ptrs[p].add(off);
            let mut d = aarch64_smmla(zero, w0, vld1q_s8(xp));
            d = aarch64_smmla(d, w1, vld1q_s8(xp.add(16)));
            d = aarch64_smmla(d, w2, vld1q_s8(xp.add(32)));
            d = aarch64_smmla(d, w3, vld1q_s8(xp.add(48)));
            let mut lanes = [0i32; 4];
            vst1q_s32(lanes.as_mut_ptr(), d);
            let xd0 = *pairs[p].d0.get_unchecked(b);
            let xd1 = *pairs[p].d1.get_unchecked(b);
            fa[p][0] += (da_w * xd0) * (lanes[0] as f32);
            fa[p][1] += (da_w * xd1) * (lanes[1] as f32);
            fb[p][0] += (db_w * xd0) * (lanes[2] as f32);
            fb[p][1] += (db_w * xd1) * (lanes[3] as f32);
        }
    }

    let n = dst_a.len();
    for p in 0..P {
        let t0 = tok_off + p * 2;
        if t0 < n {
            dst_a[t0] = fa[p][0];
            dst_b[t0] = fb[p][0];
        }
        if t0 + 1 < n {
            dst_a[t0 + 1] = fa[p][1];
            dst_b[t0 + 1] = fb[p][1];
        }
    }
}

/// ARMv9.2 `smmla` 2-row × `2*P`-token `IQ4_NL` kernel (Inkling-2 MoE down-projection!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn i8mm_iq4_nl_2x2p<const P: usize>(
    w_a: &[u8],
    w_b: &[u8],
    pairs: &[PackedQ8_0Pair],
    tok_off: usize,
    dst_a: &mut [f32],
    dst_b: &mut [f32],
) {
    use std::arch::aarch64::*;
    let nb = pairs[0].d0.len();
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    let mut q_ptrs = [std::ptr::null::<i8>(); P];
    for p in 0..P {
        q_ptrs[p] = pairs[p].qs.as_ptr();
    }
    let mut fa = [[0.0f32; 2]; P];
    let mut fb = [[0.0f32; 2]; P];

    for b in 0..nb {
        let ba = ptr_a.add(b * 18);
        let bb = ptr_b.add(b * 18);
        let da_w = read_f16_le(std::slice::from_raw_parts(ba, 2));
        let db_w = read_f16_le(std::slice::from_raw_parts(bb, 2));

        let ra = vld1q_u8(ba.add(2));
        let rb = vld1q_u8(bb.add(2));
        let loa = vreinterpretq_u64_s8(vqtbl1q_s8(lut, vandq_u8(ra, mask)));
        let hia = vreinterpretq_u64_s8(vqtbl1q_s8(lut, vshrq_n_u8::<4>(ra)));
        let lob = vreinterpretq_u64_s8(vqtbl1q_s8(lut, vandq_u8(rb, mask)));
        let hib = vreinterpretq_u64_s8(vqtbl1q_s8(lut, vshrq_n_u8::<4>(rb)));

        let w0 = vreinterpretq_s8_u64(vzip1q_u64(loa, lob));
        let w1 = vreinterpretq_s8_u64(vzip2q_u64(loa, lob));
        let w2 = vreinterpretq_s8_u64(vzip1q_u64(hia, hib));
        let w3 = vreinterpretq_s8_u64(vzip2q_u64(hia, hib));

        let off = b * 64;
        for p in 0..P {
            let xp = q_ptrs[p].add(off);
            let mut d = aarch64_smmla(zero, w0, vld1q_s8(xp));
            d = aarch64_smmla(d, w1, vld1q_s8(xp.add(16)));
            d = aarch64_smmla(d, w2, vld1q_s8(xp.add(32)));
            d = aarch64_smmla(d, w3, vld1q_s8(xp.add(48)));
            let mut lanes = [0i32; 4];
            vst1q_s32(lanes.as_mut_ptr(), d);
            let xd0 = *pairs[p].d0.get_unchecked(b);
            let xd1 = *pairs[p].d1.get_unchecked(b);
            fa[p][0] += (da_w * xd0) * (lanes[0] as f32);
            fa[p][1] += (da_w * xd1) * (lanes[1] as f32);
            fb[p][0] += (db_w * xd0) * (lanes[2] as f32);
            fb[p][1] += (db_w * xd1) * (lanes[3] as f32);
        }
    }

    let n = dst_a.len();
    for p in 0..P {
        let t0 = tok_off + p * 2;
        if t0 < n {
            dst_a[t0] = fa[p][0];
            dst_b[t0] = fb[p][0];
        }
        if t0 + 1 < n {
            dst_a[t0 + 1] = fa[p][1];
            dst_b[t0 + 1] = fb[p][1];
        }
    }
}

/// ARMv9.2 `smmla` 2-row × `2*P`-token `Q2_0` kernel (64 weights/block = 2×`BlockQ8_0`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn i8mm_q2_0_2x2p<const P: usize>(
    w_a: &[u8],
    w_b: &[u8],
    pairs: &[PackedQ8_0Pair],
    tok_off: usize,
    dst_a: &mut [f32],
    dst_b: &mut [f32],
) {
    use std::arch::aarch64::*;
    let nb64 = w_a.len() / 18;
    let zero = vdupq_n_s32(0);
    let mask3 = vdupq_n_u8(0x03);
    let one = vdupq_n_s8(1);
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    let mut q_ptrs = [std::ptr::null::<i8>(); P];
    for p in 0..P {
        q_ptrs[p] = pairs[p].qs.as_ptr();
    }
    let mut fa = [[0.0f32; 2]; P];
    let mut fb = [[0.0f32; 2]; P];

    for bi in 0..nb64 {
        let ba = ptr_a.add(bi * 18);
        let bb = ptr_b.add(bi * 18);
        let da_w = read_f16_le(std::slice::from_raw_parts(ba, 2));
        let db_w = read_f16_le(std::slice::from_raw_parts(bb, 2));

        let ra = vld1q_u8(ba.add(2));
        let a0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(ra, mask3)), one);
        let a1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(ra), mask3)), one);
        let a2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(ra), mask3)), one);
        let a3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(ra)), one);
        let za01_lo = vreinterpretq_s16_s8(vzip1q_s8(a0, a1));
        let za23_lo = vreinterpretq_s16_s8(vzip1q_s8(a2, a3));
        let qa0 = vreinterpretq_u64_s16(vzip1q_s16(za01_lo, za23_lo));
        let qa1 = vreinterpretq_u64_s16(vzip2q_s16(za01_lo, za23_lo));
        let za01_hi = vreinterpretq_s16_s8(vzip2q_s8(a0, a1));
        let za23_hi = vreinterpretq_s16_s8(vzip2q_s8(a2, a3));
        let qa2 = vreinterpretq_u64_s16(vzip1q_s16(za01_hi, za23_hi));
        let qa3 = vreinterpretq_u64_s16(vzip2q_s16(za01_hi, za23_hi));

        let rb = vld1q_u8(bb.add(2));
        let b0v = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(rb, mask3)), one);
        let b1v = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(rb), mask3)), one);
        let b2v = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(rb), mask3)), one);
        let b3v = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(rb)), one);
        let zb01_lo = vreinterpretq_s16_s8(vzip1q_s8(b0v, b1v));
        let zb23_lo = vreinterpretq_s16_s8(vzip1q_s8(b2v, b3v));
        let qb0 = vreinterpretq_u64_s16(vzip1q_s16(zb01_lo, zb23_lo));
        let qb1 = vreinterpretq_u64_s16(vzip2q_s16(zb01_lo, zb23_lo));
        let zb01_hi = vreinterpretq_s16_s8(vzip2q_s8(b0v, b1v));
        let zb23_hi = vreinterpretq_s16_s8(vzip2q_s8(b2v, b3v));
        let qb2 = vreinterpretq_u64_s16(vzip1q_s16(zb01_hi, zb23_hi));
        let qb3 = vreinterpretq_u64_s16(vzip2q_s16(zb01_hi, zb23_hi));

        let blk0 = bi * 2;
        let blk1 = blk0 + 1;
        // First 32 elements (blk0)
        {
            let w0 = vreinterpretq_s8_u64(vzip1q_u64(qa0, qb0));
            let w1 = vreinterpretq_s8_u64(vzip2q_u64(qa0, qb0));
            let w2 = vreinterpretq_s8_u64(vzip1q_u64(qa1, qb1));
            let w3 = vreinterpretq_s8_u64(vzip2q_u64(qa1, qb1));
            let off = blk0 * 64;
            for p in 0..P {
                let xp = q_ptrs[p].add(off);
                let mut d = aarch64_smmla(zero, w0, vld1q_s8(xp));
                d = aarch64_smmla(d, w1, vld1q_s8(xp.add(16)));
                d = aarch64_smmla(d, w2, vld1q_s8(xp.add(32)));
                d = aarch64_smmla(d, w3, vld1q_s8(xp.add(48)));
                let mut lanes = [0i32; 4];
                vst1q_s32(lanes.as_mut_ptr(), d);
                let xd0 = *pairs[p].d0.get_unchecked(blk0);
                let xd1 = *pairs[p].d1.get_unchecked(blk0);
                fa[p][0] += (da_w * xd0) * (lanes[0] as f32);
                fa[p][1] += (da_w * xd1) * (lanes[1] as f32);
                fb[p][0] += (db_w * xd0) * (lanes[2] as f32);
                fb[p][1] += (db_w * xd1) * (lanes[3] as f32);
            }
        }
        // Second 32 elements (blk1)
        {
            let w0 = vreinterpretq_s8_u64(vzip1q_u64(qa2, qb2));
            let w1 = vreinterpretq_s8_u64(vzip2q_u64(qa2, qb2));
            let w2 = vreinterpretq_s8_u64(vzip1q_u64(qa3, qb3));
            let w3 = vreinterpretq_s8_u64(vzip2q_u64(qa3, qb3));
            let off = blk1 * 64;
            for p in 0..P {
                let xp = q_ptrs[p].add(off);
                let mut d = aarch64_smmla(zero, w0, vld1q_s8(xp));
                d = aarch64_smmla(d, w1, vld1q_s8(xp.add(16)));
                d = aarch64_smmla(d, w2, vld1q_s8(xp.add(32)));
                d = aarch64_smmla(d, w3, vld1q_s8(xp.add(48)));
                let mut lanes = [0i32; 4];
                vst1q_s32(lanes.as_mut_ptr(), d);
                let xd0 = *pairs[p].d0.get_unchecked(blk1);
                let xd1 = *pairs[p].d1.get_unchecked(blk1);
                fa[p][0] += (da_w * xd0) * (lanes[0] as f32);
                fa[p][1] += (da_w * xd1) * (lanes[1] as f32);
                fb[p][0] += (db_w * xd0) * (lanes[2] as f32);
                fb[p][1] += (db_w * xd1) * (lanes[3] as f32);
            }
        }
    }

    let n = dst_a.len();
    for p in 0..P {
        let t0 = tok_off + p * 2;
        if t0 < n {
            dst_a[t0] = fa[p][0];
            dst_b[t0] = fb[p][0];
        }
        if t0 + 1 < n {
            dst_a[t0 + 1] = fa[p][1];
            dst_b[t0 + 1] = fb[p][1];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq2_xs_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let bits: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit_mask = vld1q_u8(bits.as_ptr());
    let mut acc_f = vdupq_n_f32(0.0);
    for (blk, xb) in w_row.chunks_exact(74).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d * 0.125;
        let qs_ptr = blk.as_ptr().add(2);
        let scales = blk.as_ptr().add(66);
        let mut acc = vdupq_n_s32(0);
        for ib32 in 0..8 {
            let sc_b = *scales.add(ib32);
            let sc0 = 1 + 2 * (sc_b & 0x0F) as i32;
            let sc1 = 1 + 2 * (sc_b >> 4) as i32;
            let qp = qs_ptr.add(ib32 * 8) as *const u16;
            let q0 = std::ptr::read_unaligned(qp) as usize;
            let q1 = std::ptr::read_unaligned(qp.add(1)) as usize;
            let q2 = std::ptr::read_unaligned(qp.add(2)) as usize;
            let q3 = std::ptr::read_unaligned(qp.add(3)) as usize;
            let g01 = [*IQ2XS_GRID.get_unchecked(q0 & 511), *IQ2XS_GRID.get_unchecked(q1 & 511)];
            let g23 = [*IQ2XS_GRID.get_unchecked(q2 & 511), *IQ2XS_GRID.get_unchecked(q3 & 511)];
            let gv0 = vreinterpretq_s8_u64(vld1q_u64(g01.as_ptr()));
            let gv1 = vreinterpretq_s8_u64(vld1q_u64(g23.as_ptr()));
            let xp = xb.qs.as_ptr().add(ib32 * 32);
            let x0 = neon_apply_signs_16(
                vld1q_s8(xp),
                *KSIGNS_IQ2XS.get_unchecked(q0 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q1 >> 9),
                bit_mask,
            );
            let x1 = neon_apply_signs_16(
                vld1q_s8(xp.add(16)),
                *KSIGNS_IQ2XS.get_unchecked(q2 >> 9),
                *KSIGNS_IQ2XS.get_unchecked(q3 >> 9),
                bit_mask,
            );
            acc = vmlaq_s32(acc, vdotq_s32(vdupq_n_s32(0), gv0, x0), vdupq_n_s32(sc0));
            acc = vmlaq_s32(acc, vdotq_s32(vdupq_n_s32(0), gv1, x1), vdupq_n_s32(sc1));
        }
        acc_f = vfmaq_f32(acc_f, vdupq_n_f32(d), vcvtq_f32_s32(acc));
    }
    vaddvq_f32(acc_f)
}



/// 2-row dual-accumulator ARM64 `dotprod` `IQ2_XS × Q8_K` kernel (Muse Glimmer w9216-IQ2_XS on phones!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq2_xs_q8_k_pair(w_a: &[u8], w_b: &[u8], xq: &[BlockQ8K]) -> (f32, f32) {
    use std::arch::aarch64::*;
    let bits: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit_mask = vld1q_u8(bits.as_ptr());
    let zero = vdupq_n_s32(0);
    let mut acc_fa = vdupq_n_f32(0.0);
    let mut acc_fb = vdupq_n_f32(0.0);
    let nb = xq.len();
    let ptr_a = w_a.as_ptr();
    let ptr_b = w_b.as_ptr();

    for b in 0..nb {
        let ba = ptr_a.add(b * 74);
        let bb = ptr_b.add(b * 74);
        let xb = xq.get_unchecked(b);
        let da = read_f16_le(std::slice::from_raw_parts(ba, 2)) * xb.d * 0.125;
        let db = read_f16_le(std::slice::from_raw_parts(bb, 2)) * xb.d * 0.125;
        let qsa = ba.add(2);
        let scalesa = ba.add(66);
        let qsb = bb.add(2);
        let scalesb = bb.add(66);

        let mut acc_a0 = zero;
        let mut acc_a1 = zero;
        let mut acc_b0 = zero;
        let mut acc_b1 = zero;
        for ib32 in 0..8 {
            let xp = xb.qs.as_ptr().add(ib32 * 32);
            let xv0 = vld1q_s8(xp);
            let xv1 = vld1q_s8(xp.add(16));
            let xv0_neg = vnegq_s8(xv0);
            let xv1_neg = vnegq_s8(xv1);

            // Row A
            let sca = *scalesa.add(ib32);
            let qpa = qsa.add(ib32 * 8) as *const u16;
            let qa0 = std::ptr::read_unaligned(qpa) as usize;
            let qa1 = std::ptr::read_unaligned(qpa.add(1)) as usize;
            let qa2 = std::ptr::read_unaligned(qpa.add(2)) as usize;
            let qa3 = std::ptr::read_unaligned(qpa.add(3)) as usize;
            let gva0 = vreinterpretq_s8_u64(vcombine_u64(
                vcreate_u64(*IQ2XS_GRID.get_unchecked(qa0 & 511)),
                vcreate_u64(*IQ2XS_GRID.get_unchecked(qa1 & 511)),
            ));
            let gva1 = vreinterpretq_s8_u64(vcombine_u64(
                vcreate_u64(*IQ2XS_GRID.get_unchecked(qa2 & 511)),
                vcreate_u64(*IQ2XS_GRID.get_unchecked(qa3 & 511)),
            ));
            let ma0 = vtstq_u8(
                vcombine_u8(
                    vdup_n_u8(*KSIGNS_IQ2XS.get_unchecked(qa0 >> 9)),
                    vdup_n_u8(*KSIGNS_IQ2XS.get_unchecked(qa1 >> 9)),
                ),
                bit_mask,
            );
            let ma1 = vtstq_u8(
                vcombine_u8(
                    vdup_n_u8(*KSIGNS_IQ2XS.get_unchecked(qa2 >> 9)),
                    vdup_n_u8(*KSIGNS_IQ2XS.get_unchecked(qa3 >> 9)),
                ),
                bit_mask,
            );
            acc_a0 = vmlaq_s32(acc_a0, vdotq_s32(zero, gva0, vbslq_s8(ma0, xv0_neg, xv0)), vdupq_n_s32(1 + 2 * (sca & 0x0F) as i32));
            acc_a1 = vmlaq_s32(acc_a1, vdotq_s32(zero, gva1, vbslq_s8(ma1, xv1_neg, xv1)), vdupq_n_s32(1 + 2 * (sca >> 4) as i32));

            // Row B
            let scb = *scalesb.add(ib32);
            let qpb = qsb.add(ib32 * 8) as *const u16;
            let qb0 = std::ptr::read_unaligned(qpb) as usize;
            let qb1 = std::ptr::read_unaligned(qpb.add(1)) as usize;
            let qb2 = std::ptr::read_unaligned(qpb.add(2)) as usize;
            let qb3 = std::ptr::read_unaligned(qpb.add(3)) as usize;
            let gvb0 = vreinterpretq_s8_u64(vcombine_u64(
                vcreate_u64(*IQ2XS_GRID.get_unchecked(qb0 & 511)),
                vcreate_u64(*IQ2XS_GRID.get_unchecked(qb1 & 511)),
            ));
            let gvb1 = vreinterpretq_s8_u64(vcombine_u64(
                vcreate_u64(*IQ2XS_GRID.get_unchecked(qb2 & 511)),
                vcreate_u64(*IQ2XS_GRID.get_unchecked(qb3 & 511)),
            ));
            let mb0 = vtstq_u8(
                vcombine_u8(
                    vdup_n_u8(*KSIGNS_IQ2XS.get_unchecked(qb0 >> 9)),
                    vdup_n_u8(*KSIGNS_IQ2XS.get_unchecked(qb1 >> 9)),
                ),
                bit_mask,
            );
            let mb1 = vtstq_u8(
                vcombine_u8(
                    vdup_n_u8(*KSIGNS_IQ2XS.get_unchecked(qb2 >> 9)),
                    vdup_n_u8(*KSIGNS_IQ2XS.get_unchecked(qb3 >> 9)),
                ),
                bit_mask,
            );
            acc_b0 = vmlaq_s32(acc_b0, vdotq_s32(zero, gvb0, vbslq_s8(mb0, xv0_neg, xv0)), vdupq_n_s32(1 + 2 * (scb & 0x0F) as i32));
            acc_b1 = vmlaq_s32(acc_b1, vdotq_s32(zero, gvb1, vbslq_s8(mb1, xv1_neg, xv1)), vdupq_n_s32(1 + 2 * (scb >> 4) as i32));
        }
        acc_fa = vfmaq_f32(acc_fa, vdupq_n_f32(da), vcvtq_f32_s32(vaddq_s32(acc_a0, acc_a1)));
        acc_fb = vfmaq_f32(acc_fb, vdupq_n_f32(db), vcvtq_f32_s32(vaddq_s32(acc_b0, acc_b1)));
    }
    (vaddvq_f32(acc_fa), vaddvq_f32(acc_fb))
}

/// Fused 16-token batched prefill kernel for `IQ2_XS` on ARM64 `dotprod`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_iq2_xs_row(w_row: &[u8], xq: &[Vec<BlockQ8K>], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let batch = xq.len();
    if batch == 0 {
        return;
    }
    let nb = xq[0].len();
    let bits: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit_mask = vld1q_u8(bits.as_ptr());
    let zero = vdupq_n_s32(0);
    let base_ptr = w_row.as_ptr();
    let b_cap = batch.min(16);

    let mut acc_f = [vdupq_n_f32(0.0); 16];
    let mut acc_i = [zero; 16];

    for b in 0..nb {
        let blk = base_ptr.add(b * 74);
        let d_w = read_f16_le(std::slice::from_raw_parts(blk, 2)) * 0.125;
        let qs_ptr = blk.add(2);
        let scales = blk.add(66);

        for t in 0..b_cap {
            acc_i[t] = zero;
        }
        for ib32 in 0..8 {
            let sc_b = *scales.add(ib32);
            let vsc0 = vdupq_n_s32(1 + 2 * (sc_b & 0x0F) as i32);
            let vsc1 = vdupq_n_s32(1 + 2 * (sc_b >> 4) as i32);
            let qp = qs_ptr.add(ib32 * 8) as *const u16;
            let q0 = std::ptr::read_unaligned(qp) as usize;
            let q1 = std::ptr::read_unaligned(qp.add(1)) as usize;
            let q2 = std::ptr::read_unaligned(qp.add(2)) as usize;
            let q3 = std::ptr::read_unaligned(qp.add(3)) as usize;

            let gv0 = vreinterpretq_s8_u64(vcombine_u64(
                vcreate_u64(*IQ2XS_GRID.get_unchecked(q0 & 511)),
                vcreate_u64(*IQ2XS_GRID.get_unchecked(q1 & 511)),
            ));
            let gv1 = vreinterpretq_s8_u64(vcombine_u64(
                vcreate_u64(*IQ2XS_GRID.get_unchecked(q2 & 511)),
                vcreate_u64(*IQ2XS_GRID.get_unchecked(q3 & 511)),
            ));
            let m0 = vtstq_u8(
                vcombine_u8(
                    vdup_n_u8(*KSIGNS_IQ2XS.get_unchecked(q0 >> 9)),
                    vdup_n_u8(*KSIGNS_IQ2XS.get_unchecked(q1 >> 9)),
                ),
                bit_mask,
            );
            let m1 = vtstq_u8(
                vcombine_u8(
                    vdup_n_u8(*KSIGNS_IQ2XS.get_unchecked(q2 >> 9)),
                    vdup_n_u8(*KSIGNS_IQ2XS.get_unchecked(q3 >> 9)),
                ),
                bit_mask,
            );
            let g0_signed = vbslq_s8(m0, vnegq_s8(gv0), gv0);
            let g1_signed = vbslq_s8(m1, vnegq_s8(gv1), gv1);

            for t in 0..b_cap {
                let xp = xq.get_unchecked(t).get_unchecked(b).qs.as_ptr().add(ib32 * 32);
                acc_i[t] = vmlaq_s32(acc_i[t], vdotq_s32(zero, g0_signed, vld1q_s8(xp)), vsc0);
                acc_i[t] = vmlaq_s32(acc_i[t], vdotq_s32(zero, g1_signed, vld1q_s8(xp.add(16))), vsc1);
            }
        }
        for t in 0..b_cap {
            let d = d_w * xq.get_unchecked(t).get_unchecked(b).d;
            acc_f[t] = vfmaq_f32(acc_f[t], vdupq_n_f32(d), vcvtq_f32_s32(acc_i[t]));
        }
    }
    for t in 0..b_cap {
        dst[t] = vaddvq_f32(acc_f[t]);
    }
    for t in b_cap..batch {
        dst[t] = neon_dotprod_vec_dot_iq2_xs_q8_k(w_row, &xq[t]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq3_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let bits: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit_mask = vld1q_u8(bits.as_ptr());
    let mut acc_f = vdupq_n_f32(0.0);
    for (blk, xb) in w_row.chunks_exact(110).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let qs_all = blk.as_ptr().add(2);
        let qh_all = blk.as_ptr().add(66);
        let signs_all = blk.as_ptr().add(74);
        let scales = blk.as_ptr().add(106);
        let mut acc = vdupq_n_s32(0);
        for ib32 in 0..8 {
            let sc_b = *scales.add(ib32 >> 1);
            let sc = if (ib32 & 1) == 0 {
                1 + 2 * (sc_b & 0x0F) as i32
            } else {
                1 + 2 * (sc_b >> 4) as i32
            };
            let qp = qs_all.add(ib32 * 8);
            let sp = signs_all.add(ib32 * 4);
            let qhb = *qh_all.add(ib32) as usize;
            let xp = xb.qs.as_ptr().add(ib32 * 32);

            let g03 = [
                *IQ3S_GRID.get_unchecked((*qp as usize) | ((qhb << 8) & 256)),
                *IQ3S_GRID.get_unchecked((*qp.add(1) as usize) | ((qhb << 7) & 256)),
                *IQ3S_GRID.get_unchecked((*qp.add(2) as usize) | ((qhb << 6) & 256)),
                *IQ3S_GRID.get_unchecked((*qp.add(3) as usize) | ((qhb << 5) & 256)),
            ];
            let g47 = [
                *IQ3S_GRID.get_unchecked((*qp.add(4) as usize) | ((qhb << 4) & 256)),
                *IQ3S_GRID.get_unchecked((*qp.add(5) as usize) | ((qhb << 3) & 256)),
                *IQ3S_GRID.get_unchecked((*qp.add(6) as usize) | ((qhb << 2) & 256)),
                *IQ3S_GRID.get_unchecked((*qp.add(7) as usize) | ((qhb << 1) & 256)),
            ];
            let gv0 = vreinterpretq_s8_u32(vld1q_u32(g03.as_ptr()));
            let gv1 = vreinterpretq_s8_u32(vld1q_u32(g47.as_ptr()));
            let x0 = neon_apply_signs_16(vld1q_s8(xp), *sp, *sp.add(1), bit_mask);
            let x1 = neon_apply_signs_16(vld1q_s8(xp.add(16)), *sp.add(2), *sp.add(3), bit_mask);
            let p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), gv0, x0), gv1, x1);
            acc = vmlaq_s32(acc, p, vdupq_n_s32(sc));
        }
        acc_f = vfmaq_f32(acc_f, vdupq_n_f32(d), vcvtq_f32_s32(acc));
    }
    vaddvq_f32(acc_f)
}

// ============================================================================
// Inkling-2-Mini GSQ-RCO quant kernels: Q2_0, IQ4_NL, IQ4_XS, IQ2_XXS, IQ1_S, IQ1_M
// ============================================================================

#[inline]
pub fn vec_dot_q2_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_q2_0_q8_0(w_row, xq) };
        }
    }
    let mut sumf = 0.0f32;
    for (blk, x2) in w_row.chunks_exact(18).zip(xq.chunks_exact(2)) {
        let d_w = read_f16_le(&blk[0..2]);
        let qs = &blk[2..18];
        let mut s0 = 0i32;
        for b in 0..8 {
            let byte = qs[b];
            let x = &x2[0].qs[b * 4..b * 4 + 4];
            s0 += ((byte & 3) as i32 - 1) * (x[0] as i32)
                + (((byte >> 2) & 3) as i32 - 1) * (x[1] as i32)
                + (((byte >> 4) & 3) as i32 - 1) * (x[2] as i32)
                + (((byte >> 6) & 3) as i32 - 1) * (x[3] as i32);
        }
        let mut s1 = 0i32;
        for b in 0..8 {
            let byte = qs[8 + b];
            let x = &x2[1].qs[b * 4..b * 4 + 4];
            s1 += ((byte & 3) as i32 - 1) * (x[0] as i32)
                + (((byte >> 2) & 3) as i32 - 1) * (x[1] as i32)
                + (((byte >> 4) & 3) as i32 - 1) * (x[2] as i32)
                + (((byte >> 6) & 3) as i32 - 1) * (x[3] as i32);
        }
        sumf += d_w * (x2[0].d * (s0 as f32) + x2[1].d * (s1 as f32));
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_q2_0_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let mask3 = vdupq_n_u8(0x03);
    let one = vdupq_n_s8(1);
    let mut sumf = 0.0f32;
    for (blk, x2) in w_row.chunks_exact(18).zip(xq.chunks_exact(2)) {
        let d_w = read_f16_le(&blk[0..2]);
        let raw = vld1q_u8(blk.as_ptr().add(2));
        let v0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask3)), one);
        let v1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(raw), mask3)), one);
        let v2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(raw), mask3)), one);
        let v3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(raw)), one);

        let z01_lo = vreinterpretq_s16_s8(vzip1q_s8(v0, v1));
        let z23_lo = vreinterpretq_s16_s8(vzip1q_s8(v2, v3));
        let q0 = vreinterpretq_s8_s16(vzip1q_s16(z01_lo, z23_lo));
        let q1 = vreinterpretq_s8_s16(vzip2q_s16(z01_lo, z23_lo));

        let z01_hi = vreinterpretq_s16_s8(vzip2q_s8(v0, v1));
        let z23_hi = vreinterpretq_s16_s8(vzip2q_s8(v2, v3));
        let q2 = vreinterpretq_s8_s16(vzip1q_s16(z01_hi, z23_hi));
        let q3 = vreinterpretq_s8_s16(vzip2q_s16(z01_hi, z23_hi));

        let x0p = x2[0].qs.as_ptr();
        let a0 = vdotq_s32(vdotq_s32(zero, q0, vld1q_s8(x0p)), q1, vld1q_s8(x0p.add(16)));
        let x1p = x2[1].qs.as_ptr();
        let a1 = vdotq_s32(vdotq_s32(zero, q2, vld1q_s8(x1p)), q3, vld1q_s8(x1p.add(16)));
        sumf += d_w * (x2[0].d * (vaddvq_s32(a0) as f32) + x2[1].d * (vaddvq_s32(a1) as f32));
    }
    sumf
}

#[inline]
pub fn vec_dot_q5_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_q5_k_q8_k(w_row, xq) };
        }
    }
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(176).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let dmin = read_f16_le(&blk[2..4]) * xb.d;
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut isum = 0i32;
        let mut msum = 0i32;
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for c in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            msum += (m1 as i32) * (xb.bsums[is * 2] as i32 + xb.bsums[is * 2 + 1] as i32)
                + (m2 as i32) * (xb.bsums[(is + 1) * 2] as i32 + xb.bsums[(is + 1) * 2 + 1] as i32);
            let q = &qs[c * 32..(c + 1) * 32];
            let base = c * 64;
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                let hi1 = if (qh[l] & u1) != 0 { 16i32 } else { 0 };
                let hi2 = if (qh[l] & u2) != 0 { 16i32 } else { 0 };
                s1 += ((q[l] & 0x0F) as i32 + hi1) * (xb.qs[base + l] as i32);
                s2 += ((q[l] >> 4) as i32 + hi2) * (xb.qs[base + 32 + l] as i32);
            }
            isum += (sc1 as i32) * s1 + (sc2 as i32) * s2;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        sumf += d * (isum as f32) - dmin * (msum as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_q5_k_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let mask_lo = vdupq_n_u8(0x0F);
    let bit16 = vdupq_n_u8(16);
    let zero = vdupq_n_s32(0);
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(176).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let dmin = read_f16_le(&blk[2..4]) * xb.d;
        let scales = &blk[4..16];
        let qh0 = vld1q_u8(blk.as_ptr().add(16));
        let qh1 = vld1q_u8(blk.as_ptr().add(32));
        let qs = blk.as_ptr().add(48);
        let mut acc = zero;
        let mut msum = 0i32;
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for c in 0..4usize {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            msum += (m1 as i32) * (xb.bsums[is * 2] as i32 + xb.bsums[is * 2 + 1] as i32)
                + (m2 as i32) * (xb.bsums[(is + 1) * 2] as i32 + xb.bsums[(is + 1) * 2 + 1] as i32);
            let raw0 = vld1q_u8(qs.add(c * 32));
            let raw1 = vld1q_u8(qs.add(c * 32 + 16));
            let vu1 = vdupq_n_u8(u1);
            let vu2 = vdupq_n_u8(u2);
            let lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw0, mask_lo), vandq_u8(vtstq_u8(qh0, vu1), bit16)));
            let lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw1, mask_lo), vandq_u8(vtstq_u8(qh1, vu1), bit16)));
            let hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(raw0), vandq_u8(vtstq_u8(qh0, vu2), bit16)));
            let hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(raw1), vandq_u8(vtstq_u8(qh1, vu2), bit16)));
            let xp = xb.qs.as_ptr().add(c * 64);
            let p1 = vdotq_s32(vdotq_s32(zero, lo0, vld1q_s8(xp)), lo1, vld1q_s8(xp.add(16)));
            let p2 = vdotq_s32(vdotq_s32(zero, hi0, vld1q_s8(xp.add(32))), hi1, vld1q_s8(xp.add(48)));
            acc = vmlaq_s32(acc, p1, vdupq_n_s32(sc1 as i32));
            acc = vmlaq_s32(acc, p2, vdupq_n_s32(sc2 as i32));
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        sumf += d * (vaddvq_s32(acc) as f32) - dmin * (msum as f32);
    }
    sumf
}

/// Fused Inkling-2 MoE Pass 1: compute all `k_used` experts' `gate_up` + `SITU(gate, up)` in ONE thread-pool barrier!
#[allow(clippy::too_many_arguments)]
pub fn moe_inkling2_gate_up_situ(
    gu_type: GgmlType,
    w_all: &[u8],
    expert_bytes: usize,
    row_bytes: usize,
    n_ff: usize,
    top_idx: &[usize],
    gu_scales: Option<&[f32]>,
    x: &[f32],
    q8_0: &[BlockQ8_0],
    q8_k: &[BlockQ8K],
    beta: f32,
    linear_beta: f32,
    situ_all: &mut [f32],
) {
    let k_used = top_idx.len();
    let total = k_used * n_ff;
    let inv_beta = 1.0 / beta;
    let inv_lb = if linear_beta > 0.0 { 1.0 / linear_beta } else { 0.0 };
    let ps = SyncMutPtr(situ_all.as_mut_ptr());

    #[cfg(target_arch = "aarch64")]
    let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

    pool::parallel_for_range(total, 64, 1, |start, end| {
        for idx in start..end {
            let j = idx / n_ff;
            let r = idx - j * n_ff;
            let e = top_idx[j];
            let base = e * expert_bytes;
            let rg = &w_all[base + r * row_bytes..base + (r + 1) * row_bytes];
            let ru = &w_all[base + (n_ff + r) * row_bytes..base + (n_ff + r + 1) * row_bytes];
            let (mut g, mut u) = {
                #[cfg(target_arch = "aarch64")]
                {
                    if has_dotprod {
                        match gu_type {
                            GgmlType::IQ2S => unsafe { neon_dotprod_vec_dot_iq2_s_q8_k_pair(rg, ru, q8_k) },
                            GgmlType::IQ2XS => unsafe { neon_dotprod_vec_dot_iq2_xs_q8_k_pair(rg, ru, q8_k) },
                            GgmlType::IQ2XXS => unsafe { neon_dotprod_vec_dot_iq2_xxs_q8_k_pair(rg, ru, q8_k) },
                            GgmlType::IQ1S => unsafe { neon_dotprod_vec_dot_iq1_s_q8_k_pair(rg, ru, q8_k) },
                            GgmlType::IQ1M => unsafe { neon_dotprod_vec_dot_iq1_m_q8_k_pair(rg, ru, q8_k) },
                            _ => (
                                eval_row_prequant(gu_type, rg, x, q8_0, q8_k),
                                eval_row_prequant(gu_type, ru, x, q8_0, q8_k),
                            ),
                        }
                    } else {
                        (
                            eval_row_prequant(gu_type, rg, x, q8_0, q8_k),
                            eval_row_prequant(gu_type, ru, x, q8_0, q8_k),
                        )
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    (
                        eval_row_prequant(gu_type, rg, x, q8_0, q8_k),
                        eval_row_prequant(gu_type, ru, x, q8_0, q8_k),
                    )
                }
            };
            if let Some(sc_arr) = gu_scales {
                let sc = sc_arr[e];
                g *= sc;
                u *= sc;
            }
            let act_g = beta * (g * inv_beta).tanh() / (1.0 + (-g).exp());
            let act_u = if linear_beta > 0.0 {
                linear_beta * (u * inv_lb).tanh()
            } else {
                u
            };
            unsafe {
                *ps.ptr().add(idx) = act_g * act_u;
            }
        }
    });
}

/// Fused MoE Pass 1 for separate 3D `gate_exps` and `up_exps` banks (MiniCPM5-15B-A2.5B):
/// quantizes `x` ONCE and evaluates all `k_used * n_ff_exp` rows with `SiLU(gate) * up` in ONE barrier!
#[allow(clippy::too_many_arguments)]
pub fn moe_swiglu_gate_up(
    g_type: GgmlType,
    w_gate_all: &[u8],
    g_expert_bytes: usize,
    g_row_bytes: usize,
    u_type: GgmlType,
    w_up_all: &[u8],
    u_expert_bytes: usize,
    u_row_bytes: usize,
    n_ff_exp: usize,
    top_idx: &[usize],
    x: &[f32],
    act_cache: &mut ActivationCache,
    out_all: &mut [f32],
) {
    let k_used = top_idx.len();
    let total = k_used * n_ff_exp;
    let need_q8_0 = uses_q8_0(g_type) || uses_q8_0(u_type);
    let need_q8_k = uses_q8_k(g_type) || uses_q8_k(u_type);
    if need_q8_0 {
        quantize_row_q8_0(x, &mut act_cache.q8_0);
    }
    if need_q8_k {
        quantize_row_q8_k(x, &mut act_cache.q8_k);
    }
    let q8_0 = &act_cache.q8_0;
    let q8_k = &act_cache.q8_k;
    let po = SyncMutPtr(out_all.as_mut_ptr());

    #[cfg(target_arch = "x86_64")]
    let has_avx512 = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("f16c");
    #[cfg(target_arch = "aarch64")]
    let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

    pool::parallel_for_range(total, 64, 1, |start, end| {
        for idx in start..end {
            let j = idx / n_ff_exp;
            let r = idx - j * n_ff_exp;
            let e = top_idx[j];
            let g_off = e * g_expert_bytes + r * g_row_bytes;
            let u_off = e * u_expert_bytes + r * u_row_bytes;
            let rg = &w_gate_all[g_off..g_off + g_row_bytes];
            let ru = &w_up_all[u_off..u_off + u_row_bytes];
            let (g, u) = {
                #[cfg(target_arch = "x86_64")]
                {
                    if has_avx512 && g_type == GgmlType::Q4K && u_type == GgmlType::Q4K {
                        unsafe { avx512_vec_dot_q4_k_q8_k_pair(rg, ru, q8_k) }
                    } else {
                        (
                            eval_row_prequant(g_type, rg, x, q8_0, q8_k),
                            eval_row_prequant(u_type, ru, x, q8_0, q8_k),
                        )
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    if has_dotprod && g_type == GgmlType::Q4K && u_type == GgmlType::Q4K {
                        unsafe { neon_dotprod_vec_dot_q4_k_q8_k_pair(rg, ru, q8_k) }
                    } else if has_dotprod && g_type == GgmlType::Q6K && u_type == GgmlType::Q6K {
                        unsafe { neon_dotprod_vec_dot_q6_k_q8_k_pair(rg, ru, q8_k) }
                    } else if has_dotprod && g_type == GgmlType::Q4_0 && u_type == GgmlType::Q4_0 {
                        unsafe { neon_dotprod_vec_dot_q4_0_q8_0_pair(rg, ru, q8_0) }
                    } else {
                        (
                            eval_row_prequant(g_type, rg, x, q8_0, q8_k),
                            eval_row_prequant(u_type, ru, x, q8_0, q8_k),
                        )
                    }
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                {
                    (
                        eval_row_prequant(g_type, rg, x, q8_0, q8_k),
                        eval_row_prequant(u_type, ru, x, q8_0, q8_k),
                    )
                }
            };
            let val = (g / (1.0 + (-g).exp())) * u;
            unsafe {
                *po.ptr().add(idx) = val;
            }
        }
    });
}

/// Fused Inkling-2 MoE Pass 2: compute weighted sum across all `k_used` experts' `W_down[e]` in ONE thread-pool barrier!
#[allow(clippy::too_many_arguments)]
pub fn moe_inkling2_down_weighted_sum(
    dn_type: GgmlType,
    w_all: &[u8],
    expert_bytes: usize,
    row_bytes: usize,
    n_embd: usize,
    n_ff: usize,
    top_idx: &[usize],
    top_w: &[f32],
    situ_all: &[f32],
    q8_0_all: &[Vec<BlockQ8_0>],
    q8_k_all: &[Vec<BlockQ8K>],
    out_sum: &mut [f32],
) {
    let k_used = top_idx.len();
    let po = SyncMutPtr(out_sum.as_mut_ptr());
    #[cfg(target_arch = "x86_64")]
    let has_avx512 = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("f16c");
    #[cfg(target_arch = "aarch64")]
    let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

    pool::parallel_for_range(n_embd, 32, 2, |start, end| {
        let len = end - start;
        let out_sl = unsafe { std::slice::from_raw_parts_mut(po.ptr().add(start), len) };
        out_sl.fill(0.0);
        for j in 0..k_used {
            let e = top_idx[j];
            let ew = top_w[j];
            let x = &situ_all[j * n_ff..(j + 1) * n_ff];
            let q0 = q8_0_all.get(j).map(Vec::as_slice).unwrap_or(&[]);
            let qk = q8_k_all.get(j).map(Vec::as_slice).unwrap_or(&[]);
            let base = e * expert_bytes;
            #[cfg(target_arch = "x86_64")]
            if has_avx512 && dn_type == GgmlType::Q4K {
                let mut i = 0;
                while i + 2 <= len {
                    let s0 = base + (start + i) * row_bytes;
                    let s1 = s0 + row_bytes;
                    let (v0, v1) = unsafe {
                        avx512_vec_dot_q4_k_q8_k_pair(
                            &w_all[s0..s0 + row_bytes],
                            &w_all[s1..s1 + row_bytes],
                            qk,
                        )
                    };
                    out_sl[i] += ew * v0;
                    out_sl[i + 1] += ew * v1;
                    i += 2;
                }
                if i < len {
                    let s0 = base + (start + i) * row_bytes;
                    out_sl[i] += ew * eval_row_prequant(dn_type, &w_all[s0..s0 + row_bytes], x, q0, qk);
                }
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            if has_dotprod
                && matches!(
                    dn_type,
                    GgmlType::IQ4NL | GgmlType::Q2_0 | GgmlType::Q4K | GgmlType::Q6K | GgmlType::Q4_0
                )
            {
                let mut i = 0;
                while i + 2 <= len {
                    let s0 = base + (start + i) * row_bytes;
                    let s1 = s0 + row_bytes;
                    let (v0, v1) = match dn_type {
                        GgmlType::IQ4NL => unsafe {
                            neon_dotprod_vec_dot_iq4_nl_q8_0_pair(
                                &w_all[s0..s0 + row_bytes],
                                &w_all[s1..s1 + row_bytes],
                                q0,
                            )
                        },
                        GgmlType::Q2_0 => unsafe {
                            neon_dotprod_vec_dot_q2_0_q8_0_pair(
                                &w_all[s0..s0 + row_bytes],
                                &w_all[s1..s1 + row_bytes],
                                q0,
                            )
                        },
                        GgmlType::Q4K => unsafe {
                            neon_dotprod_vec_dot_q4_k_q8_k_pair(
                                &w_all[s0..s0 + row_bytes],
                                &w_all[s1..s1 + row_bytes],
                                qk,
                            )
                        },
                        GgmlType::Q6K => unsafe {
                            neon_dotprod_vec_dot_q6_k_q8_k_pair(
                                &w_all[s0..s0 + row_bytes],
                                &w_all[s1..s1 + row_bytes],
                                qk,
                            )
                        },
                        _ => unsafe {
                            neon_dotprod_vec_dot_q4_0_q8_0_pair(
                                &w_all[s0..s0 + row_bytes],
                                &w_all[s1..s1 + row_bytes],
                                q0,
                            )
                        },
                    };
                    out_sl[i] += ew * v0;
                    out_sl[i + 1] += ew * v1;
                    i += 2;
                }
                if i < len {
                    let s0 = base + (start + i) * row_bytes;
                    out_sl[i] += ew * eval_row_prequant(dn_type, &w_all[s0..s0 + row_bytes], x, q0, qk);
                }
                continue;
            }
            for (local_r, dst) in out_sl.iter_mut().enumerate() {
                let s = base + (start + local_r) * row_bytes;
                let row = &w_all[s..s + row_bytes];
                *dst += ew * eval_row_prequant(dn_type, row, x, q0, qk);
            }
        }
    });
}

/// Fused multi-matrix matvec sharing ONE input `x` across up to 6 weight matrices in ONE thread-pool barrier!
/// Quantizes `x` at most once (Q8_0 / Q8_K) and distributes all rows across all worker threads.
pub struct SharedMatOut<'a> {
    pub ggml_type: GgmlType,
    pub weights: &'a [u8],
    pub out: &'a mut [f32],
}

pub fn matvec_multi_same_x(
    ncols: usize,
    x: &[f32],
    ops: &mut [SharedMatOut<'_>],
    act_cache: &mut ActivationCache,
) {
    let mut need_q8_0 = false;
    let mut need_q8_k = false;
    let mut total_rows = 0usize;
    let mut rbs = [0usize; 8];
    let mut ends = [0usize; 8];
    let mut ptrs = [SyncMutPtr(std::ptr::null_mut()); 8];
    let n_ops = ops.len();
    debug_assert!(n_ops <= 8);

    for (i, op) in ops.iter_mut().enumerate() {
        need_q8_0 |= uses_q8_0(op.ggml_type);
        need_q8_k |= uses_q8_k(op.ggml_type);
        rbs[i] = (ncols / op.ggml_type.block_size()) * op.ggml_type.type_size();
        total_rows += op.out.len();
        ends[i] = total_rows;
        ptrs[i] = SyncMutPtr(op.out.as_mut_ptr());
    }
    if need_q8_0 {
        quantize_row_q8_0(x, &mut act_cache.q8_0);
    }
    if need_q8_k {
        quantize_row_q8_k(x, &mut act_cache.q8_k);
    }
    let q8_0 = &act_cache.q8_0;
    let q8_k = &act_cache.q8_k;

    pool::parallel_for_range(total_rows, 32, 2, |start, end| {
        let mut prev_end = 0usize;
        for i in 0..n_ops {
            let cur_end = ends[i];
            if start < cur_end && end > prev_end {
                let s = start.saturating_sub(prev_end);
                let e = end.min(cur_end) - prev_end;
                let out_sl = unsafe { std::slice::from_raw_parts_mut(ptrs[i].ptr().add(s), e - s) };
                eval_chunk_prequant(
                    ops[i].ggml_type,
                    ops[i].weights,
                    rbs[i],
                    s,
                    out_sl,
                    x,
                    q8_0,
                    q8_k,
                );
            }
            prev_end = cur_end;
        }
    });
}

#[inline]
pub fn vec_dot_iq4_nl_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_iq4_nl_q8_0(w_row, xq) };
        }
    }
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(18).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let qs = &blk[2..18];
        let mut s = 0i32;
        for j in 0..16 {
            let b = qs[j];
            s += (KVALUES_IQ4NL[(b & 0x0F) as usize] as i32) * (xb.qs[j] as i32)
                + (KVALUES_IQ4NL[(b >> 4) as usize] as i32) * (xb.qs[j + 16] as i32);
        }
        sumf += d * (s as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq4_nl_q8_0(w_row: &[u8], xq: &[BlockQ8_0]) -> f32 {
    use std::arch::aarch64::*;
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut acc_f = vdupq_n_f32(0.0);
    for (blk, xb) in w_row.chunks_exact(18).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let raw = vld1q_u8(blk.as_ptr().add(2));
        let lo = vqtbl1q_s8(lut, vandq_u8(raw, mask));
        let hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
        let xp = xb.qs.as_ptr();
        let acc = vdotq_s32(vdotq_s32(zero, lo, vld1q_s8(xp)), hi, vld1q_s8(xp.add(16)));
        acc_f = vfmaq_f32(acc_f, vdupq_n_f32(d), vcvtq_f32_s32(acc));
    }
    vaddvq_f32(acc_f)
}

#[inline]
pub fn vec_dot_iq4_xs_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_iq4_xs_q8_k(w_row, xq) };
        }
    }
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(136).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let mut isum = 0i32;
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u16
                | (((scales_h >> (2 * ib)) & 3) << 4)) as i32
                - 32;
            let qsub = &qs[ib * 16..ib * 16 + 16];
            let xsub = &xb.qs[ib * 32..ib * 32 + 32];
            let mut s = 0i32;
            for j in 0..16 {
                let b = qsub[j];
                s += (KVALUES_IQ4NL[(b & 0x0F) as usize] as i32) * (xsub[j] as i32)
                    + (KVALUES_IQ4NL[(b >> 4) as usize] as i32) * (xsub[j + 16] as i32);
            }
            isum += ls * s;
        }
        sumf += d * (isum as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq4_xs_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut acc_f = vdupq_n_f32(0.0);
    for (blk, xb) in w_row.chunks_exact(136).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d;
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = blk.as_ptr().add(4);
        let qs = blk.as_ptr().add(8);
        let mut acc = zero;
        for ib in 0..8usize {
            let ls = (((*scales_l.add(ib / 2) >> (4 * (ib % 2))) & 0x0F) as u16
                | (((scales_h >> (2 * ib)) & 3) << 4)) as i32
                - 32;
            let raw = vld1q_u8(qs.add(ib * 16));
            let lo = vqtbl1q_s8(lut, vandq_u8(raw, mask));
            let hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
            let xp = xb.qs.as_ptr().add(ib * 32);
            let p = vdotq_s32(vdotq_s32(zero, lo, vld1q_s8(xp)), hi, vld1q_s8(xp.add(16)));
            acc = vmlaq_s32(acc, p, vdupq_n_s32(ls));
        }
        acc_f = vfmaq_f32(acc_f, vdupq_n_f32(d), vcvtq_f32_s32(acc));
    }
    vaddvq_f32(acc_f)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq4_xs_q8_k_pair(
    w_row0: &[u8],
    w_row1: &[u8],
    xq: &[BlockQ8K],
) -> (f32, f32) {
    use std::arch::aarch64::*;
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut acc_f0 = vdupq_n_f32(0.0);
    let mut acc_f1 = vdupq_n_f32(0.0);
    for ((b0, b1), xb) in w_row0
        .chunks_exact(136)
        .zip(w_row1.chunks_exact(136))
        .zip(xq.iter())
    {
        let d0 = read_f16_le(&b0[0..2]) * xb.d;
        let d1 = read_f16_le(&b1[0..2]) * xb.d;
        let sh0 = u16::from_le_bytes([b0[2], b0[3]]);
        let sh1 = u16::from_le_bytes([b1[2], b1[3]]);
        let sl0 = b0.as_ptr().add(4);
        let sl1 = b1.as_ptr().add(4);
        let qs0 = b0.as_ptr().add(8);
        let qs1 = b1.as_ptr().add(8);
        let mut acc0 = zero;
        let mut acc1 = zero;
        for ib in 0..8usize {
            let ls0 = (((*sl0.add(ib / 2) >> (4 * (ib % 2))) & 0x0F) as u16
                | (((sh0 >> (2 * ib)) & 3) << 4)) as i32
                - 32;
            let ls1 = (((*sl1.add(ib / 2) >> (4 * (ib % 2))) & 0x0F) as u16
                | (((sh1 >> (2 * ib)) & 3) << 4)) as i32
                - 32;
            let xp = xb.qs.as_ptr().add(ib * 32);
            let xv0 = vld1q_s8(xp);
            let xv1 = vld1q_s8(xp.add(16));

            let raw0 = vld1q_u8(qs0.add(ib * 16));
            let lo0 = vqtbl1q_s8(lut, vandq_u8(raw0, mask));
            let hi0 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw0));
            let p0 = vdotq_s32(vdotq_s32(zero, lo0, xv0), hi0, xv1);
            acc0 = vmlaq_s32(acc0, p0, vdupq_n_s32(ls0));

            let raw1 = vld1q_u8(qs1.add(ib * 16));
            let lo1 = vqtbl1q_s8(lut, vandq_u8(raw1, mask));
            let hi1 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw1));
            let p1 = vdotq_s32(vdotq_s32(zero, lo1, xv0), hi1, xv1);
            acc1 = vmlaq_s32(acc1, p1, vdupq_n_s32(ls1));
        }
        acc_f0 = vfmaq_f32(acc_f0, vdupq_n_f32(d0), vcvtq_f32_s32(acc0));
        acc_f1 = vfmaq_f32(acc_f1, vdupq_n_f32(d1), vcvtq_f32_s32(acc1));
    }
    (vaddvq_f32(acc_f0), vaddvq_f32(acc_f1))
}

#[inline]
pub fn vec_dot_iq2_xxs_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_iq2_xxs_q8_k(w_row, xq) };
        }
    }
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(66).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d * 0.125;
        let qs = &blk[2..66];
        let mut isum = 0i32;
        for ib32 in 0..8 {
            let aux0 = u32::from_le_bytes([
                qs[ib32 * 8],
                qs[ib32 * 8 + 1],
                qs[ib32 * 8 + 2],
                qs[ib32 * 8 + 3],
            ]);
            let aux1 = u32::from_le_bytes([
                qs[ib32 * 8 + 4],
                qs[ib32 * 8 + 5],
                qs[ib32 * 8 + 6],
                qs[ib32 * 8 + 7],
            ]);
            let sc = 1 + 2 * (aux1 >> 28) as i32;
            let mut s = 0i32;
            for l in 0..4 {
                let g = IQ2XXS_GRID[((aux0 >> (8 * l)) & 0xFF) as usize].to_le_bytes();
                let sb = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                let xs = &xb.qs[ib32 * 32 + l * 8..ib32 * 32 + l * 8 + 8];
                for j in 0..8 {
                    let v = (g[j] as i32) * (xs[j] as i32);
                    s += if (sb & (1u8 << j)) != 0 { -v } else { v };
                }
            }
            isum += sc * s;
        }
        sumf += d * (isum as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq2_xxs_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ2XXS_GRID.as_ptr();
    let sign_ptr = SIGN_MASK_LUT.as_ptr();
    let mut acc_f = vdupq_n_f32(0.0);
    for (blk, xb) in w_row.chunks_exact(66).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d * 0.125;
        let qs = blk.as_ptr().add(2);
        let mut acc = zero;
        for ib32 in 0..8usize {
            let aux0 = std::ptr::read_unaligned(qs.add(ib32 * 8) as *const u32) as usize;
            let aux1 = std::ptr::read_unaligned(qs.add(ib32 * 8 + 4) as *const u32) as usize;
            let sc = 1 + 2 * (aux1 >> 28) as i32;
            let gv0 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add(aux0 & 0xFF)),
                vld1_u64(grid_ptr.add((aux0 >> 8) & 0xFF)),
            ));
            let gv1 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add((aux0 >> 16) & 0xFF)),
                vld1_u64(grid_ptr.add((aux0 >> 24) & 0xFF)),
            ));
            let m0 = vreinterpretq_u8_u64(vcombine_u64(
                vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked(aux1 & 127) as usize)),
                vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked((aux1 >> 7) & 127) as usize)),
            ));
            let m1 = vreinterpretq_u8_u64(vcombine_u64(
                vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked((aux1 >> 14) & 127) as usize)),
                vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked((aux1 >> 21) & 127) as usize)),
            ));
            let xp = xb.qs.as_ptr().add(ib32 * 32);
            let xv0 = vld1q_s8(xp);
            let xv1 = vld1q_s8(xp.add(16));
            let p = vdotq_s32(
                vdotq_s32(zero, gv0, vbslq_s8(m0, vnegq_s8(xv0), xv0)),
                gv1,
                vbslq_s8(m1, vnegq_s8(xv1), xv1),
            );
            acc = vmlaq_s32(acc, p, vdupq_n_s32(sc));
        }
        acc_f = vfmaq_f32(acc_f, vdupq_n_f32(d), vcvtq_f32_s32(acc));
    }
    vaddvq_f32(acc_f)
}

#[inline]
pub fn vec_dot_iq1_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_iq1_s_q8_k(w_row, xq) };
        }
    }
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(50).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d * 0.125;
        let qs = &blk[2..34];
        let qh = &blk[34..50];
        let mut isum = 0i32;
        for ib in 0..8 {
            let qhv = u16::from_le_bytes([qh[ib * 2], qh[ib * 2 + 1]]);
            let sc = 2 * (((qhv >> 12) & 7) as i32) + 1;
            let dsign = if (qhv & 0x8000) != 0 { -1i32 } else { 1i32 };
            let bsum32 = xb.bsums[ib * 2] as i32 + xb.bsums[ib * 2 + 1] as i32;
            let mut s = 0i32;
            for l in 0..4 {
                let idx = (qs[ib * 4 + l] as usize) | ((((qhv >> (3 * l)) & 7) as usize) << 8);
                let g = IQ1S_GRID[idx].to_le_bytes();
                let xs = &xb.qs[ib * 32 + l * 8..ib * 32 + l * 8 + 8];
                for j in 0..8 {
                    s += ((g[j] as i8) as i32) * (xs[j] as i32);
                }
            }
            isum += sc * (8 * s + dsign * bsum32);
        }
        sumf += d * (isum as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq1_s_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ1S_GRID.as_ptr();
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(50).zip(xq.iter()) {
        let d = read_f16_le(&blk[0..2]) * xb.d * 0.125;
        let qs = blk.as_ptr().add(2);
        let qh = blk.as_ptr().add(34);
        let mut acc = zero;
        let mut delta_acc = 0i32;
        for ib in 0..8usize {
            let qhv = std::ptr::read_unaligned(qh.add(ib * 2) as *const u16) as usize;
            let sc = 2 * ((qhv >> 12) & 7) as i32 + 1;
            let dsign = if (qhv & 0x8000) != 0 { -1i32 } else { 1i32 };
            delta_acc += sc * dsign * (xb.bsums[ib * 2] as i32 + xb.bsums[ib * 2 + 1] as i32);
            let qp = qs.add(ib * 4);
            let gv0 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add((*qp as usize) | ((qhv & 7) << 8))),
                vld1_u64(grid_ptr.add((*qp.add(1) as usize) | (((qhv >> 3) & 7) << 8))),
            ));
            let gv1 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add((*qp.add(2) as usize) | (((qhv >> 6) & 7) << 8))),
                vld1_u64(grid_ptr.add((*qp.add(3) as usize) | (((qhv >> 9) & 7) << 8))),
            ));
            let xp = xb.qs.as_ptr().add(ib * 32);
            let p = vdotq_s32(vdotq_s32(zero, gv0, vld1q_s8(xp)), gv1, vld1q_s8(xp.add(16)));
            acc = vmlaq_s32(acc, p, vdupq_n_s32(sc));
        }
        sumf += d * ((8 * vaddvq_s32(acc) + delta_acc) as f32);
    }
    sumf
}

#[inline]
pub fn vec_dot_iq1_m_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { neon_dotprod_vec_dot_iq1_m_q8_k(w_row, xq) };
        }
    }
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(56).zip(xq.iter()) {
        let qs = &blk[0..32];
        let qh = &blk[32..48];
        let scales = &blk[48..56];
        let sc = [
            u16::from_le_bytes([scales[0], scales[1]]),
            u16::from_le_bytes([scales[2], scales[3]]),
            u16::from_le_bytes([scales[4], scales[5]]),
            u16::from_le_bytes([scales[6], scales[7]]),
        ];
        let scale_u16 = (sc[0] >> 12)
            | ((sc[1] >> 8) & 0x00F0)
            | ((sc[2] >> 4) & 0x0F00)
            | (sc[3] & 0xF000);
        let d = f16_to_f32(scale_u16) * xb.d * 0.125;
        let mut isum = 0i32;
        for ib in 0..8 {
            let sc1 = 2 * (((sc[ib / 2] >> (6 * (ib % 2))) & 7) as i32) + 1;
            let sc2 = 2 * (((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) as i32) + 1;
            let qh0 = qh[ib * 2] as usize;
            let qh1 = qh[ib * 2 + 1] as usize;
            let idxs = [
                (qs[ib * 4] as usize) | ((qh0 << 8) & 0x700),
                (qs[ib * 4 + 1] as usize) | ((qh0 << 4) & 0x700),
                (qs[ib * 4 + 2] as usize) | ((qh1 << 8) & 0x700),
                (qs[ib * 4 + 3] as usize) | ((qh1 << 4) & 0x700),
            ];
            let ds = [
                if (qh0 & 0x08) != 0 { -1i32 } else { 1i32 },
                if (qh0 & 0x80) != 0 { -1i32 } else { 1i32 },
                if (qh1 & 0x08) != 0 { -1i32 } else { 1i32 },
                if (qh1 & 0x80) != 0 { -1i32 } else { 1i32 },
            ];
            for l in 0..4 {
                let sc_l = if l < 2 { sc1 } else { sc2 };
                let g = IQ1S_GRID[idxs[l]].to_le_bytes();
                let xs = &xb.qs[ib * 32 + l * 8..ib * 32 + l * 8 + 8];
                let mut s = 0i32;
                let mut sx = 0i32;
                for j in 0..8 {
                    let xv = xs[j] as i32;
                    s += ((g[j] as i8) as i32) * xv;
                    sx += xv;
                }
                isum += sc_l * (8 * s + ds[l] * sx);
            }
        }
        sumf += d * (isum as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq1_m_q8_k(w_row: &[u8], xq: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ1S_GRID.as_ptr();
    let mut sumf = 0.0f32;
    for (blk, xb) in w_row.chunks_exact(56).zip(xq.iter()) {
        let qs = blk.as_ptr();
        let qh = blk.as_ptr().add(32);
        let scales = &blk[48..56];
        let sc = [
            u16::from_le_bytes([scales[0], scales[1]]),
            u16::from_le_bytes([scales[2], scales[3]]),
            u16::from_le_bytes([scales[4], scales[5]]),
            u16::from_le_bytes([scales[6], scales[7]]),
        ];
        let scale_u16 = (sc[0] >> 12)
            | ((sc[1] >> 8) & 0x00F0)
            | ((sc[2] >> 4) & 0x0F00)
            | (sc[3] & 0xF000);
        let d = f16_to_f32(scale_u16) * xb.d * 0.125;
        let mut acc = zero;
        let mut delta_acc = 0i32;
        for ib in 0..8usize {
            let sc1 = 2 * (((sc[ib / 2] >> (6 * (ib % 2))) & 7) as i32) + 1;
            let sc2 = 2 * (((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) as i32) + 1;
            let qh0 = *qh.add(ib * 2) as usize;
            let qh1 = *qh.add(ib * 2 + 1) as usize;
            let qp = qs.add(ib * 4);
            let gv0 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add((*qp as usize) | ((qh0 << 8) & 0x700))),
                vld1_u64(grid_ptr.add((*qp.add(1) as usize) | ((qh0 << 4) & 0x700))),
            ));
            let gv1 = vreinterpretq_s8_u64(vcombine_u64(
                vld1_u64(grid_ptr.add((*qp.add(2) as usize) | ((qh1 << 8) & 0x700))),
                vld1_u64(grid_ptr.add((*qp.add(3) as usize) | ((qh1 << 4) & 0x700))),
            ));
            let xp = xb.qs.as_ptr().add(ib * 32);
            let xv0 = vld1q_s8(xp);
            let xv1 = vld1q_s8(xp.add(16));
            acc = vmlaq_s32(acc, vdotq_s32(zero, gv0, xv0), vdupq_n_s32(sc1));
            acc = vmlaq_s32(acc, vdotq_s32(zero, gv1, xv1), vdupq_n_s32(sc2));
            let s0 = vaddlv_s8(vget_low_s8(xv0)) as i32;
            let s1 = vaddlv_s8(vget_high_s8(xv0)) as i32;
            let s2 = vaddlv_s8(vget_low_s8(xv1)) as i32;
            let s3 = vaddlv_s8(vget_high_s8(xv1)) as i32;
            let d0 = if (qh0 & 0x08) != 0 { -s0 } else { s0 } + if (qh0 & 0x80) != 0 { -s1 } else { s1 };
            let d1 = if (qh1 & 0x08) != 0 { -s2 } else { s2 } + if (qh1 & 0x80) != 0 { -s3 } else { s3 };
            delta_acc += sc1 * d0 + sc2 * d1;
        }
        sumf += d * ((8 * vaddvq_s32(acc) + delta_acc) as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_q2_0_q8_0_pair(
    w_row0: &[u8],
    w_row1: &[u8],
    xq: &[BlockQ8_0],
) -> (f32, f32) {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let mask3 = vdupq_n_u8(0x03);
    let one = vdupq_n_s8(1);
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    for ((b0, b1), x2) in w_row0
        .chunks_exact(18)
        .zip(w_row1.chunks_exact(18))
        .zip(xq.chunks_exact(2))
    {
        let x0p = x2[0].qs.as_ptr();
        let x1p = x2[1].qs.as_ptr();
        let x0a = vld1q_s8(x0p);
        let x0b = vld1q_s8(x0p.add(16));
        let x1a = vld1q_s8(x1p);
        let x1b = vld1q_s8(x1p.add(16));

        let d0 = read_f16_le(&b0[0..2]);
        let r0 = vld1q_u8(b0.as_ptr().add(2));
        let v00 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0, mask3)), one);
        let v01 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(r0), mask3)), one);
        let v02 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(r0), mask3)), one);
        let v03 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(r0)), one);
        let z01l = vreinterpretq_s16_s8(vzip1q_s8(v00, v01));
        let z23l = vreinterpretq_s16_s8(vzip1q_s8(v02, v03));
        let z01h = vreinterpretq_s16_s8(vzip2q_s8(v00, v01));
        let z23h = vreinterpretq_s16_s8(vzip2q_s8(v02, v03));
        let a00 = vdotq_s32(vdotq_s32(zero, vreinterpretq_s8_s16(vzip1q_s16(z01l, z23l)), x0a), vreinterpretq_s8_s16(vzip2q_s16(z01l, z23l)), x0b);
        let a01 = vdotq_s32(vdotq_s32(zero, vreinterpretq_s8_s16(vzip1q_s16(z01h, z23h)), x1a), vreinterpretq_s8_s16(vzip2q_s16(z01h, z23h)), x1b);
        sum0 += d0 * (x2[0].d * (vaddvq_s32(a00) as f32) + x2[1].d * (vaddvq_s32(a01) as f32));

        let d1 = read_f16_le(&b1[0..2]);
        let r1 = vld1q_u8(b1.as_ptr().add(2));
        let v10 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r1, mask3)), one);
        let v11 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(r1), mask3)), one);
        let v12 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(r1), mask3)), one);
        let v13 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(r1)), one);
        let y01l = vreinterpretq_s16_s8(vzip1q_s8(v10, v11));
        let y23l = vreinterpretq_s16_s8(vzip1q_s8(v12, v13));
        let y01h = vreinterpretq_s16_s8(vzip2q_s8(v10, v11));
        let y23h = vreinterpretq_s16_s8(vzip2q_s8(v12, v13));
        let a10 = vdotq_s32(vdotq_s32(zero, vreinterpretq_s8_s16(vzip1q_s16(y01l, y23l)), x0a), vreinterpretq_s8_s16(vzip2q_s16(y01l, y23l)), x0b);
        let a11 = vdotq_s32(vdotq_s32(zero, vreinterpretq_s8_s16(vzip1q_s16(y01h, y23h)), x1a), vreinterpretq_s8_s16(vzip2q_s16(y01h, y23h)), x1b);
        sum1 += d1 * (x2[0].d * (vaddvq_s32(a10) as f32) + x2[1].d * (vaddvq_s32(a11) as f32));
    }
    (sum0, sum1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq4_nl_q8_0_pair(
    w_row0: &[u8],
    w_row1: &[u8],
    xq: &[BlockQ8_0],
) -> (f32, f32) {
    use std::arch::aarch64::*;
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let mut acc_f0 = vdupq_n_f32(0.0);
    let mut acc_f1 = vdupq_n_f32(0.0);
    for ((b0, b1), xb) in w_row0
        .chunks_exact(18)
        .zip(w_row1.chunks_exact(18))
        .zip(xq.iter())
    {
        let xp = xb.qs.as_ptr();
        let xv0 = vld1q_s8(xp);
        let xv1 = vld1q_s8(xp.add(16));

        let d0 = read_f16_le(&b0[0..2]) * xb.d;
        let r0 = vld1q_u8(b0.as_ptr().add(2));
        let a0 = vdotq_s32(vdotq_s32(zero, vqtbl1q_s8(lut, vandq_u8(r0, mask)), xv0), vqtbl1q_s8(lut, vshrq_n_u8::<4>(r0)), xv1);
        acc_f0 = vfmaq_f32(acc_f0, vdupq_n_f32(d0), vcvtq_f32_s32(a0));

        let d1 = read_f16_le(&b1[0..2]) * xb.d;
        let r1 = vld1q_u8(b1.as_ptr().add(2));
        let a1 = vdotq_s32(vdotq_s32(zero, vqtbl1q_s8(lut, vandq_u8(r1, mask)), xv0), vqtbl1q_s8(lut, vshrq_n_u8::<4>(r1)), xv1);
        acc_f1 = vfmaq_f32(acc_f1, vdupq_n_f32(d1), vcvtq_f32_s32(a1));
    }
    (vaddvq_f32(acc_f0), vaddvq_f32(acc_f1))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq2_xxs_q8_k_pair(
    w_row0: &[u8],
    w_row1: &[u8],
    xq: &[BlockQ8K],
) -> (f32, f32) {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ2XXS_GRID.as_ptr();
    let sign_ptr = SIGN_MASK_LUT.as_ptr();
    let mut acc_f0 = vdupq_n_f32(0.0);
    let mut acc_f1 = vdupq_n_f32(0.0);
    for ((b0, b1), xb) in w_row0
        .chunks_exact(66)
        .zip(w_row1.chunks_exact(66))
        .zip(xq.iter())
    {
        let d0 = read_f16_le(&b0[0..2]) * xb.d * 0.125;
        let d1 = read_f16_le(&b1[0..2]) * xb.d * 0.125;
        let qs0 = b0.as_ptr().add(2);
        let qs1 = b1.as_ptr().add(2);
        let mut acc0 = zero;
        let mut acc1 = zero;
        for ib32 in 0..8usize {
            let xp = xb.qs.as_ptr().add(ib32 * 32);
            let xv0 = vld1q_s8(xp);
            let xv1 = vld1q_s8(xp.add(16));
            let nx0 = vnegq_s8(xv0);
            let nx1 = vnegq_s8(xv1);

            let a00 = std::ptr::read_unaligned(qs0.add(ib32 * 8) as *const u32) as usize;
            let a01 = std::ptr::read_unaligned(qs0.add(ib32 * 8 + 4) as *const u32) as usize;
            let sc0 = 1 + 2 * (a01 >> 28) as i32;
            let g00 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add(a00 & 0xFF)), vld1_u64(grid_ptr.add((a00 >> 8) & 0xFF))));
            let g01 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((a00 >> 16) & 0xFF)), vld1_u64(grid_ptr.add((a00 >> 24) & 0xFF))));
            let m00 = vreinterpretq_u8_u64(vcombine_u64(vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked(a01 & 127) as usize)), vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked((a01 >> 7) & 127) as usize))));
            let m01 = vreinterpretq_u8_u64(vcombine_u64(vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked((a01 >> 14) & 127) as usize)), vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked((a01 >> 21) & 127) as usize))));
            acc0 = vmlaq_s32(acc0, vdotq_s32(vdotq_s32(zero, g00, vbslq_s8(m00, nx0, xv0)), g01, vbslq_s8(m01, nx1, xv1)), vdupq_n_s32(sc0));

            let a10 = std::ptr::read_unaligned(qs1.add(ib32 * 8) as *const u32) as usize;
            let a11 = std::ptr::read_unaligned(qs1.add(ib32 * 8 + 4) as *const u32) as usize;
            let sc1 = 1 + 2 * (a11 >> 28) as i32;
            let g10 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add(a10 & 0xFF)), vld1_u64(grid_ptr.add((a10 >> 8) & 0xFF))));
            let g11 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((a10 >> 16) & 0xFF)), vld1_u64(grid_ptr.add((a10 >> 24) & 0xFF))));
            let m10 = vreinterpretq_u8_u64(vcombine_u64(vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked(a11 & 127) as usize)), vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked((a11 >> 7) & 127) as usize))));
            let m11 = vreinterpretq_u8_u64(vcombine_u64(vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked((a11 >> 14) & 127) as usize)), vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked((a11 >> 21) & 127) as usize))));
            acc1 = vmlaq_s32(acc1, vdotq_s32(vdotq_s32(zero, g10, vbslq_s8(m10, nx0, xv0)), g11, vbslq_s8(m11, nx1, xv1)), vdupq_n_s32(sc1));
        }
        acc_f0 = vfmaq_f32(acc_f0, vdupq_n_f32(d0), vcvtq_f32_s32(acc0));
        acc_f1 = vfmaq_f32(acc_f1, vdupq_n_f32(d1), vcvtq_f32_s32(acc1));
    }
    (vaddvq_f32(acc_f0), vaddvq_f32(acc_f1))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq1_s_q8_k_pair(
    w_row0: &[u8],
    w_row1: &[u8],
    xq: &[BlockQ8K],
) -> (f32, f32) {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ1S_GRID.as_ptr();
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    for ((b0, b1), xb) in w_row0
        .chunks_exact(50)
        .zip(w_row1.chunks_exact(50))
        .zip(xq.iter())
    {
        let d0 = read_f16_le(&b0[0..2]) * xb.d * 0.125;
        let d1 = read_f16_le(&b1[0..2]) * xb.d * 0.125;
        let qs0 = b0.as_ptr().add(2);
        let qh0 = b0.as_ptr().add(34);
        let qs1 = b1.as_ptr().add(2);
        let qh1 = b1.as_ptr().add(34);
        let mut acc0 = zero;
        let mut acc1 = zero;
        let mut da0 = 0i32;
        let mut da1 = 0i32;
        for ib in 0..8usize {
            let bs32 = xb.bsums[ib * 2] as i32 + xb.bsums[ib * 2 + 1] as i32;
            let xp = xb.qs.as_ptr().add(ib * 32);
            let xv0 = vld1q_s8(xp);
            let xv1 = vld1q_s8(xp.add(16));

            let qhv0 = std::ptr::read_unaligned(qh0.add(ib * 2) as *const u16) as usize;
            let sc0 = 2 * ((qhv0 >> 12) & 7) as i32 + 1;
            da0 += sc0 * (if (qhv0 & 0x8000) != 0 { -bs32 } else { bs32 });
            let qp0 = qs0.add(ib * 4);
            let g00 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((*qp0 as usize) | ((qhv0 & 7) << 8))), vld1_u64(grid_ptr.add((*qp0.add(1) as usize) | (((qhv0 >> 3) & 7) << 8)))));
            let g01 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((*qp0.add(2) as usize) | (((qhv0 >> 6) & 7) << 8))), vld1_u64(grid_ptr.add((*qp0.add(3) as usize) | (((qhv0 >> 9) & 7) << 8)))));
            acc0 = vmlaq_s32(acc0, vdotq_s32(vdotq_s32(zero, g00, xv0), g01, xv1), vdupq_n_s32(sc0));

            let qhv1 = std::ptr::read_unaligned(qh1.add(ib * 2) as *const u16) as usize;
            let sc1 = 2 * ((qhv1 >> 12) & 7) as i32 + 1;
            da1 += sc1 * (if (qhv1 & 0x8000) != 0 { -bs32 } else { bs32 });
            let qp1 = qs1.add(ib * 4);
            let g10 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((*qp1 as usize) | ((qhv1 & 7) << 8))), vld1_u64(grid_ptr.add((*qp1.add(1) as usize) | (((qhv1 >> 3) & 7) << 8)))));
            let g11 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((*qp1.add(2) as usize) | (((qhv1 >> 6) & 7) << 8))), vld1_u64(grid_ptr.add((*qp1.add(3) as usize) | (((qhv1 >> 9) & 7) << 8)))));
            acc1 = vmlaq_s32(acc1, vdotq_s32(vdotq_s32(zero, g10, xv0), g11, xv1), vdupq_n_s32(sc1));
        }
        sum0 += d0 * ((8 * vaddvq_s32(acc0) + da0) as f32);
        sum1 += d1 * ((8 * vaddvq_s32(acc1) + da1) as f32);
    }
    (sum0, sum1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_vec_dot_iq1_m_q8_k_pair(
    w_row0: &[u8],
    w_row1: &[u8],
    xq: &[BlockQ8K],
) -> (f32, f32) {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ1S_GRID.as_ptr();
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    for ((b0, b1), xb) in w_row0
        .chunks_exact(56)
        .zip(w_row1.chunks_exact(56))
        .zip(xq.iter())
    {
        let sc0_arr = [
            u16::from_le_bytes([b0[48], b0[49]]),
            u16::from_le_bytes([b0[50], b0[51]]),
            u16::from_le_bytes([b0[52], b0[53]]),
            u16::from_le_bytes([b0[54], b0[55]]),
        ];
        let sc1_arr = [
            u16::from_le_bytes([b1[48], b1[49]]),
            u16::from_le_bytes([b1[50], b1[51]]),
            u16::from_le_bytes([b1[52], b1[53]]),
            u16::from_le_bytes([b1[54], b1[55]]),
        ];
        let d0 = f16_to_f32((sc0_arr[0] >> 12) | ((sc0_arr[1] >> 8) & 0xF0) | ((sc0_arr[2] >> 4) & 0xF00) | (sc0_arr[3] & 0xF000)) * xb.d * 0.125;
        let d1 = f16_to_f32((sc1_arr[0] >> 12) | ((sc1_arr[1] >> 8) & 0xF0) | ((sc1_arr[2] >> 4) & 0xF00) | (sc1_arr[3] & 0xF000)) * xb.d * 0.125;
        let qs0 = b0.as_ptr();
        let qh0p = b0.as_ptr().add(32);
        let qs1 = b1.as_ptr();
        let qh1p = b1.as_ptr().add(32);
        let mut acc0 = zero;
        let mut acc1 = zero;
        let mut da0 = 0i32;
        let mut da1 = 0i32;
        for ib in 0..8usize {
            let xp = xb.qs.as_ptr().add(ib * 32);
            let xv0 = vld1q_s8(xp);
            let xv1 = vld1q_s8(xp.add(16));
            let s0 = vaddlv_s8(vget_low_s8(xv0)) as i32;
            let s1 = vaddlv_s8(vget_high_s8(xv0)) as i32;
            let s2 = vaddlv_s8(vget_low_s8(xv1)) as i32;
            let s3 = vaddlv_s8(vget_high_s8(xv1)) as i32;

            let c0a = 2 * (((sc0_arr[ib / 2] >> (6 * (ib % 2))) & 7) as i32) + 1;
            let c0b = 2 * (((sc0_arr[ib / 2] >> (6 * (ib % 2) + 3)) & 7) as i32) + 1;
            let q00 = *qh0p.add(ib * 2) as usize;
            let q01 = *qh0p.add(ib * 2 + 1) as usize;
            let p0 = qs0.add(ib * 4);
            let g00 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((*p0 as usize) | ((q00 << 8) & 0x700))), vld1_u64(grid_ptr.add((*p0.add(1) as usize) | ((q00 << 4) & 0x700)))));
            let g01 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((*p0.add(2) as usize) | ((q01 << 8) & 0x700))), vld1_u64(grid_ptr.add((*p0.add(3) as usize) | ((q01 << 4) & 0x700)))));
            acc0 = vmlaq_s32(acc0, vdotq_s32(zero, g00, xv0), vdupq_n_s32(c0a));
            acc0 = vmlaq_s32(acc0, vdotq_s32(zero, g01, xv1), vdupq_n_s32(c0b));
            da0 += c0a * (if (q00 & 0x08) != 0 { -s0 } else { s0 } + if (q00 & 0x80) != 0 { -s1 } else { s1 })
                + c0b * (if (q01 & 0x08) != 0 { -s2 } else { s2 } + if (q01 & 0x80) != 0 { -s3 } else { s3 });

            let c1a = 2 * (((sc1_arr[ib / 2] >> (6 * (ib % 2))) & 7) as i32) + 1;
            let c1b = 2 * (((sc1_arr[ib / 2] >> (6 * (ib % 2) + 3)) & 7) as i32) + 1;
            let q10 = *qh1p.add(ib * 2) as usize;
            let q11 = *qh1p.add(ib * 2 + 1) as usize;
            let p1 = qs1.add(ib * 4);
            let g10 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((*p1 as usize) | ((q10 << 8) & 0x700))), vld1_u64(grid_ptr.add((*p1.add(1) as usize) | ((q10 << 4) & 0x700)))));
            let g11 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((*p1.add(2) as usize) | ((q11 << 8) & 0x700))), vld1_u64(grid_ptr.add((*p1.add(3) as usize) | ((q11 << 4) & 0x700)))));
            acc1 = vmlaq_s32(acc1, vdotq_s32(zero, g10, xv0), vdupq_n_s32(c1a));
            acc1 = vmlaq_s32(acc1, vdotq_s32(zero, g11, xv1), vdupq_n_s32(c1b));
            da1 += c1a * (if (q10 & 0x08) != 0 { -s0 } else { s0 } + if (q10 & 0x80) != 0 { -s1 } else { s1 })
                + c1b * (if (q11 & 0x08) != 0 { -s2 } else { s2 } + if (q11 & 0x80) != 0 { -s3 } else { s3 });
        }
        sum0 += d0 * ((8 * vaddvq_s32(acc0) + da0) as f32);
        sum1 += d1 * ((8 * vaddvq_s32(acc1) + da1) as f32);
    }
    (sum0, sum1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_q8_0_row(w_row: &[u8], xq: &[Vec<BlockQ8_0>], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let batch = xq.len();
    let zero = vdupq_n_s32(0);
    for v in dst.iter_mut() {
        *v = 0.0;
    }
    for (bi, blk) in w_row.chunks_exact(34).enumerate() {
        let dw = read_f16_le(&blk[0..2]);
        let wp = blk.as_ptr().add(2) as *const i8;
        let w0 = vld1q_s8(wp);
        let w1 = vld1q_s8(wp.add(16));
        for t in 0..batch {
            let xb = xq[t].get_unchecked(bi);
            let xp = xb.qs.as_ptr();
            let a = vdotq_s32(vdotq_s32(zero, w0, vld1q_s8(xp)), w1, vld1q_s8(xp.add(16)));
            *dst.get_unchecked_mut(t) += dw * xb.d * (vaddvq_s32(a) as f32);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_iq4_xs_row(w_row: &[u8], xq: &[Vec<BlockQ8K>], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let batch = xq.len();
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    for v in dst.iter_mut() {
        *v = 0.0;
    }
    for (bi, blk) in w_row.chunks_exact(136).enumerate() {
        let dw = read_f16_le(&blk[0..2]);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = blk.as_ptr().add(4);
        let qs = blk.as_ptr().add(8);
        let mut isums = [0i32; 16];
        for ib in 0..8usize {
            let ls = (((*scales_l.add(ib / 2) >> (4 * (ib % 2))) & 0x0F) as u16
                | (((scales_h >> (2 * ib)) & 3) << 4)) as i32
                - 32;
            let raw = vld1q_u8(qs.add(ib * 16));
            let lo = vqtbl1q_s8(lut, vandq_u8(raw, mask));
            let hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
            for t in 0..batch {
                let xp = xq[t].get_unchecked(bi).qs.as_ptr().add(ib * 32);
                let p = vdotq_s32(vdotq_s32(zero, lo, vld1q_s8(xp)), hi, vld1q_s8(xp.add(16)));
                isums[t] += ls * vaddvq_s32(p);
            }
        }
        for t in 0..batch {
            *dst.get_unchecked_mut(t) += dw * xq[t].get_unchecked(bi).d * (isums[t] as f32);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_q2_0_row(w_row: &[u8], xq: &[&[BlockQ8_0]], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let m = xq.len();
    let zero = vdupq_n_s32(0);
    let mask3 = vdupq_n_u8(0x03);
    let one = vdupq_n_s8(1);
    for v in dst.iter_mut() { *v = 0.0; }
    for (bi, blk) in w_row.chunks_exact(18).enumerate() {
        let dw = read_f16_le(&blk[0..2]);
        let raw = vld1q_u8(blk.as_ptr().add(2));
        let v0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask3)), one);
        let v1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(raw), mask3)), one);
        let v2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(raw), mask3)), one);
        let v3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(raw)), one);
        let z01_lo = vreinterpretq_s16_s8(vzip1q_s8(v0, v1));
        let z23_lo = vreinterpretq_s16_s8(vzip1q_s8(v2, v3));
        let q0 = vreinterpretq_s8_s16(vzip1q_s16(z01_lo, z23_lo));
        let q1 = vreinterpretq_s8_s16(vzip2q_s16(z01_lo, z23_lo));
        let z01_hi = vreinterpretq_s16_s8(vzip2q_s8(v0, v1));
        let z23_hi = vreinterpretq_s16_s8(vzip2q_s8(v2, v3));
        let q2 = vreinterpretq_s8_s16(vzip1q_s16(z01_hi, z23_hi));
        let q3 = vreinterpretq_s8_s16(vzip2q_s16(z01_hi, z23_hi));
        let b0 = bi * 2;
        for t in 0..m {
            let x0 = xq[t].get_unchecked(b0);
            let x1 = xq[t].get_unchecked(b0 + 1);
            let a0 = vdotq_s32(vdotq_s32(zero, q0, vld1q_s8(x0.qs.as_ptr())), q1, vld1q_s8(x0.qs.as_ptr().add(16)));
            let a1 = vdotq_s32(vdotq_s32(zero, q2, vld1q_s8(x1.qs.as_ptr())), q3, vld1q_s8(x1.qs.as_ptr().add(16)));
            *dst.get_unchecked_mut(t) += dw * (x0.d * (vaddvq_s32(a0) as f32) + x1.d * (vaddvq_s32(a1) as f32));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_iq4_nl_row(w_row: &[u8], xq: &[&[BlockQ8_0]], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let m = xq.len();
    let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    for v in dst.iter_mut() { *v = 0.0; }
    for (bi, blk) in w_row.chunks_exact(18).enumerate() {
        let dw = read_f16_le(&blk[0..2]);
        let raw = vld1q_u8(blk.as_ptr().add(2));
        let lo = vqtbl1q_s8(lut, vandq_u8(raw, mask));
        let hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
        for t in 0..m {
            let xb = xq[t].get_unchecked(bi);
            let xp = xb.qs.as_ptr();
            let a = vdotq_s32(vdotq_s32(zero, lo, vld1q_s8(xp)), hi, vld1q_s8(xp.add(16)));
            *dst.get_unchecked_mut(t) += dw * xb.d * (vaddvq_s32(a) as f32);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_iq2_xxs_row_refs(w_row: &[u8], xq: &[&[BlockQ8K]], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let m = xq.len();
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ2XXS_GRID.as_ptr();
    let sign_ptr = SIGN_MASK_LUT.as_ptr();
    for v in dst.iter_mut() { *v = 0.0; }
    for (bi, blk) in w_row.chunks_exact(66).enumerate() {
        let dw = read_f16_le(&blk[0..2]) * 0.125;
        let qs = blk.as_ptr().add(2);
        let mut isums = [0i32; 16];
        for ib32 in 0..8usize {
            let aux0 = std::ptr::read_unaligned(qs.add(ib32 * 8) as *const u32) as usize;
            let aux1 = std::ptr::read_unaligned(qs.add(ib32 * 8 + 4) as *const u32) as usize;
            let sc = 1 + 2 * (aux1 >> 28) as i32;
            let gv0 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add(aux0 & 0xFF)), vld1_u64(grid_ptr.add((aux0 >> 8) & 0xFF))));
            let gv1 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((aux0 >> 16) & 0xFF)), vld1_u64(grid_ptr.add((aux0 >> 24) & 0xFF))));
            let m0 = vreinterpretq_u8_u64(vcombine_u64(vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked(aux1 & 127) as usize)), vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked((aux1 >> 7) & 127) as usize))));
            let m1 = vreinterpretq_u8_u64(vcombine_u64(vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked((aux1 >> 14) & 127) as usize)), vld1_u64(sign_ptr.add(*KSIGNS_IQ2XS.get_unchecked((aux1 >> 21) & 127) as usize))));
            let w0 = vbslq_s8(m0, vnegq_s8(gv0), gv0);
            let w1 = vbslq_s8(m1, vnegq_s8(gv1), gv1);
            for t in 0..m {
                let xp = xq[t].get_unchecked(bi).qs.as_ptr().add(ib32 * 32);
                let p = vdotq_s32(vdotq_s32(zero, w0, vld1q_s8(xp)), w1, vld1q_s8(xp.add(16)));
                isums[t] += sc * vaddvq_s32(p);
            }
        }
        for t in 0..m {
            *dst.get_unchecked_mut(t) += dw * xq[t].get_unchecked(bi).d * (isums[t] as f32);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_iq1_s_row_refs(w_row: &[u8], xq: &[&[BlockQ8K]], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let m = xq.len();
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ1S_GRID.as_ptr();
    for v in dst.iter_mut() { *v = 0.0; }
    for (bi, blk) in w_row.chunks_exact(50).enumerate() {
        let dw = read_f16_le(&blk[0..2]) * 0.125;
        let qs = blk.as_ptr().add(2);
        let qh = blk.as_ptr().add(34);
        let mut isums = [0i32; 16];
        let mut dsums = [0i32; 16];
        for ib in 0..8usize {
            let qhv = std::ptr::read_unaligned(qh.add(ib * 2) as *const u16) as usize;
            let sc = 2 * ((qhv >> 12) & 7) as i32 + 1;
            let s_sc = if (qhv & 0x8000) != 0 { -sc } else { sc };
            let qp = qs.add(ib * 4);
            let gv0 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((*qp as usize) | ((qhv & 7) << 8))), vld1_u64(grid_ptr.add((*qp.add(1) as usize) | (((qhv >> 3) & 7) << 8)))));
            let gv1 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((*qp.add(2) as usize) | (((qhv >> 6) & 7) << 8))), vld1_u64(grid_ptr.add((*qp.add(3) as usize) | (((qhv >> 9) & 7) << 8)))));
            for t in 0..m {
                let xb = xq[t].get_unchecked(bi);
                dsums[t] += s_sc * (xb.bsums[ib * 2] as i32 + xb.bsums[ib * 2 + 1] as i32);
                let xp = xb.qs.as_ptr().add(ib * 32);
                let p = vdotq_s32(vdotq_s32(zero, gv0, vld1q_s8(xp)), gv1, vld1q_s8(xp.add(16)));
                isums[t] += sc * vaddvq_s32(p);
            }
        }
        for t in 0..m {
            *dst.get_unchecked_mut(t) += dw * xq[t].get_unchecked(bi).d * ((8 * isums[t] + dsums[t]) as f32);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dotprod_matmat_iq1_m_row_refs(w_row: &[u8], xq: &[&[BlockQ8K]], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let m = xq.len();
    let zero = vdupq_n_s32(0);
    let grid_ptr = IQ1S_GRID.as_ptr();
    for v in dst.iter_mut() { *v = 0.0; }
    for (bi, blk) in w_row.chunks_exact(56).enumerate() {
        let qs = blk.as_ptr();
        let qh = blk.as_ptr().add(32);
        let sc = [
            u16::from_le_bytes([blk[48], blk[49]]),
            u16::from_le_bytes([blk[50], blk[51]]),
            u16::from_le_bytes([blk[52], blk[53]]),
            u16::from_le_bytes([blk[54], blk[55]]),
        ];
        let dw = f16_to_f32((sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000)) * 0.125;
        let mut isums = [0i32; 16];
        let mut dsums = [0i32; 16];
        for ib in 0..8usize {
            let sc1 = 2 * (((sc[ib / 2] >> (6 * (ib % 2))) & 7) as i32) + 1;
            let sc2 = 2 * (((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) as i32) + 1;
            let qh0 = *qh.add(ib * 2) as usize;
            let qh1 = *qh.add(ib * 2 + 1) as usize;
            let qp = qs.add(ib * 4);
            let gv0 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((*qp as usize) | ((qh0 << 8) & 0x700))), vld1_u64(grid_ptr.add((*qp.add(1) as usize) | ((qh0 << 4) & 0x700)))));
            let gv1 = vreinterpretq_s8_u64(vcombine_u64(vld1_u64(grid_ptr.add((*qp.add(2) as usize) | ((qh1 << 8) & 0x700))), vld1_u64(grid_ptr.add((*qp.add(3) as usize) | ((qh1 << 4) & 0x700)))));
            for t in 0..m {
                let xp = xq[t].get_unchecked(bi).qs.as_ptr().add(ib * 32);
                let xv0 = vld1q_s8(xp);
                let xv1 = vld1q_s8(xp.add(16));
                let p0 = vaddvq_s32(vdotq_s32(zero, gv0, xv0));
                let p1 = vaddvq_s32(vdotq_s32(zero, gv1, xv1));
                isums[t] += sc1 * p0 + sc2 * p1;
                let s0 = vaddlv_s8(vget_low_s8(xv0)) as i32;
                let s1 = vaddlv_s8(vget_high_s8(xv0)) as i32;
                let s2 = vaddlv_s8(vget_low_s8(xv1)) as i32;
                let s3 = vaddlv_s8(vget_high_s8(xv1)) as i32;
                let d0 = if (qh0 & 0x08) != 0 { -s0 } else { s0 } + if (qh0 & 0x80) != 0 { -s1 } else { s1 };
                let d1 = if (qh1 & 0x08) != 0 { -s2 } else { s2 } + if (qh1 & 0x80) != 0 { -s3 } else { s3 };
                dsums[t] += sc1 * d0 + sc2 * d1;
            }
        }
        for t in 0..m {
            *dst.get_unchecked_mut(t) += dw * xq[t].get_unchecked(bi).d * ((8 * isums[t] + dsums[t]) as f32);
        }
    }
}

/// Grouped-expert batched Inkling-2 MoE: LPT-ordered (heaviest multi-token experts first) +
/// unpack-once multi-token ARM64 `dotprod` kernels across all `m` tokens routed to each expert!
#[allow(clippy::too_many_arguments)]
pub fn moe_inkling2_grouped_batch(
    gu_type: GgmlType,
    w_gu_all: &[u8],
    gu_expert_bytes: usize,
    gu_row_bytes: usize,
    gu_scales: Option<&[f32]>,
    dn_type: GgmlType,
    w_dn_all: &[u8],
    dn_expert_bytes: usize,
    dn_row_bytes: usize,
    dn_scales: Option<&[f32]>,
    n_embd: usize,
    n_ff: usize,
    beta: f32,
    linear_beta: f32,
    batch: usize,
    ffn_normed_batch: &[f32], // `[batch * n_embd]`
    active_experts: &[(usize, Vec<(usize, f32)>)], // `(expert_id, [(tok_idx, weight)])`
    out_batch: &mut [f32], // `[batch * n_embd]`
) {
    let n_active = active_experts.len();
    if n_active == 0 {
        out_batch.fill(0.0);
        return;
    }

    // Sort active experts by token count DESCENDING (LPT) so multi-token heavy experts start first
    // and never become tail stragglers at the thread-pool barrier!
    let mut order: Vec<usize> = (0..n_active).collect();
    order.sort_unstable_by(|&a, &b| active_experts[b].1.len().cmp(&active_experts[a].1.len()));

    // Pre-quantize all `batch` `ffn_normed` vectors ONCE!
    let mut in_q8_0: Vec<Vec<BlockQ8_0>> = Vec::new();
    let mut in_q8_k: Vec<Vec<BlockQ8K>> = Vec::new();
    if uses_q8_0(gu_type) {
        in_q8_0.resize_with(batch, Vec::new);
        for t in 0..batch {
            quantize_row_q8_0(&ffn_normed_batch[t * n_embd..(t + 1) * n_embd], &mut in_q8_0[t]);
        }
    } else if uses_q8_k(gu_type) {
        in_q8_k.resize_with(batch, Vec::new);
        for t in 0..batch {
            quantize_row_q8_k(&ffn_normed_batch[t * n_embd..(t + 1) * n_embd], &mut in_q8_k[t]);
        }
    }

    let inv_beta = 1.0 / beta;
    let inv_lb = if linear_beta > 0.0 { 1.0 / linear_beta } else { 0.0 };
    let dn_q8_0 = uses_q8_0(dn_type);
    let dn_q8_k = uses_q8_k(dn_type);
    #[cfg(target_arch = "aarch64")]
    let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(target_arch = "aarch64")]
    let has_i8mm = std::arch::is_aarch64_feature_detected!("i8mm");

    // Allocate per-active-expert contiguous output slots (`sum(m) * n_embd`) so dynamic LPT
    // work-stealing writes disjointly and the final reduction sums experts in deterministic
    // `active_experts` order (bit-exact FP32 determinism across runs and thread counts!).
    let mut exp_slot_offsets: Vec<usize> = Vec::with_capacity(n_active);
    let mut total_routed_tokens = 0usize;
    for (_, toks) in active_experts {
        exp_slot_offsets.push(total_routed_tokens);
        total_routed_tokens += toks.len();
    }
    let mut exp_outs = vec![0.0f32; total_routed_tokens * n_embd];
    let p_eouts = SyncMutPtr(exp_outs.as_mut_ptr());
    let cursor = std::sync::atomic::AtomicUsize::new(0);

    pool::dispatch(|_tid, _nt| {
        let mut situ_buf: Vec<f32> = Vec::new();
        let mut dq0_buf: Vec<Vec<BlockQ8_0>> = Vec::new();
        let mut dqk_buf: Vec<Vec<BlockQ8K>> = Vec::new();
        #[cfg(target_arch = "aarch64")]
        let mut g_vals = [0.0f32; 16];
        #[cfg(target_arch = "aarch64")]
        let mut u_vals = [0.0f32; 16];
        #[cfg(target_arch = "aarch64")]
        let mut d_vals = [0.0f32; 16];
        #[cfg(target_arch = "aarch64")]
        let mut d_vals_b = [0.0f32; 16];

        loop {
            let ord_idx = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if ord_idx >= n_active {
                break;
            }
            let act_idx = order[ord_idx];
            let (e, ref toks) = active_experts[act_idx];
            let m = toks.len();
            let my_exp_out = unsafe {
                std::slice::from_raw_parts_mut(
                    p_eouts.ptr().add(exp_slot_offsets[act_idx] * n_embd),
                    m * n_embd,
                )
            };
            situ_buf.resize(m * n_ff, 0.0);
            let gu_sc = gu_scales.map_or(1.0, |s| s[e]);
            let dn_sc = dn_scales.map_or(1.0, |s| s[e]);
            let gu_base = e * gu_expert_bytes;

            // 1. Stream W_gate_up[e] ONCE across all `m` tokens routed to expert `e`!
            #[cfg(target_arch = "aarch64")]
            let use_i8mm_gu = has_i8mm && m >= 2 && m <= 16 && matches!(gu_type, GgmlType::IQ2S | GgmlType::IQ4XS);
            #[cfg(not(target_arch = "aarch64"))]
            let use_i8mm_gu = false;
            #[cfg(target_arch = "aarch64")]
            let use_unpack_once_gu = !use_i8mm_gu
                && has_dotprod
                && m >= 2
                && m <= 16
                && matches!(
                    gu_type,
                    GgmlType::IQ2XXS | GgmlType::IQ1S | GgmlType::IQ1M | GgmlType::IQ2S | GgmlType::IQ2XS | GgmlType::IQ4XS
                );
            #[cfg(not(target_arch = "aarch64"))]
            let use_unpack_once_gu = false;

            if use_i8mm_gu {
                #[cfg(target_arch = "aarch64")]
                {
                    let n_pairs = (m + 1) / 2;
                    let mut pairs: Vec<PackedQ8KPair> = Vec::with_capacity(n_pairs);
                    for p in 0..n_pairs {
                        let t0 = toks[p * 2].0;
                        let t1 = if p * 2 + 1 < m { Some(in_q8_k[toks[p * 2 + 1].0].as_slice()) } else { None };
                        pairs.push(pack_q8k_pair(&in_q8_k[t0], t1));
                    }
                    // Pair `rg[r]` as row A and `ru[r]` as row B in ONE `smmla` 2×2P tile (zero odd-row remainder!)
                    for r in 0..n_ff {
                        let rg = &w_gu_all[gu_base + r * gu_row_bytes..gu_base + (r + 1) * gu_row_bytes];
                        let ru = &w_gu_all[gu_base + (n_ff + r) * gu_row_bytes..gu_base + (n_ff + r + 1) * gu_row_bytes];
                        let mut p_off = 0usize;
                        while p_off + 4 <= n_pairs {
                            if gu_type == GgmlType::IQ2S {
                                unsafe { i8mm_iq2s_2x2p::<4>(rg, ru, &pairs[p_off..p_off + 4], p_off * 2, &mut g_vals[..m], &mut u_vals[..m]) };
                            } else {
                                unsafe { i8mm_iq4xs_2x2p::<4>(rg, ru, &pairs[p_off..p_off + 4], p_off * 2, &mut g_vals[..m], &mut u_vals[..m]) };
                            }
                            p_off += 4;
                        }
                        if p_off + 3 <= n_pairs {
                            if gu_type == GgmlType::IQ2S {
                                unsafe { i8mm_iq2s_2x2p::<3>(rg, ru, &pairs[p_off..p_off + 3], p_off * 2, &mut g_vals[..m], &mut u_vals[..m]) };
                            } else {
                                unsafe { i8mm_iq4xs_2x2p::<3>(rg, ru, &pairs[p_off..p_off + 3], p_off * 2, &mut g_vals[..m], &mut u_vals[..m]) };
                            }
                            p_off += 3;
                        }
                        if p_off + 2 <= n_pairs {
                            if gu_type == GgmlType::IQ2S {
                                unsafe { i8mm_iq2s_2x2p::<2>(rg, ru, &pairs[p_off..p_off + 2], p_off * 2, &mut g_vals[..m], &mut u_vals[..m]) };
                            } else {
                                unsafe { i8mm_iq4xs_2x2p::<2>(rg, ru, &pairs[p_off..p_off + 2], p_off * 2, &mut g_vals[..m], &mut u_vals[..m]) };
                            }
                            p_off += 2;
                        }
                        if p_off < n_pairs {
                            if gu_type == GgmlType::IQ2S {
                                unsafe { i8mm_iq2s_2x2p::<1>(rg, ru, &pairs[p_off..p_off + 1], p_off * 2, &mut g_vals[..m], &mut u_vals[..m]) };
                            } else {
                                unsafe { i8mm_iq4xs_2x2p::<1>(rg, ru, &pairs[p_off..p_off + 1], p_off * 2, &mut g_vals[..m], &mut u_vals[..m]) };
                            }
                        }
                        for ti in 0..m {
                            let g = g_vals[ti] * gu_sc;
                            let u = u_vals[ti] * gu_sc;
                            let act_g = beta * (g * inv_beta).tanh() / (1.0 + (-g).exp());
                            let act_u = if linear_beta > 0.0 { linear_beta * (u * inv_lb).tanh() } else { u };
                            situ_buf[ti * n_ff + r] = act_g * act_u;
                        }
                    }
                }
            } else if use_unpack_once_gu {
                #[cfg(target_arch = "aarch64")]
                {
                    let qk_refs: Vec<&[BlockQ8K]> = toks.iter().map(|&(tok, _)| in_q8_k[tok].as_slice()).collect();
                    let qk_owned: Vec<Vec<BlockQ8K>> = if matches!(gu_type, GgmlType::IQ2S | GgmlType::IQ2XS | GgmlType::IQ4XS) {
                        toks.iter().map(|&(tok, _)| in_q8_k[tok].clone()).collect()
                    } else {
                        Vec::new()
                    };
                    for r in 0..n_ff {
                        let rg = &w_gu_all[gu_base + r * gu_row_bytes..gu_base + (r + 1) * gu_row_bytes];
                        let ru = &w_gu_all[gu_base + (n_ff + r) * gu_row_bytes..gu_base + (n_ff + r + 1) * gu_row_bytes];
                        match gu_type {
                            GgmlType::IQ2XXS => unsafe {
                                neon_dotprod_matmat_iq2_xxs_row_refs(rg, &qk_refs, &mut g_vals[..m]);
                                neon_dotprod_matmat_iq2_xxs_row_refs(ru, &qk_refs, &mut u_vals[..m]);
                            },
                            GgmlType::IQ1S => unsafe {
                                neon_dotprod_matmat_iq1_s_row_refs(rg, &qk_refs, &mut g_vals[..m]);
                                neon_dotprod_matmat_iq1_s_row_refs(ru, &qk_refs, &mut u_vals[..m]);
                            },
                            GgmlType::IQ1M => unsafe {
                                neon_dotprod_matmat_iq1_m_row_refs(rg, &qk_refs, &mut g_vals[..m]);
                                neon_dotprod_matmat_iq1_m_row_refs(ru, &qk_refs, &mut u_vals[..m]);
                            },
                            GgmlType::IQ2S => unsafe {
                                neon_dotprod_matmat_iq2_s_row(rg, &qk_owned, &mut g_vals[..m]);
                                neon_dotprod_matmat_iq2_s_row(ru, &qk_owned, &mut u_vals[..m]);
                            },
                            GgmlType::IQ4XS => unsafe {
                                neon_dotprod_matmat_iq4_xs_row(rg, &qk_owned, &mut g_vals[..m]);
                                neon_dotprod_matmat_iq4_xs_row(ru, &qk_owned, &mut u_vals[..m]);
                            },
                            _ => unsafe {
                                neon_dotprod_matmat_iq2_xs_row(rg, &qk_owned, &mut g_vals[..m]);
                                neon_dotprod_matmat_iq2_xs_row(ru, &qk_owned, &mut u_vals[..m]);
                            },
                        }
                        for ti in 0..m {
                            let g = g_vals[ti] * gu_sc;
                            let u = u_vals[ti] * gu_sc;
                            let act_g = beta * (g * inv_beta).tanh() / (1.0 + (-g).exp());
                            let act_u = if linear_beta > 0.0 { linear_beta * (u * inv_lb).tanh() } else { u };
                            situ_buf[ti * n_ff + r] = act_g * act_u;
                        }
                    }
                }
            } else {
                for r in 0..n_ff {
                    let rg = &w_gu_all[gu_base + r * gu_row_bytes..gu_base + (r + 1) * gu_row_bytes];
                    let ru = &w_gu_all[gu_base + (n_ff + r) * gu_row_bytes..gu_base + (n_ff + r + 1) * gu_row_bytes];
                    for (ti, &(tok, _)) in toks.iter().enumerate() {
                        let x = &ffn_normed_batch[tok * n_embd..(tok + 1) * n_embd];
                        let q0: &[BlockQ8_0] = if in_q8_0.is_empty() { &[] } else { &in_q8_0[tok] };
                        let qk: &[BlockQ8K] = if in_q8_k.is_empty() { &[] } else { &in_q8_k[tok] };
                        let (mut g, mut u) = {
                            #[cfg(target_arch = "aarch64")]
                            {
                                if has_dotprod {
                                    match gu_type {
                                        GgmlType::IQ2S => unsafe { neon_dotprod_vec_dot_iq2_s_q8_k_pair(rg, ru, qk) },
                                        GgmlType::IQ2XS => unsafe { neon_dotprod_vec_dot_iq2_xs_q8_k_pair(rg, ru, qk) },
                                        GgmlType::IQ2XXS => unsafe { neon_dotprod_vec_dot_iq2_xxs_q8_k_pair(rg, ru, qk) },
                                        GgmlType::IQ1S => unsafe { neon_dotprod_vec_dot_iq1_s_q8_k_pair(rg, ru, qk) },
                                        GgmlType::IQ1M => unsafe { neon_dotprod_vec_dot_iq1_m_q8_k_pair(rg, ru, qk) },
                                        _ => (
                                            eval_row_prequant(gu_type, rg, x, q0, qk),
                                            eval_row_prequant(gu_type, ru, x, q0, qk),
                                        ),
                                    }
                                } else {
                                    (
                                        eval_row_prequant(gu_type, rg, x, q0, qk),
                                        eval_row_prequant(gu_type, ru, x, q0, qk),
                                    )
                                }
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                (
                                    eval_row_prequant(gu_type, rg, x, q0, qk),
                                    eval_row_prequant(gu_type, ru, x, q0, qk),
                                )
                            }
                        };
                        g *= gu_sc;
                        u *= gu_sc;
                        let act_g = beta * (g * inv_beta).tanh() / (1.0 + (-g).exp());
                        let act_u = if linear_beta > 0.0 { linear_beta * (u * inv_lb).tanh() } else { u };
                        situ_buf[ti * n_ff + r] = act_g * act_u;
                    }
                }
            }

            // 2. Quantize the `m` `situ_buf` activations
            if dn_q8_0 {
                if dq0_buf.len() < m { dq0_buf.resize_with(m, Vec::new); }
                for ti in 0..m {
                    quantize_row_q8_0(&situ_buf[ti * n_ff..(ti + 1) * n_ff], &mut dq0_buf[ti]);
                }
            } else if dn_q8_k {
                if dqk_buf.len() < m { dqk_buf.resize_with(m, Vec::new); }
                for ti in 0..m {
                    quantize_row_q8_k(&situ_buf[ti * n_ff..(ti + 1) * n_ff], &mut dqk_buf[ti]);
                }
            }

            // 3. Stream W_down[e] ONCE across all `m` tokens and accumulate into `my_out`!
            let dn_base = e * dn_expert_bytes;
            #[cfg(target_arch = "aarch64")]
            let use_i8mm_dn = has_i8mm && m >= 2 && m <= 16 && matches!(dn_type, GgmlType::IQ4NL | GgmlType::Q2_0 | GgmlType::IQ4XS);
            #[cfg(not(target_arch = "aarch64"))]
            let use_i8mm_dn = false;
            #[cfg(target_arch = "aarch64")]
            let use_unpack_once_dn = !use_i8mm_dn && has_dotprod && m >= 2 && m <= 16 && matches!(dn_type, GgmlType::IQ4NL | GgmlType::Q2_0);
            #[cfg(not(target_arch = "aarch64"))]
            let use_unpack_once_dn = false;

            if use_i8mm_dn {
                #[cfg(target_arch = "aarch64")]
                {
                    let n_pairs = (m + 1) / 2;
                    if dn_type == GgmlType::IQ4XS {
                        let mut pairs: Vec<PackedQ8KPair> = Vec::with_capacity(n_pairs);
                        for p in 0..n_pairs {
                            let t1 = if p * 2 + 1 < m { Some(dqk_buf[p * 2 + 1].as_slice()) } else { None };
                            pairs.push(pack_q8k_pair(&dqk_buf[p * 2], t1));
                        }
                        let mut r = 0usize;
                        while r + 2 <= n_embd {
                            let s0 = dn_base + r * dn_row_bytes;
                            let s1 = s0 + dn_row_bytes;
                            let row0 = &w_dn_all[s0..s0 + dn_row_bytes];
                            let row1 = &w_dn_all[s1..s1 + dn_row_bytes];
                            let mut p_off = 0usize;
                            while p_off + 4 <= n_pairs {
                                unsafe { i8mm_iq4xs_2x2p::<4>(row0, row1, &pairs[p_off..p_off + 4], p_off * 2, &mut d_vals[..m], &mut d_vals_b[..m]) };
                                p_off += 4;
                            }
                            if p_off + 3 <= n_pairs {
                                unsafe { i8mm_iq4xs_2x2p::<3>(row0, row1, &pairs[p_off..p_off + 3], p_off * 2, &mut d_vals[..m], &mut d_vals_b[..m]) };
                                p_off += 3;
                            }
                            if p_off + 2 <= n_pairs {
                                unsafe { i8mm_iq4xs_2x2p::<2>(row0, row1, &pairs[p_off..p_off + 2], p_off * 2, &mut d_vals[..m], &mut d_vals_b[..m]) };
                                p_off += 2;
                            }
                            if p_off < n_pairs {
                                unsafe { i8mm_iq4xs_2x2p::<1>(row0, row1, &pairs[p_off..p_off + 1], p_off * 2, &mut d_vals[..m], &mut d_vals_b[..m]) };
                            }
                            for (ti, &(_tok, w_tok)) in toks.iter().enumerate() {
                                let ew = w_tok * dn_sc;
                                my_exp_out[ti * n_embd + r] = ew * d_vals[ti];
                                my_exp_out[ti * n_embd + r + 1] = ew * d_vals_b[ti];
                            }
                            r += 2;
                        }
                        if r < n_embd {
                            let s0 = dn_base + r * dn_row_bytes;
                            let row0 = &w_dn_all[s0..s0 + dn_row_bytes];
                            for (ti, &(_tok, w_tok)) in toks.iter().enumerate() {
                                my_exp_out[ti * n_embd + r] = (w_tok * dn_sc) * vec_dot_iq4_xs_q8_k(row0, &dqk_buf[ti]);
                            }
                        }
                    } else {
                        let mut pairs: Vec<PackedQ8_0Pair> = Vec::with_capacity(n_pairs);
                        for p in 0..n_pairs {
                            let t1 = if p * 2 + 1 < m { Some(dq0_buf[p * 2 + 1].as_slice()) } else { None };
                            pairs.push(pack_q8_0_pair(&dq0_buf[p * 2], t1));
                        }
                        let mut r = 0usize;
                        while r + 2 <= n_embd {
                            let s0 = dn_base + r * dn_row_bytes;
                            let s1 = s0 + dn_row_bytes;
                            let row0 = &w_dn_all[s0..s0 + dn_row_bytes];
                            let row1 = &w_dn_all[s1..s1 + dn_row_bytes];
                            let mut p_off = 0usize;
                            while p_off + 4 <= n_pairs {
                                if dn_type == GgmlType::IQ4NL {
                                    unsafe { i8mm_iq4_nl_2x2p::<4>(row0, row1, &pairs[p_off..p_off + 4], p_off * 2, &mut d_vals[..m], &mut d_vals_b[..m]) };
                                } else {
                                    unsafe { i8mm_q2_0_2x2p::<4>(row0, row1, &pairs[p_off..p_off + 4], p_off * 2, &mut d_vals[..m], &mut d_vals_b[..m]) };
                                }
                                p_off += 4;
                            }
                            if p_off + 3 <= n_pairs {
                                if dn_type == GgmlType::IQ4NL {
                                    unsafe { i8mm_iq4_nl_2x2p::<3>(row0, row1, &pairs[p_off..p_off + 3], p_off * 2, &mut d_vals[..m], &mut d_vals_b[..m]) };
                                } else {
                                    unsafe { i8mm_q2_0_2x2p::<3>(row0, row1, &pairs[p_off..p_off + 3], p_off * 2, &mut d_vals[..m], &mut d_vals_b[..m]) };
                                }
                                p_off += 3;
                            }
                            if p_off + 2 <= n_pairs {
                                if dn_type == GgmlType::IQ4NL {
                                    unsafe { i8mm_iq4_nl_2x2p::<2>(row0, row1, &pairs[p_off..p_off + 2], p_off * 2, &mut d_vals[..m], &mut d_vals_b[..m]) };
                                } else {
                                    unsafe { i8mm_q2_0_2x2p::<2>(row0, row1, &pairs[p_off..p_off + 2], p_off * 2, &mut d_vals[..m], &mut d_vals_b[..m]) };
                                }
                                p_off += 2;
                            }
                            if p_off < n_pairs {
                                if dn_type == GgmlType::IQ4NL {
                                    unsafe { i8mm_iq4_nl_2x2p::<1>(row0, row1, &pairs[p_off..p_off + 1], p_off * 2, &mut d_vals[..m], &mut d_vals_b[..m]) };
                                } else {
                                    unsafe { i8mm_q2_0_2x2p::<1>(row0, row1, &pairs[p_off..p_off + 1], p_off * 2, &mut d_vals[..m], &mut d_vals_b[..m]) };
                                }
                            }
                            for (ti, &(_tok, w_tok)) in toks.iter().enumerate() {
                                let ew = w_tok * dn_sc;
                                my_exp_out[ti * n_embd + r] = ew * d_vals[ti];
                                my_exp_out[ti * n_embd + r + 1] = ew * d_vals_b[ti];
                            }
                            r += 2;
                        }
                        if r < n_embd {
                            let s0 = dn_base + r * dn_row_bytes;
                            let row0 = &w_dn_all[s0..s0 + dn_row_bytes];
                            let q0_refs: Vec<&[BlockQ8_0]> = (0..m).map(|ti| dq0_buf[ti].as_slice()).collect();
                            if dn_type == GgmlType::IQ4NL {
                                unsafe { neon_dotprod_matmat_iq4_nl_row(row0, &q0_refs, &mut d_vals[..m]) };
                            } else {
                                unsafe { neon_dotprod_matmat_q2_0_row(row0, &q0_refs, &mut d_vals[..m]) };
                            }
                            for (ti, &(_tok, w_tok)) in toks.iter().enumerate() {
                                my_exp_out[ti * n_embd + r] = (w_tok * dn_sc) * d_vals[ti];
                            }
                        }
                    }
                }
            } else if use_unpack_once_dn {
                #[cfg(target_arch = "aarch64")]
                {
                    let q0_refs: Vec<&[BlockQ8_0]> = (0..m).map(|ti| dq0_buf[ti].as_slice()).collect();
                    for r in 0..n_embd {
                        let s0 = dn_base + r * dn_row_bytes;
                        let row = &w_dn_all[s0..s0 + dn_row_bytes];
                        if dn_type == GgmlType::IQ4NL {
                            unsafe { neon_dotprod_matmat_iq4_nl_row(row, &q0_refs, &mut d_vals[..m]) };
                        } else {
                            unsafe { neon_dotprod_matmat_q2_0_row(row, &q0_refs, &mut d_vals[..m]) };
                        }
                        for (ti, &(_tok, w_tok)) in toks.iter().enumerate() {
                            my_exp_out[ti * n_embd + r] = (w_tok * dn_sc) * d_vals[ti];
                        }
                    }
                }
            } else {
                let mut r = 0usize;
                while r + 2 <= n_embd {
                    let s0 = dn_base + r * dn_row_bytes;
                    let s1 = s0 + dn_row_bytes;
                    let row0 = &w_dn_all[s0..s0 + dn_row_bytes];
                    let row1 = &w_dn_all[s1..s1 + dn_row_bytes];
                    for (ti, &(_tok, w_tok)) in toks.iter().enumerate() {
                        let ew = w_tok * dn_sc;
                        let x = &situ_buf[ti * n_ff..(ti + 1) * n_ff];
                        let q0: &[BlockQ8_0] = if dn_q8_0 { &dq0_buf[ti] } else { &[] };
                        let qk: &[BlockQ8K] = if dn_q8_k { &dqk_buf[ti] } else { &[] };
                        let (v0, v1) = {
                            #[cfg(target_arch = "aarch64")]
                            {
                                if has_dotprod && dn_type == GgmlType::IQ4NL {
                                    unsafe { neon_dotprod_vec_dot_iq4_nl_q8_0_pair(row0, row1, q0) }
                                } else if has_dotprod && dn_type == GgmlType::Q2_0 {
                                    unsafe { neon_dotprod_vec_dot_q2_0_q8_0_pair(row0, row1, q0) }
                                } else {
                                    (
                                        eval_row_prequant(dn_type, row0, x, q0, qk),
                                        eval_row_prequant(dn_type, row1, x, q0, qk),
                                    )
                                }
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                (
                                    eval_row_prequant(dn_type, row0, x, q0, qk),
                                    eval_row_prequant(dn_type, row1, x, q0, qk),
                                )
                            }
                        };
                        my_exp_out[ti * n_embd + r] = ew * v0;
                        my_exp_out[ti * n_embd + r + 1] = ew * v1;
                    }
                    r += 2;
                }
                if r < n_embd {
                    let s0 = dn_base + r * dn_row_bytes;
                    let row0 = &w_dn_all[s0..s0 + dn_row_bytes];
                    for (ti, &(_tok, w_tok)) in toks.iter().enumerate() {
                        let ew = w_tok * dn_sc;
                        let x = &situ_buf[ti * n_ff..(ti + 1) * n_ff];
                        let q0: &[BlockQ8_0] = if dn_q8_0 { &dq0_buf[ti] } else { &[] };
                        let qk: &[BlockQ8K] = if dn_q8_k { &dqk_buf[ti] } else { &[] };
                        my_exp_out[ti * n_embd + r] = ew * eval_row_prequant(dn_type, row0, x, q0, qk);
                    }
                }
            }
        }
    });

    // Deterministic reduction in `active_experts` order into `out_batch`
    out_batch.fill(0.0);
    for (act_idx, (_e, toks)) in active_experts.iter().enumerate() {
        let base_slot = exp_slot_offsets[act_idx];
        for (ti, &(tok, _w_tok)) in toks.iter().enumerate() {
            let src = &exp_outs[(base_slot + ti) * n_embd..(base_slot + ti + 1) * n_embd];
            let dst = &mut out_batch[tok * n_embd..(tok + 1) * n_embd];
            for r in 0..n_embd {
                dst[r] += src[r];
            }
        }
    }
}

/// Fast `Q8_0` KV-cache dot product: `sum_i q[i] * (f16_to_f32(k_sc[i/32]) * k_q8[i])`.
#[inline]
pub fn dot_f32_q8_0_kv(q: &[f32], k_q8: &[i8], k_sc: &[u16]) -> f32 {
    debug_assert_eq!(q.len(), k_q8.len());
    debug_assert_eq!(q.len(), k_sc.len() * 32);

    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon_dot_f32_q8_0_kv(q, k_q8, k_sc) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { avx2_dot_f32_q8_0_kv(q, k_q8, k_sc) };
        }
    }
    let mut total = 0.0f32;
    for (b, &sc_bits) in k_sc.iter().enumerate() {
        let d = crate::quant::f16_to_f32(sc_bits);
        let base = b * 32;
        let mut s = 0.0f32;
        for i in 0..32 {
            s += q[base + i] * (k_q8[base + i] as f32);
        }
        total += d * s;
    }
    total
}

/// Fast `Q8_0` KV-cache axpy: `out[i] += weight * (f16_to_f32(v_sc[i/32]) * v_q8[i])`.
#[inline]
pub fn axpy_f32_q8_0_kv(out: &mut [f32], v_q8: &[i8], v_sc: &[u16], weight: f32) {
    debug_assert_eq!(out.len(), v_q8.len());
    debug_assert_eq!(out.len(), v_sc.len() * 32);

    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon_axpy_f32_q8_0_kv(out, v_q8, v_sc, weight) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { avx2_axpy_f32_q8_0_kv(out, v_q8, v_sc, weight) };
            return;
        }
    }
    for (b, &sc_bits) in v_sc.iter().enumerate() {
        let w = weight * crate::quant::f16_to_f32(sc_bits);
        let base = b * 32;
        for i in 0..32 {
            out[base + i] += w * (v_q8[base + i] as f32);
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_dot_f32_q8_0_kv(q: &[f32], k_q8: &[i8], k_sc: &[u16]) -> f32 {
    use std::arch::aarch64::*;
    let mut total = 0.0f32;
    let qp = q.as_ptr();
    let kp = k_q8.as_ptr();
    for (b, &sc_bits) in k_sc.iter().enumerate() {
        let d = crate::quant::f16_to_f32(sc_bits);
        let base = b * 32;
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        for chunk in 0..2usize {
            let off = base + chunk * 16;
            let k16 = vld1q_s8(kp.add(off));
            let k_lo16 = vmovl_s8(vget_low_s8(k16));
            let k_hi16 = vmovl_s8(vget_high_s8(k16));
            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(k_lo16)));
            let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(k_lo16)));
            let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(k_hi16)));
            let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(k_hi16)));
            acc0 = vfmaq_f32(acc0, vld1q_f32(qp.add(off)), f0);
            acc1 = vfmaq_f32(acc1, vld1q_f32(qp.add(off + 4)), f1);
            acc0 = vfmaq_f32(acc0, vld1q_f32(qp.add(off + 8)), f2);
            acc1 = vfmaq_f32(acc1, vld1q_f32(qp.add(off + 12)), f3);
        }
        total += d * vaddvq_f32(vaddq_f32(acc0, acc1));
    }
    total
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_axpy_f32_q8_0_kv(out: &mut [f32], v_q8: &[i8], v_sc: &[u16], weight: f32) {
    use std::arch::aarch64::*;
    let op = out.as_mut_ptr();
    let vp = v_q8.as_ptr();
    for (b, &sc_bits) in v_sc.iter().enumerate() {
        let vw = vdupq_n_f32(weight * crate::quant::f16_to_f32(sc_bits));
        let base = b * 32;
        for chunk in 0..2usize {
            let off = base + chunk * 16;
            let v16 = vld1q_s8(vp.add(off));
            let v_lo16 = vmovl_s8(vget_low_s8(v16));
            let v_hi16 = vmovl_s8(vget_high_s8(v16));
            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v_lo16)));
            let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(v_lo16)));
            let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v_hi16)));
            let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(v_hi16)));
            vst1q_f32(op.add(off), vfmaq_f32(vld1q_f32(op.add(off)), f0, vw));
            vst1q_f32(op.add(off + 4), vfmaq_f32(vld1q_f32(op.add(off + 4)), f1, vw));
            vst1q_f32(op.add(off + 8), vfmaq_f32(vld1q_f32(op.add(off + 8)), f2, vw));
            vst1q_f32(op.add(off + 12), vfmaq_f32(vld1q_f32(op.add(off + 12)), f3, vw));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_f32_q8_0_kv(q: &[f32], k_q8: &[i8], k_sc: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let mut total = 0.0f32;
    let qp = q.as_ptr();
    let kp = k_q8.as_ptr();
    for (b, &sc_bits) in k_sc.iter().enumerate() {
        let d = crate::quant::f16_to_f32(sc_bits);
        let base = b * 32;
        let mut acc = _mm256_setzero_ps();
        for c in 0..4usize {
            let off = base + c * 8;
            let k8 = _mm_loadl_epi64(kp.add(off) as *const __m128i);
            let kf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k8));
            let qf = _mm256_loadu_ps(qp.add(off));
            acc = _mm256_fmadd_ps(qf, kf, acc);
        }
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let s4 = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, sh);
        let s1 = _mm_add_ss(s2, _mm_movehl_ps(sh, s2));
        total += d * _mm_cvtss_f32(s1);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_axpy_f32_q8_0_kv(out: &mut [f32], v_q8: &[i8], v_sc: &[u16], weight: f32) {
    use std::arch::x86_64::*;
    let op = out.as_mut_ptr();
    let vp = v_q8.as_ptr();
    for (b, &sc_bits) in v_sc.iter().enumerate() {
        let vw = _mm256_set1_ps(weight * crate::quant::f16_to_f32(sc_bits));
        let base = b * 32;
        for c in 0..4usize {
            let off = base + c * 8;
            let v8 = _mm_loadl_epi64(vp.add(off) as *const __m128i);
            let vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8));
            let cur = _mm256_loadu_ps(op.add(off));
            _mm256_storeu_ps(op.add(off), _mm256_fmadd_ps(vf, vw, cur));
        }
    }
}
