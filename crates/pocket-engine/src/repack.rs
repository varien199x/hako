//! Pure-Rust Mobile GGUF v3 Repacker & Quantizer (`pocket repack`).
//!
//! Capabilities:
//! 1. Quantize uncompressed `BF16`/`F16`/`F32` `token_embd.weight` to `Q6_K` or `Q8_0`
//!    (e.g. shrinks Inkling-2-Mini's 926 MB cold BF16 embedding table to ~380 MB `Q6_K`!).
//! 2. Reorder tensors by access temperature for mobile `mmap` page-cache locality:
//!    `[hot dense prefix (norms, attn, routers, loop_ctrls, output.weight)] -> [MoE experts] -> [cold token_embd.weight]`
//!    with configurable alignment (e.g. 16 KB page-aligned for Android 15/16).
//! 3. Quantize companion `Q8_0` DSpark / DFlash-2 drafters to `IQ4_XS`, `Q4_0`, or `Q4_K`
//!    (shrinks `dspark-Inkling-2-Mini-Q8_0.gguf` from 385 MB -> ~195 MB while preserving
//!    1D norms, biases, `ctx_mix`, and `mask_embd` in full precision).
//! 4. Streams directly to a `BufWriter<File>` so multi-gigabyte GGUFs repack with tiny RAM!

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use crate::error::{PocketError, Result};
use crate::gguf::{align_up, GgmlType, GgufFile, TensorInfo, GGUF_MAGIC};
use crate::iq_grids::KVALUES_IQ4NL;
use crate::pool;
use crate::quant::{dequantize_row, f16_to_f32, f32_to_f16};

#[derive(Debug, Clone)]
pub struct RepackOptions {
    /// Target quantization for `token_embd.weight` if currently BF16/F16/F32 (`None` = keep).
    pub embd_quant: Option<GgmlType>,
    /// Target quantization for 2D projection weights in drafter (`dflash`/`dspark`) GGUFs (`None` = keep).
    pub drafter_quant: Option<GgmlType>,
    /// Also quantize `markov_w1.weight` / `markov_w2.weight` in DSpark drafters (default: true).
    pub quantize_markov: bool,
    /// Reorder tensors by temperature: `[hot dense] -> [MoE experts] -> [cold token_embd]`.
    pub reorder_mobile: bool,
    /// GGUF `general.alignment` (must be power of 2, multiple of 32; e.g. 32 or 16384).
    pub alignment: usize,
}

impl Default for RepackOptions {
    fn default() -> Self {
        Self {
            embd_quant: Some(GgmlType::Q6K),
            drafter_quant: Some(GgmlType::IQ4XS),
            quantize_markov: true,
            reorder_mobile: true,
            alignment: 16384,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RepackReport {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub tensors_total: usize,
    pub tensors_quantized: usize,
    pub reordered: bool,
    pub alignment: usize,
    pub elapsed_ms: f64,
}

/// Temperature bucket for mobile mmap locality ordering.
fn tensor_temperature(name: &str) -> u8 {
    // 0 = Hot dense prefix: norms, biases, routers, loop controllers, attn projections, lm_head (`output.weight`)
    // 1 = Sparse MoE experts (`*_exps*`)
    // 2 = Cold giant embedding lookup table (`token_embd.weight`)
    if name == "token_embd.weight" {
        2
    } else if name.contains("_exps") || name.contains("experts") {
        1
    } else {
        0
    }
}

fn should_quantize_drafter_tensor(info: &TensorInfo, quantize_markov: bool) -> bool {
    if info.n_dims < 2 {
        return false;
    }
    let name = info.name.as_str();
    // Always preserve norms, biases, tiny ctx_mix, and learned mask_embd in original precision
    if name.contains("norm")
        || name.ends_with(".bias")
        || name.contains("ctx_mix")
        || name == "mask_embd.weight"
    {
        return false;
    }
    if !quantize_markov && (name.starts_with("markov_") || name.starts_with("joint_proj")) {
        return false;
    }
    // Only quantize high-bit tensors (F32, F16, BF16, Q8_0)
    matches!(
        info.ggml_type,
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::Q8_0
    )
}

fn is_supported_repack_quant(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::IQ4XS | GgmlType::Q6K | GgmlType::Q4K
    )
}

/// Quantize a contiguous row of floats into GGML `Q8_0` bytes (34 B per 32 elems).
pub fn quantize_row_q8_0_bytes(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % 32, 0);
    debug_assert_eq!(dst.len(), (src.len() / 32) * 34);
    for (b, chunk) in src.as_chunks::<32>().0.iter().enumerate() {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let blk = &mut dst[b * 34..(b + 1) * 34];
        blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for i in 0..32 {
            blk[2 + i] = (chunk[i] * id).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

/// Quantize a contiguous row of floats into GGML `Q4_0` bytes (18 B per 32 elems).
pub fn quantize_row_q4_0_bytes(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % 32, 0);
    debug_assert_eq!(dst.len(), (src.len() / 32) * 18);
    for (b, chunk) in src.as_chunks::<32>().0.iter().enumerate() {
        let mut amax = 0.0f32;
        let mut max_v = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
                max_v = v;
            }
        }
        let d = max_v / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let blk = &mut dst[b * 18..(b + 1) * 18];
        blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..16 {
            let q0 = ((chunk[j] * id + 8.5).floor() as i32).clamp(0, 15) as u8;
            let q1 = ((chunk[j + 16] * id + 8.5).floor() as i32).clamp(0, 15) as u8;
            blk[2 + j] = q0 | (q1 << 4);
        }
    }
}

#[inline]
fn nearest_iq4nl_index(val: f32) -> usize {
    // KVALUES_IQ4NL is strictly ascending: 16 entries in [-127, 113]
    let mut best_i = 0usize;
    let mut best_e = (val - KVALUES_IQ4NL[0] as f32).abs();
    for (i, &kv) in KVALUES_IQ4NL.iter().enumerate().skip(1) {
        let e = (val - kv as f32).abs();
        if e < best_e {
            best_e = e;
            best_i = i;
        }
    }
    best_i
}

/// Find MSE-optimal signed scale `d` for a 32-element sub-block using the `KVALUES_IQ4NL` codebook.
fn best_iq4_subblock_scale(x: &[f32]) -> f32 {
    let mut amax = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        return 0.0;
    }
    let mut best_d = amax / 127.0;
    let mut best_err = f32::INFINITY;
    for sign in [1.0f32, -1.0f32] {
        let mut d = sign * (amax / 120.0);
        for _iter in 0..2 {
            let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
            let mut sum_xk = 0.0f32;
            let mut sum_kk = 0.0f32;
            for &v in x {
                let k = KVALUES_IQ4NL[nearest_iq4nl_index(v * inv_d)] as f32;
                sum_xk += v * k;
                sum_kk += k * k;
            }
            if sum_kk > 0.0 {
                d = sum_xk / sum_kk;
            }
        }
        let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut err = 0.0f32;
        for &v in x {
            let k = KVALUES_IQ4NL[nearest_iq4nl_index(v * inv_d)] as f32;
            let diff = v - d * k;
            err += diff * diff;
        }
        if err < best_err {
            best_err = err;
            best_d = d;
        }
    }
    best_d
}

/// Quantize a contiguous row of floats into GGML `IQ4_XS` bytes (136 B per 256 elems).
pub fn quantize_row_iq4_xs_bytes(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % 256, 0);
    debug_assert_eq!(dst.len(), (src.len() / 256) * 136);
    for (b, chunk) in src.as_chunks::<256>().0.iter().enumerate() {
        let blk = &mut dst[b * 136..(b + 1) * 136];
        blk.fill(0);

        let mut sub_d = [0.0f32; 8];
        let mut max_sub = 0.0f32;
        for ib in 0..8 {
            let d = best_iq4_subblock_scale(&chunk[ib * 32..(ib + 1) * 32]);
            sub_d[ib] = d;
            if d.abs() > max_sub {
                max_sub = d.abs();
            }
        }
        if max_sub == 0.0 {
            continue;
        }

        // Super-block scale d in F16; sub-block scale ls = stored_6bit - 32 in [-32, 31].
        // Guard against FP16 underflow on small-magnitude rows.
        let mut d_f16 = f32_to_f16(max_sub / 31.0);
        if d_f16 == 0 {
            d_f16 = f32_to_f16(max_sub);
        }
        let d = f16_to_f32(d_f16);
        blk[0..2].copy_from_slice(&d_f16.to_le_bytes());
        if d == 0.0 {
            continue;
        }

        let mut scales_h: u16 = 0;
        let mut scales_l = [0u8; 4];

        for ib in 0..8 {
            let sub = &chunk[ib * 32..(ib + 1) * 32];
            let mut ls = (sub_d[ib] / d).round().clamp(-32.0, 31.0) as i32;
            if ls == 0 && sub_d[ib] != 0.0 {
                ls = if sub_d[ib] > 0.0 { 1 } else { -1 };
            }
            let ls_u = (ls + 32) as u8; // 0..=63
            scales_l[ib / 2] |= (ls_u & 0x0F) << (4 * (ib % 2));
            scales_h |= (((ls_u >> 4) & 3) as u16) << (2 * ib);

            let dl = d * (ls as f32);
            let inv_dl = if dl != 0.0 { 1.0 / dl } else { 0.0 };
            let qsub = &mut blk[8 + ib * 16..8 + (ib + 1) * 16];
            for j in 0..16 {
                let q0 = nearest_iq4nl_index(sub[j] * inv_dl) as u8;
                let q1 = nearest_iq4nl_index(sub[j + 16] * inv_dl) as u8;
                qsub[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }

        blk[2..4].copy_from_slice(&scales_h.to_le_bytes());
        blk[4..8].copy_from_slice(&scales_l);
    }
}

/// Quantize a contiguous row of floats into GGML `Q6_K` bytes (210 B per 256 elems).
pub fn quantize_row_q6_k_bytes(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % 256, 0);
    debug_assert_eq!(dst.len(), (src.len() / 256) * 210);
    for (b, chunk) in src.as_chunks::<256>().0.iter().enumerate() {
        let blk = &mut dst[b * 210..(b + 1) * 210];
        blk.fill(0);

        let mut sub_d = [0.0f32; 16];
        let mut max_abs_d = 0.0f32;
        for sb in 0..16 {
            let s = &chunk[sb * 16..(sb + 1) * 16];
            let mut amax = 0.0f32;
            for &v in s {
                if v.abs() > amax {
                    amax = v.abs();
                }
            }
            let d = amax / 31.0;
            sub_d[sb] = d;
            if d > max_abs_d {
                max_abs_d = d;
            }
        }
        if max_abs_d == 0.0 {
            continue;
        }

        // Guard against FP16 underflow on small-magnitude embedding/weight blocks.
        let mut d_f16 = f32_to_f16(max_abs_d / 127.0);
        if d_f16 == 0 {
            d_f16 = f32_to_f16(max_abs_d);
        }
        let d = f16_to_f32(d_f16);
        blk[208..210].copy_from_slice(&d_f16.to_le_bytes());
        if d == 0.0 {
            continue;
        }

        let mut qs_all = [0u8; 256];
        for sb in 0..16 {
            let sc = (sub_d[sb] / d).round().clamp(-127.0, 127.0) as i8;
            blk[192 + sb] = sc as u8;
            let dl = d * (sc as f32);
            let inv_dl = if dl != 0.0 { 1.0 / dl } else { 0.0 };
            for i in 0..16 {
                let q = ((chunk[sb * 16 + i] * inv_dl).round() as i32 + 32).clamp(0, 63) as u8;
                qs_all[sb * 16 + i] = q;
            }
        }

        // Pack into ql[0..128] and qh[128..192] matching `dequantize_row(Q6K)`
        for h in 0..2 {
            let base = h * 128;
            let ql_off = h * 64;
            let qh_off = 128 + h * 32;
            for l in 0..32 {
                let q1 = qs_all[base + l];
                let q2 = qs_all[base + l + 32];
                let q3 = qs_all[base + l + 64];
                let q4 = qs_all[base + l + 96];
                blk[ql_off + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                blk[ql_off + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                blk[qh_off + l] = ((q1 >> 4) & 3)
                    | (((q2 >> 4) & 3) << 2)
                    | (((q3 >> 4) & 3) << 4)
                    | (((q4 >> 4) & 3) << 6);
            }
        }
    }
}

/// Quantize a contiguous row of floats into GGML `Q4_K` bytes (144 B per 256 elems).
pub fn quantize_row_q4_k_bytes(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % 256, 0);
    debug_assert_eq!(dst.len(), (src.len() / 256) * 144);
    for (b, chunk) in src.as_chunks::<256>().0.iter().enumerate() {
        let blk = &mut dst[b * 144..(b + 1) * 144];
        blk.fill(0);

        let mut scales = [0.0f32; 8];
        let mut mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;
        for sb in 0..8 {
            let s = &chunk[sb * 32..(sb + 1) * 32];
            let mut min_v = 0.0f32;
            let mut max_v = 0.0f32;
            for &v in s {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let sc = (max_v - min_v) / 15.0;
            let mn = -min_v;
            scales[sb] = sc;
            mins[sb] = mn;
            if sc > max_scale {
                max_scale = sc;
            }
            if mn > max_min {
                max_min = mn;
            }
        }

        let mut d_f16 = f32_to_f16(max_scale / 63.0);
        if d_f16 == 0 && max_scale > 0.0 {
            d_f16 = f32_to_f16(max_scale);
        }
        let mut dmin_f16 = f32_to_f16(max_min / 63.0);
        if dmin_f16 == 0 && max_min > 0.0 {
            dmin_f16 = f32_to_f16(max_min);
        }
        let d = f16_to_f32(d_f16);
        let dmin = f16_to_f32(dmin_f16);
        blk[0..2].copy_from_slice(&d_f16.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin_f16.to_le_bytes());

        let mut qsc = [0u8; 8];
        let mut qmn = [0u8; 8];
        for sb in 0..8 {
            qsc[sb] = if d > 0.0 {
                (scales[sb] / d).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            qmn[sb] = if dmin > 0.0 {
                (mins[sb] / dmin).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
        }

        // Pack 6-bit qsc[0..8] and qmn[0..8] into blk[4..16] matching `get_scale_min_k4`
        for j in 0..4 {
            blk[4 + j] = qsc[j] & 63;
            blk[4 + j + 4] = qmn[j] & 63;
        }
        for j in 4..8 {
            blk[4 + j + 4] = (qsc[j] & 0x0F) | ((qmn[j] & 0x0F) << 4);
            blk[4 + (j - 4)] |= (qsc[j] >> 4) << 6;
            blk[4 + j] |= (qmn[j] >> 4) << 6;
        }

        for c in 0..4 {
            let is = c * 2;
            let d1 = d * (qsc[is] as f32);
            let m1 = dmin * (qmn[is] as f32);
            let inv_d1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
            let d2 = d * (qsc[is + 1] as f32);
            let m2 = dmin * (qmn[is + 1] as f32);
            let inv_d2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };

            let base = c * 64;
            let qdst = &mut blk[16 + c * 32..16 + (c + 1) * 32];
            for l in 0..32 {
                let q0 = (((chunk[base + l] + m1) * inv_d1).round() as i32).clamp(0, 15) as u8;
                let q1 = (((chunk[base + 32 + l] + m2) * inv_d2).round() as i32).clamp(0, 15) as u8;
                qdst[l] = q0 | (q1 << 4);
            }
        }
    }
}

/// Requantize a slice of contiguous rows into `dst_bytes` in parallel across the engine thread pool.
fn requantize_rows_into(
    src_type: GgmlType,
    src_bytes: &[u8],
    ncols: usize,
    nrows: usize,
    dst_type: GgmlType,
    dst_bytes: &mut [u8],
) -> Result<()> {
    if !is_supported_repack_quant(dst_type) {
        return Err(PocketError::UnsupportedQuant(format!(
            "unsupported repack target quant type: {}",
            dst_type.name()
        )));
    }
    let bs = dst_type.block_size();
    if !ncols.is_multiple_of(bs) {
        return Err(PocketError::UnsupportedQuant(format!(
            "cannot quantize ncols={ncols} to {} (block_size={bs})",
            dst_type.name()
        )));
    }
    let src_row_bytes = (ncols / src_type.block_size()) * src_type.type_size();
    let dst_row_bytes = (ncols / bs) * dst_type.type_size();
    debug_assert_eq!(src_bytes.len(), nrows * src_row_bytes);
    debug_assert_eq!(dst_bytes.len(), nrows * dst_row_bytes);
    let out_ptr = dst_bytes.as_mut_ptr() as usize;

    pool::parallel_for_range(nrows, 16, 1, |r0, r1| {
        let mut fbuf = vec![0.0f32; ncols];
        let base_ptr = out_ptr as *mut u8;
        for r in r0..r1 {
            let srow = &src_bytes[r * src_row_bytes..(r + 1) * src_row_bytes];
            dequantize_row(src_type, srow, &mut fbuf);
            let drow = unsafe {
                std::slice::from_raw_parts_mut(base_ptr.add(r * dst_row_bytes), dst_row_bytes)
            };
            match dst_type {
                GgmlType::Q8_0 => quantize_row_q8_0_bytes(&fbuf, drow),
                GgmlType::Q4_0 => quantize_row_q4_0_bytes(&fbuf, drow),
                GgmlType::IQ4XS => quantize_row_iq4_xs_bytes(&fbuf, drow),
                GgmlType::Q6K => quantize_row_q6_k_bytes(&fbuf, drow),
                GgmlType::Q4K => quantize_row_q4_k_bytes(&fbuf, drow),
                _ => unreachable!("validated by is_supported_repack_quant"),
            }
        }
    });

    Ok(())
}

/// Requantize an entire tensor row-by-row in parallel across the engine thread pool.
pub fn requantize_tensor(
    src_type: GgmlType,
    src_bytes: &[u8],
    dims: &[usize],
    dst_type: GgmlType,
) -> Result<Vec<u8>> {
    if !is_supported_repack_quant(dst_type) {
        return Err(PocketError::UnsupportedQuant(format!(
            "unsupported repack target quant type: {}",
            dst_type.name()
        )));
    }
    let ncols = dims[0];
    let nrows: usize = dims[1..].iter().product::<usize>().max(1);
    let bs = dst_type.block_size();
    if !ncols.is_multiple_of(bs) {
        return Err(PocketError::UnsupportedQuant(format!(
            "cannot quantize ncols={ncols} to {} (block_size={bs})",
            dst_type.name()
        )));
    }
    let dst_row_bytes = (ncols / bs) * dst_type.type_size();
    let mut out = vec![0u8; nrows * dst_row_bytes];
    requantize_rows_into(src_type, src_bytes, ncols, nrows, dst_type, &mut out)?;
    Ok(out)
}

fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Repack a GGUF file according to `opts`, streaming tensor payloads directly to `output_path`.
pub fn repack_gguf<P: AsRef<Path>, Q: AsRef<Path>>(
    input_path: P,
    output_path: Q,
    opts: &RepackOptions,
) -> Result<RepackReport> {
    let t0 = Instant::now();
    if opts.alignment < 32 || !opts.alignment.is_power_of_two() {
        return Err(PocketError::InvalidGguf(format!(
            "alignment {} must be a power of two >= 32",
            opts.alignment
        )));
    }
    if let Some(q) = opts.embd_quant {
        if !is_supported_repack_quant(q) {
            return Err(PocketError::UnsupportedQuant(format!(
                "unsupported embd_quant target type: {}",
                q.name()
            )));
        }
    }
    if let Some(q) = opts.drafter_quant {
        if !is_supported_repack_quant(q) {
            return Err(PocketError::UnsupportedQuant(format!(
                "unsupported drafter_quant target type: {}",
                q.name()
            )));
        }
    }
    let in_path = input_path.as_ref();
    let out_path = output_path.as_ref();
    let same_file = in_path == out_path
        || match (std::fs::canonicalize(in_path), std::fs::canonicalize(out_path)) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        };
    if same_file {
        return Err(PocketError::InvalidGguf(
            "input and output paths must be different (in-place repack would truncate the mmap'd source)"
                .into(),
        ));
    }
    let gguf = GgufFile::open(in_path)?;
    let input_bytes = gguf.file_size();
    let arch = gguf.meta_str("general.architecture").unwrap_or("unknown");
    let is_drafter = arch == "dflash" || arch == "dspark";

    // 1. Determine final tensor ordering
    let mut names: Vec<String> = gguf.tensor_names().to_vec();
    if opts.reorder_mobile {
        names.sort_by_key(|n| tensor_temperature(n));
    }

    // 2. Decide per-tensor target type and exact output byte size
    struct PlanItem {
        name: String,
        n_dims: u32,
        dims: [usize; 4],
        src_type: GgmlType,
        dst_type: GgmlType,
        dst_byte_len: usize,
        rel_offset: u64,
    }

    let mut plan: Vec<PlanItem> = Vec::with_capacity(names.len());
    let mut tensors_quantized = 0usize;
    let mut cursor = 0usize;

    for name in &names {
        let info = gguf
            .tensor_info(name)
            .ok_or_else(|| PocketError::MissingTensor(name.clone()))?;
        let mut dst_type = info.ggml_type;

        if name == "token_embd.weight" {
            if let Some(target_q) = opts.embd_quant {
                if matches!(info.ggml_type, GgmlType::BF16 | GgmlType::F16 | GgmlType::F32)
                    && info.dims[0] % target_q.block_size() == 0
                {
                    dst_type = target_q;
                }
            }
        } else if is_drafter {
            if let Some(target_q) = opts.drafter_quant {
                if should_quantize_drafter_tensor(info, opts.quantize_markov)
                    && info.dims[0] % target_q.block_size() == 0
                {
                    dst_type = target_q;
                }
            }
        }

        if dst_type != info.ggml_type {
            tensors_quantized += 1;
        }
        let n_elem = info.n_elements();
        let dst_byte_len = dst_type.byte_size(n_elem)?;
        cursor = align_up(cursor, opts.alignment);
        let rel_offset = cursor as u64;
        cursor += dst_byte_len;

        plan.push(PlanItem {
            name: name.clone(),
            n_dims: info.n_dims,
            dims: info.dims,
            src_type: info.ggml_type,
            dst_type,
            dst_byte_len,
            rel_offset,
        });
    }

    // 3. Build GGUF v3 header (preserving all KV entries verbatim, overriding `general.alignment`)
    let raw = gguf.raw_bytes();
    let mut kv_bytes = Vec::new();
    let mut kv_count: u64 = 0;
    for (key, start, end) in gguf.kv_raw_spans() {
        if key == "general.alignment" {
            continue;
        }
        kv_bytes.extend_from_slice(&raw[*start..*end]);
        kv_count += 1;
    }
    // Always write explicit `general.alignment` (u32) when != 32 or if originally present
    if opts.alignment != 32 || gguf.meta_raw("general.alignment").is_some() {
        write_gguf_str(&mut kv_bytes, "general.alignment");
        kv_bytes.extend_from_slice(&4u32.to_le_bytes()); // GgufValueType::Uint32 = 4
        kv_bytes.extend_from_slice(&(opts.alignment as u32).to_le_bytes());
        kv_count += 1;
    }

    let mut header = Vec::with_capacity(kv_bytes.len() + plan.len() * 64 + 64);
    header.extend_from_slice(GGUF_MAGIC);
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(plan.len() as u64).to_le_bytes());
    header.extend_from_slice(&kv_count.to_le_bytes());
    header.extend_from_slice(&kv_bytes);

    for item in &plan {
        write_gguf_str(&mut header, &item.name);
        header.extend_from_slice(&item.n_dims.to_le_bytes());
        for d in item.dims.iter().take(item.n_dims as usize) {
            header.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        header.extend_from_slice(&(item.dst_type as u32).to_le_bytes());
        header.extend_from_slice(&item.rel_offset.to_le_bytes());
    }

    let data_start = align_up(header.len(), opts.alignment);
    header.resize(data_start, 0);

    // 4. Stream header + each tensor (zero-copy raw slice or row-chunked parallel requantization) to disk
    let out_file = File::create(out_path)?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, out_file);
    writer.write_all(&header)?;
    let mut written: usize = header.len();
    let zeros = [0u8; 16384];
    let mut chunk_buf: Vec<u8> = Vec::new();
    const STREAM_CHUNK_ROWS: usize = 4096;

    for item in &plan {
        let target_pos = data_start + item.rel_offset as usize;
        while written < target_pos {
            let pad = (target_pos - written).min(zeros.len());
            writer.write_all(&zeros[..pad])?;
            written += pad;
        }
        let info = gguf.tensor_info(&item.name).unwrap();
        let src_bytes = gguf.tensor_bytes(info);
        let tensor_start = written;
        if item.dst_type == item.src_type {
            writer.write_all(src_bytes)?;
            written += src_bytes.len();
        } else {
            let dims_slice = &item.dims[..item.n_dims as usize];
            let ncols = dims_slice[0];
            let nrows: usize = dims_slice[1..].iter().product::<usize>().max(1);
            let src_row_bytes = (ncols / item.src_type.block_size()) * item.src_type.type_size();
            let dst_row_bytes = (ncols / item.dst_type.block_size()) * item.dst_type.type_size();
            let mut row_off = 0usize;
            while row_off < nrows {
                let take = (nrows - row_off).min(STREAM_CHUNK_ROWS);
                let src_slice = &src_bytes[row_off * src_row_bytes..(row_off + take) * src_row_bytes];
                let dst_len = take * dst_row_bytes;
                if chunk_buf.len() < dst_len {
                    chunk_buf.resize(dst_len, 0);
                }
                requantize_rows_into(
                    item.src_type,
                    src_slice,
                    ncols,
                    take,
                    item.dst_type,
                    &mut chunk_buf[..dst_len],
                )?;
                writer.write_all(&chunk_buf[..dst_len])?;
                written += dst_len;
                row_off += take;
            }
        }
        debug_assert_eq!(written - tensor_start, item.dst_byte_len);
    }
    writer.flush()?;

    Ok(RepackReport {
        input_bytes,
        output_bytes: written as u64,
        tensors_total: plan.len(),
        tensors_quantized,
        reordered: opts.reorder_mobile,
        alignment: opts.alignment,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}
