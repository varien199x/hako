use crate::gguf::GgmlType;
use crate::iq_grids::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    KVALUES_IQ4NL,
};

/// IEEE-754 binary16 -> binary32 conversion (exact, handles subnormals, inf, NaN, zero).
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        // Baseline ARMv8.0-A hardware FP16->FP32 conversion: 2 instructions, 0 branches, IEEE-754 exact.
        let out: f32;
        unsafe {
            std::arch::asm!(
                "fmov {tmp:s}, {b:w}",
                "fcvt {out:s}, {tmp:h}",
                b = in(reg) bits as u32,
                tmp = out(vreg) _,
                out = lateout(vreg) out,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        return out;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let sign = ((bits & 0x8000) as u32) << 16;
        let exp = ((bits >> 10) & 0x1F) as u32;
        let frac = (bits & 0x03FF) as u32;

        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign);
            }
            // Subnormal f16: normalize mantissa
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            return f32::from_bits(sign | (e << 23) | (f << 13));
        }
        if exp == 31 {
            // Inf or NaN
            return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
        }
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (frac << 13))
    }
}

/// IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        if frac != 0 {
            return sign | 0x7E00 | ((frac >> 13) as u16);
        }
        return sign | 0x7C00;
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (13 - new_exp);
        return sign | ((mant + 1) >> 1) as u16;
    }
    // Round to nearest even
    let round_bit = 0x1000;
    let rounded = frac + round_bit - 1 + ((frac >> 13) & 1);
    let mant = rounded >> 13;
    if mant >= 0x0400 {
        let e = (new_exp + 1) as u16;
        if e >= 31 {
            return sign | 0x7C00;
        }
        return sign | (e << 10);
    }
    sign | ((new_exp as u16) << 10) | (mant as u16)
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn read_f16_le(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Pre-quantized 32-element activation block for fast integer GEMV (`Q4_0`, `Q8_0`).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: f32,
    pub qs: [i8; 32],
}

/// Pre-quantized 256-element activation block for fast integer K-quant GEMV (`Q4_K`, `Q6_K`).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

/// Quantize an f32 activation vector into `BlockQ8_0` blocks (length must be multiple of 32).
pub fn quantize_row_q8_0(x: &[f32], out: &mut Vec<BlockQ8_0>) {
    let nb = x.len() / 32;
    out.resize(
        nb,
        BlockQ8_0 {
            d: 0.0,
            qs: [0; 32],
        },
    );
    for (b_idx, chunk) in x.chunks_exact(32).enumerate() {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let blk = &mut out[b_idx];
        blk.d = d;
        for i in 0..32 {
            blk.qs[i] = (chunk[i] * id).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// Quantize an f32 activation vector into `BlockQ8K` blocks (length must be multiple of 256).
pub fn quantize_row_q8_k(x: &[f32], out: &mut Vec<BlockQ8K>) {
    let nb = x.len() / 256;
    out.resize(
        nb,
        BlockQ8K {
            d: 0.0,
            qs: [0; 256],
            bsums: [0; 16],
        },
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2_quantize_row_q8_k(x, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon_quantize_row_q8_k(x, out) };
        return;
    }
    for (b_idx, chunk) in x.chunks_exact(256).enumerate() {
        let mut max_abs = 0.0f32;
        let mut max_signed = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
                max_signed = v;
            }
        }
        let blk = &mut out[b_idx];
        if max_abs == 0.0 {
            blk.d = 0.0;
            blk.qs = [0; 256];
            blk.bsums = [0; 16];
            continue;
        }
        let iscale = -127.0f32 / max_signed;
        blk.d = 1.0 / iscale;
        for g in 0..16 {
            let mut sum = 0i16;
            let base = g * 16;
            for j in 0..16 {
                let q = (iscale * chunk[base + j]).round().clamp(-127.0, 127.0) as i32;
                let qi = q as i8;
                blk.qs[base + j] = qi;
                sum += qi as i16;
            }
            blk.bsums[g] = sum;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0);
    let vmin = _mm256_set1_epi32(-127);
    let vmax = _mm256_set1_epi32(127);
    let ones16 = _mm_set1_epi16(1);

    for (b_idx, chunk) in x.chunks_exact(256).enumerate() {
        let xp = chunk.as_ptr();
        // Fast AVX2 abs-max scan across 256 floats (32 vector loads)
        let mut vmax0 = _mm256_setzero_ps();
        let mut vmax1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i < 256 {
            let a0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp.add(i)));
            let a1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp.add(i + 8)));
            vmax0 = _mm256_max_ps(vmax0, a0);
            vmax1 = _mm256_max_ps(vmax1, a1);
            i += 16;
        }
        let vm = _mm256_max_ps(vmax0, vmax1);
        let lo = _mm256_castps256_ps128(vm);
        let hi = _mm256_extractf128_ps(vm, 1);
        let m4 = _mm_max_ps(lo, hi);
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let m1 = _mm_max_ss(m2, _mm_shuffle_ps::<0x55>(m2, m2));
        let max_abs = _mm_cvtss_f32(m1);

        let blk = out.get_unchecked_mut(b_idx);
        if max_abs == 0.0 {
            blk.d = 0.0;
            blk.qs = [0; 256];
            blk.bsums = [0; 16];
            continue;
        }
        let iscale = 127.0f32 / max_abs;
        blk.d = max_abs / 127.0f32;
        let viscale = _mm256_set1_ps(iscale);

        let qdst = blk.qs.as_mut_ptr();
        for g in 0..16 {
            let base = g * 16;
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(base)), viscale);
            let v1 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(base + 8)), viscale);
            let i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(v0), vmin), vmax);
            let i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(v1), vmin), vmax);

            // Pack 16 i32 -> 16 i16 -> 16 i8 in exact lane order [0..15]
            let lo0 = _mm256_castsi256_si128(i0);
            let hi0 = _mm256_extracti128_si256(i0, 1);
            let lo1 = _mm256_castsi256_si128(i1);
            let hi1 = _mm256_extracti128_si256(i1, 1);
            let p16_0 = _mm_packs_epi32(lo0, hi0); // lanes 0..7 as i16
            let p16_1 = _mm_packs_epi32(lo1, hi1); // lanes 8..15 as i16
            let p8 = _mm_packs_epi16(p16_0, p16_1); // lanes 0..15 as i8
            _mm_storeu_si128(qdst.add(base) as *mut __m128i, p8);

            // Sum 16 i16s into bsums[g]
            let sum16 = _mm_add_epi16(p16_0, p16_1);
            let sum32 = _mm_madd_epi16(sum16, ones16);
            let s2 = _mm_add_epi32(sum32, _mm_shuffle_epi32::<0x4E>(sum32));
            let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0xB1>(s2));
            *blk.bsums.get_unchecked_mut(g) = _mm_cvtsi128_si32(s1) as i16;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    use std::arch::aarch64::*;
    let vmin = vdupq_n_s32(-127);
    let vmax = vdupq_n_s32(127);

    for (b_idx, chunk) in x.chunks_exact(256).enumerate() {
        let xp = chunk.as_ptr();
        let mut am0 = vdupq_n_f32(0.0);
        let mut am1 = vdupq_n_f32(0.0);
        let mut am2 = vdupq_n_f32(0.0);
        let mut am3 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i < 256 {
            am0 = vmaxq_f32(am0, vabsq_f32(vld1q_f32(xp.add(i))));
            am1 = vmaxq_f32(am1, vabsq_f32(vld1q_f32(xp.add(i + 4))));
            am2 = vmaxq_f32(am2, vabsq_f32(vld1q_f32(xp.add(i + 8))));
            am3 = vmaxq_f32(am3, vabsq_f32(vld1q_f32(xp.add(i + 12))));
            i += 16;
        }
        let max_abs = vmaxvq_f32(vmaxq_f32(vmaxq_f32(am0, am1), vmaxq_f32(am2, am3)));

        let blk = out.get_unchecked_mut(b_idx);
        if max_abs == 0.0 {
            blk.d = 0.0;
            blk.qs = [0; 256];
            blk.bsums = [0; 16];
            continue;
        }
        let iscale = 127.0f32 / max_abs;
        blk.d = max_abs / 127.0f32;
        let viscale = vdupq_n_f32(iscale);

        let qdst = blk.qs.as_mut_ptr();
        for g in 0..16 {
            let base = g * 16;
            let q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(base)), viscale)), vmin), vmax);
            let q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(base + 4)), viscale)), vmin), vmax);
            let q2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(base + 8)), viscale)), vmin), vmax);
            let q3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(base + 12)), viscale)), vmin), vmax);

            let p16_0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            let p16_1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            let p8 = vcombine_s8(vqmovn_s16(p16_0), vqmovn_s16(p16_1));
            vst1q_s8(qdst.add(base), p8);
            *blk.bsums.get_unchecked_mut(g) = vaddlvq_s8(p8);
        }
    }
}

/// Decode a single row of any supported GGML type into `out` (length == `ncols`).
pub fn dequantize_row(ggml_type: GgmlType, src: &[u8], out: &mut [f32]) {
    match ggml_type {
        GgmlType::F32 => {
            for (dst, chunk) in out.iter_mut().zip(src.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GgmlType::F16 => {
            for (dst, chunk) in out.iter_mut().zip(src.chunks_exact(2)) {
                *dst = read_f16_le(chunk);
            }
        }
        GgmlType::BF16 => {
            for (dst, chunk) in out.iter_mut().zip(src.chunks_exact(2)) {
                *dst = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        GgmlType::Q8_0 => {
            for (dst_blk, blk) in out.chunks_exact_mut(32).zip(src.chunks_exact(34)) {
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..34];
                for i in 0..32 {
                    dst_blk[i] = d * (qs[i] as i8) as f32;
                }
            }
        }
        GgmlType::Q8_1 => {
            for (dst_blk, blk) in out.chunks_exact_mut(32).zip(src.chunks_exact(36)) {
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[4..36];
                for i in 0..32 {
                    dst_blk[i] = d * (qs[i] as i8) as f32;
                }
            }
        }
        GgmlType::Q4_0 => {
            for (dst_blk, blk) in out.chunks_exact_mut(32).zip(src.chunks_exact(18)) {
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..18];
                for j in 0..16 {
                    let b = qs[j];
                    let v0 = (b & 0x0F) as i32 - 8;
                    let v1 = (b >> 4) as i32 - 8;
                    dst_blk[j] = d * v0 as f32;
                    dst_blk[j + 16] = d * v1 as f32;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (dst_blk, blk) in out.chunks_exact_mut(32).zip(src.chunks_exact(20)) {
                let d = read_f16_le(&blk[0..2]);
                let m = read_f16_le(&blk[2..4]);
                let qs = &blk[4..20];
                for j in 0..16 {
                    let b = qs[j];
                    dst_blk[j] = d * (b & 0x0F) as f32 + m;
                    dst_blk[j + 16] = d * (b >> 4) as f32 + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (dst_blk, blk) in out.chunks_exact_mut(32).zip(src.chunks_exact(22)) {
                let d = read_f16_le(&blk[0..2]);
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                for j in 0..16 {
                    let xh0 = (((qh >> j) & 1) << 4) as i32;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
                    let x0 = ((qs[j] & 0x0F) as i32 | xh0) - 16;
                    let x1 = ((qs[j] >> 4) as i32 | xh1) - 16;
                    dst_blk[j] = d * x0 as f32;
                    dst_blk[j + 16] = d * x1 as f32;
                }
            }
        }
        GgmlType::Q5_1 => {
            for (dst_blk, blk) in out.chunks_exact_mut(32).zip(src.chunks_exact(24)) {
                let d = read_f16_le(&blk[0..2]);
                let m = read_f16_le(&blk[2..4]);
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let qs = &blk[8..24];
                for j in 0..16 {
                    let xh0 = (((qh >> j) & 1) << 4) as u32;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as u32;
                    let x0 = (qs[j] & 0x0F) as u32 | xh0;
                    let x1 = (qs[j] >> 4) as u32 | xh1;
                    dst_blk[j] = d * x0 as f32 + m;
                    dst_blk[j + 16] = d * x1 as f32 + m;
                }
            }
        }
        GgmlType::Q2K => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(84)) {
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = read_f16_le(&blk[80..82]);
                let dmin = read_f16_le(&blk[82..84]);

                let mut y_idx = 0;
                let mut is = 0;
                for n in 0..2 {
                    let q = &qs[n * 32..(n + 1) * 32];
                    let mut shift = 0u32;
                    for _j in 0..4 {
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0xF) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for l in 0..16 {
                            dst_blk[y_idx] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                            y_idx += 1;
                        }
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0xF) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for l in 0..16 {
                            dst_blk[y_idx] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                            y_idx += 1;
                        }
                        shift += 2;
                    }
                }
            }
        }
        GgmlType::Q3K => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(110)) {
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let sc_raw = &blk[96..108];
                let d_all = read_f16_le(&blk[108..110]);

                let scales = unpack_q3k_scales(sc_raw);
                let mut y_idx = 0;
                let mut is = 0;
                let mut m = 1u8;
                for n in 0..2 {
                    let q = &qs[n * 32..(n + 1) * 32];
                    let mut shift = 0u32;
                    for _j in 0..4 {
                        let dl = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let low = ((q[l] >> shift) & 3) as i32;
                            let hi = if (hmask[l] & m) != 0 { 0 } else { 4 };
                            dst_blk[y_idx] = dl * (low - hi) as f32;
                            y_idx += 1;
                        }
                        let dl = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let low = ((q[l + 16] >> shift) & 3) as i32;
                            let hi = if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                            dst_blk[y_idx] = dl * (low - hi) as f32;
                            y_idx += 1;
                        }
                        shift += 2;
                        m <<= 1;
                    }
                }
            }
        }
        GgmlType::Q4K => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(144)) {
                let d = read_f16_le(&blk[0..2]);
                let dmin = read_f16_le(&blk[2..4]);
                let scales = &blk[4..16];
                let qs = &blk[16..144];

                let mut is = 0usize;
                for c in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[c * 32..(c + 1) * 32];
                    let base = c * 64;
                    for l in 0..32 {
                        dst_blk[base + l] = d1 * (q[l] & 0x0F) as f32 - min1;
                    }
                    for l in 0..32 {
                        dst_blk[base + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
                    }
                    is += 2;
                }
            }
        }
        GgmlType::Q5K => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(176)) {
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
                    for l in 0..32 {
                        let hi = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        dst_blk[base + l] = d1 * ((q[l] & 0x0F) + hi) as f32 - min1;
                    }
                    for l in 0..32 {
                        let hi = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst_blk[base + 32 + l] = d2 * ((q[l] >> 4) + hi) as f32 - min2;
                    }
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6K => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(210)) {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let scales = &blk[192..208];
                let d = read_f16_le(&blk[208..210]);

                for h in 0..2 {
                    let ql_h = &ql[h * 64..(h + 1) * 64];
                    let qh_h = &qh[h * 32..(h + 1) * 32];
                    let sc_h = &scales[h * 8..(h + 1) * 8];
                    let base = h * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql_h[l] & 0x0F) | (((qh_h[l] >> 0) & 3) << 4)) as i8 - 32;
                        let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i8 - 32;
                        let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i8 - 32;
                        let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i8 - 32;
                        dst_blk[base + l] = d * (sc_h[is] as i8) as f32 * q1 as f32;
                        dst_blk[base + l + 32] = d * (sc_h[is + 2] as i8) as f32 * q2 as f32;
                        dst_blk[base + l + 64] = d * (sc_h[is + 4] as i8) as f32 * q3 as f32;
                        dst_blk[base + l + 96] = d * (sc_h[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        GgmlType::Q8K => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(292)) {
                let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                let qs = &blk[4..260];
                for i in 0..256 {
                    dst_blk[i] = d * (qs[i] as i8) as f32;
                }
            }
        }
        GgmlType::Q2_0 => {
            for (dst_blk, blk) in out.chunks_exact_mut(64).zip(src.chunks_exact(18)) {
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..18];
                for j in 0..64 {
                    let q = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
                    dst_blk[j] = ((q as i32) - 1) as f32 * d;
                }
            }
        }
        GgmlType::IQ4NL => {
            for (dst_blk, blk) in out.chunks_exact_mut(32).zip(src.chunks_exact(18)) {
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..18];
                for j in 0..16 {
                    let b = qs[j];
                    dst_blk[j] = d * KVALUES_IQ4NL[(b & 0x0F) as usize] as f32;
                    dst_blk[j + 16] = d * KVALUES_IQ4NL[(b >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::IQ4XS => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(136)) {
                let d = read_f16_le(&blk[0..2]);
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u16
                        | (((scales_h >> (2 * ib)) & 3) << 4)) as i32
                        - 32;
                    let dl = d * ls as f32;
                    let qsub = &qs[ib * 16..ib * 16 + 16];
                    let base = ib * 32;
                    for j in 0..16 {
                        let b = qsub[j];
                        dst_blk[base + j] = dl * KVALUES_IQ4NL[(b & 0x0F) as usize] as f32;
                        dst_blk[base + j + 16] = dl * KVALUES_IQ4NL[(b >> 4) as usize] as f32;
                    }
                }
            }
        }
        GgmlType::IQ2XXS => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(66)) {
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..66];
                let mut y_idx = 0;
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
                    let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
                    for l in 0..4 {
                        let g = IQ2XXS_GRID[((aux0 >> (8 * l)) & 0xFF) as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            let s = if (signs & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                            dst_blk[y_idx + j] = db * (g[j] as f32) * s;
                        }
                        y_idx += 8;
                    }
                }
            }
        }
        GgmlType::IQ1S => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(50)) {
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..34];
                let qh = &blk[34..50];
                let mut y_idx = 0;
                for ib in 0..8 {
                    let qhv = u16::from_le_bytes([qh[ib * 2], qh[ib * 2 + 1]]);
                    let dl = d * (2 * ((qhv >> 12) & 7) + 1) as f32;
                    let delta = if (qhv & 0x8000) != 0 { -0.125f32 } else { 0.125f32 };
                    for l in 0..4 {
                        let idx = (qs[ib * 4 + l] as usize) | ((((qhv >> (3 * l)) & 7) as usize) << 8);
                        let g = IQ1S_GRID[idx].to_le_bytes();
                        for j in 0..8 {
                            dst_blk[y_idx + j] = dl * ((g[j] as i8) as f32 + delta);
                        }
                        y_idx += 8;
                    }
                }
            }
        }
        GgmlType::IQ1M => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(56)) {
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
                let d = f16_to_f32(scale_u16);
                let mut y_idx = 0;
                for ib in 0..8 {
                    let dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1) as f32;
                    let dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
                    let qh0 = qh[ib * 2] as usize;
                    let qh1 = qh[ib * 2 + 1] as usize;
                    let idxs = [
                        (qs[ib * 4] as usize) | ((qh0 << 8) & 0x700),
                        (qs[ib * 4 + 1] as usize) | ((qh0 << 4) & 0x700),
                        (qs[ib * 4 + 2] as usize) | ((qh1 << 8) & 0x700),
                        (qs[ib * 4 + 3] as usize) | ((qh1 << 4) & 0x700),
                    ];
                    let deltas = [
                        if (qh0 & 0x08) != 0 { -0.125f32 } else { 0.125f32 },
                        if (qh0 & 0x80) != 0 { -0.125f32 } else { 0.125f32 },
                        if (qh1 & 0x08) != 0 { -0.125f32 } else { 0.125f32 },
                        if (qh1 & 0x80) != 0 { -0.125f32 } else { 0.125f32 },
                    ];
                    for l in 0..4 {
                        let dl = if l < 2 { dl1 } else { dl2 };
                        let delta = deltas[l];
                        let g = IQ1S_GRID[idxs[l]].to_le_bytes();
                        for j in 0..8 {
                            dst_blk[y_idx + j] = dl * ((g[j] as i8) as f32 + delta);
                        }
                        y_idx += 8;
                    }
                }
            }
        }
        GgmlType::IQ2XS => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(74)) {
                let d = read_f16_le(&blk[0..2]);
                let qs_bytes = &blk[2..66];
                let scales = &blk[66..74];
                let mut y_idx = 0;
                for ib32 in 0..8 {
                    let db = [
                        d * (0.5 + (scales[ib32] & 0x0F) as f32) * 0.25,
                        d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
                    ];
                    for l in 0..4 {
                        let qi = (4 * ib32 + l) * 2;
                        let q16 = u16::from_le_bytes([qs_bytes[qi], qs_bytes[qi + 1]]);
                        let grid = IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[(q16 >> 9) as usize];
                        let dl = db[l / 2];
                        for j in 0..8 {
                            let s = if (signs & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                            dst_blk[y_idx + j] = dl * (grid[j] as f32) * s;
                        }
                        y_idx += 8;
                    }
                }
            }
        }
        GgmlType::IQ2S => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(82)) {
                let d = read_f16_le(&blk[0..2]);
                let qs_all = &blk[2..34];
                let signs_all = &blk[34..66];
                let qh = &blk[66..74];
                let scales = &blk[74..82];
                let mut y_idx = 0;
                for ib32 in 0..8 {
                    let db = [
                        d * (0.5 + (scales[ib32] & 0x0F) as f32) * 0.25,
                        d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
                    ];
                    let qs = &qs_all[ib32 * 4..ib32 * 4 + 4];
                    let signs = &signs_all[ib32 * 4..ib32 * 4 + 4];
                    let qhb = qh[ib32] as usize;
                    for l in 0..4 {
                        let dl = db[l / 2];
                        let g_idx = (qs[l] as usize) | ((qhb << (8 - 2 * l)) & 0x300);
                        let grid = IQ2S_GRID[g_idx].to_le_bytes();
                        let sb = signs[l];
                        for j in 0..8 {
                            let s = if (sb & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                            dst_blk[y_idx + j] = dl * (grid[j] as f32) * s;
                        }
                        y_idx += 8;
                    }
                }
            }
        }
        GgmlType::IQ3XXS => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(98)) {
                let d = read_f16_le(&blk[0..2]);
                let qs_all = &blk[2..66];
                let scales_and_signs = &blk[66..98];
                let mut y_idx = 0;
                for ib32 in 0..8 {
                    let s_off = ib32 * 4;
                    let aux32 = u32::from_le_bytes([
                        scales_and_signs[s_off],
                        scales_and_signs[s_off + 1],
                        scales_and_signs[s_off + 2],
                        scales_and_signs[s_off + 3],
                    ]);
                    let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
                    let qs = &qs_all[ib32 * 8..ib32 * 8 + 8];
                    for l in 0..4 {
                        let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                        let g1 = IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
                        for j in 0..4 {
                            let s1 = if (signs & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (signs & (1u8 << (j + 4))) != 0 { -1.0 } else { 1.0 };
                            dst_blk[y_idx + j] = db * (g1[j] as f32) * s1;
                            dst_blk[y_idx + j + 4] = db * (g2[j] as f32) * s2;
                        }
                        y_idx += 8;
                    }
                }
            }
        }
        GgmlType::IQ3S => {
            for (dst_blk, blk) in out.chunks_exact_mut(256).zip(src.chunks_exact(110)) {
                let d = read_f16_le(&blk[0..2]);
                let qs_all = &blk[2..66];
                let qh_all = &blk[66..74];
                let signs_all = &blk[74..106];
                let scales = &blk[106..110];
                let mut y_idx = 0;
                for g in 0..4 {
                    let db = [
                        d * (1 + 2 * (scales[g] & 0x0F) as i32) as f32,
                        d * (1 + 2 * (scales[g] >> 4) as i32) as f32,
                    ];
                    for half in 0..2 {
                        let ib32 = g * 2 + half;
                        let dl = db[half];
                        let qs = &qs_all[ib32 * 8..ib32 * 8 + 8];
                        let signs = &signs_all[ib32 * 4..ib32 * 4 + 4];
                        let qhb = qh_all[ib32] as usize;
                        for l in 0..4 {
                            let idx1 = (qs[2 * l] as usize) | ((qhb << (8 - 2 * l)) & 256);
                            let idx2 = (qs[2 * l + 1] as usize) | ((qhb << (7 - 2 * l)) & 256);
                            let g1 = IQ3S_GRID[idx1].to_le_bytes();
                            let g2 = IQ3S_GRID[idx2].to_le_bytes();
                            let sb = signs[l];
                            for j in 0..4 {
                                let s1 = if (sb & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                                let s2 = if (sb & (1u8 << (j + 4))) != 0 { -1.0 } else { 1.0 };
                                dst_blk[y_idx + j] = dl * (g1[j] as f32) * s1;
                                dst_blk[y_idx + j + 4] = dl * (g2[j] as f32) * s2;
                            }
                            y_idx += 8;
                        }
                    }
                }
            }
        }
    }
}

#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, m)
    }
}

#[inline]
pub fn unpack_q3k_scales(raw: &[u8]) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let a0 = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let a1 = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let a2 = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);

    let w0 = (a0 & KMASK2) | ((a2 & KMASK1) << 4);
    let w1 = (a1 & KMASK2) | (((a2 >> 2) & KMASK1) << 4);
    let w2 = ((a0 >> 4) & KMASK2) | (((a2 >> 4) & KMASK1) << 4);
    let w3 = ((a1 >> 4) & KMASK2) | (((a2 >> 6) & KMASK1) << 4);

    let mut out = [0i8; 16];
    for (idx, word) in [w0, w1, w2, w3].iter().enumerate() {
        let b = word.to_le_bytes();
        for k in 0..4 {
            out[idx * 4 + k] = b[k] as i8;
        }
    }
    out
}

/// Helper encoders for unit tests & synthetic GGUF generation.
pub fn encode_q8_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let mut out = Vec::with_capacity((src.len() / 32) * 34);
    for chunk in src.chunks_exact(32) {
        let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in chunk {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

pub fn encode_q5_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let mut out = Vec::with_capacity((src.len() / 32) * 22);
    for chunk in src.chunks_exact(32) {
        let mut max_abs = 0.0f32;
        let mut max_val = 0.0f32;
        for &v in chunk {
            if v.abs() > max_abs {
                max_abs = v.abs();
                max_val = v;
            }
        }
        let d = max_val / -16.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let mut qh = 0u32;
        let mut qs = [0u8; 16];
        for j in 0..16 {
            let q0 = ((chunk[j] * id + 16.5).floor() as i32).clamp(0, 31) as u32;
            let q1 = ((chunk[j + 16] * id + 16.5).floor() as i32).clamp(0, 31) as u32;
            qs[j] = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)) as u8;
            if (q0 & 0x10) != 0 {
                qh |= 1 << j;
            }
            if (q1 & 0x10) != 0 {
                qh |= 1 << (j + 16);
            }
        }
        out.extend_from_slice(&qh.to_le_bytes());
        out.extend_from_slice(&qs);
    }
    out
}

pub fn encode_q4_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let mut out = Vec::with_capacity((src.len() / 32) * 18);
    for chunk in src.chunks_exact(32) {
        let mut max_abs = 0.0f32;
        let mut max_val = 0.0f32;
        for &v in chunk {
            if v.abs() > max_abs {
                max_abs = v.abs();
                max_val = v;
            }
        }
        let d = max_val / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..16 {
            let q0 = ((chunk[j] * id + 8.5).floor() as i32).clamp(0, 15) as u8;
            let q1 = ((chunk[j + 16] * id + 8.5).floor() as i32).clamp(0, 15) as u8;
            out.push(q0 | (q1 << 4));
        }
    }
    out
}

pub fn encode_q4_k(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 256, 0);
    let mut out = Vec::with_capacity((src.len() / 256) * 144);
    for chunk in src.chunks_exact(256) {
        // Compute per-32 sub-block min & scale (8 sub-blocks)
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        for sb in 0..8 {
            let slice = &chunk[sb * 32..(sb + 1) * 32];
            let mut min_v = 0.0f32;
            let mut max_v = 0.0f32;
            for &v in slice {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            sub_mins[sb] = -min_v; // positive magnitude of minimum
            sub_scales[sb] = (max_v - min_v) / 15.0;
        }
        let max_scale = sub_scales.iter().fold(0.0f32, |m, &v| m.max(v));
        let max_min = sub_mins.iter().fold(0.0f32, |m, &v| m.max(v));
        let d = max_scale / 63.0;
        let dmin = max_min / 63.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let inv_dmin = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };

        let mut sc_u = [0u8; 8];
        let mut m_u = [0u8; 8];
        for sb in 0..8 {
            sc_u[sb] = (sub_scales[sb] * inv_d).round().clamp(0.0, 63.0) as u8;
            m_u[sb] = (sub_mins[sb] * inv_dmin).round().clamp(0.0, 63.0) as u8;
        }

        // Pack 8x6-bit scales & mins into 12 bytes matching get_scale_min_k4
        let mut packed_scales = [0u8; 12];
        for j in 0..4 {
            packed_scales[j] = (sc_u[j] & 63) | ((sc_u[j + 4] >> 4) << 6);
            packed_scales[j + 4] = (m_u[j] & 63) | ((m_u[j + 4] >> 4) << 6);
            packed_scales[j + 8] = (sc_u[j + 4] & 0x0F) | ((m_u[j + 4] & 0x0F) << 4);
        }

        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(dmin).to_le_bytes());
        out.extend_from_slice(&packed_scales);

        let d_f = f16_to_f32(f32_to_f16(d));
        let dmin_f = f16_to_f32(f32_to_f16(dmin));
        for c in 0..4 {
            let sb1 = c * 2;
            let sb2 = c * 2 + 1;
            let d1 = d_f * sc_u[sb1] as f32;
            let m1 = dmin_f * m_u[sb1] as f32;
            let d2 = d_f * sc_u[sb2] as f32;
            let m2 = dmin_f * m_u[sb2] as f32;
            let inv1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
            let inv2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };
            for l in 0..32 {
                let q1 = ((chunk[c * 64 + l] + m1) * inv1).round().clamp(0.0, 15.0) as u8;
                let q2 = ((chunk[c * 64 + 32 + l] + m2) * inv2)
                    .round()
                    .clamp(0.0, 15.0) as u8;
                out.push(q1 | (q2 << 4));
            }
        }
    }
    out
}

pub fn encode_q6_k(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 256, 0);
    let mut out = Vec::with_capacity((src.len() / 256) * 210);
    for chunk in src.chunks_exact(256) {
        let mut sub_scales = [0.0f32; 16];
        for sb in 0..16 {
            let slice = &chunk[sb * 16..(sb + 1) * 16];
            let amax = slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            sub_scales[sb] = amax / 31.0;
        }
        let max_s = sub_scales.iter().fold(0.0f32, |m, &v| m.max(v));
        let d = max_s / 127.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let d_f = f16_to_f32(f32_to_f16(d));

        let mut scales = [0i8; 16];
        let mut qvals = [0u8; 256];
        for sb in 0..16 {
            let sc = (sub_scales[sb] * inv_d).round().clamp(-127.0, 127.0) as i8;
            scales[sb] = sc;
            let eff = d_f * sc as f32;
            let inv = if eff != 0.0 { 1.0 / eff } else { 0.0 };
            for j in 0..16 {
                let q = (chunk[sb * 16 + j] * inv).round().clamp(-32.0, 31.0) as i32 + 32;
                qvals[sb * 16 + j] = q as u8;
            }
        }

        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for h in 0..2 {
            let base = h * 128;
            for l in 0..32 {
                let q1 = qvals[base + l];
                let q2 = qvals[base + l + 32];
                let q3 = qvals[base + l + 64];
                let q4 = qvals[base + l + 96];
                ql[h * 64 + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                ql[h * 64 + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                qh[h * 32 + l] =
                    ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6);
            }
        }

        out.extend_from_slice(&ql);
        out.extend_from_slice(&qh);
        for sc in scales {
            out.push(sc as u8);
        }
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    }
    out
}

pub fn encode_f16(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

pub fn encode_f32(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
