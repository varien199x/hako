use serde::Serialize;

use crate::error::{PocketError, Result};
use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::pool;
use crate::quant::{dequantize_row, f32_to_f16};
use crate::simd::{
    axpy_f32_f16, axpy_f32_q8_0_kv, dot_f32, dot_f32_f16, dot_f32_q8_0_kv, matmat, matvec,
    matvec_ffn_gated, matvec_qkv_opt_gate, rms_norm, ActivationCache,
};
use crate::vulkan::{VkMatrixSlice, VulkanHybrid};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ArchKind {
    Llama,
    Qwen2,
    Qwen3,
    Gemma,
    Gemma2,
    Gemma3,
    Phi3,
    MuseGlimmer,
    Inkling2,
    MiniCpm5,
    Lfm3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum RopeStyle {
    /// Adjacent pairs `(2i, 2i+1)` — Llama, Mistral, SmolLM.
    Normal,
    /// Split-half `(i, i + rotary_dim/2)` — Qwen2, Qwen3, Gemma, Phi-3, GPT-NeoX.
    NeoX,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum FfnActivation {
    SiLU,
    GeLUTanh,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelConfig {
    pub arch: ArchKind,
    pub arch_name: String,
    pub vocab_size: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub max_ctx: usize,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: f32,
    pub rope_freq_scale: f32,
    pub rope_dim: usize,
    pub rope_style: RopeStyle,
    pub ffn_act: FfnActivation,
    pub embd_scale: f32,
    pub embd_rms_norm: bool,
    pub attn_scale: f32,
    pub logit_scale: f32,
    pub swa_window: Option<usize>,
    pub swa_pattern: Vec<bool>,
    pub attn_logit_softcap: Option<f32>,
    pub final_logit_softcap: Option<f32>,
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufFile, ctx_override: Option<usize>) -> Result<Self> {
        let arch_name = gguf
            .meta_str("general.architecture")
            .ok_or_else(|| PocketError::MissingMetadata("general.architecture".into()))?
            .to_owned();

        let (arch, rope_style, ffn_act) = match arch_name.as_str() {
            "llama" | "mistral" | "smollm" | "smollm3" | "baichuan" => {
                (ArchKind::Llama, RopeStyle::Normal, FfnActivation::SiLU)
            }
            "qwen2" | "qwen2vl" => (ArchKind::Qwen2, RopeStyle::NeoX, FfnActivation::SiLU),
            "qwen3" | "qwen3vl" => (ArchKind::Qwen3, RopeStyle::NeoX, FfnActivation::SiLU),
            "gemma" => (ArchKind::Gemma, RopeStyle::NeoX, FfnActivation::GeLUTanh),
            "gemma2" => (ArchKind::Gemma2, RopeStyle::NeoX, FfnActivation::GeLUTanh),
            "gemma3" | "gemma3text" | "gemma-3" => {
                (ArchKind::Gemma3, RopeStyle::NeoX, FfnActivation::GeLUTanh)
            }
            "phi3" | "phi4" => (ArchKind::Phi3, RopeStyle::NeoX, FfnActivation::SiLU),
            "muse-glimmer" => (ArchKind::MuseGlimmer, RopeStyle::Normal, FfnActivation::SiLU),
            "inkling2" | "inkling2_loop" => (ArchKind::Inkling2, RopeStyle::Normal, FfnActivation::SiLU),
            "minicpm5_moe" => (ArchKind::MiniCpm5, RopeStyle::NeoX, FfnActivation::SiLU),
            "lfm3" | "lfm2" | "lfm2moe" => (ArchKind::Lfm3, RopeStyle::NeoX, FfnActivation::SiLU),
            other => {
                return Err(PocketError::UnsupportedArch(other.to_owned()));
            }
        };

        let k = |suffix: &str| format!("{arch_name}.{suffix}");

        let n_embd = gguf
            .meta_usize(&k("embedding_length"))
            .ok_or_else(|| PocketError::MissingMetadata(k("embedding_length")))?;
        let n_layer = gguf
            .meta_usize(&k("block_count"))
            .ok_or_else(|| PocketError::MissingMetadata(k("block_count")))?;
        let n_head = gguf
            .meta_usize_or_first(&k("attention.head_count"))
            .ok_or_else(|| PocketError::MissingMetadata(k("attention.head_count")))?;
        let n_head_kv = {
            let first = gguf.meta_usize_or_first(&k("attention.head_count_kv"));
            match first {
                Some(v) if v > 0 => v,
                _ => gguf
                    .meta_usize_array(&k("attention.head_count_kv"))
                    .and_then(|arr| arr.into_iter().find(|&v| v > 0))
                    .unwrap_or(n_head),
            }
        };
        let head_dim = gguf
            .meta_usize(&k("attention.key_length"))
            .unwrap_or(n_embd / n_head);
        let n_ff = gguf
            .meta_usize_or_first(&k("expert_feed_forward_length"))
            .or_else(|| gguf.meta_usize(&k("feed_forward_length")))
            .ok_or_else(|| PocketError::MissingMetadata(k("feed_forward_length")))?;

        let trained_ctx = gguf.meta_usize(&k("context_length")).unwrap_or(2048);
        // Cap default context to 4096 for mobile-friendly KV cache RAM unless user overrides.
        let max_ctx = ctx_override.unwrap_or_else(|| trained_ctx.min(4096)).max(64);

        let rms_norm_eps = gguf
            .meta_f32(&k("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let post_norm_eps = if arch == ArchKind::MuseGlimmer {
            1e-8
        } else {
            rms_norm_eps
        };
        let default_rope_base = if arch == ArchKind::Gemma3 {
            1_000_000.0
        } else {
            10_000.0
        };
        let rope_freq_base = gguf.meta_f32(&k("rope.freq_base")).unwrap_or(default_rope_base);
        let rope_freq_base_swa = gguf.meta_f32(&k("rope.freq_base_swa")).unwrap_or_else(|| {
            if arch == ArchKind::Gemma3 {
                10_000.0
            } else {
                rope_freq_base
            }
        });
        let rope_scaling_factor = gguf
            .meta_f32(&k("rope.scaling.factor"))
            .unwrap_or(1.0)
            .max(1e-6);
        let rope_freq_scale = 1.0 / rope_scaling_factor;
        let rope_dim = gguf
            .meta_usize(&k("rope.dimension_count"))
            .unwrap_or(head_dim);

        let embd_info = gguf
            .tensor_info("token_embd.weight")
            .ok_or_else(|| PocketError::MissingTensor("token_embd.weight".into()))?;
        let vocab_size = embd_info.nrows();

        let embd_scale = match arch {
            ArchKind::Gemma | ArchKind::Gemma2 | ArchKind::Gemma3 => (n_embd as f32).sqrt(),
            _ => 1.0,
        };
        let embd_rms_norm = arch == ArchKind::MuseGlimmer;
        let attn_scale = match gguf.meta_f32(&k("attention.query_pre_attn_scalar")) {
            Some(s) if s > 0.0 => 1.0 / s.sqrt(),
            _ => 1.0 / (head_dim as f32).sqrt(),
        };
        let logit_scale = gguf.meta_f32(&k("logit_scale")).unwrap_or(1.0);
        let swa_window = gguf.meta_usize(&k("attention.sliding_window"));
        let swa_pattern = if let Some(pat) = gguf.meta_bool_array(&k("attention.sliding_window_pattern")) {
            pat
        } else if let Some(period) = gguf.meta_usize(&k("attention.sliding_window_pattern")) {
            if period > 0 {
                (0..n_layer).map(|i| (i + 1) % period != 0).collect()
            } else {
                vec![false; n_layer]
            }
        } else if swa_window.is_some() && arch == ArchKind::Gemma3 {
            // Gemma 3 standard 5:1 local-to-global ratio (layers 5, 11, 17, ... are global)
            (0..n_layer).map(|i| (i + 1) % 6 != 0).collect()
        } else if swa_window.is_some() && arch == ArchKind::Gemma2 {
            // Gemma 2 alternates SWA (even) and global (odd) layers
            (0..n_layer).map(|i| i % 2 == 0).collect()
        } else if swa_window.is_some() && arch == ArchKind::MuseGlimmer {
            (0..n_layer).map(|i| (i + 1) % 4 != 0).collect()
        } else {
            vec![false; n_layer]
        };

        let attn_logit_softcap = gguf.meta_f32(&k("attn_logit_softcapping"));
        let final_logit_softcap = gguf.meta_f32(&k("final_logit_softcapping"));

        Ok(Self {
            arch,
            arch_name,
            vocab_size,
            n_embd,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            n_ff,
            max_ctx,
            rms_norm_eps,
            post_norm_eps,
            rope_freq_base,
            rope_freq_base_swa,
            rope_freq_scale,
            rope_dim,
            rope_style,
            ffn_act,
            embd_scale,
            embd_rms_norm,
            attn_scale,
            logit_scale,
            swa_window,
            swa_pattern,
            attn_logit_softcap,
            final_logit_softcap,
        })
    }

    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// Estimated KV-cache RAM in bytes (reflects `Q8_0` default when `head_dim % 32 == 0`, else `F16`).
    pub fn kv_cache_bytes(&self) -> usize {
        let total = self.n_layer * 2 * self.max_ctx * self.kv_dim();
        let force_f16 = std::env::var("POCKET_KV_F16").ok().as_deref() == Some("1");
        if !force_f16 && self.head_dim > 0 && self.head_dim % 32 == 0 && self.kv_dim() % 32 == 0 {
            total + (total / 32) * std::mem::size_of::<u16>()
        } else {
            total * std::mem::size_of::<u16>()
        }
    }
}

/// Lightweight descriptor referencing zero-copy tensor weights inside `GgufFile`'s mmap.
#[derive(Clone, Copy)]
pub(crate) struct MatrixRef {
    pub(crate) offset: usize,
    pub(crate) byte_len: usize,
    pub(crate) ggml_type: GgmlType,
    pub(crate) nrows: usize,
    pub(crate) ncols: usize,
}

impl MatrixRef {
    pub(crate) fn from_info(info: &TensorInfo) -> Self {
        Self {
            offset: info.abs_offset,
            byte_len: info.byte_len,
            ggml_type: info.ggml_type,
            nrows: info.nrows(),
            ncols: info.ncols(),
        }
    }
}

enum AttnProj {
    Separate {
        wq: MatrixRef,
        wk: MatrixRef,
        wv: MatrixRef,
        bq: Option<Vec<f32>>,
        bk: Option<Vec<f32>>,
        bv: Option<Vec<f32>>,
    },
    FusedQkv {
        wqkv: MatrixRef,
        bqkv: Option<Vec<f32>>,
    },
}

enum FfnProj {
    Separate {
        w_gate: MatrixRef,
        w_up: MatrixRef,
        w_down: MatrixRef,
    },
    FusedGateUp {
        w_gate_up: MatrixRef,
        w_down: MatrixRef,
    },
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    attn_proj: AttnProj,
    attn_gate: Option<MatrixRef>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    wo: MatrixRef,
    post_attn_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn_proj: FfnProj,
    post_ffn_norm: Option<Vec<f32>>,
}

/// Storage precision for KV-cache entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvQuantMode {
    F16,
    Q8_0,
}

impl KvQuantMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "F16",
            Self::Q8_0 => "Q8_0",
        }
    }
}

/// Memory-efficient KV-cache supporting `Q8_0` (default, ~47% smaller than F16) and `F16`.
/// In `Q8_0` mode, stores contiguous `i8` quants + separate per-32-element F16 scales (SoA)
/// for aligned NEON/AVX2 attention dot/axpy kernels.
pub struct KvCache {
    mode: KvQuantMode,
    k_f16: Vec<u16>,
    v_f16: Vec<u16>,
    k_q8: Vec<i8>,
    k_sc: Vec<u16>,
    v_q8: Vec<i8>,
    v_sc: Vec<u16>,
    max_ctx: usize,
    kv_dim: usize,
    pub len: usize,
}

impl KvCache {
    pub fn new(n_layer: usize, max_ctx: usize, kv_dim: usize) -> Self {
        Self::new_checked(n_layer, max_ctx, kv_dim, kv_dim)
    }

    /// Create a KV-cache validating BOTH `kv_dim % 32 == 0` AND `head_dim % 32 == 0` before enabling `Q8_0`
    /// (prevents misaligned per-head scale indexing on models with non-multiple-of-32 `head_dim` such as 48/80/96).
    pub fn new_checked(n_layer: usize, max_ctx: usize, kv_dim: usize, head_dim: usize) -> Self {
        let force_f16 = std::env::var("POCKET_KV_F16").ok().as_deref() == Some("1");
        let mode = if !force_f16 && kv_dim > 0 && kv_dim % 32 == 0 && head_dim > 0 && head_dim % 32 == 0 {
            KvQuantMode::Q8_0
        } else {
            KvQuantMode::F16
        };
        Self::with_mode_checked(n_layer, max_ctx, kv_dim, head_dim, mode)
    }

    pub fn with_mode(n_layer: usize, max_ctx: usize, kv_dim: usize, mode: KvQuantMode) -> Self {
        Self::with_mode_checked(n_layer, max_ctx, kv_dim, kv_dim, mode)
    }

    pub fn with_mode_checked(
        n_layer: usize,
        max_ctx: usize,
        kv_dim: usize,
        head_dim: usize,
        mode: KvQuantMode,
    ) -> Self {
        let eff_mode =
            if mode == KvQuantMode::Q8_0 && kv_dim > 0 && kv_dim % 32 == 0 && head_dim > 0 && head_dim % 32 == 0 {
                KvQuantMode::Q8_0
            } else {
                KvQuantMode::F16
            };
        let total = n_layer * max_ctx * kv_dim;
        match eff_mode {
            KvQuantMode::F16 => Self {
                mode: KvQuantMode::F16,
                k_f16: vec![0u16; total],
                v_f16: vec![0u16; total],
                k_q8: Vec::new(),
                k_sc: Vec::new(),
                v_q8: Vec::new(),
                v_sc: Vec::new(),
                max_ctx,
                kv_dim,
                len: 0,
            },
            KvQuantMode::Q8_0 => {
                let n_sc = total / 32;
                Self {
                    mode: KvQuantMode::Q8_0,
                    k_f16: Vec::new(),
                    v_f16: Vec::new(),
                    k_q8: vec![0i8; total],
                    k_sc: vec![0u16; n_sc],
                    v_q8: vec![0i8; total],
                    v_sc: vec![0u16; n_sc],
                    max_ctx,
                    kv_dim,
                    len: 0,
                }
            }
        }
    }

    pub fn quant_mode(&self) -> KvQuantMode {
        self.mode
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn byte_size(&self) -> usize {
        (self.k_f16.len() + self.v_f16.len()) * 2
            + (self.k_q8.len() + self.v_q8.len())
            + (self.k_sc.len() + self.v_sc.len()) * 2
    }

    #[inline]
    fn quantize_q8_0_slice(src: &[f32], dst_q: &mut [i8], dst_sc: &mut [u16]) {
        let nb = src.len() / 32;
        for b in 0..nb {
            let s = &src[b * 32..b * 32 + 32];
            let q = &mut dst_q[b * 32..b * 32 + 32];
            let mut amax = 0.0f32;
            for &v in s {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d = amax / 127.0;
            dst_sc[b] = f32_to_f16(d);
            let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
            for i in 0..32 {
                q[i] = (s[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    #[inline]
    pub fn write_kv(&mut self, layer: usize, pos: usize, k_f32: &[f32], v_f32: &[f32]) {
        let base = (layer * self.max_ctx + pos) * self.kv_dim;
        match self.mode {
            KvQuantMode::F16 => {
                let k_dst = &mut self.k_f16[base..base + self.kv_dim];
                let v_dst = &mut self.v_f16[base..base + self.kv_dim];
                for i in 0..self.kv_dim {
                    k_dst[i] = f32_to_f16(k_f32[i]);
                    v_dst[i] = f32_to_f16(v_f32[i]);
                }
            }
            KvQuantMode::Q8_0 => {
                let sc_base = base / 32;
                let n_sc = self.kv_dim / 32;
                Self::quantize_q8_0_slice(
                    &k_f32[..self.kv_dim],
                    &mut self.k_q8[base..base + self.kv_dim],
                    &mut self.k_sc[sc_base..sc_base + n_sc],
                );
                Self::quantize_q8_0_slice(
                    &v_f32[..self.kv_dim],
                    &mut self.v_q8[base..base + self.kv_dim],
                    &mut self.v_sc[sc_base..sc_base + n_sc],
                );
            }
        }
    }

    #[inline]
    pub fn dot_k_head(&self, layer: usize, pos: usize, kv_head: usize, head_dim: usize, q_head: &[f32]) -> f32 {
        let base = (layer * self.max_ctx + pos) * self.kv_dim + kv_head * head_dim;
        match self.mode {
            KvQuantMode::F16 => dot_f32_f16(q_head, &self.k_f16[base..base + head_dim]),
            KvQuantMode::Q8_0 => {
                let sc_base = base / 32;
                dot_f32_q8_0_kv(
                    q_head,
                    &self.k_q8[base..base + head_dim],
                    &self.k_sc[sc_base..sc_base + head_dim / 32],
                )
            }
        }
    }

    #[inline]
    pub fn axpy_v_head(
        &self,
        layer: usize,
        pos: usize,
        kv_head: usize,
        head_dim: usize,
        out_head: &mut [f32],
        weight: f32,
    ) {
        let base = (layer * self.max_ctx + pos) * self.kv_dim + kv_head * head_dim;
        match self.mode {
            KvQuantMode::F16 => axpy_f32_f16(out_head, &self.v_f16[base..base + head_dim], weight),
            KvQuantMode::Q8_0 => {
                let sc_base = base / 32;
                axpy_f32_q8_0_kv(
                    out_head,
                    &self.v_q8[base..base + head_dim],
                    &self.v_sc[sc_base..sc_base + head_dim / 32],
                    weight,
                );
            }
        }
    }

    pub fn n_layers(&self) -> usize {
        let stride = self.max_ctx * self.kv_dim;
        if stride == 0 {
            return 0;
        }
        match self.mode {
            KvQuantMode::F16 => self.k_f16.len() / stride,
            KvQuantMode::Q8_0 => self.k_q8.len() / stride,
        }
    }

    /// Compact per-layer copy of KV entries `0..prefix_len` for O(1) prefix reuse across chats/retries.
    pub fn snapshot_prefix(&self, prefix_len: usize) -> Option<KvPrefixSnapshot> {
        if prefix_len == 0 || prefix_len > self.len || prefix_len > self.max_ctx {
            return None;
        }
        let n_layer = self.n_layers();
        let row_elems = prefix_len * self.kv_dim;
        let total = n_layer * row_elems;
        match self.mode {
            KvQuantMode::F16 => {
                let mut k_f16 = Vec::with_capacity(total);
                let mut v_f16 = Vec::with_capacity(total);
                for l in 0..n_layer {
                    let base = l * self.max_ctx * self.kv_dim;
                    k_f16.extend_from_slice(&self.k_f16[base..base + row_elems]);
                    v_f16.extend_from_slice(&self.v_f16[base..base + row_elems]);
                }
                Some(KvPrefixSnapshot {
                    mode: KvQuantMode::F16,
                    n_layer,
                    kv_dim: self.kv_dim,
                    prefix_len,
                    k_f16,
                    v_f16,
                    k_q8: Vec::new(),
                    k_sc: Vec::new(),
                    v_q8: Vec::new(),
                    v_sc: Vec::new(),
                })
            }
            KvQuantMode::Q8_0 => {
                let row_sc = row_elems / 32;
                let mut k_q8 = Vec::with_capacity(total);
                let mut k_sc = Vec::with_capacity(n_layer * row_sc);
                let mut v_q8 = Vec::with_capacity(total);
                let mut v_sc = Vec::with_capacity(n_layer * row_sc);
                for l in 0..n_layer {
                    let base = l * self.max_ctx * self.kv_dim;
                    let sc_base = base / 32;
                    k_q8.extend_from_slice(&self.k_q8[base..base + row_elems]);
                    k_sc.extend_from_slice(&self.k_sc[sc_base..sc_base + row_sc]);
                    v_q8.extend_from_slice(&self.v_q8[base..base + row_elems]);
                    v_sc.extend_from_slice(&self.v_sc[sc_base..sc_base + row_sc]);
                }
                Some(KvPrefixSnapshot {
                    mode: KvQuantMode::Q8_0,
                    n_layer,
                    kv_dim: self.kv_dim,
                    prefix_len,
                    k_f16: Vec::new(),
                    v_f16: Vec::new(),
                    k_q8,
                    k_sc,
                    v_q8,
                    v_sc,
                })
            }
        }
    }

    /// Restore a previously snapshotted KV prefix into `0..snap.prefix_len`.
    pub fn restore_prefix(&mut self, snap: &KvPrefixSnapshot) -> bool {
        if snap.mode != self.mode
            || snap.n_layer != self.n_layers()
            || snap.kv_dim != self.kv_dim
            || snap.prefix_len > self.max_ctx
        {
            return false;
        }
        let row_elems = snap.prefix_len * self.kv_dim;
        match self.mode {
            KvQuantMode::F16 => {
                for l in 0..snap.n_layer {
                    let dst_base = l * self.max_ctx * self.kv_dim;
                    let src_base = l * row_elems;
                    self.k_f16[dst_base..dst_base + row_elems]
                        .copy_from_slice(&snap.k_f16[src_base..src_base + row_elems]);
                    self.v_f16[dst_base..dst_base + row_elems]
                        .copy_from_slice(&snap.v_f16[src_base..src_base + row_elems]);
                }
            }
            KvQuantMode::Q8_0 => {
                let row_sc = row_elems / 32;
                for l in 0..snap.n_layer {
                    let dst_base = l * self.max_ctx * self.kv_dim;
                    let dst_sc = dst_base / 32;
                    let src_base = l * row_elems;
                    let src_sc = l * row_sc;
                    self.k_q8[dst_base..dst_base + row_elems]
                        .copy_from_slice(&snap.k_q8[src_base..src_base + row_elems]);
                    self.k_sc[dst_sc..dst_sc + row_sc]
                        .copy_from_slice(&snap.k_sc[src_sc..src_sc + row_sc]);
                    self.v_q8[dst_base..dst_base + row_elems]
                        .copy_from_slice(&snap.v_q8[src_base..src_base + row_elems]);
                    self.v_sc[dst_sc..dst_sc + row_sc]
                        .copy_from_slice(&snap.v_sc[src_sc..src_sc + row_sc]);
                }
            }
        }
        self.len = snap.prefix_len;
        true
    }
}

/// Compact snapshot of the first `prefix_len` positions of a `KvCache`.
#[derive(Clone)]
pub struct KvPrefixSnapshot {
    mode: KvQuantMode,
    n_layer: usize,
    kv_dim: usize,
    pub prefix_len: usize,
    k_f16: Vec<u16>,
    v_f16: Vec<u16>,
    k_q8: Vec<i8>,
    k_sc: Vec<u16>,
    v_q8: Vec<i8>,
    v_sc: Vec<u16>,
}

impl KvPrefixSnapshot {
    pub fn byte_size(&self) -> usize {
        (self.k_f16.len() + self.v_f16.len()) * 2
            + (self.k_q8.len() + self.v_q8.len())
            + (self.k_sc.len() + self.v_sc.len()) * 2
    }

    pub fn write_to<W: std::io::Write>(&self, w: &mut W) -> std::io::Result<()> {
        let mode_b: u8 = match self.mode {
            KvQuantMode::F16 => 0,
            KvQuantMode::Q8_0 => 1,
        };
        w.write_all(&[mode_b])?;
        w.write_all(&(self.n_layer as u32).to_le_bytes())?;
        w.write_all(&(self.kv_dim as u32).to_le_bytes())?;
        w.write_all(&(self.prefix_len as u32).to_le_bytes())?;
        let write_u16s = |w: &mut W, xs: &[u16]| -> std::io::Result<()> {
            w.write_all(&(xs.len() as u64).to_le_bytes())?;
            for &v in xs {
                w.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        };
        let write_i8s = |w: &mut W, xs: &[i8]| -> std::io::Result<()> {
            w.write_all(&(xs.len() as u64).to_le_bytes())?;
            let bytes = unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const u8, xs.len()) };
            w.write_all(bytes)
        };
        match self.mode {
            KvQuantMode::F16 => {
                write_u16s(w, &self.k_f16)?;
                write_u16s(w, &self.v_f16)?;
            }
            KvQuantMode::Q8_0 => {
                write_i8s(w, &self.k_q8)?;
                write_u16s(w, &self.k_sc)?;
                write_i8s(w, &self.v_q8)?;
                write_u16s(w, &self.v_sc)?;
            }
        }
        Ok(())
    }

    pub fn read_from<R: std::io::Read>(r: &mut R) -> std::io::Result<Self> {
        let mut b1 = [0u8; 1];
        r.read_exact(&mut b1)?;
        let mode = match b1[0] {
            0 => KvQuantMode::F16,
            1 => KvQuantMode::Q8_0,
            _ => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad kv mode")),
        };
        let mut u4 = [0u8; 4];
        r.read_exact(&mut u4)?;
        let n_layer = u32::from_le_bytes(u4) as usize;
        r.read_exact(&mut u4)?;
        let kv_dim = u32::from_le_bytes(u4) as usize;
        r.read_exact(&mut u4)?;
        let prefix_len = u32::from_le_bytes(u4) as usize;
        let max_elems: usize = 64 * 1024 * 1024;
        let read_u16s = |r: &mut R| -> std::io::Result<Vec<u16>> {
            let mut u8b = [0u8; 8];
            r.read_exact(&mut u8b)?;
            let n = u64::from_le_bytes(u8b) as usize;
            if n > max_elems {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "kv vec too large"));
            }
            let mut raw = vec![0u8; n * 2];
            r.read_exact(&mut raw)?;
            let mut out = Vec::with_capacity(n);
            for ch in raw.chunks_exact(2) {
                out.push(u16::from_le_bytes([ch[0], ch[1]]));
            }
            Ok(out)
        };
        let read_i8s = |r: &mut R| -> std::io::Result<Vec<i8>> {
            let mut u8b = [0u8; 8];
            r.read_exact(&mut u8b)?;
            let n = u64::from_le_bytes(u8b) as usize;
            if n > max_elems {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "kv vec too large"));
            }
            let mut out = vec![0i8; n];
            let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n) };
            r.read_exact(bytes)?;
            Ok(out)
        };
        match mode {
            KvQuantMode::F16 => {
                let k_f16 = read_u16s(r)?;
                let v_f16 = read_u16s(r)?;
                let expect = n_layer.saturating_mul(prefix_len).saturating_mul(kv_dim);
                if k_f16.len() != expect || v_f16.len() != expect {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "kv f16 len mismatch"));
                }
                Ok(Self {
                    mode, n_layer, kv_dim, prefix_len,
                    k_f16, v_f16,
                    k_q8: Vec::new(), k_sc: Vec::new(), v_q8: Vec::new(), v_sc: Vec::new(),
                })
            }
            KvQuantMode::Q8_0 => {
                let k_q8 = read_i8s(r)?;
                let k_sc = read_u16s(r)?;
                let v_q8 = read_i8s(r)?;
                let v_sc = read_u16s(r)?;
                let expect = n_layer.saturating_mul(prefix_len).saturating_mul(kv_dim);
                let expect_sc = expect / 32;
                if k_q8.len() != expect || v_q8.len() != expect || k_sc.len() != expect_sc || v_sc.len() != expect_sc {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "kv q8 len mismatch"));
                }
                Ok(Self {
                    mode, n_layer, kv_dim, prefix_len,
                    k_f16: Vec::new(), v_f16: Vec::new(),
                    k_q8, k_sc, v_q8, v_sc,
                })
            }
        }
    }
}

/// Pre-allocated per-token scratchpad so decode performs ZERO heap allocations.
pub struct Scratchpad {
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    qkv_tmp: Vec<f32>,
    attn_gate_buf: Vec<f32>,
    att_scores: Vec<f32>,
    hb: Vec<f32>,
    gate_up_tmp: Vec<f32>,
    pub logits: Vec<f32>,
    act_cache: ActivationCache,
}

impl Scratchpad {
    pub fn new(cfg: &ModelConfig) -> Self {
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        Self {
            x: vec![0.0; cfg.n_embd],
            xb: vec![0.0; cfg.n_embd],
            xb2: vec![0.0; q_dim.max(cfg.n_embd)],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            qkv_tmp: vec![0.0; q_dim + 2 * kv_dim],
            attn_gate_buf: vec![0.0; q_dim],
            att_scores: vec![0.0; cfg.max_ctx],
            hb: vec![0.0; cfg.n_ff],
            gate_up_tmp: vec![0.0; cfg.n_ff * 2],
            logits: vec![0.0; cfg.vocab_size],
            act_cache: ActivationCache::default(),
        }
    }

    pub fn resize_context(&mut self, max_ctx: usize) {
        if self.att_scores.len() < max_ctx {
            self.att_scores.resize(max_ctx, 0.0);
        }
    }
}

#[derive(Default)]
struct VkLayerWeights {
    wq: Option<VkMatrixSlice>,
    wk: Option<VkMatrixSlice>,
    wv: Option<VkMatrixSlice>,
    attn_gate: Option<VkMatrixSlice>,
    wo: Option<VkMatrixSlice>,
    ffn_gate: Option<VkMatrixSlice>,
    ffn_up: Option<VkMatrixSlice>,
    ffn_down: Option<VkMatrixSlice>,
}

/// Zero-copy Transformer runtime operating directly on `GgufFile`'s mmap weights,
/// optionally paired with a heterogeneous Vulkan GPU compute backend on Android.
pub struct TransformerModel {
    pub config: ModelConfig,
    token_embd: MatrixRef,
    output_norm: Vec<f32>,
    output_weight: MatrixRef,
    layers: Vec<LayerWeights>,
    /// Precomputed global RoPE cos/sin tables: `[max_ctx * (rope_dim / 2)]`.
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    /// Optional local SWA RoPE cos/sin tables (e.g. Gemma 3 local 10k vs global 1M RoPE).
    rope_cos_swa: Option<Vec<f32>>,
    rope_sin_swa: Option<Vec<f32>>,
    vk: Option<VulkanHybrid>,
    vk_layers: Vec<VkLayerWeights>,
    vk_output: Option<VkMatrixSlice>,
}

impl TransformerModel {
    /// Bind layer descriptors directly to the zero-copy `GgufFile` mmap.
    /// Only small 1D norm/bias vectors are decoded to f32 (typically < 2 MB total);
    /// all 2D weight matrices stay zero-copy in the mmap!
    pub fn from_gguf(gguf: &GgufFile, ctx_override: Option<usize>) -> Result<Self> {
        let config = ModelConfig::from_gguf(gguf, ctx_override)?;

        let embd_info = gguf
            .tensor_info("token_embd.weight")
            .ok_or_else(|| PocketError::MissingTensor("token_embd.weight".into()))?;
        let token_embd = MatrixRef::from_info(embd_info);

        let output_norm = load_vec_f32(gguf, "output_norm.weight")?;

        // Tied embeddings fallback if `output.weight` is omitted (e.g. Qwen2.5-0.5B, SmolLM2, Gemma).
        let output_weight = gguf
            .tensor_info("output.weight")
            .map(MatrixRef::from_info)
            .unwrap_or(token_embd);

        let mut layers = Vec::with_capacity(config.n_layer);
        for l in 0..config.n_layer {
            let attn_norm = load_vec_f32(gguf, &format!("blk.{l}.attn_norm.weight"))?;

            let attn_proj = if let Some(qkv_info) = gguf.tensor_info(&format!("blk.{l}.attn_qkv.weight")) {
                let bqkv = load_opt_vec_f32(gguf, &format!("blk.{l}.attn_qkv.bias"));
                AttnProj::FusedQkv {
                    wqkv: MatrixRef::from_info(qkv_info),
                    bqkv,
                }
            } else {
                let wq = require_matrix(gguf, &format!("blk.{l}.attn_q.weight"))?;
                let wk = require_matrix(gguf, &format!("blk.{l}.attn_k.weight"))?;
                let wv = require_matrix(gguf, &format!("blk.{l}.attn_v.weight"))?;
                let bq = load_opt_vec_f32(gguf, &format!("blk.{l}.attn_q.bias"));
                let bk = load_opt_vec_f32(gguf, &format!("blk.{l}.attn_k.bias"));
                let bv = load_opt_vec_f32(gguf, &format!("blk.{l}.attn_v.bias"));
                AttnProj::Separate {
                    wq,
                    wk,
                    wv,
                    bq,
                    bk,
                    bv,
                }
            };

            let attn_gate = gguf
                .tensor_info(&format!("blk.{l}.attn_gate.weight"))
                .map(MatrixRef::from_info);
            let q_norm = load_opt_vec_f32(gguf, &format!("blk.{l}.attn_q_norm.weight"));
            let k_norm = load_opt_vec_f32(gguf, &format!("blk.{l}.attn_k_norm.weight"));
            let wo = require_matrix(gguf, &format!("blk.{l}.attn_output.weight"))?;
            let post_attn_norm =
                load_opt_vec_f32(gguf, &format!("blk.{l}.post_attention_norm.weight"));
            let ffn_norm = load_vec_f32(gguf, &format!("blk.{l}.ffn_norm.weight"))?;

            let w_down = require_matrix(gguf, &format!("blk.{l}.ffn_down.weight"))?;
            let ffn_proj = if let Some(gate_info) = gguf.tensor_info(&format!("blk.{l}.ffn_gate.weight")) {
                let w_up = require_matrix(gguf, &format!("blk.{l}.ffn_up.weight"))?;
                FfnProj::Separate {
                    w_gate: MatrixRef::from_info(gate_info),
                    w_up,
                    w_down,
                }
            } else {
                let w_gate_up = require_matrix(gguf, &format!("blk.{l}.ffn_up.weight"))?;
                FfnProj::FusedGateUp { w_gate_up, w_down }
            };

            let post_ffn_norm = load_opt_vec_f32(gguf, &format!("blk.{l}.post_ffw_norm.weight"));

            layers.push(LayerWeights {
                attn_norm,
                attn_proj,
                attn_gate,
                q_norm,
                k_norm,
                wo,
                post_attn_norm,
                ffn_norm,
                ffn_proj,
                post_ffn_norm,
            });
        }

        // Precompute global RoPE sin/cos tables (with optional linear scaling) + optional SWA RoPE tables
        let (rope_cos, rope_sin) = build_rope_tables(
            config.max_ctx,
            config.rope_dim,
            config.rope_freq_base,
            config.rope_freq_scale,
        );
        let need_swa_rope = config.swa_pattern.iter().any(|&b| b)
            && ((config.rope_freq_base_swa - config.rope_freq_base).abs() > 1e-3
                || (config.rope_freq_scale - 1.0).abs() > 1e-5);
        let (rope_cos_swa, rope_sin_swa) = if need_swa_rope {
            let (c, s) = build_rope_tables(config.max_ctx, config.rope_dim, config.rope_freq_base_swa, 1.0);
            (Some(c), Some(s))
        } else {
            (None, None)
        };

        // Optional heterogeneous Vulkan GPU split on Android (repacks ~50% of IQ2_S / ~58% of Q4_K
        // into zero-overhead 128-row SoA GPU buffers and drops CPU page-cache duplicates).
        let (vk, vk_layers, vk_output) = init_vulkan_hybrid(gguf, &config, &layers, output_weight);

        Ok(Self {
            config,
            token_embd,
            output_norm,
            output_weight,
            layers,
            rope_cos,
            rope_sin,
            rope_cos_swa,
            rope_sin_swa,
            vk,
            vk_layers,
            vk_output,
        })
    }

    pub fn vulkan_active(&self) -> bool {
        self.vk.is_some()
    }

    pub fn resize_context(&mut self, new_max_ctx: usize) {
        let max_ctx = new_max_ctx.clamp(64, 8192);
        if max_ctx == self.config.max_ctx {
            return;
        }
        self.config.max_ctx = max_ctx;
        let (c, s) = build_rope_tables(
            max_ctx,
            self.config.rope_dim,
            self.config.rope_freq_base,
            self.config.rope_freq_scale,
        );
        self.rope_cos = c;
        self.rope_sin = s;
        if self.rope_cos_swa.is_some() {
            let (cs, ss) = build_rope_tables(max_ctx, self.config.rope_dim, self.config.rope_freq_base_swa, 1.0);
            self.rope_cos_swa = Some(cs);
            self.rope_sin_swa = Some(ss);
        }
    }

    /// Embed a single token ID using this model's raw `token_embd` without target `embd_rms_norm`
    /// (required by DFlash-2 drafts per `dflash.cpp`: `ggml_get_rows(tok_embd, inp_tokens)`).
    #[inline]
    pub(crate) fn embed_token_raw(&self, gguf: &GgufFile, token_id: u32, dst: &mut [f32]) {
        let cfg = &self.config;
        let tid = (token_id as usize).min(cfg.vocab_size - 1);
        let emb_row_bytes = (self.token_embd.ncols / self.token_embd.ggml_type.block_size())
            * self.token_embd.ggml_type.type_size();
        let emb_bytes = slice_matrix(gguf, self.token_embd);
        let row_slice = &emb_bytes[tid * emb_row_bytes..(tid + 1) * emb_row_bytes];
        dequantize_row(self.token_embd.ggml_type, row_slice, dst);
    }

    /// Embed a single token ID using this model's `token_embd` (applying target norm/scale).
    #[inline]
    pub(crate) fn embed_token(&self, gguf: &GgufFile, token_id: u32, dst: &mut [f32]) {
        let cfg = &self.config;
        self.embed_token_raw(gguf, token_id, dst);
        if cfg.embd_rms_norm {
            rms_norm_unit_inplace(dst, cfg.rms_norm_eps);
        }
        if cfg.embd_scale != 1.0 {
            for val in dst.iter_mut() {
                *val *= cfg.embd_scale;
            }
        }
    }

    #[inline]
    pub(crate) fn output_weight(&self) -> MatrixRef {
        self.output_weight
    }

    #[inline]
    pub(crate) fn apply_logit_transforms(&self, logits: &mut [f32]) {
        let scale = self.config.logit_scale;
        let cap_opt = self.config.final_logit_softcap;
        if scale == 1.0 && cap_opt.is_none() {
            return;
        }
        if let Some(cap) = cap_opt {
            let inv_cap = scale / cap;
            for l in logits.iter_mut() {
                *l = (*l * inv_cap).tanh() * cap;
            }
        } else {
            for l in logits.iter_mut() {
                *l *= scale;
            }
        }
    }

    /// Batched prompt prefill: processes `tokens` starting at `start_pos` in chunks of up to 16
    /// tokens so each quantized weight matrix is streamed from RAM once per chunk instead of once
    /// per token (4x-12x faster prompt processing and TTFT on 4B/8B models).
    pub fn forward_batch(
        &self,
        gguf: &GgufFile,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        s: &mut Scratchpad,
        compute_last_logits: bool,
    ) -> Result<()> {
        if tokens.len() == 1 {
            return self.forward_token(gguf, tokens[0], start_pos, kv, s, compute_last_logits);
        }
        self.forward_batch_with_taps(
            gguf,
            tokens,
            start_pos,
            kv,
            s,
            compute_last_logits,
            false,
            &[],
            None,
            None,
        )
    }

    /// Extended batched forward pass supporting DFlash-2 target hidden-state tapping and
    /// all-position batched logit verification (`compute_all_logits = true`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_with_taps(
        &self,
        gguf: &GgufFile,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        s: &mut Scratchpad,
        compute_last_logits: bool,
        compute_all_logits: bool,
        tap_layers: &[usize],
        mut tapped_out: Option<&mut Vec<f32>>,
        mut all_logits_out: Option<&mut Vec<f32>>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }

        let cfg = &self.config;
        let end_pos = start_pos + tokens.len();
        if end_pos > cfg.max_ctx {
            return Err(PocketError::ContextExceeded {
                pos: end_pos - 1,
                max_ctx: cfg.max_ctx,
            });
        }

        let n_taps = tap_layers.len();
        if let Some(ref mut tap_buf) = tapped_out {
            tap_buf.resize(tokens.len() * n_taps * cfg.n_embd, 0.0);
        }
        if compute_all_logits {
            if let Some(ref mut lo) = all_logits_out {
                lo.resize(tokens.len() * cfg.vocab_size, 0.0);
            }
        }

        const CHUNK_B: usize = 16;
        let half_rope = cfg.rope_dim / 2;
        let heads_per_kv = cfg.n_head / cfg.n_head_kv;
        let inv_sqrt_d = cfg.attn_scale;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();

        let mut x_b = vec![0.0f32; CHUNK_B * cfg.n_embd];
        let mut xb_b = vec![0.0f32; CHUNK_B * cfg.n_embd];
        let mut q_b = vec![0.0f32; CHUNK_B * q_dim];
        let mut k_b = vec![0.0f32; CHUNK_B * kv_dim];
        let mut v_b = vec![0.0f32; CHUNK_B * kv_dim];
        let mut att_b = vec![0.0f32; CHUNK_B * q_dim];
        let mut hb_b = vec![0.0f32; CHUNK_B * cfg.n_ff];
        let mut hb2_b = vec![0.0f32; CHUNK_B * cfg.n_ff];
        let mut gate_b = Vec::new();
        let mut qkv_b = Vec::new();
        let mut gate_up_b = Vec::new();
        let mut vk_cpu_scratch = Vec::new();
        let mut vk_cpu_scratch2 = Vec::new();
        let vk_prefill_enabled = self.vk.is_some()
            && std::env::var("POCKET_VK_PREFILL").ok().as_deref() != Some("0");
        let vk_prefill_min_b = std::env::var("POCKET_VK_PREFILL_MIN_B")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .max(2);

        let mut offset = 0usize;
        while offset < tokens.len() {
            let b = (tokens.len() - offset).min(CHUNK_B);
            let chunk_start_pos = start_pos + offset;
            let is_last_chunk = offset + b == tokens.len();
            let vk_opt = if vk_prefill_enabled && b >= vk_prefill_min_b {
                self.vk.as_ref()
            } else {
                None
            };

            // 1. Embed `b` tokens
            for t in 0..b {
                let dst = &mut x_b[t * cfg.n_embd..(t + 1) * cfg.n_embd];
                self.embed_token(gguf, tokens[offset + t], dst);
            }

            // 2. Layers
            for (l, layer) in self.layers.iter().enumerate() {
                // Tap layer input residual stream for DFlash-2 (`t_layer_inp[l]`)
                if n_taps > 0 {
                    if let Some(ti) = tap_layers.iter().position(|&tl| tl == l) {
                        if let Some(ref mut tap_buf) = tapped_out {
                            for t in 0..b {
                                let dst_off = ((offset + t) * n_taps + ti) * cfg.n_embd;
                                tap_buf[dst_off..dst_off + cfg.n_embd]
                                    .copy_from_slice(&x_b[t * cfg.n_embd..(t + 1) * cfg.n_embd]);
                            }
                        }
                    }
                }
                for t in 0..b {
                    rms_norm(
                        &mut xb_b[t * cfg.n_embd..(t + 1) * cfg.n_embd],
                        &x_b[t * cfg.n_embd..(t + 1) * cfg.n_embd],
                        &layer.attn_norm,
                        cfg.rms_norm_eps,
                    );
                }

                let vkl = self.vk_layers.get(l);
                let xb_slice = &xb_b[..b * cfg.n_embd];
                let mut gate_precomputed = false;
                match &layer.attn_proj {
                    AttnProj::Separate {
                        wq,
                        wk,
                        wv,
                        bq,
                        bk,
                        bv,
                    } => {
                        if let Some(ag) = layer.attn_gate {
                            gate_b.resize(b * q_dim, 0.0);
                            run_matmat_pair_hybrid(
                                gguf,
                                *wq,
                                ag,
                                vk_opt,
                                vkl.and_then(|v| v.wq),
                                vkl.and_then(|v| v.attn_gate),
                                b,
                                xb_slice,
                                &mut q_b[..b * q_dim],
                                &mut gate_b[..b * q_dim],
                                &mut vk_cpu_scratch,
                                &mut vk_cpu_scratch2,
                            );
                            gate_precomputed = true;
                        } else {
                            run_matmat_hybrid(gguf, *wq, vk_opt, vkl.and_then(|v| v.wq), b, xb_slice, &mut q_b[..b * q_dim], &mut vk_cpu_scratch);
                        }
                        run_matmat_pair_hybrid(
                            gguf,
                            *wk,
                            *wv,
                            vk_opt,
                            vkl.and_then(|v| v.wk),
                            vkl.and_then(|v| v.wv),
                            b,
                            xb_slice,
                            &mut k_b[..b * kv_dim],
                            &mut v_b[..b * kv_dim],
                            &mut vk_cpu_scratch,
                            &mut vk_cpu_scratch2,
                        );
                        for t in 0..b {
                            if let Some(bias) = bq {
                                add_bias(&mut q_b[t * q_dim..(t + 1) * q_dim], bias);
                            }
                            if let Some(bias) = bk {
                                add_bias(&mut k_b[t * kv_dim..(t + 1) * kv_dim], bias);
                            }
                            if let Some(bias) = bv {
                                add_bias(&mut v_b[t * kv_dim..(t + 1) * kv_dim], bias);
                            }
                        }
                    }
                    AttnProj::FusedQkv { wqkv, bqkv } => {
                        let qkv_dim = q_dim + 2 * kv_dim;
                        qkv_b.resize(b * qkv_dim, 0.0);
                        matmat(wqkv.ggml_type, slice_matrix(gguf, *wqkv), wqkv.nrows, wqkv.ncols, b, xb_slice, &mut qkv_b[..b * qkv_dim]);
                        for t in 0..b {
                            let row = &mut qkv_b[t * qkv_dim..(t + 1) * qkv_dim];
                            if let Some(bias) = bqkv {
                                add_bias(row, bias);
                            }
                            q_b[t * q_dim..(t + 1) * q_dim].copy_from_slice(&row[..q_dim]);
                            k_b[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&row[q_dim..q_dim + kv_dim]);
                            v_b[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&row[q_dim + kv_dim..]);
                        }
                    }
                }

                // Q/K norm, per-layer RoPE (SWA vs global), and KV write for each token in chunk
                let is_swa = cfg.swa_pattern.get(l).copied().unwrap_or(false);
                let (rcos_tbl, rsin_tbl) = if is_swa {
                    match (&self.rope_cos_swa, &self.rope_sin_swa) {
                        (Some(c), Some(s)) => (c.as_slice(), s.as_slice()),
                        _ => (self.rope_cos.as_slice(), self.rope_sin.as_slice()),
                    }
                } else {
                    (self.rope_cos.as_slice(), self.rope_sin.as_slice())
                };
                for t in 0..b {
                    let pos = chunk_start_pos + t;
                    let q_t = &mut q_b[t * q_dim..(t + 1) * q_dim];
                    let k_t = &mut k_b[t * kv_dim..(t + 1) * kv_dim];
                    let v_t = &v_b[t * kv_dim..(t + 1) * kv_dim];

                    if let Some(qn) = &layer.q_norm {
                        for h in 0..cfg.n_head {
                            rms_norm_inplace(&mut q_t[h * cfg.head_dim..(h + 1) * cfg.head_dim], qn, cfg.rms_norm_eps);
                        }
                    }
                    if let Some(kn) = &layer.k_norm {
                        for h in 0..cfg.n_head_kv {
                            rms_norm_inplace(&mut k_t[h * cfg.head_dim..(h + 1) * cfg.head_dim], kn, cfg.rms_norm_eps);
                        }
                    }
                    let cos_row = &rcos_tbl[pos * half_rope..(pos + 1) * half_rope];
                    let sin_row = &rsin_tbl[pos * half_rope..(pos + 1) * half_rope];
                    apply_rope(q_t, cfg.n_head, cfg.head_dim, cfg.rope_dim, cfg.rope_style, cos_row, sin_row);
                    apply_rope(k_t, cfg.n_head_kv, cfg.head_dim, cfg.rope_dim, cfg.rope_style, cos_row, sin_row);
                    kv.write_kv(l, pos, k_t, v_t);
                }

                // Causal attention for each token in chunk (with SWA window on SWA layers)
                att_b[..b * q_dim].fill(0.0);
                for t in 0..b {
                    let pos = chunk_start_pos + t;
                    let seq_len = pos + 1;
                    let step_start = if is_swa {
                        cfg.swa_window
                            .map(|w| seq_len.saturating_sub(w))
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    let q_t = &q_b[t * q_dim..(t + 1) * q_dim];
                    let att_out = &mut att_b[t * q_dim..(t + 1) * q_dim];
                    for h in 0..cfg.n_head {
                        let kv_h = h / heads_per_kv;
                        let q_head = &q_t[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                        let mut max_score = f32::NEG_INFINITY;
                        for step in step_start..seq_len {
                            let mut score = kv.dot_k_head(l, step, kv_h, cfg.head_dim, q_head) * inv_sqrt_d;
                            if let Some(cap) = cfg.attn_logit_softcap {
                                score = (score / cap).tanh() * cap;
                            }
                            s.att_scores[step] = score;
                            if score > max_score {
                                max_score = score;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for step in step_start..seq_len {
                            let e = (s.att_scores[step] - max_score).exp();
                            s.att_scores[step] = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp.max(1e-12);
                        let out_head = &mut att_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                        for step in step_start..seq_len {
                            let w = s.att_scores[step] * inv_sum;
                            kv.axpy_v_head(l, step, kv_h, cfg.head_dim, out_head, w);
                        }
                    }
                }

                // Optional Muse-Glimmer attention output gate: sigmoid(attn_gate @ attn_inp) * att_out
                if let Some(ag) = layer.attn_gate {
                    if !gate_precomputed {
                        gate_b.resize(b * q_dim, 0.0);
                        run_matmat_hybrid(gguf, ag, vk_opt, vkl.and_then(|v| v.attn_gate), b, &xb_b[..b * cfg.n_embd], &mut gate_b[..b * q_dim], &mut vk_cpu_scratch);
                    }
                    for (a, &g) in att_b[..b * q_dim].iter_mut().zip(gate_b[..b * q_dim].iter()) {
                        *a *= 1.0 / (1.0 + (-g).exp());
                    }
                }

                // Output projection + residual
                run_matmat_hybrid(
                    gguf,
                    layer.wo,
                    vk_opt,
                    vkl.and_then(|v| v.wo),
                    b,
                    &att_b[..b * q_dim],
                    &mut xb_b[..b * cfg.n_embd],
                    &mut vk_cpu_scratch,
                );
                for t in 0..b {
                    let xb_t = &mut xb_b[t * cfg.n_embd..(t + 1) * cfg.n_embd];
                    if let Some(pan) = &layer.post_attn_norm {
                        rms_norm_inplace(xb_t, pan, cfg.post_norm_eps);
                    }
                    let x_t = &mut x_b[t * cfg.n_embd..(t + 1) * cfg.n_embd];
                    for i in 0..cfg.n_embd {
                        x_t[i] += xb_t[i];
                    }
                    rms_norm(xb_t, x_t, &layer.ffn_norm, cfg.rms_norm_eps);
                }

                // Gated FFN across batch
                let xb_slice = &xb_b[..b * cfg.n_embd];
                match &layer.ffn_proj {
                    FfnProj::Separate {
                        w_gate,
                        w_up,
                        w_down,
                    } => {
                        run_matmat_pair_hybrid(
                            gguf,
                            *w_gate,
                            *w_up,
                            vk_opt,
                            vkl.and_then(|v| v.ffn_gate),
                            vkl.and_then(|v| v.ffn_up),
                            b,
                            xb_slice,
                            &mut hb_b[..b * cfg.n_ff],
                            &mut hb2_b[..b * cfg.n_ff],
                            &mut vk_cpu_scratch,
                            &mut vk_cpu_scratch2,
                        );
                        for t in 0..b {
                            apply_gated_act(
                                &mut hb_b[t * cfg.n_ff..(t + 1) * cfg.n_ff],
                                &hb2_b[t * cfg.n_ff..(t + 1) * cfg.n_ff],
                                cfg.ffn_act,
                            );
                        }
                        run_matmat_hybrid(gguf, *w_down, vk_opt, vkl.and_then(|v| v.ffn_down), b, &hb_b[..b * cfg.n_ff], &mut xb_b[..b * cfg.n_embd], &mut vk_cpu_scratch);
                    }
                    FfnProj::FusedGateUp { w_gate_up, w_down } => {
                        gate_up_b.resize(b * cfg.n_ff * 2, 0.0);
                        matmat(w_gate_up.ggml_type, slice_matrix(gguf, *w_gate_up), w_gate_up.nrows, w_gate_up.ncols, b, xb_slice, &mut gate_up_b[..b * cfg.n_ff * 2]);
                        for t in 0..b {
                            let row = &gate_up_b[t * cfg.n_ff * 2..(t + 1) * cfg.n_ff * 2];
                            let (gate, up) = row.split_at(cfg.n_ff);
                            let dst = &mut hb_b[t * cfg.n_ff..(t + 1) * cfg.n_ff];
                            dst.copy_from_slice(gate);
                            apply_gated_act(dst, up, cfg.ffn_act);
                        }
                        matmat(w_down.ggml_type, slice_matrix(gguf, *w_down), w_down.nrows, w_down.ncols, b, &hb_b[..b * cfg.n_ff], &mut xb_b[..b * cfg.n_embd]);
                    }
                }

                for t in 0..b {
                    let xb_t = &mut xb_b[t * cfg.n_embd..(t + 1) * cfg.n_embd];
                    if let Some(pfn) = &layer.post_ffn_norm {
                        rms_norm_inplace(xb_t, pfn, cfg.post_norm_eps);
                    }
                    let x_t = &mut x_b[t * cfg.n_embd..(t + 1) * cfg.n_embd];
                    for i in 0..cfg.n_embd {
                        x_t[i] += xb_t[i];
                    }
                }
            }

            kv.len = (chunk_start_pos + b).max(kv.len);

            if compute_all_logits {
                for t in 0..b {
                    rms_norm(
                        &mut xb_b[t * cfg.n_embd..(t + 1) * cfg.n_embd],
                        &x_b[t * cfg.n_embd..(t + 1) * cfg.n_embd],
                        &self.output_norm,
                        cfg.rms_norm_eps,
                    );
                }
                if let Some(ref mut lo) = all_logits_out {
                    let out_slice =
                        &mut lo[offset * cfg.vocab_size..(offset + b) * cfg.vocab_size];
                    run_matmat_hybrid(
                        gguf,
                        self.output_weight,
                        vk_opt,
                        self.vk_output,
                        b,
                        &xb_b[..b * cfg.n_embd],
                        out_slice,
                        &mut vk_cpu_scratch,
                    );
                    for t in 0..b {
                        self.apply_logit_transforms(
                            &mut out_slice[t * cfg.vocab_size..(t + 1) * cfg.vocab_size],
                        );
                    }
                    if is_last_chunk && compute_last_logits {
                        s.logits.copy_from_slice(
                            &out_slice[(b - 1) * cfg.vocab_size..b * cfg.vocab_size],
                        );
                    }
                }
            } else if is_last_chunk && compute_last_logits {
                let last_x = &x_b[(b - 1) * cfg.n_embd..b * cfg.n_embd];
                rms_norm(&mut s.xb, last_x, &self.output_norm, cfg.rms_norm_eps);
                run_matvec(gguf, self.output_weight, &s.xb, &mut s.logits, &mut s.act_cache);
                self.apply_logit_transforms(&mut s.logits);
            }

            offset += b;
        }

        if let Some(vk) = &self.vk {
            vk.release_shadow_pages();
        }

        Ok(())
    }

    /// Execute one transformer forward step for `token_id` at `pos`, updating `kv_cache`.
    /// Set `compute_logits = false` during prompt prefill tokens (all tokens before the last)
    /// to skip the expensive `vocab_size × n_embd` lm_head projection!
    pub fn forward_token(
        &self,
        gguf: &GgufFile,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        s: &mut Scratchpad,
        compute_logits: bool,
    ) -> Result<()> {
        let cfg = &self.config;
        if pos >= cfg.max_ctx {
            return Err(PocketError::ContextExceeded {
                pos,
                max_ctx: cfg.max_ctx,
            });
        }

        // 1. Token embedding lookup (dequantize single row directly from mmap)
        let tid = (token_id as usize).min(cfg.vocab_size - 1);
        let emb_row_bytes =
            (self.token_embd.ncols / self.token_embd.ggml_type.block_size()) * self.token_embd.ggml_type.type_size();
        let emb_bytes = slice_matrix(gguf, self.token_embd);
        let row_slice = &emb_bytes[tid * emb_row_bytes..(tid + 1) * emb_row_bytes];
        dequantize_row(self.token_embd.ggml_type, row_slice, &mut s.x);

        if cfg.embd_rms_norm {
            rms_norm_unit_inplace(&mut s.x, cfg.rms_norm_eps);
        }
        if cfg.embd_scale != 1.0 {
            for v in &mut s.x {
                *v *= cfg.embd_scale;
            }
        }

        let half_rope = cfg.rope_dim / 2;
        let cos_row_global = &self.rope_cos[pos * half_rope..(pos + 1) * half_rope];
        let sin_row_global = &self.rope_sin[pos * half_rope..(pos + 1) * half_rope];
        let cos_row_swa = self
            .rope_cos_swa
            .as_ref()
            .map(|c| &c[pos * half_rope..(pos + 1) * half_rope]);
        let sin_row_swa = self
            .rope_sin_swa
            .as_ref()
            .map(|s| &s[pos * half_rope..(pos + 1) * half_rope]);
        let heads_per_kv = cfg.n_head / cfg.n_head_kv;
        let inv_sqrt_d = cfg.attn_scale;

        static PROF_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROF_ENABLED.get_or_init(|| std::env::var_os("POCKET_PROFILE").is_some()) && compute_logits;
        let t_tok0 = if prof { Some(std::time::Instant::now()) } else { None };
        let (mut ns_qkv, mut ns_wo, mut ns_ffn_gu, mut ns_ffn_dn, mut ns_lm, mut ns_gpu_wait) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);

        // 2. Transformer layers
        for (l, layer) in self.layers.iter().enumerate() {
            // 2a. Pre-attention RMSNorm
            rms_norm(&mut s.xb, &s.x, &layer.attn_norm, cfg.rms_norm_eps);

            // 2b. Q, K, V (+ optional Muse-Glimmer attn_gate) — hybrid GPU+CPU overlap when available
            let t0 = if prof { Some(std::time::Instant::now()) } else { None };
            let q_dim = cfg.q_dim();
            let mut gate_already_computed = false;
            let vl = self.vk_layers.get(l);
            match &layer.attn_proj {
                AttnProj::Separate {
                    wq,
                    wk,
                    wv,
                    bq,
                    bk,
                    bv,
                } => {
                    let vk_wq = vl.and_then(|v| v.wq);
                    let vk_ag = vl.and_then(|v| v.attn_gate);
                    if let (Some(vk), Some(mq)) = (self.vk.as_ref(), vk_wq) {
                        vk.submit_pair_same_x(&mq, vk_ag.as_ref(), &s.xb);
                        let gq = mq.nrows;
                        let rb_q = (wq.ncols / wq.ggml_type.block_size()) * wq.ggml_type.type_size();
                        let wq_tail = &slice_matrix(gguf, *wq)[gq * rb_q..];
                        let opt_gate = layer.attn_gate.map(|ag| {
                            gate_already_computed = true;
                            let gag = vk_ag.map(|m| m.nrows).unwrap_or(0);
                            let rb_ag = (ag.ncols / ag.ggml_type.block_size()) * ag.ggml_type.type_size();
                            (ag.ggml_type, &slice_matrix(gguf, ag)[gag * rb_ag..], &mut s.attn_gate_buf[gag..q_dim])
                        });
                        matvec_qkv_opt_gate(
                            wq.ggml_type,
                            wq_tail,
                            wq.nrows - gq,
                            wk.ggml_type,
                            slice_matrix(gguf, *wk),
                            wk.nrows,
                            wv.ggml_type,
                            slice_matrix(gguf, *wv),
                            wv.nrows,
                            opt_gate,
                            wq.ncols,
                            &s.xb,
                            &mut s.q[gq..],
                            &mut s.k,
                            &mut s.v,
                            &mut s.act_cache,
                        );
                        let ag_dst = vk_ag.map(|m| &mut s.attn_gate_buf[..m.nrows]);
                        ns_gpu_wait += vk.wait_and_copy_pair(&mut s.q[..gq], ag_dst);
                    } else {
                        let opt_gate = layer.attn_gate.map(|ag| {
                            gate_already_computed = true;
                            (ag.ggml_type, slice_matrix(gguf, ag), &mut s.attn_gate_buf[..q_dim])
                        });
                        matvec_qkv_opt_gate(
                            wq.ggml_type,
                            slice_matrix(gguf, *wq),
                            wq.nrows,
                            wk.ggml_type,
                            slice_matrix(gguf, *wk),
                            wk.nrows,
                            wv.ggml_type,
                            slice_matrix(gguf, *wv),
                            wv.nrows,
                            opt_gate,
                            wq.ncols,
                            &s.xb,
                            &mut s.q,
                            &mut s.k,
                            &mut s.v,
                            &mut s.act_cache,
                        );
                    }
                    if let Some(b) = bq {
                        add_bias(&mut s.q, b);
                    }
                    if let Some(b) = bk {
                        add_bias(&mut s.k, b);
                    }
                    if let Some(b) = bv {
                        add_bias(&mut s.v, b);
                    }
                }
                AttnProj::FusedQkv { wqkv, bqkv } => {
                    run_matvec(gguf, *wqkv, &s.xb, &mut s.qkv_tmp, &mut s.act_cache);
                    if let Some(b) = bqkv {
                        add_bias(&mut s.qkv_tmp, b);
                    }
                    let qd = cfg.q_dim();
                    let kvd = cfg.kv_dim();
                    s.q.copy_from_slice(&s.qkv_tmp[..qd]);
                    s.k.copy_from_slice(&s.qkv_tmp[qd..qd + kvd]);
                    s.v.copy_from_slice(&s.qkv_tmp[qd + kvd..qd + 2 * kvd]);
                }
            }
            if let Some(t) = t0 {
                ns_qkv += t.elapsed().as_nanos() as u64;
            }

            // 2c. Optional Qwen3 per-head Q/K RMSNorm
            if let Some(qn) = &layer.q_norm {
                for h in 0..cfg.n_head {
                    let head = &mut s.q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                    rms_norm_inplace(head, qn, cfg.rms_norm_eps);
                }
            }
            if let Some(kn) = &layer.k_norm {
                for h in 0..cfg.n_head_kv {
                    let head = &mut s.k[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                    rms_norm_inplace(head, kn, cfg.rms_norm_eps);
                }
            }

            // 2d. RoPE (Normal adjacent vs NeoX split-half; SWA local vs global freq base)
            let is_swa = cfg.swa_pattern.get(l).copied().unwrap_or(false);
            let (cos_row, sin_row) = if is_swa {
                match (cos_row_swa, sin_row_swa) {
                    (Some(c), Some(s)) => (c, s),
                    _ => (cos_row_global, sin_row_global),
                }
            } else {
                (cos_row_global, sin_row_global)
            };
            apply_rope(
                &mut s.q,
                cfg.n_head,
                cfg.head_dim,
                cfg.rope_dim,
                cfg.rope_style,
                cos_row,
                sin_row,
            );
            apply_rope(
                &mut s.k,
                cfg.n_head_kv,
                cfg.head_dim,
                cfg.rope_dim,
                cfg.rope_style,
                cos_row,
                sin_row,
            );

            // 2e. Store K, V in F16 KV-cache
            kv.write_kv(l, pos, &s.k, &s.v);

            // 2f. Multi-Head / Grouped-Query Causal Attention (with SWA window on SWA layers)
            let seq_len = pos + 1;
            let step_start = if is_swa {
                cfg.swa_window
                    .map(|w| seq_len.saturating_sub(w))
                    .unwrap_or(0)
            } else {
                0
            };
            let q_dim = cfg.q_dim();
            let att_out = &mut s.xb2[..q_dim];
            att_out.fill(0.0);

            for h in 0..cfg.n_head {
                let kv_h = h / heads_per_kv;
                let q_head = &s.q[h * cfg.head_dim..(h + 1) * cfg.head_dim];

                let mut max_score = f32::NEG_INFINITY;
                for t in step_start..seq_len {
                    let mut score = kv.dot_k_head(l, t, kv_h, cfg.head_dim, q_head) * inv_sqrt_d;
                    if let Some(cap) = cfg.attn_logit_softcap {
                        score = (score / cap).tanh() * cap;
                    }
                    s.att_scores[t] = score;
                    if score > max_score {
                        max_score = score;
                    }
                }

                // Stable softmax
                let mut sum_exp = 0.0f32;
                for t in step_start..seq_len {
                    let e = (s.att_scores[t] - max_score).exp();
                    s.att_scores[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-12);

                let out_head = &mut att_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                for t in step_start..seq_len {
                    let weight = s.att_scores[t] * inv_sum;
                    kv.axpy_v_head(l, t, kv_h, cfg.head_dim, out_head, weight);
                }
            }

            // Optional Muse-Glimmer attention output gate: sigmoid(attn_gate @ attn_inp) * att_out
            if let Some(ag) = layer.attn_gate {
                if !gate_already_computed {
                    run_matvec(gguf, ag, &s.xb, &mut s.attn_gate_buf[..q_dim], &mut s.act_cache);
                }
                for (a, &g) in s.xb2[..q_dim].iter_mut().zip(s.attn_gate_buf[..q_dim].iter()) {
                    *a *= 1.0 / (1.0 + (-g).exp());
                }
            }

            // 2g. Output projection + optional Gemma2/Muse-Glimmer post-attn norm + residual add
            let t0 = if prof { Some(std::time::Instant::now()) } else { None };
            ns_gpu_wait += run_matvec_hybrid(
                self.vk.as_ref(),
                vl.and_then(|v| v.wo.as_ref()),
                gguf,
                layer.wo,
                &s.xb2[..q_dim],
                &mut s.xb,
                &mut s.act_cache,
            );
            if let Some(t) = t0 {
                ns_wo += t.elapsed().as_nanos() as u64;
            }
            if let Some(pan) = &layer.post_attn_norm {
                rms_norm_inplace(&mut s.xb, pan, cfg.post_norm_eps);
            }
            for i in 0..cfg.n_embd {
                s.x[i] += s.xb[i];
            }

            // 2h. Pre-FFN RMSNorm
            rms_norm(&mut s.xb, &s.x, &layer.ffn_norm, cfg.rms_norm_eps);

            // 2i. Gated FFN (hybrid GPU+CPU fused gate + up + SwiGLU/GeGLU!)
            match &layer.ffn_proj {
                FfnProj::Separate {
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    let t1 = if prof { Some(std::time::Instant::now()) } else { None };
                    let is_gelu = matches!(cfg.ffn_act, FfnActivation::GeLUTanh);
                    if let (Some(vk), Some(vg), Some(vu)) = (
                        self.vk.as_ref(),
                        vl.and_then(|v| v.ffn_gate.as_ref()),
                        vl.and_then(|v| v.ffn_up.as_ref()),
                    ) {
                        if vg.ggml_type == GgmlType::IQ2S && vu.ggml_type == GgmlType::IQ2S {
                            vk.submit_ffn_gu(vg, vu, &s.xb, is_gelu);
                            let g = vg.nrows;
                            if g < w_gate.nrows {
                                let rb_g = (w_gate.ncols / w_gate.ggml_type.block_size()) * w_gate.ggml_type.type_size();
                                let rb_u = (w_up.ncols / w_up.ggml_type.block_size()) * w_up.ggml_type.type_size();
                                matvec_ffn_gated(
                                    w_gate.ggml_type,
                                    &slice_matrix(gguf, *w_gate)[g * rb_g..],
                                    w_up.ggml_type,
                                    &slice_matrix(gguf, *w_up)[g * rb_u..],
                                    w_gate.nrows - g,
                                    w_gate.ncols,
                                    &s.xb,
                                    &mut s.hb[g..],
                                    is_gelu,
                                    &mut s.act_cache,
                                );
                            }
                            ns_gpu_wait += vk.wait_and_copy(&mut s.hb[..g]);
                        } else {
                            // Q4_K (or mixed) hybrid FFN: paired single-submit GPU gate+up + CPU remainder
                            let g = vg.nrows.min(vu.nrows);
                            vk.submit_pair_same_x(vg, Some(vu), &s.xb);
                            if g < w_gate.nrows {
                                let rb_g = (w_gate.ncols / w_gate.ggml_type.block_size()) * w_gate.ggml_type.type_size();
                                let rb_u = (w_up.ncols / w_up.ggml_type.block_size()) * w_up.ggml_type.type_size();
                                matvec_ffn_gated(
                                    w_gate.ggml_type,
                                    &slice_matrix(gguf, *w_gate)[g * rb_g..],
                                    w_up.ggml_type,
                                    &slice_matrix(gguf, *w_up)[g * rb_u..],
                                    w_gate.nrows - g,
                                    w_gate.ncols,
                                    &s.xb,
                                    &mut s.hb[g..],
                                    is_gelu,
                                    &mut s.act_cache,
                                );
                            }
                            let (g_dst, u_dst) = s.gate_up_tmp[..2 * g].split_at_mut(g);
                            ns_gpu_wait += vk.wait_and_copy_pair(g_dst, Some(u_dst));
                            apply_gated_act(g_dst, u_dst, cfg.ffn_act);
                            s.hb[..g].copy_from_slice(g_dst);
                        }
                    } else {
                        matvec_ffn_gated(
                            w_gate.ggml_type,
                            slice_matrix(gguf, *w_gate),
                            w_up.ggml_type,
                            slice_matrix(gguf, *w_up),
                            w_gate.nrows,
                            w_gate.ncols,
                            &s.xb,
                            &mut s.hb,
                            is_gelu,
                            &mut s.act_cache,
                        );
                    }
                    if let Some(t) = t1 {
                        ns_ffn_gu += t.elapsed().as_nanos() as u64;
                    }
                    let t2 = if prof { Some(std::time::Instant::now()) } else { None };
                    ns_gpu_wait += run_matvec_hybrid(
                        self.vk.as_ref(),
                        vl.and_then(|v| v.ffn_down.as_ref()),
                        gguf,
                        *w_down,
                        &s.hb,
                        &mut s.xb,
                        &mut s.act_cache,
                    );
                    if let Some(t) = t2 {
                        ns_ffn_dn += t.elapsed().as_nanos() as u64;
                    }
                }
                FfnProj::FusedGateUp { w_gate_up, w_down } => {
                    run_matvec(gguf, *w_gate_up, &s.xb, &mut s.gate_up_tmp, &mut s.act_cache);
                    let (gate, up) = s.gate_up_tmp.split_at(cfg.n_ff);
                    s.hb.copy_from_slice(gate);
                    apply_gated_act(&mut s.hb, up, cfg.ffn_act);
                    run_matvec(gguf, *w_down, &s.hb, &mut s.xb, &mut s.act_cache);
                }
            }

            if let Some(pfn) = &layer.post_ffn_norm {
                rms_norm_inplace(&mut s.xb, pfn, cfg.post_norm_eps);
            }
            for i in 0..cfg.n_embd {
                s.x[i] += s.xb[i];
            }
        }

        kv.len = (pos + 1).max(kv.len);

        // 3. Final RMSNorm + lm_head projection (skipped on non-final prefill tokens!)
        if compute_logits {
            rms_norm(&mut s.xb, &s.x, &self.output_norm, cfg.rms_norm_eps);
            let t0 = if prof { Some(std::time::Instant::now()) } else { None };
            ns_gpu_wait += run_matvec_hybrid(
                self.vk.as_ref(),
                self.vk_output.as_ref(),
                gguf,
                self.output_weight,
                &s.xb,
                &mut s.logits,
                &mut s.act_cache,
            );
            if let Some(t) = t0 {
                ns_lm += t.elapsed().as_nanos() as u64;
            }
            let scale = cfg.logit_scale;
            let cap_opt = cfg.final_logit_softcap;
            if scale != 1.0 || cap_opt.is_some() {
                let n = s.logits.len();
                let ptr = s.logits.as_mut_ptr() as usize;
                pool::parallel_for_range(n, 4096, 1, |start, end| {
                    let chunk = unsafe {
                        std::slice::from_raw_parts_mut((ptr as *mut f32).add(start), end - start)
                    };
                    if let Some(cap) = cap_opt {
                        let inv_cap = scale / cap;
                        for l in chunk {
                            *l = (*l * inv_cap).tanh() * cap;
                        }
                    } else {
                        for l in chunk {
                            *l *= scale;
                        }
                    }
                });
            }
        }
        if let Some(t0) = t_tok0 {
            let tot = t0.elapsed().as_secs_f64() * 1000.0;
            let m = |ns: u64| ns as f64 / 1e6;
            let sum_mat = m(ns_qkv + ns_wo + ns_ffn_gu + ns_ffn_dn + ns_lm);
            eprintln!(
                "[PROF pos={pos}] tot={tot:.1}ms | qkv={:.1}ms wo={:.1}ms ffn_gu={:.1}ms ffn_dn={:.1}ms lm={:.1}ms other={:.1}ms | gpu_wait={:.1}ms",
                m(ns_qkv), m(ns_wo), m(ns_ffn_gu), m(ns_ffn_dn), m(ns_lm), tot - sum_mat, m(ns_gpu_wait)
            );
        }

        Ok(())
    }
}

#[inline]
pub(crate) fn slice_matrix<'a>(gguf: &'a GgufFile, m: MatrixRef) -> &'a [u8] {
    gguf.raw_slice(m.offset, m.byte_len)
}

#[inline]
fn run_matvec_hybrid(
    vk: Option<&VulkanHybrid>,
    vk_slice: Option<&VkMatrixSlice>,
    gguf: &GgufFile,
    m: MatrixRef,
    x: &[f32],
    out: &mut [f32],
    act_cache: &mut ActivationCache,
) -> u64 {
    if let (Some(vk), Some(ms)) = (vk, vk_slice) {
        vk.submit_matvec(ms, x);
        let g = ms.nrows;
        if g < m.nrows {
            let row_bytes = (m.ncols / m.ggml_type.block_size()) * m.ggml_type.type_size();
            matvec(
                m.ggml_type,
                &slice_matrix(gguf, m)[g * row_bytes..],
                m.nrows - g,
                m.ncols,
                x,
                &mut out[g..],
                act_cache,
            );
        }
        vk.wait_and_copy(&mut out[..g])
    } else {
        run_matvec(gguf, m, x, out, act_cache);
        0
    }
}

fn vk_gpu_rows(m: MatrixRef, frac: f32) -> usize {
    if !matches!(m.ggml_type, GgmlType::IQ2S | GgmlType::Q4K) || m.ncols % 256 != 0 {
        return 0;
    }
    let target = ((m.nrows as f32) * frac).round() as usize;
    ((target / 128) * 128).min((m.nrows / 128) * 128)
}

fn init_vulkan_hybrid(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    layers: &[LayerWeights],
    output_weight: MatrixRef,
) -> (Option<VulkanHybrid>, Vec<VkLayerWeights>, Option<VkMatrixSlice>) {
    // Default mode: single-submit GPU hybrid on lm_head (`output.weight`, 58% GPU + 42% CPU -> 41.3 GB/s!),
    // avoiding per-layer PowerVR submit/TDP overhead while keeping load time < 600ms.
    // Set POCKET_VK_SPLIT=0.0 to disable Vulkan, or e.g. POCKET_VK_SPLIT=0.50 for full-layer hybrid.
    let explicit_split = std::env::var("POCKET_VK_SPLIT")
        .ok()
        .and_then(|s| s.parse::<f32>().ok());
    let vk_prefill_opt_in = std::env::var("POCKET_VK_PREFILL").ok().as_deref() == Some("1");
    let frac_layers = explicit_split
        .unwrap_or(if vk_prefill_opt_in { 0.50 } else { 0.0 })
        .clamp(0.0, 1.0);
    let frac_lm = explicit_split
        .map(|v| (v * 1.15).clamp(0.0, 0.70))
        .unwrap_or(if vk_prefill_opt_in { 0.55 } else { 0.0 });
    if (frac_layers <= 0.0 && frac_lm <= 0.0) || cfg.n_embd < 1024 {
        return (None, Vec::new(), None);
    }
    let frac_q4 = (frac_layers * 1.15).clamp(0.0, 0.70);
    let max_x = cfg.n_ff.max(cfg.n_embd).max(cfg.q_dim());
    let max_out = cfg.vocab_size.max(cfg.n_ff).max(cfg.q_dim() * 2);
    let mut vk = match VulkanHybrid::try_new(max_x, max_out, gguf.raw_fd(), gguf.mmap_base()) {
        Some(v) => v,
        None => return (None, Vec::new(), None),
    };

    let mut vk_layers = Vec::with_capacity(layers.len());
    if frac_layers > 0.0 {
        for layer in layers {
            let mut items: Vec<(GgmlType, &[u8], usize, usize)> = Vec::with_capacity(8);
            let mut tags: Vec<u8> = Vec::with_capacity(8);

            if let AttnProj::Separate { wq, wk, wv, .. } = layer.attn_proj {
                let f = if wq.ggml_type == GgmlType::Q4K { frac_q4 } else { frac_layers };
                let gr = vk_gpu_rows(wq, f);
                if gr > 0 {
                    items.push((wq.ggml_type, slice_matrix(gguf, wq), gr, wq.ncols / 256));
                    tags.push(0);
                }
                let fk = if wk.ggml_type == GgmlType::Q4K { frac_q4 } else { frac_layers };
                let grk = vk_gpu_rows(wk, fk);
                if grk > 0 {
                    items.push((wk.ggml_type, slice_matrix(gguf, wk), grk, wk.ncols / 256));
                    tags.push(6);
                }
                let fv = if wv.ggml_type == GgmlType::Q4K { frac_q4 } else { frac_layers };
                let grv = vk_gpu_rows(wv, fv);
                if grv > 0 {
                    items.push((wv.ggml_type, slice_matrix(gguf, wv), grv, wv.ncols / 256));
                    tags.push(7);
                }
            }
            if let Some(ag) = layer.attn_gate {
                let f = if ag.ggml_type == GgmlType::Q4K { frac_q4 } else { frac_layers };
                let gr = vk_gpu_rows(ag, f);
                if gr > 0 {
                    items.push((ag.ggml_type, slice_matrix(gguf, ag), gr, ag.ncols / 256));
                    tags.push(1);
                }
            }
            {
                let f = if layer.wo.ggml_type == GgmlType::Q4K { frac_q4 } else { frac_layers };
                let gr = vk_gpu_rows(layer.wo, f);
                if gr > 0 {
                    items.push((layer.wo.ggml_type, slice_matrix(gguf, layer.wo), gr, layer.wo.ncols / 256));
                    tags.push(2);
                }
            }
            if let FfnProj::Separate { w_gate, w_up, w_down } = layer.ffn_proj {
                if matches!(w_gate.ggml_type, GgmlType::IQ2S | GgmlType::Q4K)
                    && w_gate.ggml_type == w_up.ggml_type
                {
                    let f = if w_gate.ggml_type == GgmlType::Q4K { frac_q4 } else { frac_layers };
                    let gr = vk_gpu_rows(w_gate, f);
                    if gr > 0 {
                        items.push((w_gate.ggml_type, slice_matrix(gguf, w_gate), gr, w_gate.ncols / 256));
                        tags.push(3);
                        items.push((w_up.ggml_type, slice_matrix(gguf, w_up), gr, w_up.ncols / 256));
                        tags.push(4);
                    }
                }
                let f = if w_down.ggml_type == GgmlType::Q4K { frac_q4 } else { frac_layers };
                let gr = vk_gpu_rows(w_down, f);
                if gr > 0 {
                    items.push((w_down.ggml_type, slice_matrix(gguf, w_down), gr, w_down.ncols / 256));
                    tags.push(5);
                }
            }

            let mut vl = VkLayerWeights::default();
            if !items.is_empty() {
                if let Some(slices) = vk.upload_slab(&items) {
                    for (tag, sl) in tags.into_iter().zip(slices.into_iter()) {
                        match tag {
                            0 => vl.wq = Some(sl),
                            1 => vl.attn_gate = Some(sl),
                            2 => vl.wo = Some(sl),
                            3 => vl.ffn_gate = Some(sl),
                            4 => vl.ffn_up = Some(sl),
                            5 => vl.ffn_down = Some(sl),
                            6 => vl.wk = Some(sl),
                            7 => vl.wv = Some(sl),
                            _ => {}
                        }
                    }
                } else {
                    vk_layers.push(vl);
                    while vk_layers.len() < layers.len() {
                        vk_layers.push(VkLayerWeights::default());
                    }
                    return (Some(vk), vk_layers, None);
                }
            }
            vk_layers.push(vl);
        }
    }

    let mut vk_output = None;
    let gr_lm = vk_gpu_rows(output_weight, frac_lm);
    if gr_lm > 0 {
        if let Some(slices) = vk.upload_slab(&[(
            output_weight.ggml_type,
            slice_matrix(gguf, output_weight),
            gr_lm,
            output_weight.ncols / 256,
        )]) {
            vk_output = slices.into_iter().next();
        }
    }

    if vk.total_gpu_bytes == 0 {
        (None, Vec::new(), None)
    } else {
        if std::env::var_os("POCKET_PROFILE").is_some() {
            eprintln!(
                "[VulkanHybrid] PowerVR/GPU active: {:.1} MB SoA repacked (layers={:.0}%, lm_head={:.0}%)",
                vk.total_gpu_bytes as f64 / (1024.0 * 1024.0),
                frac_layers * 100.0,
                frac_lm * 100.0
            );
        }
        (Some(vk), vk_layers, vk_output)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn run_matmat_hybrid(
    gguf: &GgufFile,
    m: MatrixRef,
    vk: Option<&VulkanHybrid>,
    vk_slice: Option<VkMatrixSlice>,
    batch: usize,
    xs: &[f32],
    outs: &mut [f32],
    cpu_scratch: &mut Vec<f32>,
) {
    let w_bytes = slice_matrix(gguf, m);
    if let (Some(vk), Some(ms)) = (vk, vk_slice) {
        if ms.nrows > 0 && ms.nrows <= m.nrows && vk.submit_matmat(&ms, m.ncols, batch, xs) {
            let cpu_rows = m.nrows - ms.nrows;
            if cpu_rows > 0 {
                let row_bytes = (m.ncols / m.ggml_type.block_size()) * m.ggml_type.type_size();
                let need = batch * cpu_rows;
                if cpu_scratch.len() < need {
                    cpu_scratch.resize(need, 0.0);
                }
                matmat(
                    m.ggml_type,
                    &w_bytes[ms.nrows * row_bytes..],
                    cpu_rows,
                    m.ncols,
                    batch,
                    xs,
                    &mut cpu_scratch[..need],
                );
            }
            let _wait_ns = vk.wait_and_copy_matmat(ms.nrows, m.nrows, batch, outs);
            if cpu_rows > 0 {
                for t in 0..batch {
                    outs[t * m.nrows + ms.nrows..(t + 1) * m.nrows]
                        .copy_from_slice(&cpu_scratch[t * cpu_rows..(t + 1) * cpu_rows]);
                }
            }
            return;
        }
    }
    matmat(m.ggml_type, w_bytes, m.nrows, m.ncols, batch, xs, outs);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn run_matmat_pair_hybrid(
    gguf: &GgufFile,
    m1: MatrixRef,
    m2: MatrixRef,
    vk: Option<&VulkanHybrid>,
    vk1: Option<VkMatrixSlice>,
    vk2: Option<VkMatrixSlice>,
    batch: usize,
    xs: &[f32],
    outs1: &mut [f32],
    outs2: &mut [f32],
    cpu_scratch1: &mut Vec<f32>,
    cpu_scratch2: &mut Vec<f32>,
) {
    if let (Some(vk), Some(s1), Some(s2)) = (vk, vk1, vk2) {
        if s1.nrows > 0
            && s1.nrows <= m1.nrows
            && s2.nrows > 0
            && s2.nrows <= m2.nrows
            && m1.ncols == m2.ncols
            && vk.submit_matmat_pair(&s1, &s2, m1.ncols, batch, xs)
        {
            let w1 = slice_matrix(gguf, m1);
            let w2 = slice_matrix(gguf, m2);
            let cpu_rows1 = m1.nrows - s1.nrows;
            let cpu_rows2 = m2.nrows - s2.nrows;
            if cpu_rows1 > 0 {
                let rb1 = (m1.ncols / m1.ggml_type.block_size()) * m1.ggml_type.type_size();
                let need1 = batch * cpu_rows1;
                if cpu_scratch1.len() < need1 {
                    cpu_scratch1.resize(need1, 0.0);
                }
                matmat(
                    m1.ggml_type,
                    &w1[s1.nrows * rb1..],
                    cpu_rows1,
                    m1.ncols,
                    batch,
                    xs,
                    &mut cpu_scratch1[..need1],
                );
            }
            if cpu_rows2 > 0 {
                let rb2 = (m2.ncols / m2.ggml_type.block_size()) * m2.ggml_type.type_size();
                let need2 = batch * cpu_rows2;
                if cpu_scratch2.len() < need2 {
                    cpu_scratch2.resize(need2, 0.0);
                }
                matmat(
                    m2.ggml_type,
                    &w2[s2.nrows * rb2..],
                    cpu_rows2,
                    m2.ncols,
                    batch,
                    xs,
                    &mut cpu_scratch2[..need2],
                );
            }
            let _wait_ns = vk.wait_and_copy_matmat_pair(
                s1.nrows, m1.nrows, outs1, s2.nrows, m2.nrows, outs2, batch,
            );
            if cpu_rows1 > 0 {
                for t in 0..batch {
                    outs1[t * m1.nrows + s1.nrows..(t + 1) * m1.nrows]
                        .copy_from_slice(&cpu_scratch1[t * cpu_rows1..(t + 1) * cpu_rows1]);
                }
            }
            if cpu_rows2 > 0 {
                for t in 0..batch {
                    outs2[t * m2.nrows + s2.nrows..(t + 1) * m2.nrows]
                        .copy_from_slice(&cpu_scratch2[t * cpu_rows2..(t + 1) * cpu_rows2]);
                }
            }
            return;
        }
    }
    run_matmat_hybrid(gguf, m1, vk, vk1, batch, xs, outs1, cpu_scratch1);
    run_matmat_hybrid(gguf, m2, vk, vk2, batch, xs, outs2, cpu_scratch2);
}

fn build_rope_tables(max_ctx: usize, rope_dim: usize, freq_base: f32, freq_scale: f32) -> (Vec<f32>, Vec<f32>) {
    let half_rope = rope_dim / 2;
    let mut cos_tbl = vec![0.0f32; max_ctx * half_rope];
    let mut sin_tbl = vec![0.0f32; max_ctx * half_rope];
    for pos in 0..max_ctx {
        let p = (pos as f32) * freq_scale;
        for i in 0..half_rope {
            let freq = 1.0f32 / freq_base.powf((2 * i) as f32 / rope_dim as f32);
            let theta = p * freq;
            cos_tbl[pos * half_rope + i] = theta.cos();
            sin_tbl[pos * half_rope + i] = theta.sin();
        }
    }
    (cos_tbl, sin_tbl)
}

#[inline]
fn run_matvec(
    gguf: &GgufFile,
    m: MatrixRef,
    x: &[f32],
    out: &mut [f32],
    act_cache: &mut ActivationCache,
) {
    let bytes = slice_matrix(gguf, m);
    matvec(m.ggml_type, bytes, m.nrows, m.ncols, x, out, act_cache);
}

#[inline]
fn add_bias(dst: &mut [f32], bias: &[f32]) {
    for (d, &b) in dst.iter_mut().zip(bias.iter()) {
        *d += b;
    }
}

#[inline]
pub(crate) fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ss = dot_f32(x, x);
    let inv_rms = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv_rms * w[i];
    }
}

#[inline]
fn rms_norm_unit_inplace(x: &mut [f32], eps: f32) {
    let ss = dot_f32(x, x);
    let inv_rms = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv_rms;
    }
}

#[inline]
pub(crate) fn apply_rope(
    vec: &mut [f32],
    n_head: usize,
    head_dim: usize,
    rope_dim: usize,
    style: RopeStyle,
    cos: &[f32],
    sin: &[f32],
) {
    let half = rope_dim / 2;
    for h in 0..n_head {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        match style {
            RopeStyle::Normal => {
                for i in 0..half {
                    let v0 = head[2 * i];
                    let v1 = head[2 * i + 1];
                    let c = cos[i];
                    let s = sin[i];
                    head[2 * i] = v0 * c - v1 * s;
                    head[2 * i + 1] = v0 * s + v1 * c;
                }
            }
            RopeStyle::NeoX => {
                for i in 0..half {
                    let v0 = head[i];
                    let v1 = head[i + half];
                    let c = cos[i];
                    let s = sin[i];
                    head[i] = v0 * c - v1 * s;
                    head[i + half] = v0 * s + v1 * c;
                }
            }
        }
    }
}

#[inline]
pub(crate) fn apply_gated_act(gate: &mut [f32], up: &[f32], act: FfnActivation) {
    match act {
        FfnActivation::SiLU => {
            for (g, &u) in gate.iter_mut().zip(up.iter()) {
                let v = *g;
                let silu = v / (1.0 + (-v).exp());
                *g = silu * u;
            }
        }
        FfnActivation::GeLUTanh => {
            // Exact tanh approximation used by Gemma: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            const SQRT_2_OVER_PI: f32 = 0.797_884_6;
            for (g, &u) in gate.iter_mut().zip(up.iter()) {
                let v = *g;
                let gelu = 0.5 * v * (1.0 + (SQRT_2_OVER_PI * (v + 0.044715 * v * v * v)).tanh());
                *g = gelu * u;
            }
        }
    }
}

fn require_matrix(gguf: &GgufFile, name: &str) -> Result<MatrixRef> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| PocketError::MissingTensor(name.to_owned()))?;
    Ok(MatrixRef::from_info(info))
}

fn load_vec_f32(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let (info, data) = gguf.require_tensor(name)?;
    let n = info.n_elements();
    let mut out = vec![0.0f32; n];
    dequantize_row(info.ggml_type, data, &mut out);
    Ok(out)
}

fn load_opt_vec_f32(gguf: &GgufFile, name: &str) -> Option<Vec<f32>> {
    let info = gguf.tensor_info(name)?;
    let data = gguf.tensor_bytes(info);
    let mut out = vec![0.0f32; info.n_elements()];
    dequantize_row(info.ggml_type, data, &mut out);
    Some(out)
}
