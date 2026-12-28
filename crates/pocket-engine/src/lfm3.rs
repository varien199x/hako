//! Pure-Rust Liquid AI **LFM3** Hybrid Short-Conv + SWA + Full-Attention Engine (zero `llama.cpp`!).
//!
//! Verified against `LiquidAI/LFM3-1.7B-GGUF` (`LFM3-1.7B-QAD-Q4_0.gguf`),
//! `LiquidAI/LFM3-1.7B` (`modeling_lfm3.py`), and `Liquid4All/lfm3-metal`:
//! - Hybrid 24-layer backbone (`general.architecture = "lfm3"`):
//!   - 13 gated causal depthwise short-conv layers (`head_count_kv[l] == 0`, `L_cache = 7`, `in_proj -> [B|C|x]`, `B*x -> conv1d(k=7) -> C*conv -> out_proj`)
//!   - 5 sliding-window GQA attention layers (`sliding_window = 256`, `rope_theta = 10_000`, full NeoX RoPE, Q/K RMSNorm, per-head sigmoid output gate `attn_gate [n_head, n_embd]`)
//!   - 6 full-attention GQA layers (`rope_theta = 1_000_000`, zero-tail partial NeoX RoPE via `rope_freqs.weight`, Q/K RMSNorm, per-head sigmoid output gate)
//! - Sandwich RMSNorm (`post_attention_norm` and `post_ffw_norm`) on every layer
//! - SwiGLU MLP (`ffn_gate`, `ffn_up`, `ffn_down`)
//! - Tied token embeddings (`token_embd.weight` reused as `lm_head` when `output.weight` is absent)
//! - Compact attention-only KV cache (`n_attn_layers = 11` instead of 24 -> 54% KV RAM savings)
//! - Zero-allocation `B=1` steady-state decode + fast batched prefill (`simd::matmat`)
//! - Exact serializable prefix snapshots (`Lfm3PrefixSnapshot`: attention KV + short-conv recurrent history)
//! - Multi-layer hidden-state tapping + per-step conv rewind (`forward_batch_with_taps`, `restore_conv_step`)
//!   for lossless `LiquidAI/LFM3-1.7B-DFlash2-GGUF` speculative decoding.

use std::io::{Read, Write};

use serde::Serialize;

use crate::error::{PocketError, Result};
use crate::gguf::{GgmlType, GgufFile};
use crate::model::{
    apply_gated_act, apply_rope, rms_norm_inplace, slice_matrix, FfnActivation, KvCache,
    KvPrefixSnapshot, MatrixRef, RopeStyle,
};
use crate::quant::{dequantize_row, quantize_row_q8_0, quantize_row_q8_k, BlockQ8K, BlockQ8_0};
use crate::simd::{
    matmat, matvec, matvec_ffn_gated, matvec_qkv_opt_gate, moe_inkling2_down_weighted_sum,
    moe_swiglu_gate_up, rms_norm, ActivationCache,
};

const LFM3_SNAPSHOT_MAGIC: &[u8; 8] = b"LFM3SNAP";
const LFM3_SNAPSHOT_VERSION: u32 = 1;
const MAX_SNAPSHOT_CONV_FLOATS: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Lfm3LayerKind {
    ShortConv,
    SlidingAttention,
    FullAttention,
}

#[derive(Debug, Clone, Serialize)]
pub struct Lfm3Config {
    pub n_layer: usize,
    pub n_attn_layers: usize,
    pub n_conv_layers: usize,
    pub layer_kinds: Vec<Lfm3LayerKind>,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: f32,
    pub rms_norm_eps: f32,
    pub swa_window: usize,
    pub conv_l_cache: usize,
    pub vocab_size: usize,
    pub max_ctx: usize,
    pub tied_embeddings: bool,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_layer_dense_lead: usize,
    /// `2` = sigmoid (LFM2-MoE default), `1` = softmax.
    pub expert_gating_func: usize,
}

impl Lfm3Config {
    #[inline]
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    #[inline]
    pub fn conv_hist_len(&self) -> usize {
        self.conv_l_cache.saturating_sub(1)
    }

    /// Total number of `f32` elements stored in `Lfm3State::conv_hist`.
    #[inline]
    pub fn conv_hist_elems(&self) -> usize {
        self.n_conv_layers
            .saturating_mul(self.n_embd)
            .saturating_mul(self.conv_hist_len())
    }
}

enum Lfm3OpWeights {
    ShortConv {
        conv_idx: usize,
        in_proj: MatrixRef,  // `[3 * n_embd, n_embd]` -> `[B | C | x]`
        conv_w: Vec<f32>,    // `[n_embd * conv_l_cache]` channel-major `[c * L + j]`
        conv_bias: Option<Vec<f32>>,
        out_proj: MatrixRef, // `[n_embd, n_embd]`
    },
    Attention {
        kv_idx: usize,
        is_swa: bool,
        wq: MatrixRef,                 // `[q_dim, n_embd]`
        wk: MatrixRef,                 // `[kv_dim, n_embd]`
        wv: MatrixRef,                 // `[kv_dim, n_embd]`
        attn_gate: Option<MatrixRef>,  // `[n_head, n_embd]` per-head sigmoid output gate
        q_norm: Option<Vec<f32>>,      // `[head_dim]`
        k_norm: Option<Vec<f32>>,      // `[head_dim]`
        wo: MatrixRef,                 // `[n_embd, q_dim]`
    },
}

#[derive(Clone, Copy)]
struct LfmExpertBank {
    offset: usize,
    ggml_type: GgmlType,
    row_bytes: usize,
    expert_bytes: usize,
    total_bytes: usize,
}

impl LfmExpertBank {
    #[inline]
    fn slice_all<'a>(&self, gguf: &'a GgufFile) -> &'a [u8] {
        &gguf.raw_bytes()[self.offset..self.offset + self.total_bytes]
    }

    #[inline]
    fn slice_expert<'a>(&self, gguf: &'a GgufFile, e: usize) -> &'a [u8] {
        let off = self.offset + e * self.expert_bytes;
        &gguf.raw_bytes()[off..off + self.expert_bytes]
    }
}

enum LfmFfnWeights {
    Dense {
        w_gate: MatrixRef,
        w_up: MatrixRef,
        w_down: MatrixRef,
    },
    Moe {
        router: MatrixRef,          // `[n_expert, n_embd]`
        exp_probs_b: Option<Vec<f32>>, // `[n_expert]` routing bias (selection only)
        gate_exps: LfmExpertBank,   // `[n_ff_exp, n_embd, n_expert]`
        up_exps: LfmExpertBank,     // `[n_ff_exp, n_embd, n_expert]`
        down_exps: LfmExpertBank,   // `[n_embd, n_ff_exp, n_expert]`
    },
}

struct Lfm3Layer {
    op_norm: Vec<f32>,
    op: Lfm3OpWeights,
    post_op_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn: LfmFfnWeights,
    post_ffn_norm: Option<Vec<f32>>,
}

/// Compact serializable prefix snapshot combining LFM3's attention KV cache and
/// all gated short-convolution recurrent state buffers for instant multi-turn
/// reuse and disk persistence across restarts.
#[derive(Clone)]
pub struct Lfm3PrefixSnapshot {
    pub kv: KvPrefixSnapshot,
    pub conv_hist: Vec<f32>,
    pub n_conv_layers: usize,
    pub conv_hist_len: usize,
    pub n_embd: usize,
}

impl Lfm3PrefixSnapshot {
    pub fn prefix_len(&self) -> usize {
        self.kv.prefix_len
    }

    pub fn byte_size(&self) -> usize {
        self.kv.byte_size() + self.conv_hist.len() * std::mem::size_of::<f32>()
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> std::io::Result<()> {
        w.write_all(LFM3_SNAPSHOT_MAGIC)?;
        w.write_all(&LFM3_SNAPSHOT_VERSION.to_le_bytes())?;
        w.write_all(&(self.n_conv_layers as u32).to_le_bytes())?;
        w.write_all(&(self.conv_hist_len as u32).to_le_bytes())?;
        w.write_all(&(self.n_embd as u32).to_le_bytes())?;
        self.kv.write_to(w)?;
        w.write_all(&(self.conv_hist.len() as u64).to_le_bytes())?;
        for &v in &self.conv_hist {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> std::io::Result<Self> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != LFM3_SNAPSHOT_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bad LFM3 snapshot magic",
            ));
        }
        let mut u4 = [0u8; 4];
        r.read_exact(&mut u4)?;
        let ver = u32::from_le_bytes(u4);
        if ver != LFM3_SNAPSHOT_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported LFM3 snapshot version {ver}"),
            ));
        }
        r.read_exact(&mut u4)?;
        let n_conv_layers = u32::from_le_bytes(u4) as usize;
        r.read_exact(&mut u4)?;
        let conv_hist_len = u32::from_le_bytes(u4) as usize;
        r.read_exact(&mut u4)?;
        let n_embd = u32::from_le_bytes(u4) as usize;

        let kv = KvPrefixSnapshot::read_from(r)?;

        let mut u8b = [0u8; 8];
        r.read_exact(&mut u8b)?;
        let n_elems = u64::from_le_bytes(u8b) as usize;
        let expected = n_conv_layers
            .checked_mul(n_embd)
            .and_then(|v| v.checked_mul(conv_hist_len))
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "conv_hist size overflow")
            })?;
        if n_elems != expected || n_elems > MAX_SNAPSHOT_CONV_FLOATS {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("LFM3 conv_hist len mismatch: got {n_elems}, expected {expected}"),
            ));
        }

        let mut raw = vec![0u8; n_elems * 4];
        r.read_exact(&mut raw)?;
        let mut conv_hist = Vec::with_capacity(n_elems);
        for ch in raw.chunks_exact(4) {
            conv_hist.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }

        Ok(Self {
            kv,
            conv_hist,
            n_conv_layers,
            conv_hist_len,
            n_embd,
        })
    }
}

struct Lfm3BatchScratch {
    cap_batch: usize,
    x_b: Vec<f32>,
    xb_b: Vec<f32>,
    op_out_b: Vec<f32>,
    bcx_b: Vec<f32>,
    gated_b: Vec<f32>,
    conv_y_b: Vec<f32>,
    q_b: Vec<f32>,
    k_b: Vec<f32>,
    v_b: Vec<f32>,
    gate_b: Vec<f32>,
    att_b: Vec<f32>,
    hb_b: Vec<f32>,
    hb2_b: Vec<f32>,
    // Optional batched MoE scratch (allocated only when `n_expert > 0`)
    router_b: Vec<f32>,
    moe_buckets: Vec<Vec<(usize, f32)>>,
    exp_in_b: Vec<f32>,
    exp_gate_b: Vec<f32>,
    exp_up_b: Vec<f32>,
    exp_out_b: Vec<f32>,
}

impl Lfm3BatchScratch {
    fn new() -> Self {
        Self {
            cap_batch: 0,
            x_b: Vec::new(),
            xb_b: Vec::new(),
            op_out_b: Vec::new(),
            bcx_b: Vec::new(),
            gated_b: Vec::new(),
            conv_y_b: Vec::new(),
            q_b: Vec::new(),
            k_b: Vec::new(),
            v_b: Vec::new(),
            gate_b: Vec::new(),
            att_b: Vec::new(),
            hb_b: Vec::new(),
            hb2_b: Vec::new(),
            router_b: Vec::new(),
            moe_buckets: Vec::new(),
            exp_in_b: Vec::new(),
            exp_gate_b: Vec::new(),
            exp_up_b: Vec::new(),
            exp_out_b: Vec::new(),
        }
    }

    fn ensure(&mut self, cfg: &Lfm3Config, batch: usize) {
        if batch <= self.cap_batch {
            return;
        }
        let n_embd = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        self.cap_batch = batch;
        self.x_b.resize(batch * n_embd, 0.0);
        self.xb_b.resize(batch * n_embd, 0.0);
        self.op_out_b.resize(batch * n_embd, 0.0);
        self.bcx_b.resize(batch * 3 * n_embd, 0.0);
        self.gated_b.resize(batch * n_embd, 0.0);
        self.conv_y_b.resize(batch * n_embd, 0.0);
        self.q_b.resize(batch * q_dim, 0.0);
        self.k_b.resize(batch * kv_dim, 0.0);
        self.v_b.resize(batch * kv_dim, 0.0);
        self.gate_b.resize(batch * cfg.n_head, 0.0);
        self.att_b.resize(batch * q_dim, 0.0);
        self.hb_b.resize(batch * cfg.n_ff, 0.0);
        self.hb2_b.resize(batch * cfg.n_ff, 0.0);
        if cfg.n_expert > 0 {
            self.router_b.resize(batch * cfg.n_expert, 0.0);
            if self.moe_buckets.len() != cfg.n_expert {
                self.moe_buckets = vec![Vec::new(); cfg.n_expert];
            }
            self.exp_in_b.resize(batch * n_embd, 0.0);
            self.exp_gate_b.resize(batch * cfg.n_ff_exp, 0.0);
            self.exp_up_b.resize(batch * cfg.n_ff_exp, 0.0);
            self.exp_out_b.resize(batch * n_embd, 0.0);
        }
    }
}

/// Recurrent short-convolution state + pre-allocated zero-alloc decode scratchpad for `Lfm3Model`.
pub struct Lfm3State {
    /// Channel-major rolling conv state: `[n_conv_layers, n_embd, hist_len]`
    /// where `hist_len = conv_l_cache - 1` (`6` for LFM3-1.7B).
    /// Within each `(conv_idx, channel)`, index `0` is oldest (`t - hist_len`) and
    /// `hist_len - 1` is newest (`t - 1`).
    conv_hist: Vec<f32>,
    /// Per-step snapshots recorded during speculative batch verification so `conv_hist`
    /// can be rewound to any accepted prefix `1..=batch` with zero recompute.
    conv_hist_steps: Vec<Vec<f32>>,
    n_conv_layers: usize,
    n_embd: usize,
    hist_len: usize,
    // Reusable B=1 scratch vectors (zero heap allocations during steady-state decode)
    x: Vec<f32>,
    xb: Vec<f32>,
    op_out: Vec<f32>,
    bcx: Vec<f32>,
    conv_y: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_gate: Vec<f32>,
    att_out: Vec<f32>,
    att_scores: Vec<f32>,
    hb: Vec<f32>,
    // Reusable B=1 MoE scratch (allocated only when `n_expert > 0`, zero alloc during decode)
    router_logits: Vec<f32>,
    top_idx: Vec<usize>,
    top_w: Vec<f32>,
    expert_act_all: Vec<f32>,
    down_q8_0: Vec<Vec<BlockQ8_0>>,
    down_q8_k: Vec<Vec<BlockQ8K>>,
    act_cache: ActivationCache,
    // Reusable batched prefill / speculative verification scratchpad
    batch: Lfm3BatchScratch,
}

impl Lfm3State {
    pub fn new(cfg: &Lfm3Config) -> Self {
        let hist_len = cfg.conv_hist_len();
        let n_embd = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let k_used = cfg.n_expert_used;
        let n_ff_exp = cfg.n_ff_exp;
        let down_q8_0 = if k_used > 0 && n_ff_exp % 32 == 0 {
            vec![vec![BlockQ8_0 { d: 0.0, qs: [0; 32] }; n_ff_exp / 32]; k_used]
        } else {
            vec![Vec::new(); k_used]
        };
        let down_q8_k = if k_used > 0 && n_ff_exp % 256 == 0 {
            vec![
                vec![
                    BlockQ8K {
                        d: 0.0,
                        qs: [0; 256],
                        bsums: [0; 16],
                    };
                    n_ff_exp / 256
                ];
                k_used
            ]
        } else {
            vec![Vec::new(); k_used]
        };
        Self {
            conv_hist: vec![0.0; cfg.conv_hist_elems()],
            conv_hist_steps: Vec::new(),
            n_conv_layers: cfg.n_conv_layers,
            n_embd,
            hist_len,
            x: vec![0.0; n_embd],
            xb: vec![0.0; n_embd],
            op_out: vec![0.0; n_embd],
            bcx: vec![0.0; 3 * n_embd],
            conv_y: vec![0.0; n_embd],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_gate: vec![0.0; cfg.n_head],
            att_out: vec![0.0; q_dim],
            att_scores: vec![0.0; cfg.max_ctx + 4],
            hb: vec![0.0; cfg.n_ff],
            router_logits: vec![0.0; cfg.n_expert],
            top_idx: vec![0; k_used],
            top_w: vec![0.0; k_used],
            expert_act_all: vec![0.0; k_used.saturating_mul(n_ff_exp)],
            down_q8_0,
            down_q8_k,
            act_cache: ActivationCache::default(),
            batch: Lfm3BatchScratch::new(),
        }
    }

    /// Zero all recurrent short-convolution state buffers.
    pub fn clear(&mut self) {
        self.conv_hist.fill(0.0);
        self.conv_hist_steps.clear();
    }

    pub fn resize_context(&mut self, new_max_ctx: usize) {
        if self.att_scores.len() < new_max_ctx + 4 {
            self.att_scores.resize(new_max_ctx + 4, 0.0);
        }
        self.clear();
    }

    #[inline]
    pub fn conv_hist(&self) -> &[f32] {
        &self.conv_hist
    }

    /// Snapshot raw recurrent short-conv history for lightweight in-memory caching.
    pub fn snapshot_conv_hist(&self) -> Vec<f32> {
        self.conv_hist.clone()
    }

    /// Restore a previously snapshotted short-conv history.
    pub fn restore_conv_hist(&mut self, snap: &[f32]) -> bool {
        if snap.len() != self.conv_hist.len() {
            return false;
        }
        self.conv_hist.copy_from_slice(snap);
        true
    }

    /// Rewind recurrent short-conv states to exact state after accepting `n_acc` (`1..=batch`)
    /// tokens from the most recent `forward_batch_with_taps(..., record_conv_steps = true)`.
    pub fn restore_conv_step(&mut self, n_acc: usize) -> bool {
        if n_acc == 0 || n_acc > self.conv_hist_steps.len() {
            return false;
        }
        self.conv_hist
            .copy_from_slice(&self.conv_hist_steps[n_acc - 1]);
        true
    }

    /// Capture a complete, serializable prefix snapshot (attention KV + exact short-conv history).
    pub fn snapshot_prefix(&self, kv: &KvCache, prefix_len: usize) -> Option<Lfm3PrefixSnapshot> {
        let kv_snap = kv.snapshot_prefix(prefix_len)?;
        Some(Lfm3PrefixSnapshot {
            kv: kv_snap,
            conv_hist: self.conv_hist.clone(),
            n_conv_layers: self.n_conv_layers,
            conv_hist_len: self.hist_len,
            n_embd: self.n_embd,
        })
    }

    /// Restore both attention KV cache and short-conv recurrent history from a prefix snapshot.
    /// Leaves `kv` and `self` unchanged if validation fails.
    pub fn restore_prefix(&mut self, kv: &mut KvCache, snap: &Lfm3PrefixSnapshot) -> bool {
        if snap.n_conv_layers != self.n_conv_layers
            || snap.conv_hist_len != self.hist_len
            || snap.n_embd != self.n_embd
            || snap.conv_hist.len() != self.conv_hist.len()
        {
            return false;
        }
        if !kv.restore_prefix(&snap.kv) {
            return false;
        }
        self.conv_hist.copy_from_slice(&snap.conv_hist);
        true
    }
}

pub struct Lfm3Model {
    pub config: Lfm3Config,
    token_embd: MatrixRef,
    output_norm: Vec<f32>,
    output_weight: MatrixRef,
    rope_freqs_full: Option<Vec<f32>>,
    layers: Vec<Lfm3Layer>,
    rope_cos_full: Vec<f32>,
    rope_sin_full: Vec<f32>,
    rope_cos_swa: Vec<f32>,
    rope_sin_swa: Vec<f32>,
}

impl Lfm3Model {
    pub fn from_gguf(gguf: &GgufFile, ctx_override: Option<usize>) -> Result<Self> {
        let arch = gguf.meta_str("general.architecture").unwrap_or("unknown");
        if !matches!(arch, "lfm3" | "lfm2" | "lfm2moe") {
            return Err(PocketError::UnsupportedArch(arch.to_owned()));
        }
        let is_lfm3 = arch == "lfm3";
        let k = |suffix: &str| format!("{arch}.{suffix}");

        let n_layer = gguf
            .meta_usize(&k("block_count"))
            .ok_or_else(|| PocketError::MissingMetadata(k("block_count")))?;
        let n_embd = gguf
            .meta_usize(&k("embedding_length"))
            .ok_or_else(|| PocketError::MissingMetadata(k("embedding_length")))?;
        let n_ff = gguf
            .meta_usize(&k("feed_forward_length"))
            .ok_or_else(|| PocketError::MissingMetadata(k("feed_forward_length")))?;
        let n_head = gguf
            .meta_usize_or_first(&k("attention.head_count"))
            .ok_or_else(|| PocketError::MissingMetadata(k("attention.head_count")))?;

        if n_layer == 0 || n_embd == 0 || n_ff == 0 || n_head == 0 {
            return Err(PocketError::InvalidGguf(format!(
                "invalid zero LFM3 dimension: n_layer={n_layer}, n_embd={n_embd}, n_ff={n_ff}, n_head={n_head}"
            )));
        }

        let head_dim = gguf
            .meta_usize(&k("attention.key_length"))
            .unwrap_or(n_embd / n_head);
        let rope_dim = gguf
            .meta_usize(&k("rope.dimension_count"))
            .unwrap_or(head_dim);
        if head_dim == 0 || rope_dim == 0 || rope_dim > head_dim || rope_dim % 2 != 0 {
            return Err(PocketError::InvalidGguf(format!(
                "invalid LFM3 head_dim={head_dim} or rope_dim={rope_dim}"
            )));
        }

        let rms_norm_eps = gguf
            .meta_f32(&k("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let rope_freq_base = gguf.meta_f32(&k("rope.freq_base")).unwrap_or(1_000_000.0);
        let rope_freq_base_swa = gguf
            .meta_f32(&k("rope.freq_base_swa"))
            .unwrap_or(10_000.0);
        let swa_window_opt = gguf.meta_usize(&k("attention.sliding_window"));
        let swa_window = swa_window_opt.unwrap_or(if is_lfm3 { 256 } else { 0 });
        let conv_l_cache = gguf
            .meta_usize(&k("shortconv.l_cache"))
            .unwrap_or(if is_lfm3 { 7 } else { 3 });
        if conv_l_cache < 2 {
            return Err(PocketError::InvalidGguf(format!(
                "invalid {arch}.shortconv.l_cache={conv_l_cache} (expected >= 2)"
            )));
        }

        let n_expert = gguf.meta_usize(&k("expert_count")).unwrap_or(0);
        let n_expert_used = gguf.meta_usize(&k("expert_used_count")).unwrap_or(0);
        let n_ff_exp = gguf
            .meta_usize(&k("expert_feed_forward_length"))
            .unwrap_or(n_ff);
        let n_layer_dense_lead = gguf
            .meta_usize(&k("leading_dense_block_count"))
            .unwrap_or(if n_expert > 0 { 0 } else { n_layer });
        let expert_gating_func = gguf.meta_usize(&k("expert_gating_func")).unwrap_or(2);
        if n_expert > 0 && (n_expert_used == 0 || n_expert_used > n_expert || n_ff_exp == 0) {
            return Err(PocketError::InvalidGguf(format!(
                "invalid {arch} MoE params: n_expert={n_expert}, n_expert_used={n_expert_used}, n_ff_exp={n_ff_exp}"
            )));
        }

        // Resolve per-layer operator schedule (`ShortConv` vs `SlidingAttention` vs `FullAttention`).
        let kv_counts_arr = gguf.meta_usize_array(&k("attention.head_count_kv"));
        let swa_pattern_arr = gguf.meta_bool_array(&k("attention.sliding_window_pattern"));

        if let Some(ref arr) = kv_counts_arr {
            if arr.len() != n_layer {
                return Err(PocketError::InvalidGguf(format!(
                    "{} len {} != block_count {}",
                    k("attention.head_count_kv"),
                    arr.len(),
                    n_layer
                )));
            }
        }
        if let Some(ref arr) = swa_pattern_arr {
            if arr.len() != n_layer {
                return Err(PocketError::InvalidGguf(format!(
                    "{} len {} != block_count {}",
                    k("attention.sliding_window_pattern"),
                    arr.len(),
                    n_layer
                )));
            }
        }

        let scalar_kv = gguf.meta_usize(&k("attention.head_count_kv"));
        let mut n_head_kv: Option<usize> = None;
        let mut layer_kinds = Vec::with_capacity(n_layer);
        let mut n_attn_layers = 0usize;
        let mut n_conv_layers = 0usize;

        for i in 0..n_layer {
            let is_attn = if let Some(ref arr) = kv_counts_arr {
                let kh = arr[i];
                if kh > 0 {
                    if let Some(prev) = n_head_kv {
                        if prev != kh {
                            return Err(PocketError::InvalidGguf(format!(
                                "inconsistent lfm3.attention.head_count_kv at layer {i}: {kh} != {prev}"
                            )));
                        }
                    } else {
                        n_head_kv = Some(kh);
                    }
                    true
                } else {
                    false
                }
            } else {
                let has_attn_q = gguf.tensor_info(&format!("blk.{i}.attn_q.weight")).is_some();
                let has_conv = gguf
                    .tensor_info(&format!("blk.{i}.shortconv.in_proj.weight"))
                    .is_some();
                if has_attn_q && !has_conv {
                    if n_head_kv.is_none() {
                        n_head_kv = Some(scalar_kv.unwrap_or(n_head));
                    }
                    true
                } else {
                    false
                }
            };

            if is_attn {
                let is_swa = swa_pattern_arr.as_ref().map(|p| p[i]).unwrap_or_else(|| {
                    if is_lfm3 {
                        i % 4 == 0 && i > 0
                    } else {
                        swa_window_opt.unwrap_or(0) > 0
                    }
                });
                layer_kinds.push(if is_swa {
                    Lfm3LayerKind::SlidingAttention
                } else {
                    Lfm3LayerKind::FullAttention
                });
                n_attn_layers += 1;
            } else {
                layer_kinds.push(Lfm3LayerKind::ShortConv);
                n_conv_layers += 1;
            }
        }

        let n_head_kv = n_head_kv.unwrap_or(0);
        if n_attn_layers > 0 {
            if n_head_kv == 0 || n_head % n_head_kv != 0 {
                return Err(PocketError::InvalidGguf(format!(
                    "invalid GQA head counts: n_head={n_head}, n_head_kv={n_head_kv}"
                )));
            }
            if layer_kinds.contains(&Lfm3LayerKind::SlidingAttention) && swa_window == 0 {
                return Err(PocketError::InvalidGguf(
                    "sliding-window attention layer present but sliding_window == 0".into(),
                ));
            }
        }

        let q_dim = n_head
            .checked_mul(head_dim)
            .ok_or_else(|| PocketError::InvalidGguf("q_dim overflow".into()))?;
        let kv_dim = n_head_kv
            .checked_mul(head_dim)
            .ok_or_else(|| PocketError::InvalidGguf("kv_dim overflow".into()))?;
        let bcx_dim = n_embd
            .checked_mul(3)
            .ok_or_else(|| PocketError::InvalidGguf("shortconv in_proj dim overflow".into()))?;

        // Validate token embeddings & optional untied output head.
        let embd_info = gguf
            .tensor_info("token_embd.weight")
            .ok_or_else(|| PocketError::MissingTensor("token_embd.weight".into()))?;
        if embd_info.ncols() != n_embd || embd_info.nrows() == 0 {
            return Err(PocketError::ShapeMismatch {
                tensor: "token_embd.weight".into(),
                expected: format!("[{n_embd}, vocab_size>0]"),
                actual: format!("[{}, {}]", embd_info.ncols(), embd_info.nrows()),
            });
        }
        let vocab_size = embd_info.nrows();
        let token_embd = req_matrix_checked(gguf, "token_embd.weight", vocab_size, n_embd)?;

        let (output_weight, tied_embeddings) = if gguf.tensor_info("output.weight").is_some() {
            (req_matrix_checked(gguf, "output.weight", vocab_size, n_embd)?, false)
        } else {
            (token_embd, true)
        };

        let output_norm = if gguf.tensor_info("output_norm.weight").is_some() {
            load_vec_checked(gguf, "output_norm.weight", n_embd)?
        } else {
            load_vec_checked(gguf, "token_embd_norm.weight", n_embd)?
        };
        let rope_freqs_full = load_opt_vec_checked(gguf, "rope_freqs.weight", rope_dim / 2)?;

        let trained_ctx = gguf.meta_usize(&k("context_length")).unwrap_or(4096);
        let max_ctx = ctx_override.unwrap_or_else(|| trained_ctx.min(4096)).max(64);

        // Parse & strictly validate every layer's tensors.
        let mut layers = Vec::with_capacity(n_layer);
        let mut attn_counter = 0usize;
        let mut conv_counter = 0usize;

        for (i, &kind) in layer_kinds.iter().enumerate() {
            let op_norm = load_vec_checked(gguf, &format!("blk.{i}.attn_norm.weight"), n_embd)?;
            let post_op_norm = load_opt_vec_checked(
                gguf,
                &format!("blk.{i}.post_attention_norm.weight"),
                n_embd,
            )?;
            let ffn_norm = load_vec_checked(gguf, &format!("blk.{i}.ffn_norm.weight"), n_embd)?;
            let post_ffn_norm =
                load_opt_vec_checked(gguf, &format!("blk.{i}.post_ffw_norm.weight"), n_embd)?;

            let ffn = if n_expert > 0 && i >= n_layer_dense_lead {
                let router = req_matrix_checked(
                    gguf,
                    &format!("blk.{i}.ffn_gate_inp.weight"),
                    n_expert,
                    n_embd,
                )?;
                let exp_probs_b =
                    load_opt_vec_checked(gguf, &format!("blk.{i}.exp_probs_b.bias"), n_expert)?;
                let gate_exps = req_expert_bank_checked(
                    gguf,
                    &format!("blk.{i}.ffn_gate_exps.weight"),
                    n_ff_exp,
                    n_embd,
                    n_expert,
                )?;
                let up_exps = req_expert_bank_checked(
                    gguf,
                    &format!("blk.{i}.ffn_up_exps.weight"),
                    n_ff_exp,
                    n_embd,
                    n_expert,
                )?;
                let down_exps = req_expert_bank_checked(
                    gguf,
                    &format!("blk.{i}.ffn_down_exps.weight"),
                    n_embd,
                    n_ff_exp,
                    n_expert,
                )?;
                LfmFfnWeights::Moe {
                    router,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    down_exps,
                }
            } else {
                let w_gate =
                    req_matrix_checked(gguf, &format!("blk.{i}.ffn_gate.weight"), n_ff, n_embd)?;
                let w_up =
                    req_matrix_checked(gguf, &format!("blk.{i}.ffn_up.weight"), n_ff, n_embd)?;
                let w_down =
                    req_matrix_checked(gguf, &format!("blk.{i}.ffn_down.weight"), n_embd, n_ff)?;
                LfmFfnWeights::Dense {
                    w_gate,
                    w_up,
                    w_down,
                }
            };

            let op = match kind {
                Lfm3LayerKind::ShortConv => {
                    let in_proj = req_matrix_checked(
                        gguf,
                        &format!("blk.{i}.shortconv.in_proj.weight"),
                        bcx_dim,
                        n_embd,
                    )?;
                    let out_proj = req_matrix_checked(
                        gguf,
                        &format!("blk.{i}.shortconv.out_proj.weight"),
                        n_embd,
                        n_embd,
                    )?;
                    let conv_name = format!("blk.{i}.shortconv.conv.weight");
                    let (conv_info, conv_bytes) = gguf.require_tensor(&conv_name)?;
                    if conv_info.ncols() != conv_l_cache || conv_info.nrows() != n_embd {
                        return Err(PocketError::ShapeMismatch {
                            tensor: conv_name,
                            expected: format!("[{conv_l_cache}, {n_embd}]"),
                            actual: format!("[{}, {}]", conv_info.ncols(), conv_info.nrows()),
                        });
                    }
                    let n_conv_elems = n_embd
                        .checked_mul(conv_l_cache)
                        .ok_or_else(|| PocketError::InvalidGguf("conv weight overflow".into()))?;
                    let mut conv_w = vec![0.0f32; n_conv_elems];
                    dequantize_row(conv_info.ggml_type, conv_bytes, &mut conv_w);
                    let conv_bias =
                        load_opt_vec_checked(gguf, &format!("blk.{i}.shortconv.conv.bias"), n_embd)?;

                    let conv_idx = conv_counter;
                    conv_counter += 1;
                    Lfm3OpWeights::ShortConv {
                        conv_idx,
                        in_proj,
                        conv_w,
                        conv_bias,
                        out_proj,
                    }
                }
                Lfm3LayerKind::SlidingAttention | Lfm3LayerKind::FullAttention => {
                    let wq =
                        req_matrix_checked(gguf, &format!("blk.{i}.attn_q.weight"), q_dim, n_embd)?;
                    let wk = req_matrix_checked(
                        gguf,
                        &format!("blk.{i}.attn_k.weight"),
                        kv_dim,
                        n_embd,
                    )?;
                    let wv = req_matrix_checked(
                        gguf,
                        &format!("blk.{i}.attn_v.weight"),
                        kv_dim,
                        n_embd,
                    )?;
                    let wo = req_matrix_checked(
                        gguf,
                        &format!("blk.{i}.attn_output.weight"),
                        n_embd,
                        q_dim,
                    )?;
                    let gate_name = format!("blk.{i}.attn_gate.weight");
                    let attn_gate = if gguf.tensor_info(&gate_name).is_some() {
                        Some(req_matrix_checked(gguf, &gate_name, n_head, n_embd)?)
                    } else {
                        None
                    };
                    let q_norm =
                        load_opt_vec_checked(gguf, &format!("blk.{i}.attn_q_norm.weight"), head_dim)?;
                    let k_norm =
                        load_opt_vec_checked(gguf, &format!("blk.{i}.attn_k_norm.weight"), head_dim)?;

                    let kv_idx = attn_counter;
                    attn_counter += 1;
                    Lfm3OpWeights::Attention {
                        kv_idx,
                        is_swa: kind == Lfm3LayerKind::SlidingAttention,
                        wq,
                        wk,
                        wv,
                        attn_gate,
                        q_norm,
                        k_norm,
                        wo,
                    }
                }
            };

            layers.push(Lfm3Layer {
                op_norm,
                op,
                post_op_norm,
                ffn_norm,
                ffn,
                post_ffn_norm,
            });
        }

        // For sparse MoE (e.g. LFM2-8B-A1B 4.4 GiB), apply tiered madvise hints:
        // keep dense conv/attention/routers/lm_head hot while letting 32-expert banks demand-page.
        if n_expert > 0 {
            gguf.advise_random_range(token_embd.offset, token_embd.byte_len);
            for l in &layers {
                match &l.op {
                    Lfm3OpWeights::ShortConv {
                        in_proj, out_proj, ..
                    } => {
                        gguf.advise_willneed_range(in_proj.offset, in_proj.byte_len);
                        gguf.advise_willneed_range(out_proj.offset, out_proj.byte_len);
                    }
                    Lfm3OpWeights::Attention {
                        wq, wk, wv, wo, ..
                    } => {
                        gguf.advise_willneed_range(wq.offset, wq.byte_len);
                        gguf.advise_willneed_range(wk.offset, wk.byte_len);
                        gguf.advise_willneed_range(wv.offset, wv.byte_len);
                        gguf.advise_willneed_range(wo.offset, wo.byte_len);
                    }
                }
                match &l.ffn {
                    LfmFfnWeights::Dense {
                        w_gate,
                        w_up,
                        w_down,
                    } => {
                        gguf.advise_willneed_range(w_gate.offset, w_gate.byte_len);
                        gguf.advise_willneed_range(w_up.offset, w_up.byte_len);
                        gguf.advise_willneed_range(w_down.offset, w_down.byte_len);
                    }
                    LfmFfnWeights::Moe { router, .. } => {
                        gguf.advise_willneed_range(router.offset, router.byte_len);
                    }
                }
            }
            gguf.advise_willneed_range(output_weight.offset, output_weight.byte_len);
        }

        let (rope_cos_full, rope_sin_full) =
            build_lfm3_rope_tables(max_ctx, rope_dim, rope_freq_base, rope_freqs_full.as_deref());
        let (rope_cos_swa, rope_sin_swa) =
            build_lfm3_rope_tables(max_ctx, rope_dim, rope_freq_base_swa, None);

        let config = Lfm3Config {
            n_layer,
            n_attn_layers,
            n_conv_layers,
            layer_kinds,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            rope_freq_base,
            rope_freq_base_swa,
            rms_norm_eps,
            swa_window,
            conv_l_cache,
            vocab_size,
            max_ctx,
            tied_embeddings,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_layer_dense_lead,
            expert_gating_func,
        };

        Ok(Self {
            config,
            token_embd,
            output_norm,
            output_weight,
            rope_freqs_full,
            layers,
            rope_cos_full,
            rope_sin_full,
            rope_cos_swa,
            rope_sin_swa,
        })
    }

    /// Number of attention KV layers required when constructing a `KvCache` for this model
    /// (`11` for LFM3-1.7B instead of `24`, saving 54% KV cache RAM).
    #[inline]
    pub fn kv_layer_count(&self) -> usize {
        self.config.n_attn_layers
    }

    /// Reallocate precomputed RoPE tables for a new maximum context length.
    pub fn resize_context(&mut self, new_max_ctx: usize) {
        let clamped = new_max_ctx.max(64);
        if clamped == self.config.max_ctx {
            return;
        }
        self.config.max_ctx = clamped;
        let (cf, sf) = build_lfm3_rope_tables(
            clamped,
            self.config.rope_dim,
            self.config.rope_freq_base,
            self.rope_freqs_full.as_deref(),
        );
        let (cs, ss) = build_lfm3_rope_tables(
            clamped,
            self.config.rope_dim,
            self.config.rope_freq_base_swa,
            None,
        );
        self.rope_cos_full = cf;
        self.rope_sin_full = sf;
        self.rope_cos_swa = cs;
        self.rope_sin_swa = ss;
    }

    /// Reset both attention KV cache and short-conv recurrent buffers.
    pub fn reset_kv(kv: &mut KvCache, st: &mut Lfm3State) {
        kv.clear();
        st.clear();
    }

    /// Embed a single token ID directly from `token_embd.weight` (used by forward and DFlash2 drafter).
    #[inline]
    pub fn embed_token_raw(&self, gguf: &GgufFile, token_id: u32, dst: &mut [f32]) {
        let row_bytes = (self.token_embd.ncols / self.token_embd.ggml_type.block_size())
            * self.token_embd.ggml_type.type_size();
        let tid = (token_id as usize).min(self.token_embd.nrows.saturating_sub(1));
        let off = self.token_embd.offset + tid * row_bytes;
        dequantize_row(
            self.token_embd.ggml_type,
            &gguf.raw_bytes()[off..off + row_bytes],
            dst,
        );
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn output_weight(&self) -> MatrixRef {
        self.output_weight
    }

    /// Zero-allocation steady-state `B=1` forward step at position `pos`.
    pub fn forward_token(
        &self,
        gguf: &GgufFile,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        st: &mut Lfm3State,
        logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
        self.forward_token_with_taps(gguf, token_id, pos, kv, st, logits_out, &[], None, false)
    }

    /// `B=1` forward step with optional DFlash2 hidden-state tapping and conv-step snapshot.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token_with_taps(
        &self,
        gguf: &GgufFile,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        st: &mut Lfm3State,
        logits_out: Option<&mut [f32]>,
        tap_layers: &[usize],
        mut tapped_out: Option<&mut Vec<f32>>,
        record_conv_steps: bool,
    ) -> Result<()> {
        let cfg = &self.config;
        if pos >= cfg.max_ctx {
            return Err(PocketError::ContextExceeded {
                pos,
                max_ctx: cfg.max_ctx,
            });
        }
        if cfg.n_attn_layers > 0 && kv.n_layers() < cfg.n_attn_layers {
            return Err(PocketError::Engine(format!(
                "LFM3 KvCache has {} layers, requires at least {}",
                kv.n_layers(),
                cfg.n_attn_layers
            )));
        }

        let n_embd = cfg.n_embd;
        let n_taps = tap_layers.len();
        if n_taps > 0 {
            if let Some(ref mut tap_buf) = tapped_out {
                tap_buf.resize(n_taps * n_embd, 0.0);
            }
        }

        // 1. Token embedding lookup (no scaling or pre-norm in LFM3).
        self.embed_token_raw(gguf, token_id, &mut st.x);

        let half_rope = cfg.rope_dim / 2;
        let cos_full = &self.rope_cos_full[pos * half_rope..(pos + 1) * half_rope];
        let sin_full = &self.rope_sin_full[pos * half_rope..(pos + 1) * half_rope];
        let cos_swa = &self.rope_cos_swa[pos * half_rope..(pos + 1) * half_rope];
        let sin_swa = &self.rope_sin_swa[pos * half_rope..(pos + 1) * half_rope];
        let heads_per_kv = if cfg.n_head_kv > 0 {
            cfg.n_head / cfg.n_head_kv
        } else {
            1
        };
        let inv_sqrt_d = 1.0 / (cfg.head_dim as f32).sqrt();
        let l_cache = cfg.conv_l_cache;
        let hist_len = cfg.conv_hist_len();
        let conv_layer_stride = n_embd * hist_len;

        // 2. 24 hybrid layers
        for (l, layer) in self.layers.iter().enumerate() {
            // Tap layer input residual stream (`t_layer_inp[l]` == output after layer `l - 1`)
            if n_taps > 0 {
                if let Some(ti) = tap_layers.iter().position(|&tl| tl == l) {
                    if let Some(ref mut tap_buf) = tapped_out {
                        tap_buf[ti * n_embd..(ti + 1) * n_embd].copy_from_slice(&st.x);
                    }
                }
            }

            // Pre-operator RMSNorm
            rms_norm(&mut st.xb, &st.x, &layer.op_norm, cfg.rms_norm_eps);

            match &layer.op {
                Lfm3OpWeights::ShortConv {
                    conv_idx,
                    in_proj,
                    conv_w,
                    conv_bias,
                    out_proj,
                } => {
                    // in_proj: [3 * n_embd] = [B | C | x_in]
                    matvec(
                        in_proj.ggml_type,
                        slice_matrix(gguf, *in_proj),
                        in_proj.nrows,
                        in_proj.ncols,
                        &st.xb,
                        &mut st.bcx,
                        &mut st.act_cache,
                    );

                    let hist_base = *conv_idx * conv_layer_stride;
                    let hist_slice = &mut st.conv_hist[hist_base..hist_base + conv_layer_stride];
                    let bias_opt = conv_bias.as_deref();

                    // Causal depthwise conv1d + rolling state update (channel-major `[c][j]`).
                    for c in 0..n_embd {
                        let b_val = st.bcx[c];
                        let c_val = st.bcx[n_embd + c];
                        let x_val = st.bcx[2 * n_embd + c];
                        let gated = b_val * x_val;

                        let ch_hist = &mut hist_slice[c * hist_len..(c + 1) * hist_len];
                        let w_ch = &conv_w[c * l_cache..(c + 1) * l_cache];

                        // Accumulate oldest -> newest (matches `lfm.metal` & batched path exactly).
                        let mut acc = 0.0f32;
                        for j in 0..hist_len {
                            acc += w_ch[j] * ch_hist[j];
                        }
                        acc += w_ch[hist_len] * gated;
                        if let Some(bias) = bias_opt {
                            acc += bias[c];
                        }
                        st.conv_y[c] = c_val * acc;

                        // Shift rolling history left by 1 and push newest gated input.
                        for j in 0..hist_len - 1 {
                            ch_hist[j] = ch_hist[j + 1];
                        }
                        ch_hist[hist_len - 1] = gated;
                    }

                    matvec(
                        out_proj.ggml_type,
                        slice_matrix(gguf, *out_proj),
                        out_proj.nrows,
                        out_proj.ncols,
                        &st.conv_y,
                        &mut st.op_out,
                        &mut st.act_cache,
                    );
                }
                Lfm3OpWeights::Attention {
                    kv_idx,
                    is_swa,
                    wq,
                    wk,
                    wv,
                    attn_gate,
                    q_norm,
                    k_norm,
                    wo,
                } => {
                    // Fused Q + K + V + per-head output gate projection (1 activation quant + 1 barrier).
                    let opt_gate = attn_gate.map(|ag| {
                        (
                            ag.ggml_type,
                            slice_matrix(gguf, ag),
                            st.attn_gate.as_mut_slice(),
                        )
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
                        &st.xb,
                        &mut st.q,
                        &mut st.k,
                        &mut st.v,
                        &mut st.act_cache,
                    );

                    // Per-head Q/K RMSNorm
                    if let Some(qn) = q_norm {
                        for h in 0..cfg.n_head {
                            rms_norm_inplace(
                                &mut st.q[h * cfg.head_dim..(h + 1) * cfg.head_dim],
                                qn,
                                cfg.rms_norm_eps,
                            );
                        }
                    }
                    if let Some(kn) = k_norm {
                        for h in 0..cfg.n_head_kv {
                            rms_norm_inplace(
                                &mut st.k[h * cfg.head_dim..(h + 1) * cfg.head_dim],
                                kn,
                                cfg.rms_norm_eps,
                            );
                        }
                    }

                    // NeoX RoPE (full-attn partial rotary via precomputed cos/sin, or SWA full rotary)
                    let (cos_row, sin_row) = if *is_swa {
                        (cos_swa, sin_swa)
                    } else {
                        (cos_full, sin_full)
                    };
                    apply_rope(
                        &mut st.q,
                        cfg.n_head,
                        cfg.head_dim,
                        cfg.rope_dim,
                        RopeStyle::NeoX,
                        cos_row,
                        sin_row,
                    );
                    apply_rope(
                        &mut st.k,
                        cfg.n_head_kv,
                        cfg.head_dim,
                        cfg.rope_dim,
                        RopeStyle::NeoX,
                        cos_row,
                        sin_row,
                    );

                    // Write KV at compact attention-layer index `*kv_idx`
                    kv.write_kv(*kv_idx, pos, &st.k, &st.v);

                    // Causal / sliding-window GQA attention
                    let seq_len = pos + 1;
                    let step_start = if *is_swa {
                        seq_len.saturating_sub(cfg.swa_window)
                    } else {
                        0
                    };
                    st.att_out.fill(0.0);

                    for h in 0..cfg.n_head {
                        let kv_h = h / heads_per_kv;
                        let q_head = &st.q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                        let mut max_score = f32::NEG_INFINITY;
                        for step in step_start..seq_len {
                            let score =
                                kv.dot_k_head(*kv_idx, step, kv_h, cfg.head_dim, q_head) * inv_sqrt_d;
                            st.att_scores[step] = score;
                            if score > max_score {
                                max_score = score;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for step in step_start..seq_len {
                            let e = (st.att_scores[step] - max_score).exp();
                            st.att_scores[step] = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp.max(1e-12);
                        let out_head = &mut st.att_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                        for step in step_start..seq_len {
                            let w = st.att_scores[step] * inv_sum;
                            kv.axpy_v_head(*kv_idx, step, kv_h, cfg.head_dim, out_head, w);
                        }
                        // Per-head sigmoid output gate (`sigmoid(gate_proj(x)[h])`)
                        if attn_gate.is_some() {
                            let g = 1.0 / (1.0 + (-st.attn_gate[h]).exp());
                            for v in out_head.iter_mut() {
                                *v *= g;
                            }
                        }
                    }

                    matvec(
                        wo.ggml_type,
                        slice_matrix(gguf, *wo),
                        wo.nrows,
                        wo.ncols,
                        &st.att_out,
                        &mut st.op_out,
                        &mut st.act_cache,
                    );
                }
            }

            // Post-operator sandwich RMSNorm + residual add
            if let Some(ref pan) = layer.post_op_norm {
                rms_norm_inplace(&mut st.op_out, pan, cfg.rms_norm_eps);
            }
            for i in 0..n_embd {
                st.x[i] += st.op_out[i];
            }

            // Dense SwiGLU or Sparse MoE FFN + optional post-FFN sandwich RMSNorm + residual add
            rms_norm(&mut st.xb, &st.x, &layer.ffn_norm, cfg.rms_norm_eps);
            match &layer.ffn {
                LfmFfnWeights::Dense {
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    matvec_ffn_gated(
                        w_gate.ggml_type,
                        slice_matrix(gguf, *w_gate),
                        w_up.ggml_type,
                        slice_matrix(gguf, *w_up),
                        cfg.n_ff,
                        n_embd,
                        &st.xb,
                        &mut st.hb,
                        false, // SiLU
                        &mut st.act_cache,
                    );
                    matvec(
                        w_down.ggml_type,
                        slice_matrix(gguf, *w_down),
                        w_down.nrows,
                        w_down.ncols,
                        &st.hb,
                        &mut st.op_out,
                        &mut st.act_cache,
                    );
                }
                LfmFfnWeights::Moe {
                    router,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    down_exps,
                } => {
                    matvec(
                        router.ggml_type,
                        slice_matrix(gguf, *router),
                        router.nrows,
                        router.ncols,
                        &st.xb,
                        &mut st.router_logits,
                        &mut st.act_cache,
                    );
                    let k_used = cfg.n_expert_used;
                    lfm_route_topk(
                        &st.router_logits,
                        exp_probs_b.as_deref(),
                        k_used,
                        cfg.expert_gating_func,
                        &mut st.top_idx[..k_used],
                        &mut st.top_w[..k_used],
                    );
                    let n_ff_exp = cfg.n_ff_exp;
                    moe_swiglu_gate_up(
                        gate_exps.ggml_type,
                        gate_exps.slice_all(gguf),
                        gate_exps.expert_bytes,
                        gate_exps.row_bytes,
                        up_exps.ggml_type,
                        up_exps.slice_all(gguf),
                        up_exps.expert_bytes,
                        up_exps.row_bytes,
                        n_ff_exp,
                        &st.top_idx[..k_used],
                        &st.xb,
                        &mut st.act_cache,
                        &mut st.expert_act_all[..k_used * n_ff_exp],
                    );
                    if lfm_uses_q8_0(down_exps.ggml_type) && !st.down_q8_0.is_empty() {
                        for j in 0..k_used {
                            quantize_row_q8_0(
                                &st.expert_act_all[j * n_ff_exp..(j + 1) * n_ff_exp],
                                &mut st.down_q8_0[j],
                            );
                        }
                    } else if lfm_uses_q8_k(down_exps.ggml_type) && !st.down_q8_k.is_empty() {
                        for j in 0..k_used {
                            quantize_row_q8_k(
                                &st.expert_act_all[j * n_ff_exp..(j + 1) * n_ff_exp],
                                &mut st.down_q8_k[j],
                            );
                        }
                    }
                    moe_inkling2_down_weighted_sum(
                        down_exps.ggml_type,
                        down_exps.slice_all(gguf),
                        down_exps.expert_bytes,
                        down_exps.row_bytes,
                        n_embd,
                        n_ff_exp,
                        &st.top_idx[..k_used],
                        &st.top_w[..k_used],
                        &st.expert_act_all,
                        &st.down_q8_0,
                        &st.down_q8_k,
                        &mut st.op_out,
                    );
                }
            }
            if let Some(ref pfn) = layer.post_ffn_norm {
                rms_norm_inplace(&mut st.op_out, pfn, cfg.rms_norm_eps);
            }
            for i in 0..n_embd {
                st.x[i] += st.op_out[i];
            }
        }

        // Optional tap after final layer (`tl == n_layer`)
        if n_taps > 0 {
            if let Some(ti) = tap_layers.iter().position(|&tl| tl == cfg.n_layer) {
                if let Some(ref mut tap_buf) = tapped_out {
                    tap_buf[ti * n_embd..(ti + 1) * n_embd].copy_from_slice(&st.x);
                }
            }
        }

        if record_conv_steps {
            st.conv_hist_steps.clear();
            st.conv_hist_steps.push(st.conv_hist.clone());
        }

        kv.len = (pos + 1).max(kv.len);

        // 3. Final RMSNorm + tied LM head projection
        if let Some(logits) = logits_out {
            if logits.len() < cfg.vocab_size {
                return Err(PocketError::Engine(format!(
                    "logits buffer too small: {} < {}",
                    logits.len(),
                    cfg.vocab_size
                )));
            }
            rms_norm(&mut st.xb, &st.x, &self.output_norm, cfg.rms_norm_eps);
            matvec(
                self.output_weight.ggml_type,
                slice_matrix(gguf, self.output_weight),
                self.output_weight.nrows,
                self.output_weight.ncols,
                &st.xb,
                &mut logits[..cfg.vocab_size],
                &mut st.act_cache,
            );
        }

        Ok(())
    }

    /// Fast batched prompt prefill (reads every quantized weight matrix once per chunk via `simd::matmat`).
    pub fn forward_batch(
        &self,
        gguf: &GgufFile,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        st: &mut Lfm3State,
        logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let compute_last = logits_out.is_some();
        self.forward_batch_with_taps(
            gguf,
            tokens,
            start_pos,
            kv,
            st,
            compute_last,
            false,
            logits_out,
            &[],
            None,
            false,
        )
    }

    /// Extended batched forward pass supporting fast prompt prefill, DFlash2 hidden-state tapping,
    /// all-position batched logit verification (`compute_all_logits = true`), and exact per-step
    /// short-conv state recording (`record_conv_steps = true`) for lossless speculative rewind.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_with_taps(
        &self,
        gguf: &GgufFile,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        st: &mut Lfm3State,
        compute_last_logits: bool,
        compute_all_logits: bool,
        mut logits_out: Option<&mut [f32]>,
        tap_layers: &[usize],
        mut tapped_out: Option<&mut Vec<f32>>,
        record_conv_steps: bool,
    ) -> Result<()> {
        let total_tokens = tokens.len();
        if total_tokens == 0 {
            return Ok(());
        }
        if total_tokens == 1 {
            let logits = if compute_all_logits || compute_last_logits {
                logits_out
            } else {
                None
            };
            return self.forward_token_with_taps(
                gguf,
                tokens[0],
                start_pos,
                kv,
                st,
                logits,
                tap_layers,
                tapped_out,
                record_conv_steps,
            );
        }

        let cfg = &self.config;
        let end_pos = start_pos
            .checked_add(total_tokens)
            .ok_or_else(|| PocketError::Engine("position overflow in forward_batch".into()))?;
        if end_pos > cfg.max_ctx {
            return Err(PocketError::ContextExceeded {
                pos: end_pos - 1,
                max_ctx: cfg.max_ctx,
            });
        }
        if cfg.n_attn_layers > 0 && kv.n_layers() < cfg.n_attn_layers {
            return Err(PocketError::Engine(format!(
                "LFM3 KvCache has {} layers, requires at least {}",
                kv.n_layers(),
                cfg.n_attn_layers
            )));
        }

        let n_embd = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let n_ff = cfg.n_ff;
        let half_rope = cfg.rope_dim / 2;
        let heads_per_kv = if cfg.n_head_kv > 0 {
            cfg.n_head / cfg.n_head_kv
        } else {
            1
        };
        let inv_sqrt_d = 1.0 / (cfg.head_dim as f32).sqrt();
        let l_cache = cfg.conv_l_cache;
        let hist_len = cfg.conv_hist_len();
        let conv_layer_stride = n_embd * hist_len;

        if compute_all_logits {
            if let Some(ref lo) = logits_out {
                let need = total_tokens * cfg.vocab_size;
                if lo.len() < need {
                    return Err(PocketError::Engine(format!(
                        "all-logits buffer too small: {} < {}",
                        lo.len(),
                        need
                    )));
                }
            }
        } else if compute_last_logits {
            if let Some(ref lo) = logits_out {
                if lo.len() < cfg.vocab_size {
                    return Err(PocketError::Engine(format!(
                        "logits buffer too small: {} < {}",
                        lo.len(),
                        cfg.vocab_size
                    )));
                }
            }
        }

        let n_taps = tap_layers.len();
        if n_taps > 0 {
            if let Some(ref mut tap_buf) = tapped_out {
                tap_buf.resize(total_tokens * n_taps * n_embd, 0.0);
            }
        }

        if record_conv_steps {
            st.conv_hist_steps.resize_with(total_tokens, || {
                vec![0.0f32; st.conv_hist.len()]
            });
            for step_buf in &mut st.conv_hist_steps[..total_tokens] {
                if step_buf.len() != st.conv_hist.len() {
                    step_buf.resize(st.conv_hist.len(), 0.0);
                }
            }
        }

        const CHUNK_B: usize = 16;
        let max_chunk = total_tokens.min(CHUNK_B);
        st.batch.ensure(cfg, max_chunk);

        let mut offset = 0usize;
        while offset < total_tokens {
            let b = (total_tokens - offset).min(CHUNK_B);
            let chunk_start_pos = start_pos + offset;
            let is_last_chunk = offset + b == total_tokens;

            // 1. Embed `b` tokens
            for t in 0..b {
                self.embed_token_raw(
                    gguf,
                    tokens[offset + t],
                    &mut st.batch.x_b[t * n_embd..(t + 1) * n_embd],
                );
            }

            // 2. Run all layers over the chunk
            for (l, layer) in self.layers.iter().enumerate() {
                // Optional DFlash2 input tap
                if n_taps > 0 {
                    if let Some(ti) = tap_layers.iter().position(|&tl| tl == l) {
                        if let Some(ref mut tap_buf) = tapped_out {
                            for t in 0..b {
                                let dst_off = ((offset + t) * n_taps + ti) * n_embd;
                                tap_buf[dst_off..dst_off + n_embd].copy_from_slice(
                                    &st.batch.x_b[t * n_embd..(t + 1) * n_embd],
                                );
                            }
                        }
                    }
                }

                // Pre-operator RMSNorm across chunk
                for t in 0..b {
                    rms_norm(
                        &mut st.batch.xb_b[t * n_embd..(t + 1) * n_embd],
                        &st.batch.x_b[t * n_embd..(t + 1) * n_embd],
                        &layer.op_norm,
                        cfg.rms_norm_eps,
                    );
                }

                match &layer.op {
                    Lfm3OpWeights::ShortConv {
                        conv_idx,
                        in_proj,
                        conv_w,
                        conv_bias,
                        out_proj,
                    } => {
                        matmat(
                            in_proj.ggml_type,
                            slice_matrix(gguf, *in_proj),
                            in_proj.nrows,
                            in_proj.ncols,
                            b,
                            &st.batch.xb_b[..b * n_embd],
                            &mut st.batch.bcx_b[..b * 3 * n_embd],
                        );

                        // Compute gated inputs `B * x` for each token in chunk
                        for t in 0..b {
                            let row = &st.batch.bcx_b[t * 3 * n_embd..(t + 1) * 3 * n_embd];
                            let g_dst = &mut st.batch.gated_b[t * n_embd..(t + 1) * n_embd];
                            for c in 0..n_embd {
                                g_dst[c] = row[c] * row[2 * n_embd + c];
                            }
                        }

                        let hist_base = *conv_idx * conv_layer_stride;
                        let hist_slice =
                            &mut st.conv_hist[hist_base..hist_base + conv_layer_stride];
                        let bias_opt = conv_bias.as_deref();

                        // Causal depthwise 1D convolution across `b` tokens using prior recurrent state
                        for t in 0..b {
                            let c_row =
                                &st.batch.bcx_b[t * 3 * n_embd + n_embd..t * 3 * n_embd + 2 * n_embd];
                            let y_dst = &mut st.batch.conv_y_b[t * n_embd..(t + 1) * n_embd];
                            for c in 0..n_embd {
                                let ch_hist = &hist_slice[c * hist_len..(c + 1) * hist_len];
                                let w_ch = &conv_w[c * l_cache..(c + 1) * l_cache];
                                let mut acc = 0.0f32;
                                // Tap j=0..l_cache: oldest (t - hist_len) -> newest (t)
                                for j in 0..l_cache {
                                    let rel = t as isize + j as isize - hist_len as isize;
                                    let val = if rel < 0 {
                                        ch_hist[(hist_len as isize + rel) as usize]
                                    } else {
                                        st.batch.gated_b[rel as usize * n_embd + c]
                                    };
                                    acc += w_ch[j] * val;
                                }
                                if let Some(bias) = bias_opt {
                                    acc += bias[c];
                                }
                                y_dst[c] = c_row[c] * acc;
                            }
                        }

                        // Optionally record exact per-step conv state snapshots for speculative rewind
                        if record_conv_steps {
                            for t in 0..b {
                                let n_kept = t + 1;
                                let step_dst = &mut st.conv_hist_steps[offset + t]
                                    [hist_base..hist_base + conv_layer_stride];
                                for c in 0..n_embd {
                                    let old_ch = &hist_slice[c * hist_len..(c + 1) * hist_len];
                                    let dst_ch = &mut step_dst[c * hist_len..(c + 1) * hist_len];
                                    for j in 0..hist_len {
                                        let idx = j + n_kept;
                                        dst_ch[j] = if idx < hist_len {
                                            old_ch[idx]
                                        } else {
                                            st.batch.gated_b[(idx - hist_len) * n_embd + c]
                                        };
                                    }
                                }
                            }
                        }

                        // Advance recurrent conv state to the last `hist_len` gated inputs
                        for c in 0..n_embd {
                            let ch_hist = &mut hist_slice[c * hist_len..(c + 1) * hist_len];
                            if b >= hist_len {
                                let start_t = b - hist_len;
                                for j in 0..hist_len {
                                    ch_hist[j] = st.batch.gated_b[(start_t + j) * n_embd + c];
                                }
                            } else {
                                let keep = hist_len - b;
                                for j in 0..keep {
                                    ch_hist[j] = ch_hist[j + b];
                                }
                                for j in 0..b {
                                    ch_hist[keep + j] = st.batch.gated_b[j * n_embd + c];
                                }
                            }
                        }

                        matmat(
                            out_proj.ggml_type,
                            slice_matrix(gguf, *out_proj),
                            out_proj.nrows,
                            out_proj.ncols,
                            b,
                            &st.batch.conv_y_b[..b * n_embd],
                            &mut st.batch.op_out_b[..b * n_embd],
                        );
                    }
                    Lfm3OpWeights::Attention {
                        kv_idx,
                        is_swa,
                        wq,
                        wk,
                        wv,
                        attn_gate,
                        q_norm,
                        k_norm,
                        wo,
                    } => {
                        let xb_slice = &st.batch.xb_b[..b * n_embd];
                        matmat(
                            wq.ggml_type,
                            slice_matrix(gguf, *wq),
                            wq.nrows,
                            wq.ncols,
                            b,
                            xb_slice,
                            &mut st.batch.q_b[..b * q_dim],
                        );
                        matmat(
                            wk.ggml_type,
                            slice_matrix(gguf, *wk),
                            wk.nrows,
                            wk.ncols,
                            b,
                            xb_slice,
                            &mut st.batch.k_b[..b * kv_dim],
                        );
                        matmat(
                            wv.ggml_type,
                            slice_matrix(gguf, *wv),
                            wv.nrows,
                            wv.ncols,
                            b,
                            xb_slice,
                            &mut st.batch.v_b[..b * kv_dim],
                        );
                        if let Some(ag) = attn_gate {
                            matmat(
                                ag.ggml_type,
                                slice_matrix(gguf, *ag),
                                ag.nrows,
                                ag.ncols,
                                b,
                                xb_slice,
                                &mut st.batch.gate_b[..b * cfg.n_head],
                            );
                        }

                        let (rcos_tbl, rsin_tbl) = if *is_swa {
                            (self.rope_cos_swa.as_slice(), self.rope_sin_swa.as_slice())
                        } else {
                            (self.rope_cos_full.as_slice(), self.rope_sin_full.as_slice())
                        };

                        // Q/K RMSNorm, NeoX RoPE, and KV write for each token in chunk
                        for t in 0..b {
                            let pos = chunk_start_pos + t;
                            let q_t = &mut st.batch.q_b[t * q_dim..(t + 1) * q_dim];
                            let k_t = &mut st.batch.k_b[t * kv_dim..(t + 1) * kv_dim];
                            let v_t = &st.batch.v_b[t * kv_dim..(t + 1) * kv_dim];

                            if let Some(qn) = q_norm {
                                for h in 0..cfg.n_head {
                                    rms_norm_inplace(
                                        &mut q_t[h * cfg.head_dim..(h + 1) * cfg.head_dim],
                                        qn,
                                        cfg.rms_norm_eps,
                                    );
                                }
                            }
                            if let Some(kn) = k_norm {
                                for h in 0..cfg.n_head_kv {
                                    rms_norm_inplace(
                                        &mut k_t[h * cfg.head_dim..(h + 1) * cfg.head_dim],
                                        kn,
                                        cfg.rms_norm_eps,
                                    );
                                }
                            }

                            let cos_row = &rcos_tbl[pos * half_rope..(pos + 1) * half_rope];
                            let sin_row = &rsin_tbl[pos * half_rope..(pos + 1) * half_rope];
                            apply_rope(
                                q_t,
                                cfg.n_head,
                                cfg.head_dim,
                                cfg.rope_dim,
                                RopeStyle::NeoX,
                                cos_row,
                                sin_row,
                            );
                            apply_rope(
                                k_t,
                                cfg.n_head_kv,
                                cfg.head_dim,
                                cfg.rope_dim,
                                RopeStyle::NeoX,
                                cos_row,
                                sin_row,
                            );
                            kv.write_kv(*kv_idx, pos, k_t, v_t);
                        }

                        // Causal / sliding-window attention + per-head sigmoid output gate
                        st.batch.att_b[..b * q_dim].fill(0.0);
                        for t in 0..b {
                            let pos = chunk_start_pos + t;
                            let seq_len = pos + 1;
                            let step_start = if *is_swa {
                                seq_len.saturating_sub(cfg.swa_window)
                            } else {
                                0
                            };
                            let q_t = &st.batch.q_b[t * q_dim..(t + 1) * q_dim];
                            let att_out = &mut st.batch.att_b[t * q_dim..(t + 1) * q_dim];
                            let gate_t = &st.batch.gate_b[t * cfg.n_head..(t + 1) * cfg.n_head];

                            for h in 0..cfg.n_head {
                                let kv_h = h / heads_per_kv;
                                let q_head = &q_t[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                                let mut max_score = f32::NEG_INFINITY;
                                for step in step_start..seq_len {
                                    let score = kv.dot_k_head(
                                        *kv_idx,
                                        step,
                                        kv_h,
                                        cfg.head_dim,
                                        q_head,
                                    ) * inv_sqrt_d;
                                    st.att_scores[step] = score;
                                    if score > max_score {
                                        max_score = score;
                                    }
                                }
                                let mut sum_exp = 0.0f32;
                                for step in step_start..seq_len {
                                    let e = (st.att_scores[step] - max_score).exp();
                                    st.att_scores[step] = e;
                                    sum_exp += e;
                                }
                                let inv_sum = 1.0 / sum_exp.max(1e-12);
                                let out_head =
                                    &mut att_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                                for step in step_start..seq_len {
                                    let w = st.att_scores[step] * inv_sum;
                                    kv.axpy_v_head(*kv_idx, step, kv_h, cfg.head_dim, out_head, w);
                                }
                                if attn_gate.is_some() {
                                    let g = 1.0 / (1.0 + (-gate_t[h]).exp());
                                    for v in out_head.iter_mut() {
                                        *v *= g;
                                    }
                                }
                            }
                        }

                        matmat(
                            wo.ggml_type,
                            slice_matrix(gguf, *wo),
                            wo.nrows,
                            wo.ncols,
                            b,
                            &st.batch.att_b[..b * q_dim],
                            &mut st.batch.op_out_b[..b * n_embd],
                        );
                    }
                }

                // Post-operator sandwich norm + residual add + pre-FFN RMSNorm
                for t in 0..b {
                    let op_t = &mut st.batch.op_out_b[t * n_embd..(t + 1) * n_embd];
                    if let Some(ref pan) = layer.post_op_norm {
                        rms_norm_inplace(op_t, pan, cfg.rms_norm_eps);
                    }
                    let x_t = &mut st.batch.x_b[t * n_embd..(t + 1) * n_embd];
                    for i in 0..n_embd {
                        x_t[i] += op_t[i];
                    }
                    rms_norm(
                        &mut st.batch.xb_b[t * n_embd..(t + 1) * n_embd],
                        x_t,
                        &layer.ffn_norm,
                        cfg.rms_norm_eps,
                    );
                }

                // Batched Dense SwiGLU or Bucketed Sparse MoE FFN
                match &layer.ffn {
                    LfmFfnWeights::Dense {
                        w_gate,
                        w_up,
                        w_down,
                    } => {
                        let ffn_in = &st.batch.xb_b[..b * n_embd];
                        matmat(
                            w_gate.ggml_type,
                            slice_matrix(gguf, *w_gate),
                            w_gate.nrows,
                            w_gate.ncols,
                            b,
                            ffn_in,
                            &mut st.batch.hb_b[..b * n_ff],
                        );
                        matmat(
                            w_up.ggml_type,
                            slice_matrix(gguf, *w_up),
                            w_up.nrows,
                            w_up.ncols,
                            b,
                            ffn_in,
                            &mut st.batch.hb2_b[..b * n_ff],
                        );
                        for t in 0..b {
                            apply_gated_act(
                                &mut st.batch.hb_b[t * n_ff..(t + 1) * n_ff],
                                &st.batch.hb2_b[t * n_ff..(t + 1) * n_ff],
                                FfnActivation::SiLU,
                            );
                        }
                        matmat(
                            w_down.ggml_type,
                            slice_matrix(gguf, *w_down),
                            w_down.nrows,
                            w_down.ncols,
                            b,
                            &st.batch.hb_b[..b * n_ff],
                            &mut st.batch.op_out_b[..b * n_embd],
                        );
                    }
                    LfmFfnWeights::Moe {
                        router,
                        exp_probs_b,
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        let n_exp = cfg.n_expert;
                        let k_used = cfg.n_expert_used;
                        let n_ff_exp = cfg.n_ff_exp;
                        matmat(
                            router.ggml_type,
                            slice_matrix(gguf, *router),
                            router.nrows,
                            router.ncols,
                            b,
                            &st.batch.xb_b[..b * n_embd],
                            &mut st.batch.router_b[..b * n_exp],
                        );
                        for bkt in st.batch.moe_buckets.iter_mut() {
                            bkt.clear();
                        }
                        for t in 0..b {
                            let rl = &st.batch.router_b[t * n_exp..(t + 1) * n_exp];
                            lfm_route_topk(
                                rl,
                                exp_probs_b.as_deref(),
                                k_used,
                                cfg.expert_gating_func,
                                &mut st.top_idx[..k_used],
                                &mut st.top_w[..k_used],
                            );
                            for j in 0..k_used {
                                st.batch.moe_buckets[st.top_idx[j]].push((t, st.top_w[j]));
                            }
                        }

                        st.batch.op_out_b[..b * n_embd].fill(0.0);
                        for e in 0..n_exp {
                            let m = st.batch.moe_buckets[e].len();
                            if m == 0 {
                                continue;
                            }
                            let wg = gate_exps.slice_expert(gguf, e);
                            let wu = up_exps.slice_expert(gguf, e);
                            let wd = down_exps.slice_expert(gguf, e);
                            if m == 1 {
                                let (tok, w) = st.batch.moe_buckets[e][0];
                                let x_tok = &st.batch.xb_b[tok * n_embd..(tok + 1) * n_embd];
                                matvec_ffn_gated(
                                    gate_exps.ggml_type,
                                    wg,
                                    up_exps.ggml_type,
                                    wu,
                                    n_ff_exp,
                                    n_embd,
                                    x_tok,
                                    &mut st.batch.exp_gate_b[..n_ff_exp],
                                    false,
                                    &mut st.act_cache,
                                );
                                matvec(
                                    down_exps.ggml_type,
                                    wd,
                                    n_embd,
                                    n_ff_exp,
                                    &st.batch.exp_gate_b[..n_ff_exp],
                                    &mut st.batch.exp_out_b[..n_embd],
                                    &mut st.act_cache,
                                );
                                let dst = &mut st.batch.op_out_b[tok * n_embd..(tok + 1) * n_embd];
                                for i in 0..n_embd {
                                    dst[i] += w * st.batch.exp_out_b[i];
                                }
                            } else {
                                for (k_idx, &(tok, _)) in st.batch.moe_buckets[e].iter().enumerate() {
                                    st.batch.exp_in_b[k_idx * n_embd..(k_idx + 1) * n_embd]
                                        .copy_from_slice(&st.batch.xb_b[tok * n_embd..(tok + 1) * n_embd]);
                                }
                                matmat(
                                    gate_exps.ggml_type,
                                    wg,
                                    n_ff_exp,
                                    n_embd,
                                    m,
                                    &st.batch.exp_in_b[..m * n_embd],
                                    &mut st.batch.exp_gate_b[..m * n_ff_exp],
                                );
                                matmat(
                                    up_exps.ggml_type,
                                    wu,
                                    n_ff_exp,
                                    n_embd,
                                    m,
                                    &st.batch.exp_in_b[..m * n_embd],
                                    &mut st.batch.exp_up_b[..m * n_ff_exp],
                                );
                                for k_idx in 0..m {
                                    apply_gated_act(
                                        &mut st.batch.exp_gate_b[k_idx * n_ff_exp..(k_idx + 1) * n_ff_exp],
                                        &st.batch.exp_up_b[k_idx * n_ff_exp..(k_idx + 1) * n_ff_exp],
                                        FfnActivation::SiLU,
                                    );
                                }
                                matmat(
                                    down_exps.ggml_type,
                                    wd,
                                    n_embd,
                                    n_ff_exp,
                                    m,
                                    &st.batch.exp_gate_b[..m * n_ff_exp],
                                    &mut st.batch.exp_out_b[..m * n_embd],
                                );
                                for (k_idx, &(tok, w)) in st.batch.moe_buckets[e].iter().enumerate() {
                                    let src = &st.batch.exp_out_b[k_idx * n_embd..(k_idx + 1) * n_embd];
                                    let dst = &mut st.batch.op_out_b[tok * n_embd..(tok + 1) * n_embd];
                                    for i in 0..n_embd {
                                        dst[i] += w * src[i];
                                    }
                                }
                            }
                        }
                    }
                }

                // Post-FFN sandwich norm + residual add
                for t in 0..b {
                    let op_t = &mut st.batch.op_out_b[t * n_embd..(t + 1) * n_embd];
                    if let Some(ref pfn) = layer.post_ffn_norm {
                        rms_norm_inplace(op_t, pfn, cfg.rms_norm_eps);
                    }
                    let x_t = &mut st.batch.x_b[t * n_embd..(t + 1) * n_embd];
                    for i in 0..n_embd {
                        x_t[i] += op_t[i];
                    }
                }
            }

            // Optional tap after final layer (`tl == n_layer`)
            if n_taps > 0 {
                if let Some(ti) = tap_layers.iter().position(|&tl| tl == cfg.n_layer) {
                    if let Some(ref mut tap_buf) = tapped_out {
                        for t in 0..b {
                            let dst_off = ((offset + t) * n_taps + ti) * n_embd;
                            tap_buf[dst_off..dst_off + n_embd]
                                .copy_from_slice(&st.batch.x_b[t * n_embd..(t + 1) * n_embd]);
                        }
                    }
                }
            }

            kv.len = (chunk_start_pos + b).max(kv.len);

            // 3. Final RMSNorm + tied LM head projection
            if compute_all_logits {
                for t in 0..b {
                    rms_norm(
                        &mut st.batch.xb_b[t * n_embd..(t + 1) * n_embd],
                        &st.batch.x_b[t * n_embd..(t + 1) * n_embd],
                        &self.output_norm,
                        cfg.rms_norm_eps,
                    );
                }
                if let Some(ref mut lo) = logits_out {
                    let out_slice =
                        &mut lo[offset * cfg.vocab_size..(offset + b) * cfg.vocab_size];
                    matmat(
                        self.output_weight.ggml_type,
                        slice_matrix(gguf, self.output_weight),
                        self.output_weight.nrows,
                        self.output_weight.ncols,
                        b,
                        &st.batch.xb_b[..b * n_embd],
                        out_slice,
                    );
                }
            } else if is_last_chunk && compute_last_logits {
                let last_x = &st.batch.x_b[(b - 1) * n_embd..b * n_embd];
                rms_norm(&mut st.xb, last_x, &self.output_norm, cfg.rms_norm_eps);
                if let Some(ref mut lo) = logits_out {
                    matvec(
                        self.output_weight.ggml_type,
                        slice_matrix(gguf, self.output_weight),
                        self.output_weight.nrows,
                        self.output_weight.ncols,
                        &st.xb,
                        &mut lo[..cfg.vocab_size],
                        &mut st.act_cache,
                    );
                }
            }

            offset += b;
        }

        Ok(())
    }
}

/// Precompute LFM3 RoPE tables with optional per-frequency divisors from `rope_freqs.weight`.
/// Divisors `>= 1e10` (such as LFM3's `1e30` tail for `partial_rotary_factor = 0.5`) produce
/// exact `freq = 0.0` (`cos = 1.0, sin = 0.0`), leaving those dimensions unrotated.
fn build_lfm3_rope_tables(
    max_ctx: usize,
    rope_dim: usize,
    freq_base: f32,
    rope_freqs: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let half = rope_dim / 2;
    let mut inv_freqs = vec![0.0f32; half];
    for i in 0..half {
        let base_freq = 1.0f32 / freq_base.powf((2 * i) as f32 / rope_dim as f32);
        inv_freqs[i] = match rope_freqs {
            Some(rf) => {
                let div = rf[i];
                if !div.is_finite() || div <= 0.0 || div >= 1e10 {
                    0.0
                } else {
                    base_freq / div
                }
            }
            None => base_freq,
        };
    }

    let mut cos_tbl = vec![0.0f32; max_ctx * half];
    let mut sin_tbl = vec![0.0f32; max_ctx * half];
    for pos in 0..max_ctx {
        let p = pos as f32;
        let row = pos * half;
        for i in 0..half {
            let f = inv_freqs[i];
            if f == 0.0 {
                cos_tbl[row + i] = 1.0;
                sin_tbl[row + i] = 0.0;
            } else {
                let ang = p * f;
                cos_tbl[row + i] = ang.cos();
                sin_tbl[row + i] = ang.sin();
            }
        }
    }
    (cos_tbl, sin_tbl)
}

fn req_matrix_checked(
    gguf: &GgufFile,
    name: &str,
    expected_nrows: usize,
    expected_ncols: usize,
) -> Result<MatrixRef> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| PocketError::MissingTensor(name.to_owned()))?;
    if info.nrows() != expected_nrows || info.ncols() != expected_ncols {
        return Err(PocketError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: format!("[{expected_ncols}, {expected_nrows}]"),
            actual: format!("[{}, {}]", info.ncols(), info.nrows()),
        });
    }
    let bs = info.ggml_type.block_size();
    if expected_ncols % bs != 0 {
        return Err(PocketError::InvalidGguf(format!(
            "tensor '{name}' ncols={expected_ncols} not divisible by {} block size {bs}",
            info.ggml_type.name()
        )));
    }
    let row_bytes = (expected_ncols / bs)
        .checked_mul(info.ggml_type.type_size())
        .ok_or_else(|| PocketError::InvalidGguf(format!("row_bytes overflow in '{name}'")))?;
    let expected_bytes = row_bytes
        .checked_mul(expected_nrows)
        .ok_or_else(|| PocketError::InvalidGguf(format!("byte_len overflow in '{name}'")))?;
    let end = info
        .abs_offset
        .checked_add(expected_bytes)
        .ok_or_else(|| PocketError::InvalidGguf(format!("offset overflow in '{name}'")))?;
    if info.byte_len < expected_bytes || end > gguf.raw_bytes().len() {
        return Err(PocketError::InvalidGguf(format!(
            "tensor '{name}' byte range out of bounds ({end} > {})",
            gguf.raw_bytes().len()
        )));
    }
    Ok(MatrixRef::from_info(info))
}

fn load_vec_checked(gguf: &GgufFile, name: &str, expected_len: usize) -> Result<Vec<f32>> {
    let (info, data) = gguf.require_tensor(name)?;
    let n = info.n_elements();
    if n != expected_len {
        return Err(PocketError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: format!("[{expected_len}]"),
            actual: format!("[{n}]"),
        });
    }
    let mut out = vec![0.0f32; n];
    dequantize_row(info.ggml_type, data, &mut out);
    Ok(out)
}

fn load_opt_vec_checked(
    gguf: &GgufFile,
    name: &str,
    expected_len: usize,
) -> Result<Option<Vec<f32>>> {
    let Some(info) = gguf.tensor_info(name) else {
        return Ok(None);
    };
    let n = info.n_elements();
    if n != expected_len {
        return Err(PocketError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: format!("[{expected_len}]"),
            actual: format!("[{n}]"),
        });
    }
    let data = gguf.tensor_bytes(info);
    let mut out = vec![0.0f32; n];
    dequantize_row(info.ggml_type, data, &mut out);
    Ok(Some(out))
}

#[inline]
fn lfm_uses_q8_0(t: GgmlType) -> bool {
    matches!(t, GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q8_0)
}

#[inline]
fn lfm_uses_q8_k(t: GgmlType) -> bool {
    matches!(
        t,
        GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::IQ2S
            | GgmlType::IQ2XS
            | GgmlType::IQ2XXS
            | GgmlType::IQ3S
            | GgmlType::IQ3XXS
            | GgmlType::IQ4NL
            | GgmlType::IQ4XS
    )
}

/// Exact `Lfm2MoeTopKRouter` routing:
/// - `gating_func == 2`: `probs = sigmoid(logits)`
/// - `gating_func == 1`: `probs = softmax(logits)`
/// - If `exp_probs_b` is present, select top-`k` by `probs + bias`, then gather raw `probs[e]`
/// - Normalize top-`k` weights by `sum + 1e-6` (matching `modeling_lfm2_moe.py` & `llama.cpp`).
fn lfm_route_topk(
    logits: &[f32],
    bias: Option<&[f32]>,
    k: usize,
    gating_func: usize,
    out_idx: &mut [usize],
    out_w: &mut [f32],
) {
    let n = logits.len();
    let mut probs = [0.0f32; 256];
    let probs_slice: &mut [f32] = if n <= 256 {
        &mut probs[..n]
    } else {
        // Fallback rarely hit (LFM2-MoE has 32 experts)
        unreachable!("lfm_route_topk supports up to 256 experts")
    };
    if gating_func == 1 {
        let mut mx = f32::NEG_INFINITY;
        for &v in logits {
            if v > mx {
                mx = v;
            }
        }
        let mut s = 0.0f32;
        for i in 0..n {
            let e = (logits[i] - mx).exp();
            probs_slice[i] = e;
            s += e;
        }
        let inv = 1.0 / s.max(1e-12);
        for p in probs_slice.iter_mut() {
            *p *= inv;
        }
    } else {
        for i in 0..n {
            probs_slice[i] = 1.0 / (1.0 + (-logits[i]).exp());
        }
    }

    let mut sel_scores = [f32::NEG_INFINITY; 32];
    for j in 0..k {
        out_idx[j] = 0;
        sel_scores[j] = f32::NEG_INFINITY;
    }
    for i in 0..n {
        let s = match bias {
            Some(b) => probs_slice[i] + b[i],
            None => probs_slice[i],
        };
        // Insertion sort descending into top-k (deterministic tie-break: smaller expert index wins)
        let mut pos = k;
        while pos > 0 && s > sel_scores[pos - 1] {
            pos -= 1;
        }
        if pos < k {
            for shift in (pos + 1..k).rev() {
                sel_scores[shift] = sel_scores[shift - 1];
                out_idx[shift] = out_idx[shift - 1];
            }
            sel_scores[pos] = s;
            out_idx[pos] = i;
        }
    }
    let mut sum = 0.0f32;
    for j in 0..k {
        let w = probs_slice[out_idx[j]];
        out_w[j] = w;
        sum += w;
    }
    let inv = 1.0 / (sum + 1e-6);
    for j in 0..k {
        out_w[j] *= inv;
    }
}

fn req_expert_bank_checked(
    gguf: &GgufFile,
    name: &str,
    expected_nrows: usize,
    expected_ncols: usize,
    expected_experts: usize,
) -> Result<LfmExpertBank> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| PocketError::MissingTensor(name.to_owned()))?;
    if info.n_dims != 3
        || info.dims[0] as usize != expected_ncols
        || info.dims[1] as usize != expected_nrows
        || info.dims[2] as usize != expected_experts
    {
        return Err(PocketError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: format!("[{expected_ncols}, {expected_nrows}, {expected_experts}]"),
            actual: format!("{:?}", info.dims),
        });
    }
    let bs = info.ggml_type.block_size();
    if expected_ncols % bs != 0 {
        return Err(PocketError::InvalidGguf(format!(
            "expert tensor '{name}' ncols={expected_ncols} not divisible by {} block size {bs}",
            info.ggml_type.name()
        )));
    }
    let row_bytes = (expected_ncols / bs)
        .checked_mul(info.ggml_type.type_size())
        .ok_or_else(|| PocketError::InvalidGguf(format!("row_bytes overflow in '{name}'")))?;
    let expert_bytes = row_bytes
        .checked_mul(expected_nrows)
        .ok_or_else(|| PocketError::InvalidGguf(format!("expert_bytes overflow in '{name}'")))?;
    let total_bytes = expert_bytes
        .checked_mul(expected_experts)
        .ok_or_else(|| PocketError::InvalidGguf(format!("total_bytes overflow in '{name}'")))?;
    let end = info
        .abs_offset
        .checked_add(total_bytes)
        .ok_or_else(|| PocketError::InvalidGguf(format!("offset overflow in '{name}'")))?;
    if info.byte_len < total_bytes || end > gguf.raw_bytes().len() {
        return Err(PocketError::InvalidGguf(format!(
            "expert tensor '{name}' byte range out of bounds ({end} > {})",
            gguf.raw_bytes().len()
        )));
    }
    Ok(LfmExpertBank {
        offset: info.abs_offset,
        ggml_type: info.ggml_type,
        row_bytes,
        expert_bytes,
        total_bytes,
    })
}
