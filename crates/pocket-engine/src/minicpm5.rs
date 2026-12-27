//! Pure-Rust `minicpm5_moe` (MiniCPM5-15B-A2.5B) Sparse MoE Transformer Engine.
//!
//! Verified against upstream `openbmb/MiniCPM5-15B-A2.5B` (`modeling_minicpm5_moe.py`),
//! `openbmb/MiniCPM5-15B-A2.5B-GGUF` (`MiniCPM5-15B-A2.5B-Q4_K_M.gguf`), and
//! `llama.cpp/src/models/minicpm5-moe.cpp`:
//! - 28 layers: leading dense SwiGLU block(s) (`leading_dense_block_count = 1`, `n_ff = 8192`)
//!   followed by sparse MoE + shared expert layers (`160` experts, top-`16`, `n_ff_exp = 512`,
//!   `1` always-active shared expert of width `512`).
//! - 16:1 GQA (`n_head = 32`, `n_head_kv = 2`, `head_dim = 128`, `q_dim = 4096`, `kv_dim = 256`)
//!   with NeoX split-half RoPE (`rope_dim = 128`, `rope_freq_base = 5_000_000.0`).
//! - Gated Attention: `attn_out = GQA(Q, K, V) * sigmoid(attn_gate @ attn_inp)` applied before `wo`.
//! - Auxiliary-loss-free sigmoid router (`expert_gating_func = 2`): top-k selection uses
//!   `sigmoid(logits) + exp_probs_b.bias`, while combination weights gather unbiased `sigmoid(logits)`,
//!   normalize by `sum + 1e-20`, and scale by `expert_weights_scale = 3.66`.
//! - Standard residual / embedding / logit scaling (`1.0`, no muP multipliers) and standard
//!   `KvCache` (`Q8_0` / `F16`) + `KvPrefixSnapshot` support with zero extra recurrent state.

use serde::Serialize;

use crate::error::{PocketError, Result};
use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::model::{KvCache, KvPrefixSnapshot, KvQuantMode};
use crate::quant::{dequantize_row, quantize_row_q8_0, quantize_row_q8_k, BlockQ8K, BlockQ8_0};
use crate::simd::{
    axpy_f32, matmat, matvec, matvec_ffn_gated, matvec_qkv_opt_gate,
    moe_inkling2_down_weighted_sum, moe_swiglu_gate_up, rms_norm, uses_q8_0, uses_q8_k,
    ActivationCache,
};

/// Chunk size for batched prompt prefill / multi-token forward passes.
const CHUNK_B: usize = 16;

/// Expert gating activation function (`minicpm5_moe.expert_gating_func`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum MiniCpm5GatingFunc {
    /// Softmax routing (`expert_gating_func = 1`).
    Softmax = 1,
    /// Sigmoid routing (`expert_gating_func = 2`, default for MiniCPM5-15B-A2.5B).
    Sigmoid = 2,
}

impl MiniCpm5GatingFunc {
    fn from_meta(v: Option<usize>) -> Result<Self> {
        match v {
            None | Some(0) | Some(2) => Ok(Self::Sigmoid),
            Some(1) => Ok(Self::Softmax),
            Some(other) => Err(PocketError::InvalidGguf(format!(
                "unsupported minicpm5_moe.expert_gating_func={other}"
            ))),
        }
    }
}

/// Architecture hyperparameters parsed and validated from a `minicpm5_moe` GGUF header.
#[derive(Debug, Clone, Serialize)]
pub struct MiniCpm5Config {
    pub arch_name: String,
    pub n_layer: usize,
    pub n_layer_dense_lead: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub n_ff_dense: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_expert_shared: usize,
    pub n_ff_shexp: usize,
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32,
    pub expert_gating_func: MiniCpm5GatingFunc,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub max_ctx: usize,
}

impl MiniCpm5Config {
    #[inline]
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    #[inline]
    pub fn attn_scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    #[inline]
    pub fn is_dense_layer(&self, layer_idx: usize) -> bool {
        layer_idx < self.n_layer_dense_lead
    }

    /// Estimated KV-cache RAM in bytes (reflects `Q8_0` default when `head_dim % 32 == 0`, else `F16`).
    pub fn estimated_kv_cache_bytes(&self) -> usize {
        let total = self.n_layer * 2 * self.max_ctx * self.kv_dim();
        let force_f16 = std::env::var("POCKET_KV_F16").ok().as_deref() == Some("1");
        if !force_f16 && self.head_dim > 0 && self.head_dim % 32 == 0 && self.kv_dim() % 32 == 0 {
            total + (total / 32) * std::mem::size_of::<u16>()
        } else {
            total * std::mem::size_of::<u16>()
        }
    }
}

/// Validated zero-copy 2D matrix reference into `GgufFile`'s mmap.
#[derive(Debug, Clone, Copy)]
struct MatrixRef {
    offset: usize,
    byte_len: usize,
    row_bytes: usize,
    ggml_type: GgmlType,
    nrows: usize,
    ncols: usize,
}

impl MatrixRef {
    #[inline]
    fn slice<'a>(&self, gguf: &'a GgufFile) -> &'a [u8] {
        &gguf.raw_bytes()[self.offset..self.offset + self.byte_len]
    }
}

/// Validated zero-copy 3D packed expert bank `[ncols, nrows, n_experts]` in `GgufFile`'s mmap.
#[derive(Debug, Clone, Copy)]
struct ExpertMatrixRef {
    offset: usize,
    byte_len: usize,
    row_bytes: usize,
    expert_bytes: usize,
    ggml_type: GgmlType,
}

impl ExpertMatrixRef {
    #[inline]
    fn slice_all<'a>(&self, gguf: &'a GgufFile) -> &'a [u8] {
        &gguf.raw_bytes()[self.offset..self.offset + self.byte_len]
    }

    #[inline]
    fn slice_expert<'a>(&self, gguf: &'a GgufFile, expert_idx: usize) -> &'a [u8] {
        let start = self.offset + expert_idx * self.expert_bytes;
        &gguf.raw_bytes()[start..start + self.expert_bytes]
    }
}

enum MiniCpm5Ffn {
    Dense {
        w_gate: MatrixRef,
        w_up: MatrixRef,
        w_down: MatrixRef,
    },
    Moe {
        router: MatrixRef,
        exp_probs_b: Option<Vec<f32>>,
        gate_exps: ExpertMatrixRef,
        up_exps: ExpertMatrixRef,
        down_exps: ExpertMatrixRef,
        shexp: Option<(MatrixRef, MatrixRef, MatrixRef)>,
    },
}

struct MiniCpm5Layer {
    attn_norm: Vec<f32>,
    wq: MatrixRef,
    wk: MatrixRef,
    wv: MatrixRef,
    attn_gate: MatrixRef,
    wo: MatrixRef,
    ffn_norm: Vec<f32>,
    ffn: MiniCpm5Ffn,
}

struct MiniCpm5BatchScratch {
    cap_batch: usize,
    x_b: Vec<f32>,
    xb_b: Vec<f32>,
    q_b: Vec<f32>,
    k_b: Vec<f32>,
    v_b: Vec<f32>,
    gate_b: Vec<f32>,
    att_b: Vec<f32>,
    wo_b: Vec<f32>,
    ffn_inp_b: Vec<f32>,
    ffn_normed_b: Vec<f32>,
    dense_gate_b: Vec<f32>,
    dense_up_b: Vec<f32>,
    shexp_gate_b: Vec<f32>,
    shexp_up_b: Vec<f32>,
    shexp_out_b: Vec<f32>,
    router_b: Vec<f32>,
    buckets: Vec<Vec<(usize, f32)>>,
    exp_in: Vec<f32>,
    exp_gate: Vec<f32>,
    exp_up: Vec<f32>,
    exp_out: Vec<f32>,
    moe_out_b: Vec<f32>,
    out_normed_b: Vec<f32>,
}

impl MiniCpm5BatchScratch {
    fn new(cfg: &MiniCpm5Config) -> Self {
        let mut buckets = Vec::with_capacity(cfg.n_expert);
        for _ in 0..cfg.n_expert {
            buckets.push(Vec::with_capacity(4));
        }
        Self {
            cap_batch: 0,
            x_b: Vec::new(),
            xb_b: Vec::new(),
            q_b: Vec::new(),
            k_b: Vec::new(),
            v_b: Vec::new(),
            gate_b: Vec::new(),
            att_b: Vec::new(),
            wo_b: Vec::new(),
            ffn_inp_b: Vec::new(),
            ffn_normed_b: Vec::new(),
            dense_gate_b: Vec::new(),
            dense_up_b: Vec::new(),
            shexp_gate_b: Vec::new(),
            shexp_up_b: Vec::new(),
            shexp_out_b: Vec::new(),
            router_b: Vec::new(),
            buckets,
            exp_in: Vec::new(),
            exp_gate: Vec::new(),
            exp_up: Vec::new(),
            exp_out: Vec::new(),
            moe_out_b: Vec::new(),
            out_normed_b: Vec::new(),
        }
    }

    fn ensure(&mut self, cfg: &MiniCpm5Config, batch: usize) {
        if batch <= self.cap_batch {
            return;
        }
        let n_embd = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        self.cap_batch = batch;
        self.x_b.resize(batch * n_embd, 0.0);
        self.xb_b.resize(batch * n_embd, 0.0);
        self.q_b.resize(batch * q_dim, 0.0);
        self.k_b.resize(batch * kv_dim, 0.0);
        self.v_b.resize(batch * kv_dim, 0.0);
        self.gate_b.resize(batch * q_dim, 0.0);
        self.att_b.resize(batch * q_dim, 0.0);
        self.wo_b.resize(batch * n_embd, 0.0);
        self.ffn_inp_b.resize(batch * n_embd, 0.0);
        self.ffn_normed_b.resize(batch * n_embd, 0.0);
        if cfg.n_layer_dense_lead > 0 {
            self.dense_gate_b.resize(batch * cfg.n_ff_dense, 0.0);
            self.dense_up_b.resize(batch * cfg.n_ff_dense, 0.0);
        }
        if cfg.n_ff_shexp > 0 {
            self.shexp_gate_b.resize(batch * cfg.n_ff_shexp, 0.0);
            self.shexp_up_b.resize(batch * cfg.n_ff_shexp, 0.0);
            self.shexp_out_b.resize(batch * n_embd, 0.0);
        }
        if cfg.n_expert > 0 {
            self.router_b.resize(batch * cfg.n_expert, 0.0);
            self.exp_in.resize(batch * n_embd, 0.0);
            self.exp_gate.resize(batch * cfg.n_ff_exp, 0.0);
            self.exp_up.resize(batch * cfg.n_ff_exp, 0.0);
            self.exp_out.resize(batch * n_embd, 0.0);
            self.moe_out_b.resize(batch * n_embd, 0.0);
        }
        self.out_normed_b.resize(batch * n_embd, 0.0);
    }
}

/// Pre-allocated zero-allocation forward scratchpad for `MiniCpm5Model`.
///
/// MiniCPM5 has no cross-token recurrent state outside `KvCache`; this struct holds only
/// reusable per-step activation buffers so steady-state decode and prefill perform zero heap
/// allocations.
pub struct MiniCpm5State {
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_gate: Vec<f32>,
    att_out: Vec<f32>,
    att_scores: Vec<f32>,
    wo_out: Vec<f32>,
    ffn_inp: Vec<f32>,
    ffn_normed: Vec<f32>,
    dense_hb: Vec<f32>,
    dense_up_tmp: Vec<f32>,
    shexp_hb: Vec<f32>,
    shexp_up_tmp: Vec<f32>,
    shexp_out: Vec<f32>,
    router_logits: Vec<f32>,
    top_idx: Vec<usize>,
    top_sel: Vec<f32>,
    top_w: Vec<f32>,
    expert_act_all: Vec<f32>,
    down_q8_0: Vec<Vec<BlockQ8_0>>,
    down_q8_k: Vec<Vec<BlockQ8K>>,
    moe_sum: Vec<f32>,
    out_normed: Vec<f32>,
    act_cache: ActivationCache,
    batch: MiniCpm5BatchScratch,
}

impl MiniCpm5State {
    pub fn new(cfg: &MiniCpm5Config) -> Self {
        let n_embd = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let k_used = cfg.n_expert_used;
        let n_ff_dense = if cfg.n_layer_dense_lead > 0 {
            cfg.n_ff_dense
        } else {
            0
        };
        let n_ff_shexp = cfg.n_ff_shexp;
        Self {
            x: vec![0.0; n_embd],
            xb: vec![0.0; n_embd],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_gate: vec![0.0; q_dim],
            att_out: vec![0.0; q_dim],
            att_scores: vec![0.0; cfg.max_ctx],
            wo_out: vec![0.0; n_embd],
            ffn_inp: vec![0.0; n_embd],
            ffn_normed: vec![0.0; n_embd],
            dense_hb: vec![0.0; n_ff_dense],
            dense_up_tmp: vec![0.0; n_ff_dense],
            shexp_hb: vec![0.0; n_ff_shexp],
            shexp_up_tmp: vec![0.0; n_ff_shexp],
            shexp_out: vec![0.0; n_embd],
            router_logits: vec![0.0; cfg.n_expert],
            top_idx: vec![0; k_used],
            top_sel: vec![f32::NEG_INFINITY; k_used],
            top_w: vec![0.0; k_used],
            expert_act_all: vec![0.0; k_used * cfg.n_ff_exp],
            down_q8_0: vec![Vec::new(); k_used],
            down_q8_k: vec![Vec::new(); k_used],
            moe_sum: vec![0.0; n_embd],
            out_normed: vec![0.0; n_embd],
            act_cache: ActivationCache::default(),
            batch: MiniCpm5BatchScratch::new(cfg),
        }
    }

    pub fn clear(&mut self) {
        // No cross-token recurrent state to reset; KV cache holds all sequence state.
    }

    pub fn resize_context(&mut self, new_max_ctx: usize) {
        if self.att_scores.len() < new_max_ctx {
            self.att_scores.resize(new_max_ctx, 0.0);
        }
    }
}

/// Pure-Rust zero-copy mmap runtime for MiniCPM5-15B-A2.5B (`minicpm5_moe`).
pub struct MiniCpm5Model {
    pub config: MiniCpm5Config,
    token_embd: MatrixRef,
    output_norm: Vec<f32>,
    output_weight: MatrixRef,
    layers: Vec<MiniCpm5Layer>,
    /// Precomputed NeoX RoPE cos/sin tables: `[max_ctx * (rope_dim / 2)]`.
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

impl MiniCpm5Model {
    /// Load and strictly validate a `minicpm5_moe` GGUF model directly over zero-copy mmap.
    pub fn from_gguf(gguf: &GgufFile, ctx_override: Option<usize>) -> Result<Self> {
        let arch = gguf.meta_str("general.architecture").unwrap_or("");
        if arch != "minicpm5_moe" {
            return Err(PocketError::UnsupportedArch(arch.to_owned()));
        }
        let k = |suffix: &str| format!("{arch}.{suffix}");

        let n_layer = gguf
            .meta_usize(&k("block_count"))
            .ok_or_else(|| PocketError::MissingMetadata(k("block_count")))?;
        let n_embd = gguf
            .meta_usize(&k("embedding_length"))
            .ok_or_else(|| PocketError::MissingMetadata(k("embedding_length")))?;
        let n_head = gguf
            .meta_usize_or_first(&k("attention.head_count"))
            .ok_or_else(|| PocketError::MissingMetadata(k("attention.head_count")))?;
        let n_head_kv = gguf
            .meta_usize_or_first(&k("attention.head_count_kv"))
            .unwrap_or(n_head);
        let key_len = gguf
            .meta_usize(&k("attention.key_length"))
            .unwrap_or_else(|| if n_head > 0 { n_embd / n_head } else { 0 });
        let val_len = gguf
            .meta_usize(&k("attention.value_length"))
            .unwrap_or(key_len);
        if key_len != val_len {
            return Err(PocketError::InvalidGguf(format!(
                "minicpm5_moe requires equal key_length ({key_len}) and value_length ({val_len})"
            )));
        }
        let head_dim = key_len;

        let rope_dim = gguf
            .meta_usize(&k("rope.dimension_count"))
            .unwrap_or(head_dim);
        let rope_freq_base = gguf.meta_f32(&k("rope.freq_base")).unwrap_or(5_000_000.0);
        let rope_scaling_factor = gguf
            .meta_f32(&k("rope.scaling.factor"))
            .unwrap_or(1.0)
            .max(1e-6);
        let rope_freq_scale = 1.0 / rope_scaling_factor;
        let rms_norm_eps = gguf
            .meta_f32(&k("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);

        let n_layer_dense_lead = gguf
            .meta_usize(&k("leading_dense_block_count"))
            .unwrap_or(1);
        let n_ff_dense = gguf
            .meta_usize_or_first(&k("feed_forward_length"))
            .unwrap_or(0);
        let n_expert = gguf.meta_usize(&k("expert_count")).unwrap_or(0);
        let n_expert_used = gguf.meta_usize(&k("expert_used_count")).unwrap_or(0);
        let n_ff_exp = gguf
            .meta_usize_or_first(&k("expert_feed_forward_length"))
            .unwrap_or(0);
        let n_expert_shared = gguf.meta_usize(&k("expert_shared_count")).unwrap_or(0);
        let n_ff_shexp = n_ff_exp.checked_mul(n_expert_shared).ok_or_else(|| {
            PocketError::InvalidGguf("expert_feed_forward_length * expert_shared_count overflow".into())
        })?;
        let expert_weights_norm = gguf.meta_bool(&k("expert_weights_norm")).unwrap_or(true);
        let expert_weights_scale = gguf.meta_f32(&k("expert_weights_scale")).unwrap_or(1.0);
        let expert_gating_func =
            MiniCpm5GatingFunc::from_meta(gguf.meta_usize(&k("expert_gating_func")))?;

        // Validate core structural invariants before indexing any tensors.
        if n_layer == 0 || n_embd == 0 || n_head == 0 || n_head_kv == 0 || head_dim == 0 {
            return Err(PocketError::InvalidGguf(format!(
                "invalid minicpm5_moe dimensions: n_layer={n_layer} n_embd={n_embd} n_head={n_head} n_head_kv={n_head_kv} head_dim={head_dim}"
            )));
        }
        if n_head % n_head_kv != 0 {
            return Err(PocketError::InvalidGguf(format!(
                "minicpm5_moe head_count ({n_head}) must be divisible by head_count_kv ({n_head_kv})"
            )));
        }
        if rope_dim == 0 || rope_dim > head_dim || rope_dim % 2 != 0 {
            return Err(PocketError::InvalidGguf(format!(
                "invalid minicpm5_moe rope_dim={rope_dim} for head_dim={head_dim}"
            )));
        }
        if n_layer_dense_lead > n_layer {
            return Err(PocketError::InvalidGguf(format!(
                "leading_dense_block_count ({n_layer_dense_lead}) exceeds block_count ({n_layer})"
            )));
        }
        if n_layer_dense_lead > 0 && n_ff_dense == 0 {
            return Err(PocketError::MissingMetadata(k("feed_forward_length")));
        }
        let has_moe = n_layer_dense_lead < n_layer;
        if has_moe {
            if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert || n_ff_exp == 0 {
                return Err(PocketError::InvalidGguf(format!(
                    "invalid minicpm5_moe MoE config: n_expert={n_expert} n_expert_used={n_expert_used} n_ff_exp={n_ff_exp}"
                )));
            }
        }
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 || !rope_freq_base.is_finite() || rope_freq_base <= 0.0 {
            return Err(PocketError::InvalidGguf(format!(
                "invalid minicpm5_moe numeric params: rms_norm_eps={rms_norm_eps} rope_freq_base={rope_freq_base}"
            )));
        }

        let q_dim = n_head
            .checked_mul(head_dim)
            .ok_or_else(|| PocketError::InvalidGguf("q_dim overflow".into()))?;
        let kv_dim = n_head_kv
            .checked_mul(head_dim)
            .ok_or_else(|| PocketError::InvalidGguf("kv_dim overflow".into()))?;

        let embd_info = gguf
            .tensor_info("token_embd.weight")
            .ok_or_else(|| PocketError::MissingTensor("token_embd.weight".into()))?;
        let vocab_size = embd_info.nrows();
        if vocab_size == 0 {
            return Err(PocketError::InvalidGguf(
                "token_embd.weight has zero vocab rows".into(),
            ));
        }

        let trained_ctx = gguf.meta_usize(&k("context_length")).unwrap_or(4096);
        let max_ctx = ctx_override
            .unwrap_or_else(|| trained_ctx.min(4096))
            .max(64);

        let config = MiniCpm5Config {
            arch_name: arch.to_owned(),
            n_layer,
            n_layer_dense_lead,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            rope_freq_base,
            rope_freq_scale,
            n_ff_dense,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_expert_shared,
            n_ff_shexp,
            expert_weights_norm,
            expert_weights_scale,
            expert_gating_func,
            rms_norm_eps,
            vocab_size,
            max_ctx,
        };

        let token_embd = require_matrix(gguf, "token_embd.weight", n_embd, vocab_size)?;
        let output_norm = load_vec_1d(gguf, "output_norm.weight", n_embd)?;
        let output_weight = if gguf.tensor_info("output.weight").is_some() {
            require_matrix(gguf, "output.weight", n_embd, vocab_size)?
        } else {
            token_embd
        };

        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let attn_norm = load_vec_1d(gguf, &format!("blk.{i}.attn_norm.weight"), n_embd)?;
            let wq = require_matrix(gguf, &format!("blk.{i}.attn_q.weight"), n_embd, q_dim)?;
            let wk = require_matrix(gguf, &format!("blk.{i}.attn_k.weight"), n_embd, kv_dim)?;
            let wv = require_matrix(gguf, &format!("blk.{i}.attn_v.weight"), n_embd, kv_dim)?;
            let attn_gate =
                require_matrix(gguf, &format!("blk.{i}.attn_gate.weight"), n_embd, q_dim)?;
            let wo = require_matrix(gguf, &format!("blk.{i}.attn_output.weight"), q_dim, n_embd)?;
            let ffn_norm = load_vec_1d(gguf, &format!("blk.{i}.ffn_norm.weight"), n_embd)?;

            let ffn = if i < n_layer_dense_lead {
                let w_gate =
                    require_matrix(gguf, &format!("blk.{i}.ffn_gate.weight"), n_embd, n_ff_dense)?;
                let w_up =
                    require_matrix(gguf, &format!("blk.{i}.ffn_up.weight"), n_embd, n_ff_dense)?;
                let w_down =
                    require_matrix(gguf, &format!("blk.{i}.ffn_down.weight"), n_ff_dense, n_embd)?;
                MiniCpm5Ffn::Dense {
                    w_gate,
                    w_up,
                    w_down,
                }
            } else {
                let router =
                    require_matrix(gguf, &format!("blk.{i}.ffn_gate_inp.weight"), n_embd, n_expert)?;
                let bias_name = format!("blk.{i}.exp_probs_b.bias");
                let exp_probs_b = if gguf.tensor_info(&bias_name).is_some() {
                    Some(load_vec_1d(gguf, &bias_name, n_expert)?)
                } else {
                    None
                };
                let gate_exps = require_expert_3d(
                    gguf,
                    &format!("blk.{i}.ffn_gate_exps.weight"),
                    n_embd,
                    n_ff_exp,
                    n_expert,
                )?;
                let up_exps = require_expert_3d(
                    gguf,
                    &format!("blk.{i}.ffn_up_exps.weight"),
                    n_embd,
                    n_ff_exp,
                    n_expert,
                )?;
                let down_exps = require_expert_3d(
                    gguf,
                    &format!("blk.{i}.ffn_down_exps.weight"),
                    n_ff_exp,
                    n_embd,
                    n_expert,
                )?;
                let shexp = if n_ff_shexp > 0 {
                    let sg = require_matrix(
                        gguf,
                        &format!("blk.{i}.ffn_gate_shexp.weight"),
                        n_embd,
                        n_ff_shexp,
                    )?;
                    let su = require_matrix(
                        gguf,
                        &format!("blk.{i}.ffn_up_shexp.weight"),
                        n_embd,
                        n_ff_shexp,
                    )?;
                    let sd = require_matrix(
                        gguf,
                        &format!("blk.{i}.ffn_down_shexp.weight"),
                        n_ff_shexp,
                        n_embd,
                    )?;
                    Some((sg, su, sd))
                } else {
                    None
                };
                MiniCpm5Ffn::Moe {
                    router,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shexp,
                }
            };

            layers.push(MiniCpm5Layer {
                attn_norm,
                wq,
                wk,
                wv,
                attn_gate,
                wo,
                ffn_norm,
                ffn,
            });
        }

        // Tiered madvise hints for mobile RAM budgets on 9 GiB sparse MoE:
        // - `MADV_RANDOM` on 130k-vocab `token_embd` (single-row lookup per token)
        // - `MADV_WILLNEED` on compact always-hot dense projections, routers, shared experts, and lm_head
        // - Leave 3D routed expert banks (`MADV_NORMAL`) for demand-paged UFS/NVMe streaming.
        gguf.advise_random_range(token_embd.offset, token_embd.byte_len);
        for l in &layers {
            gguf.advise_willneed_range(l.wq.offset, l.wq.byte_len);
            gguf.advise_willneed_range(l.wk.offset, l.wk.byte_len);
            gguf.advise_willneed_range(l.wv.offset, l.wv.byte_len);
            gguf.advise_willneed_range(l.attn_gate.offset, l.attn_gate.byte_len);
            gguf.advise_willneed_range(l.wo.offset, l.wo.byte_len);
            match &l.ffn {
                MiniCpm5Ffn::Dense {
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    gguf.advise_willneed_range(w_gate.offset, w_gate.byte_len);
                    gguf.advise_willneed_range(w_up.offset, w_up.byte_len);
                    gguf.advise_willneed_range(w_down.offset, w_down.byte_len);
                }
                MiniCpm5Ffn::Moe { router, shexp, .. } => {
                    gguf.advise_willneed_range(router.offset, router.byte_len);
                    if let Some((sg, su, sd)) = shexp {
                        gguf.advise_willneed_range(sg.offset, sg.byte_len);
                        gguf.advise_willneed_range(su.offset, su.byte_len);
                        gguf.advise_willneed_range(sd.offset, sd.byte_len);
                    }
                }
            }
        }
        gguf.advise_willneed_range(output_weight.offset, output_weight.byte_len);

        let (rope_cos, rope_sin) = build_rope_tables(
            config.max_ctx,
            config.rope_dim,
            config.rope_freq_base,
            config.rope_freq_scale,
        );

        Ok(Self {
            config,
            token_embd,
            output_norm,
            output_weight,
            layers,
            rope_cos,
            rope_sin,
        })
    }

    #[inline]
    pub fn info(&self) -> &MiniCpm5Config {
        &self.config
    }

    pub fn resize_context(&mut self, new_max_ctx: usize) {
        let max_ctx = new_max_ctx.clamp(64, 32768);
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
    }

    /// Allocate a `KvCache` sized for this model (uses `Q8_0` when `head_dim % 32 == 0`, else `F16`).
    pub fn new_kv_cache(&self) -> KvCache {
        KvCache::new_checked(
            self.config.n_layer,
            self.config.max_ctx,
            self.config.kv_dim(),
            self.config.head_dim,
        )
    }

    /// Allocate a `KvCache` with an explicit storage precision (`KvQuantMode::Q8_0` or `F16`).
    pub fn new_kv_cache_with_mode(&self, mode: KvQuantMode) -> KvCache {
        KvCache::with_mode_checked(
            self.config.n_layer,
            self.config.max_ctx,
            self.config.kv_dim(),
            self.config.head_dim,
            mode,
        )
    }

    /// Allocate a reusable zero-alloc forward scratchpad for this model.
    pub fn new_state(&self) -> MiniCpm5State {
        MiniCpm5State::new(&self.config)
    }

    #[inline]
    pub fn kv_cache_bytes(&self, kv: &KvCache) -> usize {
        kv.byte_size()
    }

    #[inline]
    pub fn current_pos(&self, kv: &KvCache) -> usize {
        kv.len
    }

    #[inline]
    pub fn reset_kv(&self, kv: &mut KvCache) {
        kv.clear();
    }

    #[inline]
    pub fn snapshot_prefix(&self, kv: &KvCache, prefix_len: usize) -> Option<KvPrefixSnapshot> {
        kv.snapshot_prefix(prefix_len)
    }

    #[inline]
    pub fn restore_prefix(&self, kv: &mut KvCache, snap: &KvPrefixSnapshot) -> bool {
        kv.restore_prefix(snap)
    }

    /// Dequantize a single token row directly from the mmap'd `token_embd.weight`.
    #[inline]
    pub fn embed_token_raw(&self, gguf: &GgufFile, token_id: u32, dst: &mut [f32]) {
        let tid = (token_id as usize).min(self.token_embd.nrows.saturating_sub(1));
        let off = self.token_embd.offset + tid * self.token_embd.row_bytes;
        dequantize_row(
            self.token_embd.ggml_type,
            &gguf.raw_bytes()[off..off + self.token_embd.row_bytes],
            dst,
        );
    }

    /// Execute one single-token decode step at `pos`, updating `kv` and optionally writing
    /// `[vocab_size]` logits into `logits_out`. Zero steady-state heap allocations.
    pub fn forward_token(
        &self,
        gguf: &GgufFile,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        st: &mut MiniCpm5State,
        logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let cfg = &self.config;
        if pos >= cfg.max_ctx {
            return Err(PocketError::ContextExceeded {
                pos,
                max_ctx: cfg.max_ctx,
            });
        }
        if kv.n_layers() < cfg.n_layer {
            return Err(PocketError::Engine(format!(
                "KV cache layer count {} < model n_layer {}",
                kv.n_layers(),
                cfg.n_layer
            )));
        }
        if let Some(ref lo) = logits_out {
            if lo.len() < cfg.vocab_size {
                return Err(PocketError::ShapeMismatch {
                    tensor: "logits_out".into(),
                    expected: format!(">= {}", cfg.vocab_size),
                    actual: lo.len().to_string(),
                });
            }
        }
        st.resize_context(cfg.max_ctx);

        let n_embd = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let half_rope = cfg.rope_dim / 2;
        let cos_row = &self.rope_cos[pos * half_rope..(pos + 1) * half_rope];
        let sin_row = &self.rope_sin[pos * half_rope..(pos + 1) * half_rope];
        let heads_per_kv = cfg.n_head / cfg.n_head_kv;
        let attn_scale = cfg.attn_scale();

        // 1. Token embedding lookup (scale = 1.0, no embedding norm)
        self.embed_token_raw(gguf, token_id, &mut st.x);

        // 2. 28 decoder layers (dense layer 0 + 27 MoE+shared layers)
        for (l, layer) in self.layers.iter().enumerate() {
            st.ffn_inp.copy_from_slice(&st.x);
            rms_norm(&mut st.xb, &st.x, &layer.attn_norm, cfg.rms_norm_eps);

            // Fused Q + K + V + attn_gate projection in ONE thread-pool barrier
            matvec_qkv_opt_gate(
                layer.wq.ggml_type,
                layer.wq.slice(gguf),
                layer.wq.nrows,
                layer.wk.ggml_type,
                layer.wk.slice(gguf),
                layer.wk.nrows,
                layer.wv.ggml_type,
                layer.wv.slice(gguf),
                layer.wv.nrows,
                Some((
                    layer.attn_gate.ggml_type,
                    layer.attn_gate.slice(gguf),
                    &mut st.attn_gate[..q_dim],
                )),
                n_embd,
                &st.xb,
                &mut st.q[..q_dim],
                &mut st.k[..kv_dim],
                &mut st.v[..kv_dim],
                &mut st.act_cache,
            );

            // NeoX split-half RoPE on Q and K, then write K/V to cache
            apply_rope_neox(&mut st.q, cfg.n_head, cfg.head_dim, cfg.rope_dim, cos_row, sin_row);
            apply_rope_neox(&mut st.k, cfg.n_head_kv, cfg.head_dim, cfg.rope_dim, cos_row, sin_row);
            kv.write_kv(l, pos, &st.k, &st.v);

            // Causal GQA attention
            let seq_len = pos + 1;
            st.att_out.fill(0.0);
            for h in 0..cfg.n_head {
                let kv_h = h / heads_per_kv;
                let q_head = &st.q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                let mut max_score = f32::NEG_INFINITY;
                for step in 0..seq_len {
                    let sc = kv.dot_k_head(l, step, kv_h, cfg.head_dim, q_head) * attn_scale;
                    st.att_scores[step] = sc;
                    if sc > max_score {
                        max_score = sc;
                    }
                }
                let mut sum_exp = 0.0f32;
                for step in 0..seq_len {
                    let e = (st.att_scores[step] - max_score).exp();
                    st.att_scores[step] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-12);
                let out_head = &mut st.att_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                for step in 0..seq_len {
                    let w = st.att_scores[step] * inv_sum;
                    kv.axpy_v_head(l, step, kv_h, cfg.head_dim, out_head, w);
                }
            }

            // Gated attention BEFORE o_proj: attn_out *= sigmoid(attn_gate)
            for i in 0..q_dim {
                st.att_out[i] *= sigmoid(st.attn_gate[i]);
            }

            // Output projection + attention residual
            matvec(
                layer.wo.ggml_type,
                layer.wo.slice(gguf),
                layer.wo.nrows,
                layer.wo.ncols,
                &st.att_out,
                &mut st.wo_out,
                &mut st.act_cache,
            );
            for i in 0..n_embd {
                st.ffn_inp[i] += st.wo_out[i];
            }

            // Pre-FFN RMSNorm
            rms_norm(&mut st.ffn_normed, &st.ffn_inp, &layer.ffn_norm, cfg.rms_norm_eps);

            // Dense SwiGLU or Sparse MoE + Shared Expert
            match &layer.ffn {
                MiniCpm5Ffn::Dense {
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    eval_swiglu_single(
                        gguf,
                        *w_gate,
                        *w_up,
                        &st.ffn_normed,
                        &mut st.dense_hb,
                        &mut st.dense_up_tmp,
                        &mut st.act_cache,
                    );
                    matvec(
                        w_down.ggml_type,
                        w_down.slice(gguf),
                        w_down.nrows,
                        w_down.ncols,
                        &st.dense_hb,
                        &mut st.wo_out,
                        &mut st.act_cache,
                    );
                    for i in 0..n_embd {
                        st.x[i] = st.ffn_inp[i] + st.wo_out[i];
                    }
                }
                MiniCpm5Ffn::Moe {
                    router,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shexp,
                } => {
                    // 1. Router logits + top-k selection
                    matvec(
                        router.ggml_type,
                        router.slice(gguf),
                        router.nrows,
                        router.ncols,
                        &st.ffn_normed,
                        &mut st.router_logits,
                        &mut st.act_cache,
                    );
                    let k_used = cfg.n_expert_used;
                    route_topk(
                        &st.router_logits,
                        exp_probs_b.as_deref(),
                        k_used,
                        cfg.expert_gating_func,
                        cfg.expert_weights_norm,
                        cfg.expert_weights_scale,
                        &mut st.top_idx[..k_used],
                        &mut st.top_sel[..k_used],
                        &mut st.top_w[..k_used],
                    );

                    // 2. Routed experts pass 1: fused gate + up + SiLU across ALL `k_used` experts
                    // in ONE thread-pool barrier + ONE activation quantization (eliminates 405 barriers/tok!)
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
                        &st.ffn_normed,
                        &mut st.act_cache,
                        &mut st.expert_act_all[..k_used * n_ff_exp],
                    );

                    // 3. Routed experts pass 2: fused weighted down-projection sum in ONE barrier
                    if uses_q8_0(down_exps.ggml_type) {
                        for j in 0..k_used {
                            quantize_row_q8_0(
                                &st.expert_act_all[j * n_ff_exp..(j + 1) * n_ff_exp],
                                &mut st.down_q8_0[j],
                            );
                        }
                    } else if uses_q8_k(down_exps.ggml_type) {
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
                        &mut st.moe_sum,
                    );

                    // 4. Shared expert (always active) + residual
                    if let Some((sg, su, sd)) = shexp {
                        eval_swiglu_single(
                            gguf,
                            *sg,
                            *su,
                            &st.ffn_normed,
                            &mut st.shexp_hb,
                            &mut st.shexp_up_tmp,
                            &mut st.act_cache,
                        );
                        matvec(
                            sd.ggml_type,
                            sd.slice(gguf),
                            sd.nrows,
                            sd.ncols,
                            &st.shexp_hb,
                            &mut st.shexp_out,
                            &mut st.act_cache,
                        );
                        for i in 0..n_embd {
                            st.x[i] = st.ffn_inp[i] + st.moe_sum[i] + st.shexp_out[i];
                        }
                    } else {
                        for i in 0..n_embd {
                            st.x[i] = st.ffn_inp[i] + st.moe_sum[i];
                        }
                    }
                }
            }
        }

        kv.len = (pos + 1).max(kv.len);

        // 3. Final RMSNorm + LM head
        if let Some(logits) = logits_out {
            rms_norm(&mut st.out_normed, &st.x, &self.output_norm, cfg.rms_norm_eps);
            matvec(
                self.output_weight.ggml_type,
                self.output_weight.slice(gguf),
                self.output_weight.nrows,
                self.output_weight.ncols,
                &st.out_normed,
                &mut logits[..cfg.vocab_size],
                &mut st.act_cache,
            );
        }

        Ok(())
    }

    /// Batched forward pass for fast prompt prefill: streams dense weights once per `CHUNK_B`
    /// tokens via `matmat` and groups active MoE experts by `expert_id` so each active expert
    /// matrix is loaded ONCE per chunk across all routed tokens.
    ///
    /// When `logits_out` is `Some(buf)`, computes `[vocab_size]` logits for the **last** token.
    pub fn forward_batch(
        &self,
        gguf: &GgufFile,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        st: &mut MiniCpm5State,
        logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() == 1 {
            return self.forward_token(gguf, tokens[0], start_pos, kv, st, logits_out);
        }
        self.forward_batch_internal(gguf, tokens, start_pos, kv, st, logits_out, None)
    }

    /// Batched forward pass computing logits for **every** token in `tokens`
    /// (`all_logits_out` must have length `>= tokens.len() * vocab_size`).
    pub fn forward_batch_logits(
        &self,
        gguf: &GgufFile,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        st: &mut MiniCpm5State,
        all_logits_out: &mut [f32],
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let need = tokens
            .len()
            .checked_mul(self.config.vocab_size)
            .ok_or_else(|| PocketError::Engine("all_logits_out size overflow".into()))?;
        if all_logits_out.len() < need {
            return Err(PocketError::ShapeMismatch {
                tensor: "all_logits_out".into(),
                expected: format!(">= {need}"),
                actual: all_logits_out.len().to_string(),
            });
        }
        if tokens.len() == 1 {
            return self.forward_token(
                gguf,
                tokens[0],
                start_pos,
                kv,
                st,
                Some(&mut all_logits_out[..self.config.vocab_size]),
            );
        }
        self.forward_batch_internal(
            gguf,
            tokens,
            start_pos,
            kv,
            st,
            None,
            Some(&mut all_logits_out[..need]),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batch_internal(
        &self,
        gguf: &GgufFile,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        st: &mut MiniCpm5State,
        mut last_logits_out: Option<&mut [f32]>,
        mut all_logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let cfg = &self.config;
        let end_pos = start_pos
            .checked_add(tokens.len())
            .ok_or_else(|| PocketError::Engine("position overflow".into()))?;
        if end_pos > cfg.max_ctx {
            return Err(PocketError::ContextExceeded {
                pos: end_pos - 1,
                max_ctx: cfg.max_ctx,
            });
        }
        if kv.n_layers() < cfg.n_layer {
            return Err(PocketError::Engine(format!(
                "KV cache layer count {} < model n_layer {}",
                kv.n_layers(),
                cfg.n_layer
            )));
        }
        if let Some(ref lo) = last_logits_out {
            if lo.len() < cfg.vocab_size {
                return Err(PocketError::ShapeMismatch {
                    tensor: "logits_out".into(),
                    expected: format!(">= {}", cfg.vocab_size),
                    actual: lo.len().to_string(),
                });
            }
        }

        let max_b = tokens.len().min(CHUNK_B);
        st.resize_context(cfg.max_ctx);
        st.batch.ensure(cfg, max_b);

        let n_embd = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let half_rope = cfg.rope_dim / 2;
        let heads_per_kv = cfg.n_head / cfg.n_head_kv;
        let attn_scale = cfg.attn_scale();

        let mut offset = 0usize;
        while offset < tokens.len() {
            let b = (tokens.len() - offset).min(CHUNK_B);
            let chunk_start = start_pos + offset;
            let is_last_chunk = offset + b == tokens.len();

            let bn = b * n_embd;
            let bq = b * q_dim;
            let bkv = b * kv_dim;

            // 1. Embed `b` tokens
            for t in 0..b {
                self.embed_token_raw(
                    gguf,
                    tokens[offset + t],
                    &mut st.batch.x_b[t * n_embd..(t + 1) * n_embd],
                );
            }

            // 2. Transformer layers
            for (l, layer) in self.layers.iter().enumerate() {
                st.batch.ffn_inp_b[..bn].copy_from_slice(&st.batch.x_b[..bn]);
                for t in 0..b {
                    rms_norm(
                        &mut st.batch.xb_b[t * n_embd..(t + 1) * n_embd],
                        &st.batch.x_b[t * n_embd..(t + 1) * n_embd],
                        &layer.attn_norm,
                        cfg.rms_norm_eps,
                    );
                }

                // Batched Q, K, V, attn_gate projections via `matmat`
                let xb_sl = &st.batch.xb_b[..bn];
                matmat(
                    layer.wq.ggml_type,
                    layer.wq.slice(gguf),
                    layer.wq.nrows,
                    layer.wq.ncols,
                    b,
                    xb_sl,
                    &mut st.batch.q_b[..bq],
                );
                matmat(
                    layer.wk.ggml_type,
                    layer.wk.slice(gguf),
                    layer.wk.nrows,
                    layer.wk.ncols,
                    b,
                    xb_sl,
                    &mut st.batch.k_b[..bkv],
                );
                matmat(
                    layer.wv.ggml_type,
                    layer.wv.slice(gguf),
                    layer.wv.nrows,
                    layer.wv.ncols,
                    b,
                    xb_sl,
                    &mut st.batch.v_b[..bkv],
                );
                matmat(
                    layer.attn_gate.ggml_type,
                    layer.attn_gate.slice(gguf),
                    layer.attn_gate.nrows,
                    layer.attn_gate.ncols,
                    b,
                    xb_sl,
                    &mut st.batch.gate_b[..bq],
                );

                // Per-token NeoX RoPE + KV write
                for t in 0..b {
                    let pos = chunk_start + t;
                    let cos_row = &self.rope_cos[pos * half_rope..(pos + 1) * half_rope];
                    let sin_row = &self.rope_sin[pos * half_rope..(pos + 1) * half_rope];
                    let q_t = &mut st.batch.q_b[t * q_dim..(t + 1) * q_dim];
                    let k_t = &mut st.batch.k_b[t * kv_dim..(t + 1) * kv_dim];
                    let v_t = &st.batch.v_b[t * kv_dim..(t + 1) * kv_dim];
                    apply_rope_neox(q_t, cfg.n_head, cfg.head_dim, cfg.rope_dim, cos_row, sin_row);
                    apply_rope_neox(k_t, cfg.n_head_kv, cfg.head_dim, cfg.rope_dim, cos_row, sin_row);
                    kv.write_kv(l, pos, k_t, v_t);
                }

                // Causal GQA attention
                st.batch.att_b[..bq].fill(0.0);
                for t in 0..b {
                    let pos = chunk_start + t;
                    let seq_len = pos + 1;
                    let q_t = &st.batch.q_b[t * q_dim..(t + 1) * q_dim];
                    let att_t = &mut st.batch.att_b[t * q_dim..(t + 1) * q_dim];
                    for h in 0..cfg.n_head {
                        let kv_h = h / heads_per_kv;
                        let q_head = &q_t[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                        let mut max_score = f32::NEG_INFINITY;
                        for step in 0..seq_len {
                            let sc =
                                kv.dot_k_head(l, step, kv_h, cfg.head_dim, q_head) * attn_scale;
                            st.att_scores[step] = sc;
                            if sc > max_score {
                                max_score = sc;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for step in 0..seq_len {
                            let e = (st.att_scores[step] - max_score).exp();
                            st.att_scores[step] = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp.max(1e-12);
                        let out_head = &mut att_t[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                        for step in 0..seq_len {
                            let w = st.att_scores[step] * inv_sum;
                            kv.axpy_v_head(l, step, kv_h, cfg.head_dim, out_head, w);
                        }
                    }
                }

                // Gated attention BEFORE o_proj: att_b *= sigmoid(gate_b)
                for i in 0..bq {
                    st.batch.att_b[i] *= sigmoid(st.batch.gate_b[i]);
                }

                // Output projection + attention residual + pre-FFN RMSNorm
                matmat(
                    layer.wo.ggml_type,
                    layer.wo.slice(gguf),
                    layer.wo.nrows,
                    layer.wo.ncols,
                    b,
                    &st.batch.att_b[..bq],
                    &mut st.batch.wo_b[..bn],
                );
                for i in 0..bn {
                    st.batch.ffn_inp_b[i] += st.batch.wo_b[i];
                }
                for t in 0..b {
                    rms_norm(
                        &mut st.batch.ffn_normed_b[t * n_embd..(t + 1) * n_embd],
                        &st.batch.ffn_inp_b[t * n_embd..(t + 1) * n_embd],
                        &layer.ffn_norm,
                        cfg.rms_norm_eps,
                    );
                }

                // Dense FFN or Grouped Sparse MoE + Shared Expert
                match &layer.ffn {
                    MiniCpm5Ffn::Dense {
                        w_gate,
                        w_up,
                        w_down,
                    } => {
                        let bff = b * cfg.n_ff_dense;
                        let fn_sl = &st.batch.ffn_normed_b[..bn];
                        matmat(
                            w_gate.ggml_type,
                            w_gate.slice(gguf),
                            w_gate.nrows,
                            w_gate.ncols,
                            b,
                            fn_sl,
                            &mut st.batch.dense_gate_b[..bff],
                        );
                        matmat(
                            w_up.ggml_type,
                            w_up.slice(gguf),
                            w_up.nrows,
                            w_up.ncols,
                            b,
                            fn_sl,
                            &mut st.batch.dense_up_b[..bff],
                        );
                        apply_silu_mul_inplace(
                            &mut st.batch.dense_gate_b[..bff],
                            &st.batch.dense_up_b[..bff],
                        );
                        matmat(
                            w_down.ggml_type,
                            w_down.slice(gguf),
                            w_down.nrows,
                            w_down.ncols,
                            b,
                            &st.batch.dense_gate_b[..bff],
                            &mut st.batch.wo_b[..bn],
                        );
                        for i in 0..bn {
                            st.batch.x_b[i] = st.batch.ffn_inp_b[i] + st.batch.wo_b[i];
                        }
                    }
                    MiniCpm5Ffn::Moe {
                        router,
                        exp_probs_b,
                        gate_exps,
                        up_exps,
                        down_exps,
                        shexp,
                    } => {
                        let bexp = b * cfg.n_expert;
                        matmat(
                            router.ggml_type,
                            router.slice(gguf),
                            router.nrows,
                            router.ncols,
                            b,
                            &st.batch.ffn_normed_b[..bn],
                            &mut st.batch.router_b[..bexp],
                        );

                        // Bucket tokens by expert_id so each active expert matrix is loaded ONCE per chunk
                        for bkt in st.batch.buckets.iter_mut() {
                            bkt.clear();
                        }
                        let k_used = cfg.n_expert_used;
                        for t in 0..b {
                            let rl = &st.batch.router_b[t * cfg.n_expert..(t + 1) * cfg.n_expert];
                            route_topk(
                                rl,
                                exp_probs_b.as_deref(),
                                k_used,
                                cfg.expert_gating_func,
                                cfg.expert_weights_norm,
                                cfg.expert_weights_scale,
                                &mut st.top_idx[..k_used],
                                &mut st.top_sel[..k_used],
                                &mut st.top_w[..k_used],
                            );
                            for j in 0..k_used {
                                st.batch.buckets[st.top_idx[j]].push((t, st.top_w[j]));
                            }
                        }

                        // Execute active experts in deterministic ascending expert_id order
                        let n_ff_exp = cfg.n_ff_exp;
                        st.batch.moe_out_b[..bn].fill(0.0);
                        for e in 0..cfg.n_expert {
                            let m = st.batch.buckets[e].len();
                            if m == 0 {
                                continue;
                            }
                            let wg = gate_exps.slice_expert(gguf, e);
                            let wu = up_exps.slice_expert(gguf, e);
                            let wd = down_exps.slice_expert(gguf, e);
                            if m == 1 {
                                let (tok, w) = st.batch.buckets[e][0];
                                let x_tok = &st.batch.ffn_normed_b[tok * n_embd..(tok + 1) * n_embd];
                                eval_swiglu_slices(
                                    gate_exps.ggml_type,
                                    wg,
                                    up_exps.ggml_type,
                                    wu,
                                    n_ff_exp,
                                    n_embd,
                                    x_tok,
                                    &mut st.batch.exp_gate[..n_ff_exp],
                                    &mut st.batch.exp_up[..n_ff_exp],
                                    &mut st.act_cache,
                                );
                                matvec(
                                    down_exps.ggml_type,
                                    wd,
                                    n_embd,
                                    n_ff_exp,
                                    &st.batch.exp_gate[..n_ff_exp],
                                    &mut st.batch.exp_out[..n_embd],
                                    &mut st.act_cache,
                                );
                                axpy_f32(
                                    &mut st.batch.moe_out_b[tok * n_embd..(tok + 1) * n_embd],
                                    &st.batch.exp_out[..n_embd],
                                    w,
                                );
                            } else {
                                let mn = m * n_embd;
                                let mff = m * n_ff_exp;
                                for j in 0..m {
                                    let (tok, _) = st.batch.buckets[e][j];
                                    st.batch.exp_in[j * n_embd..(j + 1) * n_embd].copy_from_slice(
                                        &st.batch.ffn_normed_b[tok * n_embd..(tok + 1) * n_embd],
                                    );
                                }
                                matmat(
                                    gate_exps.ggml_type,
                                    wg,
                                    n_ff_exp,
                                    n_embd,
                                    m,
                                    &st.batch.exp_in[..mn],
                                    &mut st.batch.exp_gate[..mff],
                                );
                                matmat(
                                    up_exps.ggml_type,
                                    wu,
                                    n_ff_exp,
                                    n_embd,
                                    m,
                                    &st.batch.exp_in[..mn],
                                    &mut st.batch.exp_up[..mff],
                                );
                                apply_silu_mul_inplace(
                                    &mut st.batch.exp_gate[..mff],
                                    &st.batch.exp_up[..mff],
                                );
                                matmat(
                                    down_exps.ggml_type,
                                    wd,
                                    n_embd,
                                    n_ff_exp,
                                    m,
                                    &st.batch.exp_gate[..mff],
                                    &mut st.batch.exp_out[..mn],
                                );
                                for j in 0..m {
                                    let (tok, w) = st.batch.buckets[e][j];
                                    axpy_f32(
                                        &mut st.batch.moe_out_b[tok * n_embd..(tok + 1) * n_embd],
                                        &st.batch.exp_out[j * n_embd..(j + 1) * n_embd],
                                        w,
                                    );
                                }
                            }
                        }

                        // Always-active shared expert + residual
                        if let Some((sg, su, sd)) = shexp {
                            let bsh = b * cfg.n_ff_shexp;
                            let fn_sl = &st.batch.ffn_normed_b[..bn];
                            matmat(
                                sg.ggml_type,
                                sg.slice(gguf),
                                sg.nrows,
                                sg.ncols,
                                b,
                                fn_sl,
                                &mut st.batch.shexp_gate_b[..bsh],
                            );
                            matmat(
                                su.ggml_type,
                                su.slice(gguf),
                                su.nrows,
                                su.ncols,
                                b,
                                fn_sl,
                                &mut st.batch.shexp_up_b[..bsh],
                            );
                            apply_silu_mul_inplace(
                                &mut st.batch.shexp_gate_b[..bsh],
                                &st.batch.shexp_up_b[..bsh],
                            );
                            matmat(
                                sd.ggml_type,
                                sd.slice(gguf),
                                sd.nrows,
                                sd.ncols,
                                b,
                                &st.batch.shexp_gate_b[..bsh],
                                &mut st.batch.shexp_out_b[..bn],
                            );
                            for i in 0..bn {
                                st.batch.x_b[i] = st.batch.ffn_inp_b[i]
                                    + st.batch.moe_out_b[i]
                                    + st.batch.shexp_out_b[i];
                            }
                        } else {
                            for i in 0..bn {
                                st.batch.x_b[i] = st.batch.ffn_inp_b[i] + st.batch.moe_out_b[i];
                            }
                        }
                    }
                }
            }

            kv.len = (chunk_start + b).max(kv.len);

            // 3. Logits (all tokens or last token of final chunk)
            if let Some(ref mut all_lo) = all_logits_out {
                for t in 0..b {
                    rms_norm(
                        &mut st.batch.out_normed_b[t * n_embd..(t + 1) * n_embd],
                        &st.batch.x_b[t * n_embd..(t + 1) * n_embd],
                        &self.output_norm,
                        cfg.rms_norm_eps,
                    );
                }
                let out_slice =
                    &mut all_lo[offset * cfg.vocab_size..(offset + b) * cfg.vocab_size];
                matmat(
                    self.output_weight.ggml_type,
                    self.output_weight.slice(gguf),
                    self.output_weight.nrows,
                    self.output_weight.ncols,
                    b,
                    &st.batch.out_normed_b[..bn],
                    out_slice,
                );
            } else if is_last_chunk {
                if let Some(ref mut lo) = last_logits_out {
                    let last_x = &st.batch.x_b[(b - 1) * n_embd..b * n_embd];
                    rms_norm(&mut st.out_normed, last_x, &self.output_norm, cfg.rms_norm_eps);
                    matvec(
                        self.output_weight.ggml_type,
                        self.output_weight.slice(gguf),
                        self.output_weight.nrows,
                        self.output_weight.ncols,
                        &st.out_normed,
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

/// Exact MiniCPM5 auxiliary-loss-free top-k router matching `MiniCPM5MoeTopkRouter.forward`:
///
/// 1. `scores = sigmoid(router_logits)` (for `Sigmoid`) or `softmax(router_logits)` (for `Softmax`)
/// 2. `scores_for_choice = scores + exp_probs_b` (bias is applied ONLY for top-k selection)
/// 3. Select top `k_used` experts by `scores_for_choice` descending (lower expert index wins ties)
/// 4. Gather **unbiased** `weights[j] = scores[top_idx[j]]`
/// 5. If `norm_topk_prob`: `weights[j] /= (sum(weights) + 1e-20)`
/// 6. `weights[j] *= routed_scaling_factor`
#[allow(clippy::too_many_arguments)]
pub fn route_topk(
    router_logits: &[f32],
    exp_probs_b: Option<&[f32]>,
    k_used: usize,
    gating_func: MiniCpm5GatingFunc,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    out_idx: &mut [usize],
    out_sel: &mut [f32],
    out_weights: &mut [f32],
) {
    let n_expert = router_logits.len();
    debug_assert!(k_used > 0 && k_used <= n_expert);
    debug_assert!(out_idx.len() >= k_used);
    debug_assert!(out_sel.len() >= k_used);
    debug_assert!(out_weights.len() >= k_used);

    for j in 0..k_used {
        out_idx[j] = 0;
        out_sel[j] = f32::NEG_INFINITY;
        out_weights[j] = 0.0;
    }

    match gating_func {
        MiniCpm5GatingFunc::Sigmoid => {
            for e in 0..n_expert {
                let p = sigmoid(router_logits[e]);
                let sel = match exp_probs_b {
                    Some(b) => p + b[e],
                    None => p,
                };
                insert_topk(e, sel, p, k_used, out_idx, out_sel, out_weights);
            }
        }
        MiniCpm5GatingFunc::Softmax => {
            let mut max_l = f32::NEG_INFINITY;
            for &v in router_logits {
                if v > max_l {
                    max_l = v;
                }
            }
            let mut sum_e = 0.0f32;
            for &v in router_logits {
                sum_e += (v - max_l).exp();
            }
            let inv_sum = 1.0 / sum_e.max(1e-20);
            for e in 0..n_expert {
                let p = (router_logits[e] - max_l).exp() * inv_sum;
                let sel = match exp_probs_b {
                    Some(b) => p + b[e],
                    None => p,
                };
                insert_topk(e, sel, p, k_used, out_idx, out_sel, out_weights);
            }
        }
    }

    if norm_topk_prob {
        let mut w_sum = 0.0f32;
        for j in 0..k_used {
            w_sum += out_weights[j];
        }
        let scale = routed_scaling_factor / (w_sum + 1e-20);
        for j in 0..k_used {
            out_weights[j] *= scale;
        }
    } else if routed_scaling_factor != 1.0 {
        for j in 0..k_used {
            out_weights[j] *= routed_scaling_factor;
        }
    }
}

#[inline(always)]
fn insert_topk(
    e: usize,
    sel: f32,
    prob: f32,
    k_used: usize,
    out_idx: &mut [usize],
    out_sel: &mut [f32],
    out_weights: &mut [f32],
) {
    if sel > out_sel[k_used - 1] {
        let mut pos = k_used - 1;
        while pos > 0 && sel > out_sel[pos - 1] {
            out_sel[pos] = out_sel[pos - 1];
            out_idx[pos] = out_idx[pos - 1];
            out_weights[pos] = out_weights[pos - 1];
            pos -= 1;
        }
        out_sel[pos] = sel;
        out_idx[pos] = e;
        out_weights[pos] = prob;
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn apply_silu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let v = *g;
        *g = (v / (1.0 + (-v).exp())) * u;
    }
}

#[inline]
fn supports_fast_fused_swiglu(t: GgmlType) -> bool {
    matches!(
        t,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q6K
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::IQ3S
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_swiglu_slices(
    t_gate: GgmlType,
    w_gate: &[u8],
    t_up: GgmlType,
    w_up: &[u8],
    nrows: usize,
    ncols: usize,
    x: &[f32],
    out_hb: &mut [f32],
    up_tmp: &mut [f32],
    act_cache: &mut ActivationCache,
) {
    if supports_fast_fused_swiglu(t_gate) && supports_fast_fused_swiglu(t_up) {
        matvec_ffn_gated(
            t_gate, w_gate, t_up, w_up, nrows, ncols, x, out_hb, false, act_cache,
        );
    } else {
        matvec(t_gate, w_gate, nrows, ncols, x, out_hb, act_cache);
        matvec(t_up, w_up, nrows, ncols, x, up_tmp, act_cache);
        apply_silu_mul_inplace(out_hb, up_tmp);
    }
}

#[inline]
fn eval_swiglu_single(
    gguf: &GgufFile,
    w_gate: MatrixRef,
    w_up: MatrixRef,
    x: &[f32],
    out_hb: &mut [f32],
    up_tmp: &mut [f32],
    act_cache: &mut ActivationCache,
) {
    eval_swiglu_slices(
        w_gate.ggml_type,
        w_gate.slice(gguf),
        w_up.ggml_type,
        w_up.slice(gguf),
        w_gate.nrows,
        w_gate.ncols,
        x,
        out_hb,
        up_tmp,
        act_cache,
    );
}

fn build_rope_tables(
    max_ctx: usize,
    rope_dim: usize,
    freq_base: f32,
    freq_scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half_rope = rope_dim / 2;
    let mut cos_tbl = vec![0.0f32; max_ctx * half_rope];
    let mut sin_tbl = vec![0.0f32; max_ctx * half_rope];
    let base_f64 = freq_base as f64;
    let scale_f64 = freq_scale as f64;
    let dim_f64 = rope_dim as f64;

    let mut inv_freq = vec![0.0f64; half_rope];
    for i in 0..half_rope {
        inv_freq[i] = 1.0 / base_f64.powf((2 * i) as f64 / dim_f64);
    }

    for pos in 0..max_ctx {
        let p = (pos as f64) * scale_f64;
        let row_off = pos * half_rope;
        for i in 0..half_rope {
            let theta = p * inv_freq[i];
            cos_tbl[row_off + i] = theta.cos() as f32;
            sin_tbl[row_off + i] = theta.sin() as f32;
        }
    }
    (cos_tbl, sin_tbl)
}

/// Apply NeoX split-half RoPE `(i, i + rope_dim/2)` in-place across `n_head` heads.
#[inline]
fn apply_rope_neox(
    vec: &mut [f32],
    n_head: usize,
    head_dim: usize,
    rope_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = rope_dim / 2;
    for h in 0..n_head {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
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

fn validate_bounds(gguf: &GgufFile, name: &str, offset: usize, byte_len: usize) -> Result<()> {
    let end = offset.checked_add(byte_len).ok_or_else(|| {
        PocketError::InvalidGguf(format!("byte range overflow for tensor {name}"))
    })?;
    if end > gguf.raw_bytes().len() {
        return Err(PocketError::InvalidGguf(format!(
            "tensor {name} extends past EOF ({end} > {})",
            gguf.raw_bytes().len()
        )));
    }
    Ok(())
}

fn checked_row_bytes(name: &str, ncols: usize, ggml_type: GgmlType) -> Result<usize> {
    let bs = ggml_type.block_size();
    if bs == 0 || ncols % bs != 0 {
        return Err(PocketError::InvalidGguf(format!(
            "tensor {name}: ncols={ncols} not divisible by {} block size {bs}",
            ggml_type.name()
        )));
    }
    (ncols / bs)
        .checked_mul(ggml_type.type_size())
        .ok_or_else(|| PocketError::InvalidGguf(format!("row_bytes overflow for {name}")))
}

fn require_matrix(
    gguf: &GgufFile,
    name: &str,
    expected_ncols: usize,
    expected_nrows: usize,
) -> Result<MatrixRef> {
    let info: &TensorInfo = gguf
        .tensor_info(name)
        .ok_or_else(|| PocketError::MissingTensor(name.to_owned()))?;
    if info.n_dims != 2 || info.dims[0] != expected_ncols || info.dims[1] != expected_nrows {
        return Err(PocketError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: format!("[{expected_ncols}, {expected_nrows}]"),
            actual: format!("{:?} (n_dims={})", &info.dims[..info.n_dims.min(4) as usize], info.n_dims),
        });
    }
    let row_bytes = checked_row_bytes(name, expected_ncols, info.ggml_type)?;
    let expected_bytes = expected_nrows
        .checked_mul(row_bytes)
        .ok_or_else(|| PocketError::InvalidGguf(format!("byte_len overflow for {name}")))?;
    if info.byte_len != expected_bytes {
        return Err(PocketError::InvalidGguf(format!(
            "tensor {name} byte_len mismatch: expected {expected_bytes}, got {}",
            info.byte_len
        )));
    }
    validate_bounds(gguf, name, info.abs_offset, expected_bytes)?;
    Ok(MatrixRef {
        offset: info.abs_offset,
        byte_len: expected_bytes,
        row_bytes,
        ggml_type: info.ggml_type,
        nrows: expected_nrows,
        ncols: expected_ncols,
    })
}

fn require_expert_3d(
    gguf: &GgufFile,
    name: &str,
    expected_ncols: usize,
    expected_nrows: usize,
    expected_experts: usize,
) -> Result<ExpertMatrixRef> {
    let info: &TensorInfo = gguf
        .tensor_info(name)
        .ok_or_else(|| PocketError::MissingTensor(name.to_owned()))?;
    if info.n_dims != 3
        || info.dims[0] != expected_ncols
        || info.dims[1] != expected_nrows
        || info.dims[2] != expected_experts
    {
        return Err(PocketError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: format!("[{expected_ncols}, {expected_nrows}, {expected_experts}]"),
            actual: format!("{:?} (n_dims={})", &info.dims[..info.n_dims.min(4) as usize], info.n_dims),
        });
    }
    let row_bytes = checked_row_bytes(name, expected_ncols, info.ggml_type)?;
    let expert_bytes = expected_nrows
        .checked_mul(row_bytes)
        .ok_or_else(|| PocketError::InvalidGguf(format!("expert_bytes overflow for {name}")))?;
    let total_bytes = expected_experts
        .checked_mul(expert_bytes)
        .ok_or_else(|| PocketError::InvalidGguf(format!("total_bytes overflow for {name}")))?;
    if info.byte_len != total_bytes {
        return Err(PocketError::InvalidGguf(format!(
            "tensor {name} byte_len mismatch: expected {total_bytes}, got {}",
            info.byte_len
        )));
    }
    validate_bounds(gguf, name, info.abs_offset, total_bytes)?;
    Ok(ExpertMatrixRef {
        offset: info.abs_offset,
        byte_len: total_bytes,
        row_bytes,
        expert_bytes,
        ggml_type: info.ggml_type,
    })
}

fn load_vec_1d(gguf: &GgufFile, name: &str, expected_len: usize) -> Result<Vec<f32>> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| PocketError::MissingTensor(name.to_owned()))?;
    if info.n_dims != 1 || info.dims[0] != expected_len {
        return Err(PocketError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: format!("[{expected_len}]"),
            actual: format!("{:?} (n_dims={})", &info.dims[..info.n_dims.min(4) as usize], info.n_dims),
        });
    }
    let expected_bytes = info.ggml_type.byte_size(expected_len)?;
    if info.byte_len != expected_bytes {
        return Err(PocketError::InvalidGguf(format!(
            "tensor {name} byte_len mismatch: expected {expected_bytes}, got {}",
            info.byte_len
        )));
    }
    validate_bounds(gguf, name, info.abs_offset, expected_bytes)?;
    let mut out = vec![0.0f32; expected_len];
    dequantize_row(
        info.ggml_type,
        &gguf.raw_bytes()[info.abs_offset..info.abs_offset + expected_bytes],
        &mut out,
    );
    Ok(out)
}
