//! Pure-Rust `inkling2` / `inkling2_loop` Looped MoE Transformer Engine (zero `llama.cpp`!).
//!
//! Implements Thinking Machines Lab's Inkling 2 Mini architecture:
//! - 24 physical layers expanded via core looping (`core_start..core_end` × `n_passes`) into 48 logical slots
//! - Cross-layer Block Attention Residuals (`attn_res`, `block_size = 6`, normalized value mixing)
//! - Cross-pass gated loop controllers (`ctrl_down`, `ctrl_gain`, `ctrl_forget`, `msg_query`)
//! - Causal depthwise short convolutions (`l_cache = 4`) on K, V (with dynamic per-head taps on full-attn layers), attn_out, and ffn_out
//! - NoPE attention with learned relative-position bias (`d_rel = 16`, `extent = 1024`), per-head learned sink logits, L2 Q/K/R clipping, gamma-free V-norm, and log-scaled full attention
//! - 128-expert top-8 Sparse MoE with sigmoid + bias routing and SITU activation (`beta = 4.0`, `linear_beta = 25.0`)
//! - Zero-copy `mmap` weight streaming over GGML quantized tensors (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `Q2_0`, `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`, `F32`)

use crate::error::{PocketError, Result};
use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::model::{slice_matrix, KvCache, MatrixRef};
use crate::quant::{dequantize_row, quantize_row_q8_0, quantize_row_q8_k, BlockQ8K, BlockQ8_0};
use crate::simd::{
    dot_f32, matmat, matvec, matvec_multi_same_x,
    moe_inkling2_down_weighted_sum, moe_inkling2_gate_up_situ, moe_inkling2_grouped_batch,
    rms_norm, uses_q8_0, uses_q8_k, ActivationCache, SharedMatOut,
};

#[derive(Debug, Clone, Copy)]
struct ExpertMatrixRef {
    byte_offset: usize,
    n_experts: usize,
    row_bytes: usize,
    expert_bytes: usize,
    ggml_type: GgmlType,
}

impl ExpertMatrixRef {
    fn from_info(info: &TensorInfo) -> Result<Self> {
        if info.n_dims < 3 {
            return Err(PocketError::InvalidGguf(format!(
                "expected 3D expert tensor, got n_dims={} ({:?})",
                info.n_dims, info.dims
            )));
        }
        let ncols = info.dims[0];
        let nrows = info.dims[1];
        let n_experts = info.dims[2];
        let row_bytes = (ncols / info.ggml_type.block_size()) * info.ggml_type.type_size();
        let expert_bytes = nrows * row_bytes;
        Ok(Self {
            byte_offset: info.abs_offset,
            n_experts,
            row_bytes,
            expert_bytes,
            ggml_type: info.ggml_type,
        })
    }

    #[inline]
    fn slice_all<'a>(&self, gguf: &'a GgufFile) -> &'a [u8] {
        let len = self.n_experts * self.expert_bytes;
        &gguf.raw_bytes()[self.byte_offset..self.byte_offset + len]
    }
}

#[derive(Debug, Clone)]
pub struct Inkling2Config {
    pub n_phys: usize,
    pub n_slots: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rel: usize,
    pub n_rel_extent: usize,
    pub n_swa: usize,
    pub is_swa_phys: Vec<bool>,
    pub n_conv: usize,
    pub attn_res_block_size: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub expert_weights_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub rms_norm_eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: f32,
    pub log_scale_alpha: f32,
    pub final_logit_softcap: f32,
    pub vocab_padded: usize,
    pub vocab_unpadded: usize,
    pub max_ctx: usize,
    // Loop config (`n_passes == 1` for non-looped `inkling2`)
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
    pub gate_rank: usize,
}

impl Inkling2Config {
    #[inline]
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }
    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}

struct Inkling2PhysLayer {
    is_swa: bool,
    // Input norms
    attn_norm: Option<Vec<f32>>,
    attn_q_inp_norm: Option<Vec<f32>>,
    attn_k_inp_norm: Option<Vec<f32>>,
    attn_v_inp_norm: Option<Vec<f32>>,
    // Block attention residual queries: `[n_embd]` (SWA) or `[3 * n_embd]` (full attn)
    attn_res_query: Option<Vec<f32>>,
    ffn_res_query: Vec<f32>,
    // Attention projections
    wq: MatrixRef,
    wk: MatrixRef,
    wv: MatrixRef,
    wo: MatrixRef,
    wqkv_gate: MatrixRef,
    attn_q_clip: Vec<f32>,      // `[n_head * head_dim]`
    attn_sink_proj: MatrixRef,  // `[n_head, n_embd]`
    attn_rel: MatrixRef,        // `[n_head * n_rel, n_embd]`
    attn_rel_bias: Vec<f32>,    // `[n_extent * n_rel]`
    attn_rel_clip: Vec<f32>,    // `[n_head * n_rel]`
    // Causal short convolutions (`[ch * n_conv]`)
    attn_k_conv: Vec<f32>,
    attn_v_conv: Vec<f32>,
    attn_k_conv_proj: Option<MatrixRef>,
    attn_v_conv_proj: Option<MatrixRef>,
    attn_post_conv: Vec<f32>,
    ffn_post_conv: Vec<f32>,
    // MoE
    ffn_norm: Vec<f32>,
    ffn_gate_inp: MatrixRef, // `[n_expert, n_embd]`
    ffn_exp_probs_b: Option<Vec<f32>>,
    ffn_gate_up_exps: ExpertMatrixRef,
    ffn_down_exps: ExpertMatrixRef,
    ffn_gate_up_scale: Option<Vec<f32>>,
    ffn_down_scale: Option<Vec<f32>>,
}

struct Inkling2LoopCtrl {
    msg_query: Vec<f32>,         // `[4 * n_embd]` (Q, K, V, FFN)
    ctrl_down: [MatrixRef; 4],   // `[gate_rank, 2 * n_embd]`
    ctrl_gain: [MatrixRef; 4],   // `[n_embd, gate_rank]`
    ctrl_forget: [MatrixRef; 4], // `[n_embd, gate_rank]`
}

struct Inkling2BatchScratch {
    cap_batch: usize,
    cur: Vec<f32>,
    prelude: Vec<f32>,
    msg_buf: Vec<f32>,
    taus: Vec<f32>,
    blocks_norm: Vec<Vec<f32>>,
    blocks_norm_len: usize,
    bank_norm: Vec<Vec<f32>>,
    bank_norm_len: usize,
    inp_sa: Vec<f32>,
    inp_q: Vec<f32>,
    inp_k: Vec<f32>,
    inp_v: Vec<f32>,
    m3: Vec<f32>,
    norm_q: Vec<f32>,
    norm_k: Vec<f32>,
    norm_v: Vec<f32>,
    q_b: Vec<f32>,
    k_b: Vec<f32>,
    v_b: Vec<f32>,
    r_b: Vec<f32>,
    sinks_b: Vec<f32>,
    gate_b: Vec<f32>,
    k_dyn_b: Vec<f32>,
    v_dyn_b: Vec<f32>,
    k_conv_b: Vec<f32>,
    v_conv_b: Vec<f32>,
    att_out_b: Vec<f32>,
    wo_out_b: Vec<f32>,
    attn_post_b: Vec<f32>,
    ffn_inp_b: Vec<f32>,
    ffn_mixed_b: Vec<f32>,
    ffn_normed_b: Vec<f32>,
    router_b: Vec<f32>,
    buckets: Vec<Vec<(usize, f32)>>,
    active_experts: Vec<(usize, Vec<(usize, f32)>)>,
    moe_sum_b: Vec<f32>,
    ffn_post_b: Vec<f32>,
    ctrl_in: Vec<f32>,
    ctrl_h: Vec<f32>,
    ctrl_gain: Vec<f32>,
    ctrl_fgt: Vec<f32>,
    out_normed: Vec<f32>,
    pad_all: Vec<f32>,
}

impl Inkling2BatchScratch {
    fn new(cfg: &Inkling2Config) -> Self {
        let mut buckets = Vec::with_capacity(cfg.n_expert);
        for _ in 0..cfg.n_expert {
            buckets.push(Vec::with_capacity(8));
        }
        Self {
            cap_batch: 0,
            cur: Vec::new(),
            prelude: Vec::new(),
            msg_buf: Vec::new(),
            taus: Vec::new(),
            blocks_norm: Vec::with_capacity(12),
            blocks_norm_len: 0,
            bank_norm: Vec::with_capacity(6),
            bank_norm_len: 0,
            inp_sa: Vec::new(),
            inp_q: Vec::new(),
            inp_k: Vec::new(),
            inp_v: Vec::new(),
            m3: vec![0.0; 3 * cfg.n_embd],
            norm_q: Vec::new(),
            norm_k: Vec::new(),
            norm_v: Vec::new(),
            q_b: Vec::new(),
            k_b: Vec::new(),
            v_b: Vec::new(),
            r_b: Vec::new(),
            sinks_b: Vec::new(),
            gate_b: Vec::new(),
            k_dyn_b: Vec::new(),
            v_dyn_b: Vec::new(),
            k_conv_b: Vec::new(),
            v_conv_b: Vec::new(),
            att_out_b: Vec::new(),
            wo_out_b: Vec::new(),
            attn_post_b: Vec::new(),
            ffn_inp_b: Vec::new(),
            ffn_mixed_b: Vec::new(),
            ffn_normed_b: Vec::new(),
            router_b: Vec::new(),
            buckets,
            active_experts: Vec::with_capacity(cfg.n_expert),
            moe_sum_b: Vec::new(),
            ffn_post_b: Vec::new(),
            ctrl_in: Vec::new(),
            ctrl_h: Vec::new(),
            ctrl_gain: Vec::new(),
            ctrl_fgt: Vec::new(),
            out_normed: Vec::new(),
            pad_all: Vec::new(),
        }
    }

    fn ensure(&mut self, cfg: &Inkling2Config, batch: usize) {
        if batch <= self.cap_batch {
            return;
        }
        let n_embd = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let dyn_dim = cfg.n_conv * cfg.n_head_kv;
        let gr = cfg.gate_rank.max(1);
        self.cap_batch = batch;
        self.cur.resize(batch * n_embd, 0.0);
        self.prelude.resize(batch * n_embd, 0.0);
        self.msg_buf.resize(batch * 4 * n_embd, 0.0);
        self.taus.resize(batch, 0.0);
        self.inp_sa.resize(batch * n_embd, 0.0);
        self.inp_q.resize(batch * n_embd, 0.0);
        self.inp_k.resize(batch * n_embd, 0.0);
        self.inp_v.resize(batch * n_embd, 0.0);
        self.norm_q.resize(batch * n_embd, 0.0);
        self.norm_k.resize(batch * n_embd, 0.0);
        self.norm_v.resize(batch * n_embd, 0.0);
        self.q_b.resize(batch * q_dim, 0.0);
        self.k_b.resize(batch * kv_dim, 0.0);
        self.v_b.resize(batch * kv_dim, 0.0);
        self.r_b.resize(batch * cfg.n_head * cfg.n_rel, 0.0);
        self.sinks_b.resize(batch * cfg.n_head, 0.0);
        self.gate_b.resize(batch * q_dim, 0.0);
        self.k_dyn_b.resize(batch * dyn_dim, 0.0);
        self.v_dyn_b.resize(batch * dyn_dim, 0.0);
        self.k_conv_b.resize(batch * kv_dim, 0.0);
        self.v_conv_b.resize(batch * kv_dim, 0.0);
        self.att_out_b.resize(batch * q_dim, 0.0);
        self.wo_out_b.resize(batch * n_embd, 0.0);
        self.attn_post_b.resize(batch * n_embd, 0.0);
        self.ffn_inp_b.resize(batch * n_embd, 0.0);
        self.ffn_mixed_b.resize(batch * n_embd, 0.0);
        self.ffn_normed_b.resize(batch * n_embd, 0.0);
        self.router_b.resize(batch * cfg.n_expert, 0.0);
        self.moe_sum_b.resize(batch * n_embd, 0.0);
        self.ffn_post_b.resize(batch * n_embd, 0.0);
        self.ctrl_in.resize(batch * 2 * n_embd, 0.0);
        self.ctrl_h.resize(batch * gr, 0.0);
        self.ctrl_gain.resize(batch * n_embd, 0.0);
        self.ctrl_fgt.resize(batch * n_embd, 0.0);
        self.out_normed.resize(batch * n_embd, 0.0);
    }
}

/// Recurrent short-convolution state + reusable zero-alloc forward scratchpad for `inkling2_loop`.
pub struct Inkling2State {
    /// Per-slot conv history: `[n_slots * hist_len * (2 * kv_dim + 2 * n_embd)]`
    /// Layout inside each slot: `k_hist [3, kv_dim]`, `v_hist [3, kv_dim]`,
    /// `attn_post [3, n_embd]`, `ffn_post [3, n_embd]`.
    conv_hist: Vec<f32>,
    /// Per-step snapshots recorded during batched speculative verification so `conv_hist`
    /// can be rewound to any accepted length `1..=batch` in <0.1 ms with zero recompute.
    conv_hist_steps: Vec<Vec<f32>>,
    hist_len: usize,
    slot_stride: usize,
    // Reusable scratch vectors (zero allocations during decode!)
    cur: Vec<f32>,
    prelude: Vec<f32>,
    inp_sa: Vec<f32>,
    inp_q: Vec<f32>,
    inp_k: Vec<f32>,
    inp_v: Vec<f32>,
    norm_q: Vec<f32>,
    norm_k: Vec<f32>,
    norm_v: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    k_conv_out: Vec<f32>,
    v_conv_out: Vec<f32>,
    k_dyn: Vec<f32>,
    v_dyn: Vec<f32>,
    r_cur: Vec<f32>,
    sinks: Vec<f32>,
    att_out: Vec<f32>,
    att_gate: Vec<f32>,
    wo_out: Vec<f32>,
    attn_post: Vec<f32>,
    att_scores: Vec<f32>,
    ffn_inp: Vec<f32>,
    ffn_mixed: Vec<f32>,
    ffn_normed: Vec<f32>,
    router_logits: Vec<f32>,
    situ_all: Vec<f32>,
    down_q8_0: Vec<Vec<BlockQ8_0>>,
    down_q8_k: Vec<Vec<BlockQ8K>>,
    moe_sum: Vec<f32>,
    ffn_post: Vec<f32>,
    // Loop controller scratch
    msg_buf: Vec<f32>,    // `[4 * n_embd]`
    ctrl_in: Vec<f32>,    // `[2 * n_embd]`
    ctrl_h: Vec<f32>,     // `[gate_rank]`
    ctrl_gain: Vec<f32>,  // `[n_embd]`
    ctrl_fgt: Vec<f32>,   // `[n_embd]`
    ctrl_out: Vec<f32>,   // `[n_embd]`
    // Output scratch
    out_mixed: Vec<f32>,
    out_normed: Vec<f32>,
    logits_padded: Vec<f32>,
    act_cache: ActivationCache,
    // Zero-alloc batched prefill / speculative verification scratchpad
    batch: Inkling2BatchScratch,
}

impl Inkling2State {
    pub fn new(cfg: &Inkling2Config) -> Self {
        let hist_len = cfg.n_conv.saturating_sub(1);
        let kv_dim = cfg.kv_dim();
        let n_embd = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let slot_stride = hist_len * (2 * kv_dim + 2 * n_embd);
        Self {
            conv_hist: vec![0.0; cfg.n_slots * slot_stride],
            conv_hist_steps: Vec::new(),
            hist_len,
            slot_stride,
            cur: vec![0.0; n_embd],
            prelude: vec![0.0; n_embd],
            inp_sa: vec![0.0; n_embd],
            inp_q: vec![0.0; n_embd],
            inp_k: vec![0.0; n_embd],
            inp_v: vec![0.0; n_embd],
            norm_q: vec![0.0; n_embd],
            norm_k: vec![0.0; n_embd],
            norm_v: vec![0.0; n_embd],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            k_conv_out: vec![0.0; kv_dim],
            v_conv_out: vec![0.0; kv_dim],
            k_dyn: vec![0.0; cfg.n_conv * cfg.n_head_kv],
            v_dyn: vec![0.0; cfg.n_conv * cfg.n_head_kv],
            r_cur: vec![0.0; cfg.n_head * cfg.n_rel],
            sinks: vec![0.0; cfg.n_head],
            att_out: vec![0.0; q_dim],
            att_gate: vec![0.0; q_dim],
            wo_out: vec![0.0; n_embd],
            attn_post: vec![0.0; n_embd],
            att_scores: vec![0.0; cfg.max_ctx + 4],
            ffn_inp: vec![0.0; n_embd],
            ffn_mixed: vec![0.0; n_embd],
            ffn_normed: vec![0.0; n_embd],
            router_logits: vec![0.0; cfg.n_expert],
            situ_all: vec![0.0; cfg.n_expert_used * cfg.n_ff_exp],
            down_q8_0: vec![Vec::new(); cfg.n_expert_used],
            down_q8_k: vec![Vec::new(); cfg.n_expert_used],
            moe_sum: vec![0.0; n_embd],
            ffn_post: vec![0.0; n_embd],
            msg_buf: vec![0.0; 4 * n_embd],
            ctrl_in: vec![0.0; 2 * n_embd],
            ctrl_h: vec![0.0; cfg.gate_rank.max(1)],
            ctrl_gain: vec![0.0; n_embd],
            ctrl_fgt: vec![0.0; n_embd],
            ctrl_out: vec![0.0; n_embd],
            out_mixed: vec![0.0; n_embd],
            out_normed: vec![0.0; n_embd],
            logits_padded: vec![0.0; cfg.vocab_padded],
            act_cache: ActivationCache::default(),
            batch: Inkling2BatchScratch::new(cfg),
        }
    }

    pub fn clear(&mut self) {
        self.conv_hist.fill(0.0);
    }

    pub fn resize_context(&mut self, new_max_ctx: usize) {
        if self.att_scores.len() < new_max_ctx + 4 {
            self.att_scores.resize(new_max_ctx + 4, 0.0);
        }
        self.clear();
    }

    /// Rewind recurrent short-conv states to exact state after accepting `n_acc` (`1..=batch`) tokens.
    pub fn restore_conv_step(&mut self, n_acc: usize) {
        if n_acc > 0 && n_acc <= self.conv_hist_steps.len() {
            self.conv_hist.copy_from_slice(&self.conv_hist_steps[n_acc - 1]);
        }
    }

    /// Snapshot full recurrent short-conv history for prefix caching / instant retry.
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
}

pub struct Inkling2Model {
    pub config: Inkling2Config,
    token_embd: MatrixRef,
    token_embd_norm: Vec<f32>,
    output_norm: Vec<f32>,
    output_res_query: Vec<f32>,
    output_weight: MatrixRef,
    phys_layers: Vec<Inkling2PhysLayer>,
    loop_ctrls: Vec<Inkling2LoopCtrl>,
}

impl Inkling2Model {
    pub fn from_gguf(gguf: &GgufFile, ctx_override: Option<usize>) -> Result<Self> {
        let arch = gguf.meta_str("general.architecture").unwrap_or("inkling2_loop");
        let k = |s: &str| format!("{arch}.{s}");

        let n_phys = gguf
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
        let head_dim = gguf
            .meta_usize(&k("attention.key_length"))
            .unwrap_or(n_embd / n_head);
        let n_rel = gguf.meta_usize(&k("attention.relative_length")).unwrap_or(16);
        let n_rel_extent = gguf.meta_usize(&k("attention.relative_extent")).unwrap_or(1024);
        let n_swa = gguf.meta_usize(&k("attention.sliding_window")).unwrap_or(1024);
        let is_swa_phys = gguf
            .meta_bool_array(&k("attention.sliding_window_pattern"))
            .unwrap_or_else(|| (0..n_phys).map(|i| (i + 1) % 6 != 0).collect());
        let n_conv = gguf.meta_usize(&k("shortconv.l_cache")).unwrap_or(4);
        let attn_res_block_size = gguf.meta_usize(&k("attn_res.block_size")).unwrap_or(6);
        let n_expert = gguf.meta_usize(&k("expert_count")).unwrap_or(128);
        let n_expert_used = gguf.meta_usize(&k("expert_used_count")).unwrap_or(8);
        let n_ff_exp = gguf
            .meta_usize_or_first(&k("expert_feed_forward_length"))
            .or_else(|| gguf.meta_usize(&k("feed_forward_length")))
            .ok_or_else(|| PocketError::MissingMetadata(k("expert_feed_forward_length")))?;
        let expert_weights_scale = gguf.meta_f32(&k("expert_weights_scale")).unwrap_or(8.0);
        let situ_beta = gguf.meta_f32(&k("activation.situ_beta")).unwrap_or(4.0);
        let situ_linear_beta = gguf.meta_f32(&k("activation.situ_linear_beta")).unwrap_or(25.0);
        let rms_norm_eps = gguf
            .meta_f32(&k("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let qk_clip = gguf.meta_f32(&k("attention.qk_clip")).unwrap_or(22.627417);
        let rel_clip = gguf.meta_f32(&k("attention.relative_clip")).unwrap_or(8.0);
        let log_scale_floor = gguf.meta_f32(&k("attention.log_scale_floor")).unwrap_or(8192.0);
        let log_scale_alpha = gguf.meta_f32(&k("attention.log_scale_alpha")).unwrap_or(0.1);
        let final_logit_softcap = gguf.meta_f32(&k("final_logit_softcapping")).unwrap_or(30.0);

        let embd_info = gguf
            .tensor_info("token_embd.weight")
            .ok_or_else(|| PocketError::MissingTensor("token_embd.weight".into()))?;
        let vocab_padded = gguf.meta_usize(&k("vocab_size")).unwrap_or(embd_info.nrows());
        let vocab_unpadded = gguf
            .meta_usize(&k("vocab_size_unpadded"))
            .unwrap_or(vocab_padded);

        let trained_ctx = gguf.meta_usize(&k("context_length")).unwrap_or(4096);
        let max_ctx = ctx_override.unwrap_or_else(|| trained_ctx.min(2048)).max(64);

        let is_loop = arch == "inkling2_loop";
        let (core_start, core_end, n_passes, gate_rank) = if is_loop {
            (
                gguf.meta_usize(&k("loop.start")).unwrap_or(6),
                gguf.meta_usize(&k("loop.end")).unwrap_or(18),
                gguf.meta_usize(&k("loop.count")).unwrap_or(3),
                gguf.meta_usize(&k("loop.gate_rank")).unwrap_or(64),
            )
        } else {
            (0, 0, 1, 0)
        };
        let n_slots = n_phys + (n_passes.saturating_sub(1)) * (core_end.saturating_sub(core_start));

        let config = Inkling2Config {
            n_phys,
            n_slots,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_rel,
            n_rel_extent,
            n_swa,
            is_swa_phys,
            n_conv,
            attn_res_block_size,
            n_expert,
            n_expert_used,
            n_ff_exp,
            expert_weights_scale,
            situ_beta,
            situ_linear_beta,
            rms_norm_eps,
            qk_clip,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            final_logit_softcap,
            vocab_padded,
            vocab_unpadded,
            max_ctx,
            core_start,
            core_end,
            n_passes,
            gate_rank,
        };

        let req_mat = |name: &str| -> Result<MatrixRef> {
            let info = gguf
                .tensor_info(name)
                .ok_or_else(|| PocketError::MissingTensor(name.to_owned()))?;
            Ok(MatrixRef::from_info(info))
        };
        let opt_mat = |name: &str| -> Option<MatrixRef> {
            gguf.tensor_info(name).map(MatrixRef::from_info)
        };
        let req_exp = |name: &str| -> Result<ExpertMatrixRef> {
            let info = gguf
                .tensor_info(name)
                .ok_or_else(|| PocketError::MissingTensor(name.to_owned()))?;
            ExpertMatrixRef::from_info(info)
        };
        let load_f32 = |name: &str| -> Result<Vec<f32>> {
            let (info, data) = gguf.require_tensor(name)?;
            let mut out = vec![0.0f32; info.n_elements()];
            dequantize_row(info.ggml_type, data, &mut out);
            Ok(out)
        };
        let opt_f32 = |name: &str| -> Option<Vec<f32>> {
            let info = gguf.tensor_info(name)?;
            let data = gguf.tensor_bytes(info);
            let mut out = vec![0.0f32; info.n_elements()];
            dequantize_row(info.ggml_type, data, &mut out);
            Some(out)
        };

        let token_embd = MatrixRef::from_info(embd_info);
        let token_embd_norm = load_f32("token_embd_norm.weight")?;
        let output_norm = load_f32("output_norm.weight")?;
        let output_res_query = load_f32("output_res_query.weight")?;
        let output_weight = req_mat("output.weight")?;

        let mut phys_layers = Vec::with_capacity(n_phys);
        for i in 0..n_phys {
            let is_swa = config.is_swa_phys.get(i).copied().unwrap_or(true);
            phys_layers.push(Inkling2PhysLayer {
                is_swa,
                attn_norm: if is_swa {
                    Some(load_f32(&format!("blk.{i}.attn_norm.weight"))?)
                } else {
                    None
                },
                attn_q_inp_norm: if !is_swa {
                    Some(load_f32(&format!("blk.{i}.attn_q_inp_norm.weight"))?)
                } else {
                    None
                },
                attn_k_inp_norm: if !is_swa {
                    Some(load_f32(&format!("blk.{i}.attn_k_inp_norm.weight"))?)
                } else {
                    None
                },
                attn_v_inp_norm: if !is_swa {
                    Some(load_f32(&format!("blk.{i}.attn_v_inp_norm.weight"))?)
                } else {
                    None
                },
                attn_res_query: opt_f32(&format!("blk.{i}.attn_res_query.weight")),
                ffn_res_query: load_f32(&format!("blk.{i}.ffn_res_query.weight"))?,
                wq: req_mat(&format!("blk.{i}.attn_q.weight"))?,
                wk: req_mat(&format!("blk.{i}.attn_k.weight"))?,
                wv: req_mat(&format!("blk.{i}.attn_v.weight"))?,
                wo: req_mat(&format!("blk.{i}.attn_output.weight"))?,
                wqkv_gate: req_mat(&format!("blk.{i}.attn_gate.weight"))?,
                attn_q_clip: load_f32(&format!("blk.{i}.attn_q_clip.weight"))?,
                attn_sink_proj: req_mat(&format!("blk.{i}.attn_sink_proj.weight"))?,
                attn_rel: req_mat(&format!("blk.{i}.attn_rel.weight"))?,
                attn_rel_bias: load_f32(&format!("blk.{i}.attn_rel_bias.weight"))?,
                attn_rel_clip: load_f32(&format!("blk.{i}.attn_rel_clip.weight"))?,
                attn_k_conv: load_f32(&format!("blk.{i}.attn_k_conv.weight"))?,
                attn_v_conv: load_f32(&format!("blk.{i}.attn_v_conv.weight"))?,
                attn_k_conv_proj: opt_mat(&format!("blk.{i}.attn_k_conv_proj.weight")),
                attn_v_conv_proj: opt_mat(&format!("blk.{i}.attn_v_conv_proj.weight")),
                attn_post_conv: load_f32(&format!("blk.{i}.attn_post_conv.weight"))?,
                ffn_post_conv: load_f32(&format!("blk.{i}.ffn_post_conv.weight"))?,
                ffn_norm: load_f32(&format!("blk.{i}.ffn_norm.weight"))?,
                ffn_gate_inp: req_mat(&format!("blk.{i}.ffn_gate_inp.weight"))?,
                ffn_exp_probs_b: opt_f32(&format!("blk.{i}.exp_probs_b.bias")),
                ffn_gate_up_exps: req_exp(&format!("blk.{i}.ffn_gate_up_exps.weight"))?,
                ffn_down_exps: req_exp(&format!("blk.{i}.ffn_down_exps.weight"))?,
                ffn_gate_up_scale: opt_f32(&format!("blk.{i}.ffn_gate_up_exps.scale")),
                ffn_down_scale: opt_f32(&format!("blk.{i}.ffn_down_exps.scale")),
            });
        }

        let mut loop_ctrls = Vec::new();
        if is_loop && core_end > core_start {
            loop_ctrls.reserve(core_end - core_start);
            for il in core_start..core_end {
                let names_down = [
                    format!("blk.{il}.loop_q_ctrl_down.weight"),
                    format!("blk.{il}.loop_k_ctrl_down.weight"),
                    format!("blk.{il}.loop_v_ctrl_down.weight"),
                    format!("blk.{il}.loop_ffn_ctrl_down.weight"),
                ];
                let names_gain = [
                    format!("blk.{il}.loop_q_ctrl_gain.weight"),
                    format!("blk.{il}.loop_k_ctrl_gain.weight"),
                    format!("blk.{il}.loop_v_ctrl_gain.weight"),
                    format!("blk.{il}.loop_ffn_ctrl_gain.weight"),
                ];
                let names_fgt = [
                    format!("blk.{il}.loop_q_ctrl_forget.weight"),
                    format!("blk.{il}.loop_k_ctrl_forget.weight"),
                    format!("blk.{il}.loop_v_ctrl_forget.weight"),
                    format!("blk.{il}.loop_ffn_ctrl_forget.weight"),
                ];
                loop_ctrls.push(Inkling2LoopCtrl {
                    msg_query: load_f32(&format!("blk.{il}.loop_msg_query.weight"))?,
                    ctrl_down: [
                        req_mat(&names_down[0])?,
                        req_mat(&names_down[1])?,
                        req_mat(&names_down[2])?,
                        req_mat(&names_down[3])?,
                    ],
                    ctrl_gain: [
                        req_mat(&names_gain[0])?,
                        req_mat(&names_gain[1])?,
                        req_mat(&names_gain[2])?,
                        req_mat(&names_gain[3])?,
                    ],
                    ctrl_forget: [
                        req_mat(&names_fgt[0])?,
                        req_mat(&names_fgt[1])?,
                        req_mat(&names_fgt[2])?,
                        req_mat(&names_fgt[3])?,
                    ],
                });
            }
        }

        // Tiered madvise for large sparse MoE on mobile RAM budgets:
        // 1. Disable kernel sequential readahead (`MADV_RANDOM`) on cold 200k-vocab `token_embd`
        //    (4 KB random row lookups) so unused vocab rows don't pollute the page cache.
        //    Keep `MADV_NORMAL` on contiguous MoE experts (~260-520 KB each) so UFS bursts work.
        // 2. Hint `MADV_WILLNEED` only on compact dense tensors touched every single token
        //    (`output.weight` + dense attention / router, ~495 MB total).
        gguf.advise_random_range(token_embd.offset, token_embd.byte_len);
        for l in &phys_layers {
            gguf.advise_willneed_range(l.wq.offset, l.wq.byte_len);
            gguf.advise_willneed_range(l.wk.offset, l.wk.byte_len);
            gguf.advise_willneed_range(l.wv.offset, l.wv.byte_len);
            gguf.advise_willneed_range(l.wo.offset, l.wo.byte_len);
            gguf.advise_willneed_range(l.wqkv_gate.offset, l.wqkv_gate.byte_len);
            gguf.advise_willneed_range(l.ffn_gate_inp.offset, l.ffn_gate_inp.byte_len);
        }
        gguf.advise_willneed_range(output_weight.offset, output_weight.byte_len);

        Ok(Self {
            config,
            token_embd,
            token_embd_norm,
            output_norm,
            output_res_query,
            output_weight,
            phys_layers,
            loop_ctrls,
        })
    }

    /// Embed a single token ID using raw `token_embd` without `token_embd_norm` (for DSpark anchor).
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
    pub(crate) fn output_weight(&self) -> MatrixRef {
        self.output_weight
    }

    /// Batched forward pass for fast Inkling-2 prefill AND lossless DSpark speculative verification.
    /// Reads every dense projection once across `batch` tokens via `matmat` and groups active MoE
    /// experts across all tokens in ONE thread-pool dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_with_taps(
        &self,
        gguf: &GgufFile,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        st: &mut Inkling2State,
        compute_last_logits: bool,
        compute_all_logits: bool,
        mut logits_out: Option<&mut [f32]>,
        tap_layers: &[usize],
        mut tapped_out: Option<&mut Vec<f32>>,
        record_conv_steps: bool,
    ) -> Result<()> {
        let batch = tokens.len();
        if batch == 0 {
            return Ok(());
        }
        if batch == 1 {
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
        let end_pos = start_pos + batch - 1;
        if end_pos >= cfg.max_ctx {
            return Err(PocketError::ContextExceeded {
                pos: end_pos,
                max_ctx: cfg.max_ctx,
            });
        }

        let n_embd = cfg.n_embd;
        let prof = std::env::var_os("POCKET_PROFILE").is_some();
        let t_b0 = if prof { Some(std::time::Instant::now()) } else { None };
        let mut p_ns = [0u64; 8]; // 0=mix+ctrl, 1=attn_proj, 2=attn+wo, 3=router, 4=moe, 5=conv+misc, 6=lm
        let mut tot_uniq_exps = 0usize;
        let n_taps = tap_layers.len();
        if let Some(ref mut tout) = tapped_out {
            tout.resize(batch * n_taps * n_embd, 0.0);
        }
        if record_conv_steps {
            let need = st.conv_hist.len();
            if st.conv_hist_steps.len() < batch {
                st.conv_hist_steps.resize_with(batch, || vec![0.0; need]);
            }
            for step in st.conv_hist_steps.iter_mut().take(batch) {
                if step.len() != need {
                    step.resize(need, 0.0);
                }
            }
        }

        // Ensure zero-alloc batch scratchpad covers `batch`
        st.batch.ensure(cfg, batch);
        st.batch.blocks_norm_len = 0;
        st.batch.bank_norm_len = 0;

        // 1. Token embeddings + token_embd_norm for all `batch` tokens
        for (t, &tok) in tokens.iter().enumerate() {
            self.embed_token_raw(gguf, tok, &mut st.inp_sa);
            rms_norm(
                &mut st.batch.cur[t * n_embd..(t + 1) * n_embd],
                &st.inp_sa,
                &self.token_embd_norm,
                cfg.rms_norm_eps,
            );
        }

        for t in 0..batch {
            let ratio = ((start_pos + t + 1) as f32 / cfg.log_scale_floor).max(1.0);
            st.batch.taus[t] = 1.0 + cfg.log_scale_alpha * ratio.ln();
        }

        let mut visit = 0usize;

        let capture_tap = |v: usize, vecs: &[f32], tout: &mut Option<&mut Vec<f32>>| {
            if let Some(ref mut buf) = tout {
                for (ti, &tl) in tap_layers.iter().enumerate() {
                    if tl == v {
                        for t in 0..batch {
                            let dst_off = (t * n_taps + ti) * n_embd;
                            buf[dst_off..dst_off + n_embd]
                                .copy_from_slice(&vecs[t * n_embd..(t + 1) * n_embd]);
                        }
                    }
                }
            }
        };

        let bn = batch * n_embd;
        if cfg.n_passes > 1 && cfg.core_end > cfg.core_start {
            // Prelude: physical layers 0..core_start
            for il in 0..cfg.core_start {
                capture_tap(visit, &st.batch.cur[..bn], &mut tapped_out);
                visit += 1;
                self.run_layer_batch(
                    gguf, il, il, start_pos, batch, kv, st,
                    None, false, record_conv_steps, prof, &mut p_ns, &mut tot_uniq_exps,
                );
            }

            st.batch.prelude[..bn].copy_from_slice(&st.batch.cur[..bn]);
            let prelude_blocks_len = st.batch.blocks_norm_len;

            for pass in 0..cfg.n_passes {
                if pass > 0 {
                    st.batch.bank_norm_len = 0;
                    if st.batch.blocks_norm_len > prelude_blocks_len + 1 {
                        let start_idx = prelude_blocks_len + 1;
                        let end_idx = st.batch.blocks_norm_len;
                        for bi in start_idx..end_idx {
                            let dst_idx = st.batch.bank_norm_len;
                            st.batch.bank_norm_len += 1;
                            if dst_idx >= st.batch.bank_norm.len() {
                                st.batch.bank_norm.push(vec![0.0; bn]);
                            } else if st.batch.bank_norm[dst_idx].len() < bn {
                                st.batch.bank_norm[dst_idx].resize(bn, 0.0);
                            }
                            st.batch.bank_norm[dst_idx][..bn]
                                .copy_from_slice(&st.batch.blocks_norm[bi][..bn]);
                        }
                    }
                    let dst_idx = st.batch.bank_norm_len;
                    st.batch.bank_norm_len += 1;
                    if dst_idx >= st.batch.bank_norm.len() {
                        st.batch.bank_norm.push(vec![0.0; bn]);
                    } else if st.batch.bank_norm[dst_idx].len() < bn {
                        st.batch.bank_norm[dst_idx].resize(bn, 0.0);
                    }
                    for t in 0..batch {
                        rms_norm_no_gamma(
                            &mut st.batch.bank_norm[dst_idx][t * n_embd..(t + 1) * n_embd],
                            &st.batch.cur[t * n_embd..(t + 1) * n_embd],
                            1e-6,
                        );
                    }
                    st.batch.cur[..bn].copy_from_slice(&st.batch.prelude[..bn]);
                    st.batch.blocks_norm_len = prelude_blocks_len;
                }

                for ip in cfg.core_start..cfg.core_end {
                    let il = if pass == 0 {
                        ip
                    } else {
                        cfg.n_phys + (pass - 1) * (cfg.core_end - cfg.core_start) + (ip - cfg.core_start)
                    };
                    capture_tap(visit, &st.batch.cur[..bn], &mut tapped_out);
                    visit += 1;
                    if pass == 0 {
                        self.run_layer_batch(
                            gguf, il, ip, start_pos, batch, kv, st,
                            None, false, record_conv_steps, prof, &mut p_ns, &mut tot_uniq_exps,
                        );
                    } else {
                        let lctrl = &self.loop_ctrls[ip - cfg.core_start];
                        let b_len = st.batch.bank_norm_len;
                        for t in 0..batch {
                            mix_prenorm_batch_tok(
                                &st.batch.bank_norm[..b_len], None, t, &lctrl.msg_query, 4, n_embd,
                                &mut st.batch.msg_buf[t * 4 * n_embd..(t + 1) * 4 * n_embd],
                            );
                        }
                        self.run_layer_batch(
                            gguf, il, ip, start_pos, batch, kv, st,
                            Some(lctrl), true, record_conv_steps, prof, &mut p_ns, &mut tot_uniq_exps,
                        );
                    }
                }
            }

            // Postlude: physical layers core_end..n_phys
            for il in cfg.core_end..cfg.n_phys {
                capture_tap(visit, &st.batch.cur[..bn], &mut tapped_out);
                visit += 1;
                self.run_layer_batch(
                    gguf, il, il, start_pos, batch, kv, st,
                    None, false, record_conv_steps, prof, &mut p_ns, &mut tot_uniq_exps,
                );
            }
        } else {
            for il in 0..cfg.n_phys {
                capture_tap(visit, &st.batch.cur[..bn], &mut tapped_out);
                visit += 1;
                self.run_layer_batch(
                    gguf, il, il, start_pos, batch, kv, st,
                    None, false, record_conv_steps, prof, &mut p_ns, &mut tot_uniq_exps,
                );
            }
        }

        kv.len = (start_pos + batch).max(kv.len);

        let need_final_norm =
            compute_all_logits || compute_last_logits || tap_layers.contains(&visit);
        if need_final_norm {
            let b_len = st.batch.blocks_norm_len;
            for t in 0..batch {
                mix_with_cur_batch_tok(
                    &st.batch.blocks_norm[..b_len],
                    &st.batch.cur[t * n_embd..(t + 1) * n_embd],
                    t,
                    &self.output_res_query,
                    1,
                    n_embd,
                    &mut st.out_mixed,
                );
                rms_norm(
                    &mut st.batch.out_normed[t * n_embd..(t + 1) * n_embd],
                    &st.out_mixed,
                    &self.output_norm,
                    cfg.rms_norm_eps,
                );
            }
            capture_tap(visit, &st.batch.out_normed[..bn], &mut tapped_out);

            if let Some(ref mut logits) = logits_out {
                let t_lm = if prof { Some(std::time::Instant::now()) } else { None };
                let n_unp = cfg.vocab_unpadded;
                let cap = cfg.final_logit_softcap;
                if compute_all_logits {
                    let need_pad = batch * cfg.vocab_padded;
                    if st.batch.pad_all.len() < need_pad {
                        st.batch.pad_all.resize(need_pad, 0.0);
                    }
                    matmat(
                        self.output_weight.ggml_type,
                        slice_matrix(gguf, self.output_weight),
                        self.output_weight.nrows,
                        self.output_weight.ncols,
                        batch,
                        &st.batch.out_normed[..bn],
                        &mut st.batch.pad_all[..need_pad],
                    );
                    for t in 0..batch {
                        let src = &st.batch.pad_all[t * cfg.vocab_padded..t * cfg.vocab_padded + n_unp];
                        let dst = &mut logits[t * n_unp..(t + 1) * n_unp];
                        if cap > 0.0 {
                            let inv_cap = 1.0 / cap;
                            for i in 0..n_unp {
                                dst[i] = cap * (src[i] * inv_cap).tanh();
                            }
                        } else {
                            dst.copy_from_slice(src);
                        }
                    }
                } else if compute_last_logits {
                    let last = &st.batch.out_normed[(batch - 1) * n_embd..batch * n_embd];
                    matvec(
                        self.output_weight.ggml_type,
                        slice_matrix(gguf, self.output_weight),
                        self.output_weight.nrows,
                        self.output_weight.ncols,
                        last,
                        &mut st.logits_padded,
                        &mut st.act_cache,
                    );
                    let n_out = n_unp.min(logits.len()).min(st.logits_padded.len());
                    if cap > 0.0 {
                        let inv_cap = 1.0 / cap;
                        for i in 0..n_out {
                            logits[i] = cap * (st.logits_padded[i] * inv_cap).tanh();
                        }
                    } else {
                        logits[..n_out].copy_from_slice(&st.logits_padded[..n_out]);
                    }
                }
                if let Some(t) = t_lm {
                    p_ns[6] += t.elapsed().as_nanos() as u64;
                }
            }
        }

        if let Some(t0) = t_b0 {
            let tot = t0.elapsed().as_secs_f64() * 1000.0;
            let m = |i: usize| p_ns[i] as f64 / 1e6;
            eprintln!(
                "[INK_BPROF B={batch} pos={start_pos}] tot={tot:.1}ms ({:.1}ms/t) | mix+ctrl={:.1}ms attn_proj={:.1}ms attn+wo={:.1}ms router={:.1}ms moe={:.1}ms(avg_exp={:.1}) lm={:.1}ms",
                tot / batch as f64, m(0), m(1), m(2), m(3), m(4), tot_uniq_exps as f64 / visit.max(1) as f64, m(6)
            );
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_batch(
        &self,
        gguf: &GgufFile,
        il: usize,
        ip: usize,
        start_pos: usize,
        batch: usize,
        kv: &mut KvCache,
        st: &mut Inkling2State,
        loop_ctrl: Option<&Inkling2LoopCtrl>,
        use_msg: bool,
        record_conv_steps: bool,
        prof: bool,
        p_ns: &mut [u64; 8],
        tot_uniq_exps: &mut usize,
    ) {
        let cfg = &self.config;
        let layer = &self.phys_layers[ip];
        let n_embd = cfg.n_embd;
        let kv_dim = cfg.kv_dim();
        let q_dim = cfg.q_dim();
        let is_swa = layer.is_swa;
        let bn = batch * n_embd;
        let bq = batch * q_dim;
        let bkv = batch * kv_dim;
        let br = batch * cfg.n_head * cfg.n_rel;
        let bsinks = batch * cfg.n_head;
        let bexp = batch * cfg.n_expert;
        let b_len = st.batch.blocks_norm_len;

        st.batch.inp_sa[..bn].copy_from_slice(&st.batch.cur[..bn]);
        let t_p0 = if prof { Some(std::time::Instant::now()) } else { None };

        // 1. Attention residual mix
        if let Some(arq) = &layer.attn_res_query {
            if is_swa {
                for t in 0..batch {
                    mix_with_cur_batch_tok(
                        &st.batch.blocks_norm[..b_len],
                        &st.batch.cur[t * n_embd..(t + 1) * n_embd],
                        t,
                        arq,
                        1,
                        n_embd,
                        &mut st.batch.inp_q[t * n_embd..(t + 1) * n_embd],
                    );
                }
                let (iq, ik) = (&st.batch.inp_q[..bn], &mut st.batch.inp_k[..bn]);
                ik.copy_from_slice(iq);
                st.batch.inp_v[..bn].copy_from_slice(&st.batch.inp_q[..bn]);
            } else {
                for t in 0..batch {
                    mix_with_cur_batch_tok(
                        &st.batch.blocks_norm[..b_len],
                        &st.batch.cur[t * n_embd..(t + 1) * n_embd],
                        t,
                        arq,
                        3,
                        n_embd,
                        &mut st.batch.m3[..3 * n_embd],
                    );
                    st.batch.inp_q[t * n_embd..(t + 1) * n_embd].copy_from_slice(&st.batch.m3[0..n_embd]);
                    st.batch.inp_k[t * n_embd..(t + 1) * n_embd].copy_from_slice(&st.batch.m3[n_embd..2 * n_embd]);
                    st.batch.inp_v[t * n_embd..(t + 1) * n_embd].copy_from_slice(&st.batch.m3[2 * n_embd..3 * n_embd]);
                }
            }
        } else {
            st.batch.inp_q[..bn].copy_from_slice(&st.batch.cur[..bn]);
            st.batch.inp_k[..bn].copy_from_slice(&st.batch.cur[..bn]);
            st.batch.inp_v[..bn].copy_from_slice(&st.batch.cur[..bn]);
        }

        // 2. Cross-pass loop controllers (zero-alloc batched matmat!)
        if let (Some(lc), true) = (loop_ctrl, use_msg) {
            let bs = &mut st.batch;
            apply_control_batch(
                gguf, &mut bs.inp_q[..bn], &bs.msg_buf[..batch * 4 * n_embd], 0, lc, batch, n_embd, cfg.gate_rank,
                &mut bs.ctrl_in, &mut bs.ctrl_h, &mut bs.ctrl_gain, &mut bs.ctrl_fgt,
            );
            apply_control_batch(
                gguf, &mut bs.inp_k[..bn], &bs.msg_buf[..batch * 4 * n_embd], 1, lc, batch, n_embd, cfg.gate_rank,
                &mut bs.ctrl_in, &mut bs.ctrl_h, &mut bs.ctrl_gain, &mut bs.ctrl_fgt,
            );
            apply_control_batch(
                gguf, &mut bs.inp_v[..bn], &bs.msg_buf[..batch * 4 * n_embd], 2, lc, batch, n_embd, cfg.gate_rank,
                &mut bs.ctrl_in, &mut bs.ctrl_h, &mut bs.ctrl_gain, &mut bs.ctrl_fgt,
            );
        }

        // 3. Attention input RMSNorms
        if is_swa {
            let nw = layer.attn_norm.as_deref().unwrap();
            for t in 0..batch {
                rms_norm(&mut st.batch.norm_q[t * n_embd..(t + 1) * n_embd], &st.batch.inp_q[t * n_embd..(t + 1) * n_embd], nw, cfg.rms_norm_eps);
            }
            if use_msg {
                for t in 0..batch {
                    rms_norm(&mut st.batch.norm_k[t * n_embd..(t + 1) * n_embd], &st.batch.inp_k[t * n_embd..(t + 1) * n_embd], nw, cfg.rms_norm_eps);
                    rms_norm(&mut st.batch.norm_v[t * n_embd..(t + 1) * n_embd], &st.batch.inp_v[t * n_embd..(t + 1) * n_embd], nw, cfg.rms_norm_eps);
                }
            } else {
                st.batch.norm_k[..bn].copy_from_slice(&st.batch.norm_q[..bn]);
                st.batch.norm_v[..bn].copy_from_slice(&st.batch.norm_q[..bn]);
            }
        } else {
            let nq = layer.attn_q_inp_norm.as_deref().unwrap();
            let nk = layer.attn_k_inp_norm.as_deref().unwrap();
            let nv = layer.attn_v_inp_norm.as_deref().unwrap();
            for t in 0..batch {
                rms_norm(&mut st.batch.norm_q[t * n_embd..(t + 1) * n_embd], &st.batch.inp_q[t * n_embd..(t + 1) * n_embd], nq, cfg.rms_norm_eps);
                rms_norm(&mut st.batch.norm_k[t * n_embd..(t + 1) * n_embd], &st.batch.inp_k[t * n_embd..(t + 1) * n_embd], nk, cfg.rms_norm_eps);
                rms_norm(&mut st.batch.norm_v[t * n_embd..(t + 1) * n_embd], &st.batch.inp_v[t * n_embd..(t + 1) * n_embd], nv, cfg.rms_norm_eps);
            }
        }

        if let Some(t) = t_p0 { p_ns[0] += t.elapsed().as_nanos() as u64; }
        let t_p1 = if prof { Some(std::time::Instant::now()) } else { None };
        // 4. Batched Q, K, V, R, sinks, gate (+ dynamic conv taps) projections via `matmat`!
        matmat(layer.wq.ggml_type, slice_matrix(gguf, layer.wq), layer.wq.nrows, layer.wq.ncols, batch, &st.batch.norm_q[..bn], &mut st.batch.q_b[..bq]);
        matmat(layer.wk.ggml_type, slice_matrix(gguf, layer.wk), layer.wk.nrows, layer.wk.ncols, batch, &st.batch.norm_k[..bn], &mut st.batch.k_b[..bkv]);
        matmat(layer.wv.ggml_type, slice_matrix(gguf, layer.wv), layer.wv.nrows, layer.wv.ncols, batch, &st.batch.norm_v[..bn], &mut st.batch.v_b[..bkv]);
        matmat(layer.attn_rel.ggml_type, slice_matrix(gguf, layer.attn_rel), layer.attn_rel.nrows, layer.attn_rel.ncols, batch, &st.batch.norm_q[..bn], &mut st.batch.r_b[..br]);
        matmat(layer.attn_sink_proj.ggml_type, slice_matrix(gguf, layer.attn_sink_proj), layer.attn_sink_proj.nrows, layer.attn_sink_proj.ncols, batch, &st.batch.norm_q[..bn], &mut st.batch.sinks_b[..bsinks]);
        matmat(layer.wqkv_gate.ggml_type, slice_matrix(gguf, layer.wqkv_gate), layer.wqkv_gate.nrows, layer.wqkv_gate.ncols, batch, &st.batch.norm_q[..bn], &mut st.batch.gate_b[..bq]);

        let has_k_dyn = if let Some(cp) = layer.attn_k_conv_proj {
            let need = batch * cp.nrows;
            if st.batch.k_dyn_b.len() < need {
                st.batch.k_dyn_b.resize(need, 0.0);
            }
            matmat(cp.ggml_type, slice_matrix(gguf, cp), cp.nrows, cp.ncols, batch, &st.batch.norm_k[..bn], &mut st.batch.k_dyn_b[..need]);
            true
        } else {
            false
        };
        let has_v_dyn = if let Some(cp) = layer.attn_v_conv_proj {
            let need = batch * cp.nrows;
            if st.batch.v_dyn_b.len() < need {
                st.batch.v_dyn_b.resize(need, 0.0);
            }
            matmat(cp.ggml_type, slice_matrix(gguf, cp), cp.nrows, cp.ncols, batch, &st.batch.norm_v[..bn], &mut st.batch.v_dyn_b[..need]);
            true
        } else {
            false
        };

        if let Some(t) = t_p1 { p_ns[1] += t.elapsed().as_nanos() as u64; }
        let t_p2 = if prof { Some(std::time::Instant::now()) } else { None };
        // Causal short convolutions + Q/K/R clip + V-norm + KV write per token in sequence
        let dyn_stride = cfg.n_conv * cfg.n_head_kv;
        for t in 0..batch {
            let kd = if has_k_dyn { Some(&st.batch.k_dyn_b[t * dyn_stride..(t + 1) * dyn_stride]) } else { None };
            let k_hist_off = il * st.slot_stride;
            let k_hist_len = kv_dim * st.hist_len;
            convolve_step(
                &st.batch.k_b[t * kv_dim..(t + 1) * kv_dim],
                &layer.attn_k_conv,
                kd,
                cfg.n_conv,
                cfg.n_head_kv,
                &mut st.conv_hist[k_hist_off..k_hist_off + k_hist_len],
                &mut st.batch.k_conv_b[t * kv_dim..(t + 1) * kv_dim],
            );
            if record_conv_steps {
                st.conv_hist_steps[t][k_hist_off..k_hist_off + k_hist_len]
                    .copy_from_slice(&st.conv_hist[k_hist_off..k_hist_off + k_hist_len]);
            }

            let vd = if has_v_dyn { Some(&st.batch.v_dyn_b[t * dyn_stride..(t + 1) * dyn_stride]) } else { None };
            let v_hist_off = il * st.slot_stride + kv_dim * st.hist_len;
            convolve_step(
                &st.batch.v_b[t * kv_dim..(t + 1) * kv_dim],
                &layer.attn_v_conv,
                vd,
                cfg.n_conv,
                cfg.n_head_kv,
                &mut st.conv_hist[v_hist_off..v_hist_off + k_hist_len],
                &mut st.batch.v_conv_b[t * kv_dim..(t + 1) * kv_dim],
            );
            if record_conv_steps {
                st.conv_hist_steps[t][v_hist_off..v_hist_off + k_hist_len]
                    .copy_from_slice(&st.conv_hist[v_hist_off..v_hist_off + k_hist_len]);
            }

            let tau = st.batch.taus[t];
            for h in 0..cfg.n_head {
                let qh = &mut st.batch.q_b[t * q_dim + h * cfg.head_dim..t * q_dim + (h + 1) * cfg.head_dim];
                l2_clip_inplace(qh, Some(&layer.attn_q_clip[h * cfg.head_dim..(h + 1) * cfg.head_dim]), cfg.qk_clip);
                let r_off = t * cfg.n_head * cfg.n_rel + h * cfg.n_rel;
                let rh = &mut st.batch.r_b[r_off..r_off + cfg.n_rel];
                l2_clip_inplace(rh, Some(&layer.attn_rel_clip[h * cfg.n_rel..(h + 1) * cfg.n_rel]), cfg.rel_clip);
                if !is_swa {
                    for x in qh.iter_mut() { *x *= tau; }
                    for x in rh.iter_mut() { *x *= tau; }
                }
            }
            for h in 0..cfg.n_head_kv {
                let kh = &mut st.batch.k_conv_b[t * kv_dim + h * cfg.head_dim..t * kv_dim + (h + 1) * cfg.head_dim];
                l2_clip_inplace(kh, None, cfg.qk_clip);
                let vh = &mut st.batch.v_conv_b[t * kv_dim + h * cfg.head_dim..t * kv_dim + (h + 1) * cfg.head_dim];
                rms_norm_no_gamma_inplace(vh, cfg.rms_norm_eps);
            }
            kv.write_kv(il, start_pos + t, &st.batch.k_conv_b[t * kv_dim..(t + 1) * kv_dim], &st.batch.v_conv_b[t * kv_dim..(t + 1) * kv_dim]);
        }

        // 5. Causal NoPE Attention + rel bias + zero-sink softmax + output gate
        let heads_per_kv = cfg.n_head / cfg.n_head_kv;
        let inv_sqrt_d = 1.0 / (cfg.head_dim as f32).sqrt();
        let n_extent = if is_swa { cfg.n_swa } else { cfg.n_rel_extent };
        st.batch.att_out_b[..bq].fill(0.0);

        for t in 0..batch {
            let pos = start_pos + t;
            let start_k = if is_swa { (pos + 1).saturating_sub(cfg.n_swa) } else { 0 };
            let n_attend = pos + 1 - start_k;
            for h in 0..cfg.n_head {
                let kv_h = h / heads_per_kv;
                let q_head = &st.batch.q_b[t * q_dim + h * cfg.head_dim..t * q_dim + (h + 1) * cfg.head_dim];
                let r_off = t * cfg.n_head * cfg.n_rel + h * cfg.n_rel;
                let r_head = &st.batch.r_b[r_off..r_off + cfg.n_rel];
                let sink_h = st.batch.sinks_b[t * cfg.n_head + h];

                let mut max_s = 0.0f32;
                for ti in 0..n_attend {
                    let pk = start_k + ti;
                    let dist = pos - pk;
                    let rel_b = if dist < n_extent {
                        dot_f32(&layer.attn_rel_bias[dist * cfg.n_rel..(dist + 1) * cfg.n_rel], r_head)
                    } else {
                        0.0
                    };
                    let sc = kv.dot_k_head(il, pk, kv_h, cfg.head_dim, q_head) * inv_sqrt_d + rel_b - sink_h;
                    st.att_scores[ti] = sc;
                    if sc > max_s { max_s = sc; }
                }
                let mut sum_e = (-max_s).exp();
                for ti in 0..n_attend {
                    let e = (st.att_scores[ti] - max_s).exp();
                    st.att_scores[ti] = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e.max(1e-12);
                let out_head = &mut st.batch.att_out_b[t * q_dim + h * cfg.head_dim..t * q_dim + (h + 1) * cfg.head_dim];
                for ti in 0..n_attend {
                    let w = st.att_scores[ti] * inv_sum;
                    kv.axpy_v_head(il, start_k + ti, kv_h, cfg.head_dim, out_head, w);
                }
            }
        }
        for i in 0..bq {
            st.batch.att_out_b[i] *= 1.0 / (1.0 + (-st.batch.gate_b[i]).exp());
        }

        // Batched wo + post-attn causal short conv
        matmat(layer.wo.ggml_type, slice_matrix(gguf, layer.wo), layer.wo.nrows, layer.wo.ncols, batch, &st.batch.att_out_b[..bq], &mut st.batch.wo_out_b[..bn]);
        let ap_hist_off = il * st.slot_stride + 2 * kv_dim * st.hist_len;
        let emb_hist_len = n_embd * st.hist_len;
        for t in 0..batch {
            convolve_step(
                &st.batch.wo_out_b[t * n_embd..(t + 1) * n_embd],
                &layer.attn_post_conv,
                None,
                cfg.n_conv,
                1,
                &mut st.conv_hist[ap_hist_off..ap_hist_off + emb_hist_len],
                &mut st.batch.attn_post_b[t * n_embd..(t + 1) * n_embd],
            );
            if record_conv_steps {
                st.conv_hist_steps[t][ap_hist_off..ap_hist_off + emb_hist_len]
                    .copy_from_slice(&st.conv_hist[ap_hist_off..ap_hist_off + emb_hist_len]);
            }
        }

        // 6. Block boundary rule
        if ip % cfg.attn_res_block_size == 0 {
            let idx = st.batch.blocks_norm_len;
            st.batch.blocks_norm_len += 1;
            if idx >= st.batch.blocks_norm.len() {
                st.batch.blocks_norm.push(vec![0.0; bn]);
            } else if st.batch.blocks_norm[idx].len() < bn {
                st.batch.blocks_norm[idx].resize(bn, 0.0);
            }
            for t in 0..batch {
                rms_norm_no_gamma(
                    &mut st.batch.blocks_norm[idx][t * n_embd..(t + 1) * n_embd],
                    &st.batch.inp_sa[t * n_embd..(t + 1) * n_embd],
                    1e-6,
                );
            }
            st.batch.ffn_inp_b[..bn].copy_from_slice(&st.batch.attn_post_b[..bn]);
        } else {
            for i in 0..bn {
                st.batch.ffn_inp_b[i] = st.batch.inp_sa[i] + st.batch.attn_post_b[i];
            }
        }

        if let Some(t) = t_p2 { p_ns[2] += t.elapsed().as_nanos() as u64; }
        let t_p0b = if prof { Some(std::time::Instant::now()) } else { None };
        // 7. MoE FFN input
        let b_len2 = st.batch.blocks_norm_len;
        for t in 0..batch {
            mix_with_cur_batch_tok(
                &st.batch.blocks_norm[..b_len2],
                &st.batch.ffn_inp_b[t * n_embd..(t + 1) * n_embd],
                t,
                &layer.ffn_res_query,
                1,
                n_embd,
                &mut st.batch.ffn_mixed_b[t * n_embd..(t + 1) * n_embd],
            );
        }
        if let (Some(lc), true) = (loop_ctrl, use_msg) {
            let bs = &mut st.batch;
            apply_control_batch(
                gguf, &mut bs.ffn_mixed_b[..bn], &bs.msg_buf[..batch * 4 * n_embd], 3, lc, batch, n_embd, cfg.gate_rank,
                &mut bs.ctrl_in, &mut bs.ctrl_h, &mut bs.ctrl_gain, &mut bs.ctrl_fgt,
            );
        }
        for t in 0..batch {
            rms_norm(&mut st.batch.ffn_normed_b[t * n_embd..(t + 1) * n_embd], &st.batch.ffn_mixed_b[t * n_embd..(t + 1) * n_embd], &layer.ffn_norm, cfg.rms_norm_eps);
        }

        if let Some(t) = t_p0b { p_ns[0] += t.elapsed().as_nanos() as u64; }
        let t_p3 = if prof { Some(std::time::Instant::now()) } else { None };
        // 8. Batched router + grouped-expert Sparse MoE!
        matmat(layer.ffn_gate_inp.ggml_type, slice_matrix(gguf, layer.ffn_gate_inp), layer.ffn_gate_inp.nrows, layer.ffn_gate_inp.ncols, batch, &st.batch.ffn_normed_b[..bn], &mut st.batch.router_b[..bexp]);

        let k_used = cfg.n_expert_used.min(cfg.n_expert);
        let bias_opt = layer.ffn_exp_probs_b.as_deref();
        for b in st.batch.buckets.iter_mut() {
            b.clear();
        }

        for t in 0..batch {
            let rl = &st.batch.router_b[t * cfg.n_expert..(t + 1) * cfg.n_expert];
            let mut top_idx = [0usize; 16];
            let mut top_sel = [f32::NEG_INFINITY; 16];
            let mut top_prob = [0.0f32; 16];
            for e in 0..cfg.n_expert {
                let p = 1.0 / (1.0 + (-rl[e]).exp());
                let sel = if let Some(b) = bias_opt { p + b[e] } else { p };
                if sel > top_sel[k_used - 1] {
                    let mut pos_ins = k_used - 1;
                    while pos_ins > 0 && sel > top_sel[pos_ins - 1] {
                        top_sel[pos_ins] = top_sel[pos_ins - 1];
                        top_idx[pos_ins] = top_idx[pos_ins - 1];
                        top_prob[pos_ins] = top_prob[pos_ins - 1];
                        pos_ins -= 1;
                    }
                    top_sel[pos_ins] = sel;
                    top_idx[pos_ins] = e;
                    top_prob[pos_ins] = p;
                }
            }
            let mut w_sum = 0.0f32;
            for j in 0..k_used { w_sum += top_prob[j]; }
            let inv_w = cfg.expert_weights_scale / (w_sum + 1e-20);
            for j in 0..k_used {
                st.batch.buckets[top_idx[j]].push((t, top_prob[j] * inv_w));
            }
        }
        // Populate pre-allocated `active_experts` without reallocating inner Vecs
        let mut active_len = 0usize;
        for e in 0..cfg.n_expert {
            if !st.batch.buckets[e].is_empty() {
                if active_len < st.batch.active_experts.len() {
                    st.batch.active_experts[active_len].0 = e;
                    st.batch.active_experts[active_len].1.clear();
                    st.batch.active_experts[active_len].1.extend_from_slice(&st.batch.buckets[e]);
                } else {
                    st.batch.active_experts.push((e, st.batch.buckets[e].clone()));
                }
                active_len += 1;
            }
        }
        *tot_uniq_exps += active_len;
        if let Some(t) = t_p3 { p_ns[3] += t.elapsed().as_nanos() as u64; }
        let t_p4 = if prof { Some(std::time::Instant::now()) } else { None };

        st.batch.moe_sum_b[..bn].fill(0.0);
        moe_inkling2_grouped_batch(
            layer.ffn_gate_up_exps.ggml_type,
            layer.ffn_gate_up_exps.slice_all(gguf),
            layer.ffn_gate_up_exps.expert_bytes,
            layer.ffn_gate_up_exps.row_bytes,
            layer.ffn_gate_up_scale.as_deref(),
            layer.ffn_down_exps.ggml_type,
            layer.ffn_down_exps.slice_all(gguf),
            layer.ffn_down_exps.expert_bytes,
            layer.ffn_down_exps.row_bytes,
            layer.ffn_down_scale.as_deref(),
            n_embd,
            cfg.n_ff_exp,
            cfg.situ_beta,
            cfg.situ_linear_beta,
            batch,
            &st.batch.ffn_normed_b[..bn],
            &st.batch.active_experts[..active_len],
            &mut st.batch.moe_sum_b[..bn],
        );

        if let Some(t) = t_p4 { p_ns[4] += t.elapsed().as_nanos() as u64; }
        // Post-FFN short conv + residual add
        let fp_hist_off = il * st.slot_stride + (2 * kv_dim + n_embd) * st.hist_len;
        for t in 0..batch {
            convolve_step(
                &st.batch.moe_sum_b[t * n_embd..(t + 1) * n_embd],
                &layer.ffn_post_conv,
                None,
                cfg.n_conv,
                1,
                &mut st.conv_hist[fp_hist_off..fp_hist_off + emb_hist_len],
                &mut st.batch.ffn_post_b[t * n_embd..(t + 1) * n_embd],
            );
            if record_conv_steps {
                st.conv_hist_steps[t][fp_hist_off..fp_hist_off + emb_hist_len]
                    .copy_from_slice(&st.conv_hist[fp_hist_off..fp_hist_off + emb_hist_len]);
            }
        }
        for i in 0..bn {
            st.batch.cur[i] = st.batch.ffn_inp_b[i] + st.batch.ffn_post_b[i];
        }
    }

    /// Run ONE token at `pos` through all 48 logical layer visits (`6 + 12*3 + 6`),
    /// updating KV cache + recurrent conv states, and optionally writing unpadded logits.
    pub fn forward_token(
        &self,
        gguf: &GgufFile,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        st: &mut Inkling2State,
        logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
        self.forward_token_with_taps(gguf, token_id, pos, kv, st, logits_out, &[], None, false)
    }

    /// Fast single-token forward pass with optional hidden-state tapping (for DSpark)
    /// and conv-history snapshot recording (for adaptive speculative bypass steps).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token_with_taps(
        &self,
        gguf: &GgufFile,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        st: &mut Inkling2State,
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

        let n_embd = cfg.n_embd;
        let prof = std::env::var_os("POCKET_PROFILE").is_some();
        let t_tok0 = if prof { Some(std::time::Instant::now()) } else { None };
        let mut p_ns = [0u64; 8]; // 0=mix+ctrl, 1=attn_proj, 2=attn_core+wo, 3=router, 4=moe_gu, 5=moe_dn, 6=lm_head, 7=conv

        // 1. Token embedding + token_embd_norm (RMSNorm)
        let row_bytes =
            (self.token_embd.ncols / self.token_embd.ggml_type.block_size()) * self.token_embd.ggml_type.type_size();
        let tid = (token_id as usize).min(self.token_embd.nrows.saturating_sub(1));
        let off = self.token_embd.offset + tid * row_bytes;
        dequantize_row(
            self.token_embd.ggml_type,
            &gguf.raw_bytes()[off..off + row_bytes],
            &mut st.inp_sa,
        );
        rms_norm(&mut st.cur, &st.inp_sa, &self.token_embd_norm, cfg.rms_norm_eps);

        // Log-scale multiplier tau for full-attention layers
        let ratio = ((pos + 1) as f32 / cfg.log_scale_floor).max(1.0);
        let tau = 1.0 + cfg.log_scale_alpha * ratio.ln();

        // Block attention residual stack: store already RMS-normalized (gamma-free, 1e-6) block states!
        // Since `mix` ONLY ever reads `rms_norm(b, 1e-6)` for both keys and values, caching normalized
        // blocks avoids redundant normalizations across all 48 visits!
        let mut blocks_norm: Vec<Vec<f32>> = Vec::with_capacity(8);
        let n_taps = tap_layers.len();
        if let Some(ref mut tout) = tapped_out {
            tout.resize(n_taps * n_embd, 0.0);
        }
        let mut visit = 0usize;
        let capture_tap = |v: usize, vec_cur: &[f32], tout: &mut Option<&mut Vec<f32>>| {
            if let Some(ref mut buf) = tout {
                for (ti, &tl) in tap_layers.iter().enumerate() {
                    if tl == v {
                        buf[ti * n_embd..(ti + 1) * n_embd].copy_from_slice(&vec_cur[..n_embd]);
                    }
                }
            }
        };

        if cfg.n_passes > 1 && cfg.core_end > cfg.core_start {
            // Prelude: physical layers 0..core_start
            for il in 0..cfg.core_start {
                capture_tap(visit, &st.cur, &mut tapped_out);
                visit += 1;
                self.run_layer(gguf, il, il, pos, tau, kv, st, &mut blocks_norm, None, None, prof, &mut p_ns);
            }

            // Save prelude output & prelude block stack
            st.prelude.copy_from_slice(&st.cur);
            let prelude_blocks_len = blocks_norm.len();

            // Looped core: passes 0..n_passes over physical layers core_start..core_end
            let mut bank_norm: Vec<Vec<f32>> = Vec::with_capacity(4);
            for pass in 0..cfg.n_passes {
                if pass > 0 {
                    // bank = [blocks[prelude_len + 1 ..], norm(prev_pass_cur)]
                    bank_norm.clear();
                    if blocks_norm.len() > prelude_blocks_len + 1 {
                        bank_norm.extend_from_slice(&blocks_norm[prelude_blocks_len + 1..]);
                    }
                    let mut norm_bank_out = vec![0.0f32; n_embd];
                    rms_norm_no_gamma(&mut norm_bank_out, &st.cur, 1e-6);
                    bank_norm.push(norm_bank_out);

                    // Reset cur & blocks to prelude state for this pass
                    st.cur.copy_from_slice(&st.prelude);
                    blocks_norm.truncate(prelude_blocks_len);
                }

                for ip in cfg.core_start..cfg.core_end {
                    let il = if pass == 0 {
                        ip
                    } else {
                        cfg.n_phys + (pass - 1) * (cfg.core_end - cfg.core_start) + (ip - cfg.core_start)
                    };
                    capture_tap(visit, &st.cur, &mut tapped_out);
                    visit += 1;
                    if pass == 0 {
                        self.run_layer(gguf, il, ip, pos, tau, kv, st, &mut blocks_norm, None, None, prof, &mut p_ns);
                    } else {
                        let lctrl = &self.loop_ctrls[ip - cfg.core_start];
                        // Pre-mix all 4 cross-pass messages (Q, K, V, FFN) from `bank_norm`
                        mix_prenorm(&bank_norm, None, &lctrl.msg_query, 4, n_embd, &mut st.msg_buf);
                        self.run_layer(
                            gguf,
                            il,
                            ip,
                            pos,
                            tau,
                            kv,
                            st,
                            &mut blocks_norm,
                            Some(lctrl),
                            Some(true),
                            prof,
                            &mut p_ns,
                        );
                    }
                }
            }

            // Postlude: physical layers core_end..n_phys
            for il in cfg.core_end..cfg.n_phys {
                capture_tap(visit, &st.cur, &mut tapped_out);
                visit += 1;
                self.run_layer(gguf, il, il, pos, tau, kv, st, &mut blocks_norm, None, None, prof, &mut p_ns);
            }
        } else {
            for il in 0..cfg.n_phys {
                capture_tap(visit, &st.cur, &mut tapped_out);
                visit += 1;
                self.run_layer(gguf, il, il, pos, tau, kv, st, &mut blocks_norm, None, None, prof, &mut p_ns);
            }
        }

        kv.len = (pos + 1).max(kv.len);
        if record_conv_steps {
            let need = st.conv_hist.len();
            if st.conv_hist_steps.is_empty() {
                st.conv_hist_steps.push(vec![0.0; need]);
            } else if st.conv_hist_steps[0].len() != need {
                st.conv_hist_steps[0].resize(need, 0.0);
            }
            st.conv_hist_steps[0].copy_from_slice(&st.conv_hist);
        }

        let need_final_norm = logits_out.is_some() || tap_layers.contains(&visit);
        if need_final_norm {
            mix_with_cur(&blocks_norm, &st.cur, &self.output_res_query, 1, n_embd, &mut st.out_mixed);
            rms_norm(&mut st.out_normed, &st.out_mixed, &self.output_norm, cfg.rms_norm_eps);
            capture_tap(visit, &st.out_normed, &mut tapped_out);
        }

        if let Some(logits) = logits_out {
            let t_lm = if prof { Some(std::time::Instant::now()) } else { None };
            matvec(
                self.output_weight.ggml_type,
                slice_matrix(gguf, self.output_weight),
                self.output_weight.nrows,
                self.output_weight.ncols,
                &st.out_normed,
                &mut st.logits_padded,
                &mut st.act_cache,
            );
            let n_out = cfg.vocab_unpadded.min(logits.len()).min(st.logits_padded.len());
            if cfg.final_logit_softcap > 0.0 {
                let cap = cfg.final_logit_softcap;
                let inv_cap = 1.0 / cap;
                for i in 0..n_out {
                    logits[i] = cap * (st.logits_padded[i] * inv_cap).tanh();
                }
            } else {
                logits[..n_out].copy_from_slice(&st.logits_padded[..n_out]);
            }
            if let Some(t) = t_lm {
                p_ns[6] += t.elapsed().as_nanos() as u64;
            }
        }

        if let Some(t0) = t_tok0 {
            let tot = t0.elapsed().as_secs_f64() * 1000.0;
            let m = |i: usize| p_ns[i] as f64 / 1e6;
            eprintln!(
                "[INK_PROF pos={pos}] tot={tot:.1}ms | mix+ctrl={:.1}ms attn_proj={:.1}ms attn+wo={:.1}ms router={:.1}ms moe_gu={:.1}ms moe_dn={:.1}ms lm={:.1}ms",
                m(0), m(1), m(2), m(3), m(4), m(5), m(6)
            );
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        gguf: &GgufFile,
        il: usize,
        ip: usize,
        pos: usize,
        tau: f32,
        kv: &mut KvCache,
        st: &mut Inkling2State,
        blocks_norm: &mut Vec<Vec<f32>>,
        loop_ctrl: Option<&Inkling2LoopCtrl>,
        has_msg: Option<bool>,
        prof: bool,
        p_ns: &mut [u64; 8],
    ) {
        let cfg = &self.config;
        let layer = &self.phys_layers[ip];
        let n_embd = cfg.n_embd;
        let kv_dim = cfg.kv_dim();
        let q_dim = cfg.q_dim();
        let is_swa = layer.is_swa;
        let use_msg = has_msg.unwrap_or(false);

        // Save layer input residual `inpSA`
        st.inp_sa.copy_from_slice(&st.cur);
        let t_p0 = if prof { Some(std::time::Instant::now()) } else { None };

        // 1. Attention residual mix -> inp_q, inp_k, inp_v
        if let Some(arq) = &layer.attn_res_query {
            if is_swa {
                mix_with_cur(blocks_norm, &st.cur, arq, 1, n_embd, &mut st.inp_q);
                st.inp_k.copy_from_slice(&st.inp_q);
                st.inp_v.copy_from_slice(&st.inp_q);
            } else {
                let mut mixed3 = [0.0f32; 3 * 2304];
                if n_embd <= 2304 {
                    mix_with_cur(blocks_norm, &st.cur, arq, 3, n_embd, &mut mixed3[..3 * n_embd]);
                    st.inp_q.copy_from_slice(&mixed3[0..n_embd]);
                    st.inp_k.copy_from_slice(&mixed3[n_embd..2 * n_embd]);
                    st.inp_v.copy_from_slice(&mixed3[2 * n_embd..3 * n_embd]);
                } else {
                    let mut tmp = vec![0.0f32; 3 * n_embd];
                    mix_with_cur(blocks_norm, &st.cur, arq, 3, n_embd, &mut tmp);
                    st.inp_q.copy_from_slice(&tmp[0..n_embd]);
                    st.inp_k.copy_from_slice(&tmp[n_embd..2 * n_embd]);
                    st.inp_v.copy_from_slice(&tmp[2 * n_embd..3 * n_embd]);
                }
            }
        } else {
            st.inp_q.copy_from_slice(&st.cur);
            st.inp_k.copy_from_slice(&st.cur);
            st.inp_v.copy_from_slice(&st.cur);
        }

        // 2. Cross-pass loop controllers for Q, K, V
        if let Some(lc) = loop_ctrl {
            if use_msg {
                apply_control(gguf, &st.inp_q, &st.msg_buf[0..n_embd], lc, 0, &mut st.ctrl_in, &mut st.ctrl_h, &mut st.ctrl_gain, &mut st.ctrl_fgt, &mut st.ctrl_out, &mut st.act_cache);
                st.inp_q.copy_from_slice(&st.ctrl_out);

                apply_control(gguf, &st.inp_k, &st.msg_buf[n_embd..2 * n_embd], lc, 1, &mut st.ctrl_in, &mut st.ctrl_h, &mut st.ctrl_gain, &mut st.ctrl_fgt, &mut st.ctrl_out, &mut st.act_cache);
                st.inp_k.copy_from_slice(&st.ctrl_out);

                apply_control(gguf, &st.inp_v, &st.msg_buf[2 * n_embd..3 * n_embd], lc, 2, &mut st.ctrl_in, &mut st.ctrl_h, &mut st.ctrl_gain, &mut st.ctrl_fgt, &mut st.ctrl_out, &mut st.act_cache);
                st.inp_v.copy_from_slice(&st.ctrl_out);
            }
        }

        // 3. Attention input RMSNorms
        if is_swa {
            let nw = layer.attn_norm.as_deref().unwrap();
            rms_norm(&mut st.norm_q, &st.inp_q, nw, cfg.rms_norm_eps);
            if use_msg {
                rms_norm(&mut st.norm_k, &st.inp_k, nw, cfg.rms_norm_eps);
                rms_norm(&mut st.norm_v, &st.inp_v, nw, cfg.rms_norm_eps);
            } else {
                st.norm_k.copy_from_slice(&st.norm_q);
                st.norm_v.copy_from_slice(&st.norm_q);
            }
        } else {
            rms_norm(&mut st.norm_q, &st.inp_q, layer.attn_q_inp_norm.as_deref().unwrap(), cfg.rms_norm_eps);
            rms_norm(&mut st.norm_k, &st.inp_k, layer.attn_k_inp_norm.as_deref().unwrap(), cfg.rms_norm_eps);
            rms_norm(&mut st.norm_v, &st.inp_v, layer.attn_v_inp_norm.as_deref().unwrap(), cfg.rms_norm_eps);
        }

        if let Some(t) = t_p0 { p_ns[0] += t.elapsed().as_nanos() as u64; }
        let t_p1 = if prof { Some(std::time::Instant::now()) } else { None };
        // 4. Q, K, V, R, sinks, gate (+ optional dynamic conv taps) projections fused by shared input!
        let (k_dyn_opt, v_dyn_opt) = if is_swa && !use_msg {
            // All 6 projections share the exact same `st.norm_q` -> 1 quantization + 1 barrier!
            let mut ops = [
                SharedMatOut { ggml_type: layer.wq.ggml_type, weights: slice_matrix(gguf, layer.wq), out: &mut st.q },
                SharedMatOut { ggml_type: layer.wk.ggml_type, weights: slice_matrix(gguf, layer.wk), out: &mut st.k },
                SharedMatOut { ggml_type: layer.wv.ggml_type, weights: slice_matrix(gguf, layer.wv), out: &mut st.v },
                SharedMatOut { ggml_type: layer.wqkv_gate.ggml_type, weights: slice_matrix(gguf, layer.wqkv_gate), out: &mut st.att_gate },
                SharedMatOut { ggml_type: layer.attn_rel.ggml_type, weights: slice_matrix(gguf, layer.attn_rel), out: &mut st.r_cur },
                SharedMatOut { ggml_type: layer.attn_sink_proj.ggml_type, weights: slice_matrix(gguf, layer.attn_sink_proj), out: &mut st.sinks },
            ];
            matvec_multi_same_x(n_embd, &st.norm_q, &mut ops, &mut st.act_cache);
            (None, None)
        } else {
            // Fuse all 4 `norm_q` projections in 1 barrier
            let mut q_ops = [
                SharedMatOut { ggml_type: layer.wq.ggml_type, weights: slice_matrix(gguf, layer.wq), out: &mut st.q },
                SharedMatOut { ggml_type: layer.wqkv_gate.ggml_type, weights: slice_matrix(gguf, layer.wqkv_gate), out: &mut st.att_gate },
                SharedMatOut { ggml_type: layer.attn_rel.ggml_type, weights: slice_matrix(gguf, layer.attn_rel), out: &mut st.r_cur },
                SharedMatOut { ggml_type: layer.attn_sink_proj.ggml_type, weights: slice_matrix(gguf, layer.attn_sink_proj), out: &mut st.sinks },
            ];
            matvec_multi_same_x(n_embd, &st.norm_q, &mut q_ops, &mut st.act_cache);

            // Fuse `wk` + optional `attn_k_conv_proj` on `norm_k`
            let kd = if let Some(cp) = layer.attn_k_conv_proj {
                let mut k_ops = [
                    SharedMatOut { ggml_type: layer.wk.ggml_type, weights: slice_matrix(gguf, layer.wk), out: &mut st.k },
                    SharedMatOut { ggml_type: cp.ggml_type, weights: slice_matrix(gguf, cp), out: &mut st.k_dyn },
                ];
                matvec_multi_same_x(n_embd, &st.norm_k, &mut k_ops, &mut st.act_cache);
                Some(st.k_dyn.as_slice())
            } else {
                matvec(layer.wk.ggml_type, slice_matrix(gguf, layer.wk), layer.wk.nrows, layer.wk.ncols, &st.norm_k, &mut st.k, &mut st.act_cache);
                None
            };

            // Fuse `wv` + optional `attn_v_conv_proj` on `norm_v`
            let vd = if let Some(cp) = layer.attn_v_conv_proj {
                let mut v_ops = [
                    SharedMatOut { ggml_type: layer.wv.ggml_type, weights: slice_matrix(gguf, layer.wv), out: &mut st.v },
                    SharedMatOut { ggml_type: cp.ggml_type, weights: slice_matrix(gguf, cp), out: &mut st.v_dyn },
                ];
                matvec_multi_same_x(n_embd, &st.norm_v, &mut v_ops, &mut st.act_cache);
                Some(st.v_dyn.as_slice())
            } else {
                matvec(layer.wv.ggml_type, slice_matrix(gguf, layer.wv), layer.wv.nrows, layer.wv.ncols, &st.norm_v, &mut st.v, &mut st.act_cache);
                None
            };
            (kd, vd)
        };

        if let Some(t) = t_p1 { p_ns[1] += t.elapsed().as_nanos() as u64; }
        let t_p2 = if prof { Some(std::time::Instant::now()) } else { None };
        // K & V causal short convolutions (with dynamic per-head taps on full-attention layers!)
        convolve_step(
            &st.k,
            &layer.attn_k_conv,
            k_dyn_opt,
            cfg.n_conv,
            cfg.n_head_kv,
            slot_conv_hist_mut(&mut st.conv_hist, st.slot_stride, st.hist_len, il, 0, kv_dim),
            &mut st.k_conv_out,
        );
        convolve_step(
            &st.v,
            &layer.attn_v_conv,
            v_dyn_opt,
            cfg.n_conv,
            cfg.n_head_kv,
            slot_conv_hist_mut(&mut st.conv_hist, st.slot_stride, st.hist_len, il, kv_dim, kv_dim),
            &mut st.v_conv_out,
        );

        // Q/K/R clipping + gamma-free V-norm + full-attn tau scaling
        for h in 0..cfg.n_head {
            let qh = &mut st.q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            let qclip = &layer.attn_q_clip[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            l2_clip_inplace(qh, Some(qclip), cfg.qk_clip);
            let rh = &mut st.r_cur[h * cfg.n_rel..(h + 1) * cfg.n_rel];
            let rclip = &layer.attn_rel_clip[h * cfg.n_rel..(h + 1) * cfg.n_rel];
            l2_clip_inplace(rh, Some(rclip), cfg.rel_clip);
            if !is_swa {
                for x in qh.iter_mut() {
                    *x *= tau;
                }
                for x in rh.iter_mut() {
                    *x *= tau;
                }
            }
        }
        for h in 0..cfg.n_head_kv {
            let kh = &mut st.k_conv_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            l2_clip_inplace(kh, None, cfg.qk_clip);
            let vh = &mut st.v_conv_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            rms_norm_no_gamma_inplace(vh, cfg.rms_norm_eps);
        }

        // Write K, V to slot `il`
        kv.write_kv(il, pos, &st.k_conv_out, &st.v_conv_out);

        // 5. NoPE Attention with relative-position bias + learned zero-sink softmax
        let heads_per_kv = cfg.n_head / cfg.n_head_kv;
        let inv_sqrt_d = 1.0 / (cfg.head_dim as f32).sqrt();
        let n_extent = if is_swa { cfg.n_swa } else { cfg.n_rel_extent };
        let start_k = if is_swa {
            (pos + 1).saturating_sub(cfg.n_swa)
        } else {
            0
        };
        let n_attend = pos + 1 - start_k;

        st.att_out[..q_dim].fill(0.0);
        for h in 0..cfg.n_head {
            let kv_h = h / heads_per_kv;
            let q_head = &st.q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            let r_head = &st.r_cur[h * cfg.n_rel..(h + 1) * cfg.n_rel];
            let sink_h = st.sinks[h];

            // Virtual zero sink starts `max_s` at `0.0`!
            let mut max_s = 0.0f32;
            for ti in 0..n_attend {
                let pk = start_k + ti;
                let dist = pos - pk;
                let rel_b = if dist < n_extent {
                    dot_f32(
                        &layer.attn_rel_bias[dist * cfg.n_rel..(dist + 1) * cfg.n_rel],
                        r_head,
                    )
                } else {
                    0.0
                };
                let sc = kv.dot_k_head(il, pk, kv_h, cfg.head_dim, q_head) * inv_sqrt_d + rel_b - sink_h;
                st.att_scores[ti] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }

            // Softmax with virtual zero sink: exp(0 - max_s) + sum_j exp(sc - max_s)
            let mut sum_e = (-max_s).exp();
            for ti in 0..n_attend {
                let e = (st.att_scores[ti] - max_s).exp();
                st.att_scores[ti] = e;
                sum_e += e;
            }
            let inv_sum = 1.0 / sum_e.max(1e-12);
            let out_head = &mut st.att_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            for ti in 0..n_attend {
                let w = st.att_scores[ti] * inv_sum;
                kv.axpy_v_head(il, start_k + ti, kv_h, cfg.head_dim, out_head, w);
            }
        }

        // Attention output gate: cur *= sigmoid(wqkv_gate @ norm_q)
        for i in 0..q_dim {
            let g = 1.0 / (1.0 + (-st.att_gate[i]).exp());
            st.att_out[i] *= g;
        }
        // Output projection + post-attention causal short conv
        matvec(layer.wo.ggml_type, slice_matrix(gguf, layer.wo), layer.wo.nrows, layer.wo.ncols, &st.att_out, &mut st.wo_out, &mut st.act_cache);
        convolve_step(
            &st.wo_out,
            &layer.attn_post_conv,
            None,
            cfg.n_conv,
            1,
            slot_conv_hist_mut(&mut st.conv_hist, st.slot_stride, st.hist_len, il, 2 * kv_dim, n_embd),
            &mut st.attn_post,
        );

        // 6. Block boundary rule (`inkling2.cpp` lines 433-438)
        if ip % cfg.attn_res_block_size == 0 {
            let mut b_norm = vec![0.0f32; n_embd];
            rms_norm_no_gamma(&mut b_norm, &st.inp_sa, 1e-6);
            blocks_norm.push(b_norm);
            st.ffn_inp.copy_from_slice(&st.attn_post);
        } else {
            for i in 0..n_embd {
                st.ffn_inp[i] = st.inp_sa[i] + st.attn_post[i];
            }
        }

        if let Some(t) = t_p2 { p_ns[2] += t.elapsed().as_nanos() as u64; }
        let t_p0b = if prof { Some(std::time::Instant::now()) } else { None };
        // 7. MoE FFN input: block residual mix -> optional loop ctrl -> ffn_norm
        mix_with_cur(blocks_norm, &st.ffn_inp, &layer.ffn_res_query, 1, n_embd, &mut st.ffn_mixed);
        if let Some(lc) = loop_ctrl {
            if use_msg {
                apply_control(gguf, &st.ffn_mixed, &st.msg_buf[3 * n_embd..4 * n_embd], lc, 3, &mut st.ctrl_in, &mut st.ctrl_h, &mut st.ctrl_gain, &mut st.ctrl_fgt, &mut st.ctrl_out, &mut st.act_cache);
                st.ffn_mixed.copy_from_slice(&st.ctrl_out);
            }
        }
        rms_norm(&mut st.ffn_normed, &st.ffn_mixed, &layer.ffn_norm, cfg.rms_norm_eps);
        if let Some(t) = t_p0b { p_ns[0] += t.elapsed().as_nanos() as u64; }

        let t_p3 = if prof { Some(std::time::Instant::now()) } else { None };
        // 8. 128-expert top-8 Sparse MoE with sigmoid + bias routing & SITU activation
        matvec(
            layer.ffn_gate_inp.ggml_type,
            slice_matrix(gguf, layer.ffn_gate_inp),
            layer.ffn_gate_inp.nrows,
            layer.ffn_gate_inp.ncols,
            &st.ffn_normed,
            &mut st.router_logits,
            &mut st.act_cache,
        );

        let k_used = cfg.n_expert_used.min(cfg.n_expert);
        let mut top_idx = [0usize; 16];
        let mut top_sel = [f32::NEG_INFINITY; 16];
        let mut top_prob = [0.0f32; 16];
        let bias_opt = layer.ffn_exp_probs_b.as_deref();
        for e in 0..cfg.n_expert {
            let p = 1.0 / (1.0 + (-st.router_logits[e]).exp());
            let sel = if let Some(b) = bias_opt { p + b[e] } else { p };
            if sel > top_sel[k_used - 1] {
                let mut pos_ins = k_used - 1;
                while pos_ins > 0 && sel > top_sel[pos_ins - 1] {
                    top_sel[pos_ins] = top_sel[pos_ins - 1];
                    top_idx[pos_ins] = top_idx[pos_ins - 1];
                    top_prob[pos_ins] = top_prob[pos_ins - 1];
                    pos_ins -= 1;
                }
                top_sel[pos_ins] = sel;
                top_idx[pos_ins] = e;
                top_prob[pos_ins] = p;
            }
        }

        let mut w_sum = 0.0f32;
        for j in 0..k_used {
            w_sum += top_prob[j];
        }
        let inv_w = cfg.expert_weights_scale / (w_sum + 1e-20);
        for j in 0..k_used {
            top_prob[j] *= inv_w;
        }

        if let Some(t) = t_p3 { p_ns[3] += t.elapsed().as_nanos() as u64; }
        let t_p4 = if prof { Some(std::time::Instant::now()) } else { None };
        // Pre-quantize `ffn_normed` ONCE across all `k_used` selected experts, then run FUSED gate_up + SITU!
        let gu_ty = layer.ffn_gate_up_exps.ggml_type;
        if uses_q8_0(gu_ty) {
            quantize_row_q8_0(&st.ffn_normed, &mut st.act_cache.q8_0);
        } else if uses_q8_k(gu_ty) {
            quantize_row_q8_k(&st.ffn_normed, &mut st.act_cache.q8_k);
        }

        let n_ff = cfg.n_ff_exp;
        moe_inkling2_gate_up_situ(
            gu_ty,
            layer.ffn_gate_up_exps.slice_all(gguf),
            layer.ffn_gate_up_exps.expert_bytes,
            layer.ffn_gate_up_exps.row_bytes,
            n_ff,
            &top_idx[..k_used],
            layer.ffn_gate_up_scale.as_deref(),
            &st.ffn_normed,
            &st.act_cache.q8_0,
            &st.act_cache.q8_k,
            cfg.situ_beta,
            cfg.situ_linear_beta,
            &mut st.situ_all,
        );

        if let Some(t) = t_p4 { p_ns[4] += t.elapsed().as_nanos() as u64; }
        let t_p5 = if prof { Some(std::time::Instant::now()) } else { None };
        let dn_ty = layer.ffn_down_exps.ggml_type;
        let dn_q8_0 = uses_q8_0(dn_ty);
        let dn_q8_k = uses_q8_k(dn_ty);
        for j in 0..k_used {
            if let Some(ds) = &layer.ffn_down_scale {
                top_prob[j] *= ds[top_idx[j]];
            }
            let x_j = &st.situ_all[j * n_ff..(j + 1) * n_ff];
            if dn_q8_0 {
                quantize_row_q8_0(x_j, &mut st.down_q8_0[j]);
            } else if dn_q8_k {
                quantize_row_q8_k(x_j, &mut st.down_q8_k[j]);
            }
        }

        moe_inkling2_down_weighted_sum(
            dn_ty,
            layer.ffn_down_exps.slice_all(gguf),
            layer.ffn_down_exps.expert_bytes,
            layer.ffn_down_exps.row_bytes,
            n_embd,
            n_ff,
            &top_idx[..k_used],
            &top_prob[..k_used],
            &st.situ_all,
            &st.down_q8_0,
            &st.down_q8_k,
            &mut st.moe_sum,
        );

        if let Some(t) = t_p5 { p_ns[5] += t.elapsed().as_nanos() as u64; }
        // Re-quantize cache not needed; run post-FFN short conv + residual add
        convolve_step(
            &st.moe_sum,
            &layer.ffn_post_conv,
            None,
            cfg.n_conv,
            1,
            slot_conv_hist_mut(&mut st.conv_hist, st.slot_stride, st.hist_len, il, 2 * kv_dim + n_embd, n_embd),
            &mut st.ffn_post,
        );
        for i in 0..n_embd {
            st.cur[i] = st.ffn_inp[i] + st.ffn_post[i];
        }
    }
}

#[inline]
fn slot_conv_hist_mut(
    conv_hist: &mut [f32],
    slot_stride: usize,
    hist_len: usize,
    slot: usize,
    ch_offset: usize,
    ch_len: usize,
) -> &mut [f32] {
    let start = slot * slot_stride + ch_offset * hist_len;
    &mut conv_hist[start..start + ch_len * hist_len]
}

/// Single-token causal depthwise short convolution (`l_cache = 4`) + optional dynamic per-head taps + residual scaling.
/// `hist` stores `[ch_len * 3]` where `hist[c * 3 + 0]` = `x_{t-3}`, `hist[c * 3 + 1]` = `x_{t-2}`, `hist[c * 3 + 2]` = `x_{t-1}`.
#[inline]
fn convolve_step(
    cur: &[f32],
    weight: &[f32], // `[ch * n_conv]` where `j=0` is oldest (`t-3`) and `j=3` is current (`t`)
    dynamic: Option<&[f32]>, // `[n_heads * n_conv]` where `lag=0` is current (`t`) and `lag=3` is oldest (`t-3`)
    n_conv: usize,
    n_heads: usize,
    hist: &mut [f32],
    out: &mut [f32],
) {
    let ch = cur.len();
    let hl = n_conv - 1;
    let scale = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();

    if let Some(dyn_taps) = dynamic {
        let head_dim = ch / n_heads;
        for h in 0..n_heads {
            let dt = &dyn_taps[h * n_conv..(h + 1) * n_conv];
            for d in 0..head_dim {
                let c = h * head_dim + d;
                let w = &weight[c * n_conv..(c + 1) * n_conv];
                let hc = &mut hist[c * hl..(c + 1) * hl];
                let x_cur = cur[c];
                // Static conv: w[0]*x_{t-3} + w[1]*x_{t-2} + w[2]*x_{t-1} + w[3]*x_t
                let mut acc = w[hl] * x_cur + dt[0] * x_cur;
                for j in 0..hl {
                    acc += w[j] * hc[j] + dt[hl - j] * hc[j];
                }
                // Shift history left
                for j in 0..hl - 1 {
                    hc[j] = hc[j + 1];
                }
                hc[hl - 1] = x_cur;
                out[c] = (x_cur + acc) * scale;
            }
        }
    } else {
        for c in 0..ch {
            let w = &weight[c * n_conv..(c + 1) * n_conv];
            let hc = &mut hist[c * hl..(c + 1) * hl];
            let x_cur = cur[c];
            let mut acc = w[hl] * x_cur;
            for j in 0..hl {
                acc += w[j] * hc[j];
            }
            for j in 0..hl - 1 {
                hc[j] = hc[j + 1];
            }
            hc[hl - 1] = x_cur;
            out[c] = (x_cur + acc) * scale;
        }
    }
}

#[inline]
fn rms_norm_no_gamma(out: &mut [f32], x: &[f32], eps: f32) {
    let ss = dot_f32(x, x);
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv;
    }
}

#[inline]
fn rms_norm_no_gamma_inplace(x: &mut [f32], eps: f32) {
    let ss = dot_f32(x, x);
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
fn l2_clip_inplace(x: &mut [f32], scale: Option<&[f32]>, threshold: f32) {
    if let Some(sc) = scale {
        for i in 0..x.len() {
            x[i] *= sc[i];
        }
    }
    let norm = dot_f32(x, x).sqrt();
    if norm > threshold {
        let f = threshold / norm;
        for v in x.iter_mut() {
            *v *= f;
        }
    }
}

/// Mix pre-normalized block states + current state `cur` using `n_queries` learned queries (`[n_queries * n_embd]`).
fn mix_with_cur(
    blocks_norm: &[Vec<f32>],
    cur: &[f32],
    queries: &[f32],
    n_queries: usize,
    n_embd: usize,
    out: &mut [f32],
) {
    let mut cur_norm = [0.0f32; 2304];
    if n_embd <= 2304 {
        rms_norm_no_gamma(&mut cur_norm[..n_embd], cur, 1e-6);
        mix_prenorm(blocks_norm, Some(&cur_norm[..n_embd]), queries, n_queries, n_embd, out);
    } else {
        let mut tmp = vec![0.0f32; n_embd];
        rms_norm_no_gamma(&mut tmp, cur, 1e-6);
        mix_prenorm(blocks_norm, Some(&tmp), queries, n_queries, n_embd, out);
    }
}

/// Attention-residual weighted mix over pre-normalized states `[blocks_norm..., opt_cur_norm]`.
fn mix_prenorm(
    states_norm: &[Vec<f32>],
    extra_norm: Option<&[f32]>,
    queries: &[f32],
    n_queries: usize,
    n_embd: usize,
    out: &mut [f32],
) {
    let n_states = states_norm.len() + if extra_norm.is_some() { 1 } else { 0 };
    if n_states == 1 {
        let s = extra_norm.unwrap_or_else(|| states_norm[0].as_slice());
        for q in 0..n_queries {
            out[q * n_embd..(q + 1) * n_embd].copy_from_slice(s);
        }
        return;
    }

    let inv_sqrt = 1.0 / (n_embd as f32).sqrt();
    let mut scores = [0.0f32; 32];
    debug_assert!(n_states <= scores.len());

    for q in 0..n_queries {
        let qv = &queries[q * n_embd..(q + 1) * n_embd];
        let mut max_s = f32::NEG_INFINITY;
        for (idx, st) in states_norm.iter().enumerate() {
            let sc = dot_f32(st, qv) * inv_sqrt;
            scores[idx] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }
        if let Some(ex) = extra_norm {
            let sc = dot_f32(ex, qv) * inv_sqrt;
            scores[states_norm.len()] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }
        let mut sum_e = 0.0f32;
        for s in scores.iter_mut().take(n_states) {
            let e = (*s - max_s).exp();
            *s = e;
            sum_e += e;
        }
        let inv_sum = 1.0 / sum_e.max(1e-12);
        let dst = &mut out[q * n_embd..(q + 1) * n_embd];
        dst.fill(0.0);
        for (idx, st) in states_norm.iter().enumerate() {
            let w = scores[idx] * inv_sum;
            for i in 0..n_embd {
                dst[i] += w * st[i];
            }
        }
        if let Some(ex) = extra_norm {
            let w = scores[states_norm.len()] * inv_sum;
            for i in 0..n_embd {
                dst[i] += w * ex[i];
            }
        }
    }
}

/// Cross-pass gated loop controller: `(1 - forget) * cur + gain * msg` (`inkling2.cpp` lines 286-301).
#[allow(clippy::too_many_arguments)]
fn apply_control(
    gguf: &GgufFile,
    cur: &[f32],
    msg: &[f32],
    lc: &Inkling2LoopCtrl,
    ctrl_idx: usize,
    ctrl_in: &mut [f32],
    ctrl_h: &mut [f32],
    ctrl_gain: &mut [f32],
    ctrl_fgt: &mut [f32],
    ctrl_out: &mut [f32],
    act_cache: &mut ActivationCache,
) {
    let n = cur.len();
    rms_norm_no_gamma(&mut ctrl_in[0..n], cur, 1e-6);
    rms_norm_no_gamma(&mut ctrl_in[n..2 * n], msg, 1e-6);

    let wd = lc.ctrl_down[ctrl_idx];
    matvec(wd.ggml_type, slice_matrix(gguf, wd), wd.nrows, wd.ncols, ctrl_in, ctrl_h, act_cache);

    let wg = lc.ctrl_gain[ctrl_idx];
    let wf = lc.ctrl_forget[ctrl_idx];
    let mut gf_ops = [
        SharedMatOut { ggml_type: wg.ggml_type, weights: slice_matrix(gguf, wg), out: ctrl_gain },
        SharedMatOut { ggml_type: wf.ggml_type, weights: slice_matrix(gguf, wf), out: ctrl_fgt },
    ];
    matvec_multi_same_x(wg.ncols, ctrl_h, &mut gf_ops, act_cache);

    for i in 0..n {
        let g = ctrl_gain[i].tanh();
        let f = ctrl_fgt[i].tanh();
        ctrl_out[i] = cur[i] - f * cur[i] + g * msg[i];
    }
}

fn mix_with_cur_batch_tok(
    blocks_norm: &[Vec<f32>],
    cur_t: &[f32],
    tok: usize,
    queries: &[f32],
    n_queries: usize,
    n_embd: usize,
    out: &mut [f32],
) {
    let mut cur_norm = [0.0f32; 2304];
    if n_embd <= 2304 {
        rms_norm_no_gamma(&mut cur_norm[..n_embd], cur_t, 1e-6);
        mix_prenorm_batch_tok(blocks_norm, Some(&cur_norm[..n_embd]), tok, queries, n_queries, n_embd, out);
    } else {
        let mut tmp = vec![0.0f32; n_embd];
        rms_norm_no_gamma(&mut tmp, cur_t, 1e-6);
        mix_prenorm_batch_tok(blocks_norm, Some(&tmp), tok, queries, n_queries, n_embd, out);
    }
}

fn mix_prenorm_batch_tok(
    states_norm: &[Vec<f32>],
    extra_norm: Option<&[f32]>,
    tok: usize,
    queries: &[f32],
    n_queries: usize,
    n_embd: usize,
    out: &mut [f32],
) {
    let n_states = states_norm.len() + if extra_norm.is_some() { 1 } else { 0 };
    let toff = tok * n_embd;
    if n_states == 1 {
        let s = extra_norm.unwrap_or_else(|| &states_norm[0][toff..toff + n_embd]);
        for q in 0..n_queries {
            out[q * n_embd..(q + 1) * n_embd].copy_from_slice(s);
        }
        return;
    }
    let inv_sqrt = 1.0 / (n_embd as f32).sqrt();
    let mut scores = [0.0f32; 32];
    for q in 0..n_queries {
        let qv = &queries[q * n_embd..(q + 1) * n_embd];
        let mut max_s = f32::NEG_INFINITY;
        for (idx, st) in states_norm.iter().enumerate() {
            let sc = dot_f32(&st[toff..toff + n_embd], qv) * inv_sqrt;
            scores[idx] = sc;
            if sc > max_s { max_s = sc; }
        }
        if let Some(ex) = extra_norm {
            let sc = dot_f32(ex, qv) * inv_sqrt;
            scores[states_norm.len()] = sc;
            if sc > max_s { max_s = sc; }
        }
        let mut sum_e = 0.0f32;
        for s in scores.iter_mut().take(n_states) {
            let e = (*s - max_s).exp();
            *s = e;
            sum_e += e;
        }
        let inv_sum = 1.0 / sum_e.max(1e-12);
        let dst = &mut out[q * n_embd..(q + 1) * n_embd];
        dst.fill(0.0);
        for (idx, st) in states_norm.iter().enumerate() {
            let w = scores[idx] * inv_sum;
            let sl = &st[toff..toff + n_embd];
            for i in 0..n_embd {
                dst[i] += w * sl[i];
            }
        }
        if let Some(ex) = extra_norm {
            let w = scores[states_norm.len()] * inv_sum;
            for i in 0..n_embd {
                dst[i] += w * ex[i];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_control_batch(
    gguf: &GgufFile,
    cur_b: &mut [f32],
    msg_buf: &[f32],
    ctrl_idx: usize,
    lc: &Inkling2LoopCtrl,
    batch: usize,
    n_embd: usize,
    gate_rank: usize,
    ctrl_in: &mut [f32],
    ctrl_h: &mut [f32],
    gain: &mut [f32],
    fgt: &mut [f32],
) {
    let b2n = batch * 2 * n_embd;
    let bgr = batch * gate_rank;
    let bn = batch * n_embd;
    for t in 0..batch {
        let cur_t = &cur_b[t * n_embd..(t + 1) * n_embd];
        let msg_t = &msg_buf[(t * 4 + ctrl_idx) * n_embd..(t * 4 + ctrl_idx + 1) * n_embd];
        rms_norm_no_gamma(&mut ctrl_in[t * 2 * n_embd..t * 2 * n_embd + n_embd], cur_t, 1e-6);
        rms_norm_no_gamma(&mut ctrl_in[t * 2 * n_embd + n_embd..(t + 1) * 2 * n_embd], msg_t, 1e-6);
    }
    let wd = lc.ctrl_down[ctrl_idx];
    matmat(wd.ggml_type, slice_matrix(gguf, wd), wd.nrows, wd.ncols, batch, &ctrl_in[..b2n], &mut ctrl_h[..bgr]);

    let wg = lc.ctrl_gain[ctrl_idx];
    let wf = lc.ctrl_forget[ctrl_idx];
    matmat(wg.ggml_type, slice_matrix(gguf, wg), wg.nrows, wg.ncols, batch, &ctrl_h[..bgr], &mut gain[..bn]);
    matmat(wf.ggml_type, slice_matrix(gguf, wf), wf.nrows, wf.ncols, batch, &ctrl_h[..bgr], &mut fgt[..bn]);

    for t in 0..batch {
        let msg_t = &msg_buf[(t * 4 + ctrl_idx) * n_embd..(t * 4 + ctrl_idx + 1) * n_embd];
        let base = t * n_embd;
        for i in 0..n_embd {
            let c = cur_b[base + i];
            let g = gain[base + i].tanh();
            let f = fgt[base + i].tanh();
            cur_b[base + i] = c - f * c + g * msg_t[i];
        }
    }
}
