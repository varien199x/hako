//! Pure-Rust DFlash-2 Block-Diffusion Speculative Drafter (zero `llama.cpp`!).
//!
//! Implements Meta's `DFlash2DraftModel` (`general.architecture = "dflash"`):
//! - Zero-copy `mmap` weight loading (`Q4_K` + `BF16` + `F32`)
//! - Multi-layer target residual tapping (`dflash.target_layers`) -> `fc` + `enc.output_norm` -> draft KV injection
//! - 5-layer non-causal block-diffusion backbone with grouped dynamic local convolutions (`conv_kernel_size=2`, `conv_group_size=16`)
//! - Shared target `token_embd` & `output.weight` (`lm_head`), plus low-rank (`rank=256`, `top_k=16`) pairwise candidate selector walk
//! - 100% lossless speculative verification against `TransformerModel::forward_batch_with_taps`!

use std::path::Path;

use crate::error::{PocketError, Result};
use crate::gguf::{GgmlType, GgufFile};
use crate::model::{
    apply_gated_act, apply_rope, slice_matrix, FfnActivation, KvCache, KvPrefixSnapshot, MatrixRef,
    RopeStyle, TransformerModel,
};
use crate::quant::{dequantize_row, f16_to_f32};
use crate::simd::{dot_f32, matmat, rms_norm};

#[derive(Debug, Clone)]
pub struct DFlashConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub max_ctx: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    pub swa_window: usize,
    pub block_size: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layers: Vec<usize>,
    pub mask_token_id: u32,
}

impl DFlashConfig {
    #[inline]
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }
    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}

struct DFlashLayer {
    attn_norm: Vec<f32>,
    attn_conv_base: Option<Vec<f32>>,
    attn_conv_proj: Option<MatrixRef>,
    wq: MatrixRef,
    wk: MatrixRef,
    wv: MatrixRef,
    wo: MatrixRef,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn_conv_base: Option<Vec<f32>>,
    ffn_conv_proj: Option<MatrixRef>,
    w_gate: MatrixRef,
    w_up: MatrixRef,
    w_down: MatrixRef,
}

/// Complete pure-Rust DFlash-2 block-diffusion speculative drafter.
pub struct DFlashDrafter {
    gguf: GgufFile,
    pub config: DFlashConfig,
    fc: MatrixRef,
    enc_output_norm: Vec<f32>,
    output_norm: Vec<f32>,
    selector_hidden: Option<MatrixRef>,
    selector_prev: Option<MatrixRef>,
    selector_next: Option<MatrixRef>,
    layers: Vec<DFlashLayer>,
    kv: KvCache,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    // Pre-allocated work buffers (reused across every draft step)
    inp_g: Vec<f32>,
    k_ctx: Vec<f32>,
    v_ctx: Vec<f32>,
    x_b: Vec<f32>,
    xb_b: Vec<f32>,
    conv_tmp: Vec<f32>,
    conv_dyn: Vec<f32>,
    q_b: Vec<f32>,
    k_b: Vec<f32>,
    v_b: Vec<f32>,
    att_b: Vec<f32>,
    att_scores: Vec<f32>,
    hb_b: Vec<f32>,
    hb2_b: Vec<f32>,
    draft_logits: Vec<f32>,
    selector_gates: Vec<f32>,
    pred_vec: Vec<f32>,
    succ_vec: Vec<f32>,
    cond_vec: Vec<f32>,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub total_steps: usize,
    pub prof_conv_ns: u64,
    pub prof_attn_ns: u64,
    pub prof_ffn_ns: u64,
    pub prof_lm_ns: u64,
    pub prof_sel_ns: u64,
}

impl DFlashDrafter {
    pub fn load<P: AsRef<Path>>(path: P, target_max_ctx: usize) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        let arch = gguf
            .meta_str("general.architecture")
            .unwrap_or("unknown");
        if arch != "dflash" {
            return Err(PocketError::InvalidGguf(format!(
                "expected general.architecture = \"dflash\", got \"{arch}\""
            )));
        }

        let n_layer = gguf
            .meta_usize("dflash.block_count")
            .ok_or_else(|| PocketError::MissingMetadata("dflash.block_count".into()))?;
        let n_embd = gguf
            .meta_usize("dflash.embedding_length")
            .ok_or_else(|| PocketError::MissingMetadata("dflash.embedding_length".into()))?;
        let n_ff = gguf
            .meta_usize("dflash.feed_forward_length")
            .ok_or_else(|| PocketError::MissingMetadata("dflash.feed_forward_length".into()))?;
        let n_head = gguf
            .meta_usize("dflash.attention.head_count")
            .ok_or_else(|| PocketError::MissingMetadata("dflash.attention.head_count".into()))?;
        let n_head_kv = gguf
            .meta_usize("dflash.attention.head_count_kv")
            .unwrap_or(n_head);
        let head_dim = gguf
            .meta_usize("dflash.attention.key_length")
            .unwrap_or(n_embd / n_head);
        let rms_norm_eps = gguf
            .meta_f32("dflash.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-5);
        let rope_freq_base = gguf.meta_f32("dflash.rope.freq_base").unwrap_or(500_000.0);
        let swa_window = gguf
            .meta_usize("dflash.attention.sliding_window")
            .unwrap_or(usize::MAX);
        let block_size = gguf.meta_usize("dflash.block_size").unwrap_or(16);
        let conv_kernel_size = gguf.meta_usize("dflash.conv_kernel_size").unwrap_or(2);
        let conv_group_size = gguf.meta_usize("dflash.conv_group_size").unwrap_or(16);
        let selector_rank = gguf.meta_usize("dflash.selector_rank").unwrap_or(256);
        let selector_top_k = gguf.meta_usize("dflash.selector_top_k").unwrap_or(16);
        let target_layers = gguf
            .meta_usize_array("dflash.target_layers")
            .ok_or_else(|| PocketError::MissingMetadata("dflash.target_layers".into()))?;
        let mask_token_id = gguf
            .meta_u64("tokenizer.ggml.mask_token_id")
            .map(|v| v as u32)
            .unwrap_or(201818);

        let max_ctx = target_max_ctx.max(64);
        let config = DFlashConfig {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            max_ctx,
            rms_norm_eps,
            rope_freq_base,
            swa_window,
            block_size,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            target_layers,
            mask_token_id,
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

        let fc = req_mat("fc.weight")?;
        let enc_output_norm = load_f32("enc.output_norm.weight")?;
        let output_norm = load_f32("output_norm.weight")?;
        let selector_hidden = opt_mat("selector_hidden.weight");
        let selector_prev = opt_mat("selector_predecessor.weight");
        let selector_next = opt_mat("selector_successor.weight");

        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            layers.push(DFlashLayer {
                attn_norm: load_f32(&format!("blk.{i}.attn_norm.weight"))?,
                attn_conv_base: opt_f32(&format!("blk.{i}.attn_conv_base")),
                attn_conv_proj: opt_mat(&format!("blk.{i}.attn_conv_proj.weight")),
                wq: req_mat(&format!("blk.{i}.attn_q.weight"))?,
                wk: req_mat(&format!("blk.{i}.attn_k.weight"))?,
                wv: req_mat(&format!("blk.{i}.attn_v.weight"))?,
                wo: req_mat(&format!("blk.{i}.attn_output.weight"))?,
                q_norm: opt_f32(&format!("blk.{i}.attn_q_norm.weight")),
                k_norm: opt_f32(&format!("blk.{i}.attn_k_norm.weight")),
                ffn_norm: load_f32(&format!("blk.{i}.ffn_norm.weight"))?,
                ffn_conv_base: opt_f32(&format!("blk.{i}.ffn_conv_base")),
                ffn_conv_proj: opt_mat(&format!("blk.{i}.ffn_conv_proj.weight")),
                w_gate: req_mat(&format!("blk.{i}.ffn_gate.weight"))?,
                w_up: req_mat(&format!("blk.{i}.ffn_up.weight"))?,
                w_down: req_mat(&format!("blk.{i}.ffn_down.weight"))?,
            });
        }

        // Precompute RoPE tables up to max_ctx + block_size
        let rope_len = max_ctx + block_size + 4;
        let half = head_dim / 2;
        let mut rope_cos = vec![0.0f32; rope_len * half];
        let mut rope_sin = vec![0.0f32; rope_len * half];
        for pos in 0..rope_len {
            let p = pos as f32;
            for i in 0..half {
                let freq = 1.0 / rope_freq_base.powf((2 * i) as f32 / head_dim as f32);
                let ang = p * freq;
                rope_cos[pos * half + i] = ang.cos();
                rope_sin[pos * half + i] = ang.sin();
            }
        }

        let kv = KvCache::new_checked(n_layer, max_ctx + block_size + 4, config.kv_dim(), config.head_dim);
        let max_b = block_size;
        let conv_proj_dim = if conv_group_size > 0 {
            2 * conv_kernel_size * (n_embd / conv_group_size)
        } else {
            0
        };

        Ok(Self {
            gguf,
            config,
            fc,
            enc_output_norm,
            output_norm,
            selector_hidden,
            selector_prev,
            selector_next,
            layers,
            kv,
            rope_cos,
            rope_sin,
            inp_g: Vec::new(),
            k_ctx: Vec::new(),
            v_ctx: Vec::new(),
            x_b: vec![0.0; max_b * n_embd],
            xb_b: vec![0.0; max_b * n_embd],
            conv_tmp: vec![0.0; max_b * n_embd],
            conv_dyn: vec![0.0; max_b * conv_proj_dim.max(1)],
            q_b: vec![0.0; max_b * n_head * head_dim],
            k_b: vec![0.0; max_b * n_head_kv * head_dim],
            v_b: vec![0.0; max_b * n_head_kv * head_dim],
            att_b: vec![0.0; max_b * n_head * head_dim],
            att_scores: vec![0.0; max_ctx + max_b + 8],
            hb_b: vec![0.0; max_b * n_ff],
            hb2_b: vec![0.0; max_b * n_ff],
            draft_logits: Vec::new(),
            selector_gates: vec![0.0; max_b * selector_rank.max(1)],
            pred_vec: vec![0.0; selector_rank.max(1)],
            succ_vec: vec![0.0; selector_rank.max(1)],
            cond_vec: vec![0.0; selector_rank.max(1)],
            total_drafted: 0,
            total_accepted: 0,
            total_steps: 0,
            prof_conv_ns: 0,
            prof_attn_ns: 0,
            prof_ffn_ns: 0,
            prof_lm_ns: 0,
            prof_sel_ns: 0,
        })
    }

    pub fn file_size(&self) -> u64 {
        self.gguf.file_size()
    }

    pub fn reset_kv(&mut self) {
        self.kv.clear();
        self.total_drafted = 0;
        self.total_accepted = 0;
        self.total_steps = 0;
        self.prof_conv_ns = 0;
        self.prof_attn_ns = 0;
        self.prof_ffn_ns = 0;
        self.prof_lm_ns = 0;
        self.prof_sel_ns = 0;
    }

    pub fn truncate_kv(&mut self, len: usize) {
        self.kv.len = len.min(self.kv.len);
    }

    pub fn snapshot_prefix(&self, prefix_len: usize) -> Option<KvPrefixSnapshot> {
        self.kv.snapshot_prefix(prefix_len)
    }

    pub fn restore_prefix(&mut self, snap: &KvPrefixSnapshot) -> bool {
        self.kv.restore_prefix(snap)
    }

    pub fn resize_context(&mut self, target_max_ctx: usize) {
        let max_ctx = target_max_ctx.max(64);
        if max_ctx == self.config.max_ctx {
            self.reset_kv();
            return;
        }
        self.config.max_ctx = max_ctx;
        let rope_len = max_ctx + self.config.block_size + 4;
        let head_dim = self.config.head_dim;
        let half = head_dim / 2;
        self.rope_cos.resize(rope_len * half, 0.0);
        self.rope_sin.resize(rope_len * half, 0.0);
        for pos in 0..rope_len {
            let p = pos as f32;
            for i in 0..half {
                let freq = 1.0 / self.config.rope_freq_base.powf((2 * i) as f32 / head_dim as f32);
                let ang = p * freq;
                self.rope_cos[pos * half + i] = ang.cos();
                self.rope_sin[pos * half + i] = ang.sin();
            }
        }
        self.kv = KvCache::new_checked(self.config.n_layer, rope_len, self.config.kv_dim(), self.config.head_dim);
        self.att_scores.resize(max_ctx + self.config.block_size + 8, 0.0);
    }

    pub fn kv_len(&self) -> usize {
        self.kv.len
    }

    pub fn target_layers(&self) -> &[usize] {
        &self.config.target_layers
    }

    /// Inject `n_tokens` of concatenated target hidden states (`[n_tokens, n_taps * n_embd]`)
    /// at positions `start_pos .. start_pos + n_tokens` into the 5-layer DFlash KV cache.
    pub fn inject_features(&mut self, tapped_feats: &[f32], start_pos: usize, n_tokens: usize) {
        if n_tokens == 0 {
            return;
        }
        let cfg = &self.config;
        let n_embd = cfg.n_embd;
        let kv_dim = cfg.kv_dim();
        let half = cfg.head_dim / 2;

        // Chunk by 16 for bounded scratch memory
        let mut off = 0usize;
        let feat_dim = self.fc.ncols;
        while off < n_tokens {
            let b = (n_tokens - off).min(16);
            self.inp_g.resize(b * n_embd, 0.0);
            self.k_ctx.resize(b * kv_dim, 0.0);
            self.v_ctx.resize(b * kv_dim, 0.0);

            matmat(
                self.fc.ggml_type,
                slice_matrix(&self.gguf, self.fc),
                self.fc.nrows,
                self.fc.ncols,
                b,
                &tapped_feats[off * feat_dim..(off + b) * feat_dim],
                &mut self.inp_g[..b * n_embd],
            );
            for t in 0..b {
                crate::model::rms_norm_inplace(
                    &mut self.inp_g[t * n_embd..(t + 1) * n_embd],
                    &self.enc_output_norm,
                    cfg.rms_norm_eps,
                );
            }

            let inp_slice = &self.inp_g[..b * n_embd];
            for (il, layer) in self.layers.iter().enumerate() {
                matmat(
                    layer.wk.ggml_type,
                    slice_matrix(&self.gguf, layer.wk),
                    layer.wk.nrows,
                    layer.wk.ncols,
                    b,
                    inp_slice,
                    &mut self.k_ctx[..b * kv_dim],
                );
                matmat(
                    layer.wv.ggml_type,
                    slice_matrix(&self.gguf, layer.wv),
                    layer.wv.nrows,
                    layer.wv.ncols,
                    b,
                    inp_slice,
                    &mut self.v_ctx[..b * kv_dim],
                );
                for t in 0..b {
                    let pos = start_pos + off + t;
                    let kt = &mut self.k_ctx[t * kv_dim..(t + 1) * kv_dim];
                    let vt = &self.v_ctx[t * kv_dim..(t + 1) * kv_dim];
                    if let Some(kn) = &layer.k_norm {
                        for h in 0..cfg.n_head_kv {
                            crate::model::rms_norm_inplace(
                                &mut kt[h * cfg.head_dim..(h + 1) * cfg.head_dim],
                                kn,
                                cfg.rms_norm_eps,
                            );
                        }
                    }
                    let cos_row = &self.rope_cos[pos * half..(pos + 1) * half];
                    let sin_row = &self.rope_sin[pos * half..(pos + 1) * half];
                    apply_rope(
                        kt,
                        cfg.n_head_kv,
                        cfg.head_dim,
                        cfg.head_dim,
                        RopeStyle::NeoX,
                        cos_row,
                        sin_row,
                    );
                    self.kv.write_kv(il, pos, kt, vt);
                }
            }
            off += b;
        }
        self.kv.len = (start_pos + n_tokens).max(self.kv.len);
    }

    /// Generate up to `draft_block_size - 1` speculative draft tokens starting after `anchor_tok`
    /// at `start_pos` in ONE parallel block-diffusion forward pass for a `TransformerModel` target.
    pub fn draft_block(
        &mut self,
        target_gguf: &GgufFile,
        target_model: &TransformerModel,
        anchor_tok: u32,
        start_pos: usize,
        draft_block_size: usize,
        p_min: f32,
    ) -> Vec<u32> {
        let lm = target_model.output_weight();
        let vocab = target_model.config.vocab_size;
        self.draft_block_with_target(
            target_gguf,
            |tok, dst| target_model.embed_token_raw(target_gguf, tok, dst),
            lm,
            vocab,
            anchor_tok,
            start_pos,
            draft_block_size,
            p_min,
        )
    }

    /// Generate up to `draft_block_size - 1` speculative draft tokens for an `Lfm3Model` target.
    pub fn draft_block_lfm3(
        &mut self,
        target_gguf: &GgufFile,
        target_model: &crate::lfm3::Lfm3Model,
        anchor_tok: u32,
        start_pos: usize,
        draft_block_size: usize,
        p_min: f32,
    ) -> Vec<u32> {
        let lm = target_model.output_weight();
        let vocab = target_model.config.vocab_size;
        self.draft_block_with_target(
            target_gguf,
            |tok, dst| target_model.embed_token_raw(target_gguf, tok, dst),
            lm,
            vocab,
            anchor_tok,
            start_pos,
            draft_block_size,
            p_min,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_block_with_target<F>(
        &mut self,
        target_gguf: &GgufFile,
        mut embed_raw: F,
        lm: MatrixRef,
        vocab: usize,
        anchor_tok: u32,
        start_pos: usize,
        draft_block_size: usize,
        p_min: f32,
    ) -> Vec<u32>
    where
        F: FnMut(u32, &mut [f32]),
    {
        let cfg = &self.config;
        let b = draft_block_size.clamp(2, cfg.block_size);
        let n_embd = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let n_ff = cfg.n_ff;
        let half = cfg.head_dim / 2;
        let heads_per_kv = cfg.n_head / cfg.n_head_kv;
        let inv_sqrt_d = 1.0 / (cfg.head_dim as f32).sqrt();

        // 1. Embed noise block [anchor_tok, MASK, MASK, ..., MASK] via target's raw `token_embd`
        // (no target `embd_rms_norm`, matching upstream `dflash.cpp`).
        embed_raw(anchor_tok, &mut self.x_b[0..n_embd]);
        if b > 1 {
            embed_raw(cfg.mask_token_id, &mut self.x_b[n_embd..2 * n_embd]);
            for t in 2..b {
                self.x_b.copy_within(n_embd..2 * n_embd, t * n_embd);
            }
        }

        // 2. Run 5 non-causal DFlash-2 layers over all `b` block positions simultaneously
        let ctx_end = self.kv.len.min(start_pos);
        let ctx_start = (start_pos + b).saturating_sub(cfg.swa_window).min(ctx_end);
        let ctx_len = ctx_end - ctx_start;

        let mut t0 = std::time::Instant::now();
        for (il, layer) in self.layers.iter().enumerate() {
            for t in 0..b {
                rms_norm(
                    &mut self.xb_b[t * n_embd..(t + 1) * n_embd],
                    &self.x_b[t * n_embd..(t + 1) * n_embd],
                    &layer.attn_norm,
                    cfg.rms_norm_eps,
                );
            }

            let has_attn_conv = layer.attn_conv_proj.is_some() && layer.attn_conv_base.is_some();
            t0 = std::time::Instant::now();
            if let (Some(cp), Some(cb)) = (layer.attn_conv_proj, layer.attn_conv_base.as_deref()) {
                matmat(
                    cp.ggml_type,
                    slice_matrix(&self.gguf, cp),
                    cp.nrows,
                    cp.ncols,
                    b,
                    &self.xb_b[..b * n_embd],
                    &mut self.conv_dyn[..b * cp.nrows],
                );
                apply_dflash2_conv(
                    &self.xb_b[..b * n_embd],
                    &self.conv_dyn[..b * cp.nrows],
                    cb,
                    b,
                    n_embd,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    0,
                    &mut self.conv_tmp[..b * n_embd],
                );
                self.xb_b[..b * n_embd].copy_from_slice(&self.conv_tmp[..b * n_embd]);
            }
            self.prof_conv_ns += t0.elapsed().as_nanos() as u64;
            t0 = std::time::Instant::now();

            let norm_in = &self.xb_b[..b * n_embd];
            matmat(
                layer.wq.ggml_type,
                slice_matrix(&self.gguf, layer.wq),
                layer.wq.nrows,
                layer.wq.ncols,
                b,
                norm_in,
                &mut self.q_b[..b * q_dim],
            );
            matmat(
                layer.wk.ggml_type,
                slice_matrix(&self.gguf, layer.wk),
                layer.wk.nrows,
                layer.wk.ncols,
                b,
                norm_in,
                &mut self.k_b[..b * kv_dim],
            );
            matmat(
                layer.wv.ggml_type,
                slice_matrix(&self.gguf, layer.wv),
                layer.wv.nrows,
                layer.wv.ncols,
                b,
                norm_in,
                &mut self.v_b[..b * kv_dim],
            );

            for t in 0..b {
                let pos = start_pos + t;
                let qt = &mut self.q_b[t * q_dim..(t + 1) * q_dim];
                let kt = &mut self.k_b[t * kv_dim..(t + 1) * kv_dim];
                if let Some(qn) = &layer.q_norm {
                    for h in 0..cfg.n_head {
                        crate::model::rms_norm_inplace(
                            &mut qt[h * cfg.head_dim..(h + 1) * cfg.head_dim],
                            qn,
                            cfg.rms_norm_eps,
                        );
                    }
                }
                if let Some(kn) = &layer.k_norm {
                    for h in 0..cfg.n_head_kv {
                        crate::model::rms_norm_inplace(
                            &mut kt[h * cfg.head_dim..(h + 1) * cfg.head_dim],
                            kn,
                            cfg.rms_norm_eps,
                        );
                    }
                }
                let cos_row = &self.rope_cos[pos * half..(pos + 1) * half];
                let sin_row = &self.rope_sin[pos * half..(pos + 1) * half];
                apply_rope(qt, cfg.n_head, cfg.head_dim, cfg.head_dim, RopeStyle::NeoX, cos_row, sin_row);
                apply_rope(kt, cfg.n_head_kv, cfg.head_dim, cfg.head_dim, RopeStyle::NeoX, cos_row, sin_row);
            }

            // Non-causal cache-aware attention: attend over [ctx_start..ctx_end] + all `b` block keys!
            let total_k = ctx_len + b;
            self.att_b[..b * q_dim].fill(0.0);
            for t in 0..b {
                let qt = &self.q_b[t * q_dim..(t + 1) * q_dim];
                let att_out = &mut self.att_b[t * q_dim..(t + 1) * q_dim];
                for h in 0..cfg.n_head {
                    let kv_h = h / heads_per_kv;
                    let q_head = &qt[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for ci in 0..ctx_len {
                        let sc = self.kv.dot_k_head(il, ctx_start + ci, kv_h, cfg.head_dim, q_head) * inv_sqrt_d;
                        self.att_scores[ci] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    for bt in 0..b {
                        let kb_off = bt * kv_dim + kv_h * cfg.head_dim;
                        let k_h = &self.k_b[kb_off..kb_off + cfg.head_dim];
                        let sc = dot_f32(q_head, k_h) * inv_sqrt_d;
                        self.att_scores[ctx_len + bt] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for idx in 0..total_k {
                        let e = (self.att_scores[idx] - max_s).exp();
                        self.att_scores[idx] = e;
                        sum_e += e;
                    }
                    let inv_sum = 1.0 / sum_e.max(1e-12);
                    let out_head = &mut att_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                    for ci in 0..ctx_len {
                        let w = self.att_scores[ci] * inv_sum;
                        self.kv.axpy_v_head(il, ctx_start + ci, kv_h, cfg.head_dim, out_head, w);
                    }
                    for bt in 0..b {
                        let w = self.att_scores[ctx_len + bt] * inv_sum;
                        let vb_off = bt * kv_dim + kv_h * cfg.head_dim;
                        let v_h = &self.v_b[vb_off..vb_off + cfg.head_dim];
                        for d in 0..cfg.head_dim {
                            out_head[d] += w * v_h[d];
                        }
                    }
                }
            }

            // Output projection + post-attention dynamic conv (side = 1) + residual add
            matmat(
                layer.wo.ggml_type,
                slice_matrix(&self.gguf, layer.wo),
                layer.wo.nrows,
                layer.wo.ncols,
                b,
                &self.att_b[..b * q_dim],
                &mut self.xb_b[..b * n_embd],
            );
            self.prof_attn_ns += t0.elapsed().as_nanos() as u64;
            t0 = std::time::Instant::now();
            if has_attn_conv {
                let cp = layer.attn_conv_proj.unwrap();
                let cb = layer.attn_conv_base.as_deref().unwrap();
                apply_dflash2_conv(
                    &self.xb_b[..b * n_embd],
                    &self.conv_dyn[..b * cp.nrows],
                    cb,
                    b,
                    n_embd,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    1,
                    &mut self.conv_tmp[..b * n_embd],
                );
                for i in 0..b * n_embd {
                    self.x_b[i] += self.conv_tmp[i];
                }
            } else {
                for i in 0..b * n_embd {
                    self.x_b[i] += self.xb_b[i];
                }
            }

            // FFN norm + pre-FFN dynamic conv (side = 0) + SwiGLU FFN + post-FFN conv (side = 1)
            for t in 0..b {
                rms_norm(
                    &mut self.xb_b[t * n_embd..(t + 1) * n_embd],
                    &self.x_b[t * n_embd..(t + 1) * n_embd],
                    &layer.ffn_norm,
                    cfg.rms_norm_eps,
                );
            }
            let has_ffn_conv = layer.ffn_conv_proj.is_some() && layer.ffn_conv_base.is_some();
            if let (Some(cp), Some(cb)) = (layer.ffn_conv_proj, layer.ffn_conv_base.as_deref()) {
                matmat(
                    cp.ggml_type,
                    slice_matrix(&self.gguf, cp),
                    cp.nrows,
                    cp.ncols,
                    b,
                    &self.xb_b[..b * n_embd],
                    &mut self.conv_dyn[..b * cp.nrows],
                );
                apply_dflash2_conv(
                    &self.xb_b[..b * n_embd],
                    &self.conv_dyn[..b * cp.nrows],
                    cb,
                    b,
                    n_embd,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    0,
                    &mut self.conv_tmp[..b * n_embd],
                );
                self.xb_b[..b * n_embd].copy_from_slice(&self.conv_tmp[..b * n_embd]);
            }
            self.prof_conv_ns += t0.elapsed().as_nanos() as u64;
            t0 = std::time::Instant::now();

            let ffn_in = &self.xb_b[..b * n_embd];
            matmat(
                layer.w_gate.ggml_type,
                slice_matrix(&self.gguf, layer.w_gate),
                layer.w_gate.nrows,
                layer.w_gate.ncols,
                b,
                ffn_in,
                &mut self.hb_b[..b * n_ff],
            );
            matmat(
                layer.w_up.ggml_type,
                slice_matrix(&self.gguf, layer.w_up),
                layer.w_up.nrows,
                layer.w_up.ncols,
                b,
                ffn_in,
                &mut self.hb2_b[..b * n_ff],
            );
            for t in 0..b {
                apply_gated_act(
                    &mut self.hb_b[t * n_ff..(t + 1) * n_ff],
                    &self.hb2_b[t * n_ff..(t + 1) * n_ff],
                    FfnActivation::SiLU,
                );
            }
            matmat(
                layer.w_down.ggml_type,
                slice_matrix(&self.gguf, layer.w_down),
                layer.w_down.nrows,
                layer.w_down.ncols,
                b,
                &self.hb_b[..b * n_ff],
                &mut self.xb_b[..b * n_embd],
            );
            self.prof_ffn_ns += t0.elapsed().as_nanos() as u64;
            t0 = std::time::Instant::now();

            if has_ffn_conv {
                let cp = layer.ffn_conv_proj.unwrap();
                let cb = layer.ffn_conv_base.as_deref().unwrap();
                apply_dflash2_conv(
                    &self.xb_b[..b * n_embd],
                    &self.conv_dyn[..b * cp.nrows],
                    cb,
                    b,
                    n_embd,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    1,
                    &mut self.conv_tmp[..b * n_embd],
                );
                for i in 0..b * n_embd {
                    self.x_b[i] += self.conv_tmp[i];
                }
            } else {
                for i in 0..b * n_embd {
                    self.x_b[i] += self.xb_b[i];
                }
            }
            self.prof_conv_ns += t0.elapsed().as_nanos() as u64;
        }
        let _ = t0;

        // 3. Final RMSNorm on masked positions `1..b`
        let t_lm = std::time::Instant::now();
        let n_draft = b - 1;
        for t in 0..n_draft {
            let src = &self.x_b[(t + 1) * n_embd..(t + 2) * n_embd];
            let dst = &mut self.xb_b[t * n_embd..(t + 1) * n_embd];
            rms_norm(dst, src, &self.output_norm, cfg.rms_norm_eps);
        }

        // 4. Project masked positions through target's `lm_head` ONCE (batched!)
        // Per `dflash.cpp`: only apply logit_scale/softcap if DFlash's own GGUF specifies them
        // (applying target's 0.1961 scale would shrink unary 5.1x relative to selector scores!).
        self.draft_logits.resize(n_draft * vocab, 0.0);
        matmat(
            lm.ggml_type,
            slice_matrix(target_gguf, lm),
            lm.nrows,
            lm.ncols,
            n_draft,
            &self.xb_b[..n_draft * n_embd],
            &mut self.draft_logits[..n_draft * vocab],
        );
        self.prof_lm_ns += t_lm.elapsed().as_nanos() as u64;
        let t_sel = std::time::Instant::now();

        // 5. DFlash-2 pairwise candidate selector walk (or direct argmax if DFlash1)
        let mut drafted = Vec::with_capacity(n_draft);
        if let (Some(sel_h), Some(sel_prev), Some(sel_next)) =
            (self.selector_hidden, self.selector_prev, self.selector_next)
        {
            let rank = cfg.selector_rank;
            let top_k = cfg.selector_top_k.min(vocab);
            self.selector_gates.resize(n_draft * rank, 0.0);
            matmat(
                sel_h.ggml_type,
                slice_matrix(&self.gguf, sel_h),
                sel_h.nrows,
                sel_h.ncols,
                n_draft,
                &self.xb_b[..n_draft * n_embd],
                &mut self.selector_gates[..n_draft * rank],
            );

            let prev_bytes = slice_matrix(&self.gguf, sel_prev);
            let next_bytes = slice_matrix(&self.gguf, sel_next);
            let prev_rb = (sel_prev.ncols / sel_prev.ggml_type.block_size()) * sel_prev.ggml_type.type_size();
            let next_rb = (sel_next.ncols / sel_next.ggml_type.block_size()) * sel_next.ggml_type.type_size();

            let mut prev_tok = anchor_tok as usize;
            let mut cands: Vec<(usize, f32)> = Vec::with_capacity(top_k + 1);
            let mut scores = vec![0.0f32; top_k];

            for t in 0..n_draft {
                let row = &self.draft_logits[t * vocab..(t + 1) * vocab];
                // Top-K scan in O(vocab) with tiny K=16 sorted insertion
                cands.clear();
                let mut min_val = f32::NEG_INFINITY;
                for (id, &val) in row.iter().enumerate() {
                    if cands.len() < top_k || val > min_val {
                        let pos = cands.partition_point(|&(_, v)| v > val);
                        cands.insert(pos, (id, val));
                        if cands.len() > top_k {
                            cands.pop();
                        }
                        if cands.len() == top_k {
                            min_val = cands[top_k - 1].1;
                        }
                    }
                }

                // cond = selector_predecessor[prev_tok] * gate[t]
                let p_off = prev_tok.min(sel_prev.nrows - 1) * prev_rb;
                dequantize_row(
                    sel_prev.ggml_type,
                    &prev_bytes[p_off..p_off + prev_rb],
                    &mut self.pred_vec[..rank],
                );
                let gate = &self.selector_gates[t * rank..(t + 1) * rank];
                for r in 0..rank {
                    self.cond_vec[r] = self.pred_vec[r] * gate[r];
                }

                let mut best_k = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                for (k, &(cid, unary)) in cands.iter().enumerate() {
                    let n_off = cid.min(sel_next.nrows - 1) * next_rb;
                    dequantize_row(
                        sel_next.ggml_type,
                        &next_bytes[n_off..n_off + next_rb],
                        &mut self.succ_vec[..rank],
                    );
                    let s = unary + dot_f32(&self.succ_vec[..rank], &self.cond_vec[..rank]);
                    scores[k] = s;
                    if s > best_s {
                        best_s = s;
                        best_k = k;
                    }
                }

                if p_min > 0.0 {
                    let mut sum_e = 0.0f32;
                    for &s in &scores[..cands.len()] {
                        sum_e += (s - best_s).exp();
                    }
                    if 1.0 / sum_e < p_min {
                        break;
                    }
                }

                let chosen = cands[best_k].0;
                drafted.push(chosen as u32);
                prev_tok = chosen;
            }
        } else {
            for t in 0..n_draft {
                let row = &self.draft_logits[t * vocab..(t + 1) * vocab];
                let mut best_id = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (id, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_id = id;
                    }
                }
                drafted.push(best_id as u32);
            }
        }

        self.prof_sel_ns += t_sel.elapsed().as_nanos() as u64;
        drafted
    }
}

/// DFlash-2 causal left-padded grouped dynamic 1D convolution across the draft block (`dflash2.cpp`).
#[allow(clippy::too_many_arguments)]
fn apply_dflash2_conv(
    hidden: &[f32],
    dynamic: &[f32],
    base: &[f32],
    block_size: usize,
    n_embd: usize,
    kernel_size: usize,
    group_size: usize,
    side: usize,
    out: &mut [f32],
) {
    let n_groups = n_embd / group_size;
    let dyn_stride = 2 * kernel_size * n_groups;
    let base_side_off = side * kernel_size * n_embd;
    let dyn_side_off = side * kernel_size * n_groups;

    out[..block_size * n_embd].fill(0.0);
    let n_taps = kernel_size.min(block_size);

    for t in 0..block_size {
        let out_t = &mut out[t * n_embd..(t + 1) * n_embd];
        let dyn_t = &dynamic[t * dyn_stride + dyn_side_off..];
        for tap in 0..n_taps {
            if t < tap {
                continue;
            }
            let src = &hidden[(t - tap) * n_embd..(t - tap + 1) * n_embd];
            let base_tap = &base[base_side_off + tap * n_embd..];
            let dyn_tap = &dyn_t[tap * n_groups..];
            for g in 0..n_groups {
                let d_coeff = dyn_tap[g];
                let c0 = g * group_size;
                for j in 0..group_size {
                    let c = c0 + j;
                    out_t[c] += (d_coeff + base_tap[c]) * src[c];
                }
            }
        }
    }
}

/// Helper to read `f16` slice cleanly (kept for parity if needed).
#[allow(dead_code)]
fn _unused_check(_x: u16) -> f32 {
    f16_to_f32(_x)
}

#[allow(dead_code)]
fn _unused_ggml(_t: GgmlType) {}
