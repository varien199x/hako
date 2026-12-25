//! Pure-Rust DSpark Speculative Drafter for `inkling2` / `inkling2_loop` (zero `llama.cpp`!).
//!
//! Implements Thinking Machines Lab's Inkling-2-Mini DSpark (`general.architecture = "dflash"`
//! with per-layer `ctx_mix`, learned `mask_embd`, and low-rank RNN Markov head):
//! - Per-layer learned scalar mix (`ctx_mix`) over target taps `[5, 23, 41, 48]` -> `ctx_norm` -> `k_ctx`/`v_ctx`
//! - 3-layer `Q8_0` non-causal GQA block-diffusion backbone (`block_size = 8`, `SWA = [true, false, true]`, RoPE `1e6`)
//! - Shared target `token_embd` (normed via `token_embd_norm`) and `output.weight` (`IQ4_XS` batched `matmat`)
//! - Sequential rank-256 RNN Markov head (`markov_w1`, `joint_proj`, `markov_w2`, `f_rnn` context)
//! - 100% lossless speculative verification against `Inkling2Model::forward_batch_with_taps`!

use std::path::Path;

use crate::error::{PocketError, Result};
use crate::gguf::GgufFile;
use crate::inkling2::Inkling2Model;
use crate::model::{
    apply_gated_act, apply_rope, slice_matrix, FfnActivation, KvCache, KvPrefixSnapshot, MatrixRef,
    RopeStyle,
};
use crate::quant::dequantize_row;
use crate::simd::{dot_f32, matmat, matvec, rms_norm, ActivationCache};

#[derive(Debug, Clone)]
pub struct DSparkConfig {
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
    pub is_swa: Vec<bool>,
    pub final_logit_softcap: f32,
    pub block_size: usize,
    pub target_layers: Vec<usize>,
    pub markov_rank: usize,
    pub vocab_size: usize,
}

impl DSparkConfig {
    #[inline]
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }
    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}

struct DSparkLayer {
    ctx_mix: Vec<f32>,         // `[n_taps]`
    ctx_norm: Vec<f32>,        // `[n_embd]`
    wk_ctx: MatrixRef,         // `[n_embd, kv_dim]`
    wv_ctx: MatrixRef,         // `[n_embd, kv_dim]`
    k_ctx_norm: Vec<f32>,      // `[head_dim]`
    attn_norm: Vec<f32>,       // `[n_embd]`
    wq: MatrixRef,             // `[n_embd, q_dim]`
    wk: MatrixRef,             // `[n_embd, kv_dim]`
    wv: MatrixRef,             // `[n_embd, kv_dim]`
    wo: MatrixRef,             // `[q_dim, n_embd]`
    q_norm: Vec<f32>,          // `[head_dim]`
    k_norm: Vec<f32>,          // `[head_dim]`
    ffn_norm: Vec<f32>,        // `[n_embd]`
    w_gate: MatrixRef,         // `[n_embd, n_ff]`
    w_up: MatrixRef,           // `[n_embd, n_ff]`
    w_down: MatrixRef,         // `[n_ff, n_embd]`
}

/// Compact snapshot of DSpark's target-feature KV cache and `f_rnn_cache` up to `prefix_len`.
#[derive(Clone)]
pub struct DSparkPrefixSnapshot {
    pub kv: KvPrefixSnapshot,
    pub f_rnn: Vec<f32>,
}

impl DSparkPrefixSnapshot {
    pub fn byte_size(&self) -> usize {
        self.kv.byte_size() + self.f_rnn.len() * std::mem::size_of::<f32>()
    }

    pub fn write_to<W: std::io::Write>(&self, w: &mut W) -> std::io::Result<()> {
        self.kv.write_to(w)?;
        w.write_all(&(self.f_rnn.len() as u64).to_le_bytes())?;
        for &v in &self.f_rnn {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn read_from<R: std::io::Read>(r: &mut R) -> std::io::Result<Self> {
        let kv = KvPrefixSnapshot::read_from(r)?;
        let mut u8b = [0u8; 8];
        r.read_exact(&mut u8b)?;
        let n = u64::from_le_bytes(u8b) as usize;
        if n > 16 * 1024 * 1024 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "f_rnn too large"));
        }
        let mut raw = vec![0u8; n * 4];
        r.read_exact(&mut raw)?;
        let mut f_rnn = Vec::with_capacity(n);
        for ch in raw.chunks_exact(4) {
            f_rnn.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        Ok(Self { kv, f_rnn })
    }
}

pub struct DSparkDrafter {
    gguf: GgufFile,
    pub config: DSparkConfig,
    token_embd_norm: Vec<f32>,
    mask_embd: Vec<f32>,       // `[(block_size - 1) * n_embd]`
    output_norm: Vec<f32>,
    markov_ctx_mix: Vec<f32>,  // `[n_taps]`
    markov_ctx_norm: Vec<f32>, // `[n_embd]`
    markov_w1: MatrixRef,      // `[markov_rank, vocab_size]`
    joint_proj: MatrixRef,     // `[2*n_embd + 2*markov_rank, 3*markov_rank]`
    joint_proj_b: Vec<f32>,    // `[3*markov_rank]`
    markov_w2: MatrixRef,      // `[markov_rank, vocab_size]`
    markov_w2_b: Vec<f32>,     // `[vocab_size]`
    layers: Vec<DSparkLayer>,
    kv: KvCache,
    /// Per-position cached `f_rnn` context vectors `[max_ctx * n_embd]`.
    f_rnn_cache: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    // Pre-allocated scratch buffers
    x_b: Vec<f32>,
    xb_b: Vec<f32>,
    q_b: Vec<f32>,
    k_b: Vec<f32>,
    v_b: Vec<f32>,
    att_b: Vec<f32>,
    att_scores: Vec<f32>,
    hb_b: Vec<f32>,
    hb2_b: Vec<f32>,
    base_logits_pad: Vec<f32>,
    markov_bias: Vec<f32>,
    // Zero-alloc scratch for `inject_target_features` & `draft_block`
    inj_mixed: Vec<f32>,
    inj_normed: Vec<f32>,
    inj_k_ctx: Vec<f32>,
    inj_v_ctx: Vec<f32>,
    raw_anchor: Vec<f32>,
    markov_state: Vec<f32>,
    markov_w1_prev: Vec<f32>,
    markov_joint_in: Vec<f32>,
    markov_joint_out: Vec<f32>,
    markov_vec: Vec<f32>,
    act_cache: ActivationCache,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub total_steps: usize,
}

impl DSparkDrafter {
    pub fn load<P: AsRef<Path>>(path: P, target_max_ctx: usize) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        let arch = gguf.meta_str("general.architecture").unwrap_or("unknown");
        if arch != "dflash" {
            return Err(PocketError::InvalidGguf(format!(
                "expected general.architecture = \"dflash\" for DSpark, got \"{arch}\""
            )));
        }
        if gguf.tensor_info("markov_w1.weight").is_none()
            || gguf.tensor_info("blk.0.ctx_mix.weight").is_none()
        {
            return Err(PocketError::InvalidGguf(
                "not a DSpark ctx_mix+markov drafter".into(),
            ));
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
            .unwrap_or(1e-6);
        let rope_freq_base = gguf.meta_f32("dflash.rope.freq_base").unwrap_or(1_000_000.0);
        let swa_window = gguf
            .meta_usize("dflash.attention.sliding_window")
            .unwrap_or(1025);
        let is_swa = gguf
            .meta_bool_array("dflash.attention.sliding_window_pattern")
            .unwrap_or_else(|| vec![true; n_layer]);
        let final_logit_softcap = gguf
            .meta_f32("dflash.final_logit_softcapping")
            .unwrap_or(30.0);
        let block_size = gguf.meta_usize("dflash.block_size").unwrap_or(8);
        let target_layers = gguf
            .meta_usize_array("dflash.target_layers")
            .ok_or_else(|| PocketError::MissingMetadata("dflash.target_layers".into()))?;

        let req_mat = |name: &str| -> Result<MatrixRef> {
            let info = gguf
                .tensor_info(name)
                .ok_or_else(|| PocketError::MissingTensor(name.to_owned()))?;
            Ok(MatrixRef::from_info(info))
        };
        let load_f32 = |name: &str| -> Result<Vec<f32>> {
            let (info, data) = gguf.require_tensor(name)?;
            let mut out = vec![0.0f32; info.n_elements()];
            dequantize_row(info.ggml_type, data, &mut out);
            Ok(out)
        };

        let markov_w1 = req_mat("markov_w1.weight")?;
        let markov_rank = markov_w1.ncols;
        let vocab_size = markov_w1.nrows;
        let markov_w2 = req_mat("markov_w2.weight")?;
        let markov_w2_b = load_f32("markov_w2.bias")?;
        let joint_proj = req_mat("joint_proj.weight")?;
        let joint_proj_b = load_f32("joint_proj.bias")?;
        let markov_ctx_mix = load_f32("markov_ctx_mix.weight")?;
        let markov_ctx_norm = load_f32("markov_ctx_norm.weight")?;
        let token_embd_norm = load_f32("token_embd_norm.weight")?;
        let output_norm = load_f32("output_norm.weight")?;

        // Dequantize tiny `mask_embd.weight` (`[n_embd, block_size - 1]`) once into F32
        let (me_info, me_data) = gguf.require_tensor("mask_embd.weight")?;
        let mut mask_embd = vec![0.0f32; me_info.n_elements()];
        let me_row_bytes =
            (me_info.ncols() / me_info.ggml_type.block_size()) * me_info.ggml_type.type_size();
        for r in 0..me_info.nrows() {
            dequantize_row(
                me_info.ggml_type,
                &me_data[r * me_row_bytes..(r + 1) * me_row_bytes],
                &mut mask_embd[r * n_embd..(r + 1) * n_embd],
            );
        }

        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            layers.push(DSparkLayer {
                ctx_mix: load_f32(&format!("blk.{i}.ctx_mix.weight"))?,
                ctx_norm: load_f32(&format!("blk.{i}.ctx_norm.weight"))?,
                wk_ctx: req_mat(&format!("blk.{i}.attn_k_ctx.weight"))?,
                wv_ctx: req_mat(&format!("blk.{i}.attn_v_ctx.weight"))?,
                k_ctx_norm: load_f32(&format!("blk.{i}.attn_k_ctx_norm.weight"))?,
                attn_norm: load_f32(&format!("blk.{i}.attn_norm.weight"))?,
                wq: req_mat(&format!("blk.{i}.attn_q.weight"))?,
                wk: req_mat(&format!("blk.{i}.attn_k.weight"))?,
                wv: req_mat(&format!("blk.{i}.attn_v.weight"))?,
                wo: req_mat(&format!("blk.{i}.attn_output.weight"))?,
                q_norm: load_f32(&format!("blk.{i}.attn_q_norm.weight"))?,
                k_norm: load_f32(&format!("blk.{i}.attn_k_norm.weight"))?,
                ffn_norm: load_f32(&format!("blk.{i}.ffn_norm.weight"))?,
                w_gate: req_mat(&format!("blk.{i}.ffn_gate.weight"))?,
                w_up: req_mat(&format!("blk.{i}.ffn_up.weight"))?,
                w_down: req_mat(&format!("blk.{i}.ffn_down.weight"))?,
            });
        }

        let max_ctx = target_max_ctx.max(64) + block_size + 8;
        let config = DSparkConfig {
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
            is_swa,
            final_logit_softcap,
            block_size,
            target_layers,
            markov_rank,
            vocab_size,
        };

        let half_rope = head_dim / 2;
        let mut rope_cos = vec![0.0f32; max_ctx * half_rope];
        let mut rope_sin = vec![0.0f32; max_ctx * half_rope];
        for pos in 0..max_ctx {
            for i in 0..half_rope {
                let freq = 1.0f32 / rope_freq_base.powf((2 * i) as f32 / head_dim as f32);
                let theta = (pos as f32) * freq;
                rope_cos[pos * half_rope + i] = theta.cos();
                rope_sin[pos * half_rope + i] = theta.sin();
            }
        }

        let kv = KvCache::new_checked(n_layer, max_ctx, config.kv_dim(), config.head_dim);
        let bs = block_size;
        Ok(Self {
            gguf,
            f_rnn_cache: vec![0.0; max_ctx * n_embd],
            x_b: vec![0.0; bs * n_embd],
            xb_b: vec![0.0; bs * n_embd],
            q_b: vec![0.0; bs * config.q_dim()],
            k_b: vec![0.0; bs * config.kv_dim()],
            v_b: vec![0.0; bs * config.kv_dim()],
            att_b: vec![0.0; bs * config.q_dim()],
            att_scores: vec![0.0; max_ctx + bs + 4],
            hb_b: vec![0.0; bs * n_ff],
            hb2_b: vec![0.0; bs * n_ff],
            base_logits_pad: Vec::new(),
            markov_bias: vec![0.0; vocab_size],
            inj_mixed: vec![0.0; bs * n_embd],
            inj_normed: vec![0.0; bs * n_embd],
            inj_k_ctx: vec![0.0; bs * config.kv_dim()],
            inj_v_ctx: vec![0.0; bs * config.kv_dim()],
            raw_anchor: vec![0.0; n_embd],
            markov_state: vec![0.0; markov_rank],
            markov_w1_prev: vec![0.0; markov_rank],
            markov_joint_in: vec![0.0; 2 * markov_rank + 2 * n_embd],
            markov_joint_out: vec![0.0; 3 * markov_rank],
            markov_vec: vec![0.0; markov_rank],
            act_cache: ActivationCache::default(),
            config,
            token_embd_norm,
            mask_embd,
            output_norm,
            markov_ctx_mix,
            markov_ctx_norm,
            markov_w1,
            joint_proj,
            joint_proj_b,
            markov_w2,
            markov_w2_b,
            layers,
            kv,
            rope_cos,
            rope_sin,
            total_drafted: 0,
            total_accepted: 0,
            total_steps: 0,
        })
    }

    pub fn file_size(&self) -> u64 {
        self.gguf.file_size()
    }

    pub fn target_layers(&self) -> &[usize] {
        &self.config.target_layers
    }

    pub fn kv_len(&self) -> usize {
        self.kv.len
    }

    pub fn reset_kv(&mut self) {
        self.kv.clear();
    }

    pub fn truncate_kv(&mut self, len: usize) {
        self.kv.len = self.kv.len.min(len);
    }

    pub fn snapshot_prefix(&self, prefix_len: usize) -> Option<DSparkPrefixSnapshot> {
        let kv = self.kv.snapshot_prefix(prefix_len)?;
        let need_f = prefix_len * self.config.n_embd;
        if need_f > self.f_rnn_cache.len() {
            return None;
        }
        Some(DSparkPrefixSnapshot {
            kv,
            f_rnn: self.f_rnn_cache[..need_f].to_vec(),
        })
    }

    pub fn restore_prefix(&mut self, snap: &DSparkPrefixSnapshot) -> bool {
        if snap.f_rnn.len() > self.f_rnn_cache.len() {
            return false;
        }
        if !self.kv.restore_prefix(&snap.kv) {
            return false;
        }
        self.f_rnn_cache[..snap.f_rnn.len()].copy_from_slice(&snap.f_rnn);
        true
    }

    pub fn resize_context(&mut self, target_max_ctx: usize) {
        let max_ctx = target_max_ctx.max(64) + self.config.block_size + 8;
        if max_ctx == self.config.max_ctx {
            self.reset_kv();
            return;
        }
        self.config.max_ctx = max_ctx;
        let head_dim = self.config.head_dim;
        let half_rope = head_dim / 2;
        self.rope_cos.resize(max_ctx * half_rope, 0.0);
        self.rope_sin.resize(max_ctx * half_rope, 0.0);
        for pos in 0..max_ctx {
            for i in 0..half_rope {
                let freq = 1.0f32 / self.config.rope_freq_base.powf((2 * i) as f32 / head_dim as f32);
                let theta = (pos as f32) * freq;
                self.rope_cos[pos * half_rope + i] = theta.cos();
                self.rope_sin[pos * half_rope + i] = theta.sin();
            }
        }
        self.kv = KvCache::new_checked(self.config.n_layer, max_ctx, self.config.kv_dim(), self.config.head_dim);
        self.f_rnn_cache.resize(max_ctx * self.config.n_embd, 0.0);
        self.att_scores.resize(max_ctx + self.config.block_size + 4, 0.0);
    }

    /// Inject `n_tokens` newly committed target feature taps (`[n_tokens, n_taps, n_embd]`)
    /// starting at `start_pos` into DSpark's per-layer KV cache and `f_rnn_cache`.
    pub fn inject_target_features(&mut self, tapped: &[f32], start_pos: usize, n_tokens: usize) {
        if n_tokens == 0 {
            return;
        }
        let cfg = &self.config;
        let n_embd = cfg.n_embd;
        let n_taps = cfg.target_layers.len();
        let kv_dim = cfg.kv_dim();
        let head_dim = cfg.head_dim;

        // 1. Compute & cache `f_rnn` for each committed position `start_pos + t`
        let need_emb = n_tokens * n_embd;
        let need_kv = n_tokens * kv_dim;
        if self.inj_mixed.len() < need_emb {
            self.inj_mixed.resize(need_emb, 0.0);
            self.inj_normed.resize(need_emb, 0.0);
        }
        if self.inj_k_ctx.len() < need_kv {
            self.inj_k_ctx.resize(need_kv, 0.0);
            self.inj_v_ctx.resize(need_kv, 0.0);
        }
        for t in 0..n_tokens {
            let dst = &mut self.inj_mixed[t * n_embd..(t + 1) * n_embd];
            dst.fill(0.0);
            for k in 0..n_taps {
                let w = self.markov_ctx_mix[k];
                let src = &tapped[(t * n_taps + k) * n_embd..(t * n_taps + k + 1) * n_embd];
                for i in 0..n_embd {
                    dst[i] += w * src[i];
                }
            }
            let pos = start_pos + t;
            if pos < cfg.max_ctx {
                rms_norm(
                    &mut self.f_rnn_cache[pos * n_embd..(pos + 1) * n_embd],
                    dst,
                    &self.markov_ctx_norm,
                    cfg.rms_norm_eps,
                );
            }
        }

        // 2. Per-layer `ctx_mix` -> `ctx_norm` -> `wk_ctx` / `wv_ctx` -> `k_ctx_norm` -> RoPE -> KV cache
        for il in 0..cfg.n_layer {
            let layer = &self.layers[il];
            for t in 0..n_tokens {
                let dst = &mut self.inj_mixed[t * n_embd..(t + 1) * n_embd];
                dst.fill(0.0);
                for k in 0..n_taps {
                    let w = layer.ctx_mix[k];
                    let src = &tapped[(t * n_taps + k) * n_embd..(t * n_taps + k + 1) * n_embd];
                    for i in 0..n_embd {
                        dst[i] += w * src[i];
                    }
                }
                rms_norm(
                    &mut self.inj_normed[t * n_embd..(t + 1) * n_embd],
                    dst,
                    &layer.ctx_norm,
                    cfg.rms_norm_eps,
                );
            }
            matmat(
                layer.wk_ctx.ggml_type,
                slice_matrix(&self.gguf, layer.wk_ctx),
                layer.wk_ctx.nrows,
                layer.wk_ctx.ncols,
                n_tokens,
                &self.inj_normed[..need_emb],
                &mut self.inj_k_ctx[..need_kv],
            );
            matmat(
                layer.wv_ctx.ggml_type,
                slice_matrix(&self.gguf, layer.wv_ctx),
                layer.wv_ctx.nrows,
                layer.wv_ctx.ncols,
                n_tokens,
                &self.inj_normed[..need_emb],
                &mut self.inj_v_ctx[..need_kv],
            );

            for t in 0..n_tokens {
                let pos = start_pos + t;
                let k_t = &mut self.inj_k_ctx[t * kv_dim..(t + 1) * kv_dim];
                for h in 0..cfg.n_head_kv {
                    let kh = &mut k_t[h * head_dim..(h + 1) * head_dim];
                    let mut tmp = [0.0f32; 128];
                    rms_norm(&mut tmp[..head_dim], kh, &layer.k_ctx_norm, cfg.rms_norm_eps);
                    kh.copy_from_slice(&tmp[..head_dim]);
                }
                let half = head_dim / 2;
                apply_rope(
                    k_t,
                    cfg.n_head_kv,
                    head_dim,
                    head_dim,
                    RopeStyle::NeoX,
                    &self.rope_cos[pos * half..(pos + 1) * half],
                    &self.rope_sin[pos * half..(pos + 1) * half],
                );
                let v_t = &self.inj_v_ctx[t * kv_dim..(t + 1) * kv_dim];
                self.kv.write_kv(il, pos, k_t, v_t);
            }
        }
        self.kv.len = (start_pos + n_tokens).max(self.kv.len);
    }

    /// Draft `block_size - 1` (7) speculative tokens after `anchor_tok` at `anchor_pos`!
    /// Returns `[draft_1, ..., draft_{B-1}]` (does NOT include `anchor_tok`).
    pub fn draft_block(
        &mut self,
        target_gguf: &GgufFile,
        target_model: &Inkling2Model,
        anchor_tok: u32,
        anchor_pos: usize,
        max_drafts: usize,
    ) -> Vec<u32> {
        let cfg = &self.config;
        let bs = (max_drafts + 1).min(cfg.block_size).max(2);
        let n_drafts = bs - 1;
        let n_embd = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let head_dim = cfg.head_dim;

        // 1. Build input block: slot 0 = rms_norm(target.tok_embd[anchor_tok], token_embd_norm), slots 1..bs = mask_embd[0..n_drafts]
        target_model.embed_token_raw(target_gguf, anchor_tok, &mut self.raw_anchor);
        rms_norm(
            &mut self.x_b[0..n_embd],
            &self.raw_anchor,
            &self.token_embd_norm,
            cfg.rms_norm_eps,
        );
        self.x_b[n_embd..bs * n_embd].copy_from_slice(&self.mask_embd[0..n_drafts * n_embd]);

        // 2. Run 3 tiny `Q8_0` non-causal GQA Transformer layers
        let ctx_len = self.kv.len.min(anchor_pos);
        let heads_per_kv = cfg.n_head / cfg.n_head_kv;
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

        for il in 0..cfg.n_layer {
            let layer = &self.layers[il];
            for t in 0..bs {
                rms_norm(
                    &mut self.xb_b[t * n_embd..(t + 1) * n_embd],
                    &self.x_b[t * n_embd..(t + 1) * n_embd],
                    &layer.attn_norm,
                    cfg.rms_norm_eps,
                );
            }
            matmat(
                layer.wq.ggml_type,
                slice_matrix(&self.gguf, layer.wq),
                layer.wq.nrows,
                layer.wq.ncols,
                bs,
                &self.xb_b[..bs * n_embd],
                &mut self.q_b[..bs * q_dim],
            );
            matmat(
                layer.wk.ggml_type,
                slice_matrix(&self.gguf, layer.wk),
                layer.wk.nrows,
                layer.wk.ncols,
                bs,
                &self.xb_b[..bs * n_embd],
                &mut self.k_b[..bs * kv_dim],
            );
            matmat(
                layer.wv.ggml_type,
                slice_matrix(&self.gguf, layer.wv),
                layer.wv.nrows,
                layer.wv.ncols,
                bs,
                &self.xb_b[..bs * n_embd],
                &mut self.v_b[..bs * kv_dim],
            );

            for t in 0..bs {
                let pos = anchor_pos + t;
                let half = head_dim / 2;
                let cos_p = &self.rope_cos[pos * half..(pos + 1) * half];
                let sin_p = &self.rope_sin[pos * half..(pos + 1) * half];
                let qt = &mut self.q_b[t * q_dim..(t + 1) * q_dim];
                for h in 0..cfg.n_head {
                    let qh = &mut qt[h * head_dim..(h + 1) * head_dim];
                    let mut tmp = [0.0f32; 128];
                    rms_norm(&mut tmp[..head_dim], qh, &layer.q_norm, cfg.rms_norm_eps);
                    qh.copy_from_slice(&tmp[..head_dim]);
                }
                apply_rope(qt, cfg.n_head, head_dim, head_dim, RopeStyle::NeoX, cos_p, sin_p);

                let kt = &mut self.k_b[t * kv_dim..(t + 1) * kv_dim];
                for h in 0..cfg.n_head_kv {
                    let kh = &mut kt[h * head_dim..(h + 1) * head_dim];
                    let mut tmp = [0.0f32; 128];
                    rms_norm(&mut tmp[..head_dim], kh, &layer.k_norm, cfg.rms_norm_eps);
                    kh.copy_from_slice(&tmp[..head_dim]);
                }
                apply_rope(kt, cfg.n_head_kv, head_dim, head_dim, RopeStyle::NeoX, cos_p, sin_p);
            }

            // Non-causal attention: all `bs` queries attend to [SWA-windowed context KV, all `bs` block K/V]
            // Per `dspark.cpp` line 530 (`block_uniform = true`), the whole block shares anchor's SWA start!
            let is_swa = cfg.is_swa.get(il).copied().unwrap_or(false);
            let ctx_start = if is_swa {
                anchor_pos.saturating_sub(cfg.swa_window.saturating_sub(1))
            } else {
                0
            };
            let n_ctx = ctx_len.saturating_sub(ctx_start);
            let total_k = n_ctx + bs;

            self.att_b[..bs * q_dim].fill(0.0);
            for t in 0..bs {
                for h in 0..cfg.n_head {
                    let kv_h = h / heads_per_kv;
                    let q_head = &self.q_b[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for ci in 0..n_ctx {
                        let pk = ctx_start + ci;
                        let sc = self.kv.dot_k_head(il, pk, kv_h, head_dim, q_head) * inv_sqrt_d;
                        self.att_scores[ci] = sc;
                        if sc > max_s { max_s = sc; }
                    }
                    for bi in 0..bs {
                        let kh = &self.k_b[bi * kv_dim + kv_h * head_dim..bi * kv_dim + (kv_h + 1) * head_dim];
                        let sc = dot_f32(q_head, kh) * inv_sqrt_d;
                        self.att_scores[n_ctx + bi] = sc;
                        if sc > max_s { max_s = sc; }
                    }
                    let mut sum_e = 0.0f32;
                    for sc in self.att_scores.iter_mut().take(total_k) {
                        let e = (*sc - max_s).exp();
                        *sc = e;
                        sum_e += e;
                    }
                    let inv_sum = 1.0 / sum_e.max(1e-12);
                    let out_head = &mut self.att_b[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                    for ci in 0..n_ctx {
                        let w = self.att_scores[ci] * inv_sum;
                        self.kv.axpy_v_head(il, ctx_start + ci, kv_h, head_dim, out_head, w);
                    }
                    for bi in 0..bs {
                        let w = self.att_scores[n_ctx + bi] * inv_sum;
                        let vh = &self.v_b[bi * kv_dim + kv_h * head_dim..bi * kv_dim + (kv_h + 1) * head_dim];
                        for d in 0..head_dim {
                            out_head[d] += w * vh[d];
                        }
                    }
                }
            }

            // Attention output projection + residual
            matmat(
                layer.wo.ggml_type,
                slice_matrix(&self.gguf, layer.wo),
                layer.wo.nrows,
                layer.wo.ncols,
                bs,
                &self.att_b[..bs * q_dim],
                &mut self.xb_b[..bs * n_embd],
            );
            for i in 0..bs * n_embd {
                self.x_b[i] += self.xb_b[i];
            }

            // FFN (SwiGLU) + residual
            for t in 0..bs {
                rms_norm(
                    &mut self.xb_b[t * n_embd..(t + 1) * n_embd],
                    &self.x_b[t * n_embd..(t + 1) * n_embd],
                    &layer.ffn_norm,
                    cfg.rms_norm_eps,
                );
            }
            matmat(
                layer.w_gate.ggml_type,
                slice_matrix(&self.gguf, layer.w_gate),
                layer.w_gate.nrows,
                layer.w_gate.ncols,
                bs,
                &self.xb_b[..bs * n_embd],
                &mut self.hb_b[..bs * cfg.n_ff],
            );
            matmat(
                layer.w_up.ggml_type,
                slice_matrix(&self.gguf, layer.w_up),
                layer.w_up.nrows,
                layer.w_up.ncols,
                bs,
                &self.xb_b[..bs * n_embd],
                &mut self.hb2_b[..bs * cfg.n_ff],
            );
            apply_gated_act(
                &mut self.hb_b[..bs * cfg.n_ff],
                &self.hb2_b[..bs * cfg.n_ff],
                FfnActivation::SiLU,
            );
            matmat(
                layer.w_down.ggml_type,
                slice_matrix(&self.gguf, layer.w_down),
                layer.w_down.nrows,
                layer.w_down.ncols,
                bs,
                &self.hb_b[..bs * cfg.n_ff],
                &mut self.xb_b[..bs * n_embd],
            );
            for i in 0..bs * n_embd {
                self.x_b[i] += self.xb_b[i];
            }
        }

        // 3. Final output_norm on draft slots `1..bs` (`n_drafts` vectors)
        for i in 0..n_drafts {
            rms_norm(
                &mut self.xb_b[i * n_embd..(i + 1) * n_embd],
                &self.x_b[(i + 1) * n_embd..(i + 2) * n_embd],
                &self.output_norm,
                cfg.rms_norm_eps,
            );
        }

        // 4. Shared target `output.weight` batched `matmat` over the `n_drafts` draft hidden states!
        let out_w = target_model.output_weight();
        let vocab_pad = out_w.nrows;
        let need_pad = n_drafts * vocab_pad;
        if self.base_logits_pad.len() < need_pad {
            self.base_logits_pad.resize(need_pad, 0.0);
        }
        matmat(
            out_w.ggml_type,
            slice_matrix(target_gguf, out_w),
            out_w.nrows,
            out_w.ncols,
            n_drafts,
            &self.xb_b[..n_drafts * n_embd],
            &mut self.base_logits_pad[..need_pad],
        );

        // 5. Sequential RNN Markov head (`dspark.cpp` lines 383-465):
        //    `joint_in = [state(R), w1[prev](R), hidden[i](n_embd), f_rnn(n_embd)]` -> `[3R]`
        let rank = cfg.markov_rank;
        let n_vocab = cfg.vocab_size;
        let f_rnn_pos = anchor_pos.saturating_sub(1);
        self.markov_state.fill(0.0);
        let w1_row_bytes =
            (self.markov_w1.ncols / self.markov_w1.ggml_type.block_size()) * self.markov_w1.ggml_type.type_size();
        let w1_all = slice_matrix(&self.gguf, self.markov_w1);
        let jp_all = slice_matrix(&self.gguf, self.joint_proj);
        let w2_all = slice_matrix(&self.gguf, self.markov_w2);

        let mut prev = anchor_tok;
        let mut drafted = Vec::with_capacity(n_drafts);
        for i in 0..n_drafts {
            let pid = (prev as usize).min(n_vocab.saturating_sub(1));
            dequantize_row(
                self.markov_w1.ggml_type,
                &w1_all[pid * w1_row_bytes..(pid + 1) * w1_row_bytes],
                &mut self.markov_w1_prev,
            );
            self.markov_joint_in[0..rank].copy_from_slice(&self.markov_state);
            self.markov_joint_in[rank..2 * rank].copy_from_slice(&self.markov_w1_prev);
            self.markov_joint_in[2 * rank..2 * rank + n_embd]
                .copy_from_slice(&self.xb_b[i * n_embd..(i + 1) * n_embd]);
            self.markov_joint_in[2 * rank + n_embd..2 * rank + 2 * n_embd]
                .copy_from_slice(&self.f_rnn_cache[f_rnn_pos * n_embd..(f_rnn_pos + 1) * n_embd]);

            matvec(
                self.joint_proj.ggml_type,
                jp_all,
                self.joint_proj.nrows,
                self.joint_proj.ncols,
                &self.markov_joint_in,
                &mut self.markov_joint_out,
                &mut self.act_cache,
            );
            for k in 0..3 * rank {
                self.markov_joint_out[k] += self.joint_proj_b[k];
            }
            for k in 0..rank {
                let g = 1.0 / (1.0 + (-self.markov_joint_out[k]).exp());
                let c = self.markov_joint_out[rank + k].tanh();
                self.markov_state[k] = c + g * (self.markov_state[k] - c);
                self.markov_vec[k] = self.markov_joint_out[2 * rank + k].tanh();
            }

            matvec(
                self.markov_w2.ggml_type,
                w2_all,
                self.markov_w2.nrows,
                self.markov_w2.ncols,
                &self.markov_vec,
                &mut self.markov_bias,
                &mut self.act_cache,
            );

            // Greedy argmax over `base_logits[i][v] + markov_bias[v] + markov_w2_b[v]`
            // (strictly monotonic under softcap tanh, so zero tanh calls needed for argmax!)
            let base_i = &self.base_logits_pad[i * vocab_pad..i * vocab_pad + n_vocab];
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for v in 0..n_vocab {
                let s = base_i[v] + self.markov_bias[v] + self.markov_w2_b[v];
                if s > best_val {
                    best_val = s;
                    best_id = v;
                }
            }
            let tok = best_id as u32;
            drafted.push(tok);
            prev = tok;
        }

        drafted
    }
}
