pub mod bench;
pub mod device;
pub mod dflash;
pub mod dspark;
pub mod error;
pub mod gguf;
pub mod hub;
pub mod inkling2;
pub mod iq_grids;
pub mod lfm3;
pub mod minicpm5;
pub mod mmap;
pub mod model;
pub mod pool;
pub mod quant;
pub mod repack;
pub mod sampler;
pub mod simd;
pub mod tokenizer;
pub mod vulkan;

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::Serialize;

pub use device::{DeviceProfile, DeviceTier};
pub use error::{PocketError, Result};
pub use gguf::{GgmlType, GgufFile, GgufSummary};
pub use model::{ModelConfig, TransformerModel};
pub use sampler::SamplingParams;
pub use tokenizer::{ChatMessage, ChatTemplate, DecodeStream, Tokenizer, TokenizerKind};

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub context_length: Option<usize>,
    pub threads: Option<usize>,
    pub prefetch_mmap: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            context_length: None,
            threads: None,
            prefetch_mmap: true,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub total_ms: f64,
    pub stopped_by_eos: bool,
    pub stopped_by_cancel: bool,
    pub speculative_mode: Option<String>,
    pub speculative_acceptance_pct: Option<f64>,
    pub avg_tok_per_step: Option<f64>,
    pub kv_cache_bytes: usize,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    PrefillProgress {
        processed: usize,
        total: usize,
    },
    PrefillDone {
        prompt_tokens: usize,
        cached_tokens: usize,
        ttft_ms: f64,
        prefill_tps: f64,
    },
    Token {
        token_id: u32,
        text: String,
        decode_tps: f64,
        kv_used: usize,
        kv_max: usize,
    },
    Finished(GenerationStats),
}

fn configure_thread_pool(requested: usize) -> usize {
    pool::configure(requested)
}

/// Adaptive speculative draft-length controller used in Auto mode (`speculative_block_override == None`).
/// Scales `k_draft` up during high-acceptance structured spans (code, JSON, tables), scales down on
/// unconstrained prose, and briefly bypasses drafting when acceptance collapses (probing periodically
/// so it re-engages immediately when predictable spans return).
#[derive(Debug, Clone)]
pub struct AdaptiveSpecController {
    k_draft: usize,
    min_k: usize,
    max_k: usize,
    ema_acc: f64,
    high_streak: usize,
    zero_streak: usize,
    bypass_remaining: usize,
    probe_interval: usize,
    pub total_bypassed_steps: usize,
}

impl AdaptiveSpecController {
    pub fn new(initial_k: usize, min_k: usize, max_k: usize, probe_interval: usize) -> Self {
        let min_k = min_k.max(1);
        let max_k = max_k.max(min_k);
        Self {
            k_draft: initial_k.clamp(min_k, max_k),
            min_k,
            max_k,
            ema_acc: 0.55,
            high_streak: 0,
            zero_streak: 0,
            bypass_remaining: 0,
            probe_interval: probe_interval.max(2),
            total_bypassed_steps: 0,
        }
    }

    #[inline]
    pub fn current_k(&self) -> usize {
        self.k_draft
    }

    #[inline]
    pub fn ema_acceptance(&self) -> f64 {
        self.ema_acc
    }

    /// Number of draft tokens to request on this step (`0` = bypass drafter, pure 1-token target step).
    pub fn next_draft_len(&mut self, max_allowed: usize) -> usize {
        if max_allowed == 0 {
            return 0;
        }
        if self.bypass_remaining > 0 {
            self.bypass_remaining -= 1;
            self.total_bypassed_steps += 1;
            return 0;
        }
        self.k_draft.min(max_allowed)
    }

    /// Record outcome of a speculative step (`drafted` tokens proposed, `accepted` matched target).
    pub fn observe(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let rate = (accepted as f64 / drafted as f64).clamp(0.0, 1.0);
        self.ema_acc = 0.75 * self.ema_acc + 0.25 * rate;
        if accepted == 0 {
            self.zero_streak += 1;
            self.high_streak = 0;
        } else {
            self.zero_streak = 0;
            if rate >= 0.75 {
                self.high_streak += 1;
            } else {
                self.high_streak = 0;
            }
        }

        if self.ema_acc >= 0.70 && self.high_streak >= 2 && self.k_draft < self.max_k {
            self.k_draft += 1;
            self.high_streak = 0;
        } else if self.zero_streak >= 3 || (self.ema_acc < 0.28 && accepted == 0) {
            self.k_draft = self.min_k;
            self.bypass_remaining = self.probe_interval;
            self.zero_streak = 0;
            self.high_streak = 0;
        } else if self.ema_acc < 0.44 && self.k_draft > self.min_k {
            self.k_draft -= 1;
        } else if drafted == 1 && accepted == 1 && self.ema_acc >= 0.48 && self.k_draft < self.max_k {
            self.k_draft += 1;
        }
    }
}

/// Cached exact engine prefix state (target KV + recurrent conv history + optional drafter KV).
#[derive(Clone)]
struct EnginePrefixSnapshot {
    tokens: Vec<u32>,
    pinned_system: bool,
    kv: model::KvPrefixSnapshot,
    inkling2_conv: Option<Vec<f32>>,
    lfm3_conv: Option<Vec<f32>>,
    dspark_snap: Option<dspark::DSparkPrefixSnapshot>,
    dflash_snap: Option<model::KvPrefixSnapshot>,
}

impl EnginePrefixSnapshot {
    fn byte_size(&self) -> usize {
        self.tokens.len() * std::mem::size_of::<u32>()
            + self.kv.byte_size()
            + self.inkling2_conv.as_ref().map_or(0, |v| v.len() * std::mem::size_of::<f32>())
            + self.lfm3_conv.as_ref().map_or(0, |v| v.len() * std::mem::size_of::<f32>())
            + self.dspark_snap.as_ref().map_or(0, |s| s.byte_size())
            + self.dflash_snap.as_ref().map_or(0, |s| s.byte_size())
    }
}

const MAX_PREFIX_CACHE_ENTRIES: usize = 4;
const MAX_PREFIX_CACHE_BYTES: usize = 24 * 1024 * 1024;

/// Complete self-contained pure-Rust inference engine backed by zero-copy mmap GGUF weights.
pub struct PocketEngine {
    gguf: GgufFile,
    tokenizer: Tokenizer,
    model_cfg: ModelConfig,
    model: Option<TransformerModel>,
    inkling2: Option<(Box<inkling2::Inkling2Model>, Box<inkling2::Inkling2State>)>,
    minicpm5: Option<(Box<minicpm5::MiniCpm5Model>, Box<minicpm5::MiniCpm5State>)>,
    lfm3: Option<(Box<lfm3::Lfm3Model>, Box<lfm3::Lfm3State>)>,
    kv: model::KvCache,
    scratch: model::Scratchpad,
    sampler: sampler::Sampler,
    dflash: Option<dflash::DFlashDrafter>,
    dspark: Option<dspark::DSparkDrafter>,
    drafter_name: Option<String>,
    /// Runtime speculative block size override:
    /// - `None`: auto adaptive (DSpark/DFlash-2 adaptive controller, or env var)
    /// - `Some(0)`: speculative decoding disabled at runtime
    /// - `Some(b)`: force fixed speculative block size `b`
    speculative_block_override: Option<usize>,
    /// Tokens currently stored in the KV-cache for O(1) multi-turn prefix reuse!
    kv_tokens: Vec<u32>,
    /// Reusable system-prompt & recent-turn KV snapshots (preserved across `reset_kv()`!).
    prefix_snapshots: Vec<EnginePrefixSnapshot>,
    /// Optional directory for persistent disk-backed system-prompt KV snapshots (`*.hakokv`).
    kv_cache_dir: Option<std::path::PathBuf>,
    model_file_name: String,
    threads: usize,
    total_load_duration: Duration,
}

fn auto_discover_dflash(model_path: &Path, model_cfg: &ModelConfig) -> Option<std::path::PathBuf> {
    if let Ok(val) = std::env::var("POCKET_DFLASH") {
        let trimmed = val.trim();
        if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("off") || trimmed.eq_ignore_ascii_case("none") {
            return None;
        }
        let p = std::path::PathBuf::from(trimmed);
        if p.is_file() {
            return Some(p);
        }
        return None;
    }
    // Auto-discover matching sibling DFlash2 drafter next to supported targets (zero config in Hako APK!)
    let dir = model_path.parent()?;
    let entries = std::fs::read_dir(dir).ok()?;
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
            let low = name.to_ascii_lowercase();
            if !low.ends_with(".gguf") {
                continue;
            }
            // Auto-discover sibling DFlash-2 only for Muse Glimmer (where 30B MoE verify amortizes
            // the drafter). For LFM3-1.7B, empirical Tensor G5 benchmarking showed DFlash-2 is net
            // slower than base decode due to the 215 MB Q6_K lm_head, so LFM3-DFlash2 remains
            // opt-in via `POCKET_DFLASH=/path/to/LFM3-1.7B-DFlash2-Q4_0.gguf`.
            let matched = model_cfg.arch_name == "muse-glimmer"
                && low.starts_with("dflash")
                && !low.contains("lfm3");
            if matched {
                cands.push(p);
            }
        }
    }
    cands.sort();
    cands.into_iter().next()
}

fn auto_discover_dspark(model_path: &Path) -> Option<std::path::PathBuf> {
    if let Ok(val) = std::env::var("POCKET_DSPARK") {
        let trimmed = val.trim();
        if trimmed.is_empty()
            || trimmed == "0"
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed.eq_ignore_ascii_case("none")
        {
            return None;
        }
        let p = std::path::PathBuf::from(trimmed);
        return if p.is_file() { Some(p) } else { None };
    }
    let dir = model_path.parent()?;
    let entries = std::fs::read_dir(dir).ok()?;
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
            let low = name.to_ascii_lowercase();
            if low.starts_with("dspark") && low.ends_with(".gguf") && p.is_file() {
                cands.push(p);
            }
        }
    }
    cands.sort();
    // Prefer compact quantized drafter (IQ4_XS / Q4_0 / Q4_K) if multiple exist
    if let Some(p) = cands.iter().find(|p| {
        let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        n.contains("iq4") || n.contains("q4_")
    }) {
        return Some(p.clone());
    }
    cands.into_iter().next()
}

impl PocketEngine {
    /// Load a GGUF model via zero-copy `mmap`, build its tokenizer, and allocate F16 KV-cache.
    pub fn load<P: AsRef<Path>>(path: P, config: EngineConfig) -> Result<Self> {
        let t0 = Instant::now();
        let path_ref = path.as_ref();
        let default_threads = DeviceProfile::detect().recommended_threads;
        let threads = configure_thread_pool(config.threads.unwrap_or(default_threads));

        let gguf = GgufFile::open(path_ref)?;
        // Never whole-file prefetch >4 GiB models (e.g. Inkling-2's 926 MB cold BF16 token_embd)
        // so mobile RAM stays below MemAvailable with zero kswapd page reclaim!
        if config.prefetch_mmap && gguf.file_size() <= 4 * 1024 * 1024 * 1024 {
            gguf.advise_willneed();
        }
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let arch_str = gguf
            .meta_str("general.architecture")
            .ok_or_else(|| PocketError::MissingMetadata("general.architecture".into()))?;
        let (model_cfg, model, inkling2, minicpm5, lfm3, kv, scratch, dflash, dspark, drafter_name) =
            if arch_str == "inkling2" || arch_str == "inkling2_loop" {
                let mut mcfg = ModelConfig::from_gguf(&gguf, config.context_length)?;
                let imodel = inkling2::Inkling2Model::from_gguf(&gguf, config.context_length)?;
                mcfg.vocab_size = imodel.config.vocab_unpadded;
                mcfg.n_layer = imodel.config.n_slots;
                mcfg.max_ctx = imodel.config.max_ctx;
                let kv = model::KvCache::new_checked(
                    imodel.config.n_slots,
                    imodel.config.max_ctx,
                    imodel.config.kv_dim(),
                    imodel.config.head_dim,
                );
                let istate = inkling2::Inkling2State::new(&imodel.config);
                let scratch = model::Scratchpad::new(&mcfg);
                let mut dname = None;
                let dspark = auto_discover_dspark(path_ref).and_then(|dp| {
                    match dspark::DSparkDrafter::load(&dp, imodel.config.max_ctx) {
                        Ok(d) if d.config.n_embd == imodel.config.n_embd => {
                            dname = dp.file_name().map(|s| s.to_string_lossy().into_owned());
                            if std::env::var_os("POCKET_PROFILE").is_some() {
                                eprintln!(
                                    "[DSpark] Attached {} ({}L, block={}, rank={}, taps={:?})",
                                    dp.display(),
                                    d.config.n_layer,
                                    d.config.block_size,
                                    d.config.markov_rank,
                                    d.config.target_layers
                                );
                            }
                            Some(d)
                        }
                        Ok(_) => None,
                        Err(e) => {
                            eprintln!("[DSpark] Skipping {}: {e}", dp.display());
                            None
                        }
                    }
                });
                (
                    mcfg,
                    None,
                    Some((Box::new(imodel), Box::new(istate))),
                    None,
                    None,
                    kv,
                    scratch,
                    None,
                    dspark,
                    dname,
                )
            } else if arch_str == "minicpm5_moe" {
                let mut mcfg = ModelConfig::from_gguf(&gguf, config.context_length)?;
                let mcmodel = minicpm5::MiniCpm5Model::from_gguf(&gguf, config.context_length)?;
                mcfg.vocab_size = mcmodel.config.vocab_size;
                mcfg.n_layer = mcmodel.config.n_layer;
                mcfg.max_ctx = mcmodel.config.max_ctx;
                let kv = mcmodel.new_kv_cache();
                let mcstate = mcmodel.new_state();
                let scratch = model::Scratchpad::new(&mcfg);
                (
                    mcfg,
                    None,
                    None,
                    Some((Box::new(mcmodel), Box::new(mcstate))),
                    None,
                    kv,
                    scratch,
                    None,
                    None,
                    None,
                )
            } else if matches!(arch_str, "lfm3" | "lfm2" | "lfm2moe") {
                let mut mcfg = ModelConfig::from_gguf(&gguf, config.context_length)?;
                let lmodel = lfm3::Lfm3Model::from_gguf(&gguf, config.context_length)?;
                mcfg.vocab_size = lmodel.config.vocab_size;
                mcfg.n_layer = lmodel.kv_layer_count();
                mcfg.n_head_kv = lmodel.config.n_head_kv;
                mcfg.head_dim = lmodel.config.head_dim;
                mcfg.max_ctx = lmodel.config.max_ctx;
                let kv = model::KvCache::new_checked(
                    lmodel.kv_layer_count(),
                    lmodel.config.max_ctx,
                    lmodel.config.kv_dim(),
                    lmodel.config.head_dim,
                );
                let lstate = lfm3::Lfm3State::new(&lmodel.config);
                let scratch = model::Scratchpad::new(&mcfg);
                let mut dname = None;
                let dflash = auto_discover_dflash(path_ref, &mcfg).and_then(|dp| {
                    match dflash::DFlashDrafter::load(&dp, lmodel.config.max_ctx) {
                        Ok(d)
                            if d.config.n_embd == lmodel.config.n_embd
                                && d.config
                                    .target_layers
                                    .iter()
                                    .all(|&tl| tl <= lmodel.config.n_layer) =>
                        {
                            dname = dp.file_name().map(|s| s.to_string_lossy().into_owned());
                            if std::env::var_os("POCKET_PROFILE").is_some() {
                                eprintln!(
                                    "[DFlash2/LFM3] Attached {} ({}L, block={}, taps={:?})",
                                    dp.display(),
                                    d.config.n_layer,
                                    d.config.block_size,
                                    d.config.target_layers
                                );
                            }
                            Some(d)
                        }
                        Ok(_) => None,
                        Err(e) => {
                            eprintln!("[DFlash2/LFM3] Skipping {}: {e}", dp.display());
                            None
                        }
                    }
                });
                (
                    mcfg,
                    None,
                    None,
                    None,
                    Some((Box::new(lmodel), Box::new(lstate))),
                    kv,
                    scratch,
                    dflash,
                    None,
                    dname,
                )
            } else {
                let model = TransformerModel::from_gguf(&gguf, config.context_length)?;
                let mcfg = model.config.clone();
                let kv = model::KvCache::new_checked(
                    model.config.n_layer,
                    model.config.max_ctx,
                    model.config.kv_dim(),
                    model.config.head_dim,
                );
                let scratch = model::Scratchpad::new(&model.config);
                let mut dname = None;
                let dflash = auto_discover_dflash(path_ref, &model.config).and_then(|dp| {
                    match dflash::DFlashDrafter::load(&dp, model.config.max_ctx) {
                        Ok(d) if d.config.n_embd == model.config.n_embd => {
                            dname = dp.file_name().map(|s| s.to_string_lossy().into_owned());
                            if std::env::var_os("POCKET_PROFILE").is_some() {
                                eprintln!(
                                    "[DFlash2] Attached {} ({}L, block={}, taps={:?})",
                                    dp.display(),
                                    d.config.n_layer,
                                    d.config.block_size,
                                    d.config.target_layers
                                );
                            }
                            Some(d)
                        }
                        Ok(_) => None,
                        Err(e) => {
                            eprintln!("[DFlash2] Skipping {}: {e}", dp.display());
                            None
                        }
                    }
                });
                (mcfg, Some(model), None, None, None, kv, scratch, dflash, None, dname)
            };
        let sampler = sampler::Sampler::new(SamplingParams::default().seed);

        let model_file_name = path_ref
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model.gguf".to_owned());

        Ok(Self {
            gguf,
            tokenizer,
            model_cfg,
            model,
            inkling2,
            minicpm5,
            lfm3,
            kv,
            scratch,
            sampler,
            dflash,
            dspark,
            drafter_name,
            speculative_block_override: None,
            kv_tokens: Vec::new(),
            prefix_snapshots: Vec::new(),
            kv_cache_dir: None,
            model_file_name,
            threads,
            total_load_duration: t0.elapsed(),
        })
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some() || self.dspark.is_some()
    }

    pub fn has_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    pub fn attached_drafter_mode(&self) -> Option<&'static str> {
        if self.dspark.is_some() {
            Some("DSpark")
        } else if self.dflash.is_some() {
            Some("DFlash-2")
        } else {
            None
        }
    }

    pub fn speculative_mode(&self) -> Option<&'static str> {
        if self.speculative_block_override == Some(0) {
            return None;
        }
        self.attached_drafter_mode()
    }

    pub fn drafter_name(&self) -> Option<&str> {
        self.drafter_name.as_deref()
    }

    pub fn speculative_block_size(&self) -> usize {
        if let Some(b) = self.speculative_block_override {
            return b;
        }
        if let Some(ds) = &self.dspark {
            std::env::var("POCKET_DSPARK_BLOCK")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or_else(|| ds.config.block_size.min(3))
        } else if self.dflash.is_some() {
            std::env::var("POCKET_DFLASH_BLOCK")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(6)
        } else {
            0
        }
    }

    /// Runtime switch for speculative decoding:
    /// `None` = auto, `Some(0)` = off, `Some(b)` = block size `b` (clamped `2..=8`).
    pub fn set_speculative_block_size(&mut self, block_size: Option<usize>) {
        self.speculative_block_override = block_size.map(|b| if b == 0 { 0 } else { b.clamp(2, 8) });
    }

    /// Runtime switch for worker thread count (`0` = device recommended).
    pub fn set_threads(&mut self, threads: usize) -> usize {
        let target = if threads == 0 {
            DeviceProfile::detect().recommended_threads
        } else {
            threads.clamp(1, 32)
        };
        self.threads = configure_thread_pool(target);
        self.threads
    }

    /// Runtime switch for context window length (reallocates KV cache and resets history).
    pub fn set_context_length(&mut self, max_ctx: usize) {
        let clamped = max_ctx.clamp(128, 8192);
        if clamped == self.model_cfg.max_ctx {
            return;
        }
        self.model_cfg.max_ctx = clamped;
        if let Some((imodel, istate)) = &mut self.inkling2 {
            imodel.config.max_ctx = clamped;
            istate.resize_context(clamped);
            self.kv = model::KvCache::new_checked(
                imodel.config.n_slots,
                clamped,
                imodel.config.kv_dim(),
                imodel.config.head_dim,
            );
        } else if let Some((mcmodel, mcstate)) = &mut self.minicpm5 {
            mcmodel.resize_context(clamped);
            mcstate.resize_context(mcmodel.config.max_ctx);
            self.model_cfg.max_ctx = mcmodel.config.max_ctx;
            self.kv = mcmodel.new_kv_cache();
        } else if let Some((lmodel, lstate)) = &mut self.lfm3 {
            lmodel.resize_context(clamped);
            lstate.resize_context(lmodel.config.max_ctx);
            self.model_cfg.max_ctx = lmodel.config.max_ctx;
            self.kv = model::KvCache::new_checked(
                lmodel.kv_layer_count(),
                lmodel.config.max_ctx,
                lmodel.config.kv_dim(),
                lmodel.config.head_dim,
            );
        } else if let Some(model) = &mut self.model {
            model.resize_context(clamped);
            self.model_cfg.max_ctx = model.config.max_ctx;
            self.scratch.resize_context(model.config.max_ctx);
            self.kv = model::KvCache::new_checked(
                model.config.n_layer,
                model.config.max_ctx,
                model.config.kv_dim(),
                model.config.head_dim,
            );
        }
        if let Some(ds) = &mut self.dspark {
            ds.resize_context(self.model_cfg.max_ctx);
        }
        if let Some(df) = &mut self.dflash {
            df.resize_context(self.model_cfg.max_ctx);
        }
        self.kv_tokens.clear();
        self.prefix_snapshots.clear();
    }

    pub fn vulkan_active(&self) -> bool {
        self.model.as_ref().is_some_and(|m| m.vulkan_active())
    }

    pub fn summary(&self) -> GgufSummary {
        let mut s = self.gguf.summary();
        s.load_time_ms = self.total_load_duration.as_secs_f64() * 1000.0;
        s
    }

    pub fn model_config(&self) -> &ModelConfig {
        &self.model_cfg
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn vocab_size(&self) -> usize {
        self.model_cfg.vocab_size
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn kv_used(&self) -> usize {
        self.kv.len
    }

    pub fn kv_max(&self) -> usize {
        self.model_cfg.max_ctx
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.kv.byte_size()
    }

    pub fn kv_quant_mode(&self) -> &'static str {
        self.kv.quant_mode().name()
    }

    pub fn reset_kv(&mut self) {
        self.kv.clear();
        self.kv_tokens.clear();
        // Drop turn-level snapshots while preserving the pinned system-prompt KV prefix cache!
        self.prefix_snapshots.retain(|s| s.pinned_system);
        if let Some((_, istate)) = &mut self.inkling2 {
            istate.clear();
        }
        if let Some((_, mcstate)) = &mut self.minicpm5 {
            mcstate.clear();
        }
        if let Some((_, lstate)) = &mut self.lfm3 {
            lstate.clear();
        }
        if let Some(d) = &mut self.dflash {
            d.reset_kv();
        }
        if let Some(ds) = &mut self.dspark {
            ds.reset_kv();
        }
    }

    pub fn clear_prefix_cache(&mut self) {
        self.prefix_snapshots.clear();
        if let Some(p) = self.disk_kv_cache_path() {
            let _ = std::fs::remove_file(p);
        }
    }

    /// Enable persistent disk-backed system-prompt KV caching in `dir`, and immediately load
    /// any matching `HAKOKV01` snapshot for this model/context/quant configuration.
    /// Returns the number of cached prefix tokens restored (or `0` on cold miss).
    pub fn set_kv_cache_dir<P: AsRef<Path>>(&mut self, dir: P) -> usize {
        let dir_buf = dir.as_ref().to_path_buf();
        let _ = std::fs::create_dir_all(&dir_buf);
        self.kv_cache_dir = Some(dir_buf);
        self.load_pinned_snapshot_from_disk()
    }

    fn disk_kv_cache_path(&self) -> Option<std::path::PathBuf> {
        let dir = self.kv_cache_dir.as_ref()?;
        let safe_name: String = self
            .model_file_name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' { c } else { '_' })
            .collect();
        Some(dir.join(format!("{safe_name}.{}.hakokv", self.kv.quant_mode().name())))
    }

    fn drafter_fingerprint_bytes(&self) -> u64 {
        if let Some(ds) = &self.dspark {
            ds.file_size() as u64
        } else if let Some(df) = &self.dflash {
            df.file_size() as u64
        } else {
            0
        }
    }

    fn save_pinned_snapshot_to_disk(&self, snap: &EnginePrefixSnapshot) {
        let Some(path) = self.disk_kv_cache_path() else {
            return;
        };
        let tmp_path = path.with_extension("hakokv.tmp");
        let res = (|| -> std::io::Result<()> {
            use std::io::Write;
            let f = std::fs::File::create(&tmp_path)?;
            let mut w = std::io::BufWriter::new(f);
            w.write_all(b"HAKOKV01")?;
            w.write_all(&(self.gguf.file_size() as u64).to_le_bytes())?;
            w.write_all(&(self.kv.n_layers() as u32).to_le_bytes())?;
            w.write_all(&(self.model_cfg.kv_dim() as u32).to_le_bytes())?;
            w.write_all(&(self.model_cfg.max_ctx as u32).to_le_bytes())?;
            let flags: [u8; 4] = [
                if self.kv.quant_mode() == model::KvQuantMode::Q8_0 { 1 } else { 0 },
                if self.inkling2.is_some() { 1 } else if self.lfm3.is_some() { 2 } else { 0 },
                if snap.dspark_snap.is_some() { 1 } else { 0 },
                if snap.dflash_snap.is_some() { 1 } else { 0 },
            ];
            w.write_all(&flags)?;
            w.write_all(&self.drafter_fingerprint_bytes().to_le_bytes())?;
            w.write_all(&(snap.tokens.len() as u32).to_le_bytes())?;
            for &t in &snap.tokens {
                w.write_all(&t.to_le_bytes())?;
            }
            snap.kv.write_to(&mut w)?;
            if let Some(ref conv) = snap.inkling2_conv.as_ref().or(snap.lfm3_conv.as_ref()) {
                w.write_all(&(conv.len() as u64).to_le_bytes())?;
                for &v in *conv {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
            if let Some(ref ds) = snap.dspark_snap {
                ds.write_to(&mut w)?;
            }
            if let Some(ref df) = snap.dflash_snap {
                df.write_to(&mut w)?;
            }
            w.flush()?;
            Ok(())
        })();
        if res.is_ok() {
            let _ = std::fs::rename(&tmp_path, &path);
        } else {
            let _ = std::fs::remove_file(&tmp_path);
        }
    }

    fn load_pinned_snapshot_from_disk(&mut self) -> usize {
        let Some(path) = self.disk_kv_cache_path() else {
            return 0;
        };
        let Ok(f) = std::fs::File::open(&path) else {
            return 0;
        };
        let mut r = std::io::BufReader::new(f);
        let parsed = (|| -> std::io::Result<EnginePrefixSnapshot> {
            use std::io::Read;
            let mut magic = [0u8; 8];
            r.read_exact(&mut magic)?;
            if &magic != b"HAKOKV01" {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad magic"));
            }
            let mut u8b = [0u8; 8];
            let mut u4b = [0u8; 4];
            r.read_exact(&mut u8b)?;
            let file_size = u64::from_le_bytes(u8b);
            r.read_exact(&mut u4b)?;
            let n_layer = u32::from_le_bytes(u4b) as usize;
            r.read_exact(&mut u4b)?;
            let kv_dim = u32::from_le_bytes(u4b) as usize;
            r.read_exact(&mut u4b)?;
            let _saved_max_ctx = u32::from_le_bytes(u4b) as usize;
            let mut flags = [0u8; 4];
            r.read_exact(&mut flags)?;
            r.read_exact(&mut u8b)?;
            let drafter_size = u64::from_le_bytes(u8b);

            let expect_q8: u8 = if self.kv.quant_mode() == model::KvQuantMode::Q8_0 { 1 } else { 0 };
            let expect_rec: u8 = if self.inkling2.is_some() { 1 } else if self.lfm3.is_some() { 2 } else { 0 };
            if file_size != self.gguf.file_size() as u64
                || n_layer != self.kv.n_layers()
                || kv_dim != self.model_cfg.kv_dim()
                || flags[0] != expect_q8
                || flags[1] != expect_rec
                || drafter_size != self.drafter_fingerprint_bytes()
            {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "fingerprint mismatch"));
            }

            r.read_exact(&mut u4b)?;
            let n_toks = u32::from_le_bytes(u4b) as usize;
            if n_toks == 0 || n_toks >= self.model_cfg.max_ctx {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "prefix len out of bounds"));
            }
            let mut tokens = Vec::with_capacity(n_toks);
            for _ in 0..n_toks {
                r.read_exact(&mut u4b)?;
                tokens.push(u32::from_le_bytes(u4b));
            }
            let kv = model::KvPrefixSnapshot::read_from(&mut r)?;
            if kv.prefix_len != n_toks {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "kv prefix len mismatch"));
            }
            let rec_conv = if flags[1] == 1 || flags[1] == 2 {
                r.read_exact(&mut u8b)?;
                let clen = u64::from_le_bytes(u8b) as usize;
                if clen > 8 * 1024 * 1024 {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "conv len too large"));
                }
                let mut raw = vec![0u8; clen * 4];
                r.read_exact(&mut raw)?;
                let mut conv = Vec::with_capacity(clen);
                for ch in raw.chunks_exact(4) {
                    conv.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
                Some(conv)
            } else {
                None
            };
            let inkling2_conv = if flags[1] == 1 { rec_conv.clone() } else { None };
            let lfm3_conv = if flags[1] == 2 { rec_conv } else { None };
            let dspark_snap = if flags[2] == 1 {
                Some(dspark::DSparkPrefixSnapshot::read_from(&mut r)?)
            } else {
                None
            };
            let dflash_snap = if flags[3] == 1 {
                Some(model::KvPrefixSnapshot::read_from(&mut r)?)
            } else {
                None
            };
            Ok(EnginePrefixSnapshot {
                tokens,
                pinned_system: true,
                kv,
                inkling2_conv,
                lfm3_conv,
                dspark_snap,
                dflash_snap,
            })
        })();

        match parsed {
            Ok(entry) if entry.byte_size() <= MAX_PREFIX_CACHE_BYTES => {
                let n = entry.tokens.len();
                self.prefix_snapshots.retain(|s| !s.pinned_system);
                self.prefix_snapshots.push(entry);
                n
            }
            _ => 0,
        }
    }

    pub fn prefix_cache_entries(&self) -> usize {
        self.prefix_snapshots.len()
    }

    pub fn prefix_cache_bytes(&self) -> usize {
        self.prefix_snapshots.iter().map(|s| s.byte_size()).sum()
    }

    fn capture_prefix_snapshot(&mut self, prefix_len: usize, pinned_system: bool) {
        if prefix_len == 0 || prefix_len > self.kv_tokens.len() || prefix_len > self.kv.len {
            return;
        }
        let tokens = self.kv_tokens[..prefix_len].to_vec();
        if self.prefix_snapshots.iter().any(|s| s.tokens == tokens) {
            if pinned_system {
                for s in &mut self.prefix_snapshots {
                    if s.tokens == tokens {
                        s.pinned_system = true;
                    }
                }
            }
            return;
        }
        let Some(kv_snap) = self.kv.snapshot_prefix(prefix_len) else {
            return;
        };
        let inkling2_conv = self
            .inkling2
            .as_ref()
            .map(|(_, st)| st.snapshot_conv_hist());
        let lfm3_conv = self
            .lfm3
            .as_ref()
            .map(|(_, st)| st.snapshot_conv_hist());
        let dspark_snap = match &self.dspark {
            Some(ds) if ds.kv_len() >= prefix_len => ds.snapshot_prefix(prefix_len),
            _ => None,
        };
        let dflash_snap = match &self.dflash {
            Some(df) if df.kv_len() >= prefix_len => df.snapshot_prefix(prefix_len),
            _ => None,
        };
        let entry = EnginePrefixSnapshot {
            tokens,
            pinned_system,
            kv: kv_snap,
            inkling2_conv,
            lfm3_conv,
            dspark_snap,
            dflash_snap,
        };
        if entry.byte_size() > MAX_PREFIX_CACHE_BYTES {
            return;
        }
        if pinned_system {
            self.save_pinned_snapshot_to_disk(&entry);
            self.prefix_snapshots.retain(|s| !s.pinned_system);
        }
        self.prefix_snapshots.push(entry);
        // Evict oldest unpinned entries first to stay strictly within entry & byte budgets.
        while self.prefix_snapshots.len() > MAX_PREFIX_CACHE_ENTRIES
            || self.prefix_cache_bytes() > MAX_PREFIX_CACHE_BYTES
        {
            if let Some(pos) = self.prefix_snapshots.iter().position(|s| !s.pinned_system) {
                self.prefix_snapshots.remove(pos);
            } else if self.prefix_snapshots.len() > 1 {
                self.prefix_snapshots.remove(0);
            } else {
                break;
            }
        }
    }

    fn restore_best_prefix_snapshot(
        &mut self,
        prompt_tokens: &[u32],
        min_len: usize,
        need_dspark: bool,
        need_dflash: bool,
    ) -> usize {
        let max_usable = prompt_tokens.len().saturating_sub(1);
        let mut best_idx: Option<usize> = None;
        let mut best_len = min_len;
        for (i, snap) in self.prefix_snapshots.iter().enumerate() {
            let sl = snap.tokens.len();
            if sl <= best_len || sl > max_usable {
                continue;
            }
            if need_dspark && snap.dspark_snap.is_none() {
                continue;
            }
            if need_dflash && snap.dflash_snap.is_none() {
                continue;
            }
            if prompt_tokens[..sl] == snap.tokens[..] {
                best_len = sl;
                best_idx = Some(i);
            }
        }
        let Some(idx) = best_idx else {
            return 0;
        };
        let snap = self.prefix_snapshots[idx].clone();
        if !self.kv.restore_prefix(&snap.kv) {
            return 0;
        }
        if let Some((_, istate)) = &mut self.inkling2 {
            let Some(ref conv) = snap.inkling2_conv else {
                self.kv.clear();
                return 0;
            };
            if !istate.restore_conv_hist(conv) {
                self.kv.clear();
                return 0;
            }
        }
        if let Some((_, lstate)) = &mut self.lfm3 {
            let Some(ref conv) = snap.lfm3_conv else {
                self.kv.clear();
                return 0;
            };
            if !lstate.restore_conv_hist(conv) {
                self.kv.clear();
                return 0;
            }
        }
        if let Some(ds) = &mut self.dspark {
            if let Some(ref ds_snap) = snap.dspark_snap {
                if !ds.restore_prefix(ds_snap) {
                    if need_dspark {
                        self.reset_kv();
                        return 0;
                    }
                    ds.reset_kv();
                }
            } else {
                ds.reset_kv();
            }
        }
        if let Some(df) = &mut self.dflash {
            if let Some(ref df_snap) = snap.dflash_snap {
                if !df.restore_prefix(df_snap) {
                    if need_dflash {
                        self.reset_kv();
                        return 0;
                    }
                    df.reset_kv();
                }
            } else {
                df.reset_kv();
            }
        }
        self.kv_tokens.clear();
        self.kv_tokens.extend_from_slice(&snap.tokens);
        snap.tokens.len()
    }

    pub fn eval_token(&mut self, token_id: u32, pos: usize, compute_logits: bool) -> Result<()> {
        if let Some((imodel, istate)) = &mut self.inkling2 {
            let logits = if compute_logits {
                Some(self.scratch.logits.as_mut_slice())
            } else {
                None
            };
            return imodel.forward_token(&self.gguf, token_id, pos, &mut self.kv, istate, logits);
        }
        if let Some((mcmodel, mcstate)) = &mut self.minicpm5 {
            let logits = if compute_logits {
                Some(self.scratch.logits.as_mut_slice())
            } else {
                None
            };
            return mcmodel.forward_token(&self.gguf, token_id, pos, &mut self.kv, mcstate, logits);
        }
        if let Some((lmodel, lstate)) = &mut self.lfm3 {
            let logits = if compute_logits {
                Some(self.scratch.logits.as_mut_slice())
            } else {
                None
            };
            return lmodel.forward_token(&self.gguf, token_id, pos, &mut self.kv, lstate, logits);
        }
        self.model.as_ref().unwrap().forward_token(
            &self.gguf,
            token_id,
            pos,
            &mut self.kv,
            &mut self.scratch,
            compute_logits,
        )
    }

    pub fn eval_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_last_logits: bool,
    ) -> Result<()> {
        if let Some((imodel, istate)) = &mut self.inkling2 {
            for (i, &tok) in tokens.iter().enumerate() {
                let is_last = compute_last_logits && i + 1 == tokens.len();
                let logits = if is_last {
                    Some(self.scratch.logits.as_mut_slice())
                } else {
                    None
                };
                imodel.forward_token(&self.gguf, tok, start_pos + i, &mut self.kv, istate, logits)?;
            }
            return Ok(());
        }
        if let Some((mcmodel, mcstate)) = &mut self.minicpm5 {
            let logits = if compute_last_logits {
                Some(self.scratch.logits.as_mut_slice())
            } else {
                None
            };
            return mcmodel.forward_batch(&self.gguf, tokens, start_pos, &mut self.kv, mcstate, logits);
        }
        if let Some((lmodel, lstate)) = &mut self.lfm3 {
            let logits = if compute_last_logits {
                Some(self.scratch.logits.as_mut_slice())
            } else {
                None
            };
            return lmodel.forward_batch(&self.gguf, tokens, start_pos, &mut self.kv, lstate, logits);
        }
        self.model.as_ref().unwrap().forward_batch(
            &self.gguf,
            tokens,
            start_pos,
            &mut self.kv,
            &mut self.scratch,
            compute_last_logits,
        )
    }

    pub fn sample_current(&mut self, params: &SamplingParams) -> u32 {
        self.sampler
            .sample(&mut self.scratch.logits, &self.kv_tokens, params)
    }

    pub fn logits(&self) -> &[f32] {
        &self.scratch.logits
    }

    /// Generate a streaming chat response with automatic KV-cache + system-prompt prefix reuse.
    pub fn generate_chat<F>(
        &mut self,
        messages: &[ChatMessage],
        params: &SamplingParams,
        cancel: Option<&AtomicBool>,
        on_event: F,
    ) -> Result<(String, GenerationStats)>
    where
        F: FnMut(StreamEvent),
    {
        let prompt_str = self.tokenizer.format_chat(messages);
        let add_bos = self.tokenizer.add_bos
            && !prompt_str.starts_with("<|begin_of_text|>")
            && !prompt_str.starts_with("<|startoftext|>")
            && !prompt_str.starts_with("<s>");

        // Template-agnostic exact system-prompt token boundary detection for cross-chat KV reuse.
        let sys_checkpoint = if messages.first().is_some_and(|m| m.role == "system" && !m.content.is_empty()) {
            let sys = messages[0].clone();
            let pa = self.tokenizer.format_chat(&[
                sys.clone(),
                ChatMessage { role: "user".into(), content: "A".into() },
            ]);
            let pb = self.tokenizer.format_chat(&[
                sys,
                ChatMessage { role: "user".into(), content: "B".into() },
            ]);
            let ta = self.tokenizer.encode(&pa, add_bos);
            let tb = self.tokenizer.encode(&pb, add_bos);
            let mut lcp = 0usize;
            while lcp < ta.len() && lcp < tb.len() && ta[lcp] == tb[lcp] {
                lcp += 1;
            }
            if lcp >= 4 { Some(lcp) } else { None }
        } else {
            None
        };

        self.generate_prompt_internal(&prompt_str, add_bos, sys_checkpoint, params, cancel, on_event)
    }

    /// Generate streaming tokens from a raw prompt string, reusing any matching KV prefix.
    pub fn generate_prompt<F>(
        &mut self,
        prompt: &str,
        add_bos: bool,
        params: &SamplingParams,
        cancel: Option<&AtomicBool>,
        on_event: F,
    ) -> Result<(String, GenerationStats)>
    where
        F: FnMut(StreamEvent),
    {
        self.generate_prompt_internal(prompt, add_bos, None, params, cancel, on_event)
    }

    fn generate_prompt_internal<F>(
        &mut self,
        prompt: &str,
        add_bos: bool,
        sys_checkpoint: Option<usize>,
        params: &SamplingParams,
        cancel: Option<&AtomicBool>,
        mut on_event: F,
    ) -> Result<(String, GenerationStats)>
    where
        F: FnMut(StreamEvent),
    {
        let mut prompt_tokens = self.tokenizer.encode(prompt, add_bos);
        if prompt_tokens.is_empty() {
            if let Some(bos) = self.tokenizer.bos_id {
                prompt_tokens.push(bos);
            } else {
                prompt_tokens.push(0);
            }
        }

        // Keep at least 16 tokens headroom for generation if prompt nears max_ctx.
        let max_ctx = self.model_cfg.max_ctx;
        if prompt_tokens.len() >= max_ctx.saturating_sub(4) {
            let keep = max_ctx.saturating_sub(16).max(1);
            let drop_n = prompt_tokens.len() - keep;
            prompt_tokens.drain(..drop_n);
            self.reset_kv();
        }

        let spec_disabled = self.speculative_block_override == Some(0);
        let use_dflash = !spec_disabled && self.dflash.is_some();
        let use_dspark = !spec_disabled && self.dspark.is_some() && self.inkling2.is_some();

        // Longest common KV prefix reuse (leave at least 1 token to re-evaluate for logits)
        let mut common = 0usize;
        let max_common = self.kv_tokens.len().min(prompt_tokens.len().saturating_sub(1));
        while common < max_common && self.kv_tokens[common] == prompt_tokens[common] {
            common += 1;
        }
        // Recurrent short-conv models (Inkling2, LFM3) cannot truncate active conv state arbitrarily,
        // so active truncation resets to 0 before checking exact saved prefix snapshots.
        if (self.inkling2.is_some() || self.lfm3.is_some()) && common < self.kv_tokens.len() {
            common = 0;
            if let Some((_, istate)) = &mut self.inkling2 {
                istate.clear();
            }
            if let Some((_, lstate)) = &mut self.lfm3 {
                lstate.clear();
            }
        }
        // Check saved prefix snapshots (system prompt / recent turns) for a strictly longer exact match!
        let restored = self.restore_best_prefix_snapshot(&prompt_tokens, common, use_dspark, use_dflash);
        if restored > common {
            common = restored;
        } else {
            self.kv_tokens.truncate(common);
            self.kv.len = common;
        }
        let turn_spec_mode: Option<String> = if use_dspark {
            Some("DSpark".to_owned())
        } else if use_dflash {
            Some("DFlash-2".to_owned())
        } else {
            None
        };
        let (spec_steps_0, spec_drafted_0, spec_accepted_0) = if let Some(ds) = &self.dspark {
            (ds.total_steps, ds.total_drafted, ds.total_accepted)
        } else if let Some(df) = &self.dflash {
            (df.total_steps, df.total_drafted, df.total_accepted)
        } else {
            (0, 0, 0)
        };
        if let Some(d) = &mut self.dflash {
            if d.kv_len() < common {
                // Re-sync draft KV from scratch if target KV was ahead of draft
                self.kv_tokens.clear();
                self.kv.len = 0;
                common = 0;
                if let Some((_, lstate)) = &mut self.lfm3 {
                    lstate.clear();
                }
                d.reset_kv();
            } else {
                d.truncate_kv(common);
            }
        }
        if let Some(ds) = &mut self.dspark {
            if ds.kv_len() < common {
                self.kv_tokens.clear();
                self.kv.len = 0;
                common = 0;
                if let Some((_, istate)) = &mut self.inkling2 {
                    istate.clear();
                }
                ds.reset_kv();
            } else {
                ds.truncate_kv(common);
            }
        }

        self.sampler.reseed(params.seed);

        let total_start = Instant::now();
        let prefill_start = Instant::now();
        let to_eval = &prompt_tokens[common..];

        // Process prompt in 16-token chunks so cancel checks remain responsive while getting
        // full batched prefill speedups! When DFlash2 is active, tap & inject target features.
        let mut tap_buf = Vec::new();
        let tap_layers: Vec<usize> = self
            .dflash
            .as_ref()
            .map(|d| d.target_layers().to_vec())
            .or_else(|| self.dspark.as_ref().map(|ds| ds.target_layers().to_vec()))
            .unwrap_or_default();
        let mut p_off = 0usize;
        if !to_eval.is_empty() {
            on_event(StreamEvent::PrefillProgress {
                processed: 0,
                total: to_eval.len(),
            });
        }
        while p_off < to_eval.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                let stats = GenerationStats {
                    prompt_tokens: prompt_tokens.len(),
                    cached_prefix_tokens: common,
                    generated_tokens: 0,
                    ttft_ms: prefill_start.elapsed().as_secs_f64() * 1000.0,
                    prefill_tps: 0.0,
                    decode_tps: 0.0,
                    total_ms: total_start.elapsed().as_secs_f64() * 1000.0,
                    stopped_by_eos: false,
                    stopped_by_cancel: true,
                    speculative_mode: turn_spec_mode,
                    speculative_acceptance_pct: None,
                    avg_tok_per_step: None,
                    kv_cache_bytes: self.kv.byte_size(),
                };
                on_event(StreamEvent::Finished(stats.clone()));
                return Ok((String::new(), stats));
            }
            let chunk_cap = if self.inkling2.is_some() { 6 } else { 16 };
            let mut chunk_end = (p_off + chunk_cap).min(to_eval.len());
            // Split cleanly at exact system-prompt boundary so we snapshot exact KV + conv state!
            let abs_start = common + p_off;
            let hit_sys_boundary = if let Some(sc) = sys_checkpoint {
                if sc > abs_start && sc <= common + chunk_end && sc < prompt_tokens.len() {
                    chunk_end = sc - common;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            let is_last_chunk = chunk_end == to_eval.len();
            let chunk = &to_eval[p_off..chunk_end];
            let chunk_t0 = Instant::now();
            if let Some((imodel, istate)) = &mut self.inkling2 {
                let logits = if is_last_chunk {
                    Some(self.scratch.logits.as_mut_slice())
                } else {
                    None
                };
                if use_dspark {
                    imodel.forward_batch_with_taps(
                        &self.gguf,
                        chunk,
                        common + p_off,
                        &mut self.kv,
                        istate,
                        is_last_chunk,
                        false,
                        logits,
                        &tap_layers,
                        Some(&mut tap_buf),
                        false,
                    )?;
                    if let Some(ds) = &mut self.dspark {
                        ds.inject_target_features(&tap_buf, common + p_off, chunk.len());
                    }
                } else if chunk.len() > 1 {
                    imodel.forward_batch_with_taps(
                        &self.gguf,
                        chunk,
                        common + p_off,
                        &mut self.kv,
                        istate,
                        is_last_chunk,
                        false,
                        logits,
                        &[],
                        None,
                        false,
                    )?;
                } else {
                    imodel.forward_token(
                        &self.gguf,
                        chunk[0],
                        common + p_off,
                        &mut self.kv,
                        istate,
                        logits,
                    )?;
                }
            } else if let Some((mcmodel, mcstate)) = &mut self.minicpm5 {
                let logits = if is_last_chunk {
                    Some(self.scratch.logits.as_mut_slice())
                } else {
                    None
                };
                mcmodel.forward_batch(
                    &self.gguf,
                    chunk,
                    common + p_off,
                    &mut self.kv,
                    mcstate,
                    logits,
                )?;
            } else if let Some((lmodel, lstate)) = &mut self.lfm3 {
                let logits = if is_last_chunk {
                    Some(self.scratch.logits.as_mut_slice())
                } else {
                    None
                };
                if use_dflash {
                    lmodel.forward_batch_with_taps(
                        &self.gguf,
                        chunk,
                        common + p_off,
                        &mut self.kv,
                        lstate,
                        is_last_chunk,
                        false,
                        logits,
                        &tap_layers,
                        Some(&mut tap_buf),
                        false,
                    )?;
                    if let Some(d) = &mut self.dflash {
                        d.inject_features(&tap_buf, common + p_off, chunk.len());
                    }
                } else {
                    lmodel.forward_batch(
                        &self.gguf,
                        chunk,
                        common + p_off,
                        &mut self.kv,
                        lstate,
                        logits,
                    )?;
                }
            } else if use_dflash {
                self.model.as_ref().unwrap().forward_batch_with_taps(
                    &self.gguf,
                    chunk,
                    common + p_off,
                    &mut self.kv,
                    &mut self.scratch,
                    is_last_chunk,
                    false,
                    &tap_layers,
                    Some(&mut tap_buf),
                    None,
                )?;
                if let Some(d) = &mut self.dflash {
                    d.inject_features(&tap_buf, common + p_off, chunk.len());
                }
            } else {
                self.model.as_ref().unwrap().forward_batch(
                    &self.gguf,
                    chunk,
                    common + p_off,
                    &mut self.kv,
                    &mut self.scratch,
                    is_last_chunk,
                )?;
            }
            pool::notify_work_duration(chunk_t0.elapsed().as_nanos() as i64);
            self.kv_tokens.extend_from_slice(chunk);
            p_off = chunk_end;
            if hit_sys_boundary {
                self.capture_prefix_snapshot(common + p_off, true);
            }
            on_event(StreamEvent::PrefillProgress {
                processed: p_off,
                total: to_eval.len(),
            });
        }
        // Snapshot the just-prefilled prompt prefix (excluding the final token? No — exact prompt prefix
        // if > 1 token so instant Retry or branching on Inkling-2/standard models skips full prefill).
        if self.kv_tokens.len() >= 8 {
            let snap_len = if self.inkling2.is_none() && self.lfm3.is_none() {
                self.kv_tokens.len().saturating_sub(1)
            } else {
                self.kv_tokens.len()
            };
            self.capture_prefix_snapshot(snap_len, false);
        }

        let prefill_dur = prefill_start.elapsed();
        let ttft_ms = prefill_dur.as_secs_f64() * 1000.0;
        let prefill_tps = to_eval.len() as f64 / prefill_dur.as_secs_f64().max(1e-6);

        on_event(StreamEvent::PrefillDone {
            prompt_tokens: prompt_tokens.len(),
            cached_tokens: common,
            ttft_ms,
            prefill_tps,
        });

        let decode_start = Instant::now();
        let mut decoder = DecodeStream::new();
        let mut full_text = String::new();
        let mut generated = 0usize;
        let mut stopped_by_eos = false;
        let mut stopped_by_cancel = false;

        let max_gen = params
            .max_tokens
            .min(max_ctx.saturating_sub(self.kv_tokens.len()));

        let adaptive_enabled = self.speculative_block_override.is_none()
            && std::env::var("POCKET_ADAPTIVE_SPEC").ok().as_deref() != Some("0");

        if use_dflash && max_gen > 0 {
            let explicit_env = std::env::var_os("POCKET_DFLASH_BLOCK").is_some();
            let block_size = self.speculative_block_size().max(2);
            let max_draft_cap = self
                .dflash
                .as_ref()
                .map(|d| d.config.block_size.saturating_sub(1).clamp(2, 6))
                .unwrap_or(5);
            let mut adaptive = if adaptive_enabled && !explicit_env {
                Some(AdaptiveSpecController::new(
                    (block_size - 1).min(max_draft_cap),
                    1,
                    max_draft_cap,
                    6,
                ))
            } else {
                None
            };
            let p_min = std::env::var("POCKET_DFLASH_PMIN")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.0);
            let prof = std::env::var_os("POCKET_PROFILE").is_some();
            let mut draft_ns = 0u64;
            let mut verify_ns = 0u64;
            let mut inject_ns = 0u64;
            let mut all_logits = Vec::new();
            let vocab = self.model_cfg.vocab_size;
            let feat_dim = tap_layers.len() * self.model_cfg.n_embd;

            // Sample first token from prefill's final logits
            let mut anchor_tok = self
                .sampler
                .sample(&mut self.scratch.logits, &self.kv_tokens, params);
            if self.tokenizer.is_stop_token(anchor_tok) {
                stopped_by_eos = true;
            } else {
                let piece = decoder.push(&self.tokenizer, anchor_tok);
                full_text.push_str(&piece);
                generated += 1;
                let elapsed = decode_start.elapsed().as_secs_f64().max(1e-6);
                on_event(StreamEvent::Token {
                    token_id: anchor_tok,
                    text: piece,
                    decode_tps: generated as f64 / elapsed,
                    kv_used: self.kv_tokens.len() + 1,
                    kv_max: max_ctx,
                });

                while generated < max_gen {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        stopped_by_cancel = true;
                        break;
                    }
                    let anchor_pos = self.kv_tokens.len();
                    let remain_ctx = max_ctx.saturating_sub(anchor_pos);
                    let remain_gen = max_gen - generated;
                    if remain_ctx == 0 {
                        break;
                    }
                    let max_eff_block = max_draft_cap
                        .saturating_add(1)
                        .max(block_size)
                        .min(remain_ctx)
                        .min(remain_gen + 1);
                    let draft_target = if let Some(ref mut ctrl) = adaptive {
                        ctrl.next_draft_len(max_eff_block.saturating_sub(1))
                    } else {
                        block_size.min(remain_ctx).min(remain_gen + 1).saturating_sub(1)
                    };
                    let eff_block = 1 + draft_target;
                    let step_t0 = Instant::now();

                    // 1. Draft up to `eff_block - 1` tokens in ONE parallel DFlash-2 forward pass
                    let td0 = Instant::now();
                    let drafted = if eff_block >= 2 {
                        if let Some((lmodel, _)) = &self.lfm3 {
                            self.dflash.as_mut().unwrap().draft_block_lfm3(
                                &self.gguf,
                                lmodel,
                                anchor_tok,
                                anchor_pos,
                                eff_block,
                                p_min,
                            )
                        } else {
                            self.dflash.as_mut().unwrap().draft_block(
                                &self.gguf,
                                self.model.as_ref().unwrap(),
                                anchor_tok,
                                anchor_pos,
                                eff_block,
                                p_min,
                            )
                        }
                    } else {
                        Vec::new()
                    };
                    draft_ns += td0.elapsed().as_nanos() as u64;

                    // 2. Verify `[anchor_tok, drafted...]` in ONE batched target forward pass
                    let mut verify_toks = Vec::with_capacity(1 + drafted.len());
                    verify_toks.push(anchor_tok);
                    verify_toks.extend_from_slice(&drafted);

                    let tv0 = Instant::now();
                    if let Some((lmodel, lstate)) = &mut self.lfm3 {
                        let need_logits = verify_toks.len() * vocab;
                        if all_logits.len() < need_logits {
                            all_logits.resize(need_logits, 0.0);
                        }
                        lmodel.forward_batch_with_taps(
                            &self.gguf,
                            &verify_toks,
                            anchor_pos,
                            &mut self.kv,
                            lstate,
                            false,
                            true,
                            Some(&mut all_logits[..need_logits]),
                            &tap_layers,
                            Some(&mut tap_buf),
                            true,
                        )?;
                    } else {
                        self.model.as_ref().unwrap().forward_batch_with_taps(
                            &self.gguf,
                            &verify_toks,
                            anchor_pos,
                            &mut self.kv,
                            &mut self.scratch,
                            false,
                            true,
                            &tap_layers,
                            Some(&mut tap_buf),
                            Some(&mut all_logits),
                        )?;
                    }
                    verify_ns += tv0.elapsed().as_nanos() as u64;

                    if std::env::var_os("POCKET_DFLASH_DEBUG").is_some()
                        && self.dflash.as_ref().is_some_and(|d| d.total_steps < 5)
                    {
                        let d_str: Vec<String> = drafted.iter().map(|&id| format!("{id}({:?})", self.tokenizer.decode(&[id]))).collect();
                        let t_str: Vec<String> = (0..verify_toks.len()).map(|i| {
                            let row = &all_logits[i * vocab..(i + 1) * vocab];
                            let mut bi = 0usize;
                            let mut bv = f32::NEG_INFINITY;
                            for (k, &v) in row.iter().enumerate() { if v > bv { bv = v; bi = k; } }
                            format!("{bi}({:?})", self.tokenizer.decode(&[bi as u32]))
                        }).collect();
                        eprintln!("[DFlash2 dbg pos={anchor_pos}] anchor={anchor_tok}({:?})\n  drafted: {}\n  target:  {}",
                            self.tokenizer.decode(&[anchor_tok]), d_str.join(", "), t_str.join(", "));
                    }

                    // 3. Exact lossless verification & bonus token extraction
                    let mut accepted_in_kv = 0usize;
                    let mut next_anchor: Option<u32> = None;
                    let mut hit_stop = false;

                    for i in 0..verify_toks.len() {
                        accepted_in_kv = i + 1;
                        self.kv_tokens.push(verify_toks[i]);
                        let row_logits = &mut all_logits[i * vocab..(i + 1) * vocab];
                        let target_next = self.sampler.sample(row_logits, &self.kv_tokens, params);

                        if self.tokenizer.is_stop_token(target_next) {
                            stopped_by_eos = true;
                            hit_stop = true;
                            break;
                        }

                        let piece = decoder.push(&self.tokenizer, target_next);
                        full_text.push_str(&piece);
                        generated += 1;
                        let elapsed = decode_start.elapsed().as_secs_f64().max(1e-6);
                        on_event(StreamEvent::Token {
                            token_id: target_next,
                            text: piece,
                            decode_tps: generated as f64 / elapsed,
                            kv_used: self.kv_tokens.len() + 1,
                            kv_max: max_ctx,
                        });

                        if generated >= max_gen {
                            hit_stop = true;
                            break;
                        }

                        // If draft token `i + 1` matches `target_next`, keep accepting!
                        if i + 1 < verify_toks.len() && target_next == verify_toks[i + 1] {
                            continue;
                        } else {
                            // First mismatch (or end of block): `target_next` is our exact bonus token!
                            next_anchor = Some(target_next);
                            break;
                        }
                    }

                    // Truncate target KV (and rewind LFM3 short-conv state) to exact accepted prefix
                    // and inject accepted features to DFlash2
                    self.kv.len = anchor_pos + accepted_in_kv;
                    if let Some((_, lstate)) = &mut self.lfm3 {
                        lstate.restore_conv_step(accepted_in_kv);
                    }
                    let ti0 = Instant::now();
                    if let Some(d) = &mut self.dflash {
                        let step_drafted = verify_toks.len() - 1;
                        let step_accepted = accepted_in_kv - 1;
                        d.total_drafted += step_drafted;
                        d.total_accepted += step_accepted;
                        d.total_steps += 1;
                        if let Some(ref mut ctrl) = adaptive {
                            ctrl.observe(step_drafted, step_accepted);
                        }
                        if !hit_stop {
                            d.inject_features(
                                &tap_buf[..accepted_in_kv * feat_dim],
                                anchor_pos,
                                accepted_in_kv,
                            );
                        }
                    }
                    inject_ns += ti0.elapsed().as_nanos() as u64;
                    pool::notify_work_duration(step_t0.elapsed().as_nanos() as i64);

                    if hit_stop {
                        break;
                    }
                    if let Some(na) = next_anchor {
                        anchor_tok = na;
                    } else {
                        break;
                    }
                }
            }
            if prof {
                if let Some(d) = &self.dflash {
                    let avg_tok = if d.total_steps > 0 {
                        (d.total_accepted + d.total_steps) as f64 / d.total_steps as f64
                    } else {
                        0.0
                    };
                    eprintln!(
                        "[DFlash2] steps={} drafted={} accepted={} avg_tok_per_step={:.2} | draft={:.0}ms (conv={:.0} attn={:.0} ffn={:.0} lm={:.0} sel={:.0}) verify={:.0}ms inject={:.0}ms",
                        d.total_steps,
                        d.total_drafted,
                        d.total_accepted,
                        avg_tok,
                        draft_ns as f64 / 1e6,
                        d.prof_conv_ns as f64 / 1e6,
                        d.prof_attn_ns as f64 / 1e6,
                        d.prof_ffn_ns as f64 / 1e6,
                        d.prof_lm_ns as f64 / 1e6,
                        d.prof_sel_ns as f64 / 1e6,
                        verify_ns as f64 / 1e6,
                        inject_ns as f64 / 1e6,
                    );
                }
            }
        } else if use_dspark && max_gen > 0 {
            let explicit_env = std::env::var_os("POCKET_DSPARK_BLOCK").is_some();
            let block_size = self.speculative_block_size().max(2);
            let max_draft_cap = self
                .dspark
                .as_ref()
                .map(|d| d.config.block_size.saturating_sub(1).clamp(2, 3))
                .unwrap_or(3);
            let mut adaptive = if adaptive_enabled && !explicit_env {
                Some(AdaptiveSpecController::new(
                    (block_size - 1).min(max_draft_cap),
                    1,
                    max_draft_cap,
                    6,
                ))
            } else {
                None
            };
            let prof = std::env::var_os("POCKET_PROFILE").is_some();
            let mut draft_ns = 0u64;
            let mut verify_ns = 0u64;
            let mut inject_ns = 0u64;
            let vocab = self.model_cfg.vocab_size;
            let feat_dim = tap_layers.len() * self.model_cfg.n_embd;
            let mut all_logits = vec![0.0f32; (max_draft_cap + 1).max(block_size) * vocab];

            // Sample first token from prefill's final logits
            let mut anchor_tok = self
                .sampler
                .sample(&mut self.scratch.logits, &self.kv_tokens, params);
            if self.tokenizer.is_stop_token(anchor_tok) {
                stopped_by_eos = true;
            } else {
                let piece = decoder.push(&self.tokenizer, anchor_tok);
                full_text.push_str(&piece);
                generated += 1;
                let elapsed = decode_start.elapsed().as_secs_f64().max(1e-6);
                on_event(StreamEvent::Token {
                    token_id: anchor_tok,
                    text: piece,
                    decode_tps: generated as f64 / elapsed,
                    kv_used: self.kv_tokens.len() + 1,
                    kv_max: max_ctx,
                });

                while generated < max_gen {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        stopped_by_cancel = true;
                        break;
                    }
                    let anchor_pos = self.kv_tokens.len();
                    let remain_ctx = max_ctx.saturating_sub(anchor_pos);
                    let remain_gen = max_gen - generated;
                    if remain_ctx == 0 {
                        break;
                    }
                    let max_eff_block = (max_draft_cap + 1)
                        .max(block_size)
                        .min(remain_ctx)
                        .min(remain_gen + 1);
                    let draft_target = if let Some(ref mut ctrl) = adaptive {
                        ctrl.next_draft_len(max_eff_block.saturating_sub(1))
                    } else {
                        block_size.min(remain_ctx).min(remain_gen + 1).saturating_sub(1)
                    };
                    let eff_block = 1 + draft_target;
                    let step_t0 = Instant::now();

                    // 1. Draft `eff_block - 1` tokens in ONE parallel DSpark pass + RNN Markov head
                    let td0 = Instant::now();
                    let drafted = if eff_block >= 2 {
                        let (imodel, _) = self.inkling2.as_ref().unwrap();
                        self.dspark.as_mut().unwrap().draft_block(
                            &self.gguf,
                            imodel,
                            anchor_tok,
                            anchor_pos,
                            eff_block - 1,
                        )
                    } else {
                        Vec::new()
                    };
                    draft_ns += td0.elapsed().as_nanos() as u64;

                    // 2. Verify `[anchor_tok, drafted...]` in ONE batched Inkling-2 pass!
                    let mut verify_toks = Vec::with_capacity(1 + drafted.len());
                    verify_toks.push(anchor_tok);
                    verify_toks.extend_from_slice(&drafted);
                    let need_logits = verify_toks.len() * vocab;
                    if all_logits.len() < need_logits {
                        all_logits.resize(need_logits, 0.0);
                    }

                    let tv0 = Instant::now();
                    {
                        let (imodel, istate) = self.inkling2.as_mut().unwrap();
                        imodel.forward_batch_with_taps(
                            &self.gguf,
                            &verify_toks,
                            anchor_pos,
                            &mut self.kv,
                            istate,
                            false,
                            true,
                            Some(&mut all_logits[..need_logits]),
                            &tap_layers,
                            Some(&mut tap_buf),
                            true,
                        )?;
                    }
                    verify_ns += tv0.elapsed().as_nanos() as u64;

                    if std::env::var_os("POCKET_DSPARK_DEBUG").is_some()
                        && self.dspark.as_ref().is_some_and(|d| d.total_steps < 6)
                    {
                        let d_str: Vec<String> = drafted.iter().map(|&id| format!("{id}({:?})", self.tokenizer.decode(&[id]))).collect();
                        let t_str: Vec<String> = (0..verify_toks.len()).map(|i| {
                            let row = &all_logits[i * vocab..(i + 1) * vocab];
                            let mut bi = 0usize;
                            let mut bv = f32::NEG_INFINITY;
                            for (k, &v) in row.iter().enumerate() { if v > bv { bv = v; bi = k; } }
                            format!("{bi}({:?})", self.tokenizer.decode(&[bi as u32]))
                        }).collect();
                        eprintln!(
                            "[DSpark dbg pos={anchor_pos}] anchor={anchor_tok}({:?})\n  drafted: {}\n  target:  {}",
                            self.tokenizer.decode(&[anchor_tok]), d_str.join(", "), t_str.join(", ")
                        );
                    }

                    // 3. Exact lossless verification + bonus token extraction
                    let mut accepted_in_kv = 0usize;
                    let mut next_anchor: Option<u32> = None;
                    let mut hit_stop = false;

                    for i in 0..verify_toks.len() {
                        accepted_in_kv = i + 1;
                        self.kv_tokens.push(verify_toks[i]);
                        let row_logits = &mut all_logits[i * vocab..(i + 1) * vocab];
                        let target_next = self.sampler.sample(row_logits, &self.kv_tokens, params);

                        if self.tokenizer.is_stop_token(target_next) {
                            stopped_by_eos = true;
                            hit_stop = true;
                            break;
                        }

                        let piece = decoder.push(&self.tokenizer, target_next);
                        full_text.push_str(&piece);
                        generated += 1;
                        let elapsed = decode_start.elapsed().as_secs_f64().max(1e-6);
                        on_event(StreamEvent::Token {
                            token_id: target_next,
                            text: piece,
                            decode_tps: generated as f64 / elapsed,
                            kv_used: self.kv_tokens.len() + 1,
                            kv_max: max_ctx,
                        });

                        if generated >= max_gen {
                            hit_stop = true;
                            break;
                        }

                        if i + 1 < verify_toks.len() && target_next == verify_toks[i + 1] {
                            continue;
                        } else {
                            next_anchor = Some(target_next);
                            break;
                        }
                    }

                    // Exact rewind of BOTH target KV cache AND Inkling-2 recurrent short-conv states!
                    self.kv.len = anchor_pos + accepted_in_kv;
                    if let Some((_, istate)) = &mut self.inkling2 {
                        istate.restore_conv_step(accepted_in_kv);
                    }

                    let ti0 = Instant::now();
                    if let Some(ds) = &mut self.dspark {
                        let step_drafted = verify_toks.len() - 1;
                        let step_accepted = accepted_in_kv - 1;
                        ds.total_drafted += step_drafted;
                        ds.total_accepted += step_accepted;
                        ds.total_steps += 1;
                        if let Some(ref mut ctrl) = adaptive {
                            ctrl.observe(step_drafted, step_accepted);
                        }
                        if !hit_stop {
                            ds.inject_target_features(
                                &tap_buf[..accepted_in_kv * feat_dim],
                                anchor_pos,
                                accepted_in_kv,
                            );
                        }
                    }
                    inject_ns += ti0.elapsed().as_nanos() as u64;
                    pool::notify_work_duration(step_t0.elapsed().as_nanos() as i64);

                    if hit_stop {
                        break;
                    }
                    if let Some(na) = next_anchor {
                        anchor_tok = na;
                    } else {
                        break;
                    }
                }
            }
            if prof {
                if let Some(ds) = &self.dspark {
                    let avg_tok = if ds.total_steps > 0 {
                        (ds.total_accepted + ds.total_steps) as f64 / ds.total_steps as f64
                    } else {
                        0.0
                    };
                    let acc_pct = if ds.total_drafted > 0 {
                        100.0 * ds.total_accepted as f64 / ds.total_drafted as f64
                    } else {
                        0.0
                    };
                    eprintln!(
                        "[DSpark] steps={} drafted={} accepted={} ({:.1}%) avg_tok_per_step={:.2} | draft={:.0}ms verify={:.0}ms inject={:.0}ms",
                        ds.total_steps,
                        ds.total_drafted,
                        ds.total_accepted,
                        acc_pct,
                        avg_tok,
                        draft_ns as f64 / 1e6,
                        verify_ns as f64 / 1e6,
                        inject_ns as f64 / 1e6,
                    );
                }
            }
        } else {
            for _ in 0..max_gen {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    stopped_by_cancel = true;
                    break;
                }

                let next_id = self
                    .sampler
                    .sample(&mut self.scratch.logits, &self.kv_tokens, params);

                if self.tokenizer.is_stop_token(next_id) {
                    stopped_by_eos = true;
                    break;
                }

                let piece = decoder.push(&self.tokenizer, next_id);
                full_text.push_str(&piece);
                generated += 1;

                let elapsed = decode_start.elapsed().as_secs_f64().max(1e-6);
                let decode_tps = generated as f64 / elapsed;

                on_event(StreamEvent::Token {
                    token_id: next_id,
                    text: piece,
                    decode_tps,
                    kv_used: self.kv_tokens.len() + 1,
                    kv_max: max_ctx,
                });

                if generated >= max_gen {
                    self.kv_tokens.push(next_id);
                    break;
                }

                let pos = self.kv_tokens.len();
                if pos >= max_ctx {
                    break;
                }
                let step_t0 = Instant::now();
                if let Some((imodel, istate)) = &mut self.inkling2 {
                    imodel.forward_token(
                        &self.gguf,
                        next_id,
                        pos,
                        &mut self.kv,
                        istate,
                        Some(&mut self.scratch.logits),
                    )?;
                } else if let Some((mcmodel, mcstate)) = &mut self.minicpm5 {
                    mcmodel.forward_token(
                        &self.gguf,
                        next_id,
                        pos,
                        &mut self.kv,
                        mcstate,
                        Some(&mut self.scratch.logits),
                    )?;
                } else if let Some((lmodel, lstate)) = &mut self.lfm3 {
                    lmodel.forward_token(
                        &self.gguf,
                        next_id,
                        pos,
                        &mut self.kv,
                        lstate,
                        Some(&mut self.scratch.logits),
                    )?;
                } else {
                    self.model.as_ref().unwrap().forward_token(
                        &self.gguf,
                        next_id,
                        pos,
                        &mut self.kv,
                        &mut self.scratch,
                        true,
                    )?;
                }
                pool::notify_work_duration(step_t0.elapsed().as_nanos() as i64);
                self.kv_tokens.push(next_id);
            }
        }

        let tail = decoder.flush();
        if !tail.is_empty() {
            full_text.push_str(&tail);
        }

        let (spec_steps_1, spec_drafted_1, spec_accepted_1) = if use_dspark {
            self.dspark.as_ref().map_or((0, 0, 0), |ds| (ds.total_steps, ds.total_drafted, ds.total_accepted))
        } else if use_dflash {
            self.dflash.as_ref().map_or((0, 0, 0), |df| (df.total_steps, df.total_drafted, df.total_accepted))
        } else {
            (0, 0, 0)
        };
        let d_steps = spec_steps_1.saturating_sub(spec_steps_0);
        let d_drafted = spec_drafted_1.saturating_sub(spec_drafted_0);
        let d_accepted = spec_accepted_1.saturating_sub(spec_accepted_0);
        let speculative_acceptance_pct = if d_drafted > 0 {
            Some(100.0 * d_accepted as f64 / d_drafted as f64)
        } else {
            None
        };
        let avg_tok_per_step = if d_steps > 0 {
            Some((d_accepted + d_steps) as f64 / d_steps as f64)
        } else {
            None
        };

        let decode_elapsed = decode_start.elapsed().as_secs_f64().max(1e-6);
        let stats = GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            cached_prefix_tokens: common,
            generated_tokens: generated,
            ttft_ms,
            prefill_tps,
            decode_tps: if generated > 0 {
                generated as f64 / decode_elapsed
            } else {
                0.0
            },
            total_ms: total_start.elapsed().as_secs_f64() * 1000.0,
            stopped_by_eos,
            stopped_by_cancel,
            speculative_mode: turn_spec_mode,
            speculative_acceptance_pct,
            avg_tok_per_step,
            kv_cache_bytes: self.kv.byte_size(),
        };

        on_event(StreamEvent::Finished(stats.clone()));
        Ok((full_text, stats))
    }
}
