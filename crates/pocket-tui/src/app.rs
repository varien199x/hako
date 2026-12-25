use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;

use pocket_engine::bench::{benchmark_engine, run_synthetic_benchmark, write_synthetic_llama_gguf, BenchReport};
use pocket_engine::hub::{
    default_models_dir, download_from_hf, lookup_catalog, scan_local_models, DownloadProgress,
    CURATED_CATALOG,
};
use pocket_engine::{
    ChatMessage, DeviceProfile, EngineConfig, GenerationStats, GgmlType, GgufSummary,
    PocketEngine, SamplingParams, StreamEvent,
};

use crate::pals::{Pal, BUILTIN_PALS};
use crate::term::{KeyCode, KeyEvent};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
    SystemNotice,
}

#[derive(Debug, Clone)]
pub struct UiMessage {
    pub role: Role,
    pub content: String,
    pub meta: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Overlay {
    None,
    Models { tab: ModelsTab, selected: usize },
    Pals { selected: usize },
    Params { selected: usize },
    Bench,
    Help,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelsTab {
    Local,
    Catalog,
}

pub enum WorkerCmd {
    LoadModel {
        path: PathBuf,
        ctx: Option<usize>,
        threads: Option<usize>,
    },
    Generate {
        messages: Vec<ChatMessage>,
        params: SamplingParams,
    },
    ResetKv,
    RunBench {
        synthetic_quant: Option<GgmlType>,
    },
    PullModel {
        repo: String,
        filename: String,
    },
    CreateSyntheticDemo,
}

pub enum WorkerEvent {
    ModelLoaded {
        summary: GgufSummary,
        kv_max: usize,
        kv_bytes: usize,
        chat_template: String,
        threads: usize,
    },
    ModelError(String),
    PrefillDone {
        prompt_tokens: usize,
        cached_tokens: usize,
        ttft_ms: f64,
        prefill_tps: f64,
    },
    Token {
        text: String,
        decode_tps: f64,
        kv_used: usize,
        kv_max: usize,
    },
    GenFinished(GenerationStats),
    GenError(String),
    BenchDone(BenchReport),
    BenchError(String),
    DownloadProgress {
        filename: String,
        progress: DownloadProgress,
    },
    DownloadDone(PathBuf),
    DownloadError(String),
}

pub struct App {
    pub device: DeviceProfile,
    pub local_models: Vec<GgufSummary>,
    pub extra_dirs: Vec<PathBuf>,
    pub loaded_model: Option<GgufSummary>,
    pub chat_template: String,
    pub active_threads: usize,
    pub kv_used: usize,
    pub kv_max: usize,
    pub kv_bytes: usize,

    pub messages: Vec<UiMessage>,
    pub input: String,
    pub cursor_idx: usize,
    pub scroll_from_bottom: usize,

    pub pal_idx: usize,
    pub params: SamplingParams,
    pub ctx_override: Option<usize>,

    pub is_generating: bool,
    pub is_loading: bool,
    pub is_benchmarking: bool,
    pub download_status: Option<String>,
    pub status_line: String,

    pub live_decode_tps: f64,
    pub last_prefill_tps: f64,
    pub last_ttft_ms: f64,
    pub tps_history: Vec<f64>,
    pub last_bench: Option<BenchReport>,

    pub overlay: Overlay,
    pub should_quit: bool,
    pub tick: u64,

    cmd_tx: mpsc::Sender<WorkerCmd>,
    ev_rx: mpsc::Receiver<WorkerEvent>,
    cancel_flag: Arc<AtomicBool>,
}

impl App {
    pub fn new(initial_model: Option<PathBuf>, extra_dirs: Vec<PathBuf>, ctx: Option<usize>, threads: Option<usize>) -> Self {
        let device = DeviceProfile::detect();
        let active_threads = threads.unwrap_or(device.recommended_threads);
        let local_models = scan_local_models(&extra_dirs);

        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (ev_tx, ev_rx) = mpsc::channel::<WorkerEvent>();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel_flag);

        thread::spawn(move || worker_loop(cmd_rx, ev_tx, cancel_worker));

        let mut app = Self {
            device,
            local_models,
            extra_dirs,
            loaded_model: None,
            chat_template: "-".into(),
            active_threads,
            kv_used: 0,
            kv_max: ctx.unwrap_or(2048),
            kv_bytes: 0,
            messages: vec![UiMessage {
                role: Role::SystemNotice,
                content: "Welcome to **PocketRS** — custom pure-Rust GGUF inference engine (zero llama.cpp).\n- Press `Ctrl+M` or type `/models` to load a local `.gguf` or pull one from Hugging Face.\n- Press `Ctrl+P` for Pals, `Ctrl+S` for sampling controls, `Ctrl+B` for live speed benchmark.\n- Press `t` inside the Model Library to spin up a synthetic offline Q4_K GGUF immediately.".into(),
                meta: None,
            }],
            input: String::new(),
            cursor_idx: 0,
            scroll_from_bottom: 0,
            pal_idx: 0,
            params: SamplingParams::default(),
            ctx_override: ctx,
            is_generating: false,
            is_loading: false,
            is_benchmarking: false,
            download_status: None,
            status_line: "Ready · Press Ctrl+M to load or pull a GGUF model".into(),
            live_decode_tps: 0.0,
            last_prefill_tps: 0.0,
            last_ttft_ms: 0.0,
            tps_history: Vec::with_capacity(64),
            last_bench: None,
            overlay: Overlay::None,
            should_quit: false,
            tick: 0,
            cmd_tx,
            ev_rx,
            cancel_flag,
        };

        if let Some(path) = initial_model {
            app.request_load_model(path);
        } else if let Some(first) = app.local_models.first().cloned() {
            app.status_line = format!(
                "Found {} local GGUF(s) · Press Ctrl+M to load {}",
                app.local_models.len(),
                first.file_name
            );
        }

        app
    }

    pub fn active_pal(&self) -> &'static Pal {
        &BUILTIN_PALS[self.pal_idx % BUILTIN_PALS.len()]
    }

    pub fn request_load_model(&mut self, path: PathBuf) {
        self.is_loading = true;
        self.status_line = format!("Mapping {}...", path.display());
        let _ = self.cmd_tx.send(WorkerCmd::LoadModel {
            path,
            ctx: self.ctx_override,
            threads: Some(self.active_threads),
        });
    }

    pub fn poll_worker(&mut self) -> bool {
        let mut dirty = false;
        while let Ok(ev) = self.ev_rx.try_recv() {
            dirty = true;
            match ev {
                WorkerEvent::ModelLoaded {
                    summary,
                    kv_max,
                    kv_bytes,
                    chat_template,
                    threads,
                } => {
                    self.is_loading = false;
                    self.kv_used = 0;
                    self.kv_max = kv_max;
                    self.kv_bytes = kv_bytes;
                    self.chat_template = chat_template;
                    self.active_threads = threads;
                    self.status_line = format!(
                        "Loaded {} ({}) in {:.1} ms via zero-copy mmap",
                        summary.model_name, summary.quantization, summary.load_time_ms
                    );
                    self.messages.push(UiMessage {
                        role: Role::SystemNotice,
                        content: format!(
                            "Loaded **{}** (`{}` · {:.1} MB · mmap `{:.1} ms` · {} template · F16 KV `{:.1} MB`)",
                            summary.model_name,
                            summary.quantization,
                            summary.file_size_bytes as f64 / (1024.0 * 1024.0),
                            summary.load_time_ms,
                            self.chat_template,
                            kv_bytes as f64 / (1024.0 * 1024.0),
                        ),
                        meta: None,
                    });
                    self.loaded_model = Some(summary);
                    self.overlay = Overlay::None;
                    self.scroll_from_bottom = 0;
                }
                WorkerEvent::ModelError(err) => {
                    self.is_loading = false;
                    self.status_line = format!("Load failed: {err}");
                    self.messages.push(UiMessage {
                        role: Role::SystemNotice,
                        content: format!("Error loading model: `{err}`"),
                        meta: None,
                    });
                }
                WorkerEvent::PrefillDone {
                    prompt_tokens,
                    cached_tokens,
                    ttft_ms,
                    prefill_tps,
                } => {
                    self.last_ttft_ms = ttft_ms;
                    self.last_prefill_tps = prefill_tps;
                    self.status_line = format!(
                        "Generating · TTFT {:.0} ms · Prefill {:.1} tok/s ({} tok, {} cached)",
                        ttft_ms, prefill_tps, prompt_tokens, cached_tokens
                    );
                }
                WorkerEvent::Token {
                    text,
                    decode_tps,
                    kv_used,
                    kv_max,
                } => {
                    self.live_decode_tps = decode_tps;
                    self.kv_used = kv_used;
                    self.kv_max = kv_max;
                    self.tps_history.push(decode_tps);
                    if self.tps_history.len() > 64 {
                        self.tps_history.remove(0);
                    }
                    if let Some(last) = self.messages.last_mut() {
                        if last.role == Role::Assistant {
                            last.content.push_str(&text);
                        }
                    }
                }
                WorkerEvent::GenFinished(stats) => {
                    self.is_generating = false;
                    self.live_decode_tps = stats.decode_tps;
                    let stop_note = if stats.stopped_by_cancel {
                        " · stopped"
                    } else {
                        ""
                    };
                    if let Some(last) = self.messages.last_mut() {
                        if last.role == Role::Assistant {
                            last.meta = Some(format!(
                                "{:.1} tok/s · {} tok · {:.0} ms TTFT{}",
                                stats.decode_tps, stats.generated_tokens, stats.ttft_ms, stop_note
                            ));
                        }
                    }
                    self.status_line = format!(
                        "Done · {:.1} tok/s decode · {:.1} tok/s prefill · {} cached KV tok",
                        stats.decode_tps, stats.prefill_tps, stats.cached_prefix_tokens
                    );
                }
                WorkerEvent::GenError(err) => {
                    self.is_generating = false;
                    self.status_line = format!("Inference error: {err}");
                    self.messages.push(UiMessage {
                        role: Role::SystemNotice,
                        content: format!("Inference error: `{err}`"),
                        meta: None,
                    });
                }
                WorkerEvent::BenchDone(rep) => {
                    self.is_benchmarking = false;
                    self.status_line = format!(
                        "Bench: {:.1} tok/s decode · {:.1} tok/s prefill · {:.1} ms load",
                        rep.decode_tps, rep.prefill_tps, rep.load_time_ms
                    );
                    self.last_bench = Some(rep);
                }
                WorkerEvent::BenchError(err) => {
                    self.is_benchmarking = false;
                    self.status_line = format!("Bench error: {err}");
                }
                WorkerEvent::DownloadProgress { filename, progress } => {
                    let mb = progress.downloaded_bytes as f64 / (1024.0 * 1024.0);
                    self.download_status = Some(match progress.total_bytes {
                        Some(tot) if tot > 0 => {
                            let tot_mb = tot as f64 / (1024.0 * 1024.0);
                            let pct = (progress.downloaded_bytes as f64 / tot as f64) * 100.0;
                            format!("Downloading {filename}: {mb:.1}/{tot_mb:.1} MB ({pct:.0}%)")
                        }
                        _ => format!("Downloading {filename}: {mb:.1} MB"),
                    });
                    if let Some(ref st) = self.download_status {
                        self.status_line = st.clone();
                    }
                }
                WorkerEvent::DownloadDone(path) => {
                    self.download_status = None;
                    self.local_models = scan_local_models(&self.extra_dirs);
                    self.request_load_model(path);
                }
                WorkerEvent::DownloadError(err) => {
                    self.download_status = None;
                    self.status_line = format!("Download failed: {err}");
                    self.messages.push(UiMessage {
                        role: Role::SystemNotice,
                        content: format!("Download failed: `{err}`"),
                        meta: None,
                    });
                }
            }
        }
        dirty
    }

    pub fn handle_key(&mut self, key: KeyEvent) {
        // Global hotkeys
        if key.modifiers.ctrl {
            match key.code {
                KeyCode::Char('c') => {
                    if self.is_generating || self.download_status.is_some() {
                        self.cancel_flag.store(true, Ordering::Relaxed);
                        self.status_line = "Stopping...".into();
                    } else {
                        self.should_quit = true;
                    }
                    return;
                }
                KeyCode::Char('q') => {
                    self.should_quit = true;
                    return;
                }
                KeyCode::Char('m') => {
                    self.local_models = scan_local_models(&self.extra_dirs);
                    let tab = if self.local_models.is_empty() {
                        ModelsTab::Catalog
                    } else {
                        ModelsTab::Local
                    };
                    self.overlay = Overlay::Models { tab, selected: 0 };
                    return;
                }
                KeyCode::Char('p') => {
                    self.overlay = Overlay::Pals {
                        selected: self.pal_idx,
                    };
                    return;
                }
                KeyCode::Char('s') => {
                    self.overlay = Overlay::Params { selected: 0 };
                    return;
                }
                KeyCode::Char('b') => {
                    self.overlay = Overlay::Bench;
                    self.trigger_bench();
                    return;
                }
                KeyCode::Char('l') => {
                    self.clear_chat();
                    return;
                }
                _ => {}
            }
        }

        if key.code == KeyCode::F(1) {
            self.overlay = if self.overlay == Overlay::Help {
                Overlay::None
            } else {
                Overlay::Help
            };
            return;
        }

        // Route to active overlay first
        if self.overlay != Overlay::None {
            self.handle_overlay_key(key);
            return;
        }

        match key.code {
            KeyCode::Esc => {
                if self.is_generating || self.download_status.is_some() {
                    self.cancel_flag.store(true, Ordering::Relaxed);
                    self.status_line = "Stopping...".into();
                }
            }
            KeyCode::Enter => {
                if !self.is_generating && !self.is_loading {
                    self.submit_input();
                }
            }
            KeyCode::Backspace => {
                if self.cursor_idx > 0 {
                    let prev = prev_char_boundary(&self.input, self.cursor_idx);
                    self.input.drain(prev..self.cursor_idx);
                    self.cursor_idx = prev;
                }
            }
            KeyCode::Delete => {
                if self.cursor_idx < self.input.len() {
                    let next = next_char_boundary(&self.input, self.cursor_idx);
                    self.input.drain(self.cursor_idx..next);
                }
            }
            KeyCode::Left => {
                if self.cursor_idx > 0 {
                    self.cursor_idx = prev_char_boundary(&self.input, self.cursor_idx);
                }
            }
            KeyCode::Right => {
                if self.cursor_idx < self.input.len() {
                    self.cursor_idx = next_char_boundary(&self.input, self.cursor_idx);
                }
            }
            KeyCode::Home => self.cursor_idx = 0,
            KeyCode::End => self.cursor_idx = self.input.len(),
            KeyCode::PageUp => {
                self.scroll_from_bottom = self.scroll_from_bottom.saturating_add(8);
            }
            KeyCode::PageDown => {
                self.scroll_from_bottom = self.scroll_from_bottom.saturating_sub(8);
            }
            KeyCode::Up => {
                self.scroll_from_bottom = self.scroll_from_bottom.saturating_add(2);
            }
            KeyCode::Down => {
                self.scroll_from_bottom = self.scroll_from_bottom.saturating_sub(2);
            }
            KeyCode::Char(c) => {
                self.input.insert(self.cursor_idx, c);
                self.cursor_idx += c.len_utf8();
            }
            _ => {}
        }
    }

    fn handle_overlay_key(&mut self, key: KeyEvent) {
        match self.overlay {
            Overlay::Models { tab, selected } => match key.code {
                KeyCode::Esc => self.overlay = Overlay::None,
                KeyCode::Tab | KeyCode::Left | KeyCode::Right => {
                    let next_tab = match tab {
                        ModelsTab::Local => ModelsTab::Catalog,
                        ModelsTab::Catalog => ModelsTab::Local,
                    };
                    self.overlay = Overlay::Models {
                        tab: next_tab,
                        selected: 0,
                    };
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    self.overlay = Overlay::Models {
                        tab,
                        selected: selected.saturating_sub(1),
                    };
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    let max_idx = match tab {
                        ModelsTab::Local => self.local_models.len().saturating_sub(1),
                        ModelsTab::Catalog => CURATED_CATALOG.len().saturating_sub(1),
                    };
                    self.overlay = Overlay::Models {
                        tab,
                        selected: (selected + 1).min(max_idx),
                    };
                }
                KeyCode::Char('t') => {
                    self.is_loading = true;
                    self.status_line = "Generating synthetic Q4_K test GGUF...".into();
                    let _ = self.cmd_tx.send(WorkerCmd::CreateSyntheticDemo);
                    self.overlay = Overlay::None;
                }
                KeyCode::Char('r') => {
                    self.local_models = scan_local_models(&self.extra_dirs);
                    self.status_line = format!("Rescanned: {} local GGUF(s)", self.local_models.len());
                }
                KeyCode::Enter => match tab {
                    ModelsTab::Local => {
                        if let Some(m) = self.local_models.get(selected).cloned() {
                            self.request_load_model(m.path);
                        }
                    }
                    ModelsTab::Catalog => {
                        if let Some(entry) = CURATED_CATALOG.get(selected) {
                            self.cancel_flag.store(false, Ordering::Relaxed);
                            self.download_status = Some(format!("Starting download: {}", entry.filename));
                            let _ = self.cmd_tx.send(WorkerCmd::PullModel {
                                repo: entry.repo.to_owned(),
                                filename: entry.filename.to_owned(),
                            });
                            self.overlay = Overlay::None;
                        }
                    }
                },
                _ => {}
            },
            Overlay::Pals { selected } => match key.code {
                KeyCode::Esc => self.overlay = Overlay::None,
                KeyCode::Up | KeyCode::Char('k') => {
                    self.overlay = Overlay::Pals {
                        selected: selected.saturating_sub(1),
                    };
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    self.overlay = Overlay::Pals {
                        selected: (selected + 1).min(BUILTIN_PALS.len() - 1),
                    };
                }
                KeyCode::Enter => {
                    self.pal_idx = selected;
                    let pal = self.active_pal();
                    self.status_line = format!("Active Pal: {} ({})", pal.name, pal.badge);
                    self.overlay = Overlay::None;
                }
                _ => {}
            },
            Overlay::Params { selected } => match key.code {
                KeyCode::Esc | KeyCode::Enter => self.overlay = Overlay::None,
                KeyCode::Up | KeyCode::Char('k') => {
                    self.overlay = Overlay::Params {
                        selected: selected.saturating_sub(1),
                    };
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    self.overlay = Overlay::Params {
                        selected: (selected + 1).min(5),
                    };
                }
                KeyCode::Left | KeyCode::Char('-') => self.adjust_param(selected, -1),
                KeyCode::Right | KeyCode::Char('+') | KeyCode::Char('=') => {
                    self.adjust_param(selected, 1)
                }
                KeyCode::Char('r') => {
                    self.params = SamplingParams::default();
                    self.status_line = "Reset sampling parameters to defaults".into();
                }
                _ => {}
            },
            Overlay::Bench => match key.code {
                KeyCode::Esc => self.overlay = Overlay::None,
                KeyCode::Char('r') | KeyCode::Enter => self.trigger_bench(),
                _ => {}
            },
            Overlay::Help => {
                if matches!(key.code, KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q')) {
                    self.overlay = Overlay::None;
                }
            }
            Overlay::None => {}
        }
    }

    fn adjust_param(&mut self, idx: usize, dir: i32) {
        let d = dir as f32;
        match idx {
            0 => self.params.temperature = (self.params.temperature + 0.05 * d).clamp(0.0, 2.0),
            1 => self.params.top_p = (self.params.top_p + 0.05 * d).clamp(0.05, 1.0),
            2 => self.params.top_k = (self.params.top_k as i32 + 5 * dir).clamp(0, 200) as usize,
            3 => self.params.min_p = (self.params.min_p + 0.01 * d).clamp(0.0, 0.5),
            4 => {
                self.params.repeat_penalty =
                    (self.params.repeat_penalty + 0.05 * d).clamp(1.0, 1.8)
            }
            5 => {
                self.params.max_tokens =
                    (self.params.max_tokens as i32 + 64 * dir).clamp(32, 4096) as usize
            }
            _ => {}
        }
    }

    fn trigger_bench(&mut self) {
        if self.is_benchmarking || self.is_generating {
            return;
        }
        self.is_benchmarking = true;
        self.status_line = "Running prefill + decode benchmark...".into();
        let synthetic_quant = if self.loaded_model.is_some() {
            None
        } else {
            Some(GgmlType::Q4K)
        };
        let _ = self.cmd_tx.send(WorkerCmd::RunBench { synthetic_quant });
    }

    fn clear_chat(&mut self) {
        self.messages.clear();
        self.kv_used = 0;
        self.scroll_from_bottom = 0;
        let _ = self.cmd_tx.send(WorkerCmd::ResetKv);
        self.status_line = "Conversation & KV cache cleared".into();
    }

    fn submit_input(&mut self) {
        let text = self.input.trim().to_owned();
        if text.is_empty() {
            return;
        }
        self.input.clear();
        self.cursor_idx = 0;
        self.scroll_from_bottom = 0;

        if text.starts_with('/') {
            self.handle_slash_command(&text);
            return;
        }

        if self.loaded_model.is_none() {
            self.messages.push(UiMessage {
                role: Role::SystemNotice,
                content: "No GGUF loaded yet. Press `Ctrl+M` to pick a local model, pull one from Hugging Face, or press `t` in the Model Library for an instant synthetic Q4_K self-test.".into(),
                meta: None,
            });
            return;
        }

        self.messages.push(UiMessage {
            role: Role::User,
            content: text,
            meta: None,
        });
        self.messages.push(UiMessage {
            role: Role::Assistant,
            content: String::new(),
            meta: None,
        });

        let mut chat_history = Vec::new();
        let sys = self.active_pal().system_prompt;
        if !sys.is_empty() {
            chat_history.push(ChatMessage {
                role: "system".into(),
                content: sys.to_owned(),
            });
        }
        for m in &self.messages {
            match m.role {
                Role::User => chat_history.push(ChatMessage {
                    role: "user".into(),
                    content: m.content.clone(),
                }),
                Role::Assistant if !m.content.is_empty() => chat_history.push(ChatMessage {
                    role: "assistant".into(),
                    content: m.content.clone(),
                }),
                _ => {}
            }
        }

        self.is_generating = true;
        self.cancel_flag.store(false, Ordering::Relaxed);
        self.status_line = "Prefilling prompt...".into();

        let _ = self.cmd_tx.send(WorkerCmd::Generate {
            messages: chat_history,
            params: self.params.clone(),
        });
    }

    fn handle_slash_command(&mut self, cmd: &str) {
        let mut parts = cmd.split_whitespace();
        let head = parts.next().unwrap_or("");
        match head {
            "/models" | "/m" => {
                self.local_models = scan_local_models(&self.extra_dirs);
                self.overlay = Overlay::Models {
                    tab: if self.local_models.is_empty() {
                        ModelsTab::Catalog
                    } else {
                        ModelsTab::Local
                    },
                    selected: 0,
                };
            }
            "/load" => {
                if let Some(p) = parts.next() {
                    self.request_load_model(PathBuf::from(p));
                } else {
                    self.status_line = "Usage: /load <path-to-model.gguf>".into();
                }
            }
            "/pull" => {
                if let Some(arg) = parts.next() {
                    if let Some(entry) = lookup_catalog(arg) {
                        self.cancel_flag.store(false, Ordering::Relaxed);
                        let _ = self.cmd_tx.send(WorkerCmd::PullModel {
                            repo: entry.repo.to_owned(),
                            filename: entry.filename.to_owned(),
                        });
                    } else if let Some(file) = parts.next() {
                        self.cancel_flag.store(false, Ordering::Relaxed);
                        let _ = self.cmd_tx.send(WorkerCmd::PullModel {
                            repo: arg.to_owned(),
                            filename: file.to_owned(),
                        });
                    } else {
                        self.status_line = "Usage: /pull <catalog-id> OR /pull <repo> <file.gguf>".into();
                    }
                }
            }
            "/pal" | "/pals" => {
                self.overlay = Overlay::Pals {
                    selected: self.pal_idx,
                };
            }
            "/params" | "/settings" => {
                self.overlay = Overlay::Params { selected: 0 };
            }
            "/bench" => {
                self.overlay = Overlay::Bench;
                self.trigger_bench();
            }
            "/clear" | "/reset" => self.clear_chat(),
            "/help" => self.overlay = Overlay::Help,
            "/quit" | "/exit" => self.should_quit = true,
            other => {
                self.status_line = format!("Unknown command `{other}` · try /models /pal /bench /params /clear /help");
            }
        }
    }
}

fn worker_loop(
    cmd_rx: mpsc::Receiver<WorkerCmd>,
    ev_tx: mpsc::Sender<WorkerEvent>,
    cancel: Arc<AtomicBool>,
) {
    let mut engine: Option<PocketEngine> = None;

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            WorkerCmd::LoadModel { path, ctx, threads } => {
                match PocketEngine::load(
                    &path,
                    EngineConfig {
                        context_length: ctx,
                        threads,
                        prefetch_mmap: true,
                    },
                ) {
                    Ok(eng) => {
                        let summary = eng.summary();
                        let kv_max = eng.kv_max();
                        let kv_bytes = eng.kv_cache_bytes();
                        let chat_template = eng.tokenizer().chat_template.name().to_owned();
                        let th = eng.threads();
                        engine = Some(eng);
                        let _ = ev_tx.send(WorkerEvent::ModelLoaded {
                            summary,
                            kv_max,
                            kv_bytes,
                            chat_template,
                            threads: th,
                        });
                    }
                    Err(e) => {
                        let _ = ev_tx.send(WorkerEvent::ModelError(e.to_string()));
                    }
                }
            }
            WorkerCmd::CreateSyntheticDemo => {
                let path = default_models_dir().join("pocketrs-synthetic-q4k.gguf");
                if let Some(p) = path.parent() {
                    let _ = std::fs::create_dir_all(p);
                }
                match write_synthetic_llama_gguf(&path, GgmlType::Q4K, 4, 256, 512, 4, 2, 256)
                    .and_then(|_| PocketEngine::load(&path, EngineConfig::default()))
                {
                    Ok(eng) => {
                        let summary = eng.summary();
                        let kv_max = eng.kv_max();
                        let kv_bytes = eng.kv_cache_bytes();
                        let chat_template = eng.tokenizer().chat_template.name().to_owned();
                        let th = eng.threads();
                        engine = Some(eng);
                        let _ = ev_tx.send(WorkerEvent::ModelLoaded {
                            summary,
                            kv_max,
                            kv_bytes,
                            chat_template,
                            threads: th,
                        });
                    }
                    Err(e) => {
                        let _ = ev_tx.send(WorkerEvent::ModelError(e.to_string()));
                    }
                }
            }
            WorkerCmd::Generate { messages, params } => {
                if let Some(ref mut eng) = engine {
                    let tx = ev_tx.clone();
                    let res = eng.generate_chat(&messages, &params, Some(&cancel), |ev| match ev {
                        StreamEvent::PrefillProgress { .. } => {}
                        StreamEvent::PrefillDone {
                            prompt_tokens,
                            cached_tokens,
                            ttft_ms,
                            prefill_tps,
                        } => {
                            let _ = tx.send(WorkerEvent::PrefillDone {
                                prompt_tokens,
                                cached_tokens,
                                ttft_ms,
                                prefill_tps,
                            });
                        }
                        StreamEvent::Token {
                            text,
                            decode_tps,
                            kv_used,
                            kv_max,
                            ..
                        } => {
                            let _ = tx.send(WorkerEvent::Token {
                                text,
                                decode_tps,
                                kv_used,
                                kv_max,
                            });
                        }
                        StreamEvent::Finished(stats) => {
                            let _ = tx.send(WorkerEvent::GenFinished(stats));
                        }
                    });
                    if let Err(e) = res {
                        let _ = ev_tx.send(WorkerEvent::GenError(e.to_string()));
                    }
                } else {
                    let _ = ev_tx.send(WorkerEvent::GenError("no model loaded".into()));
                }
            }
            WorkerCmd::ResetKv => {
                if let Some(ref mut eng) = engine {
                    eng.reset_kv();
                }
            }
            WorkerCmd::RunBench { synthetic_quant } => {
                let res = if let Some(ref mut eng) = engine {
                    benchmark_engine(eng, 32, 32)
                } else {
                    run_synthetic_benchmark(synthetic_quant.unwrap_or(GgmlType::Q4K), None)
                };
                match res {
                    Ok(rep) => {
                        let _ = ev_tx.send(WorkerEvent::BenchDone(rep));
                    }
                    Err(e) => {
                        let _ = ev_tx.send(WorkerEvent::BenchError(e.to_string()));
                    }
                }
            }
            WorkerCmd::PullModel { repo, filename } => {
                let dest = default_models_dir();
                let fname = filename.clone();
                let tx = ev_tx.clone();
                match download_from_hf(&repo, &filename, &dest, Some(&cancel), |progress| {
                    let _ = tx.send(WorkerEvent::DownloadProgress {
                        filename: fname.clone(),
                        progress,
                    });
                }) {
                    Ok(path) => {
                        let _ = ev_tx.send(WorkerEvent::DownloadDone(path));
                    }
                    Err(e) => {
                        let _ = ev_tx.send(WorkerEvent::DownloadError(e.to_string()));
                    }
                }
            }
        }
    }
}

fn prev_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.saturating_sub(1);
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = (idx + 1).min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}
