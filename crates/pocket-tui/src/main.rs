mod app;
mod buffer;
mod markdown;
mod pals;
mod term;
mod theme;
mod ui;

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use pocket_engine::bench::{
    benchmark_engine, benchmark_real_prompt, benchmark_sustained, run_synthetic_benchmark,
};
use pocket_engine::hub::{
    default_models_dir, download_from_hf, lookup_catalog, recommended_default_id, CURATED_CATALOG,
};
use pocket_engine::repack::{repack_gguf, RepackOptions};
use pocket_engine::{
    DeviceProfile, EngineConfig, GgmlType, GgufFile, PocketEngine, SamplingParams, StreamEvent,
};

use crate::app::App;
use crate::buffer::TerminalRenderer;
use crate::term::{poll_event, terminal_size, TermEvent, TerminalGuard};

#[derive(Parser)]
#[command(
    name = "pocket",
    version,
    about = "PocketRS: Pure-Rust custom GGUF inference engine & cross-platform TUI (phone, macOS, Windows, Linux)"
)]
struct Cli {
    /// Optional GGUF model path to preload when launching the interactive TUI
    #[arg(value_name = "MODEL_GGUF")]
    model: Option<PathBuf>,

    /// Context length override (default: model context capped to 4096 for low RAM)
    #[arg(long, global = true)]
    ctx: Option<usize>,

    /// Number of CPU worker threads
    #[arg(long, short = 't', global = true)]
    threads: Option<usize>,

    /// Additional directories to scan for local .gguf models
    #[arg(long = "models-dir")]
    models_dirs: Vec<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch the interactive terminal UI
    Chat {
        model: Option<PathBuf>,
    },
    /// Stream a single prompt directly to stdout (headless CLI mode)
    Run {
        model: PathBuf,
        #[arg(short, long)]
        prompt: String,
        #[arg(long, default_value_t = 0.7)]
        temp: f32,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long)]
        raw: bool,
        /// Optional path to write exact per-token timing trace JSON (for benchmarks & demos)
        #[arg(long)]
        trace_json: Option<PathBuf>,
    },
    /// Instant zero-copy GGUF header inspection (no weights read into RAM)
    Inspect {
        model: PathBuf,
    },
    /// Benchmark prefill, decode, load time, and weight bandwidth
    Bench {
        /// Optional local GGUF model; if omitted runs a synthetic Q4_K self-benchmark
        model: Option<PathBuf>,
        #[arg(long, default_value = "q4k")]
        quant: String,
        #[arg(long, default_value_t = 32)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 32)]
        decode_tokens: usize,
    },
    /// Real-prompt benchmark with monotonic TTFT, TTVAT, multi-turn, prefix-cache, and sustained thermal modes
    RealBench {
        model: PathBuf,
        /// Prompt text (or path to UTF-8 prompt file if `--prompt-file` is set)
        #[arg(short, long)]
        prompt: Option<String>,
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        /// Optional system prompt
        #[arg(long, default_value = "You are Hako, a fast, private, concise local AI assistant.")]
        system: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        #[arg(long, default_value_t = 3)]
        reps: usize,
        #[arg(long)]
        raw: bool,
        #[arg(long)]
        no_prefetch: bool,
        #[arg(long)]
        kv_cache_dir: Option<PathBuf>,
        /// Run continuous sustained generation for N seconds (e.g. 300)
        #[arg(long)]
        sustained_secs: Option<f64>,
        /// Run multi-turn conversation from a JSON array of user turn strings
        #[arg(long)]
        turns_file: Option<PathBuf>,
        /// Write machine-readable JSON benchmark report to path
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    /// Pull a mobile-friendly GGUF from Hugging Face (or list curated models)
    Pull {
        /// Catalog ID (e.g. smollm2-135m, qwen2.5-0.5b, llama3.2-1b) or HF repo (owner/repo)
        target: Option<String>,
        /// Filename inside repo (required when passing a custom owner/repo)
        filename: Option<String>,
    },
    /// Display host CPU, SIMD ISA, RAM, and PocketPal-style device tier
    Devices,
    /// Pure-Rust mobile GGUF repacker (quantize BF16 token_embd, compact drafters, temperature reorder)
    Repack {
        /// Input GGUF file path
        input: PathBuf,
        /// Output GGUF file path
        output: PathBuf,
        /// Target quant for uncompressed BF16/F16/F32 token_embd.weight: q6_k, q8_0, or keep
        #[arg(long, default_value = "q6_k")]
        embd_quant: String,
        /// Target quant for companion DSpark/DFlash drafter weights: iq4_xs, q4_0, q4_k, or keep
        #[arg(long, default_value = "iq4_xs")]
        drafter_quant: String,
        /// Keep markov_w1/markov_w2/joint_proj unquantized in DSpark drafters
        #[arg(long)]
        keep_markov: bool,
        /// Skip mobile temperature reordering ([hot dense] -> [MoE experts] -> [cold token_embd])
        #[arg(long)]
        no_reorder: bool,
        /// GGUF tensor alignment in bytes (power of 2 >= 32; default 16384 for Android 16KB mmap)
        #[arg(long, default_value_t = 16384)]
        align: usize,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.command {
        None => run_tui(cli.model, cli.models_dirs, cli.ctx, cli.threads),
        Some(Commands::Chat { model }) => {
            run_tui(model.or(cli.model), cli.models_dirs, cli.ctx, cli.threads)
        }
        Some(Commands::Run {
            model,
            prompt,
            temp,
            max_tokens,
            raw,
            trace_json,
        }) => {
            let mut engine = PocketEngine::load(
                &model,
                EngineConfig {
                    context_length: cli.ctx,
                    threads: cli.threads,
                    prefetch_mmap: true,
                },
            )?;
            let sum = engine.summary();
            let dev = DeviceProfile::detect();
            eprintln!(
                "[PocketRS] {} ({} · {:.1} MB · mmap {:.2} ms · {})",
                sum.model_name,
                sum.quantization,
                sum.file_size_bytes as f64 / (1024.0 * 1024.0),
                sum.load_time_ms,
                dev.simd_isa
            );
            let params = SamplingParams {
                temperature: temp,
                max_tokens,
                ..SamplingParams::default()
            };
            let mut stdout = io::stdout();
            let gen_start = Instant::now();
            let mut token_events: Vec<serde_json::Value> = Vec::new();
            let mut handle_ev = |ev: StreamEvent| {
                if let StreamEvent::Token {
                    text,
                    decode_tps,
                    kv_used,
                    kv_max,
                    ..
                } = ev
                {
                    let _ = write!(stdout, "{text}");
                    let _ = stdout.flush();
                    if trace_json.is_some() {
                        token_events.push(serde_json::json!({
                            "t_ms": gen_start.elapsed().as_secs_f64() * 1000.0,
                            "text": text,
                            "tps": decode_tps,
                            "kv_used": kv_used,
                            "kv_max": kv_max,
                        }));
                    }
                }
            };
            let stats = if raw {
                let add_bos = engine.tokenizer().add_bos;
                engine
                    .generate_prompt(&prompt, add_bos, &params, None, &mut handle_ev)?
                    .1
            } else {
                let msgs = vec![
                    pocket_engine::ChatMessage {
                        role: "system".into(),
                        content: "You are Pocket, a fast, private, concise local AI assistant."
                            .into(),
                    },
                    pocket_engine::ChatMessage {
                        role: "user".into(),
                        content: prompt.clone(),
                    },
                ];
                engine
                    .generate_chat(&msgs, &params, None, &mut handle_ev)?
                    .1
            };
            println!();
            eprintln!(
                "[Stats] {} tok · decode {:.1} tok/s · prefill {:.1} tok/s · TTFT {:.1} ms",
                stats.generated_tokens, stats.decode_tps, stats.prefill_tps, stats.ttft_ms
            );
            if let Some(tpath) = trace_json {
                let payload = serde_json::json!({
                    "device": dev,
                    "model": sum,
                    "prompt": prompt,
                    "threads": engine.threads(),
                    "kv_cache_bytes": engine.kv_cache_bytes(),
                    "chat_template": engine.tokenizer().chat_template.name(),
                    "stats": stats,
                    "events": token_events,
                });
                std::fs::write(&tpath, serde_json::to_string_pretty(&payload)?)?;
            }
            Ok(())
        }
        Some(Commands::Inspect { model }) => {
            let gguf = GgufFile::open(&model)?;
            let s = gguf.summary();
            let dev = DeviceProfile::detect();
            println!("PocketRS GGUF Inspector");
            println!("  File:          {}", s.path.display());
            println!("  GGUF Version:  v{} ({} tensors)", s.gguf_version, s.tensor_count);
            println!("  Zero-copy map: {:.2} ms", s.load_time_ms);
            println!("  Model Name:    {}", s.model_name);
            println!("  Architecture:  {}", s.architecture);
            println!("  Quantization:  {}", s.quantization);
            println!(
                "  Size / Params: {:.2} MB / {:.2}M params",
                s.file_size_bytes as f64 / (1024.0 * 1024.0),
                s.parameter_count as f64 / 1e6
            );
            println!(
                "  Shape:         layers={:?} embd={:?} heads={:?}/{:?} ctx={:?} vocab={:?}",
                s.block_count,
                s.embedding_length,
                s.head_count,
                s.head_count_kv,
                s.context_length,
                s.vocab_size
            );
            println!(
                "  Device Fit:    {} (Host {:.1} GB RAM · {})",
                dev.fit_label(s.file_size_bytes),
                dev.total_ram_gb(),
                dev.simd_isa
            );
            Ok(())
        }
        Some(Commands::Bench {
            model,
            quant,
            prompt_tokens,
            decode_tokens,
        }) => {
            let report = if let Some(path) = model {
                let mut eng = PocketEngine::load(
                    &path,
                    EngineConfig {
                        context_length: cli.ctx.or(Some(512)),
                        threads: cli.threads,
                        prefetch_mmap: true,
                    },
                )?;
                benchmark_engine(&mut eng, prompt_tokens, decode_tokens)?
            } else {
                let q = match quant.to_ascii_lowercase().as_str() {
                    "q4k" | "q4_k" => GgmlType::Q4K,
                    "q6k" | "q6_k" => GgmlType::Q6K,
                    "q40" | "q4_0" => GgmlType::Q4_0,
                    "q80" | "q8_0" => GgmlType::Q8_0,
                    "f16" => GgmlType::F16,
                    "f32" => GgmlType::F32,
                    _ => GgmlType::Q4K,
                };
                run_synthetic_benchmark(q, cli.threads)?
            };
            println!("PocketRS Benchmark Report");
            println!(
                "  Model:      {} ({} · {})",
                report.model_name, report.architecture, report.quantization
            );
            println!(
                "  Size/Load:  {:.2} MB · {:.2} ms zero-copy mmap",
                report.file_size_mb, report.load_time_ms
            );
            println!(
                "  Prefill:    {:.1} tok/s ({} tok · TTFT {:.1} ms)",
                report.prefill_tps, report.prefill_tokens, report.ttft_ms
            );
            println!(
                "  Decode:     {:.1} tok/s ({} tok · est {:.2} GB/s)",
                report.decode_tps, report.decode_tokens, report.est_bandwidth_gb_s
            );
            println!(
                "  Backend:    Pure-Rust custom engine · {} · {} threads",
                report.simd_isa, report.threads
            );
            Ok(())
        }
        Some(Commands::RealBench {
            model,
            prompt,
            prompt_file,
            system,
            max_tokens,
            temp,
            warmup,
            reps,
            raw,
            no_prefetch,
            kv_cache_dir,
            sustained_secs,
            turns_file,
            out_json,
        }) => {
            let mut eng = PocketEngine::load(
                &model,
                EngineConfig {
                    context_length: cli.ctx,
                    threads: cli.threads,
                    prefetch_mmap: !no_prefetch,
                },
            )?;
            let restored_disk_kv = kv_cache_dir
                .as_ref()
                .map(|d| eng.set_kv_cache_dir(d))
                .unwrap_or(0);
            let dev = DeviceProfile::detect();
            let sum = eng.summary();

            let prompt_text = if let Some(pf) = prompt_file {
                std::fs::read_to_string(pf)?
            } else {
                prompt.unwrap_or_else(|| {
                    "In two short sentences, explain why zero-copy memory mapping makes on-device LLMs boot instantly.".into()
                })
            };

            let payload = if let Some(dur_s) = sustained_secs {
                let msgs = vec![
                    pocket_engine::ChatMessage { role: "system".into(), content: system },
                    pocket_engine::ChatMessage { role: "user".into(), content: prompt_text },
                ];
                let rep = benchmark_sustained(&mut eng, &msgs, max_tokens, dur_s)?;
                serde_json::json!({
                    "mode": "sustained",
                    "device": dev,
                    "model": sum,
                    "restored_disk_kv_tokens": restored_disk_kv,
                    "sustained": rep,
                })
            } else if let Some(tf) = turns_file {
                let turns: Vec<String> = serde_json::from_str(&std::fs::read_to_string(tf)?)?;
                let mut history = vec![pocket_engine::ChatMessage { role: "system".into(), content: system }];
                let params = SamplingParams { temperature: temp, max_tokens, ..SamplingParams::default() };
                let mut results = Vec::new();
                for (ti, umsg) in turns.into_iter().enumerate() {
                    history.push(pocket_engine::ChatMessage { role: "user".into(), content: umsg });
                    let res = benchmark_real_prompt(&mut eng, &history, &params, None, false)?;
                    eprintln!(
                        "[turn {}] prompt={} cached={} gen={} prefill={:.1} tok/s decode={:.1} tok/s ttft={:.0}ms",
                        ti + 1, res.prompt_tokens, res.cached_prefix_tokens, res.generated_tokens,
                        res.prefill_tps, res.decode_tps, res.ttft_ms
                    );
                    history.push(pocket_engine::ChatMessage { role: "assistant".into(), content: res.output_text.clone() });
                    results.push(res);
                }
                serde_json::json!({
                    "mode": "multiturn",
                    "device": dev,
                    "model": sum,
                    "restored_disk_kv_tokens": restored_disk_kv,
                    "turns": results,
                })
            } else {
                let msgs = vec![
                    pocket_engine::ChatMessage { role: "system".into(), content: system },
                    pocket_engine::ChatMessage { role: "user".into(), content: prompt_text.clone() },
                ];
                let params = SamplingParams { temperature: temp, max_tokens, ..SamplingParams::default() };
                let raw_opt = if raw { Some(prompt_text.as_str()) } else { None };
                for w in 0..warmup {
                    let r = benchmark_real_prompt(&mut eng, &msgs, &params, raw_opt, true)?;
                    eprintln!("[warmup {}] ttft={:.0}ms decode={:.2} tok/s", w + 1, r.ttft_ms, r.decode_tps);
                }
                let mut runs = Vec::new();
                for r_i in 0..reps {
                    let res = benchmark_real_prompt(&mut eng, &msgs, &params, raw_opt, true)?;
                    eprintln!(
                        "[rep {}] prompt={} cached={} gen={} prefill={:.2} tok/s ttft={:.1}ms ttvat={:?}ms decode={:.2} tok/s",
                        r_i + 1, res.prompt_tokens, res.cached_prefix_tokens, res.generated_tokens,
                        res.prefill_tps, res.ttft_ms, res.ttvat_ms.map(|v| (v * 10.0).round() / 10.0), res.decode_tps
                    );
                    runs.push(res);
                }
                serde_json::json!({
                    "mode": "real_prompt",
                    "device": dev,
                    "model": sum,
                    "restored_disk_kv_tokens": restored_disk_kv,
                    "runs": runs,
                })
            };

            let json_str = serde_json::to_string_pretty(&payload)?;
            if let Some(op) = out_json {
                if let Some(parent) = op.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                std::fs::write(&op, &json_str)?;
            }
            println!("{json_str}");
            Ok(())
        }
        Some(Commands::Pull { target, filename }) => {
            let Some(target) = target else {
                println!("Curated Mobile-Friendly GGUF Catalog:");
                for e in CURATED_CATALOG {
                    println!(
                        "  {:<24} {:<24} {:<6} {:>4} MB  min {:.1}GB  {}",
                        e.id, e.name, e.quant, e.size_mb, e.min_ram_gb, e.tagline
                    );
                }
                println!("\nRun: pocket pull <id>   (downloads into {})", default_models_dir().display());
                return Ok(());
            };
            let (repo, file) = if let Some(entry) = lookup_catalog(&target) {
                (entry.repo.to_owned(), entry.filename.to_owned())
            } else if let Some(f) = filename {
                (target, f)
            } else {
                return Err(
                    "Unknown catalog ID; pass `pocket pull` to list IDs or `pocket pull <owner/repo> <file.gguf>`".into()
                );
            };
            let dest = default_models_dir();
            println!("Downloading {repo}/{file} -> {}", dest.display());
            let path = download_from_hf(&repo, &file, &dest, None, |p| {
                let mb = p.downloaded_bytes as f64 / (1024.0 * 1024.0);
                if let Some(tot) = p.total_bytes {
                    let tot_mb = tot as f64 / (1024.0 * 1024.0);
                    let pct = (p.downloaded_bytes as f64 / tot.max(1) as f64) * 100.0;
                    eprint!("\r  {mb:.1} / {tot_mb:.1} MB ({pct:.1}%)   ");
                } else {
                    eprint!("\r  {mb:.1} MB   ");
                }
                let _ = io::stderr().flush();
            })?;
            eprintln!();
            println!("Saved: {}", path.display());
            Ok(())
        }
        Some(Commands::Devices) => {
            let d = DeviceProfile::detect();
            println!("PocketRS Hardware Profile");
            println!("  OS / Arch:   {} / {}", d.os, d.arch);
            println!("  CPU:         {}", d.cpu_brand);
            println!(
                "  Cores:       {} physical / {} logical (recommended {} threads)",
                d.physical_cores, d.logical_cores, d.recommended_threads
            );
            println!("  SIMD ISA:    {}", d.simd_isa);
            if !d.cpu_clock_status.is_empty() {
                println!("  CPU Clock:   {}", d.cpu_clock_status);
            }
            println!(
                "  RAM:         {:.2} GB available / {:.2} GB total",
                d.available_ram_gb(),
                d.total_ram_gb()
            );
            println!(
                "  Device Tier: {} (recommended models up to {:.1} GB)",
                d.tier.label(),
                d.tier.recommended_max_model_gb()
            );
            let total_ram_gb = d.total_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            println!(
                "  Default:     pocket pull {}",
                recommended_default_id(total_ram_gb)
            );
            Ok(())
        }
        Some(Commands::Repack {
            input,
            output,
            embd_quant,
            drafter_quant,
            keep_markov,
            no_reorder,
            align,
        }) => {
            let parse_q = |s: &str| -> Result<Option<GgmlType>, String> {
                match s.to_ascii_lowercase().as_str() {
                    "keep" | "none" | "off" => Ok(None),
                    "q6_k" | "q6k" => Ok(Some(GgmlType::Q6K)),
                    "q8_0" | "q80" => Ok(Some(GgmlType::Q8_0)),
                    "iq4_xs" | "iq4xs" => Ok(Some(GgmlType::IQ4XS)),
                    "q4_0" | "q40" => Ok(Some(GgmlType::Q4_0)),
                    "q4_k" | "q4k" => Ok(Some(GgmlType::Q4K)),
                    other => Err(format!("unsupported quant '{other}' (expected q6_k, q8_0, iq4_xs, q4_0, q4_k, or keep)")),
                }
            };
            if let Some(t) = cli.threads {
                pocket_engine::pool::configure(t);
            }
            let opts = RepackOptions {
                embd_quant: parse_q(&embd_quant)?,
                drafter_quant: parse_q(&drafter_quant)?,
                quantize_markov: !keep_markov,
                reorder_mobile: !no_reorder,
                alignment: align,
            };
            println!(
                "[PocketRS Repack] {} -> {} (embd={}, drafter={}, reorder={}, align={}B)",
                input.display(),
                output.display(),
                embd_quant,
                drafter_quant,
                opts.reorder_mobile,
                opts.alignment
            );
            let rep = repack_gguf(&input, &output, &opts)?;
            let in_mb = rep.input_bytes as f64 / (1024.0 * 1024.0);
            let out_mb = rep.output_bytes as f64 / (1024.0 * 1024.0);
            let pct = 100.0 * (1.0 - (rep.output_bytes as f64 / rep.input_bytes.max(1) as f64));
            println!(
                "DONE in {:.1} ms | {:.2} MB -> {:.2} MB ({:+.1}% saved) | {}/{} tensors quantized | align={}B",
                rep.elapsed_ms, in_mb, out_mb, pct, rep.tensors_quantized, rep.tensors_total, rep.alignment
            );
            Ok(())
        }
    }
}

fn run_tui(
    model: Option<PathBuf>,
    extra_dirs: Vec<PathBuf>,
    ctx: Option<usize>,
    threads: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    let _guard = TerminalGuard::enter()?;
    let mut stdout = io::stdout();
    tui_event_loop(&mut stdout, model, extra_dirs, ctx, threads)
}

fn tui_event_loop(
    stdout: &mut io::Stdout,
    model: Option<PathBuf>,
    extra_dirs: Vec<PathBuf>,
    ctx: Option<usize>,
    threads: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    let (w, h) = terminal_size()?;
    let mut renderer = TerminalRenderer::new(w, h);
    let mut app = App::new(model, extra_dirs, ctx, threads);

    let mut dirty = true;
    let mut last_tick = Instant::now();

    while !app.should_quit {
        if app.poll_worker() {
            dirty = true;
        }

        if let Some(ev) = poll_event(Duration::from_millis(16))? {
            match ev {
                TermEvent::Key(key) => {
                    app.handle_key(key);
                    dirty = true;
                }
                TermEvent::Resize(nw, nh) => {
                    renderer.resize(nw, nh);
                    dirty = true;
                }
            }
        }

        if last_tick.elapsed() >= Duration::from_millis(90) {
            last_tick = Instant::now();
            if app.is_generating || app.is_loading || app.is_benchmarking || app.download_status.is_some() {
                app.tick = app.tick.wrapping_add(1);
                dirty = true;
            }
        }

        if dirty {
            let cursor = ui::draw(&mut renderer.curr, &app);
            renderer.flush(stdout, cursor)?;
            dirty = false;
        }
    }

    Ok(())
}
