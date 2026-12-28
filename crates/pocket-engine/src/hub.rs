use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::Serialize;

use crate::error::{PocketError, Result};
use crate::gguf::{GgufFile, GgufSummary};

/// Curated mobile-friendly GGUF models (PocketPal-style catalog).
#[derive(Debug, Clone, Serialize)]
pub struct CatalogEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub params: &'static str,
    pub quant: &'static str,
    pub size_mb: u32,
    pub min_ram_gb: f32,
    pub repo: &'static str,
    pub filename: &'static str,
    pub tagline: &'static str,
}

pub const CURATED_CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        id: "qwen3-4b-instruct-2507",
        name: "Qwen3 4B Instruct 2507",
        params: "4.0B",
        quant: "Q4_K_M",
        size_mb: 2497,
        min_ram_gb: 6.0,
        repo: "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        filename: "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        tagline: "Default · 13/13 quality, instant non-thinking replies (8–16 GB RAM)",
    },
    CatalogEntry {
        id: "lfm3-1.7b",
        name: "LFM3 1.7B",
        params: "1.7B",
        quant: "Q4_0",
        size_mb: 1050,
        min_ram_gb: 3.0,
        repo: "LiquidAI/LFM3-1.7B-GGUF",
        filename: "LFM3-1.7B-QAD-Q4_0.gguf",
        tagline: "Fast / Battery · 15–23 t/s, 14.2 t/s sustained, 1.06 GB PSS (4–8 GB RAM)",
    },
    CatalogEntry {
        id: "lfm2.5-8b-a1b",
        name: "LFM2.5 8B A1B",
        params: "8.3B (1.5B active)",
        quant: "Q4_0",
        size_mb: 4845,
        min_ram_gb: 8.0,
        repo: "LiquidAI/LFM2.5-8B-A1B-GGUF",
        filename: "LFM2.5-8B-A1B-Q4_0.gguf",
        tagline: "1B-Active MoE · stays fast even under OEM 1 GHz CPU clamps (32 experts, top-4)",
    },
    CatalogEntry {
        id: "minicpm5-15b",
        name: "MiniCPM5 15B",
        params: "15B (2.5B active)",
        quant: "Q4_K_M",
        size_mb: 9116,
        min_ram_gb: 12.0,
        repo: "openbmb/MiniCPM5-15B-A2.5B-GGUF",
        filename: "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
        tagline: "Flagship 16 GB+ · 15B-A2.5B MoE, 7.5 t/s sustained, 12/13 quality",
    },
    CatalogEntry {
        id: "smollm2-135m",
        name: "SmolLM2 135M Instruct",
        params: "135M",
        quant: "Q4_K_M",
        size_mb: 105,
        min_ram_gb: 1.0,
        repo: "bartowski/SmolLM2-135M-Instruct-GGUF",
        filename: "SmolLM2-135M-Instruct-Q4_K_M.gguf",
        tagline: "Ultra-fast featherweight model for any phone",
    },
    CatalogEntry {
        id: "smollm2-360m",
        name: "SmolLM2 360M Instruct",
        params: "360M",
        quant: "Q4_K_M",
        size_mb: 271,
        min_ram_gb: 1.5,
        repo: "bartowski/SmolLM2-360M-Instruct-GGUF",
        filename: "SmolLM2-360M-Instruct-Q4_K_M.gguf",
        tagline: "Snappy mobile assistant with low battery draw",
    },
    CatalogEntry {
        id: "qwen2.5-0.5b",
        name: "Qwen2.5 0.5B Instruct",
        params: "0.5B",
        quant: "Q4_K_M",
        size_mb: 398,
        min_ram_gb: 2.0,
        repo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        filename: "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        tagline: "Strong multilingual & coding quality under 400 MB",
    },
    CatalogEntry {
        id: "qwen2.5-1.5b",
        name: "Qwen2.5 1.5B Instruct",
        params: "1.5B",
        quant: "Q4_K_M",
        size_mb: 986,
        min_ram_gb: 3.0,
        repo: "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        filename: "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        tagline: "Sweet-spot daily driver for phones & laptops",
    },
    CatalogEntry {
        id: "llama3.2-1b",
        name: "Llama 3.2 1B Instruct",
        params: "1.2B",
        quant: "Q4_K_M",
        size_mb: 808,
        min_ram_gb: 3.0,
        repo: "bartowski/Llama-3.2-1B-Instruct-GGUF",
        filename: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        tagline: "Meta mobile SLM with crisp English prose",
    },
    CatalogEntry {
        id: "qwen3-1.7b",
        name: "Qwen3 1.7B",
        params: "1.7B",
        quant: "Q4_K_M",
        size_mb: 1107,
        min_ram_gb: 4.0,
        repo: "Qwen/Qwen3-1.7B-GGUF",
        filename: "Qwen3-1.7B-Q4_K_M.gguf",
        tagline: "Compact reasoning model with thinking support",
    },
    CatalogEntry {
        id: "qwen3-4b",
        name: "Qwen3 4B",
        params: "4.0B",
        quant: "Q4_K_M",
        size_mb: 2500,
        min_ram_gb: 6.0,
        repo: "Qwen/Qwen3-4B-GGUF",
        filename: "Qwen3-4B-Q4_K_M.gguf",
        tagline: "Original 4B thinking model (use qwen3-4b-instruct-2507 for direct replies)",
    },
    CatalogEntry {
        id: "qwen3-8b",
        name: "Qwen3 8B",
        params: "8.2B",
        quant: "Q4_K_M",
        size_mb: 5030,
        min_ram_gb: 8.0,
        repo: "Qwen/Qwen3-8B-GGUF",
        filename: "Qwen3-8B-Q4_K_M.gguf",
        tagline: "Full 8B powerhouse for 12GB+ phones & laptops",
    },
    CatalogEntry {
        id: "muse-glimmer-30b",
        name: "Muse Glimmer 1.5 30B Mobile",
        params: "30B",
        quant: "IQ2_M",
        size_mb: 8894,
        min_ram_gb: 12.0,
        repo: "nikkikaelar/muse-glimmer-1.5-30b-mobile",
        filename: "muse-glimmer-1.5-30b-w15872-IQ2_M.gguf",
        tagline: "Pruned 30B 52L SWA-2048 model (16GB Android / laptop)",
    },
    CatalogEntry {
        id: "muse-glimmer-30b-xs",
        name: "Muse Glimmer 1.5 30B XS",
        params: "30B",
        quant: "IQ2_XS",
        size_mb: 6174,
        min_ram_gb: 8.0,
        repo: "nikkikaelar/muse-glimmer-1.5-30b-mobile",
        filename: "muse-glimmer-1.5-30b-w9216-IQ2_XS.gguf",
        tagline: "Ultra-compact 6GB 30B experimental build",
    },
    CatalogEntry {
        id: "gemma2-2b",
        name: "Gemma 2 2B Instruct",
        params: "2.6B",
        quant: "Q4_K_M",
        size_mb: 1710,
        min_ram_gb: 6.0,
        repo: "bartowski/gemma-2-2b-it-GGUF",
        filename: "gemma-2-2b-it-Q4_K_M.gguf",
        tagline: "High-quality prose & instruction following",
    },
    CatalogEntry {
        id: "llama3.2-3b",
        name: "Llama 3.2 3B Instruct",
        params: "3.2B",
        quant: "Q4_K_M",
        size_mb: 2020,
        min_ram_gb: 6.0,
        repo: "bartowski/Llama-3.2-3B-Instruct-GGUF",
        filename: "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        tagline: "Flagship phone / desktop all-rounder",
    },
];

/// Recommended Hako default catalog ID for the given total RAM in GiB.
pub fn recommended_default_id(total_ram_gb: f64) -> &'static str {
    if total_ram_gb > 0.0 && total_ram_gb < 6.5 {
        "lfm3-1.7b"
    } else {
        "qwen3-4b-instruct-2507"
    }
}

pub fn default_models_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("POCKETRS_MODELS_DIR") {
        if !env_dir.trim().is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".pocketrs").join("models");
        }
    }
    PathBuf::from("models")
}

/// Scan default and user-provided directories for `.gguf` models using instant zero-copy header reads.
pub fn scan_local_models(extra_dirs: &[PathBuf]) -> Vec<GgufSummary> {
    let mut dirs_to_scan = Vec::new();
    dirs_to_scan.push(default_models_dir());
    dirs_to_scan.push(PathBuf::from("models"));
    for d in extra_dirs {
        dirs_to_scan.push(d.clone());
    }

    let mut seen = std::collections::HashSet::new();
    let mut found = Vec::new();

    for dir in dirs_to_scan {
        if !dir.is_dir() {
            continue;
        }
        collect_ggufs_in_dir(&dir, 0, &mut seen, &mut found);
    }

    found.sort_by(|a, b| a.file_name.to_lowercase().cmp(&b.file_name.to_lowercase()));
    found
}

fn collect_ggufs_in_dir(
    dir: &Path,
    depth: usize,
    seen: &mut std::collections::HashSet<PathBuf>,
    out: &mut Vec<GgufSummary>,
) {
    if depth > 2 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_ggufs_in_dir(&path, depth + 1, seen, out);
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if !seen.insert(canon) {
                continue;
            }
            if let Ok(gguf) = GgufFile::open(&path) {
                // Skip pure vocab-only test fixtures (0 tensors) in the model library
                if gguf.tensor_count() > 0 {
                    out.push(gguf.summary());
                }
            }
        }
    }
}

pub fn lookup_catalog(id_or_repo: &str) -> Option<&'static CatalogEntry> {
    let needle = id_or_repo.trim().to_ascii_lowercase();
    CURATED_CATALOG
        .iter()
        .find(|e| e.id == needle || e.name.to_ascii_lowercase() == needle)
}

#[derive(Debug, Clone, Copy)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
}

/// Download a GGUF from Hugging Face Hub with `.part` resumption support via system `curl`
/// (pre-installed on Windows 10/11, macOS, Linux, and Android Termux — zero C/TLS build deps).
pub fn download_from_hf<F>(
    repo: &str,
    filename: &str,
    dest_dir: &Path,
    cancel: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<PathBuf>
where
    F: FnMut(DownloadProgress),
{
    fs::create_dir_all(dest_dir)?;
    let final_path = dest_dir.join(filename);
    if final_path.exists() {
        return Ok(final_path);
    }

    let part_path = dest_dir.join(format!("{filename}.part"));
    let url = format!("https://huggingface.co/{repo}/resolve/main/{filename}");
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };

    // Probe total size with HEAD request (best-effort)
    let total_bytes = probe_content_length(curl_bin, &url);

    let mut cmd = Command::new(curl_bin);
    cmd.args([
        "-fL",
        "-C",
        "-",
        "-sS",
        "-A",
        "PocketRS/0.1",
        "-o",
    ])
    .arg(&part_path);

    if let Ok(token) = std::env::var("HF_TOKEN") {
        if !token.trim().is_empty() {
            cmd.args(["-H", &format!("Authorization: Bearer {}", token.trim())]);
        }
    }
    cmd.arg(&url)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| {
        PocketError::Download(format!(
            "failed to invoke {curl_bin} for {url}: {e} (download manually and place in {})",
            dest_dir.display()
        ))
    })?;

    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(PocketError::Download("download cancelled".into()));
        }

        let downloaded = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
        on_progress(DownloadProgress {
            downloaded_bytes: downloaded,
            total_bytes,
        });

        match child.try_wait()? {
            Some(status) => {
                if status.success() {
                    let final_len = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
                    on_progress(DownloadProgress {
                        downloaded_bytes: final_len,
                        total_bytes: total_bytes.or(Some(final_len)),
                    });
                    fs::rename(&part_path, &final_path)?;
                    return Ok(final_path);
                } else {
                    let mut err_msg = String::new();
                    if let Some(mut se) = child.stderr.take() {
                        use std::io::Read;
                        let _ = se.read_to_string(&mut err_msg);
                    }
                    return Err(PocketError::Download(format!(
                        "curl exited with {status}: {}",
                        err_msg.trim()
                    )));
                }
            }
            None => std::thread::sleep(Duration::from_millis(120)),
        }
    }
}

fn probe_content_length(curl_bin: &str, url: &str) -> Option<u64> {
    let mut cmd = Command::new(curl_bin);
    cmd.args(["-sIL", "-A", "PocketRS/0.1"]);
    if let Ok(token) = std::env::var("HF_TOKEN") {
        if !token.trim().is_empty() {
            cmd.args(["-H", &format!("Authorization: Bearer {}", token.trim())]);
        }
    }
    let out = cmd.arg(url).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let headers = String::from_utf8_lossy(&out.stdout);
    // Take the last Content-Length header after redirects
    headers
        .lines()
        .filter_map(|line| {
            let (k, v) = line.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("content-length") {
                v.trim().parse::<u64>().ok()
            } else {
                None
            }
        })
        .last()
}
