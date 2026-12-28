use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum DeviceTier {
    UltraLow,
    Low,
    Mid,
    High,
    Desktop,
}

impl DeviceTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::UltraLow => "Mobile Ultra-Low (<3 GB)",
            Self::Low => "Mobile Low (3-4 GB)",
            Self::Mid => "Mobile Mid (5-8 GB)",
            Self::High => "Mobile Flagship / Laptop (9-16 GB)",
            Self::Desktop => "Workstation (>16 GB)",
        }
    }

    pub fn recommended_max_model_gb(self) -> f64 {
        match self {
            Self::UltraLow => 0.6,
            Self::Low => 1.2,
            Self::Mid => 2.8,
            Self::High => 6.0,
            Self::Desktop => 16.0,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DeviceProfile {
    pub os: String,
    pub arch: String,
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub recommended_threads: usize,
    pub simd_isa: String,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub tier: DeviceTier,
    pub cpu_hw_max_mhz: u32,
    pub cpu_cap_mhz: u32,
    pub cpu_clamped: bool,
    pub cpu_clock_status: String,
}

impl DeviceProfile {
    pub fn detect() -> Self {
        let (total_ram, avail_ram) = detect_ram_bytes();
        let logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let physical_cores = if cfg!(target_os = "android") || cfg!(target_arch = "aarch64") {
            logical_cores
        } else {
            (logical_cores / 2).max(1)
        };
        let cpu_brand = detect_cpu_brand();

        // On Android big.LITTLE SoCs (e.g. Tensor G5 / Snapdragon 8 Gen 3), target Prime + Big cores
        // so efficiency cores don't cause thermal throttling or barrier stragglers.
        let recommended_threads = {
            #[cfg(target_os = "android")]
            {
                let mut freqs: Vec<u64> = Vec::new();
                for c in 0..32usize {
                    if let Ok(s) = std::fs::read_to_string(format!(
                        "/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"
                    )) {
                        if let Ok(f) = s.trim().parse::<u64>() {
                            freqs.push(f);
                        }
                    }
                }
                let max_f = freqs.iter().copied().max().unwrap_or(0);
                let big_count = if max_f > 0 {
                    freqs.iter().filter(|&&f| f * 100 >= max_f * 75).count()
                } else {
                    0
                };
                // All-big Prime+Perf SoCs (e.g. Snapdragon 8 Elite 2x 4.32 GHz + 6x 3.53 GHz):
                // target the uniform Performance cluster (leaving 1 perf + 2 prime free) to avoid
                // tripping OEM non-game power-budget frequency clamps (e.g. RedMagic 1.0 GHz cap).
                let prime_count = if max_f > 0 {
                    freqs.iter().filter(|&&f| f == max_f).count()
                } else {
                    0
                };
                let perf_count = big_count.saturating_sub(prime_count);
                if big_count == freqs.len() && freqs.len() >= 8 && prime_count <= 2 && perf_count >= 4
                {
                    (perf_count - 1).clamp(4, 6)
                } else if big_count >= 5 {
                    // Leave 1 big/mid core free for Android OS & compositor so pinned spin-wait
                    // workers aren't preempted (measured +22% on Tensor G5 1+5+2: 5 vs 6 threads).
                    (big_count - 1).clamp(4, 8)
                } else if big_count >= 2 {
                    big_count.clamp(1, 8)
                } else {
                    physical_cores.clamp(1, 8)
                }
            }
            #[cfg(not(target_os = "android"))]
            {
                physical_cores.clamp(1, 8)
            }
        };

        let total_gb = total_ram as f64 / (1024.0 * 1024.0 * 1024.0);
        let tier = if total_gb < 3.0 {
            DeviceTier::UltraLow
        } else if total_gb < 5.0 {
            DeviceTier::Low
        } else if total_gb < 9.0 {
            DeviceTier::Mid
        } else if total_gb < 17.0 {
            DeviceTier::High
        } else {
            DeviceTier::Desktop
        };

        let (cpu_hw_max_mhz, cpu_cap_mhz, cpu_clamped, cpu_clock_status) =
            detect_cpu_clock_clamp();

        Self {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            cpu_brand,
            physical_cores,
            logical_cores,
            recommended_threads,
            simd_isa: detect_simd_isa().to_owned(),
            total_ram_bytes: total_ram,
            available_ram_bytes: avail_ram,
            tier,
            cpu_hw_max_mhz,
            cpu_cap_mhz,
            cpu_clamped,
            cpu_clock_status,
        }
    }

    pub fn total_ram_gb(&self) -> f64 {
        self.total_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn available_ram_gb(&self) -> f64 {
        self.available_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    /// Estimate whether a GGUF file will comfortably run in RAM (weights + KV cache headroom).
    pub fn fit_label(&self, file_size_bytes: u64) -> &'static str {
        self.fit_label_live(file_size_bytes)
    }

    /// Classify model fit using live `available_ram_bytes`, `Q8_0` KV headroom, and Android
    /// zero-copy `mmap` active-weight ratio (cold `token_embd` pages stay mostly unmapped on large GGUFs).
    pub fn fit_label_live(&self, file_size_bytes: u64) -> &'static str {
        if self.total_ram_bytes == 0 {
            return "Unknown";
        }
        let f = file_size_bytes as f64;
        // Large GGUFs (> 4 GiB) keep ~10% cold vocab embeddings unmapped; Q8_0 KV adds ~64 MiB.
        let active_est = if file_size_bytes > 4 * 1024 * 1024 * 1024 {
            f * 0.90 + 64.0 * 1024.0 * 1024.0
        } else {
            f + 64.0 * 1024.0 * 1024.0
        };
        let avail = self.available_ram_bytes as f64;
        let total = self.total_ram_bytes as f64;
        if avail > 0.0 {
            if active_est <= avail * 0.65 {
                return "Fast Fit";
            } else if active_est <= avail * 0.98 || f <= total * 0.58 {
                return "Good Fit";
            } else if active_est <= total * 0.72 {
                return "Tight";
            } else {
                return "Too Large";
            }
        }
        let ratio = active_est / total;
        if ratio <= 0.38 {
            "Fast Fit"
        } else if ratio <= 0.58 {
            "Good Fit"
        } else if ratio <= 0.72 {
            "Tight"
        } else {
            "Too Large"
        }
    }

    /// Live fresh query of `(total_ram_bytes, available_ram_bytes)`.
    pub fn live_ram_bytes() -> (u64, u64) {
        detect_ram_bytes()
    }
}

pub fn detect_simd_isa() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return "AVX-512 VNNI+F16C";
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            if std::arch::is_x86_feature_detected!("f16c") {
                return "AVX2+FMA+F16C";
            }
            return "AVX2+FMA";
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return "SSE4.1";
        }
        return "x86_64 Scalar";
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            return "ARMv9.2 i8mm+DotProd";
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return "ARM64 NEON+DotProd";
        }
        return "ARM64 NEON";
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        return "Scalar";
    }
}

fn detect_ram_bytes() -> (u64, u64) {
    #[cfg(windows)]
    {
        use winapi::um::sysinfoapi::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
            return (status.ullTotalPhys, status.ullAvailPhys);
        }
        (0, 0)
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            let mut total = 0u64;
            let mut avail = 0u64;
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    total = parse_kb_line(rest);
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    avail = parse_kb_line(rest);
                }
            }
            return (total, if avail > 0 { avail } else { total / 2 });
        }
        (0, 0)
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let mut mem: u64 = 0;
        let mut size = std::mem::size_of::<u64>();
        let name = b"hw.memsize\0";
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr() as *const libc::c_char,
                &mut mem as *mut u64 as *mut libc::c_void,
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 {
            return (mem, mem / 2);
        }
        (0, 0)
    }
    #[cfg(not(any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios"
    )))]
    {
        (0, 0)
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn parse_kb_line(s: &str) -> u64 {
    s.split_whitespace()
        .next()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0)
        * 1024
}

fn detect_cpu_brand() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        // Direct CPUID brand string (works identically on Windows, macOS, Linux!)
        let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
        if max_ext >= 0x8000_0004 {
            let mut bytes = [0u8; 48];
            for (i, leaf) in [0x8000_0002u32, 0x8000_0003, 0x8000_0004].iter().enumerate() {
                let res = std::arch::x86_64::__cpuid(*leaf);
                bytes[i * 16..i * 16 + 4].copy_from_slice(&res.eax.to_le_bytes());
                bytes[i * 16 + 4..i * 16 + 8].copy_from_slice(&res.ebx.to_le_bytes());
                bytes[i * 16 + 8..i * 16 + 12].copy_from_slice(&res.ecx.to_le_bytes());
                bytes[i * 16 + 12..i * 16 + 16].copy_from_slice(&res.edx.to_le_bytes());
            }
            let s = String::from_utf8_lossy(&bytes)
                .trim_matches('\0')
                .trim()
                .to_owned();
            if !s.is_empty() {
                return s;
            }
        }
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in info.lines() {
                if let Some((_, val)) = line.split_once(':') {
                    let key = line.split(':').next().unwrap_or("").trim();
                    if key == "Model name" || key == "Hardware" || key == "Processor" {
                        let v = val.trim();
                        if !v.is_empty() {
                            return v.to_owned();
                        }
                    }
                }
            }
        }
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let mut buf = [0u8; 128];
        let mut size = buf.len();
        let name = b"machdep.cpu.brand_string\0";
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr() as *const libc::c_char,
                buf.as_mut_ptr() as *mut libc::c_void,
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && size > 1 {
            let s = String::from_utf8_lossy(&buf[..size - 1]).trim().to_owned();
            if !s.is_empty() {
                return s;
            }
        }
    }
    format!("{} CPU", std::env::consts::ARCH)
}

/// Inspect live CPU frequency ceiling (`scaling_max_freq` vs `cpuinfo_max_freq`) on Linux/Android
/// to detect OEM power-manager frequency clamps (e.g., RedMagic/Qualcomm `perfd` capping 4.32 GHz
/// cores down to 1.0 GHz even at cool temperatures).
fn detect_cpu_clock_clamp() -> (u32, u32, bool, String) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let mut hw_max_khz = 0u64;
        let mut entries: Vec<(u64, u64)> = Vec::new();
        for c in 0..32usize {
            let hw = std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"
            ))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
            if hw == 0 {
                continue;
            }
            let cap = std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_max_freq"
            ))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(hw);
            hw_max_khz = hw_max_khz.max(hw);
            entries.push((hw, cap));
        }
        if hw_max_khz > 0 {
            // Focus on performance/big cluster (`hw >= 75%` of top core) so little cores don't skew.
            let mut cluster_hw = 0u64;
            let mut cluster_cap = 0u64;
            for &(hw, cap) in &entries {
                if hw * 100 >= hw_max_khz * 75 {
                    cluster_hw = cluster_hw.max(hw);
                    cluster_cap = cluster_cap.max(cap);
                }
            }
            if cluster_hw == 0 {
                cluster_hw = hw_max_khz;
                cluster_cap = entries.iter().map(|&(_, c)| c).max().unwrap_or(hw_max_khz);
            }
            let hw_mhz = (cluster_hw / 1000) as u32;
            let cap_mhz = (cluster_cap / 1000) as u32;
            let clamped = cluster_cap * 100 < cluster_hw * 85;
            let pct = ((cluster_cap as f64 / cluster_hw as f64) * 100.0).round() as u32;
            let status = if clamped {
                format!(
                    "CLAMPED {:.2} / {:.2} GHz ({}%)",
                    cap_mhz as f64 / 1000.0,
                    hw_mhz as f64 / 1000.0,
                    pct
                )
            } else {
                format!("{:.2} GHz (unclamped)", cap_mhz as f64 / 1000.0)
            };
            return (hw_mhz, cap_mhz, clamped, status);
        }
    }
    (0, 0, false, String::new())
}
