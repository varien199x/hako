#!/usr/bin/env python3
"""
Reproducible physical Google Pixel 10 Pro XL benchmark runner for Hako.

Runs serialized benchmarks over ADB using Hako's pure-Rust ARM64 `pocket real-bench`
binary (zero llama.cpp/ggml), capturing monotonic TTFT/TTVAT/prefill/decode timing,
PSS/PrivateDirty/page-fault telemetry from /proc/<pid>, CPU frequencies, thermal state,
battery temperature, and power/energy estimates across Workloads A-G and thread sweeps.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

DEFAULT_ADB = os.path.join(
    os.environ.get("LOCALAPPDATA", ""),
    "Android",
    "Sdk",
    "platform-tools",
    "adb.exe",
)
DEVICE_BENCH_DIR = "/data/local/tmp/hako_bench"

# Shared identical source prompts across all models (token counts recorded per model)
PROMPT_A = (
    "Explain how a B-tree differs from a hash table for database indexing "
    "in three concise sentences."
)

PROMPT_B = (
    "You are reviewing a mobile inference engine written in Rust that runs quantized "
    "language models directly on ARM64 smartphones using memory-mapped GGUF files.\n\n"
    "Context notes:\n"
    + "\n".join(
        f"- Subsystem {i}: The memory-mapped reader aligns tensor offsets to 32-byte "
        f"boundaries, caches quantized activation vectors per token step, uses a "
        f"spin-barrier worker pool sized to big CPU cores, and stores attention keys "
        f"and values in Q8_0 quantized blocks to cut KV memory bandwidth by half while "
        f"preserving numerical stability across multi-turn conversations and persistent "
        f"prefix snapshots."
        for i in range(1, 9)
    )
    + "\n\nBased on these notes, write a clear, practical engineering summary covering:\n"
    "1. The top three memory-bandwidth bottlenecks during single-token decode.\n"
    "2. Why batched prefill behaves differently from decode on mobile CPUs.\n"
    "3. Two concrete mitigations for thermal throttling during long sessions."
)

def build_long_prompt(target_words: int, needle_fact: str) -> str:
    intro = (
        "Read the following technical operations log carefully and answer the question "
        "at the very end using only facts from the log.\n\n"
    )
    paragraphs = []
    idx = 1
    words_so_far = len(intro.split())
    inserted_needle = False
    while words_so_far < target_words:
        if not inserted_needle and words_so_far >= target_words * 0.55:
            p = (
                f"[Entry {idx:03d}] Thermal & Power Audit Update: {needle_fact} "
                "All other telemetry channels remained nominal during this interval.\n"
            )
            inserted_needle = True
        else:
            p = (
                f"[Entry {idx:03d}] Cluster telemetry check recorded steady DRAM clock "
                f"at {1600 + (idx * 37) % 1200} MHz, L2 cache hit rate {84 + (idx % 13)}%, "
                f"UFS sequential read latency {110 + (idx * 19) % 90} us, and worker queue "
                f"depth {(idx % 4) + 1} with zero packet drops on the local inference bus.\n"
            )
        paragraphs.append(p)
        words_so_far += len(p.split())
        idx += 1
    question = (
        "\nQuestion: According to the Thermal & Power Audit Update in the log above, "
        "what exact build code, target power cap, and fallback thread count were approved? "
        "Answer concisely and explain why each number matters."
    )
    return intro + "".join(paragraphs) + question


PROMPT_C = build_long_prompt(
    1450,
    "Build code HAKO-G5-7492 was approved with a sustained package power cap of 4.35 W "
    "and an automatic fallback thread count of 4 big cores when battery skin temperature "
    "exceeds 41.5 C.",
)

PROMPT_D = build_long_prompt(
    2950,
    "Build code HAKO-G5-9184 was approved with a sustained package power cap of 3.80 W "
    "and an automatic fallback thread count of 3 big cores when battery skin temperature "
    "exceeds 43.0 C.",
)

PROMPT_E = (
    "Write a thorough, well-structured systems engineering guide to designing a "
    "high-throughput, thermally stable, pure-Rust LLM inference runtime for mobile "
    "ARM64 devices. Cover GGUF zero-copy memory mapping, NEON DotProd and i8mm "
    "quantized matrix kernels, Q8_0 KV-cache compression, hybrid short-convolution "
    "and sliding-window attention state management, sparse MoE expert locality, and "
    "ADPF scheduling. Use clear section headings and concrete technical details."
)

MULTI_TURN_F = [
    "Remember these three deployment parameters for our session: codename is KESTREL-9, port is 8443, and max KV cache is 4096 tokens. Confirm you noted them.",
    "Explain in two sentences why Q8_0 KV caching helps when running up to our session's max KV cache.",
    "What port number did we assign to our codename deployment, and what was the codename?",
    "Give a one-line shell command using that exact port and codename to launch a local health check.",
    "Summarize all three original deployment parameters in a single JSON object with keys codename, port, and max_kv.",
]

SYSTEM_G = (
    "You are an expert Rust compiler and systems performance engineer reviewing mobile ARM64 "
    "inference engines. Always answer with high precision, zero fluff, and concrete bounds. "
    + " ".join(
        f"Rule {i}: Never allocate heap memory inside the decode loop; reuse pre-allocated "
        f"scratch buffers, align SIMD loads, and verify checked bounds before slicing GGUF pages."
        for i in range(1, 16)
    )
)

PROMPT_G = "Explain in three concise bullet points why pre-allocated scratch buffers reduce tail latency on Android."


def find_adb() -> str:
    if os.path.isfile(DEFAULT_ADB):
        return DEFAULT_ADB
    return "adb"


def adb_cmd(adb: str, serial: str | None, args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    cmd = [adb]
    if serial:
        cmd += ["-s", serial]
    cmd += args
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def discover_pixel_serial(adb: str, requested: str | None) -> str:
    if requested:
        return requested
    res = subprocess.run([adb, "devices", "-l"], capture_output=True, text=True, check=True)
    for line in res.stdout.splitlines()[1:]:
        line = line.strip()
        if not line or "device" not in line.split():
            continue
        if "Pixel_10_Pro_XL" in line or "mustang" in line:
            return line.split()[0]
    for line in res.stdout.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            return parts[0]
    raise RuntimeError(f"No online ADB device found:\n{res.stdout}")


def shell(adb: str, serial: str, cmd: str, timeout: int = 900) -> str:
    res = adb_cmd(adb, serial, ["shell", cmd], timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f"adb shell failed ({res.returncode}): {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def collect_device_info(adb: str, serial: str) -> dict:
    script = r"""
echo "MODEL=$(getprop ro.product.model)"
echo "DEVICE=$(getprop ro.product.device)"
echo "HARDWARE=$(getprop ro.hardware)"
echo "SOC=$(getprop ro.soc.model)"
echo "ANDROID=$(getprop ro.build.version.release)"
echo "SDK=$(getprop ro.build.version.sdk)"
echo "BUILD=$(getprop ro.build.display.id)"
echo "KERNEL=$(uname -a)"
echo "MEMTOTAL=$(grep MemTotal /proc/meminfo | awk '{print $2}')"
echo "MEMAVAIL=$(grep MemAvailable /proc/meminfo | awk '{print $2}')"
echo "FEATURES=$(grep -m1 Features /proc/cpuinfo | cut -d: -f2-)"
echo "NCORES=$(nproc)"
for c in /sys/devices/system/cpu/cpu[0-9]*; do
  id=$(basename "$c")
  mx=$(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null || echo 0)
  cur=$(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null || echo 0)
  echo "CPU_${id}_MAX=$mx"
  echo "CPU_${id}_CUR=$cur"
done
echo "DF_DATA=$(df -k /data | tail -n1)"
echo "GPU=$(dumpsys SurfaceFlinger 2>/dev/null | grep -m1 GLES | tr -d '\r')"
"""
    out = shell(adb, serial, script, timeout=30)
    info: dict = {"serial": serial, "cpus": {}}
    for line in out.splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if k.startswith("CPU_cpu"):
            m = re.match(r"CPU_(cpu\d+)_(MAX|CUR)", k)
            if m:
                info["cpus"].setdefault(m.group(1), {})[m.group(2).lower() + "_khz"] = int(v) if v.isdigit() else 0
        else:
            info[k.lower()] = v
    return info


def read_device_telemetry(adb: str, serial: str) -> dict:
    script = r"""
bat=$(dumpsys battery 2>/dev/null)
echo "BAT_LEVEL=$(echo "$bat" | awk '/level:/{print $2; exit}')"
echo "BAT_TEMP=$(echo "$bat" | awk '/temperature:/{print $2; exit}')"
echo "BAT_VOLT=$(echo "$bat" | awk '/voltage:/{print $2; exit}')"
echo "BAT_STATUS=$(echo "$bat" | awk '/status:/{print $2; exit}')"
echo "BAT_CUR_UA=$(cat /sys/class/power_supply/battery/current_now 2>/dev/null || echo NA)"
echo "BAT_VOLT_UV=$(cat /sys/class/power_supply/battery/voltage_now 2>/dev/null || echo NA)"
echo "THERM_STATUS=$(dumpsys thermalservice 2>/dev/null | awk '/Thermal Status:/{print $3; exit}')"
echo "THERM_SKIN=$(dumpsys thermalservice 2>/dev/null | grep -i 'TYPE_SKIN' | head -n1 | tr -d '\r')"
echo "MEMAVAIL_KB=$(awk '/MemAvailable:/{print $2}' /proc/meminfo)"
echo "CACHED_KB=$(awk '/^Cached:/{print $2}' /proc/meminfo)"
freqs=""
for c in /sys/devices/system/cpu/cpu[0-9]*; do
  f=$(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null || echo 0)
  freqs="${freqs}${f},"
done
echo "CPU_FREQS_KHZ=${freqs%,}"
"""
    res = adb_cmd(adb, serial, ["shell", script], timeout=15)
    t: dict = {"ts": time.time()}
    for line in res.stdout.splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if k == "BAT_TEMP" and v.isdigit():
            t["battery_temp_c"] = int(v) / 10.0
        elif k == "BAT_LEVEL" and v.isdigit():
            t["battery_level_pct"] = int(v)
        elif k == "BAT_VOLT" and v.isdigit():
            t["battery_voltage_mv"] = int(v)
        elif k == "BAT_STATUS":
            t["battery_status"] = v
        elif k == "BAT_CUR_UA":
            try:
                t["battery_current_ua"] = int(v)
            except ValueError:
                t["battery_current_ua"] = None
        elif k == "BAT_VOLT_UV":
            try:
                t["battery_voltage_uv"] = int(v)
            except ValueError:
                t["battery_voltage_uv"] = None
        elif k == "THERM_STATUS":
            t["thermal_status"] = v
        elif k == "THERM_SKIN":
            t["thermal_skin_line"] = v
        elif k == "MEMAVAIL_KB" and v.isdigit():
            t["mem_available_kb"] = int(v)
        elif k == "CACHED_KB" and v.isdigit():
            t["page_cache_kb"] = int(v)
        elif k == "CPU_FREQS_KHZ":
            t["cpu_freqs_khz"] = [int(x) for x in v.split(",") if x.isdigit()]
    if t.get("battery_current_ua") is not None and t.get("battery_voltage_uv") is not None:
        # Power magnitude in watts (current_now sign varies by kernel; report both signed & abs)
        mw = (t["battery_current_ua"] * t["battery_voltage_uv"]) / 1e9
        t["battery_power_mw"] = round(mw, 2)
    return t


def sample_proc_memory(adb: str, serial: str, marker: str, stop_evt: threading.Event, out_samples: list):
    """Background sampler polling PSS, Private Dirty, Native RSS, and page faults of running pocket bench."""
    cmd = (
        f"pid=$(pidof pocket 2>/dev/null | awk '{{print $1}}'); "
        f"if [ -n \"$pid\" ] && [ -r /proc/$pid/status ]; then "
        f"  echo \"PID=$pid\"; "
        f"  grep -E '^(Pss|Private_Dirty|Private_Clean|Rss|Swap):' /proc/$pid/smaps_rollup 2>/dev/null; "
        f"  grep -E '^(VmRSS|VmData|VmHWM):' /proc/$pid/status 2>/dev/null; "
        f"  awk '{{print \"FAULTS=\" $10 \" \" $12}}' /proc/$pid/stat 2>/dev/null; "
        f"fi"
    )
    while not stop_evt.is_set():
        try:
            r = adb_cmd(adb, serial, ["shell", cmd], timeout=5)
            if r.returncode == 0 and "PID=" in r.stdout:
                s: dict = {"ts": time.time()}
                for line in r.stdout.splitlines():
                    line = line.strip()
                    if line.startswith("PID="):
                        s["pid"] = int(line.split("=")[1])
                    elif line.startswith("FAULTS="):
                        parts = line.split("=")[1].split()
                        if len(parts) == 2:
                            s["minor_faults"] = int(parts[0])
                            s["major_faults"] = int(parts[1])
                    elif ":" in line:
                        k, rest = line.split(":", 1)
                        m = re.search(r"(\d+)", rest)
                        if m:
                            s[k.strip().lower() + "_kb"] = int(m.group(1))
                if len(s) > 2:
                    out_samples.append(s)
        except Exception:
            pass
        stop_evt.wait(0.35)


def summarize_mem_samples(samples: list[dict]) -> dict:
    if not samples:
        return {"sample_count": 0}
    def stats_for(key: str):
        vals = [s[key] for s in samples if key in s]
        if not vals:
            return None
        return {
            "peak_kb": max(vals),
            "median_kb": int(statistics.median(vals)),
            "last_kb": vals[-1],
        }
    return {
        "sample_count": len(samples),
        "pss": stats_for("pss_kb"),
        "private_dirty": stats_for("private_dirty_kb"),
        "vm_rss": stats_for("vmrss_kb"),
        "native_heap_vmdata": stats_for("vmdata_kb"),
        "vm_hwm": stats_for("vmhwm_kb"),
        "minor_faults_max": max((s.get("minor_faults", 0) for s in samples), default=0),
        "major_faults_max": max((s.get("major_faults", 0) for s in samples), default=0),
    }


def push_text_file(adb: str, serial: str, content: str, remote_path: str):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, newline="\n") as tf:
        tf.write(content)
        local_tmp = tf.name
    try:
        res = adb_cmd(adb, serial, ["push", local_tmp, remote_path], timeout=30)
        if res.returncode != 0:
            raise RuntimeError(f"adb push failed: {res.stderr}")
    finally:
        os.unlink(local_tmp)


def run_device_real_bench(
    adb: str,
    serial: str,
    remote_model: str,
    extra_args: list[str],
    env_vars: dict[str, str] | None = None,
    timeout: int = 900,
    poll_telemetry_interval: float | None = None,
) -> dict:
    remote_out = f"{DEVICE_BENCH_DIR}/last_run.json"
    env_prefix = ""
    if env_vars:
        env_prefix = " ".join(f"{k}={v}" for k, v in env_vars.items()) + " "
    arg_str = " ".join(extra_args)
    cmd = f"rm -f {remote_out}; {env_prefix}{DEVICE_BENCH_DIR}/pocket real-bench {remote_model} {arg_str} --out-json {remote_out}"

    pre_tel = read_device_telemetry(adb, serial)
    mem_samples: list[dict] = []
    tel_trace: list[dict] = []
    stop_evt = threading.Event()
    mem_thread = threading.Thread(
        target=sample_proc_memory,
        args=(adb, serial, "pocket", stop_evt, mem_samples),
        daemon=True,
    )
    mem_thread.start()

    tel_thread = None
    if poll_telemetry_interval is not None:
        def poll_tel():
            while not stop_evt.is_set():
                try:
                    tel_trace.append(read_device_telemetry(adb, serial))
                except Exception:
                    pass
                stop_evt.wait(poll_telemetry_interval)
        tel_thread = threading.Thread(target=poll_tel, daemon=True)
        tel_thread.start()

    t0 = time.monotonic()
    try:
        res = adb_cmd(adb, serial, ["shell", cmd], timeout=timeout)
    finally:
        stop_evt.set()
        mem_thread.join(timeout=3)
        if tel_thread:
            tel_thread.join(timeout=3)
    wall_s = time.monotonic() - t0
    post_tel = read_device_telemetry(adb, serial)

    if res.returncode != 0:
        raise RuntimeError(
            f"pocket real-bench failed (rc={res.returncode}):\nCMD: {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )

    json_txt = shell(adb, serial, f"cat {remote_out}", timeout=30)
    data = json.loads(json_txt)
    return {
        "wall_seconds": round(wall_s, 3),
        "bench_output": data,
        "stderr": res.stderr.strip(),
        "memory": summarize_mem_samples(mem_samples),
        "telemetry_pre": pre_tel,
        "telemetry_post": post_tel,
        "telemetry_trace": tel_trace,
    }


def wait_for_thermal_cooldown(adb: str, serial: str, target_c: float = 36.5, max_wait_s: int = 120):
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        tel = read_device_telemetry(adb, serial)
        temp = tel.get("battery_temp_c", 0.0)
        status = tel.get("thermal_status", "0")
        if temp <= target_c and status in ("0", "", None):
            print(f"  [cooldown] OK: battery={temp:.1f}C thermal_status={status}", flush=True)
            return tel
        print(f"  [cooldown] battery={temp:.1f}C thermal_status={status} (waiting...)", flush=True)
        time.sleep(10)
    return read_device_telemetry(adb, serial)


def aggregate_runs(runs: list[dict]) -> dict:
    def med_range(key: str):
        vals = [r[key] for r in runs if r.get(key) is not None]
        if not vals:
            return None
        return {
            "median": round(statistics.median(vals), 3),
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
        }
    return {
        "count": len(runs),
        "prompt_tokens": runs[0]["prompt_tokens"] if runs else 0,
        "generated_tokens_median": int(statistics.median([r["generated_tokens"] for r in runs])) if runs else 0,
        "ttft_ms": med_range("ttft_ms"),
        "ttvat_ms": med_range("ttvat_ms"),
        "prefill_tps": med_range("prefill_tps"),
        "decode_tps": med_range("decode_tps"),
        "total_ms": med_range("total_ms"),
        "kv_cache_bytes": runs[0].get("kv_cache_bytes") if runs else 0,
        "speculative_mode": runs[0].get("speculative_mode") if runs else None,
        "speculative_acceptance_pct": med_range("speculative_acceptance_pct"),
        "avg_tok_per_step": med_range("avg_tok_per_step"),
    }


def main():
    ap = argparse.ArgumentParser(description="Pixel 10 Pro XL Hako benchmark automation")
    ap.add_argument("--adb", default=find_adb())
    ap.add_argument("--serial", default=None)
    ap.add_argument("--model-id", required=True, help="Catalog ID label (e.g. lfm3-1.7b)")
    ap.add_argument("--remote-model", required=True, help="Path to GGUF on device")
    ap.add_argument("--out-dir", required=True, help="Output directory for raw JSON traces")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--workloads", default="A,B,C,D,F,G,E", help="Comma-separated workloads: SWEEP,A,B,C,D,E,F,G")
    ap.add_argument("--sustained-secs", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--long-reps", type=int, default=None, help="Override reps for extended 4k Workload D (defaults to --reps)")
    ap.add_argument("--merge", action="store_true", help="Merge new workloads into existing <model-id>.json instead of overwriting")
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env vars for pocket")
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--cooldown-temp", type=float, default=37.0)
    args = ap.parse_args()

    serial = discover_pixel_serial(args.adb, args.serial)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_vars = {}
    for item in args.env:
        if "=" in item:
            k, v = item.split("=", 1)
            env_vars[k] = v

    extra_common = [f"--threads {args.threads}"]
    if args.no_prefetch:
        extra_common.append("--no-prefetch")

    dev_info = collect_device_info(args.adb, serial)
    print(f"[Pixel] {dev_info.get('model')} ({dev_info.get('device')}) Android {dev_info.get('android')} RAM={dev_info.get('memtotal')}kB", flush=True)

    # Stage prompt files on device
    prompts_dir = f"{DEVICE_BENCH_DIR}/prompts"
    shell(args.adb, serial, f"mkdir -p {prompts_dir} {DEVICE_BENCH_DIR}/kv_cache")
    push_text_file(args.adb, serial, PROMPT_A, f"{prompts_dir}/prompt_A.txt")
    push_text_file(args.adb, serial, PROMPT_B, f"{prompts_dir}/prompt_B.txt")
    push_text_file(args.adb, serial, PROMPT_C, f"{prompts_dir}/prompt_C.txt")
    push_text_file(args.adb, serial, PROMPT_D, f"{prompts_dir}/prompt_D.txt")
    push_text_file(args.adb, serial, PROMPT_E, f"{prompts_dir}/prompt_E.txt")
    push_text_file(args.adb, serial, json.dumps(MULTI_TURN_F), f"{prompts_dir}/turns_F.json")
    push_text_file(args.adb, serial, PROMPT_G, f"{prompts_dir}/prompt_G.txt")

    workloads = [w.strip().upper() for w in args.workloads.split(",") if w.strip()]
    out_path = out_dir / f"{args.model_id}.json"
    if args.merge and out_path.is_file():
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        results.setdefault("workloads", {})
    else:
        results: dict = {
            "model_id": args.model_id,
            "remote_model": args.remote_model,
            "threads": args.threads,
            "env_vars": env_vars,
            "no_prefetch": args.no_prefetch,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device_info": dev_info,
            "workloads": {},
        }

    for wl in workloads:
        print(f"\n=== [{args.model_id}] Workload {wl} ===", flush=True)
        if wl == "SWEEP":
            sweep_res = {}
            for th in (2, 4, 6, 8):
                print(f"  [SWEEP] threads={th}...", flush=True)
                r = run_device_real_bench(
                    args.adb,
                    serial,
                    args.remote_model,
                    [f"--threads {th}", f"--prompt-file {prompts_dir}/prompt_A.txt", "--ctx 2048", "--max-tokens 96", "--warmup 1", "--reps 2"]
                    + (["--no-prefetch"] if args.no_prefetch else []),
                    env_vars=env_vars,
                    timeout=600,
                )
                agg = aggregate_runs(r["bench_output"]["runs"])
                sweep_res[str(th)] = {"summary": agg, "raw": r}
                print(
                    f"    th={th}: load={r['bench_output']['model']['load_time_ms']:.1f}ms "
                    f"prefill={agg['prefill_tps']['median']:.2f} t/s decode={agg['decode_tps']['median']:.2f} t/s "
                    f"pss_peak={((r['memory'].get('pss') or {}).get('peak_kb') or 0)/1024:.1f} MB",
                    flush=True,
                )
            results["workloads"]["SWEEP"] = sweep_res
        elif wl == "A":
            # Fresh-process load + warm-process load check
            r_fresh = run_device_real_bench(
                args.adb,
                serial,
                args.remote_model,
                extra_common + [f"--prompt-file {prompts_dir}/prompt_A.txt", "--ctx 2048", "--max-tokens 128", f"--warmup {args.warmup}", f"--reps {args.reps}"],
                env_vars=env_vars,
                timeout=600,
            )
            r_warm_load = run_device_real_bench(
                args.adb,
                serial,
                args.remote_model,
                extra_common + [f"--prompt-file {prompts_dir}/prompt_A.txt", "--ctx 2048", "--max-tokens 8", "--warmup 0", "--reps 1"],
                env_vars=env_vars,
                timeout=300,
            )
            agg = aggregate_runs(r_fresh["bench_output"]["runs"])
            results["workloads"]["A"] = {
                "summary": agg,
                "fresh_process_load_ms": r_fresh["bench_output"]["model"]["load_time_ms"],
                "warm_process_load_ms": r_warm_load["bench_output"]["model"]["load_time_ms"],
                "raw": r_fresh,
                "warm_load_raw": r_warm_load,
            }
            print(
                f"  [A] fresh_load={r_fresh['bench_output']['model']['load_time_ms']:.1f}ms "
                f"warm_load={r_warm_load['bench_output']['model']['load_time_ms']:.1f}ms "
                f"ttft={agg['ttft_ms']['median']:.1f}ms prefill={agg['prefill_tps']['median']:.2f} t/s "
                f"decode={agg['decode_tps']['median']:.2f} t/s",
                flush=True,
            )
        elif wl == "B":
            r = run_device_real_bench(
                args.adb,
                serial,
                args.remote_model,
                extra_common + [f"--prompt-file {prompts_dir}/prompt_B.txt", "--ctx 2048", "--max-tokens 256", f"--warmup {args.warmup}", f"--reps {args.reps}"],
                env_vars=env_vars,
                timeout=900,
            )
            agg = aggregate_runs(r["bench_output"]["runs"])
            results["workloads"]["B"] = {"summary": agg, "raw": r}
            print(
                f"  [B] prompt={agg['prompt_tokens']} ttft={agg['ttft_ms']['median']:.1f}ms "
                f"prefill={agg['prefill_tps']['median']:.2f} t/s decode={agg['decode_tps']['median']:.2f} t/s",
                flush=True,
            )
        elif wl == "C":
            r = run_device_real_bench(
                args.adb,
                serial,
                args.remote_model,
                extra_common + [f"--prompt-file {prompts_dir}/prompt_C.txt", "--ctx 3072", "--max-tokens 256", f"--warmup {args.warmup}", f"--reps {args.reps}"],
                env_vars=env_vars,
                timeout=2400,
            )
            agg = aggregate_runs(r["bench_output"]["runs"])
            results["workloads"]["C"] = {"summary": agg, "raw": r}
            print(
                f"  [C] prompt={agg['prompt_tokens']} ttft={agg['ttft_ms']['median']:.1f}ms "
                f"prefill={agg['prefill_tps']['median']:.2f} t/s decode={agg['decode_tps']['median']:.2f} t/s",
                flush=True,
            )
        elif wl == "D":
            d_reps = args.long_reps if args.long_reps is not None else args.reps
            r = run_device_real_bench(
                args.adb,
                serial,
                args.remote_model,
                extra_common + [f"--prompt-file {prompts_dir}/prompt_D.txt", "--ctx 5120", "--max-tokens 256", f"--warmup {args.warmup}", f"--reps {d_reps}"],
                env_vars=env_vars,
                timeout=3600,
            )
            agg = aggregate_runs(r["bench_output"]["runs"])
            results["workloads"]["D"] = {"summary": agg, "raw": r}
            print(
                f"  [D] prompt={agg['prompt_tokens']} ttft={agg['ttft_ms']['median']:.1f}ms "
                f"prefill={agg['prefill_tps']['median']:.2f} t/s decode={agg['decode_tps']['median']:.2f} t/s",
                flush=True,
            )
        elif wl == "F":
            r = run_device_real_bench(
                args.adb,
                serial,
                args.remote_model,
                extra_common + [f"--turns-file {prompts_dir}/turns_F.json", "--ctx 4096", "--max-tokens 128"],
                env_vars=env_vars,
                timeout=900,
            )
            results["workloads"]["F"] = {"raw": r}
            for i, turn in enumerate(r["bench_output"]["turns"], 1):
                print(
                    f"  [F turn {i}] prompt={turn['prompt_tokens']} cached={turn['cached_prefix_tokens']} "
                    f"eval={turn['evaluated_prompt_tokens']} ttft={turn['ttft_ms']:.1f}ms decode={turn['decode_tps']:.2f} t/s",
                    flush=True,
                )
        elif wl == "G":
            kv_dir = f"{DEVICE_BENCH_DIR}/kv_cache/{args.model_id}"
            shell(args.adb, serial, f"rm -rf {kv_dir} && mkdir -p {kv_dir}")
            sys_g_quoted = SYSTEM_G.replace("'", "'\"'\"'")
            r_save = run_device_real_bench(
                args.adb,
                serial,
                args.remote_model,
                extra_common + [f"--system '{sys_g_quoted}'", f"--prompt-file {prompts_dir}/prompt_G.txt", "--ctx 2048", "--max-tokens 96", "--warmup 0", "--reps 1", f"--kv-cache-dir {kv_dir}"],
                env_vars=env_vars,
                timeout=600,
            )
            r_restore = run_device_real_bench(
                args.adb,
                serial,
                args.remote_model,
                extra_common + [f"--system '{sys_g_quoted}'", f"--prompt-file {prompts_dir}/prompt_G.txt", "--ctx 2048", "--max-tokens 96", "--warmup 0", "--reps 1", f"--kv-cache-dir {kv_dir}"],
                env_vars=env_vars,
                timeout=600,
            )
            out1 = r_save["bench_output"]["runs"][0]["output_text"]
            out2 = r_restore["bench_output"]["runs"][0]["output_text"]
            ttft1 = r_save["bench_output"]["runs"][0]["ttft_ms"]
            ttft2 = r_restore["bench_output"]["runs"][0]["ttft_ms"]
            restored_toks = r_restore["bench_output"].get("restored_disk_kv_tokens", 0)
            results["workloads"]["G"] = {
                "restored_disk_kv_tokens": restored_toks,
                "save_ttft_ms": ttft1,
                "restore_ttft_ms": ttft2,
                "ttft_speedup_x": round(ttft1 / max(ttft2, 0.1), 2),
                "output_exact_match": out1 == out2,
                "save_raw": r_save,
                "restore_raw": r_restore,
            }
            print(
                f"  [G] restored_toks={restored_toks} save_ttft={ttft1:.1f}ms -> restore_ttft={ttft2:.1f}ms "
                f"({ttft1 / max(ttft2, 0.1):.2f}x) exact_match={out1 == out2}",
                flush=True,
            )
        elif wl == "E":
            wait_for_thermal_cooldown(args.adb, serial, target_c=args.cooldown_temp, max_wait_s=90)
            r = run_device_real_bench(
                args.adb,
                serial,
                args.remote_model,
                extra_common + [
                    f"--prompt-file {prompts_dir}/prompt_E.txt",
                    "--ctx 4096",
                    "--max-tokens 256",
                    f"--sustained-secs {args.sustained_secs}",
                ],
                env_vars=env_vars,
                timeout=args.sustained_secs + 300,
                poll_telemetry_interval=15.0,
            )
            sust = r["bench_output"]["sustained"]
            results["workloads"]["E"] = {"summary": sust, "raw": r}
            print(
                f"  [E] {sust['duration_sec']:.1f}s total_tok={sust['total_generated_tokens']} "
                f"init={sust['initial_decode_tps']:.2f} t/s stab={sust['stabilized_decode_tps']:.2f} t/s "
                f"max={sust['max_decode_tps']:.2f} t/s deg={sust['degradation_pct']:.1f}% "
                f"temp={r['telemetry_pre'].get('battery_temp_c')}->{r['telemetry_post'].get('battery_temp_c')}C",
                flush=True,
            )

        # Save incremental checkpoint after every workload
        out_path = out_dir / f"{args.model_id}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"  [saved] {out_path}", flush=True)

    print(f"\nDONE: {args.model_id} -> {out_dir / (args.model_id + '.json')}", flush=True)


if __name__ == "__main__":
    main()
