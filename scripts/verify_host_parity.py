#!/usr/bin/env python3
"""
Host-side real-GGUF correctness verification suite for Hako's three new models.

Verifies on the actual SHA-256-validated GGUF checkpoints:
  1. Multi-thread determinism (1T vs 4T vs 8T greedy output identity)
  2. Disk prefix-cache save/restore parity across fresh processes (incl. LFM3 short-conv state)
  3. LFM3-1.7B base vs LFM3-1.7B + DFlash-2 lossless greedy parity
  4. MiniCPM5-15B non-thinking vs thinking (`POCKET_THINK=1`) mode switching
  5. Qwen3-4B-Instruct-2507 direct non-thinking vs original Qwen3-4B TTVAT comparison
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POCKET = ROOT / "target" / "release" / ("pocket.exe" if os.name == "nt" else "pocket")
MODELS = ROOT / "models"
OUT = ROOT / "benchmarks" / "pixel10-pro-xl" / "correctness_host.json"

PROMPT = "State the time complexity of binary search on a sorted array of n elements in one concise sentence."


def run_once(model_file: str, threads: int, max_tokens: int = 48, extra_env: dict | None = None, kv_dir: str | None = None) -> dict:
    env = os.environ.copy()
    env.setdefault("POCKET_DFLASH", "0")
    if extra_env:
        env.update(extra_env)
    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "out.json")
        cmd = [
            str(POCKET),
            "real-bench",
            str(MODELS / model_file),
            "--threads",
            str(threads),
            "--ctx",
            "1024",
            "--prompt",
            PROMPT,
            "--max-tokens",
            str(max_tokens),
            "--warmup",
            "0",
            "--reps",
            "1",
            "--out-json",
            out_json,
        ]
        if kv_dir:
            cmd += ["--kv-cache-dir", kv_dir]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
        if res.returncode != 0:
            raise RuntimeError(f"pocket failed ({model_file}, {threads}T): {res.stderr}")
        with open(out_json, "r", encoding="utf-8") as f:
            return json.load(f)


def main():
    report: dict = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": {}}
    all_ok = True

    targets = [
        ("lfm3-1.7b", "LFM3-1.7B-QAD-Q4_0.gguf"),
        ("qwen3-4b-instruct-2507", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
        ("minicpm5-15b", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf"),
    ]

    for mid, fn in targets:
        print(f"=== Verifying {mid} ({fn}) ===", flush=True)
        r1 = run_once(fn, 1)
        r4 = run_once(fn, 4)
        r8 = run_once(fn, 8)
        o1 = r1["runs"][0]["output_text"]
        o4 = r4["runs"][0]["output_text"]
        o8 = r8["runs"][0]["output_text"]
        det_ok = (o1 == o4 == o8) and len(o1.strip()) >= 4
        print(f"  [determinism 1T/4T/8T] match={det_ok} text={o4[:90]!r}", flush=True)

        with tempfile.TemporaryDirectory() as kv_dir:
            rsave = run_once(fn, 4, kv_dir=kv_dir)
            rrest = run_once(fn, 4, kv_dir=kv_dir)
            restored_toks = rrest.get("restored_disk_kv_tokens", 0)
            osave = rsave["runs"][0]["output_text"]
            orest = rrest["runs"][0]["output_text"]
            kv_ok = restored_toks > 0 and (osave == orest)
            print(f"  [disk KV save/restore] restored_toks={restored_toks} exact_match={osave == orest}", flush=True)

        report["checks"][mid] = {
            "file": fn,
            "thread_determinism_1_4_8": det_ok,
            "output_4t": o4,
            "disk_kv_restored_tokens": restored_toks,
            "disk_kv_exact_match": kv_ok,
        }
        all_ok = all_ok and det_ok and kv_ok

    # LFM3 base vs DFlash2 lossless parity
    print("=== Verifying LFM3 base vs DFlash2 lossless parity ===", flush=True)
    r_base = run_once("LFM3-1.7B-QAD-Q4_0.gguf", 4, max_tokens=64, extra_env={"POCKET_DFLASH": "0"})
    r_df = run_once(
        "LFM3-1.7B-QAD-Q4_0.gguf",
        4,
        max_tokens=64,
        extra_env={"POCKET_DFLASH": str(MODELS / "LFM3-1.7B-DFlash2-Q4_0.gguf")},
    )
    df_ok = (
        r_df["runs"][0]["speculative_mode"] == "DFlash-2"
        and r_base["runs"][0]["output_text"] == r_df["runs"][0]["output_text"]
    )
    print(f"  [LFM3 DFlash2 lossless] mode={r_df['runs'][0]['speculative_mode']} exact_match={df_ok}", flush=True)
    report["checks"]["lfm3_dflash2_lossless"] = {
        "exact_match": df_ok,
        "speculative_mode": r_df["runs"][0]["speculative_mode"],
        "acceptance_pct": r_df["runs"][0]["speculative_acceptance_pct"],
        "avg_tok_per_step": r_df["runs"][0]["avg_tok_per_step"],
    }
    all_ok = all_ok and df_ok

    # MiniCPM5 thinking vs non-thinking toggle
    print("=== Verifying MiniCPM5 thinking vs non-thinking mode ===", flush=True)
    r_direct = run_once("MiniCPM5-15B-A2.5B-Q4_K_M.gguf", 8, max_tokens=64, extra_env={"POCKET_THINK": "0"})
    r_think = run_once("MiniCPM5-15B-A2.5B-Q4_K_M.gguf", 8, max_tokens=160, extra_env={"POCKET_THINK": "1"})
    o_dir = r_direct["runs"][0]["output_text"]
    o_thk = r_think["runs"][0]["output_text"]
    think_ok = ("<think>" not in o_dir) and ("</think>" in o_thk)
    print(f"  [MiniCPM5 modes] direct_clean={'<think>' not in o_dir} think_has_close={'</think>' in o_thk}", flush=True)
    report["checks"]["minicpm5_thinking_modes"] = {
        "passed": think_ok,
        "direct_output": o_dir,
        "thinking_output": o_thk,
        "direct_ttvat_ms": r_direct["runs"][0]["ttvat_ms"],
        "thinking_ttvat_ms": r_think["runs"][0]["ttvat_ms"],
    }
    all_ok = all_ok and think_ok

    # Qwen3-2507 vs original Qwen3-4B direct-answer check
    print("=== Verifying Qwen3-4B-Instruct-2507 vs original Qwen3-4B ===", flush=True)
    r_2507 = run_once("Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 8, max_tokens=160)
    r_orig = run_once("Qwen3-4B-Q4_K_M.gguf", 8, max_tokens=220)
    q_ok = ("<think>" not in r_2507["runs"][0]["output_text"]) and ("<think>" in r_orig["runs"][0]["output_text"])
    print(
        f"  [Qwen3 comparison] 2507_ttvat={r_2507['runs'][0]['ttvat_ms']:.1f}ms vs orig_ttvat={r_orig['runs'][0]['ttvat_ms']}ms ok={q_ok}",
        flush=True,
    )
    report["checks"]["qwen3_2507_vs_orig"] = {
        "passed": q_ok,
        "qwen3_2507_ttvat_ms": r_2507["runs"][0]["ttvat_ms"],
        "qwen3_orig_ttvat_ms": r_orig["runs"][0]["ttvat_ms"],
        "qwen3_2507_output": r_2507["runs"][0]["output_text"],
        "qwen3_orig_output": r_orig["runs"][0]["output_text"],
    }
    all_ok = all_ok and q_ok

    report["all_passed"] = all_ok
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nALL HOST REAL-GGUF PARITY CHECKS PASSED: {all_ok} -> {OUT}", flush=True)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
