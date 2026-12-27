#!/usr/bin/env python3
"""
13-category real-world objective quality evaluation suite for Hako models.

Runs identical greedy prompts through Hako's native pure-Rust `pocket real-bench`
binary, saves all raw prompts and full model outputs under benchmarks/pixel10-pro-xl/quality/,
and grades objectively using json.loads, rustc compilation+execution, python execution,
exact math/extraction checks, and n-gram repetition metrics.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TESTS = [
    {
        "id": "01_general_conversation",
        "category": "General conversation",
        "max_tokens": 160,
        "prompt": "A friend asks why smartphones get noticeably warmer when recording 4K video outdoors on a sunny day. Give a clear, friendly, scientifically accurate explanation in 3-4 sentences.",
    },
    {
        "id": "02_instruction_following",
        "category": "Instruction following",
        "max_tokens": 160,
        "prompt": (
            "Follow these exact rules:\n"
            "1. Output exactly 3 bullet points, each starting with '- '.\n"
            "2. Every bullet must contain between 5 and 12 words.\n"
            "3. Include the exact word 'latency' in bullet 2.\n"
            "4. Do not include any introduction, title, or concluding sentence.\n"
            "Topic: advantages of running AI models locally on a phone."
        ),
    },
    {
        "id": "03_json_schema",
        "category": "JSON schema adherence",
        "max_tokens": 220,
        "prompt": (
            "Return ONLY a valid JSON object (no markdown fences, no commentary) matching this exact schema:\n"
            "{\n"
            '  "device": string (must be "Pixel 10 Pro XL"),\n'
            '  "ram_gb": integer (must be 16),\n'
            '  "offline_capable": boolean (must be true),\n'
            '  "models": array of exactly 3 strings: ["MiniCPM5 15B", "LFM3 1.7B", "Qwen3 4B Instruct 2507"]\n'
            "}"
        ),
    },
    {
        "id": "04_rust_codegen",
        "category": "Rust code generation",
        "max_tokens": 320,
        "prompt": (
            "Write a complete, standalone Rust function with signature `pub fn merge_intervals(mut intervals: Vec<(i32, i32)>) -> Vec<(i32, i32)>` "
            "that sorts and merges all overlapping or adjacent closed intervals (e.g. (1,3) and (3,5) merge to (1,5)). "
            "Handle empty input cleanly. Put the Rust code inside a single ```rust code block."
        ),
    },
    {
        "id": "05_python_codegen",
        "category": "Python code generation",
        "max_tokens": 300,
        "prompt": (
            "Write a Python function `def rle_encode(s: str) -> str:` that performs run-length encoding "
            "where each maximal run of identical characters is encoded as `<char><count>` (e.g. 'aaabbc' -> 'a3b2c1', '' -> ''). "
            "Put the Python code inside a single ```python code block."
        ),
    },
    {
        "id": "06_debugging",
        "category": "Debugging",
        "max_tokens": 320,
        "prompt": (
            "The following Python binary search has two bugs that cause infinite loops or missed targets on some inputs:\n"
            "```python\n"
            "def binary_search(nums, target):\n"
            "    lo, hi = 0, len(nums)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        elif nums[mid] < target:\n"
            "            lo = mid\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
            "```\n"
            "Briefly state the two bugs and provide the corrected `binary_search(nums, target)` function inside a ```python code block."
        ),
    },
    {
        "id": "07_math_reasoning",
        "category": "Mathematical reasoning",
        "max_tokens": 256,
        "prompt": (
            "A mobile inference engine processes a prompt of 512 tokens at 64 tokens/second, "
            "then generates 192 output tokens at 24 tokens/second. "
            "How many total seconds does the entire request take? "
            "And if a kernel optimization doubles prefill speed to 128 tokens/second while increasing decode speed by 25% to 30 tokens/second, "
            "what is the new total time in seconds (exact decimal)? Show your steps and end with `FINAL: <t1>, <t2>`."
        ),
    },
    {
        "id": "08_summarization",
        "category": "Document summarization",
        "max_tokens": 200,
        "prompt": (
            "Summarize the following technical release note in 2 sentences (under 65 words total), preserving all key quantitative claims:\n\n"
            "\"Version 0.5 of Hako introduces three native pure-Rust architectures without external C++ runtimes. "
            "Its Q8_0 KV-cache compression cuts attention memory by 50% compared to F16 while keeping cosine similarity above 0.9999. "
            "On-device prefix snapshots persist system prompts to local storage, eliminating up to 85% of time-to-first-token latency after app restarts, "
            "and all inference runs strictly offline with zero telemetry.\""
        ),
    },
    {
        "id": "09_info_extraction",
        "category": "Information extraction",
        "max_tokens": 180,
        "prompt": (
            "Extract the fields below from this incident report as a JSON object with keys `incident_id`, `affected_service`, `root_cause`, and `downtime_minutes` (integer):\n\n"
            "\"On 2026-11-14 at 03:12 UTC, incident INC-4821 triggered PagerDuty alerts for the ModelCatalog CDN. "
            "Traffic returned to normal at 03:39 UTC (27 minutes later) after engineers rolled back a malformed TLS certificate chain that broke Android client handshakes.\""
        ),
    },
    {
        "id": "10_ja_to_en_translation",
        "category": "Japanese-to-English translation",
        "max_tokens": 200,
        "prompt": (
            "Translate the following Japanese passage into natural, accurate English:\n\n"
            "「最新のスマートフォン向け推論エンジンは、外部ライブラリに依存せず純粋なRustのみで実装されており、"
            "メモリマップ技術を用いることで数ギガバイトのモデルを1秒未満で読み込み、完全にオフライン環境で高速な応答を実現します。」"
        ),
    },
    {
        "id": "11_long_context_retrieval",
        "category": "Long-context information retrieval",
        "max_tokens": 128,
        "ctx": 3072,
        "prompt": (
            "Read the operational archive carefully and answer the question at the end.\n\n"
            + "".join(
                (
                    f"[Log {i:03d}] Emergency vault override code is VERMILION-7319, authorized by Dr. Kenji Sato for Lab 4B.\n"
                    if i == 38
                    else f"[Log {i:03d}] Routine calibration on rack {(i % 9) + 1} completed with voltage drift {0.01 * (i % 7):.2f} V and fan speed {2100 + (i * 41) % 600} RPM.\n"
                )
                for i in range(1, 68)
            )
            + "\nQuestion: What is the exact emergency vault override code, who authorized it, and for which lab?"
        ),
    },
    {
        "id": "12_multi_turn_memory",
        "category": "Multi-turn memory",
        "max_tokens": 128,
        "turns": [
            "My favorite programming language is Rust, my project is named Hako, and my secret test token is QUARTZ-404. Acknowledge briefly.",
            "Give one sentence explaining why memory safety matters in systems programming.",
            "Without asking me to repeat anything, state my project name, my favorite programming language, and my secret test token.",
        ],
    },
    {
        "id": "13_repetition_check",
        "category": "Repetition & degeneration check",
        "max_tokens": 256,
        "prompt": (
            "Write a detailed, non-repetitive explanation of how attention mechanisms, "
            "rotary positional embeddings (RoPE), and mixture-of-experts (MoE) layers work together "
            "in modern sparse language models. Write 3 distinct paragraphs."
        ),
    },
]


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.strip()


def extract_code_block(text: str, lang: str) -> str:
    m = re.search(rf"```{lang}\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    return text.strip()


def extract_json(text: str) -> str:
    cleaned = strip_thinking(text)
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.S | re.I)
    if m:
        return m.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def grade_test(test_id: str, raw_text: str) -> tuple[bool, str]:
    ans = strip_thinking(raw_text)
    low = ans.lower()
    if not ans:
        return False, "empty output"

    if test_id == "01_general_conversation":
        has_heat = any(k in low for k in ("processor", "cpu", "gpu", "chip", "sensor", "encode", "encoding", "battery"))
        has_sun = any(k in low for k in ("sun", "ambient", "bright", "screen", "display", "dissipat"))
        sents = [s for s in re.split(r"[.!?]+", ans) if s.strip()]
        ok = has_heat and has_sun and 2 <= len(sents) <= 6
        return ok, f"sentences={len(sents)} heat_ref={has_heat} sun_ref={has_sun}"

    if test_id == "02_instruction_following":
        lines = [l.strip() for l in ans.splitlines() if l.strip()]
        if len(lines) != 3:
            return False, f"expected 3 bullets, got {len(lines)}"
        if not all(l.startswith("- ") for l in lines):
            return False, "not all lines start with '- '"
        wc = [len(l[2:].split()) for l in lines]
        wc_ok = all(5 <= w <= 12 for w in wc)
        lat_ok = "latency" in lines[1].lower()
        return (wc_ok and lat_ok), f"word_counts={wc} latency_in_b2={lat_ok}"

    if test_id == "03_json_schema":
        try:
            obj = json.loads(extract_json(raw_text))
        except Exception as e:
            return False, f"invalid JSON: {e}"
        ok = (
            obj.get("device") == "Pixel 10 Pro XL"
            and obj.get("ram_gb") == 16
            and obj.get("offline_capable") is True
            and obj.get("models") == ["MiniCPM5 15B", "LFM3 1.7B", "Qwen3 4B Instruct 2507"]
            and set(obj.keys()) == {"device", "ram_gb", "offline_capable", "models"}
        )
        return ok, f"parsed={obj}"

    if test_id == "04_rust_codegen":
        code = extract_code_block(ans, "rust")
        harness = (
            code
            + "\nfn main() {\n"
            "  assert_eq!(merge_intervals(vec![]), vec![]);\n"
            "  assert_eq!(merge_intervals(vec![(1,3),(3,5),(8,10),(2,4)]), vec![(1,5),(8,10)]);\n"
            "  assert_eq!(merge_intervals(vec![(5,6),(1,2)]), vec![(1,2),(5,6)]);\n"
            "  assert_eq!(merge_intervals(vec![(1,10),(2,3),(4,5)]), vec![(1,10)]);\n"
            "  println!(\"RUST_OK\");\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory() as td:
            rs = os.path.join(td, "test.rs")
            exe = os.path.join(td, "test.exe" if os.name == "nt" else "test")
            with open(rs, "w", encoding="utf-8") as f:
                f.write(harness)
            c = subprocess.run(["rustc", rs, "-o", exe], capture_output=True, text=True, timeout=30)
            if c.returncode != 0:
                return False, f"rustc compile error: {c.stderr.strip()[:240]}"
            r = subprocess.run([exe], capture_output=True, text=True, timeout=10)
            ok = r.returncode == 0 and "RUST_OK" in r.stdout
            return ok, f"rustc+run rc={r.returncode} out={r.stdout.strip()}"

    if test_id == "05_python_codegen":
        code = extract_code_block(ans, "python")
        harness = (
            code
            + "\nassert rle_encode('') == ''\n"
            "assert rle_encode('a') == 'a1'\n"
            "assert rle_encode('aaabbc') == 'a3b2c1'\n"
            "assert rle_encode('abbcccdddda') == 'a1b2c3d4a1'\n"
            "print('PY_OK')\n"
        )
        r = subprocess.run([sys.executable, "-c", harness], capture_output=True, text=True, timeout=10)
        ok = r.returncode == 0 and "PY_OK" in r.stdout
        return ok, f"py rc={r.returncode} out={r.stdout.strip()} err={r.stderr.strip()[:180]}"

    if test_id == "06_debugging":
        code = extract_code_block(ans, "python")
        harness = (
            code
            + "\nfor arr in [[], [1], [1,3], [1,3,5,7,9], [2,4,6,8]]:\n"
            "  for x in range(0, 11):\n"
            "    exp = arr.index(x) if x in arr else -1\n"
            "    got = binary_search(arr, x)\n"
            "    assert got == exp, f'arr={arr} x={x} got={got} exp={exp}'\n"
            "print('DBG_OK')\n"
        )
        r = subprocess.run([sys.executable, "-c", harness], capture_output=True, text=True, timeout=10)
        ok = r.returncode == 0 and "DBG_OK" in r.stdout
        return ok, f"dbg rc={r.returncode} out={r.stdout.strip()} err={r.stderr.strip()[:180]}"

    if test_id == "07_math_reasoning":
        # t1 = 512/64 + 192/24 = 8 + 8 = 16; t2 = 512/128 + 192/30 = 4 + 6.4 = 10.4
        has_16 = bool(re.search(r"\b16(?:\.0+)?\b", ans))
        has_104 = "10.4" in ans
        return (has_16 and has_104), f"has_16={has_16} has_10.4={has_104}"

    if test_id == "08_summarization":
        wc = len(ans.split())
        has_rust = "rust" in low
        has_50 = "50%" in ans or "half" in low
        has_85 = "85%" in ans
        has_offline = "offline" in low
        ok = wc <= 80 and has_rust and has_50 and has_85 and has_offline
        return ok, f"words={wc} rust={has_rust} 50%={has_50} 85%={has_85} offline={has_offline}"

    if test_id == "09_info_extraction":
        try:
            obj = json.loads(extract_json(raw_text))
        except Exception as e:
            return False, f"invalid JSON: {e}"
        ok = (
            obj.get("incident_id") == "INC-4821"
            and "modelcatalog" in str(obj.get("affected_service", "")).lower()
            and ("tls" in str(obj.get("root_cause", "")).lower() or "certificate" in str(obj.get("root_cause", "")).lower())
            and obj.get("downtime_minutes") == 27
        )
        return ok, f"parsed={obj}"

    if test_id == "10_ja_to_en_translation":
        checks = {
            "rust": "rust" in low,
            "mmap": any(k in low for k in ("memory-map", "memory map", "mmap")),
            "under_1s": any(k in low for k in ("less than 1 second", "under 1 second", "under a second", "under one second", "less than one second", "less than a second", "sub-second", "within a second")),
            "offline": "offline" in low,
            "no_ext_lib": any(k in low for k in ("external", "without", "independent", "no dependencies", "rely")),
        }
        ok = all(checks.values())
        return ok, f"checks={checks}"

    if test_id == "11_long_context_retrieval":
        ok = "vermilion-7319" in low and "kenji sato" in low and "4b" in low
        return ok, f"code={'vermilion-7319' in low} auth={'kenji sato' in low} lab={'4b' in low}"

    if test_id == "12_multi_turn_memory":
        ok = "hako" in low and "rust" in low and "quartz-404" in low
        return ok, f"hako={'hako' in low} rust={'rust' in low} token={'quartz-404' in low}"

    if test_id == "13_repetition_check":
        words = re.findall(r"[a-zA-Z0-9]+", low)
        if len(words) < 60:
            return False, f"too short ({len(words)} words)"
        ngrams = [tuple(words[i : i + 5]) for i in range(len(words) - 4)]
        uniq_ratio = len(set(ngrams)) / max(len(ngrams), 1)
        ok = uniq_ratio >= 0.90
        return ok, f"words={len(words)} unique_5gram_ratio={uniq_ratio:.3f}"

    return False, "unknown test"


def run_pocket(pocket_bin: str, model_path: str, test: dict, threads: int, extra_env: dict[str, str]) -> dict:
    env = os.environ.copy()
    env.update(extra_env)
    with tempfile.TemporaryDirectory() as td:
        out_json = os.path.join(td, "out.json")
        cmd = [
            pocket_bin,
            "real-bench",
            model_path,
            "--threads",
            str(threads),
            "--ctx",
            str(test.get("ctx", 2048)),
            "--max-tokens",
            str(test["max_tokens"]),
            "--warmup",
            "0",
            "--reps",
            "1",
            "--out-json",
            out_json,
        ]
        if "turns" in test:
            tf = os.path.join(td, "turns.json")
            with open(tf, "w", encoding="utf-8", newline="\n") as f:
                json.dump(test["turns"], f)
            cmd += ["--turns-file", tf]
        else:
            pf = os.path.join(td, "prompt.txt")
            with open(pf, "w", encoding="utf-8", newline="\n") as f:
                f.write(test["prompt"])
            cmd += ["--prompt-file", pf]

        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        if res.returncode != 0:
            raise RuntimeError(f"pocket failed on {test['id']}: {res.stderr}")
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "turns" in test:
            final_turn = data["turns"][-1]
            return {
                "raw_output": final_turn["output_text"],
                "all_turns": [t["output_text"] for t in data["turns"]],
                "prompt_tokens": final_turn["prompt_tokens"],
                "generated_tokens": final_turn["generated_tokens"],
                "ttft_ms": final_turn["ttft_ms"],
                "ttvat_ms": final_turn.get("ttvat_ms"),
                "decode_tps": final_turn["decode_tps"],
            }
        run0 = data["runs"][0]
        return {
            "raw_output": run0["output_text"],
            "prompt_tokens": run0["prompt_tokens"],
            "generated_tokens": run0["generated_tokens"],
            "ttft_ms": run0["ttft_ms"],
            "ttvat_ms": run0.get("ttvat_ms"),
            "decode_tps": run0["decode_tps"],
        }


def main():
    ap = argparse.ArgumentParser(description="Hako 13-task objective quality evaluation")
    ap.add_argument("--pocket", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out-file", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()

    extra_env = {}
    for item in args.env:
        if "=" in item:
            k, v = item.split("=", 1)
            extra_env[k] = v

    results = []
    passed = 0
    for t in TESTS:
        t0 = time.monotonic()
        run = run_pocket(args.pocket, args.model_path, t, args.threads, extra_env)
        ok, detail = grade_test(t["id"], run["raw_output"])
        if ok:
            passed += 1
        dt = time.monotonic() - t0
        status = "PASS" if ok else "FAIL"
        print(f"[{args.model_id}] {t['id']:28s} -> {status} ({dt:.1f}s) | {detail}", flush=True)
        results.append(
            {
                "id": t["id"],
                "category": t["category"],
                "prompt": t.get("prompt") or t.get("turns"),
                "passed": ok,
                "grade_detail": detail,
                **run,
            }
        )

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_id": args.model_id,
        "model_path": args.model_path,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passed": passed,
        "total": len(TESTS),
        "score_pct": round(100.0 * passed / len(TESTS), 1),
        "tests": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[{args.model_id}] QUALITY SCORE: {passed}/{len(TESTS)} ({summary['score_pct']}%) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
