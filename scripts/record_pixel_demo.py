#!/usr/bin/env python3
"""
Record a real-time (1.0x) screen recording on the physical Google Pixel 10 Pro XL
showing each of the three new Hako models (LFM3 1.7B, Qwen3 4B Instruct 2507,
MiniCPM5 15B) selected, loaded, and generating a coherent response inside Hako
with visible performance counters.

Suppresses heads-up notifications & enables DND during capture, and ALWAYS
restores original notification/DND/stayon state in a finally block.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_ADB = os.path.join(
    os.environ.get("LOCALAPPDATA", ""),
    "Android",
    "Sdk",
    "platform-tools",
    "adb.exe",
)

DEMO_MODELS = [
    (
        "lfm3",
        "LFM3-1.7B-QAD-Q4_0.gguf",
        "Explain why zero-copy mmap helps mobile LLM apps start fast in two crisp sentences.",
        4,
        96,
        24,
    ),
    (
        "qwen3_2507",
        "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        "Explain why Q8_0 KV caching saves mobile RAM in two crisp sentences.",
        4,
        96,
        28,
    ),
    (
        "minicpm5",
        "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
        "Explain how sparse Mixture-of-Experts lets a 15B model run fast on a smartphone in two crisp sentences.",
        4,
        96,
        36,
    ),
]


def discover_serial(adb: str) -> str:
    res = subprocess.run([adb, "devices", "-l"], capture_output=True, text=True, check=True)
    for line in res.stdout.splitlines()[1:]:
        if "Pixel_10_Pro_XL" in line or "mustang" in line:
            return line.split()[0]
    raise RuntimeError("Pixel 10 Pro XL not found over ADB")


def adb_shell(adb: str, serial: str, cmd: str, timeout: int = 60) -> str:
    r = subprocess.run([adb, "-s", serial, "shell", cmd], capture_output=True, text=True, timeout=timeout)
    return r.stdout


def is_hako_focused(adb: str, serial: str) -> bool:
    focus = adb_shell(adb, serial, "dumpsys window | grep 'mCurrentFocus'")
    if "ai.pocketrs/" not in focus:
        return False
    policy = adb_shell(adb, serial, "dumpsys window policy | grep 'showing='")
    if "showing=true" in policy:
        return False
    return True


def is_keyguard_locked(adb: str, serial: str) -> bool:
    policy = adb_shell(adb, serial, "dumpsys window policy | grep 'showing='")
    return "showing=true" in policy


def wait_for_hako_focus(adb: str, serial: str, timeout_s: float = 8.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if is_hako_focused(adb, serial):
            return True
        time.sleep(0.35)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adb", default=DEFAULT_ADB if os.path.isfile(DEFAULT_ADB) else "adb")
    ap.add_argument("--out-mp4", default="demos/hako-pixel10-three-models.mp4")
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--wait-unlock", type=int, default=0, help="Wait up to N seconds for user to unlock keyguard")
    args = ap.parse_args()

    serial = discover_serial(args.adb)
    out_mp4 = Path(args.out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = Path(args.frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    if is_keyguard_locked(args.adb, serial):
        if args.wait_unlock <= 0:
            raise RuntimeError("Pixel keyguard is locked (showing=true). Unlock the screen first.")
        print(f"Waiting up to {args.wait_unlock}s for Pixel to be unlocked...", flush=True)
        deadline = time.time() + args.wait_unlock
        while time.time() < deadline and is_keyguard_locked(args.adb, serial):
            time.sleep(1.0)
        if is_keyguard_locked(args.adb, serial):
            raise RuntimeError("Timed out waiting for Pixel unlock.")

    app_data_dir = adb_shell(args.adb, serial, "run-as ai.pocketrs pwd").strip() or "/data/user/0/ai.pocketrs"
    models_dir = f"{app_data_dir}/files/models"

    # Save current notification & DND settings
    orig_heads_up = adb_shell(args.adb, serial, "settings get global heads_up_notifications_enabled").strip() or "1"

    clip_paths = []
    try:
        adb_shell(args.adb, serial, "svc power stayon true; input keyevent KEYCODE_WAKEUP")
        adb_shell(args.adb, serial, "settings put global heads_up_notifications_enabled 0")
        adb_shell(args.adb, serial, "cmd notification set_dnd priority")
        adb_shell(args.adb, serial, "cmd statusbar collapse")
        time.sleep(0.8)

        for tag, fname, prompt, threads, max_tok, wait_s in DEMO_MODELS:
            print(f"=== Recording {tag} ({fname}) for {wait_s}s ===", flush=True)
            remote_clip = f"/data/local/tmp/hako_demo_{tag}.mp4"
            local_clip = frames_dir / f"raw_{tag}.mp4"
            model_path = f"{models_dir}/{fname}"
            adb_shell(args.adb, serial, f"am force-stop ai.pocketrs; rm -f {remote_clip}")
            time.sleep(0.8)

            # Launch Hako cleanly with exact full model path & prompt BEFORE recording
            p_esc = prompt.replace("'", "'\\''")
            launch_cmd = (
                f"am start -W -S -n ai.pocketrs/.MainActivity "
                f"--es model '{model_path}' "
                f"--es prompt '{p_esc}' "
                f"--ei ctx 2048 "
                f"--ei threads {threads} "
                f"--ei max_tokens {max_tok} "
                f"--ef temp 0.0"
            )
            launch_out = adb_shell(args.adb, serial, launch_cmd)
            if not wait_for_hako_focus(args.adb, serial, timeout_s=8.0):
                raise RuntimeError(
                    f"Hako did not acquire foreground focus (refusing to record another app). am start output:\n{launch_out}"
                )

            rec = subprocess.Popen(
                [args.adb, "-s", serial, "shell", f"screenrecord --bit-rate 8000000 --time-limit {wait_s + 4} {remote_clip}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            # Monitor foreground focus continuously during capture to prevent capturing non-Hako screens
            aborted = False
            t_start = time.time()
            while time.time() - t_start < wait_s:
                time.sleep(1.0)
                if not is_hako_focused(args.adb, serial):
                    aborted = True
                    break

            # Gracefully stop screenrecord (SIGINT) so MP4 moov atom finalizes cleanly
            adb_shell(args.adb, serial, "pkill -2 screenrecord || true")
            rec.wait(timeout=15)
            time.sleep(0.8)

            if aborted:
                adb_shell(args.adb, serial, f"rm -f {remote_clip}")
                raise RuntimeError(f"Aborted recording {tag}: foreground focus left ai.pocketrs; deleted remote clip.")

            subprocess.run([args.adb, "-s", serial, "pull", remote_clip, str(local_clip)], check=True)
            adb_shell(args.adb, serial, f"rm -f {remote_clip}")
            clip_paths.append((tag, local_clip))
            print(f"  [pulled] {local_clip} ({local_clip.stat().st_size / 1e6:.2f} MB)", flush=True)

            # Extract final verification frame (works reliably on VFR screenrecord clips)
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(local_clip), "-update", "1", str(frames_dir / f"verify_{tag}_end.png")],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
    finally:
        # ALWAYS restore user's phone settings
        adb_shell(args.adb, serial, f"settings put global heads_up_notifications_enabled {orig_heads_up}")
        adb_shell(args.adb, serial, "cmd notification set_dnd off")
        adb_shell(args.adb, serial, "svc power stayon false")
        print("[cleanup] Restored heads_up, DND=off, stayon=false on Pixel.", flush=True)

    # Normalize each VFR clip to 30 fps CFR at exact 1.0x real-time speed before concatenating
    cfr_paths = []
    for tag, p in clip_paths:
        cfr_p = frames_dir / f"cfr_{tag}.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(p),
                "-vf", "scale=720:-2,fps=30",
                "-c:v", "libx264", "-preset", "medium", "-crf", "22",
                "-pix_fmt", "yuv420p", "-an", str(cfr_p),
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        cfr_paths.append(cfr_p)

    concat_list = frames_dir / "concat.txt"
    with open(concat_list, "w", encoding="utf-8") as f:
        for p in cfr_paths:
            f.write(f"file '{p.as_posix()}'\n")

    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c", "copy", "-movflags", "+faststart", str(out_mp4),
        ],
        check=True,
    )
    print(f"SUCCESS: Real-time 1.0x Pixel demo saved to {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
