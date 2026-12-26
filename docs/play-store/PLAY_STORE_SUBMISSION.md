# Hako (`io.varien.hako`) — Google Play Store Submission Pack

Everything you need to upload and submit **Hako** to Google Play Console in ~5 minutes.

## 1. Release Artifacts (Upload Ready)
- **Signed App Bundle (`.aab`):** `android-app/dist/hako-release.aab`
  - Application ID: `io.varien.hako`
  - Version: `0.5.0` (`versionCode = 5`)
  - Target SDK: `36` (Android 16) · Min SDK: `28` (Android 9+)
  - Debuggable: `false` · Dual-ABI: `arm64-v8a` + `x86_64` · 16 KB ELF page-aligned
- **Upload Keystore (KEEP PRIVATE & BACKED UP — NEVER COMMIT):**
  - `%USERPROFILE%\.hako-keys\hako-play-upload.jks`
  - Password stored in `%USERPROFILE%\.hako-keys\upload-keystore-password.txt`
  - Opt into **Play App Signing** when creating the app in Play Console.

## 2. Store Listing Assets
- **App Icon (`512×512` PNG):** `docs/brand/hako-icon-512.png` (or vermilion seal variant `docs/brand/hako-icon-seal-512.png`)
- **Feature Graphic (`1024×500` PNG):** `docs/play-store/feature-graphic-1024x500.png`
- **Promo Video (optional YouTube link):** Upload `hako-vs-pocketpal-pixel10.mp4`
- **Phone Screenshots:** Extract or use clean `1080×1920` posters from `hako-voyager-video-kit.zip` (`posters/01..05*.png`)

## 3. Copy-Paste Store Listing Text
- **App name:** `Hako — Private Local AI`
- **Short description (78 / 80 chars):**
  `Fast, 3.2 MB pure-Rust local LLM chat. Runs GGUF models 100% offline on phone.`
- **Full description:**
  ```text
  Hako is a tiny, open-source, pure-Rust on-device AI engine built from scratch for Android — with zero llama.cpp, zero React Native bloat, and zero cloud servers.

  Everything you type stays on your phone.

  KEY FEATURES
  • 100% Offline Inference — Run open-source GGUF models (Qwen3, Llama, Gemma 2/3, Phi-3/4, SmolLM, MoE) completely on-device once downloaded.
  • Instant Zero-Copy Boot — Maps multi-gigabyte quantized models directly from storage in under half a second with minimal private dirty RAM.
  • Disk-Backed KV Prefix Cache — Persists your system prompt state across restarts for faster time-to-first-token.
  • Live Hardware Telemetry — Real-time tokens/sec sparkline, honest prompt-reading progress & ETA, RAM/KV memory budgets, and thread/context/temperature controls.
  • Built-In Hugging Face Pulls — Download curated GGUF models or paste any direct .gguf URL with resumable Pause/Resume support.
  • Local Chat History — Conversations stay strictly in private app storage on your device.

  OPEN SOURCE (MIT)
  Audit the code or contribute kernels and benchmarks at https://github.com/varien199x/hako
  ```
- **Category:** Tools (or Productivity)
- **Tags:** AI, Offline, Open source, Privacy, Developer tools

## 4. Policy & App Content Declarations (Copy-Paste)

### Privacy Policy URL
Enable GitHub Pages on `varien199x/hako` (`Settings → Pages → Deploy from branch: main / docs`) and paste:
`https://varien199x.github.io/hako/privacy.html`

### Data Safety Form
- Does your app collect or share any of the required user data types? → **No**
- All inference, chat logs, and models stay in local device storage; zero analytics, ads, accounts, or telemetry SDKs.

### AI-Generated Content Policy
- Does your app generate AI content? → **Yes**
- In-app reporting/flagging mechanism: **Yes** — every assistant reply includes a `⚑` report/flag button that lets users hide/remove unwanted outputs locally and report issues, accompanied by an explicit local-AI disclaimer.

### Foreground Service Permissions (`FOREGROUND_SERVICE_DATA_SYNC`)
- **Use case:** User-initiated multi-gigabyte `.gguf` model downloads from Hugging Face (`100 MB`–`9 GB`) and active user-initiated local inference sessions.
- **Why deferral breaks UX:** Interrupting a `2–9 GB` GGUF download when the user switches apps forces incomplete transfers; the persistent notification shows live progress (`MB/s` & ETA) and allows Pause/Cancel.
- **Required review video:** Record a 15-second unlisted YouTube clip tapping `Models → + Get` on any model and pulling down the notification shade to show the active Hako download progress notification.

### Personal Account Note (12 Testers / 14 Days)
- If submitting under a **Personal** Google Play account created after Nov 2023, upload `hako-release.aab` to the **Closed Testing** track first and opt in 12+ testers for 14 consecutive days before requesting Production access. (An **Organization** account with a D-U-N-S number skips this gate.)
