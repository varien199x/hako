use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use pocket_engine::{
    DeviceProfile, EngineConfig, PocketEngine, SamplingParams, StreamEvent,
};
#[cfg(target_os = "android")]
use pocket_engine::ChatMessage;

static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

fn set_last_error(msg: impl Into<String>) {
    if let Ok(mut g) = LAST_ERROR.lock() {
        *g = msg.into();
    }
}

pub struct PocketHandle {
    engine: PocketEngine,
    cancel: AtomicBool,
}

pub type TokenCallback =
    Option<unsafe extern "C" fn(token_utf8: *const c_char, decode_tps: f64, user_data: *mut c_void)>;

fn to_c_string(s: String) -> *mut c_char {
    CString::new(s)
        .unwrap_or_else(|_| CString::new("").unwrap())
        .into_raw()
}

/// Free any string returned by `pocket_*` FFI functions.
#[no_mangle]
pub unsafe extern "C" fn pocket_string_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        drop(CString::from_raw(ptr));
    }
}

/// Return the last error message from `pocket_engine_load` (or empty string).
#[no_mangle]
pub extern "C" fn pocket_last_error() -> *mut c_char {
    let msg = LAST_ERROR.lock().map(|g| g.clone()).unwrap_or_default();
    to_c_string(msg)
}

/// Return device hardware profile, RAM tier, and SIMD ISA as JSON.
#[no_mangle]
pub extern "C" fn pocket_device_info_json() -> *mut c_char {
    let profile = DeviceProfile::detect();
    to_c_string(serde_json::to_string(&profile).unwrap_or_else(|_| "{}".into()))
}

/// Load a GGUF model via zero-copy mmap. Pass `max_ctx <= 0` or `threads <= 0` for auto defaults.
/// Returns NULL on error (call `pocket_last_error` to retrieve details).
#[no_mangle]
pub unsafe extern "C" fn pocket_engine_load(
    path_utf8: *const c_char,
    max_ctx: c_int,
    threads: c_int,
) -> *mut PocketHandle {
    if path_utf8.is_null() {
        set_last_error("null model path");
        return std::ptr::null_mut();
    }
    let Ok(path) = CStr::from_ptr(path_utf8).to_str() else {
        set_last_error("invalid utf8 model path");
        return std::ptr::null_mut();
    };
    let cfg = EngineConfig {
        context_length: if max_ctx > 0 { Some(max_ctx as usize) } else { None },
        threads: if threads > 0 { Some(threads as usize) } else { None },
        prefetch_mmap: true,
    };
    match PocketEngine::load(path, cfg) {
        Ok(engine) => {
            set_last_error("");
            Box::into_raw(Box::new(PocketHandle {
                engine,
                cancel: AtomicBool::new(false),
            }))
        }
        Err(e) => {
            set_last_error(e.to_string());
            std::ptr::null_mut()
        }
    }
}

/// Destroy an engine handle and unmap its GGUF weights.
#[no_mangle]
pub unsafe extern "C" fn pocket_engine_free(handle: *mut PocketHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

fn build_engine_info_json(engine: &PocketEngine) -> String {
    let summary = engine.summary();
    let dev = DeviceProfile::detect();
    let mut val = serde_json::to_value(&summary).unwrap_or_else(|_| serde_json::json!({}));
    if let Some(obj) = val.as_object_mut() {
        obj.insert("dflash".to_string(), serde_json::Value::Bool(engine.has_dflash()));
        obj.insert("dspark".to_string(), serde_json::Value::Bool(engine.has_dspark()));
        obj.insert(
            "speculative_mode".to_string(),
            engine
                .speculative_mode()
                .map(|s| serde_json::Value::String(s.to_owned()))
                .unwrap_or(serde_json::Value::Null),
        );
        obj.insert(
            "attached_drafter_mode".to_string(),
            engine
                .attached_drafter_mode()
                .map(|s| serde_json::Value::String(s.to_owned()))
                .unwrap_or(serde_json::Value::Null),
        );
        obj.insert(
            "drafter_name".to_string(),
            engine
                .drafter_name()
                .map(|s| serde_json::Value::String(s.to_owned()))
                .unwrap_or(serde_json::Value::Null),
        );
        obj.insert(
            "speculative_block_size".to_string(),
            serde_json::Value::from(engine.speculative_block_size()),
        );
        obj.insert("max_ctx".to_string(), serde_json::Value::from(engine.kv_max()));
        obj.insert("kv_used".to_string(), serde_json::Value::from(engine.kv_used()));
        obj.insert("threads".to_string(), serde_json::Value::from(engine.threads()));
        obj.insert(
            "kv_cache_bytes".to_string(),
            serde_json::Value::from(engine.kv_cache_bytes()),
        );
        obj.insert(
            "kv_quant".to_string(),
            serde_json::Value::String(engine.kv_quant_mode().to_owned()),
        );
        obj.insert(
            "vulkan_active".to_string(),
            serde_json::Value::Bool(engine.vulkan_active()),
        );
        obj.insert(
            "available_ram_bytes".to_string(),
            serde_json::Value::from(dev.available_ram_bytes),
        );
        obj.insert(
            "total_ram_bytes".to_string(),
            serde_json::Value::from(dev.total_ram_bytes),
        );
        obj.insert(
            "fit_label".to_string(),
            serde_json::Value::String(dev.fit_label_live(summary.file_size_bytes).to_owned()),
        );
    }
    val.to_string()
}

fn build_device_fit_json(file_size_bytes: u64) -> String {
    let dev = DeviceProfile::detect();
    serde_json::json!({
        "available_ram_bytes": dev.available_ram_bytes,
        "total_ram_bytes": dev.total_ram_bytes,
        "fit_label": dev.fit_label_live(file_size_bytes),
        "recommended_threads": dev.recommended_threads,
    })
    .to_string()
}

/// Return live RAM availability and model fit classification as JSON.
#[no_mangle]
pub extern "C" fn pocket_device_fit_json(file_size_bytes: u64) -> *mut c_char {
    to_c_string(build_device_fit_json(file_size_bytes))
}

/// Return loaded model summary + v0.3 live telemetry as JSON.
#[no_mangle]
pub unsafe extern "C" fn pocket_engine_info_json(handle: *const PocketHandle) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    let h = &*handle;
    to_c_string(build_engine_info_json(&h.engine))
}

/// Adjust worker thread count at runtime (`<= 0` resets to device recommended). Returns active threads.
#[no_mangle]
pub unsafe extern "C" fn pocket_engine_set_threads(handle: *mut PocketHandle, threads: c_int) -> c_int {
    if handle.is_null() {
        return 0;
    }
    let h = &mut *handle;
    h.engine.set_threads(if threads > 0 { threads as usize } else { 0 }) as c_int
}

/// Adjust speculative decoding block size at runtime (`< 0` = auto, `0` = off, `2..=8` = block size).
#[no_mangle]
pub unsafe extern "C" fn pocket_engine_set_speculative_block(handle: *mut PocketHandle, block_size: c_int) -> c_int {
    if handle.is_null() {
        return 0;
    }
    let h = &mut *handle;
    let opt = if block_size < 0 { None } else { Some(block_size as usize) };
    h.engine.set_speculative_block_size(opt);
    h.engine.speculative_block_size() as c_int
}

/// Resize context length at runtime (resets KV cache). Returns applied `max_ctx`.
#[no_mangle]
pub unsafe extern "C" fn pocket_engine_set_context_length(handle: *mut PocketHandle, max_ctx: c_int) -> c_int {
    if handle.is_null() || max_ctx <= 0 {
        return 0;
    }
    let h = &mut *handle;
    h.engine.set_context_length(max_ctx as usize);
    h.engine.kv_max() as c_int
}

/// Enable persistent disk-backed system-prompt KV prefix caching in `dir_utf8`.
/// Immediately loads any matching `HAKOKV01` snapshot and returns cached token count (0 on miss).
#[no_mangle]
pub unsafe extern "C" fn pocket_engine_set_kv_cache_dir(
    handle: *mut PocketHandle,
    dir_utf8: *const c_char,
) -> c_int {
    if handle.is_null() || dir_utf8.is_null() {
        return 0;
    }
    let Ok(dir) = CStr::from_ptr(dir_utf8).to_str() else {
        return 0;
    };
    let h = &mut *handle;
    h.engine.set_kv_cache_dir(dir) as c_int
}

/// Clear KV cache for a fresh conversation.
#[no_mangle]
pub unsafe extern "C" fn pocket_engine_reset(handle: *mut PocketHandle) {
    if !handle.is_null() {
        (*handle).engine.reset_kv();
    }
}

/// Request cooperative cancellation of an active generation call from another thread.
#[no_mangle]
pub unsafe extern "C" fn pocket_engine_cancel(handle: *const PocketHandle) {
    if !handle.is_null() {
        (*handle).cancel.store(true, Ordering::Relaxed);
    }
}

/// Generate tokens for a UTF-8 prompt, invoking `cb` for every streamed UTF-8 piece.
/// Returns JSON `GenerationStats` (or `{"error":"..."}` on failure); caller must free via `pocket_string_free`.
#[no_mangle]
pub unsafe extern "C" fn pocket_engine_generate_stream(
    handle: *mut PocketHandle,
    prompt_utf8: *const c_char,
    temperature: f32,
    top_p: f32,
    top_k: c_int,
    max_tokens: c_int,
    cb: TokenCallback,
    user_data: *mut c_void,
) -> *mut c_char {
    if handle.is_null() || prompt_utf8.is_null() {
        return to_c_string(r#"{"error":"null handle or prompt"}"#.into());
    }
    let h = &mut *handle;
    let Ok(prompt) = CStr::from_ptr(prompt_utf8).to_str() else {
        return to_c_string(r#"{"error":"invalid utf8 prompt"}"#.into());
    };
    h.cancel.store(false, Ordering::Relaxed);

    let params = SamplingParams {
        temperature,
        top_p,
        top_k: top_k.max(0) as usize,
        max_tokens: max_tokens.max(1) as usize,
        ..SamplingParams::default()
    };

    let add_bos = h.engine.tokenizer().add_bos;
    let result = h.engine.generate_prompt(
        prompt,
        add_bos,
        &params,
        Some(&h.cancel),
        |ev| {
            if let StreamEvent::Token {
                text, decode_tps, ..
            } = ev
            {
                if let (Some(func), Ok(c_piece)) = (cb, CString::new(text)) {
                    func(c_piece.as_ptr(), decode_tps, user_data);
                }
            }
        },
    );

    match result {
        Ok((_full, stats)) => {
            to_c_string(serde_json::to_string(&stats).unwrap_or_else(|_| "{}".into()))
        }
        Err(e) => {
            let msg = serde_json::json!({ "error": e.to_string() }).to_string();
            to_c_string(msg)
        }
    }
}

// ============================================================================
// Zero-dependency Android JNI exports for `ai.pocketrs.PocketNative`
// Uses exact Android NDK `JNINativeInterface` vtable slots (no JNA or jni crate!)
// ============================================================================
#[cfg(target_os = "android")]
mod android_jni {
    use super::*;

    pub type JniEnv = *mut *const *const c_void;
    pub type JObject = *mut c_void;
    pub type JClass = *mut c_void;
    pub type JString = *mut c_void;
    pub type JMethodId = *mut c_void;
    pub type JBoolean = u8;
    pub type JInt = i32;
    pub type JLong = i64;
    pub type JFloat = f32;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub union JValue {
        pub i: i32,
        pub j: i64,
        pub f: f32,
        pub d: f64,
        pub l: JObject,
    }

    // Verified against Android NDK 27 `sysroot/usr/include/jni.h` struct JNINativeInterface
    const IDX_EXCEPTION_CLEAR: usize = 17;
    const IDX_DELETE_LOCAL_REF: usize = 23;
    const IDX_GET_OBJECT_CLASS: usize = 31;
    const IDX_GET_METHOD_ID: usize = 33;
    const IDX_CALL_VOID_METHOD_A: usize = 63;
    const IDX_NEW_STRING_UTF: usize = 167;
    const IDX_GET_STRING_UTF_CHARS: usize = 169;
    const IDX_RELEASE_STRING_UTF_CHARS: usize = 170;
    const IDX_EXCEPTION_CHECK: usize = 228;

    #[inline]
    unsafe fn vtable(env: JniEnv) -> *const *const c_void {
        *env
    }

    /// Encode Rust UTF-8 into JVM/ART Modified UTF-8 (handles NUL and 4-byte supplementary code points).
    fn to_modified_utf8_nul(s: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(s.len() + 1);
        for ch in s.chars() {
            let cp = ch as u32;
            if cp == 0 {
                out.push(0xC0);
                out.push(0x80);
            } else if cp <= 0x7F {
                out.push(cp as u8);
            } else if cp <= 0x7FF {
                out.push((0xC0 | (cp >> 6)) as u8);
                out.push((0x80 | (cp & 0x3F)) as u8);
            } else if cp <= 0xFFFF {
                out.push((0xE0 | (cp >> 12)) as u8);
                out.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
                out.push((0x80 | (cp & 0x3F)) as u8);
            } else {
                // Encode as UTF-16 surrogate pair in Modified UTF-8 (6 bytes)
                let v = cp - 0x10000;
                let hi = 0xD800 + (v >> 10);
                let lo = 0xDC00 + (v & 0x3FF);
                for u in [hi, lo] {
                    out.push((0xE0 | (u >> 12)) as u8);
                    out.push((0x80 | ((u >> 6) & 0x3F)) as u8);
                    out.push((0x80 | (u & 0x3F)) as u8);
                }
            }
        }
        out.push(0);
        out
    }

    unsafe fn new_jstring(env: JniEnv, s: &str) -> JString {
        let f: extern "C" fn(JniEnv, *const c_char) -> JString =
            std::mem::transmute(*vtable(env).add(IDX_NEW_STRING_UTF));
        let buf = to_modified_utf8_nul(s);
        f(env, buf.as_ptr() as *const c_char)
    }

    unsafe fn jstring_to_rust(env: JniEnv, js: JString) -> Option<String> {
        if js.is_null() {
            return None;
        }
        let get_chars: extern "C" fn(JniEnv, JString, *mut JBoolean) -> *const c_char =
            std::mem::transmute(*vtable(env).add(IDX_GET_STRING_UTF_CHARS));
        let rel_chars: extern "C" fn(JniEnv, JString, *const c_char) =
            std::mem::transmute(*vtable(env).add(IDX_RELEASE_STRING_UTF_CHARS));
        let ptr = get_chars(env, js, std::ptr::null_mut());
        if ptr.is_null() {
            return None;
        }
        let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        rel_chars(env, js, ptr);
        Some(s)
    }

    unsafe fn delete_local_ref(env: JniEnv, obj: JObject) {
        if !obj.is_null() {
            let f: extern "C" fn(JniEnv, JObject) =
                std::mem::transmute(*vtable(env).add(IDX_DELETE_LOCAL_REF));
            f(env, obj);
        }
    }

    unsafe fn clear_exception_if_any(env: JniEnv) -> bool {
        let check: extern "C" fn(JniEnv) -> JBoolean =
            std::mem::transmute(*vtable(env).add(IDX_EXCEPTION_CHECK));
        if check(env) != 0 {
            let clear: extern "C" fn(JniEnv) =
                std::mem::transmute(*vtable(env).add(IDX_EXCEPTION_CLEAR));
            clear(env);
            return true;
        }
        false
    }

    #[no_mangle]
    pub unsafe extern "C" fn Java_ai_pocketrs_PocketNative_nativeDeviceInfo(
        env: JniEnv,
        _cls: JClass,
    ) -> JString {
        let profile = DeviceProfile::detect();
        let json = serde_json::to_string(&profile).unwrap_or_else(|_| "{}".into());
        new_jstring(env, &json)
    }

    #[no_mangle]
    pub unsafe extern "C" fn Java_ai_pocketrs_PocketNative_nativeLastError(
        env: JniEnv,
        _cls: JClass,
    ) -> JString {
        let msg = LAST_ERROR.lock().map(|g| g.clone()).unwrap_or_default();
        new_jstring(env, &msg)
    }

    #[no_mangle]
    pub unsafe extern "C" fn Java_ai_pocketrs_PocketNative_nativeLoad(
        env: JniEnv,
        _cls: JClass,
        path_js: JString,
        max_ctx: JInt,
        threads: JInt,
    ) -> JLong {
        let Some(path) = jstring_to_rust(env, path_js) else {
            set_last_error("null model path");
            return 0;
        };
        let cfg = EngineConfig {
            context_length: if max_ctx > 0 { Some(max_ctx as usize) } else { None },
            threads: if threads > 0 { Some(threads as usize) } else { None },
            prefetch_mmap: true,
        };
        match PocketEngine::load(&path, cfg) {
            Ok(engine) => {
                set_last_error("");
                Box::into_raw(Box::new(PocketHandle {
                    engine,
                    cancel: AtomicBool::new(false),
                })) as usize as JLong
            }
            Err(e) => {
                set_last_error(e.to_string());
                0
            }
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn Java_ai_pocketrs_PocketNative_nativeFree(
        _env: JniEnv,
        _cls: JClass,
        handle: JLong,
    ) {
        if handle != 0 {
            drop(Box::from_raw(handle as usize as *mut PocketHandle));
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn Java_ai_pocketrs_PocketNative_nativeInfo(
        env: JniEnv,
        _cls: JClass,
        handle: JLong,
    ) -> JString {
        if handle == 0 {
            return new_jstring(env, "{}");
        }
        let h = &*(handle as usize as *const PocketHandle);
        let json = build_engine_info_json(&h.engine);
        new_jstring(env, &json)
    }

    #[no_mangle]
    pub unsafe extern "C" fn Java_ai_pocketrs_PocketNative_nativeClassifyFit(
        env: JniEnv,
        _cls: JClass,
        file_size_bytes: JLong,
    ) -> JString {
        let json = build_device_fit_json(file_size_bytes.max(0) as u64);
        new_jstring(env, &json)
    }

    #[no_mangle]
    pub unsafe extern "C" fn Java_ai_pocketrs_PocketNative_nativeSetThreads(
        _env: JniEnv,
        _cls: JClass,
        handle: JLong,
        threads: JInt,
    ) -> JInt {
        if handle == 0 {
            return 0;
        }
        let h = &mut *(handle as usize as *mut PocketHandle);
        h.engine.set_threads(if threads > 0 { threads as usize } else { 0 }) as JInt
    }

    #[no_mangle]
    pub unsafe extern "C" fn Java_ai_pocketrs_PocketNative_nativeSetSpeculativeBlock(
        _env: JniEnv,
        _cls: JClass,
        handle: JLong,
        block_size: JInt,
    ) -> JInt {
        if handle == 0 {
            return 0;
        }
        let h = &mut *(handle as usize as *mut PocketHandle);
        let opt = if block_size < 0 { None } else { Some(block_size as usize) };
        h.engine.set_speculative_block_size(opt);
        h.engine.speculative_block_size() as JInt
    }

    #[no_mangle]
    pub unsafe extern "C" fn Java_ai_pocketrs_PocketNative_nativeSetContextLength(
        _env: JniEnv,
        _cls: JClass,
        handle: JLong,
        max_ctx: JInt,
    ) -> JInt {
        if handle == 0 || max_ctx <= 0 {
            return 0;
        }
        let h = &mut *(handle as usize as *mut PocketHandle);
        h.engine.set_context_length(max_ctx as usize);
        h.engine.kv_max() as JInt
    }

    #[no_mangle]
    pub unsafe extern "C" fn Java_ai_pocketrs_PocketNative_nativeSetKvCacheDir(
        env: JniEnv,
        _cls: JClass,
        handle: JLong,
        dir_js: JString,
    ) -> JInt {
        if handle == 0 {
            return 0;
        }
        let Some(dir) = jstring_to_rust(env, dir_js) else {
            return 0;
        };
        let h = &mut *(handle as usize as *mut PocketHandle);
        h.engine.set_kv_cache_dir(dir) as JInt
    }

    #[no_mangle]
    pub unsafe extern "C" fn Java_ai_pocketrs_PocketNative_nativeReset(
        _env: JniEnv,
        _cls: JClass,
        handle: JLong,
    ) {
        if handle != 0 {
            let h = &mut *(handle as usize as *mut PocketHandle);
            h.engine.reset_kv();
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn Java_ai_pocketrs_PocketNative_nativeCancel(
        _env: JniEnv,
        _cls: JClass,
        handle: JLong,
    ) {
        if handle != 0 {
            let h = &*(handle as usize as *const PocketHandle);
            h.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Stream chat response using the model's auto-detected chat template & KV prefix reuse.
    /// `messages_json` is a JSON array of `{"role": "system"|"user"|"assistant", "content": "..."}`.
    /// `listener` implements `void onToken(String text, double decodeTps, int kvUsed, int kvMax)`.
    #[no_mangle]
    pub unsafe extern "C" fn Java_ai_pocketrs_PocketNative_nativeGenerateChat(
        env: JniEnv,
        _cls: JClass,
        handle: JLong,
        messages_json_js: JString,
        temperature: JFloat,
        top_p: JFloat,
        top_k: JInt,
        max_tokens: JInt,
        listener: JObject,
    ) -> JString {
        if handle == 0 {
            return new_jstring(env, r#"{"error":"null handle"}"#);
        }
        let Some(messages_json) = jstring_to_rust(env, messages_json_js) else {
            return new_jstring(env, r#"{"error":"null messages json"}"#);
        };
        let parsed: serde_json::Value = match serde_json::from_str(&messages_json) {
            Ok(v) => v,
            Err(e) => {
                let err = serde_json::json!({ "error": format!("invalid messages json: {e}") }).to_string();
                return new_jstring(env, &err);
            }
        };
        let mut messages: Vec<ChatMessage> = Vec::new();
        if let Some(arr) = parsed.as_array() {
            for item in arr {
                let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                let content = item.get("content").and_then(|v| v.as_str()).unwrap_or("");
                messages.push(ChatMessage {
                    role: role.to_owned(),
                    content: content.to_owned(),
                });
            }
        }
        if messages.is_empty() {
            return new_jstring(env, r#"{"error":"empty messages"}"#);
        }

        // Resolve listener.onToken(Ljava/lang/String;DII)V and optional onPrefill(II)V once
        let mut listener_cls: JClass = std::ptr::null_mut();
        let mut on_token_mid: JMethodId = std::ptr::null_mut();
        let mut on_prefill_mid: JMethodId = std::ptr::null_mut();
        let call_void_a: extern "C" fn(JniEnv, JObject, JMethodId, *const JValue) =
            std::mem::transmute(*vtable(env).add(IDX_CALL_VOID_METHOD_A));
        if !listener.is_null() {
            let get_cls: extern "C" fn(JniEnv, JObject) -> JClass =
                std::mem::transmute(*vtable(env).add(IDX_GET_OBJECT_CLASS));
            let get_mid: extern "C" fn(JniEnv, JClass, *const c_char, *const c_char) -> JMethodId =
                std::mem::transmute(*vtable(env).add(IDX_GET_METHOD_ID));
            listener_cls = get_cls(env, listener);
            if !listener_cls.is_null() {
                on_token_mid = get_mid(
                    env,
                    listener_cls,
                    b"onToken\0".as_ptr() as *const c_char,
                    b"(Ljava/lang/String;DII)V\0".as_ptr() as *const c_char,
                );
                clear_exception_if_any(env);
                on_prefill_mid = get_mid(
                    env,
                    listener_cls,
                    b"onPrefill\0".as_ptr() as *const c_char,
                    b"(II)V\0".as_ptr() as *const c_char,
                );
                clear_exception_if_any(env);
            }
        }

        let h = &mut *(handle as usize as *mut PocketHandle);
        h.cancel.store(false, Ordering::Relaxed);
        let params = SamplingParams {
            temperature,
            top_p,
            top_k: top_k.max(0) as usize,
            max_tokens: max_tokens.max(1) as usize,
            ..SamplingParams::default()
        };

        let result = h.engine.generate_chat(&messages, &params, Some(&h.cancel), |ev| {
            match ev {
                StreamEvent::PrefillProgress { processed, total } => {
                    if !listener.is_null() && !on_prefill_mid.is_null() {
                        let args = [
                            JValue { i: processed as i32 },
                            JValue { i: total as i32 },
                        ];
                        call_void_a(env, listener, on_prefill_mid, args.as_ptr());
                        clear_exception_if_any(env);
                    }
                }
                StreamEvent::Token {
                    text,
                    decode_tps,
                    kv_used,
                    kv_max,
                    ..
                } => {
                    if !listener.is_null() && !on_token_mid.is_null() {
                        let j_piece = new_jstring(env, &text);
                        if !j_piece.is_null() {
                            let args = [
                                JValue { l: j_piece },
                                JValue { d: decode_tps },
                                JValue { i: kv_used as i32 },
                                JValue { i: kv_max as i32 },
                            ];
                            call_void_a(env, listener, on_token_mid, args.as_ptr());
                            clear_exception_if_any(env);
                            delete_local_ref(env, j_piece);
                        }
                    }
                }
                _ => {}
            }
        });

        delete_local_ref(env, listener_cls);

        match result {
            Ok((_full, stats)) => {
                let json = serde_json::to_string(&stats).unwrap_or_else(|_| "{}".into());
                new_jstring(env, &json)
            }
            Err(e) => {
                let msg = serde_json::json!({ "error": e.to_string() }).to_string();
                new_jstring(env, &msg)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pocket_engine::bench::write_synthetic_llama_gguf;
    use pocket_engine::GgmlType;

    unsafe extern "C" fn collect_cb(tok: *const c_char, _tps: f64, user_data: *mut c_void) {
        let count = &mut *(user_data as *mut usize);
        if !tok.is_null() {
            *count += 1;
        }
    }

    #[test]
    fn ffi_c_abi_load_stream_and_free() {
        let tmp = std::env::temp_dir().join("pocketrs_ffi_test_q4k.gguf");
        write_synthetic_llama_gguf(&tmp, GgmlType::Q4K, 2, 256, 512, 4, 2, 256).unwrap();

        let dev_ptr = pocket_device_info_json();
        let dev_json = unsafe { CStr::from_ptr(dev_ptr).to_str().unwrap().to_owned() };
        unsafe { pocket_string_free(dev_ptr) };
        assert!(dev_json.contains("simd_isa"));

        let c_path = CString::new(tmp.to_string_lossy().as_ref()).unwrap();
        let handle = unsafe { pocket_engine_load(c_path.as_ptr(), 128, 2) };
        assert!(!handle.is_null());

        let info_ptr = unsafe { pocket_engine_info_json(handle) };
        let info_json = unsafe { CStr::from_ptr(info_ptr).to_str().unwrap().to_owned() };
        unsafe { pocket_string_free(info_ptr) };
        assert!(info_json.contains("Q4_K"));
        assert!(info_json.contains("\"kv_cache_bytes\""));
        assert!(info_json.contains("\"available_ram_bytes\""));
        assert!(info_json.contains("\"fit_label\""));
        assert!(info_json.contains("\"speculative_mode\""));

        // Verify v0.3 runtime controls
        let fit_ptr = pocket_device_fit_json(100 * 1024 * 1024);
        let fit_json = unsafe { CStr::from_ptr(fit_ptr).to_str().unwrap().to_owned() };
        unsafe { pocket_string_free(fit_ptr) };
        assert!(fit_json.contains("\"fit_label\""));

        let applied_threads = unsafe { pocket_engine_set_threads(handle, 2) };
        assert_eq!(applied_threads, 2);
        let applied_ctx = unsafe { pocket_engine_set_context_length(handle, 192) };
        assert_eq!(applied_ctx, 192);
        let applied_spec = unsafe { pocket_engine_set_speculative_block(handle, 0) };
        assert_eq!(applied_spec, 0);

        let prompt = CString::new("hello pocket rust").unwrap();
        let mut received = 0usize;
        let stats_ptr = unsafe {
            pocket_engine_generate_stream(
                handle,
                prompt.as_ptr(),
                0.0,
                0.9,
                40,
                6,
                Some(collect_cb),
                &mut received as *mut usize as *mut c_void,
            )
        };
        let stats_json = unsafe { CStr::from_ptr(stats_ptr).to_str().unwrap().to_owned() };
        unsafe { pocket_string_free(stats_ptr) };
        assert_eq!(received, 6);
        assert!(stats_json.contains("\"generated_tokens\":6"));
        assert!(stats_json.contains("\"kv_cache_bytes\""));
        assert!(stats_json.contains("\"speculative_mode\":null"));

        unsafe { pocket_engine_free(handle) };
        let _ = std::fs::remove_file(&tmp);
    }
}
