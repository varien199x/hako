package ai.pocketrs

import com.sun.jna.Callback
import com.sun.jna.Library
import com.sun.jna.Native
import com.sun.jna.Pointer

/**
 * Android Kotlin wrapper over `libpocket_ffi.so` (built for `aarch64-linux-android` with NEON).
 */
interface PocketNative : Library {
    interface TokenCallback : Callback {
        fun invoke(tokenUtf8: String, decodeTps: Double, userData: Pointer?)
    }

    fun pocket_device_info_json(): Pointer
    fun pocket_string_free(ptr: Pointer)
    fun pocket_engine_load(pathUtf8: String, maxCtx: Int, threads: Int): Pointer?
    fun pocket_engine_free(handle: Pointer)
    fun pocket_engine_info_json(handle: Pointer): Pointer
    fun pocket_engine_reset(handle: Pointer)
    fun pocket_engine_cancel(handle: Pointer)
    fun pocket_engine_generate_stream(
        handle: Pointer,
        promptUtf8: String,
        temperature: Float,
        topP: Float,
        topK: Int,
        maxTokens: Int,
        cb: TokenCallback?,
        userData: Pointer?
    ): Pointer

    companion object {
        val INSTANCE: PocketNative = Native.load("pocket_ffi", PocketNative::class.java)
    }
}

class PocketMobileEngine(modelPath: String, maxCtx: Int = 2048, threads: Int = 0) : AutoCloseable {
    private var handle: Pointer = PocketNative.INSTANCE.pocket_engine_load(modelPath, maxCtx, threads)
        ?: throw IllegalStateException("Failed to load GGUF model at $modelPath")

    fun infoJson(): String {
        val ptr = PocketNative.INSTANCE.pocket_engine_info_json(handle)
        return try { ptr.getString(0, "UTF-8") } finally { PocketNative.INSTANCE.pocket_string_free(ptr) }
    }

    fun reset() = PocketNative.INSTANCE.pocket_engine_reset(handle)
    fun cancel() = PocketNative.INSTANCE.pocket_engine_cancel(handle)

    fun generate(
        prompt: String,
        temperature: Float = 0.7f,
        topP: Float = 0.9f,
        topK: Int = 40,
        maxTokens: Int = 512,
        onToken: (String, Double) -> Unit
    ): String {
        val cb = object : PocketNative.TokenCallback {
            override fun invoke(tokenUtf8: String, decodeTps: Double, userData: Pointer?) {
                onToken(tokenUtf8, decodeTps)
            }
        }
        val ptr = PocketNative.INSTANCE.pocket_engine_generate_stream(
            handle, prompt, temperature, topP, topK, maxTokens, cb, null
        )
        return try { ptr.getString(0, "UTF-8") } finally { PocketNative.INSTANCE.pocket_string_free(ptr) }
    }

    override fun close() {
        PocketNative.INSTANCE.pocket_engine_free(handle)
    }
}
