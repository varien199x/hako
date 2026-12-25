package ai.pocketrs;

public final class PocketNative {
    static {
        System.loadLibrary("pocket_ffi");
    }

    public interface TokenListener {
        void onToken(String text, double decodeTps, int kvUsed, int kvMax);

        default void onPrefill(int processed, int total) {}
    }

    public static native String nativeDeviceInfo();

    public static native String nativeClassifyFit(long fileSizeBytes);

    public static native String nativeLastError();

    public static native long nativeLoad(String path, int maxCtx, int threads);

    public static native void nativeFree(long handle);

    public static native String nativeInfo(long handle);

    public static native void nativeReset(long handle);

    public static native void nativeCancel(long handle);

    public static native int nativeSetThreads(long handle, int threads);

    public static native int nativeSetSpeculativeBlock(long handle, int blockSize);

    public static native int nativeSetContextLength(long handle, int maxCtx);

    public static native int nativeSetKvCacheDir(long handle, String dir);

    public static native String nativeGenerateChat(
        long handle,
        String messagesJson,
        float temperature,
        float topP,
        int topK,
        int maxTokens,
        TokenListener listener
    );
}
