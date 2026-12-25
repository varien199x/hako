import Foundation

/// Thin Swift wrapper over PocketRS C-ABI (`libpocket_ffi.a` / `PocketFFI.xcframework`)
/// for native iOS & macOS apps without llama.cpp.
public final class PocketMobileEngine {
    private var handle: OpaquePointer?

    public init?(modelPath: String, maxCtx: Int32 = 2048, threads: Int32 = 0) {
        guard let h = modelPath.withCString({ pocket_engine_load($0, maxCtx, threads) }) else {
            return nil
        }
        self.handle = h
    }

    deinit {
        if let h = handle {
            pocket_engine_free(h)
        }
    }

    public func reset() {
        if let h = handle { pocket_engine_reset(h) }
    }

    public func cancel() {
        if let h = handle { pocket_engine_cancel(h) }
    }

    public func infoJSON() -> String {
        guard let h = handle, let ptr = pocket_engine_info_json(h) else { return "{}" }
        defer { pocket_string_free(ptr) }
        return String(cString: ptr)
    }

    public func generate(
        prompt: String,
        temperature: Float = 0.7,
        topP: Float = 0.9,
        topK: Int32 = 40,
        maxTokens: Int32 = 512,
        onToken: @escaping (String, Double) -> Void
    ) -> String {
        guard let h = handle else { return "{}" }
        final class Box { let fn: (String, Double) -> Void; init(_ fn: @escaping (String, Double) -> Void) { self.fn = fn } }
        let box = Unmanaged.passRetained(Box(onToken))
        defer { box.release() }

        let cb: PocketTokenCallback = { cstr, tps, ctx in
            guard let cstr, let ctx else { return }
            let box = Unmanaged<Box>.fromOpaque(ctx).takeUnretainedValue()
            box.fn(String(cString: cstr), tps)
        }

        guard let statsPtr = prompt.withCString({
            pocket_engine_generate_stream(h, $0, temperature, topP, topK, maxTokens, cb, box.toOpaque())
        }) else {
            return "{}"
        }
        defer { pocket_string_free(statsPtr) }
        return String(cString: statsPtr)
    }
}
