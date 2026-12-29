import Foundation
import FinchMoE

/// Thread-safe live counters for the single model session. The HTTP handler
/// reads these while a request is prefilling/decoding; the inference actor
/// updates them from its progress callback.
public final class ServerLiveMetrics: @unchecked Sendable {
    private struct State {
        var phase = "idle"
        var promptTokens = 0
        var cachedTokens = 0
        var computedPrefillTokens = 0
        var prefillDone = 0
        var prefillTotal = 0
        var prefillSeconds = 0.0
        var prefillTokensPerSecond = 0.0
        var decodeTokens = 0
        var decodeSeconds = 0.0
        var decodeTokensPerSecond = 0.0
        var completionTokens = 0
        var kvPosition = 0
        var kvCapacity = 0
        var kvStorage = "fp16"
        var supportsInt8KV = false
        var architecture = ""
        var updated = Date().timeIntervalSince1970
        var prefillStart = 0.0
        var decodeStart = 0.0
    }

    private let lock = NSLock()
    private var state = State()

    public init() {}

    private func now() -> Double { Date().timeIntervalSince1970 }

    /// Seed the KV allocation details at startup so the UI can show the
    /// context size and storage format before the first request.
    public func configure(maxContext: Int,
                          kvStorage: String,
                          supportsInt8KV: Bool,
                          architecture: String) {
        lock.lock()
        defer { lock.unlock() }
        state.kvCapacity = maxContext
        state.kvPosition = 0
        state.kvStorage = kvStorage
        state.supportsInt8KV = supportsInt8KV
        state.architecture = architecture
        state.updated = now()
    }

    public func begin(promptTokens: Int, cachedTokens: Int, maxContext: Int) {
        lock.lock()
        defer { lock.unlock() }
        let t = now()
        state.phase = "prefilling"
        state.promptTokens = promptTokens
        state.cachedTokens = cachedTokens
        state.computedPrefillTokens = 0
        state.prefillDone = cachedTokens
        state.prefillTotal = promptTokens
        state.prefillSeconds = 0
        state.prefillTokensPerSecond = 0
        state.decodeTokens = 0
        state.decodeSeconds = 0
        state.decodeTokensPerSecond = 0
        state.completionTokens = 0
        state.kvPosition = cachedTokens
        state.kvCapacity = maxContext
        state.prefillStart = t
        state.decodeStart = 0
        state.updated = t
    }

    public func prefill(done: Int, total: Int) {
        lock.lock()
        defer { lock.unlock() }
        let t = now()
        let elapsed = max(0, t - state.prefillStart)
        let computed = max(0, done - state.cachedTokens)
        state.phase = "prefilling"
        state.prefillDone = done
        state.prefillTotal = total
        state.computedPrefillTokens = computed
        state.prefillSeconds = elapsed
        state.prefillTokensPerSecond = elapsed > 0
            ? Double(computed) / elapsed : 0
        state.kvPosition = done
        state.updated = t
    }

    public func token() {
        lock.lock()
        defer { lock.unlock() }
        let t = now()
        if state.phase != "decoding" {
            state.phase = "decoding"
            state.decodeStart = t
            let elapsed = max(0, t - state.prefillStart)
            state.prefillSeconds = elapsed
            state.prefillTokensPerSecond = elapsed > 0
                ? Double(state.computedPrefillTokens) / elapsed : 0
        }
        state.decodeTokens += 1
        let elapsed = max(0, t - state.decodeStart)
        state.decodeSeconds = elapsed
        state.decodeTokensPerSecond = elapsed > 0
            ? Double(state.decodeTokens) / elapsed : 0
        state.updated = t
    }

    public func finish(result: RawDecodeResult, maxContext: Int) {
        lock.lock()
        defer { lock.unlock() }
        state.phase = "idle"
        state.promptTokens = result.prefillTokens
        state.cachedTokens = result.cachedPromptTokens
        state.computedPrefillTokens = result.computedPrefillTokens
        state.prefillDone = result.prefillTokens
        state.prefillTotal = result.prefillTokens
        state.prefillSeconds = result.prefillSeconds
        state.prefillTokensPerSecond = result.prefillSeconds > 0
            ? Double(result.computedPrefillTokens) / result.prefillSeconds : 0
        state.completionTokens = result.newTokens
        state.decodeTokens = result.newTokens
        state.decodeSeconds = result.decodeSeconds
        state.decodeTokensPerSecond = result.decodeSeconds > 0
            ? Double(result.newTokens) / result.decodeSeconds : 0
        state.kvPosition = result.kvPosition
        state.kvCapacity = maxContext
        state.updated = now()
    }

    public func fail() {
        lock.lock()
        defer { lock.unlock() }
        state.phase = "failed"
        state.updated = now()
    }

    public func snapshotDictionary() -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }
        let usage = state.kvCapacity > 0
            ? Double(state.kvPosition) / Double(state.kvCapacity) : 0
        return [
            "phase": state.phase,
            "prompt_tokens": state.promptTokens,
            "cached_tokens": state.cachedTokens,
            "computed_prefill_tokens": state.computedPrefillTokens,
            "prefill_done": state.prefillDone,
            "prefill_total": state.prefillTotal,
            "prefill_seconds": state.prefillSeconds,
            "prefill_tokens_per_second": state.prefillTokensPerSecond,
            "decode_tokens": state.decodeTokens,
            "decode_seconds": state.decodeSeconds,
            "decode_tokens_per_second": state.decodeTokensPerSecond,
            "completion_tokens": state.completionTokens,
            "kv_position": state.kvPosition,
            "kv_capacity": state.kvCapacity,
            "max_context": state.kvCapacity,
            "kv_usage": usage,
            "kv_storage": state.kvStorage,
            "supports_int8_kv": state.supportsInt8KV,
            "architecture": state.architecture,
            "updated": state.updated,
        ]
    }
}
