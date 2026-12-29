import Foundation

public enum PrefillError: Error, CustomStringConvertible, Equatable {
    public static let chunkedRequiresChunkedRunnerReason =
        "chunked prefill requires a ChunkedPrefillRunner-backed runtime"

    case chunkedUnsupported(String)
    case chunkedRunnerDirty(String)
    case prefillCursorMismatch(String)
    case unsupportedPrefillSeed(String)
    case modelFamilyUnsupported(String)
    case multimodalUnsupported(String)

    public var description: String {
        switch self {
        case .chunkedUnsupported(let reason),
             .chunkedRunnerDirty(let reason),
             .prefillCursorMismatch(let reason),
             .unsupportedPrefillSeed(let reason),
             .modelFamilyUnsupported(let reason),
             .multimodalUnsupported(let reason):
            return reason
        }
    }
}

struct PrefillChunkCommitState: Sendable, Equatable {
    private(set) var isDirty = false
    private(set) var inFlightStartPosition: Int?
    private(set) var inFlightTokenCount: Int?

    var inFlightEndPosition: Int? {
        guard let start = inFlightStartPosition,
              let count = inFlightTokenCount else { return nil }
        return start + count
    }

    init() {}

    mutating func markDirty(startPosition: Int, tokenCount: Int) {
        precondition(startPosition >= 0, "prefill dirty startPosition must be non-negative")
        precondition(tokenCount > 0, "prefill dirty tokenCount must be positive")
        isDirty = true
        inFlightStartPosition = startPosition
        inFlightTokenCount = tokenCount
    }

    mutating func markCommitted() {
        isDirty = false
        inFlightStartPosition = nil
        inFlightTokenCount = nil
    }

    mutating func reset() {
        markCommitted()
    }

    func requireClean(operation: String) throws {
        guard !isDirty else {
            let range: String
            if let start = inFlightStartPosition, let end = inFlightEndPosition {
                range = " for in-flight chunk [\(start), \(end))"
            } else {
                range = ""
            }
            throw PrefillError.chunkedRunnerDirty(
                "\(operation) rejected because a previous chunked prefill wrote KV rows\(range) but did not commit; call reset() before reusing the runner")
        }
    }
}

struct PrefillChunkSpan: Sendable, Equatable {
    let tokenOffset: Int
    let tokenCount: Int
    let startPosition: Int
    let completedCount: Int

    init(tokenOffset: Int,
                tokenCount: Int,
                startPosition: Int,
                completedCount: Int) {
        self.tokenOffset = tokenOffset
        self.tokenCount = tokenCount
        self.startPosition = startPosition
        self.completedCount = completedCount
    }

}

enum PrefillChunkPlanner {
    static func spans(tokenCount: Int,
                             startPosition: Int,
                             config: PrefillRuntimeConfig,
                             tier: PrefillPlanTier) -> [PrefillChunkSpan] {
        let chunk: Int
        let balanced: Bool
        switch config.chunkChoice {
        case .fixed:
            chunk = config.chunkTokens
            balanced = false
        case .balanced:
            chunk = config.chunkTokens
            balanced = true
        case .auto:
            let pick = PrefillPlan.choose(
                tokens: tokenCount,
                candidates: RuntimeConfiguration.allowedPrefillChunkTokens,
                tier: tier,
                baseline: config.chunkTokens)
            chunk = pick.chunkTokens
            balanced = true
        }
        return spans(tokenCount: tokenCount,
                     startPosition: startPosition,
                     chunkTokens: chunk,
                     balanced: balanced)
    }

    static func spans(tokenCount: Int,
                             startPosition: Int,
                             chunkTokens: Int,
                             balanced: Bool = false) -> [PrefillChunkSpan] {
        precondition(tokenCount >= 0, "prefill tokenCount must be non-negative")
        precondition(startPosition >= 0, "prefill startPosition must be non-negative")
        guard tokenCount > 0 else { return [] }
        let chunk = balanced
            ? PrefillPlan.balancedChunk(
                tokens: tokenCount,
                cap: PrefillRuntimeConfig.maxChunkTokens,
                plan: max(1, min(chunkTokens, PrefillRuntimeConfig.maxChunkTokens)))
            : max(1, min(chunkTokens, PrefillRuntimeConfig.maxChunkTokens))

        var spans: [PrefillChunkSpan] = []
        spans.reserveCapacity((tokenCount + chunk - 1) / chunk)
        var offset = 0
        while offset < tokenCount {
            let count = min(chunk, tokenCount - offset)
            let completed = offset + count
            spans.append(PrefillChunkSpan(tokenOffset: offset,
                                          tokenCount: count,
                                          startPosition: startPosition + offset,
                                          completedCount: completed))
            offset = completed
        }
        return spans
    }

    /// Chunk spans that never split a protected (image) range.
    ///
    /// A chunk's attention runs after its K/V is committed, so an image token
    /// can see the rest of its image only when the whole run lives in that
    /// chunk. Protected ranges are absolute KV positions and must be sorted,
    /// non-overlapping, and no longer than the chunk.
    static func spans(tokenCount: Int,
                             startPosition: Int,
                             chunkTokens: Int,
                             protectedRanges: [Range<Int>]) throws
        -> [PrefillChunkSpan] {
        precondition(tokenCount >= 0, "prefill tokenCount must be non-negative")
        precondition(startPosition >= 0, "prefill startPosition must be non-negative")
        let chunk = max(1, min(chunkTokens, PrefillRuntimeConfig.maxChunkTokens))
        guard tokenCount > 0 else { return [] }
        let limit = startPosition + tokenCount
        var ranges: [(lower: Int, upper: Int)] = []
        ranges.reserveCapacity(protectedRanges.count)
        for range in protectedRanges {
            guard !range.isEmpty,
                  range.lowerBound >= startPosition,
                  range.upperBound <= limit else {
                throw PrefillError.multimodalUnsupported(
                    "image block \(range) is outside the prefill range")
            }
            guard range.count <= chunk else {
                throw PrefillError.multimodalUnsupported(
                    "image block \(range) has \(range.count) tokens, above the "
                    + "\(chunk)-token prefill chunk; raise the chunk size")
            }
            if let previous = ranges.last {
                guard range.lowerBound >= previous.upper else {
                    throw PrefillError.multimodalUnsupported(
                        "image blocks must be sorted and non-overlapping")
                }
            }
            ranges.append((range.lowerBound, range.upperBound))
        }

        var spans: [PrefillChunkSpan] = []
        spans.reserveCapacity((tokenCount + chunk - 1) / chunk + ranges.count)
        var offset = 0
        while offset < tokenCount {
            let absoluteStart = startPosition + offset
            // A previous span must never stop in the middle of a protected
            // range; the greedy cut below guarantees this, but a malformed
            // caller is rejected here rather than silently mis-masked.
            if let straddling = ranges.first(where: {
                $0.lower < absoluteStart && $0.upper > absoluteStart
            }) {
                throw PrefillError.multimodalUnsupported(
                    "prefill offset \(absoluteStart) falls inside image block "
                    + "\(straddling.lower)..<\(straddling.upper)")
            }
            var end = min(offset + chunk, tokenCount)
            let absoluteEnd = startPosition + end
            if let split = ranges.first(where: {
                $0.lower > absoluteStart && $0.lower < absoluteEnd
                    && $0.upper > absoluteEnd
            }) {
                end = split.lower - startPosition
            }
            guard end > offset else {
                throw PrefillError.multimodalUnsupported(
                    "could not place image block at \(absoluteStart) inside a chunk")
            }
            spans.append(PrefillChunkSpan(tokenOffset: offset,
                                          tokenCount: end - offset,
                                          startPosition: absoluteStart,
                                          completedCount: end))
            offset = end
        }
        return spans
    }
}

public enum PrefillKVStorageMode: String, Sendable, Equatable {
    case fp16
}

public enum PrefillExecutedMode: String, Sendable, Equatable {
    case off
    case chunked
    case unsupported
}

public enum PrefillChunkCompleteness: String, Sendable, Equatable {
    case complete
    case unsupported
}

public struct PrefillExecutionDiagnostics: Sendable, Equatable {
    public let requestedMode: PrefillRuntimeConfig.Mode
    public let executedMode: PrefillExecutedMode
    public let kvStorageMode: PrefillKVStorageMode?
    public let chunkCompleteness: PrefillChunkCompleteness
    public let unsupportedReason: String?

    public init(config: PrefillRuntimeConfig,
                executedMode: PrefillExecutedMode,
                kvStorageMode: PrefillKVStorageMode? = nil,
                chunkCompleteness: PrefillChunkCompleteness? = nil,
                unsupportedReason: String? = nil) {
        self.requestedMode = config.mode
        self.executedMode = executedMode
        self.kvStorageMode = kvStorageMode
        self.chunkCompleteness = chunkCompleteness
            ?? (executedMode == .unsupported ? .unsupported : .complete)
        self.unsupportedReason = unsupportedReason
    }

    public static func unsupported(config: PrefillRuntimeConfig,
                                   kvStorageMode: PrefillKVStorageMode? = nil,
                                   reason: String) -> PrefillExecutionDiagnostics {
        PrefillExecutionDiagnostics(config: config,
                                    executedMode: .unsupported,
                                    kvStorageMode: kvStorageMode,
                                    chunkCompleteness: .unsupported,
                                    unsupportedReason: reason)
    }
}

public struct PrefillRuntimeConfig: Sendable, Equatable {
    public enum Mode: String, Sendable, Equatable {
        case off
        case chunked
    }

    /// How the request's chunk size is decided.
    public enum ChunkChoice: String, Sendable, Equatable {
        /// The configured chunk, fixed spans — today's behavior.
        case fixed
        /// The configured chunk as the plan ceiling, balanced spans.
        case balanced
        /// Per request: `PrefillPlan.choose` picks the chunk against the
        /// probed host tier, then balanced spans shape the request.
        case auto
    }

    public static let maxChunkTokens = 4096

    public let mode: Mode
    public let chunkTokens: Int
    /// How the request's chunks are chosen and shaped (see `ChunkChoice`).
    /// Off by default; the Phase 1 planner's Auto path turns it on.
    public let chunkChoice: ChunkChoice

    private init(mode: Mode, chunkTokens: Int, chunkChoice: ChunkChoice) {
        self.mode = mode
        self.chunkTokens = chunkTokens
        self.chunkChoice = chunkChoice
    }

    public var enabled: Bool { mode == .chunked }

    public static var off: PrefillRuntimeConfig {
        PrefillRuntimeConfig(mode: .off, chunkTokens: 128, chunkChoice: .fixed)
    }

    /// Prefill is chunked by default, at the configured ceiling of 1,024.
    ///
    /// The chunk size is the prefill I/O divisor — a layer's routed-expert pool
    /// is re-read once per chunk — and the curve is steep and keeps paying: on
    /// the 125B a 2,907-token prompt prefills in 344 s at 128, 141.6 s at 512
    /// and 111.3 s at 1,024, with expert bytes read falling 645 GB → 128 GB →
    /// 72 GB. The old 512 default was set from a sweep that read 1,024 as
    /// "182 s, only a little more, for twice the scratch"; scratch is ~154 KiB
    /// per chunk token and doubling it cost no peak RSS at all (4.91 GB →
    /// 4.84 GB), because GPU time is flat across both (48.1 s) while the I/O
    /// halves. 1,024 is +27 % pp. See `STRATA_PP_KV_ANALYSIS.md` §4.1.
    public static var defaultChunked: PrefillRuntimeConfig {
        production(chunkTokens: RuntimeConfiguration.defaultPrefillChunkTokens)
    }

    public static func production(chunkTokens: Int) -> PrefillRuntimeConfig {
        precondition(RuntimeConfiguration.allowedPrefillChunkTokens.contains(chunkTokens),
                     "unsupported prefill chunk size")
        return PrefillRuntimeConfig(mode: .chunked, chunkTokens: chunkTokens,
                                    chunkChoice: .fixed)
    }

    /// The Phase 1 planner's shape: fixed ceiling, balanced request spans.
    public static func balanced(chunkTokens: Int) -> PrefillRuntimeConfig {
        precondition(RuntimeConfiguration.allowedPrefillChunkTokens.contains(chunkTokens),
                     "unsupported prefill chunk size")
        return PrefillRuntimeConfig(mode: .chunked, chunkTokens: chunkTokens,
                                    chunkChoice: .balanced)
    }

    /// The Phase 1 planner's Auto path: `PrefillPlan.choose` picks the chunk
    /// per request (against the probed tier), `baselineChunkTokens` is the
    /// choice it has to beat by ≥5 % and ≥2 s.
    public static func auto(baselineChunkTokens: Int) -> PrefillRuntimeConfig {
        precondition(RuntimeConfiguration.allowedPrefillChunkTokens.contains(baselineChunkTokens),
                     "unsupported prefill chunk size")
        return PrefillRuntimeConfig(mode: .chunked, chunkTokens: baselineChunkTokens,
                                    chunkChoice: .auto)
    }

    /// A chunked config for an *effective* chunk that need not be one of the
    /// user-selectable sizes. The runner uses this to size scratch to the
    /// actual prompt when the prompt is shorter than the configured ceiling,
    /// so a 40-token request does not allocate a 4,096-token arena.
    static func chunkedClamped(chunkTokens: Int) -> PrefillRuntimeConfig {
        PrefillRuntimeConfig(
            mode: .chunked,
            chunkTokens: max(1, min(chunkTokens, maxChunkTokens)),
            chunkChoice: .fixed)
    }
}
