import CryptoKit
import Foundation
import FinchMoE

public enum ServerInferenceEvent: Equatable, Sendable {
    case content(String)
    case toolCall(ParsedToolCall)
}

public struct ServerCompletion: Equatable, Sendable {
    public let content: String
    public let toolCalls: [ParsedToolCall]
    public let finishReason: String
    public let usage: OpenAIUsage

    public init(content: String,
                toolCalls: [ParsedToolCall],
                finishReason: String,
                usage: OpenAIUsage) {
        self.content = content
        self.toolCalls = toolCalls
        self.finishReason = finishReason
        self.usage = usage
    }
}

enum StructuredOutputFailureKind: String, Equatable, Sendable {
    case decoderConsume = "decoder_consume"
    case decoderFinish = "decoder_finish"
    case orphanToolResponse = "orphan_tool_response"
}

enum StructuredOutputFailureCause: String, Equatable, Sendable {
    case malformed
    case unknownTool = "unknown_tool"
    case oversized
    case unexpected
    case none

    static func classify(_ error: Error) -> Self {
        guard let parserError = error as? GemmaToolCallParserError else {
            return .unexpected
        }
        switch parserError {
        case .malformed: return .malformed
        case .unknownTool: return .unknownTool
        case .oversized: return .oversized
        }
    }
}

struct StructuredOutputFailureDiagnostics: Equatable, Sendable {
    let renderedPromptTokens: Int
    let effectivePromptTokens: Int
    let resultPromptTokens: Int
    let cachedPromptTokens: Int
    let computedPrefillTokens: Int
    let completionTokens: Int
    let maxCompletionTokens: Int
    let rawStop: String
    let kvPosition: Int
    let kvBackedTokens: Int
    let boundaryTokens: Int
    let decodedCalls: Int
    let visibleBytes: Int
    let stopStringMatched: Bool
    let toolStartCount: Int
    let toolEndCount: Int
    let toolResponseCount: Int
    let toolResponseEndCount: Int
    let lastToolStartOffset: Int
    let lastToolEndOffset: Int
    let lastToolResponseOffset: Int
    let lastToolResponseEndOffset: Int
    let effectiveCountMatchesResult: Bool
    let effectivePrefixMatchesKV: Bool
    let kvPositionMatchesHistory: Bool
    let completionCountMatchesHistory: Bool
    let prefillAccountingMatches: Bool
    let renderedPromptHash: String
    let effectivePromptHash: String
    let generatedHash: String

    init(
        renderedPromptIDs: [Int32],
        effectivePromptIDs: [Int32],
        result: RawDecodeResult,
        maxCompletionTokens: Int,
        decodedCalls: Int,
        visibleBytes: Int,
        stopStringMatched: Bool,
        toolStartID: Int32,
        toolEndID: Int32,
        toolResponseID: Int32,
        toolResponseEndID: Int32
    ) {
        let safePrefillCount = min(
            max(result.prefillTokens, 0),
            result.kvBackedTokenIDs.count)
        let committedGenerated = result.kvBackedTokenIDs.dropFirst(safePrefillCount)
        let boundary = result.uncommittedBoundaryTokenIDs[...]
        let generatedSegments = [committedGenerated, boundary]

        var toolStartCount = 0
        var toolEndCount = 0
        var toolResponseCount = 0
        var toolResponseEndCount = 0
        var lastToolStartOffset = -1
        var lastToolEndOffset = -1
        var lastToolResponseOffset = -1
        var lastToolResponseEndOffset = -1
        var offset = 0
        for segment in generatedSegments {
            for tokenID in segment {
                if tokenID == toolStartID {
                    toolStartCount += 1
                    lastToolStartOffset = offset
                }
                if tokenID == toolEndID {
                    toolEndCount += 1
                    lastToolEndOffset = offset
                }
                if tokenID == toolResponseID {
                    toolResponseCount += 1
                    lastToolResponseOffset = offset
                }
                if tokenID == toolResponseEndID {
                    toolResponseEndCount += 1
                    lastToolResponseEndOffset = offset
                }
                offset += 1
            }
        }

        let (prefillAccounted, prefillOverflow) = result.cachedPromptTokens
            .addingReportingOverflow(result.computedPrefillTokens)

        self.renderedPromptTokens = renderedPromptIDs.count
        self.effectivePromptTokens = effectivePromptIDs.count
        self.resultPromptTokens = result.prefillTokens
        self.cachedPromptTokens = result.cachedPromptTokens
        self.computedPrefillTokens = result.computedPrefillTokens
        self.completionTokens = result.newTokens
        self.maxCompletionTokens = maxCompletionTokens
        self.rawStop = Self.rawStop(result.reason)
        self.kvPosition = result.kvPosition
        self.kvBackedTokens = result.kvBackedTokenIDs.count
        self.boundaryTokens = result.uncommittedBoundaryTokenIDs.count
        self.decodedCalls = decodedCalls
        self.visibleBytes = visibleBytes
        self.stopStringMatched = stopStringMatched
        self.toolStartCount = toolStartCount
        self.toolEndCount = toolEndCount
        self.toolResponseCount = toolResponseCount
        self.toolResponseEndCount = toolResponseEndCount
        self.lastToolStartOffset = lastToolStartOffset
        self.lastToolEndOffset = lastToolEndOffset
        self.lastToolResponseOffset = lastToolResponseOffset
        self.lastToolResponseEndOffset = lastToolResponseEndOffset
        self.effectiveCountMatchesResult = effectivePromptIDs.count == result.prefillTokens
        self.effectivePrefixMatchesKV = result.kvBackedTokenIDs.count >= effectivePromptIDs.count
            && result.kvBackedTokenIDs.prefix(effectivePromptIDs.count)
                .elementsEqual(effectivePromptIDs)
        self.kvPositionMatchesHistory = result.kvPosition == result.kvBackedTokenIDs.count
        self.completionCountMatchesHistory = offset == result.newTokens
        self.prefillAccountingMatches = !prefillOverflow
            && prefillAccounted == result.prefillTokens
        self.renderedPromptHash = Self.i32leSHA256([renderedPromptIDs[...]])
        self.effectivePromptHash = Self.i32leSHA256([effectivePromptIDs[...]])
        self.generatedHash = Self.i32leSHA256(generatedSegments)
    }

    static func i32leSHA256(_ segments: [ArraySlice<Int32>]) -> String {
        var hasher = SHA256()
        var bytes = Data()
        bytes.reserveCapacity(4_096)
        for segment in segments {
            for tokenID in segment {
                var littleEndian = UInt32(bitPattern: tokenID).littleEndian
                withUnsafeBytes(of: &littleEndian) {
                    bytes.append(contentsOf: $0)
                }
                if bytes.count == 4_096 {
                    hasher.update(data: bytes)
                    bytes.removeAll(keepingCapacity: true)
                }
            }
        }
        if !bytes.isEmpty { hasher.update(data: bytes) }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    var logDescription: String {
        [
            "rendered_prompt_tokens=\(renderedPromptTokens)",
            "effective_prompt_tokens=\(effectivePromptTokens)",
            "result_prompt_tokens=\(resultPromptTokens)",
            "cached_prompt_tokens=\(cachedPromptTokens)",
            "computed_prefill_tokens=\(computedPrefillTokens)",
            "completion_tokens=\(completionTokens)",
            "max_completion_tokens=\(maxCompletionTokens)",
            "raw_stop=\(rawStop)",
            "kv_position=\(kvPosition)",
            "kv_backed_tokens=\(kvBackedTokens)",
            "boundary_tokens=\(boundaryTokens)",
            "decoded_calls=\(decodedCalls)",
            "visible_bytes=\(visibleBytes)",
            "stop_string_matched=\(stopStringMatched)",
            "tool_start_count=\(toolStartCount)",
            "tool_end_count=\(toolEndCount)",
            "tool_response_count=\(toolResponseCount)",
            "tool_response_end_count=\(toolResponseEndCount)",
            "last_tool_start_offset=\(lastToolStartOffset)",
            "last_tool_end_offset=\(lastToolEndOffset)",
            "last_tool_response_offset=\(lastToolResponseOffset)",
            "last_tool_response_end_offset=\(lastToolResponseEndOffset)",
            "effective_count_matches_result=\(effectiveCountMatchesResult)",
            "effective_prefix_matches_kv=\(effectivePrefixMatchesKV)",
            "kv_position_matches_history=\(kvPositionMatchesHistory)",
            "completion_count_matches_history=\(completionCountMatchesHistory)",
            "prefill_accounting_matches=\(prefillAccountingMatches)",
            "rendered_prompt_i32le_sha256=\(renderedPromptHash)",
            "effective_prompt_i32le_sha256=\(effectivePromptHash)",
            "generated_i32le_sha256=\(generatedHash)",
        ].joined(separator: " ")
    }

    private static func rawStop(_ reason: StopReason) -> String {
        switch reason {
        case .eos: "eos"
        case .endOfTurn: "end_of_turn"
        case .maxTokens: "max_tokens"
        case .stopString: "stop_string"
        case .toolCalls: "tool_calls"
        }
    }
}

struct StructuredOutputFailure: Error, CustomDebugStringConvertible, Sendable {
    let kind: StructuredOutputFailureKind
    let cause: StructuredOutputFailureCause
    let diagnostics: StructuredOutputFailureDiagnostics

    var debugDescription: String {
        "structured_output_failure kind=\(kind.rawValue) "
            + "cause=\(cause.rawValue) \(diagnostics.logDescription)"
    }
}

public struct ServerPreparedRequest: Sendable {
    public let request: ValidatedChatRequest
    fileprivate let promptIDs: [Int32]?

    public var promptTokenCount: Int? { promptIDs?.count }

    init(request: ValidatedChatRequest, promptIDs: [Int32]? = nil) {
        self.request = request
        self.promptIDs = promptIDs
    }
}

public protocol ServerInferenceBackend: Sendable {
    /// Which chat-template family validates and renders tool schemas. Gemma
    /// needs its narrow-schema adapter; Qwen renders the original JSON schema.
    var toolSchemaFamily: GFTokenizerFamily { get }
    func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest
    func generate(_ request: ValidatedChatRequest,
                  onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void) async throws -> ServerCompletion
    func generate(_ prepared: ServerPreparedRequest,
                  onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void) async throws -> ServerCompletion
}

public extension ServerInferenceBackend {
    /// Test backends and older backends keep the Gemma schema path; the real
    /// session overrides this from its tokenizer.
    var toolSchemaFamily: GFTokenizerFamily { .gemma4 }

    func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest {
        ServerPreparedRequest(request: request)
    }

    func generate(
        _ prepared: ServerPreparedRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        try await generate(prepared.request, onEvent: onEvent)
    }
}

public actor ServerCoordinator {
    private struct Waiter {
        let id: UUID
        let continuation: CheckedContinuation<Void, Error>
    }

    private let queueLimit: Int
    private var admittedCount = 0
    private var active = false
    private var waiters: [Waiter] = []
    private var shuttingDown = false

    public init(queueLimit: Int) {
        self.queueLimit = queueLimit
    }

    public func run<T: Sendable>(
        onQueued: @escaping @Sendable () -> Void = {},
        _ operation: @escaping @Sendable () async throws -> T
    ) async throws -> T {
        try await runPreparing(
            onQueued: onQueued,
            prepare: { () },
            operation: { _ in try await operation() })
    }

    func runPreparing<Prepared: Sendable, T: Sendable>(
        onQueued: @escaping @Sendable () -> Void = {},
        prepare: @escaping @Sendable () async throws -> Prepared,
        operation: @escaping @Sendable (Prepared) async throws -> T
    ) async throws -> T {
        try Task.checkCancellation()
        guard !shuttingDown else { throw CancellationError() }
        guard admittedCount <= queueLimit else { throw ServerRequestError.queueFull }
        admittedCount += 1
        defer { admittedCount -= 1 }

        let prepared = try await prepare()
        try Task.checkCancellation()
        try await acquire(onQueued: onQueued)
        defer { release() }
        return try await operation(prepared)
    }

    private func acquire(onQueued: @escaping @Sendable () -> Void) async throws {
        try Task.checkCancellation()
        guard !shuttingDown else { throw CancellationError() }
        if !active {
            active = true
            return
        }
        guard waiters.count < queueLimit else { throw ServerRequestError.queueFull }
        onQueued()
        let id = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                waiters.append(Waiter(id: id, continuation: continuation))
            }
        } onCancel: {
            Task { await self.cancelWaiter(id) }
        }
        if Task.isCancelled {
            release()
            throw CancellationError()
        }
    }

    private func cancelWaiter(_ id: UUID) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = waiters.remove(at: index)
        waiter.continuation.resume(throwing: CancellationError())
    }

    private func release() {
        if waiters.isEmpty {
            active = false
        } else {
            waiters.removeFirst().continuation.resume()
        }
    }

    public func shutdown() {
        shuttingDown = true
        let queued = waiters
        waiters.removeAll()
        for waiter in queued {
            waiter.continuation.resume(throwing: CancellationError())
        }
    }

    public var queuedCount: Int { waiters.count }
    public var isActive: Bool { active }
}

public enum ServerModelLoadError: Error, Equatable, Sendable, CustomStringConvertible {
    case unsupportedKVStorage(String)

    public var description: String {
        switch self {
        case .unsupportedKVStorage(let message): message
        }
    }
}

public actor ServerModelSession: ServerInferenceBackend {
    private let context: MetalContext
    private let model: Model
    private let tokenizer: GFTokenizer
    private let runner: RealForwardRunner
    private let scratch: RawCompletionScratch
    private let prefillConfig: PrefillRuntimeConfig
    private let maxContext: Int
    private let promptCacheMode: ServerPromptCacheMode
    private let promptCacheDomain: ServerPromptCacheDomain
    private var promptCache = ServerPromptCache()
    /// Phase 7's shared head/turn states: a new conversation whose prompt
    /// starts with the same system prompt + tools resumes from the head
    /// instead of prefilling it. Bounded like the app's ladder.
    private var checkpointLadder = PrefillCheckpointLadder(capacity: 2,
                                                          byteBudget: 128 << 20)

    /// Read-only progress of the single active request, exposed over HTTP for
    /// the UI. The actor serializes requests, so one set of counters is enough.
    public nonisolated let liveMetrics = ServerLiveMetrics()

    /// What the loader resolved the verification policy to, as one line. A
    /// `String` rather than the enum so the executable target can put it on the
    /// ready line without importing FinchMoE for a single log field, and
    /// rendered by `ModelIntegrityOutcome.logDescription` so the server, the
    /// CLI and the app cannot describe the same run differently.
    public nonisolated let integrityDescription: String

    public nonisolated var toolSchemaFamily: GFTokenizerFamily { tokenizer.family }

    public static func load(modelDirectory: URL,
                            maxContext: Int,
                            promptCacheMode: ServerPromptCacheMode = .singlePrefix,
                            kvCacheMode: KVStorageMode = .fp16,
                            verify: ModelIntegrityPreference = .automatic,
                            prefillRing: Bool = false) async throws -> ServerModelSession {
        let tokenizerFolder = GFTokenizer.tokenizerFolder(forModelDirectory: modelDirectory)
        guard let tokenizerFolder else {
            throw GFTokenizerError.missingToolTemplate
        }
        let templateURL = tokenizerFolder.appendingPathComponent("chat_template.jinja")
        guard FileManager.default.fileExists(atPath: templateURL.path) else {
            throw GFTokenizerError.missingToolTemplate
        }
        let tokenizer = try await GFTokenizer.load(from: tokenizerFolder)
        let context = try MetalContext()
        let runtime = RuntimeConfiguration(forceLogitsHead: true,
                                           kvStorageMode: kvCacheMode,
                                           prefillRing: prefillRing)
        let model = try Model.load(
            directoryURL: modelDirectory,
            device: context.device,
            expecting: try ManifestReader.detectPreset(directoryURL: modelDirectory),
            streamingMode: .pread(slotCount: runtime.expertCacheSlots),
            expertCachePolicy: runtime.modelExpertCachePolicy,
            prefillRing: prefillRing,
            integrityPolicy: verify)
        // Startup, not per-request: which verification ran is resolved once, and
        // it is the first thing a post-mortem reaches for — it is also the only
        // outward sign that the receipt path was taken or quietly abandoned.
        ServerLog.integrity(model.integrityOutcome)
        // The runner traps on int8 KV for anything but Qwen 3.6. Refuse with a
        // stated error rather than a SIGTRAP the caller cannot read.
        if kvCacheMode == .int8, !model.config.isQwen3_6 {
            throw ServerModelLoadError.unsupportedKVStorage(
                "--kv-cache int8 is wired for the Qwen 3.6 body only; "
                + "use --kv-cache fp16 for this model")
        }
        let runner = try RealForwardRunner(model: model,
                                           context: context,
                                           maxContext: maxContext,
                                           runtimeConfiguration: runtime)
        let scratch = try RawCompletionScratch(context: context, vocab: model.config.vocabSize, logitSoftcap: Float(model.config.finalLogitSoftcap))
        let templateDigest = SHA256.hash(data: try Data(contentsOf: templateURL))
            .map { String(format: "%02x", $0) }
            .joined()
        let runtimeIdentity = [
            String(runtime.expertCacheSlots),
            runtime.expertCachePolicy.rawValue,
            runtime.rdadvisePolicy.rawValue,
            runtime.prefillPolicy.rawValue,
            String(runtime.prefillChunkTokens),
            runtime.headPath.rawValue,
            runtime.kvStorageMode.rawValue,
            runtime.prefillRing ? "ring" : "no-ring",
        ].joined(separator: ":")
        let runtimeDigest = SHA256.hash(data: Data(runtimeIdentity.utf8))
            .map { String(format: "%02x", $0) }
            .joined()
        let promptCacheDomain = ServerPromptCacheDomain(
            modelID: model.modelID,
            sourceSnapshotHash: model.sourceSnapshotHash,
            runtimeProfileHash: runtimeDigest,
            maximumContext: maxContext,
            kvStorage: kvCacheMode.rawValue,
            fp16RingEnabled: runtime.fp16RingEnabled,
            templateSHA256: templateDigest)
        let session = ServerModelSession(
            context: context,
            model: model,
            tokenizer: tokenizer,
            runner: runner,
            scratch: scratch,
            prefillConfig: runtime.prefillConfig,
            maxContext: maxContext,
            promptCacheMode: promptCacheMode,
            promptCacheDomain: promptCacheDomain,
            integrityDescription: model.integrityOutcome.logDescription)
        session.liveMetrics.configure(
            maxContext: maxContext,
            kvStorage: kvCacheMode.rawValue,
            supportsInt8KV: model.config.isQwen3_6,
            architecture: model.config.modelFamily)
        return session
    }

    private init(context: MetalContext,
                 model: Model,
                 tokenizer: GFTokenizer,
                 runner: RealForwardRunner,
                 scratch: RawCompletionScratch,
                 prefillConfig: PrefillRuntimeConfig,
                 maxContext: Int,
                 promptCacheMode: ServerPromptCacheMode,
                 promptCacheDomain: ServerPromptCacheDomain,
                 integrityDescription: String) {
        self.context = context
        self.model = model
        self.tokenizer = tokenizer
        self.runner = runner
        self.scratch = scratch
        self.prefillConfig = prefillConfig
        self.maxContext = maxContext
        self.promptCacheMode = promptCacheMode
        self.promptCacheDomain = promptCacheDomain
        self.integrityDescription = integrityDescription
    }

    public func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        let prepared = try await prepare(request)
        return try await generate(prepared, onEvent: onEvent)
    }

    public func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest {
        ServerPreparedRequest(request: request, promptIDs: try renderPrompt(request))
    }

    public func generate(
        _ prepared: ServerPreparedRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        let request = prepared.request
        let needsToolTemplate = usesToolTemplate(request)
        let promptIDs = try prepared.promptIDs ?? renderPrompt(request)

        let effectivePromptIDs: [Int32]
        let completionStart: RawCompletionStart
        let cachedPromptTokens: Int
        if promptCacheMode == .singlePrefix {
            switch promptCache.match(
                domain: promptCacheDomain,
                request: request,
                renderedPromptIDs: promptIDs,
                tokenizer: tokenizer) {
            case .miss:
                promptCache.invalidate()
                // Phase 7: a shared head or an earlier turn point can fork
                // where the single-prefix cache cannot. A failed restore
                // falls back to the cold path, whose `.reset` clears any
                // partially written state.
                if let point = checkpointLadder.match(promptIDs),
                   (try? runner.restoreStateCheckpoint(point.checkpoint)) != nil {
                    effectivePromptIDs = promptIDs
                    completionStart = .resume(cachedPromptTokens: point.position)
                    cachedPromptTokens = point.position
                } else {
                    effectivePromptIDs = promptIDs
                    completionStart = .reset
                    cachedPromptTokens = 0
                }
            case .hit(let effective, let cached):
                effectivePromptIDs = effective
                completionStart = .resume(cachedPromptTokens: cached)
                cachedPromptTokens = cached
            }
        } else {
            promptCache.invalidate()
            effectivePromptIDs = promptIDs
            completionStart = .reset
            cachedPromptTokens = 0
        }

        // Capture points on a fresh prefill: the shared head (system prompt +
        // tools), the 4,096-token marks, and the page before the prompt's end.
        // A cache hit already reuses more than a fresh point would, so it
        // takes none.
        let headTokenCount = self.headTokenCount(for: request, promptIDs: promptIDs)
        var captured: [Int: RealForwardRunner.StateCheckpoint] = [:]
        var checkpointPositions: [Int] = []
        if completionStart == .reset, promptCacheMode == .singlePrefix {
            var positions = PrefillCheckpointPolicy.positions(
                promptTokenCount: promptIDs.count,
                turnBoundary: PrefillCheckpointPolicy.turnBoundary(
                    promptTokenCount: promptIDs.count))
            if let headTokenCount, !positions.contains(headTokenCount) {
                positions.append(headTokenCount)
                positions.sort()
            }
            checkpointPositions = positions
        }
        func recordCapturedPoints() {
            for position in captured.keys.sorted() {
                guard let checkpoint = captured[position] else { continue }
                let kind: PrefillCheckpointLadder.PointKind
                if position == headTokenCount {
                    kind = .head
                } else if position % 4_096 == 0 {
                    kind = .prefill
                } else {
                    kind = .turnBoundary
                }
                checkpointLadder.record(kind: kind,
                                        tokenIDs: Array(promptIDs[0..<position]),
                                        checkpoint: checkpoint)
            }
        }
        var completed = false
        defer {
            if !completed {
                promptCache.invalidate()
                runner.drainGPU()
                if Task.isCancelled, !captured.isEmpty {
                    // Stop during a long prefill: the last point is a valid
                    // prefix; keep it and the KV for the retry.
                    recordCapturedPoints()
                } else {
                    checkpointLadder.invalidate()
                    runner.reset()
                }
            }
        }
        guard effectivePromptIDs.count < maxContext else {
            throw ServerRequestError.invalid(
                message: "effective prompt exceeds the configured context",
                param: "messages",
                code: "context_length_exceeded")
        }

        var config = request.generationConfig
        config.maxNewTokens = min(
            request.maximumCompletionTokens,
            maxContext - effectivePromptIDs.count)
        config.stopStrings = []

        let allowedToolNames = Set(request.tools.map(\.name))
        let qwenParameterTypes = Self.parameterTypes(for: request.tools)
        let decoder = needsToolTemplate
            ? StructuredAssistantDecoder(
                tokenizer: tokenizer,
                allowedTools: allowedToolNames)
            : nil
        // Qwen's native tool call is text XML, not a special-token stream, so
        // it cannot be emitted token-by-token without leaking the XML as
        // content. Buffer tool-enabled Qwen turns and parse at the end; prose
        // and tool calls are then emitted in the right order. Non-tool Qwen
        // turns and all Gemma turns keep streaming normally.
        let defersQwenToolContent = needsToolTemplate
            && (tokenizer.family == .qwen3_6 || tokenizer.family == .qwen4)
        var stopMatcher = StreamingStopMatcher(stops: request.generationConfig.stopStrings)
        var content = ""
        var calls: [ParsedToolCall] = []
        var decodingError: Error?
        var shouldStop = false

        // Capture the store outside the progress closure; referring to an
        // actor member inside it would make the closure self-isolated and
        // prevent sending it to the concurrent decode loop.
        let metrics = liveMetrics
        metrics.begin(
            promptTokens: effectivePromptIDs.count,
            cachedTokens: cachedPromptTokens,
            maxContext: maxContext)
        let result: RawDecodeResult
        do {
            result = try await runRawCompletion(
                producer: runner,
                tokenizer: tokenizer,
                promptIds: effectivePromptIDs,
                config: config,
                context: context,
                scratch: scratch,
                prefillConfig: prefillConfig,
                prefillCheckpointPositions: checkpointPositions,
                onPrefillCheckpoint: { position, checkpoint in
                    captured[position] = checkpoint
                },
                start: completionStart,
                shouldStop: { shouldStop }) { progress in
                    guard decodingError == nil else { return }
                    do {
                        switch progress {
                        case .prefill(let done, let total):
                            metrics.prefill(done: done, total: total)
                        case .token(_, let tokenID, let delta):
                            metrics.token()
                            let events = if let decoder {
                                try decoder.consume(tokenID: tokenID, delta: delta)
                            } else {
                                delta.isEmpty ? [] : [StructuredAssistantEvent.content(delta)]
                            }
                            for event in events {
                                switch event {
                                case .content(let text):
                                    let visible = stopMatcher.push(text)
                                    if !visible.isEmpty {
                                        content += visible
                                        if !defersQwenToolContent {
                                            onEvent(.content(visible))
                                        }
                                    }
                                    if stopMatcher.isStopped { shouldStop = true }
                                case .toolCall(let call):
                                    calls.append(call)
                                    onEvent(.toolCall(call))
                                }
                            }
                        case .tail(let text):
                            let visible = stopMatcher.push(text)
                            if !visible.isEmpty {
                                content += visible
                                if !defersQwenToolContent {
                                    onEvent(.content(visible))
                                }
                            }
                        }
                    } catch {
                        decodingError = error
                        shouldStop = true
                    }
                }
        } catch {
            liveMetrics.fail()
            throw error
        }
        if decodingError != nil {
            liveMetrics.fail()
        } else {
            liveMetrics.finish(result: result, maxContext: maxContext)
        }
        func structuredFailure(
            kind: StructuredOutputFailureKind,
            cause: StructuredOutputFailureCause
        ) -> StructuredOutputFailure {
            StructuredOutputFailure(
                kind: kind,
                cause: cause,
                diagnostics: StructuredOutputFailureDiagnostics(
                    renderedPromptIDs: promptIDs,
                    effectivePromptIDs: effectivePromptIDs,
                    result: result,
                    maxCompletionTokens: config.maxNewTokens,
                    decodedCalls: calls.count,
                    visibleBytes: content.utf8.count,
                    stopStringMatched: stopMatcher.isStopped,
                    toolStartID: tokenizer.toolCallStartID,
                    toolEndID: tokenizer.toolCallEndID,
                    toolResponseID: tokenizer.toolResponseID,
                    toolResponseEndID: tokenizer.toolResponseEndID))
        }
        if let decodingError {
            throw structuredFailure(
                kind: .decoderConsume,
                cause: .classify(decodingError))
        }
        do {
            try decoder?.finish()
        } catch {
            throw structuredFailure(
                kind: .decoderFinish,
                cause: .classify(error))
        }
        let tail = stopMatcher.finish()
        if !tail.isEmpty {
            content += tail
            if !defersQwenToolContent {
                onEvent(.content(tail))
            }
        }
        if defersQwenToolContent, calls.isEmpty, !content.isEmpty {
            let raw = content
            do {
                let parsed = try QwenToolCallParser().parse(
                    raw,
                    allowedTools: allowedToolNames,
                    parameterTypes: qwenParameterTypes)
                content = parsed.content
                if !content.isEmpty {
                    onEvent(.content(content))
                }
                for call in parsed.calls {
                    calls.append(call)
                    onEvent(.toolCall(call))
                }
            } catch {
                // The model produced something that is not a valid Qwen tool
                // call. Keep the text visible rather than turning a malformed
                // call into an empty 400 response; the finish reason stays
                // `stop` and the client can decide what to do with it.
                content = raw
                onEvent(.content(content))
            }
        }
        if needsToolTemplate, result.reason == .toolCalls, calls.isEmpty {
            throw structuredFailure(kind: .orphanToolResponse, cause: .none)
        }
        let reason: String
        if !calls.isEmpty {
            reason = "tool_calls"
        } else if result.reason == .maxTokens {
            reason = "length"
        } else {
            reason = "stop"
        }
        if promptCacheMode == .singlePrefix {
            promptCache.publish(
                domain: promptCacheDomain,
                request: request,
                content: content,
                calls: calls,
                result: result,
                stopStringFiltered: stopMatcher.isStopped)
        }
        recordCapturedPoints()
        completed = true
        return ServerCompletion(
            content: content,
            toolCalls: calls,
            finishReason: reason,
            usage: OpenAIUsage(promptTokens: result.prefillTokens,
                               completionTokens: result.newTokens,
                               totalTokens: result.prefillTokens + result.newTokens,
                               cachedTokens: result.cachedPromptTokens))
    }

    /// Parameter types let the Qwen parser keep string-valued code intact even
    /// when it starts with `{` or `[`. Without the schema, a JSON-looking
    /// `content` value would be decoded into an object instead of a string.
    private static func parameterTypes(
        for tools: [GFTokenizer.FunctionDefinition]
    ) -> [String: [String: String]] {
        var result: [String: [String: String]] = [:]
        for tool in tools {
            guard let properties = tool.parameters.objectValue?["properties"]?
                .objectValue else { continue }
            var types: [String: String] = [:]
            for (key, schema) in properties {
                if let typeValue = schema.objectValue?["type"],
                   case .string(let type) = typeValue {
                    types[key] = type
                }
            }
            if !types.isEmpty {
                result[tool.name] = types
            }
        }
        return result
    }

    private func renderPrompt(_ request: ValidatedChatRequest) throws -> [Int32] {
        let promptIDs: [Int32]
        if usesToolTemplate(request) {
            promptIDs = try tokenizer.encodeToolChat(
                messages: request.messages,
                tools: request.tools)
        } else {
            let rendered = try tokenizer.applyChatTemplate(request.messages)
            promptIDs = tokenizer.encode(rendered, addBOS: false)
        }
        guard promptIDs.count < maxContext else {
            throw ServerRequestError.invalid(
                message: "prompt exceeds the configured context",
                param: "messages",
                code: "context_length_exceeded")
        }
        return promptIDs
    }

    private func usesToolTemplate(_ request: ValidatedChatRequest) -> Bool {
        !request.tools.isEmpty || request.messages.contains {
            $0.role == .developer || $0.role == .tool || !$0.toolCalls.isEmpty
        }
    }

    /// The token prefix shared by every request with the same leading system
    /// messages — the head state. Nil when there are none, the head is under
    /// the 256-token floor (a point would cost more than it saves), or the
    /// rendered head is not a token prefix of the full prompt (a template
    /// that reorders).
    /// The head tokens of a tool-bearing request. The jinja template refuses
    /// a head-only render (it validates for a user query), but it renders the
    /// system + tools block independently of the user turns. Render the head
    /// with an empty user and drop that block's known ChatML tokens; the
    /// suffix equality check is what makes the assumption safe.
    func toolTemplatedHeadIDs(head: [GFTokenizer.Message],
                              tools: [GFTokenizer.FunctionDefinition]) -> [Int32]? {
        guard tokenizer.family == .qwen3_6 || tokenizer.family == .qwen4 else {
            return nil
        }
        let emptyUser = GFTokenizer.Message(role: .user, content: "")
        guard let rendered = try? tokenizer.encodeToolChat(
            messages: head + [emptyUser], tools: tools,
            addGenerationPrompt: false) else { return nil }
        let emptyBlock = tokenizer.encode("<|im_start|>user\n<|im_end|>\n",
                                          addBOS: false)
        guard !emptyBlock.isEmpty, rendered.count > emptyBlock.count,
              rendered.suffix(emptyBlock.count).elementsEqual(emptyBlock) else {
            return nil
        }
        return Array(rendered.prefix(rendered.count - emptyBlock.count))
    }

    func headTokenCount(for request: ValidatedChatRequest,
                        promptIDs: [Int32]) -> Int? {
        let head = Array(request.messages.prefix {
            $0.role == .system || $0.role == .developer
        })
        guard !head.isEmpty else { return nil }
        let headIDs: [Int32]
        if usesToolTemplate(request) {
            guard let rendered = toolTemplatedHeadIDs(head: head,
                                                      tools: request.tools)
            else { return nil }
            headIDs = rendered
        } else {
            guard let body = try? tokenizer.applyChatTemplateBody(head)
            else { return nil }
            headIDs = tokenizer.encode(body, addBOS: false)
        }
        return Self.sharedHeadPrefix(promptIDs: promptIDs, headIDs: headIDs)
    }

    /// The prefix rule, split out so it is testable without a tokenizer.
    static func sharedHeadPrefix(promptIDs: [Int32],
                                 headIDs: [Int32],
                                 minimum: Int = 256) -> Int? {
        guard headIDs.count >= minimum,
              headIDs.count < promptIDs.count,
              promptIDs.starts(with: headIDs) else { return nil }
        return headIDs.count
    }
}
