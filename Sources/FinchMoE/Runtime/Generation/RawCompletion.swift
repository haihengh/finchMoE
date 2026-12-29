import Foundation
import Metal

/// Streaming callbacks from `runRawCompletion`. `.prefill` reports monotonic
/// producer-defined prompt progress; scalar replay reports per token, while a
/// prefill-capable producer may report per internal chunk. `.token` fires per
/// decoded non-stop token; `.tail` carries the detokenizer flush remainder at a
/// stop boundary.
public enum RawDecodeProgress: Sendable {
    case prefill(done: Int, total: Int)
    case token(index: Int, id: Int32, delta: String)
    case tail(String)
}

public enum RawCompletionStart: Sendable, Equatable {
    case reset
    case resume(cachedPromptTokens: Int)
}

/// A mid-reply restart: the runner state plus the logits row that generated
/// the next token. `checkpoint.position` must equal the length of the true
/// token stream being resumed (the KV is rewound there), and the logits are
/// exactly the buffer `sampleOnce` would have read at that point.
///
/// Reply pages are captured during decode (`replyPointInterval`); the
/// producer must run the logits head, because the fused head never writes the
/// row. Restoring replays no prefill at all: the first token is sampled from
/// the saved row, and decode continues from the restored state.
public struct ReplyPointResume: Sendable {
    public let checkpoint: RealForwardRunner.StateCheckpoint
    public let logits: Data

    public init(checkpoint: RealForwardRunner.StateCheckpoint,
                logits: Data) {
        self.checkpoint = checkpoint
        self.logits = logits
    }
}

public struct RawDecodeResult: Sendable {
    public let prefillTokens: Int
    public let cachedPromptTokens: Int
    public let computedPrefillTokens: Int
    public let prefillSeconds: Double
    public let newTokens: Int
    public let decodeSeconds: Double
    public let reason: StopReason
    public let kvPosition: Int
    public let kvBackedTokenIDs: [Int32]
    public let uncommittedBoundaryTokenIDs: [Int32]
}

/// Preallocated per-generation buffers (two 512 KiB vocab buffers plus a token
/// slot) and sampler. A warm session reuses them for every token, avoiding
/// per-token Metal buffer allocation.
///
/// `@unchecked Sendable`: the buffers and sampler are exclusively owned by one
/// generation at a time — the single-in-flight guard upstream is the contract.
public struct RawCompletionScratch: @unchecked Sendable {
    let logits: MTLBuffer
    let probs: MTLBuffer
    let outToken: MTLBuffer
    let sampler: Sampler

    public init(context: MetalContext, vocab: Int,
                logitSoftcap: Float = 30.0) throws {
        guard let logits = context.device.makeBuffer(length: vocab * MemoryLayout<Float16>.size,
                                                     options: .storageModeShared),
              let probs = context.device.makeBuffer(length: vocab * MemoryLayout<Float16>.size,
                                                    options: .storageModeShared),
              let outToken = context.device.makeBuffer(length: MemoryLayout<UInt32>.size,
                                                       options: .storageModeShared)
        else {
            throw ModelError.residentBufferWrapFailed
        }
        self.logits = logits
        self.probs = probs
        self.outToken = outToken
        self.sampler = try Sampler(context: context, vocab: vocab,
                                   logitSoftcap: logitSoftcap)
    }
}

extension RawCompletionScratch {
    /// Elements of the widened f32 vector materialized at a time — 4 MB. See
    /// `writeLogits(to:)` for why this is chunked at all.
    static let logitsDumpChunkElements = 1 << 20

    /// Writes the logits buffer to `path` as raw little-endian f32 — the format
    /// the logits-diff scorer reads.
    ///
    /// The buffer is FP16, the sampler's native width, so this widens on the
    /// way out. Nothing here is on a hot path; a dump happens once per run.
    ///
    /// Chunked rather than materialized whole because at the Qwen 3.8 vocab
    /// (20,000,171) the widened vector is ~80 MB, and it is allocation spikes
    /// that panic this box — the memguard protocol exists for exactly that.
    /// Peak here is one 4 MB chunk.
    public func writeLogits(to path: String) throws {
        let count = logits.length / MemoryLayout<Float16>.size
        let source = logits.contents().bindMemory(to: Float16.self, capacity: count)

        let fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0o644)
        guard fd >= 0 else {
            throw ModelError.posixFailed(call: "open(\(path))", errno: errno)
        }
        defer { close(fd) }

        let capacity = Self.logitsDumpChunkElements
        var chunk = [Float](repeating: 0, count: capacity)
        var offset = 0
        while offset < count {
            let n = min(capacity, count - offset)
            for i in 0..<n { chunk[i] = Float(source[offset + i]) }
            try chunk.withUnsafeBytes { full in
                let raw = UnsafeRawBufferPointer(
                    rebasing: full[0 ..< n * MemoryLayout<Float>.size])
                var written = 0
                while written < raw.count {
                    let wrote = write(fd, raw.baseAddress!.advanced(by: written),
                                      raw.count - written)
                    // A short write is legal and just means "again"; only a
                    // zero or negative result is a failure.
                    guard wrote > 0 else {
                        throw ModelError.posixFailed(
                            call: "write(\(path))", errno: wrote < 0 ? errno : EIO)
                    }
                    written += wrote
                }
            }
            offset += n
        }
    }
}

extension GenerationConfig {
    /// A pure-greedy config can use the fused head's GPU argmax
    /// (`RealForwardRunner.lastGreedyToken`) instead of sampling from the
    /// logits buffer. Anything else needs real logits.
    public var isPureGreedy: Bool {
        temperature == 0 && repetitionPenalty == 1
    }

}

/// Raw-completion prefill + decode loop shared by the CLI and the Mac app.
/// Consumes pre-encoded `promptIds` (BOS + verbatim encode upstream — no chat
/// template). Stop handling, detokenizer flush ordering, and history append
/// ordering are shared by both front ends.
///
/// When the producer runs the fused lm_head (`RealForwardRunner` default) the
/// logits buffer is never written; the loop then requires a pure-greedy config
/// and reads `lastGreedyToken`. Callers with sampling configs must construct
/// the runner with `forceLogitsHead: true`.
///
/// `prefillLogitsDumpPath` writes the final prefill row — the distribution the
/// first generated token is drawn from — before decode begins, which is the
/// last moment that row exists: the first `produce` overwrites the buffer. It
/// needs the logits head for the same reason, and refuses a fused-greedy
/// producer rather than dumping whatever the buffer happened to hold.
public func runRawCompletion(producer: any LogitProducer,
                             tokenizer: GFTokenizer,
                             promptIds: [Int32],
                             config: GenerationConfig,
                             context: MetalContext,
                             scratch: RawCompletionScratch,
                             prefillConfig: PrefillRuntimeConfig = .defaultChunked,
                             multimodal: MultimodalPrefillInput? = nil,
                             prefillCheckpointPositions: [Int] = [],
                             onPrefillCheckpoint: ((Int, RealForwardRunner.StateCheckpoint) -> Void)? = nil,
                             prefillLogitsDumpPath: String? = nil,
                             start: RawCompletionStart = .reset,
                             replyPoint: ReplyPointResume? = nil,
                             replyPointInterval: Int = 0,
                             replyPointStorage: RealForwardRunner.StateCheckpointStorage = .int8,
                             onReplyPoint: ((_ position: Int,
                                             _ tokenIDs: [Int32],
                                             _ checkpoint: RealForwardRunner.StateCheckpoint,
                                             _ logits: Data) -> Void)? = nil,
                             shouldStop: () -> Bool = { false },
                             onProgress: (RawDecodeProgress) -> Void) async throws -> RawDecodeResult {
    try config.validate()
    guard !promptIds.isEmpty else {
        throw GeneratorError.emptyPrompt
    }
    let fusedRunner = producer as? RealForwardRunner
    let fusedGreedy = fusedRunner?.usesFusedGreedyHead == true
    guard !fusedGreedy || config.isPureGreedy else {
        throw PrefillError.unsupportedPrefillSeed(
            "the fused-head producer cannot serve this sampling configuration; use a logits head")
    }

    let cachedPromptTokens: Int
    switch start {
    case .reset:
        cachedPromptTokens = 0
    case .resume(let count):
        guard count > 0, count < promptIds.count else {
            throw GeneratorError.invalidContinuation(
                "cached prompt token count must be greater than zero and less than the effective prompt")
        }
        guard producer is any ContinuableLogitProducer else {
            throw GeneratorError.invalidContinuation(
                "producer does not support continuation")
        }
        cachedPromptTokens = count
    }
    if let replyPoint {
        guard case .reset = start else {
            throw GeneratorError.invalidContinuation(
                "a reply-point resume starts from the runner's saved state; do not also pass a cache start")
        }
        guard producer is RealForwardRunner else {
            throw GeneratorError.invalidContinuation(
                "a reply-point resume requires the real runner")
        }
        guard replyPoint.checkpoint.position == promptIds.count else {
            throw GeneratorError.invalidContinuation(
                "reply point is at \(replyPoint.checkpoint.position) but the prompt stream has \(promptIds.count) tokens")
        }
        guard !fusedGreedy else {
            throw PrefillError.unsupportedPrefillSeed(
                "a reply-point resume needs the logits head; the fused head never writes the row")
        }
        guard replyPoint.logits.count == scratch.logits.length else {
            throw GeneratorError.invalidContinuation(
                "reply-point logits are \(replyPoint.logits.count) B; the scratch row is \(scratch.logits.length) B")
        }
        guard multimodal == nil else {
            throw PrefillError.multimodalUnsupported(
                "a multimodal prompt cannot resume from a reply point")
        }
    }
    if let multimodal {
        guard cachedPromptTokens == 0 else {
            throw PrefillError.multimodalUnsupported(
                "a multimodal prompt cannot resume from a cached text prefix")
        }
        // Gemma's plain-position path carries an empty timeline by design:
        // token `i` uses position `i`, and the producer validates the image
        // blocks against the prompt. Qwen's mRoPE timeline must still name
        // every prompt token here, before any prefill work is submitted.
        if !multimodal.usesPlainPositions {
            guard multimodal.positions.count == promptIds.count else {
                throw PrefillError.multimodalUnsupported(
                    "multimodal positions cover \(multimodal.positions.count) tokens but the prefill covers \(promptIds.count)")
            }
        }
    }
    let computedPrefillTokens = promptIds.count - cachedPromptTokens

    var detok = GFDetokenizer(tokenizer: tokenizer)
    var history = Array(promptIds.prefix(cachedPromptTokens))
    history.reserveCapacity(promptIds.count + config.maxNewTokens)

    if let context = producer as? any ContextWindowReporting,
       promptIds.count + config.maxNewTokens > context.maxContext {
        throw GeneratorError.contextOverflow(prompt: promptIds.count,
                                             maxNew: config.maxNewTokens,
                                             maxContext: context.maxContext)
    }
    if let replyPoint, let runner = producer as? RealForwardRunner {
        // No `reset()` here: it would clear the KV the point's state is
        // relative to. Restore rewinds the cursor and writes the state and
        // the logits row back.
        try runner.restoreReplyPoint(replyPoint.checkpoint,
                                     logits: replyPoint.logits,
                                     into: scratch.logits)
    } else {
        switch start {
        case .reset:
            producer.reset()
        case .resume:
            let continuable = producer as! any ContinuableLogitProducer
            try continuable.prepareForContinuation(expectedPosition: cachedPromptTokens)
        }
    }
    let prefillStart = Date()
    var position = cachedPromptTokens
    var prefillSeed: PrefillSeed?
    let prefillTokens = promptIds[cachedPromptTokens...]
    if replyPoint != nil {
        // The restored KV backs the whole stream, and the saved row is the
        // first token's distribution: no prefill runs at all. `history` still
        // has to name every KV-backed token — the sampler reads it for the
        // repetition penalty and the decode result reports it as the stream
        // the cache holds.
        position = promptIds.count
        prefillSeed = .logitsWritten
        history = Array(promptIds)
        onProgress(.prefill(done: promptIds.count, total: promptIds.count))
    } else {
        switch prefillConfig.mode {
        case .chunked where producer is any ChunkedPrefillRunner:
            let chunked = producer as! any ChunkedPrefillRunner
            let mode: PrefillOutputMode = fusedGreedy ? .greedyIfAvailable : .logits
            // Checkpoints are state + cursor, so they are meaningless on an
            // image-conditioned prompt (its mRoPE timeline and vision mask are
            // per-request), and a producer that is not the real runner has no
            // state to capture.
            let checkpoints = multimodal == nil ? prefillCheckpointPositions : []
            let result: PrefillResult
            if let runner = producer as? RealForwardRunner,
               let onPrefillCheckpoint, !checkpoints.isEmpty {
                result = try await runner.prefillChunked(
                    tokens: prefillTokens,
                    startPosition: position,
                    outputMode: mode,
                    config: prefillConfig,
                    into: scratch.logits,
                    checkpointPositions: checkpoints,
                    onProgress: { done in
                        onProgress(.prefill(done: cachedPromptTokens + done,
                                            total: promptIds.count))
                    },
                    onCheckpoint: onPrefillCheckpoint)
            } else {
                result = try await chunked.prefillChunked(tokens: prefillTokens,
                                                          startPosition: position,
                                                          outputMode: mode,
                                                          config: prefillConfig,
                                                          into: scratch.logits,
                                                          onProgress: { done in
                    onProgress(.prefill(done: cachedPromptTokens + done,
                                        total: promptIds.count))
                }, multimodal: multimodal)
            }
            if mode == .logits, result.seed != .logitsWritten {
                throw PrefillError.unsupportedPrefillSeed(
                    "RawCompletion chunked prefill requested logits but producer returned \(result.seed)")
            }
            if case .greedyToken = result.seed, !config.isPureGreedy {
                throw PrefillError.unsupportedPrefillSeed(
                    "RawCompletion chunked prefill returned a greedy token for a sampling config")
            }
            position = result.newPosition
            prefillSeed = result.seed
            history.append(contentsOf: prefillTokens)
        case .chunked:
            throw PrefillError.chunkedUnsupported(
                PrefillError.chunkedRequiresChunkedRunnerReason)
        case .off:
            guard multimodal == nil else {
                throw PrefillError.multimodalUnsupported(
                    "multimodal prompts require chunked prefill")
            }
            for t in prefillTokens {
                try Task.checkCancellation()
                try await producer.produce(token: t, position: position, into: scratch.logits)
                position += 1
                history.append(t)
                onProgress(.prefill(done: position, total: promptIds.count))
            }
        }
    }

    // Dumped here and not later: this is the window in which the buffer holds
    // the final prefill row, and the one in which the plane the row
    // fingerprints describe is still the prefill's. Decode overwrites both on
    // its first `produce`.
    //
    // The drain is shared and unconditional across the two dumps, but each is
    // requested by its own environment variable — the row fingerprints are
    // useful on a run that never asked for logits, and the reverse. (The first
    // version of this nested one inside the other's `if let`, so `FQ_ROW_HASH`
    // alone wrote nothing.)
    if prefillLogitsDumpPath != nil || producer.wantsRowHashesDump {
        guard !fusedGreedy || prefillLogitsDumpPath == nil else {
            throw PrefillError.unsupportedPrefillSeed(
                "a prefill logits dump needs the logits head, but this producer is fused-greedy")
        }
        // Reading a GPU-written buffer on the host needs the GPU to be done
        // with it: `prefillChunked` returns with its last chunk still in
        // flight (unlike `produce`, which guarantees completion), so without
        // this a dump reads a buffer that may still be being written.
        //
        // This is a latent-race fix, not the explanation for the run-to-run
        // difference in long-prompt dumps: that difference survived this fix,
        // survived the removal of the QSA selector entirely (`FQ_QSA_OFF`, a
        // pair at 354-360 s of prefill differing in 246,482 of 248,320 logits),
        // and survived every chunk size tried. It tracks elapsed prefill time
        // and nothing else tried so far — see KV-15 in
        // docs/experiments/summaries/05-attention-and-kv-cache.md.
        producer.drainGPU()
        producer.dumpRowHashes()
        if let prefillLogitsDumpPath {
            try scratch.writeLogits(to: prefillLogitsDumpPath)
        }
    }

    let decodeStart = Date()
    let prefillSeconds = decodeStart.timeIntervalSince(prefillStart)
    var stopMatcher = StreamingStopMatcher(stops: config.stopStrings)
    var generated = 0
    var reason: StopReason = .maxTokens
    var uncommittedBoundaryTokenIDs: [Int32] = []

    while true {
        try Task.checkCancellation()

        let tokenID: Int32
        if generated == 0, let seed = prefillSeed {
            switch seed {
            case .greedyToken(let token):
                tokenID = Int32(bitPattern: token)
            case .logitsWritten:
                tokenID = sampleOnce(scratch: scratch, context: context,
                                     history: history, config: config, position: generated)
            }
        } else if fusedGreedy {
            tokenID = Int32(bitPattern: fusedRunner!.lastGreedyToken)
        } else {
            tokenID = sampleOnce(scratch: scratch, context: context,
                                 history: history, config: config, position: generated)
        }
        generated += 1
        uncommittedBoundaryTokenIDs = [tokenID]

        if tokenizer.stopTokenIDs.contains(tokenID) || config.extraStopTokens.contains(tokenID) {
            if tokenID == tokenizer.endOfTurnID {
                reason = .endOfTurn
            } else if tokenID == tokenizer.toolResponseID {
                reason = .toolCalls
            } else {
                reason = .eos
            }
            let tail = stopMatcher.push(detok.flush()) + stopMatcher.finish()
            if !tail.isEmpty { onProgress(.tail(tail)) }
            break
        }

        let delta = detok.push(tokenID)
        let visible = stopMatcher.push(delta)
        onProgress(.token(index: generated - 1, id: tokenID, delta: visible))

        let hitStopString = stopMatcher.isStopped || shouldStop()
        let hitMax = generated >= config.maxNewTokens
        if hitStopString || hitMax {
            let tail = stopMatcher.push(detok.flush()) + stopMatcher.finish()
            if !tail.isEmpty { onProgress(.tail(tail)) }
            reason = hitStopString ? .stopString : .maxTokens
            break
        }

        history.append(tokenID)
        try await producer.produce(token: tokenID, position: position, into: scratch.logits)
        position += 1
        uncommittedBoundaryTokenIDs.removeAll(keepingCapacity: true)
        if let onReplyPoint, replyPointInterval > 0,
           generated % replyPointInterval == 0,
           generated < config.maxNewTokens,
           let runner = producer as? RealForwardRunner,
           !fusedGreedy {
            // `produce` guarantees completion: the state is exactly at
            // `position` (the prefix just written) and the logits row is the
            // one that will sample the next token.
            let checkpoint = runner.captureStateCheckpoint(storage: replyPointStorage)
            let logits = Data(bytes: scratch.logits.contents(),
                              count: scratch.logits.length)
            onReplyPoint(position, history, checkpoint, logits)
        }
    }

    return RawDecodeResult(prefillTokens: promptIds.count,
                           cachedPromptTokens: replyPoint != nil
                               ? promptIds.count : cachedPromptTokens,
                           computedPrefillTokens: replyPoint != nil
                               ? 0 : computedPrefillTokens,
                           prefillSeconds: prefillSeconds,
                           newTokens: generated,
                           decodeSeconds: Date().timeIntervalSince(decodeStart),
                           reason: reason,
                           kvPosition: position,
                           kvBackedTokenIDs: history,
                           uncommittedBoundaryTokenIDs: uncommittedBoundaryTokenIDs)
}

private func sampleOnce(scratch: RawCompletionScratch, context: MetalContext,
                        history: [Int32], config: GenerationConfig, position: Int) -> Int32 {
    let cb = context.queue.makeCommandBuffer()!
    scratch.sampler.sample(commandBuffer: cb, logits: scratch.logits, probs: scratch.probs,
                           history: history, config: config, position: position,
                           outToken: scratch.outToken)
    cb.commit(); cb.waitUntilCompleted()
    return Int32(bitPattern: scratch.outToken.contents().load(as: UInt32.self))
}
