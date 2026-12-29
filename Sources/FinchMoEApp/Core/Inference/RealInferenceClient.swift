import Foundation
import Metal
import FinchMoE
import FinchMoEVision
import Synchronization

final class GenerationTaskRegistry: Sendable {
    private struct Entry: Sendable {
        let id: UUID
        var task: Task<Void, Never>?
    }

    private let state = Mutex<Entry?>(nil)

    func reserve(_ id: UUID) -> Bool {
        state.withLock { entry in
            guard entry == nil else { return false }
            entry = Entry(id: id, task: nil)
            return true
        }
    }

    func attach(_ task: Task<Void, Never>, to id: UUID) {
        let shouldCancel = state.withLock { entry -> Bool in
            guard entry?.id == id else { return true }
            entry?.task = task
            return false
        }
        if shouldCancel { task.cancel() }
    }

    func take(_ id: UUID) -> Task<Void, Never>? {
        state.withLock { entry in
            guard entry?.id == id else { return nil }
            defer { entry = nil }
            return entry?.task
        }
    }

    func takeCurrent() -> Task<Void, Never>? {
        state.withLock { entry in
            defer { entry = nil }
            return entry?.task
        }
    }

    func clear(_ id: UUID) {
        state.withLock { entry in
            if entry?.id == id { entry = nil }
        }
    }

}

/// Real-model inference client for the Mac app. Wraps the same raw-completion
/// loop the CLI uses (`runRawCompletion`, BOS + verbatim encode, no chat
/// template) behind the `AppInferenceClient` event stream, with an explicit
/// load lifecycle so the resident weights stay warm across generations.
public final class RealInferenceClient: AppModelLifecycleClient,
    AppModelIntegrityReporting, AppInferenceMemoryReporting, @unchecked Sendable {
    private let session: RealInferenceSession
    private let memorySampler: AppMemorySampler
    /// The device the loaded model allocated its buffers on. Held outside the
    /// actor so `currentInferenceMemoryBytes` can answer synchronously from
    /// the main actor (the header samples it once a second).
    private let deviceBox = Mutex<MTLDevice?>(nil)
    private let generationTasks = GenerationTaskRegistry()
    private let integrity = Mutex<String?>(nil)
    /// The reply pages of the last generation, readable from the main actor
    /// without hopping onto the session actor.
    private let replyPageBox = Mutex<AppReplyPages>(.empty)

    public init(memorySampler: AppMemorySampler = AppMemorySampler(),
                promptReuseEnabled: Bool = RealInferenceClient.defaultPromptReuseEnabled) {
        self.memorySampler = memorySampler
        self.session = RealInferenceSession(promptReuseEnabled: promptReuseEnabled)
    }

    /// Prompt reuse is on unless the process opts out with
    /// `FQ_DISABLE_PROMPT_REUSE`. The environment variable is the A/B switch
    /// for manual runs and the install-gated tests, in the same spirit as the
    /// engine's `FQ_` counter variables; callers that need it per instance can
    /// pass `promptReuseEnabled` directly.
    public static var defaultPromptReuseEnabled: Bool {
        ProcessInfo.processInfo.environment["FQ_DISABLE_PROMPT_REUSE"] == nil
    }

    public var modelIntegrityDescription: String? {
        integrity.withLock { $0 }
    }

    public func ensureLoaded(modelDirectory: URL,
                             maxContextTokens: Int,
                             options: AppRuntimeOptions,
                             forceLogitsHead: Bool,
                             onState: @escaping @Sendable (AppModelLoadState) -> Void) async throws {
        let replaced = try await session.ensureLoaded(
            key: SessionLoadKey(directory: modelDirectory.standardizedFileURL,
                                maxContext: maxContextTokens,
                                options: options,
                                forceLogitsHead: forceLogitsHead),
            onState: onState)
        // A replacement invalidates the pages the old runner captured; a
        // repeat load of the same session keeps them.
        if replaced {
            replyPageBox.withLock { $0 = .empty }
        }
        // Copied out of the actor rather than read on demand: the session
        // outlives this call, and a caller that asks later should see what the
        // *current* load decided, not what a previous one did.
        let description = await session.integrityDescription
        integrity.withLock { $0 = description }
        if let device = await session.metalDevice() {
            deviceBox.withLock { $0 = device }
        }
    }

    /// The engine's live memory as the app should show it.
    ///
    /// The model's `model_weights.bin` is `mmap`ed read-only and wrapped in a
    /// Metal buffer. Those are *clean* file-backed pages: `phys_footprint`
    /// excludes them deliberately, and on a memory-pressured iOS device
    /// `resident_size` can be small too even though the engine's working set
    /// is the whole mapping. `MTLDevice.currentAllocatedSize` counts the
    /// buffers themselves — the resident mapping plus every expert-cache
    /// slot, KV cache and scratch buffer — which is the number a user means
    /// by "how much RAM is the model using".
    ///
    /// `max` rather than a sum: the same bytes can appear in both the
    /// process's resident accounting and the device's allocation ledger, and
    /// adding them would double-count the dirty buffers.
    public var currentInferenceMemoryBytes: UInt64? {
        let measured = memorySampler.sample()
        let allocated = deviceBox.withLock { $0 }.map {
            UInt64(max(0, $0.currentAllocatedSize))
        }
        switch (measured, allocated) {
        case let (measured?, allocated?):
            return max(measured, allocated)
        case let (measured?, nil):
            return measured
        case let (nil, allocated?):
            return allocated > 0 ? allocated : nil
        case (nil, nil):
            return nil
        }
    }

    public func unload() async {
        await session.unload()
        integrity.withLock { $0 = nil }
        replyPageBox.withLock { $0 = .empty }
    }

    public func generate(_ request: AppGenerationRequest) -> AsyncThrowingStream<AppInferenceEvent, Error> {
        AsyncThrowingStream { continuation in
            let generationID = UUID()
            guard generationTasks.reserve(generationID) else {
                continuation.yield(.failed(.generationInFlight, partial: nil))
                continuation.finish(throwing: AppInferenceError.generationInFlight)
                return
            }
            let task = Task { [self] in
                await session.run(
                    request: request,
                    memorySampler: memorySampler,
                    onReplyPages: { pages in
                        self.replyPageBox.withLock { $0 = pages }
                    },
                    continuation: continuation)
                generationTasks.clear(generationID)
            }
            generationTasks.attach(task, to: generationID)

            continuation.onTermination = { [generationTasks] _ in
                generationTasks.take(generationID)?.cancel()
            }
        }
    }

    public func cancel() {
        generationTasks.takeCurrent()?.cancel()
    }

}

extension RealInferenceClient: AppInferenceReplyPaging {
    public var replyPages: AppReplyPages {
        replyPageBox.withLock { $0 }
    }
}

struct SessionLoadKey: Equatable, Sendable {
    var directory: URL
    var maxContext: Int
    var options: AppRuntimeOptions
    var forceLogitsHead: Bool

    init(directory: URL,
         maxContext: Int,
         options: AppRuntimeOptions,
         forceLogitsHead: Bool = false) {
        self.directory = directory.standardizedFileURL
        self.maxContext = maxContext
        self.options = options
        self.forceLogitsHead = forceLogitsHead
    }
}

struct TokenizerDirectoryCache: Equatable, Sendable {
    private(set) var directory: URL?

    func shouldReload(for modelDirectory: URL) -> Bool {
        directory != modelDirectory.standardizedFileURL
    }

    mutating func markLoaded(for modelDirectory: URL) {
        directory = modelDirectory.standardizedFileURL
    }

    mutating func clear() {
        directory = nil
    }
}

/// Owns the loaded model and serializes load / unload / generate. All Metal
/// command-buffer waits happen inside this actor, off the main actor; one
/// cooperative-pool thread is occupied for the duration of a generation,
/// which is acceptable for the app's single session. The 8 GB rule lives
/// here: a reload releases the loaded model, runner, and scratch before constructing
/// replacements, so two models are never alive at once.
actor RealInferenceSession {
    private let promptReuseEnabled: Bool
    private var promptCache = SessionPromptCache()
    /// Turn-boundary states for regenerate and edits (Phase 7). A point is
    /// ~29 MB coded on Qwen 3.8 before its QSA timeline; at 32K the coded
    /// timeline adds ~66 MB, so 128 MB keeps one long-context point (or
    /// several short ones).
    private var checkpointLadder = PrefillCheckpointLadder(
        capacity: 2, byteBudget: 128 << 20)
    /// Reply pages of the generation in flight or just finished: checkpoints
    /// captured inside the reply, with the logits row each position samples
    /// from, so a mid-reply regenerate costs no prefill. Bounded by the coded
    /// state (~16 MB on 3.6, ~29 MB on 3.8 short-context; up to ~73–98 MB at
    /// 32K); the newest pages survive, since regenerating from the tail of a
    /// reply is the common case.
    private var replyPages = ReplyPageStore()
    private var loadedKey: SessionLoadKey?
    private var ctx: MetalContext?
    private var tokenizer: GFTokenizer?
    private var tokenizerDirectoryCache = TokenizerDirectoryCache()
    private var runner: RealForwardRunner?
    private var scratch: RawCompletionScratch?
    /// Lazily loaded only when a request carries an image; a text-only session
    /// never maps the vision payload.
    private var visionEngine: VisionEngine?
    /// The payload's placeholder-token id, kept even after the tower itself is
    /// released: replayed images can be resolved from the embedding cache
    /// without mapping the 0.9 GB of vision weights again.
    private var cachedImageTokenID: Int32?
    /// Tower output per attachment id, so replaying an image from history does
    /// not re-run the tower on every follow-up. Bounded to a handful of images.
    private var visionEmbeddingCache: [UUID: VisionEngine.ImageEmbedding] = [:]
    private var visionEmbeddingOrder: [UUID] = []
    /// What the last successful load resolved the verification policy to. Held
    /// here because the `Model` that knows is released on the next reload, and
    /// the diagnostics pane reports on the load that is still resident.
    private(set) var integrityDescription: String?

    init(promptReuseEnabled: Bool) {
        self.promptReuseEnabled = promptReuseEnabled
    }

    /// Loads the model, or returns without work when the requested session is
    /// already resident. The result says whether a new runner was installed:
    /// a replacement invalidates everything the old one captured, including
    /// the reply-page snapshot the UI reads.
    @discardableResult
    func ensureLoaded(key: SessionLoadKey,
                      onState: @Sendable (AppModelLoadState) -> Void) async throws -> Bool {
        if loadedKey == key, runner != nil { return false }

        // The runner about to be replaced is the only thing that can still
        // make the retained prefix mean anything.
        promptCache.invalidate()
        checkpointLadder.invalidate()
        replyPages.invalidate()
        runner = nil
        scratch = nil
        visionEngine = nil
        cachedImageTokenID = nil
        visionEmbeddingCache.removeAll()
        visionEmbeddingOrder.removeAll()
        loadedKey = nil

        let start = Date()
        do {
            onState(.loading(.validatingDirectory))
            let manifest = key.directory.appendingPathComponent("manifest.json")
            guard FileManager.default.fileExists(atPath: manifest.path) else {
                throw AppInferenceError.modelNotFound(key.directory.path)
            }

            onState(.loading(.tokenizer))
            if tokenizer == nil || tokenizerDirectoryCache.shouldReload(for: key.directory) {
                do {
                    tokenizer = try await Self.loadTokenizer(for: key.directory)
                    tokenizerDirectoryCache.markLoaded(for: key.directory)
                } catch {
                    throw AppInferenceError.tokenizerUnavailable("\(error)")
                }
            }
            try Task.checkCancellation()

            onState(.loading(.verifyingWeights))
            let runtimeConfiguration = try key.options.resolvedRuntimeConfiguration(
                forceLogitsHead: key.forceLogitsHead)
            let context: MetalContext
            if let ctx {
                context = ctx
            } else {
                context = try MetalContext()
                ctx = context
            }
            let loadedModel = try Model.load(
                directoryURL: key.directory,
                device: context.device,
                expecting: try ManifestReader.detectPreset(directoryURL: key.directory),
                streamingMode: .pread(slotCount: runtimeConfiguration.expertCacheSlots),
                expertCachePolicy: runtimeConfiguration.modelExpertCachePolicy,
                prefillRing: runtimeConfiguration.prefillRing,
                integrityPolicy: key.options.modelVerification.runtimeValue)
            try Task.checkCancellation()

            onState(.loading(.preparingRunner))
            let loadedRunner = try RealForwardRunner(
                model: loadedModel,
                context: context,
                maxContext: key.maxContext,
                runtimeConfiguration: runtimeConfiguration)
            let loadedScratch = try RawCompletionScratch(context: context,
                                                         vocab: loadedModel.config.vocabSize,
                                                         logitSoftcap: Float(loadedModel.config.finalLogitSoftcap))
            try Task.checkCancellation()

            runner = loadedRunner
            scratch = loadedScratch
            loadedKey = key
            integrityDescription = loadedModel.integrityOutcome.logDescription
            onState(.ready(modelDirectory: key.directory,
                           loadSeconds: Date().timeIntervalSince(start)))
            return true
        } catch is CancellationError {
            throw CancellationError()
        } catch let appError as AppInferenceError {
            onState(.failed(appError))
            throw appError
        } catch {
            let appError = AppInferenceError.modelLoadFailed("\(error)")
            onState(.failed(appError))
            throw appError
        }
    }

    private static func loadTokenizer(for modelDirectory: URL) async throws -> GFTokenizer {
        try await GFTokenizer.load(forModelDirectory: modelDirectory)
    }

    static func forceLogitsHead(for request: AppGenerationRequest) -> Bool {
        !request.isPureGreedy
    }

    static func generationConfig(for request: AppGenerationRequest,
                                 maxNewTokens: Int? = nil) -> GenerationConfig {
        GenerationConfig(maxNewTokens: maxNewTokens ?? request.maxNewTokens,
                         temperature: request.temperature,
                         topK: request.topK,
                         topP: request.topP,
                         repetitionPenalty: request.repetitionPenalty)
    }

    /// Tokens between reply-page captures. Each page costs one int8 state
    /// encode (~23 ms release on 3.8) plus the coded state held (~16 MB on
    /// 3.6, ~29 MB on 3.8), so the interval trades mid-reply regenerate
    /// granularity against decode time and memory: every 64 tokens is about
    /// 0.4 ms per token, and `ReplyPageStore` keeps the newest few pages.
    static let replyPageTokens = 64

    /// The ladder point a turn records: the last whole 32-token page before
    /// the prompt's end, so a regenerate re-prefills at most one page. The
    /// point sits before the chat template's reply tail whenever the tail
    /// fits inside that page, which is what keeps its token prefix stable
    /// across turns. Short prompts skip the ladder: a point costs ~29 MB on
    /// 3.8 and a capture pass, and re-prefilling 1,024 tokens is only a few
    /// seconds — the point starts paying for itself past that.
    static func turnBoundaryCheckpointPosition(promptTokenCount: Int) -> Int? {
        PrefillCheckpointPolicy.turnBoundary(promptTokenCount: promptTokenCount)
    }

    /// Every whole 4,096-token mark of a long prompt, plus the turn boundary.
    /// A mark is where a cancelled prefill can retry from: the chunked
    /// prefill checks cancellation between chunks, so the last captured mark
    /// is the most progress a Stop can preserve.
    static func checkpointPositions(promptTokenCount: Int,
                                    turnBoundary: Int?) -> [Int] {
        PrefillCheckpointPolicy.positions(promptTokenCount: promptTokenCount,
                                          turnBoundary: turnBoundary)
    }

    static func effectiveMaxNewTokens(requested: Int,
                                      promptTokenCount: Int,
                                      maxContext: Int) -> Int {
        min(requested, max(0, maxContext - promptTokenCount))
    }

    /// The messages handed to the tokenizer's chat template: the replayed
    /// conversation followed by the new question.
    static func chatMessages(prompt: String,
                             history: [AppChatTurn]) -> [GFTokenizer.Message] {
        history.map { turn in
            GFTokenizer.Message(
                role: turn.role == .user ? .user : .assistant,
                content: turn.text)
        } + [GFTokenizer.Message(role: .user, content: prompt)]
    }

    /// Drops the oldest turns until `fits` accepts what is left.
    ///
    /// Turns go in pairs: a replayed assistant reply with no question in front
    /// of it is not a conversation the model ever saw, so the trim removes the
    /// oldest user turn and its answer together.
    static func trimmedHistory(
        _ history: [AppChatTurn],
        fits: ([AppChatTurn]) -> Bool
    ) -> [AppChatTurn] {
        var candidate = history
        while !candidate.isEmpty {
            if fits(candidate) { return candidate }
            candidate.removeFirst(min(2, candidate.count))
        }
        return []
    }

    func unload() {
        promptCache.invalidate()
        checkpointLadder.invalidate()
        replyPages.invalidate()
        runner = nil
        scratch = nil
        visionEngine = nil
        cachedImageTokenID = nil
        visionEmbeddingCache.removeAll()
        visionEmbeddingOrder.removeAll()
        tokenizer = nil
        tokenizerDirectoryCache.clear()
        loadedKey = nil
        integrityDescription = nil
    }

    /// The device the loaded model allocated its buffers on. The client's
    /// memory readout samples its `currentAllocatedSize`, which includes the
    /// mmap-backed resident weights that process footprint accounting can
    /// leave out.
    func metalDevice() -> MTLDevice? {
        ctx?.device
    }

    private func visionEngine(for directory: URL) throws -> VisionEngine {
        if let visionEngine { return visionEngine }
        guard let ctx else {
            throw AppInferenceError.modelLoadFailed("session lost its Metal context")
        }
        guard VisionEngine.isAvailable(modelDirectory: directory) else {
            throw AppInferenceError.visionUnsupported(
                "This model install has no vision payload. Choose a Vision model to attach images.")
        }
        do {
            let engine = try VisionEngine(modelDirectory: directory,
                                          device: ctx.device,
                                          queue: ctx.queue)
            visionEngine = engine
            return engine
        } catch {
            throw AppInferenceError.modelLoadFailed("vision engine: \(error)")
        }
    }

    /// Images in prompt order that are not already in the embedding cache.
    private func imagesNeedingEncoding(
        _ request: AppGenerationRequest
    ) -> [AppImageAttachment] {
        (request.history.flatMap(\.images) + request.images)
            .filter { visionEmbeddingCache[$0.id] == nil }
    }

    private func encodeVisionImages(
        _ request: AppGenerationRequest,
        engine: VisionEngine?
    ) throws -> [UUID: VisionEngine.ImageEmbedding] {
        var result: [UUID: VisionEngine.ImageEmbedding] = [:]
        for image in request.history.flatMap(\.images) + request.images {
            if let cached = visionEmbeddingCache[image.id] {
                result[image.id] = cached
                continue
            }
            guard let engine else {
                // `imagesNeedingEncoding` decides whether the tower is
                // loaded; an uncached image without one is a programming
                // error, not a user error.
                throw AppInferenceError.visionUnsupported(
                    "An attached image needs the vision tower, but it is not loaded.")
            }
            do {
                let embedding = try engine.encode(imageData: image.data)
                result[image.id] = embedding
                visionEmbeddingCache[image.id] = embedding
                visionEmbeddingOrder.append(image.id)
                while visionEmbeddingOrder.count > 8 {
                    let evicted = visionEmbeddingOrder.removeFirst()
                    visionEmbeddingCache.removeValue(forKey: evicted)
                }
            } catch {
                throw AppInferenceError.invalidRequest(
                    "Could not read an attached image: \(error)")
            }
        }
        return result
    }

    func run(request: AppGenerationRequest,
             memorySampler: AppMemorySampler,
             onReplyPages: @escaping @Sendable (AppReplyPages) -> Void = { _ in },
             continuation: AsyncThrowingStream<AppInferenceEvent, Error>.Continuation) async {
        // A new run invalidates what the UI could offer: pages belong to the
        // previous reply, and the KV they sit on is about to move. A fork
        // still resolves from the session's own store before the first token.
        onReplyPages(.empty)
        // Image embedding injection is a chunked-prefill feature; a user who
        // turned prefill off still gets a working image turn.
        let hasImages = request.hasImageContent
        // The catch paths report the prefill mode that was actually in use. It
        // keeps the user setting until the loaded tokenizer lets us choose the
        // image-turn chunk below.
        var prefillConfig = request.runtimeOptions.prefillConfig
        let progress = ProgressState()
        do {
            try request.validate()
            let requestKey = SessionLoadKey(
                directory: request.modelDirectory.standardizedFileURL,
                maxContext: request.maxContextTokens,
                options: request.runtimeOptions,
                forceLogitsHead: Self.forceLogitsHead(for: request))
            guard let loadedKey else { throw AppInferenceError.modelNotLoaded }
            guard loadedKey == requestKey else { throw AppInferenceError.reloadRequired }
            guard let runner, let tokenizer, let ctx, let scratch else {
                throw AppInferenceError.modelLoadFailed("session lost its loaded state")
            }

            // The image turn must not grow the chunk past the configured one:
            // prefill scratch is the difference between fitting and hitting
            // jetsam on a device, and the 3.8-vision cap pins its own chunk.
            // Gemma is different: an image span cannot cross a chunk boundary,
            // so a Gemma image turn needs at least 512 tokens (the largest
            // shipped image run is 280). Text-only turns keep the user setting.
            let promptStyle = AppVisionPromptStyle.forTokenizer(tokenizer)
            if hasImages {
                let requested = request.runtimeOptions.prefillChunkTokens
                let chunk = promptStyle == .gemma
                    ? min(max(requested, 512),
                          PrefillRuntimeConfig.defaultChunked.chunkTokens)
                    : min(requested,
                          PrefillRuntimeConfig.defaultChunked.chunkTokens)
                prefillConfig = .production(chunkTokens: chunk)
            } else {
                prefillConfig = request.runtimeOptions.prefillConfig
            }
            let executedPrefillMode: PrefillExecutedMode =
                prefillConfig.mode == .chunked ? .chunked : .off
            let prefillDiagnostics = PrefillExecutionDiagnostics(
                config: prefillConfig,
                executedMode: executedPrefillMode,
                kvStorageMode: .fp16)

            // The whole conversation is replayed every turn, so a long chat can
            // outgrow the window. Oldest exchanges are dropped until the
            // rendered prompt still leaves room for an answer, because a
            // prompt that exactly fills the context generates nothing.
            let answerReserve = min(request.maxNewTokens,
                                    max(1, runner.maxContext / 4))
            let messages: [GFTokenizer.Message]
            let promptIds: [Int32]
            let start: RawCompletionStart
            let cachedPromptTokens: Int
            var multimodal: MultimodalPrefillInput?
            let visionTurn = hasImages
            /// A mid-reply fork: the page's state and saved row replace the
            /// prompt render, and no prefill runs.
            var replyResume: ReplyPointResume?
            /// The visible reply text before the fork's page.
            var replyForkPrefixText: String?

            if hasImages {
                // Only an uncached image needs the tower. Replayed images are
                // served from `visionEmbeddingCache`, and after a phone turn
                // the tower itself is released, so a follow-up must not load
                // it just to look at the token id.
                let missing = imagesNeedingEncoding(request)
                let imageTokenID: Int32
                if missing.isEmpty, let cached = cachedImageTokenID {
                    imageTokenID = cached
                } else {
                    let engine = try visionEngine(for: request.modelDirectory)
                    cachedImageTokenID = engine.imageTokenID
                    imageTokenID = engine.imageTokenID
                }
                let embeddings = try encodeVisionImages(request, engine: visionEngine)
                let tokenCounts = embeddings.mapValues { $0.tokenCount }
                let fits: ([AppChatTurn]) -> Bool = { candidate in
                    let candidateMessages = AppVisionPromptBuilder.messages(
                        history: candidate, prompt: request.prompt,
                        images: request.images, tokenCounts: tokenCounts,
                        style: promptStyle)
                    guard let rendered = try? tokenizer.applyChatTemplate(candidateMessages)
                    else { return false }
                    return tokenizer.encode(rendered, addBOS: false).count + answerReserve
                        <= runner.maxContext
                }
                let history = Self.trimmedHistory(request.history, fits: fits)
                let plan = try AppVisionPromptBuilder.build(
                    history: history,
                    prompt: request.prompt,
                    images: request.images,
                    tokenCounts: tokenCounts,
                    embeddings: embeddings,
                    tokenizer: tokenizer,
                    imageTokenID: imageTokenID,
                    device: ctx.device,
                    queue: ctx.queue)
                messages = plan.messages
                promptIds = plan.promptIDs
                multimodal = plan.multimodal
                start = .reset
                cachedPromptTokens = 0
                // An image-conditioned KV prefix cannot be identified by token
                // ids alone, so image turns never reuse or publish the cache,
                // and a text checkpoint cannot satisfy their mRoPE timeline.
                promptCache.invalidate()
                checkpointLadder.invalidate()
                replyPages.invalidate()
                runner.reset()
                #if canImport(UIKit)
                // The tower's ~0.9 GB is only needed to encode an uncached
                // image. Release it before the text prefill and decode so
                // that memory belongs to KV, scratch and the expert cache.
                // `cachedImageTokenID` and the embedding cache keep replayed
                // images working; a new image loads the tower again.
                visionEngine = nil
                #endif
            } else if let pagePosition = request.replyPagePosition {
                // A mid-reply fork: the conversation did not grow, the reply
                // is being replaced from a point inside it. The page's exact
                // token stream is the prompt, so the retained KV must still
                // back it; the checkpoint restore rewinds the cursor and the
                // saved logits row samples the next token without a prefill.
                guard promptReuseEnabled, request.promptReuseEnabled else {
                    throw AppInferenceError.invalidRequest(
                        "A reply-page regenerate needs prompt reuse: it resumes the retained KV.")
                }
                guard !request.isPureGreedy else {
                    throw AppInferenceError.invalidRequest(
                        "A reply-page regenerate needs sampling: the greedy fused head never writes the logits row a page resumes from.")
                }
                guard let page = replyPages.page(at: pagePosition) else {
                    throw AppInferenceError.invalidRequest(
                        "That reply page is no longer available.")
                }
                guard let entry = promptCache.entry,
                      entry.kvPosition >= pagePosition,
                      entry.kvBackedTokenIDs.count >= pagePosition,
                      entry.kvBackedTokenIDs.prefix(pagePosition)
                        .elementsEqual(page.tokenIDs) else {
                    replyPages.invalidate()
                    throw AppInferenceError.invalidRequest(
                        "The conversation moved past that reply page; regenerate from the top instead.")
                }
                // Pages past the fork describe rows about to be overwritten.
                replyPages.truncate(after: pagePosition)
                messages = entry.inputMessages
                promptIds = page.tokenIDs
                start = .reset
                cachedPromptTokens = pagePosition
                replyResume = ReplyPointResume(checkpoint: page.checkpoint,
                                               logits: page.logits)
                replyForkPrefixText = request.prompt
            } else {
                let fits: ([AppChatTurn]) -> Bool = { candidate in
                    guard let rendered = try? tokenizer.applyChatTemplate(
                        Self.chatMessages(prompt: request.prompt, history: candidate))
                    else { return false }
                    return tokenizer.encode(rendered, addBOS: false).count + answerReserve
                        <= runner.maxContext
                }
                let history = Self.trimmedHistory(request.history, fits: fits)
                messages = Self.chatMessages(prompt: request.prompt, history: history)
                let renderedPrompt = try tokenizer.applyChatTemplate(messages)
                let renderedPromptIDs = tokenizer.encode(renderedPrompt, addBOS: false)

                // How this turn starts: on the retained prefix when it can be
                // proven to match what decode wrote, otherwise from scratch. A
                // miss also drops the entry — the reset below is what makes it
                // unusable. The request flag is the user's setting (live, per
                // turn); the stored one is the process-level override.
                var resolved: (promptIDs: [Int32], start: RawCompletionStart, cached: Int)?
                if promptReuseEnabled, request.promptReuseEnabled {
                    switch promptCache.match(sessionKey: loadedKey,
                                             messages: messages,
                                             renderedPromptIDs: renderedPromptIDs) {
                    case .prefixHit(let cached):
                        resolved = (renderedPromptIDs, .resume(cachedPromptTokens: cached), cached)
                    case .continuation(let cached, let backed, let boundary, let reason, let content):
                        var bridge = tokenizer.encodeTextContinuation(userContent: content)
                        if reason == .maxTokens {
                            bridge = [boundary] + bridge
                        } else if bridge.first != boundary {
                            // The re-rendered turn does not line up with what
                            // decode sampled; do not resume from a guess.
                            break
                        }
                        resolved = (backed + bridge,
                                    .resume(cachedPromptTokens: cached),
                                    cached)
                    case .miss:
                        break
                    }

                    // A stored turn-boundary state can fork from a shorter
                    // prefix than the retained KV: regenerate (the same
                    // prompt again) and edits whose change falls after a
                    // point. The KV is positional, so the restore rewinds the
                    // cursor and this turn's prefill overwrites the suffix.
                    if resolved == nil,
                       let point = checkpointLadder.match(renderedPromptIDs) {
                        do {
                            try runner.restoreStateCheckpoint(point.checkpoint)
                            resolved = (renderedPromptIDs,
                                        .resume(cachedPromptTokens: point.position),
                                        point.position)
                        } catch {
                            // The cursor no longer reaches the point (the
                            // runner was reset since it was taken): cold path.
                        }
                    }
                }
                if let resolved {
                    promptIds = resolved.promptIDs
                    start = resolved.start
                    cachedPromptTokens = resolved.cached
                } else {
                    promptCache.invalidate()
                    checkpointLadder.invalidate()
                    runner.reset()
                    promptIds = renderedPromptIDs
                    start = .reset
                    cachedPromptTokens = 0
                }
                // This turn's reply starts a fresh page set. A fork keeps the
                // previous set (truncated) instead.
                replyPages.begin(promptTokenCount: promptIds.count)
            }
            progress.promptTokenCount = promptIds.count
            guard promptIds.count < runner.maxContext else {
                throw AppInferenceError.contextOverflow(prompt: promptIds.count,
                                                        maxNew: request.maxNewTokens,
                                                        maxContext: runner.maxContext)
            }
            memorySampler.resetPeak()
            _ = memorySampler.sample()
            let config = Self.generationConfig(
                for: request,
                maxNewTokens: Self.effectiveMaxNewTokens(
                    requested: request.maxNewTokens,
                    promptTokenCount: promptIds.count,
                    maxContext: runner.maxContext))
            progress.cachedPromptTokens = cachedPromptTokens
            progress.prefillStart = Date()

            // Capture points during this prefill: every whole 4,096-token
            // mark of a long prompt (a cancelled prefill retries from the
            // last one) and the last page boundary before the reply tail
            // (regenerate and edits).
            let turnBoundaryPosition =
                promptReuseEnabled && request.promptReuseEnabled
                    ? Self.turnBoundaryCheckpointPosition(
                        promptTokenCount: promptIds.count)
                    : nil
            let checkpointPositions = promptReuseEnabled && request.promptReuseEnabled
                ? Self.checkpointPositions(promptTokenCount: promptIds.count,
                                           turnBoundary: turnBoundaryPosition)
                : []
            var capturedCheckpoints: [Int: RealForwardRunner.StateCheckpoint] = [:]
            func recordCapturedCheckpoints() {
                for position in capturedCheckpoints.keys.sorted() {
                    guard let checkpoint = capturedCheckpoints[position] else { continue }
                    checkpointLadder.record(
                        kind: position == turnBoundaryPosition
                            ? .turnBoundary : .prefill,
                        tokenIDs: Array(promptIds[0..<position]),
                        checkpoint: checkpoint)
                }
            }

            var completed = false
            defer {
                if !completed {
                    promptCache.invalidate()
                    replyPages.invalidate()
                    // A chunk may still be in flight; drain before either a
                    // reset (which frees buffers) or a kept restore point.
                    runner.drainGPU()
                    if Task.isCancelled, !capturedCheckpoints.isEmpty {
                        // Stop during a long prefill: the last checkpoint is
                        // a valid prefix, so keep it and the KV. The retry of
                        // the same prompt resumes from it instead of starting
                        // over.
                        recordCapturedCheckpoints()
                    } else {
                        checkpointLadder.invalidate()
                        runner.reset()
                    }
                }
            }

            // A page's token prefix arrives with each capture. The pages are
            // collected into a local copy of the store — bounded as they are
            // recorded — and swapped back in only if the generation finishes.
            var capturedReplyPages = replyPages
            let replyTextBase = replyForkPrefixText ?? ""
            // Image turns never capture: their stream is not identified by
            // token IDs alone, so no page could be resumed from it.
            let replyPointInterval = promptReuseEnabled
                && request.promptReuseEnabled && !visionTurn
                ? Self.replyPageTokens : 0

            let result = try await runRawCompletion(
                producer: runner, tokenizer: tokenizer, promptIds: promptIds,
                config: config, context: ctx, scratch: scratch,
                prefillConfig: prefillConfig,
                multimodal: multimodal,
                prefillCheckpointPositions: checkpointPositions,
                onPrefillCheckpoint: { position, checkpoint in
                    capturedCheckpoints[position] = checkpoint
                },
                start: start,
                replyPoint: replyResume,
                replyPointInterval: replyPointInterval,
                replyPointStorage: .int8,
                onReplyPoint: { position, tokenIDs, checkpoint, logits in
                    capturedReplyPages.record(
                        position: position,
                        tokenIDs: tokenIDs,
                        textLength: replyTextBase.count + progress.text.count,
                        checkpoint: checkpoint,
                        logits: logits)
                }) { event in
                switch event {
                case .prefill(let done, let total):
                    if done == total {
                        progress.decodeStart = Date()
                        progress.countersAtDecodeStart = RunnerCounterSnapshot(runner)
                    }
                    continuation.yield(.prefillProgress(
                        done: done, total: total, cached: cachedPromptTokens,
                        elapsedSeconds: progress.elapsedPrefillSeconds ?? 0))
                case .token(let index, _, let delta):
                    if progress.firstTokenDate == nil { progress.firstTokenDate = Date() }
                    progress.generated = index + 1
                    progress.text += delta
                    if index % 8 == 0 { _ = memorySampler.sample() }
                    continuation.yield(.token(AppTokenEvent(
                        index: index,
                        textDelta: delta,
                        elapsedDecodeSeconds: progress.elapsedDecodeSeconds)))
                case .tail(let text):
                    progress.text += text
                    continuation.yield(.token(AppTokenEvent(
                        index: max(progress.generated - 1, 0),
                        textDelta: text,
                        elapsedDecodeSeconds: progress.elapsedDecodeSeconds)))
                }
            }

            replyPages = capturedReplyPages
            recordCapturedCheckpoints()

            // A fork replaces the reply from inside: the prompt cache and the
            // UI get the visible prefix plus the new tail, not just the tail.
            let replyText = replyTextBase + progress.text
            if promptReuseEnabled, !visionTurn {
                promptCache.publish(sessionKey: loadedKey,
                                    messages: messages,
                                    assistantText: replyText,
                                    result: result)
            }
            if promptCache.entry != nil {
                let replyStart = replyPages.replyStart ?? result.kvBackedTokenIDs.count
                onReplyPages(replyPages.snapshot(
                    replyTokenCount: max(result.kvBackedTokenIDs.count - replyStart, 0),
                    replyCharacterCount: replyText.count))
            } else {
                replyPages.invalidate()
                onReplyPages(.empty)
            }
            completed = true

            let diagnostics = makeDiagnostics(request: request,
                                              memorySampler: memorySampler,
                                              progress: progress,
                                              stopReason: Self.stopReason(result.reason),
                                              prefillSeconds: result.prefillSeconds,
                                              decodeSeconds: result.decodeSeconds,
                                              generated: result.newTokens,
                                              prefill: prefillDiagnostics)
            continuation.yield(.finished(diagnostics))
            continuation.finish()
        } catch is CancellationError {
            let diagnostics = makeDiagnostics(request: request,
                                              memorySampler: memorySampler,
                                              progress: progress,
                                              stopReason: .cancelled,
                                              prefillSeconds: progress.elapsedPrefillSeconds,
                                              decodeSeconds: progress.elapsedDecodeSeconds,
                                              generated: progress.generated,
                                              prefill: PrefillExecutionDiagnostics(
                                                config: prefillConfig,
                                                executedMode: prefillConfig.mode == .chunked ? .chunked : .off,
                                                kvStorageMode: .fp16))
            continuation.yield(.cancelled(diagnostics))
            continuation.finish(throwing: AppInferenceError.cancelled)
        } catch let prefillError as PrefillError {
            let diagnostics = Self.prefillFailureDiagnostics(config: prefillConfig,
                                                             kvStorageMode: .fp16,
                                                             reason: prefillError.description)
            failGeneration(.unknown(prefillError.description),
                           request: request,
                           memorySampler: memorySampler,
                           progress: progress,
                           continuation: continuation,
                           prefill: diagnostics,
                           forcePartialDiagnostics: true)
        } catch let appError as AppInferenceError {
            failGeneration(appError, request: request, memorySampler: memorySampler,
                           progress: progress, continuation: continuation)
        } catch {
            failGeneration(.unknown("\(error)"), request: request, memorySampler: memorySampler,
                           progress: progress, continuation: continuation)
        }
    }

    private func failGeneration(_ error: AppInferenceError,
                                request: AppGenerationRequest,
                                memorySampler: AppMemorySampler,
                                progress: ProgressState,
                                continuation: AsyncThrowingStream<AppInferenceEvent, Error>.Continuation,
                                prefill: PrefillExecutionDiagnostics? = nil,
                                forcePartialDiagnostics: Bool = false) {
        let partial = progress.generated > 0 || forcePartialDiagnostics
            ? makeDiagnostics(request: request, memorySampler: memorySampler,
                              progress: progress, stopReason: .failed,
                              prefillSeconds: progress.elapsedPrefillSeconds,
                              decodeSeconds: progress.elapsedDecodeSeconds,
                              generated: progress.generated,
                              prefill: prefill)
            : nil
        continuation.yield(.failed(error, partial: partial))
        continuation.finish(throwing: error)
    }

    private func makeDiagnostics(request: AppGenerationRequest,
                                 memorySampler: AppMemorySampler,
                                 progress: ProgressState,
                                 stopReason: AppStopReason,
                                 prefillSeconds: Double? = nil,
                                 decodeSeconds: Double,
                                 generated: Int,
                                 prefill: PrefillExecutionDiagnostics? = nil) -> AppDiagnostics {
        _ = memorySampler.sample()
        let ttft: Double?
        if let first = progress.firstTokenDate, let start = progress.decodeStart {
            ttft = first.timeIntervalSince(start)
        } else {
            ttft = nil
        }
        return AppDiagnostics(
            generatedTokens: generated,
            stopReason: stopReason,
            promptTokenCount: progress.promptTokenCount,
            cachedPromptTokens: progress.cachedPromptTokens,
            prefillSeconds: prefillSeconds,
            timeToFirstTokenSeconds: ttft,
            decodeSeconds: decodeSeconds,
            tokensPerSecond: decodeSeconds > 0 ? Double(generated) / decodeSeconds : 0,
            peakMemoryBytes: memorySampler.peakBytes,
            runtimeOptions: request.runtimeOptions,
            prefill: prefill,
            runner: runnerDiagnostics(progress: progress, generated: generated),
            integrityOutcome: integrityDescription)
    }

    /// Per-token buckets as diffs of the runner's cumulative counters from the
    /// decode start (excludes prefill), divided by the decode forward count.
    /// The forward count is `generated - 1`: each loop iteration that continues
    /// ends with one `produce`; the final sampled token never runs a forward.
    private func runnerDiagnostics(progress: ProgressState, generated: Int) -> AppRunnerDiagnostics? {
        guard let runner, let base = progress.countersAtDecodeStart, generated > 1 else { return nil }
        let now = RunnerCounterSnapshot(runner)
        let forwards = Double(generated - 1)
        func ms(_ end: UInt64, _ start: UInt64) -> Double {
            Double(end &- start) / 1_000_000 / forwards
        }
        return AppRunnerDiagnostics(
            cb1MillisecondsPerToken: ms(now.cb1, base.cb1),
            ioMillisecondsPerToken: ms(now.io, base.io),
            cb2MillisecondsPerToken: ms(now.cb2, base.cb2),
            headMillisecondsPerToken: ms(now.head, base.head),
            rdadviseMillisecondsPerToken: ms(now.rdadvise, base.rdadvise),
            rdadviseCallsPerToken: Double(now.rdadviseCalls &- base.rdadviseCalls) / forwards,
            rdadviseMegabytesPerToken: Double(now.rdadviseBytes &- base.rdadviseBytes) / 1_048_576.0 / forwards,
            rdadviseSkippedPerToken: Double(now.rdadviseSkipped &- base.rdadviseSkipped) / forwards,
            rdadviseFailures: now.rdadviseFailures &- base.rdadviseFailures)
    }

    private static func stopReason(_ reason: StopReason) -> AppStopReason {
        switch reason {
        case .eos: return .eos
        case .endOfTurn: return .endOfTurn
        case .maxTokens: return .maxTokens
        case .stopString: return .stopString
        case .toolCalls: return .toolCalls
        }
    }

    internal static func prefillFailureDiagnostics(config: PrefillRuntimeConfig,
                                                   kvStorageMode: PrefillKVStorageMode,
                                                   reason: String) -> PrefillExecutionDiagnostics {
        PrefillExecutionDiagnostics.unsupported(config: config,
                                                kvStorageMode: kvStorageMode,
                                                reason: reason)
    }
}

/// Mutable per-generation state shared between the progress callback and the
/// surrounding actor method. Single-threaded: the callback runs synchronously
/// inside `runRawCompletion` on the session actor's task.
private final class ProgressState: @unchecked Sendable {
    var generated = 0
    var promptTokenCount: Int?
    var cachedPromptTokens: Int?
    /// The visible assistant turn, accumulated from the same deltas the
    /// caller receives. It is what the next request's history will carry, so
    /// it is also what the prompt cache must remember for matching.
    var text = ""
    var prefillStart: Date?
    var decodeStart: Date?
    var firstTokenDate: Date?
    var countersAtDecodeStart: RunnerCounterSnapshot?

    var elapsedDecodeSeconds: Double {
        guard let decodeStart else { return 0 }
        return Date().timeIntervalSince(decodeStart)
    }

    var elapsedPrefillSeconds: Double? {
        guard let prefillStart else { return nil }
        let end = decodeStart ?? Date()
        return max(end.timeIntervalSince(prefillStart), 0)
    }
}

private struct RunnerCounterSnapshot {
    let cb1: UInt64
    let io: UInt64
    let cb2: UInt64
    let head: UInt64
    let rdadvise: UInt64
    let rdadviseCalls: UInt64
    let rdadviseBytes: UInt64
    let rdadviseFailures: UInt64
    let rdadviseSkipped: UInt64

    init(_ runner: RealForwardRunner) {
        cb1 = runner.totalCb1Nanos
        io = runner.totalIoNanos
        cb2 = runner.totalCb2Nanos
        head = runner.totalHeadNanos &+ runner.totalHeadFusedNanos
        rdadvise = runner.totalRDAdviseNanos
        rdadviseCalls = runner.totalRDAdviseCalls
        rdadviseBytes = runner.totalRDAdviseBytes
        rdadviseFailures = runner.totalRDAdviseFailures
        rdadviseSkipped = runner.totalRDAdviseSkipped
    }
}
