import Foundation
import FinchMoERepackCore
import Observation

@MainActor
@Observable
public final class AppModel {
    public enum RunState: Equatable {
        case idle
        case running
    }

    public var modelPathText: String
    public private(set) var selectedModelChoice: AppModelChoice?
    /// A user-chosen parent folder for preset downloads. nil means the app's
    /// default model folder. The selected model may still live elsewhere (a
    /// local directory pick); `isLocalModelSelection` records that case.
    public private(set) var customModelDownloadRoot: URL?
    public private(set) var isLocalModelSelection = false
    public var promptText: String = ""
    /// Images attached to the draft. Cleared when the message is sent (with
    /// the prompt) or when the model changes.
    public var pendingImages: [AppPendingImage] = []
    /// Text documents attached to the draft. Cleared with `pendingImages`.
    /// The extracted text travels with the sent turn so later turns replay it.
    public var pendingDocuments: [AppPendingDocument] = []
    // `internal(set)` rather than `private(set)`: the chat layer lives in
    // `AppModel+Chat.swift`, and `private` setters are only visible inside the
    // file that declares them. Still hidden from the SwiftUI target, which is
    // a separate module.
    public internal(set) var outputPromptText: String = ""
    public var outputText: String = ""
    public var runState: RunState = .idle
    public var runtimeOptions = AppRuntimeOptions()
    public var maxNewTokensOverride: Int?
    public var maxContextTokens: Int = 4096
    public var temperature: Double = 0.2
    public var topKEnabled: Bool = true
    public var topK: Int = 64
    public var topPEnabled: Bool = true
    public var topP: Double = 0.95
    /// Whether a chat turn may resume from the previous turn's retained KV
    /// prefix. Live: applied per request, no model reload on change.
    public var promptReuseEnabled: Bool = true
    public private(set) var newlineShortcut: AppNewlineShortcut = .return
    public private(set) var sentPromptBehavior: AppSentPromptBehavior = .clear
    /// Every conversation, newest first. Never empty: an empty list is
    /// normalized back to one fresh session so the chat UI always has a
    /// session to show.
    public internal(set) var sessions: [ChatSession] = []
    public internal(set) var activeSessionID: UUID = UUID()
    public var diagnostics: AppDiagnostics?
    public var error: AppInferenceError?
    public var installState: AppModelInstallState = .idle
    public private(set) var installETAPresentation: DownloadETAPresentation = .hidden
    public private(set) var installETAText: String?
    public private(set) var installReadiness: AppModelInstallReadiness = .checking
    public private(set) var installationStatus: AppModelInstallationStatus
    /// Why the last local-folder selection was refused, if it was. Kept apart
    /// from `error` (a generation error) so the install screen can explain a
    /// bad picker choice without looking like a failed run.
    public private(set) var modelSelectionError: String?

    public var loadState: AppModelLoadState = .notLoaded
    public private(set) var loadedRuntimeKey: AppLoadedRuntimeKey?
    public private(set) var phase: AppGenerationPhase = .idle
    public private(set) var liveTokenCount: Int = 0
    public private(set) var liveElapsedDecodeSeconds: Double = 0
    public private(set) var livePrefillDone: Int = 0
    public private(set) var livePrefillTotal: Int = 0
    public private(set) var livePrefillCached: Int = 0
    public private(set) var livePrefillElapsedSeconds: Double = 0
    public private(set) var livePrefillTokensPerSecond: Double = 0
    public private(set) var liveMemoryBytes: UInt64?
    public private(set) var isCancellationPending: Bool = false

    private let client: any AppInferenceClient
    /// Apple's own engine, used when the AFM picker row is selected. The
    /// OS owns the model; this client only bridges the app's chat protocol.
    private let afmClient = AFMInferenceClient()
    private var activeClient: any AppInferenceClient {
        isAppleEngine ? afmClient : client
    }
    /// The reply pages the active client captured in the last generation:
    /// checkpoints inside the reply, which a mid-reply regenerate can resume
    /// without prefilling. Empty for clients and runs that cannot capture.
    public var availableReplyPages: AppReplyPages {
        (activeClient as? any AppInferenceReplyPaging)?.replyPages ?? .empty
    }
    /// A regenerate from inside the last reply, staged by
    /// `regenerateLastReply(fromPage:)` and consumed by the next `run()`.
    var pendingReplyFork: ReplyFork?

    struct ReplyFork {
        var position: Int
        var prefixText: String
    }
    private var installer: any AppModelInstallerClient
    private var runTask: Task<Void, Never>?
    private var loadTask: Task<Void, Never>?
    private var installTask: Task<Void, Never>?
    private var unloadTask: Task<Void, Never>?
    private var loadGeneration: UInt64 = 0
    private var unloadGeneration: UInt64 = 0
    private var installGeneration: UInt64 = 0
    private var pendingExplicitLoadRuntimeKey: AppLoadedRuntimeKey?
    private var activeRunRuntimeKey: AppLoadedRuntimeKey?
    private var hasHandledTerminalEvent = false
    private let memorySampler: AppMemorySampler
    private let settingsPersistenceEnabled: Bool
    private let persistsModelSelection: Bool
    /// nil disables chat persistence, which is what the tests want: a unit
    /// test must not read or write the developer's real chat history.
    let chatStore: ChatSessionFileStore?
    /// The assistant message the running generation is filling in. Held as an
    /// id rather than an index so a session switch (or a trim) cannot make the
    /// stream write into the wrong bubble.
    var streamingAssistantMessageID: UUID?
    private let installETAClock: SuspendingClock
    private let installETAOrigin: SuspendingClock.Instant
    private var installETAEstimator = DownloadETAEstimator()

    /// Creates the shared Finch model folder and migrates app-owned installs
    /// that predate it. Call once from the app's entry point, before creating
    /// the first `AppModel`; this stays out of `init` so unit tests that build
    /// an `AppModel()` never touch the developer's real model folders.
    public static func prepareModelStorage() {
        AppModelLocation.prepareAppModelStorage()
    }

    public init(modelDirectory: URL? = nil,
                client: any AppInferenceClient = RealInferenceClient(),
                installer: (any AppModelInstallerClient)? = nil,
                memorySampler: AppMemorySampler = AppMemorySampler(),
                settingsPersistenceEnabled: Bool = false,
                chatStore: ChatSessionFileStore? = nil) {
        // A caller that supplies an explicit directory owns the selection;
        // only the app shell (which passes no directory) reopens the last
        // model and download folder the user chose.
        let restoredSelection = settingsPersistenceEnabled && modelDirectory == nil
            ? AppModelSelectionStore.load()
            : nil
        let directory: URL
        if let modelDirectory {
            directory = modelDirectory.standardizedFileURL
        } else if let restoredSelection {
            directory = URL(fileURLWithPath: restoredSelection.path,
                            isDirectory: true).standardizedFileURL
        } else {
            directory = AppModelLocation.defaultURL().standardizedFileURL
        }
        // The descriptor must key off the directory's checkpoint (Qwen or
        // Gemma), because it drives the probe, the install UI, and the
        // installer. A fresh app-owned destination has no manifest yet, so it
        // takes the restored preset, the app's default row (Qwen 3.6 3-bit),
        // or the probe's own fallback.
        let descriptor = AppModelInstallationProbe.matchingDescriptor(
            at: directory,
            missingManifestFallback: restoredSelection?.choice?.descriptor
                ?? AppModelLocation.defaultDescriptor(for: directory)
                ?? .default)
        let installETAClock = SuspendingClock()
        let settingsExisted = settingsPersistenceEnabled
            && FileManager.default.fileExists(
                atPath: MacAppSettingsFileStore.fileURL(forModelDirectory: directory).path)
        let settings = settingsPersistenceEnabled
            ? MacAppSettingsFileStore.loadOrCreate(forModelDirectory: directory)
            : MacAppSettings()
        self.modelPathText = directory.path
        let restoredIsLocal = restoredSelection?.isLocal == true
        self.selectedModelChoice = Self.modelChoice(for: directory, descriptor: descriptor)
            ?? restoredSelection?.choice
            ?? (restoredIsLocal ? nil : Self.fallbackChoice(for: descriptor))
        self.customModelDownloadRoot = restoredSelection?.customDownloadRoot.map {
            URL(fileURLWithPath: $0, isDirectory: true)
        }
        self.isLocalModelSelection = restoredSelection?.isLocal ?? false
        // A setting saved before int8 KV became model-gated (or copied from a
        // 3.6 install) must not reach the runner on a model that cannot serve
        // it: the runner traps on int8 + Qwen 3.8, which leaves FP16 as the
        // only valid choice for that body.
        var runtimeOptions = AppRuntimeOptions(persisted: settings)
        if !runtimeOptions.kvCacheMode.isAvailable(for: descriptor.architecture) {
            runtimeOptions.kvCacheMode = .fp16
        }
        // Qwen 3.8 routes to ten experts per token. A persisted 8-slot choice
        // from a 3.6 layout would otherwise trap the first decode layer.
        let minimumSlots = descriptor.architecture.topKExperts
        if runtimeOptions.expertCacheSlots < minimumSlots,
           let replacement = AppRuntimeOptions.allowedSlotCounts.first(
               where: { $0 >= minimumSlots }) {
            runtimeOptions.expertCacheSlots = replacement
        }
        // A fresh settings file starts on the host-appropriate prefill chunk.
        // Existing files are never rewritten here: a user who chose 1,024 on a
        // 36 GB Mac keeps it, and the picker still offers 4,096.
        if settingsPersistenceEnabled && !settingsExisted {
            runtimeOptions.prefillChunkTokens =
                AppRuntimeOptions.recommendedPrefillChunkTokens(
                    for: descriptor.architecture)
        }
        self.runtimeOptions = runtimeOptions
        self.maxContextTokens = settings.contextTokens
        self.temperature = settings.temperature
        self.topKEnabled = settings.topKEnabled
        self.topK = settings.topK
        self.topPEnabled = settings.topPEnabled
        self.topP = settings.topP
        self.newlineShortcut = settings.newlineShortcut
        self.sentPromptBehavior = settings.sentPromptBehavior
        self.promptReuseEnabled = settings.promptReuseEnabled
        self.installationStatus = AppModelInstallationProbe.status(at: directory,
                                                                    descriptor: descriptor)
        self.client = client
        self.installer = installer ?? Self.makeInstaller(descriptor: descriptor)
        self.memorySampler = memorySampler
        self.settingsPersistenceEnabled = settingsPersistenceEnabled
        self.persistsModelSelection = settingsPersistenceEnabled
            && modelDirectory == nil
        self.chatStore = chatStore
        self.installETAClock = installETAClock
        self.installETAOrigin = installETAClock.now
        restoreChatSessions()
        refreshInstallReadiness()
        if settingsPersistenceEnabled && !settingsExisted {
            persistSettings()
        }
    }

    public var isRunning: Bool { runState == .running }

    /// True while the selected row is Apple's Foundation Models engine
    /// rather than a FinchMoE install: no directory, no load, no FinchMoE
    /// runtime; inference goes through `AFMInferenceClient`.
    public var isAppleEngine: Bool { selectedModelChoice == .afm }
    /// True while the Code tab owns the single inference client. Chat and
    /// Code are mutually exclusive even though their transcripts are separate.
    public private(set) var externalRunActive = false
    public var isAnyRunActive: Bool { isRunning || externalRunActive }

    public var isModelAvailable: Bool { isAppleEngine || loadState.isReady }

    public var hasStaleLoadedRuntime: Bool {
        guard !isAppleEngine, loadState.isReady, let loadedRuntimeKey else { return false }
        return loadedRuntimeKey != currentRuntimeKey
    }

    public var canLoadModel: Bool {
        !isAppleEngine && isModelInstalled && !isAnyRunActive
            && (loadState == .notLoaded || loadState.isFailed)
    }

    public var canCancelLoad: Bool {
        if case .loading = loadState { return loadTask != nil }
        return false
    }

    public var canReloadModel: Bool {
        !isAppleEngine && isModelInstalled && !isAnyRunActive
            && loadState.isReady && hasStaleLoadedRuntime
    }

    public var canUnloadModel: Bool {
        !isAppleEngine && isModelInstalled && !isAnyRunActive && loadState.isReady
    }

    public var isModelInstalled: Bool {
        isAppleEngine || installationStatus == .complete
    }

    public var requiresModelInstallation: Bool { !isModelInstalled }

    public var installDescriptor: AppModelInstallDescriptor { installer.descriptor }

    /// The phone-only budget for the largest vision model, or nil when the
    /// current model fits the persisted settings as-is.
    public var memoryCap: AppModelMemoryBudget.Cap? {
        AppModelMemoryBudget.cap(for: installDescriptor)
    }

    /// The context actually loaded and requested. The picker keeps the user's
    /// persisted choice; this is the value the runner is built with. The
    /// device cap no longer clamps here — the inspector warns when the
    /// selection exceeds it instead of silently shrinking it.
    public var effectiveMaxContextTokens: Int {
        maxContextTokens
    }

    /// The cache sizes the current model can actually use. Qwen 3.8 routes
    /// to ten experts per token, and a layer's cache must hold at least
    /// top-k; offering the 8-slot choice there would trap the decoder. The
    /// 256-slot resident mode is only offered where its ~17 GB fits (see
    /// `AppRuntimeOptions.offeredExpertCacheSlots`).
    public var allowedExpertCacheSlots: [Int] {
        var slots = AppRuntimeOptions.offeredExpertCacheSlots(
            for: installDescriptor.architecture).filter {
            $0 >= installDescriptor.architecture.topKExperts
        }
        if let memoryCap {
            slots = slots.filter { $0 <= memoryCap.expertCacheSlots }
        }
        return slots
    }

    /// Context choices the model can select: the full range through 256K for
    /// every model. The device memory cap no longer hides options — the
    /// inspector warns instead, and a selection the device cannot hold is
    /// the user's call.
    public var allowedContextLengths: [AppContextLengthOption] {
        AppContextLengthOption.allCases
    }

    public var allowedPrefillChunkTokens: [Int] {
        let maximum = min(
            AppRuntimeOptions.maximumPrefillChunkTokens(
                for: installDescriptor.architecture),
            memoryCap?.prefillChunkTokens ?? Int.max)
        return AppRuntimeOptions.allowedPrefillChunkTokens.filter { $0 <= maximum }
    }

    /// The options actually loaded and requested. Settings are shared across
    /// models in one folder, so the cap is applied here rather than written
    /// back into `runtimeOptions`: switching to a smaller model must not
    /// inherit the phone's 3.8-vision limits.
    public var effectiveRuntimeOptions: AppRuntimeOptions {
        var options = runtimeOptions
        if let minimumSlots = AppRuntimeOptions.allowedSlotCounts.first(
            where: { $0 >= installDescriptor.architecture.topKExperts }) {
            options.expertCacheSlots = max(options.expertCacheSlots, minimumSlots)
        }
        let maximumChunk = min(
            AppRuntimeOptions.maximumPrefillChunkTokens(
                for: installDescriptor.architecture),
            memoryCap?.prefillChunkTokens ?? Int.max)
        options.prefillChunkTokens = min(options.prefillChunkTokens, maximumChunk)
        // A persisted resident-mode choice must not reach a host or model that
        // cannot hold it; the runner preconditions on the allowed set, and the
        // ~17 GB of slots would be the wrong default anyway.
        options.expertCacheSlots = min(
            options.expertCacheSlots,
            AppRuntimeOptions.maximumExpertCacheSlots(
                for: installDescriptor.architecture))
        if let memoryCap {
            options.expertCacheSlots = min(options.expertCacheSlots,
                                           memoryCap.expertCacheSlots)
        }
        return options
    }

    /// The picker list, grouped by technology family with vision rows above
    /// their text siblings (see `AppModelChoice.pickerOrdered`).
    public var modelChoices: [AppModelChoice] { AppModelChoice.pickerOrdered }

    public var packageRootURL: URL? { AppModelLocation.packageRootURL() }

    public var installRequirement: AppModelInstallRequirement? {
        installReadiness.requirement
    }

    public var isInstallingModel: Bool { installState.isInstalling }

    public var canInstallModel: Bool {
        guard case .ready = installReadiness else { return false }
        return !isRunning && !loadState.isLoading && !isInstallingModel
            && requiresModelInstallation
            && installDescriptor.supportsRemoteInstall
    }

    public var canCancelInstall: Bool { installState.canCancel }

    public var installDownloadedBytes: UInt64? {
        guard case .copyingPayload(let reused, let downloaded, let total) = installState else {
            return nil
        }
        let addition = reused.addingReportingOverflow(downloaded)
        return min(addition.overflow ? UInt64.max : addition.partialValue, total)
    }

    public var installTotalBytes: UInt64? {
        guard case .copyingPayload(_, _, let total) = installState else {
            return nil
        }
        return total
    }

    public var installReusedBytes: UInt64? {
        guard case .copyingPayload(let reused, _, _) = installState else {
            return nil
        }
        return reused
    }

    public var installDownloadedThisRunBytes: UInt64? {
        guard case .copyingPayload(_, let downloaded, _) = installState else {
            return nil
        }
        return downloaded
    }

    public var installProgressFraction: Double? {
        guard case .copyingPayload(let reused, let downloaded, let total) = installState,
              total > 0 else {
            return nil
        }
        let addition = reused.addingReportingOverflow(downloaded)
        let done = addition.overflow ? UInt64.max : addition.partialValue
        return min(max(Double(done) / Double(total), 0), 1)
    }

    public var installPhaseLabel: String {
        switch installState {
        case .idle: return "Model required"
        case .checking: return "Checking installation"
        case .downloadingMetadata: return "Downloading metadata"
        case .planning: return "Planning installation"
        case .reservingOutput: return "Reserving storage"
        case .copyingPayload: return "Downloading model"
        case .hashingOutput(let file): return "Verifying \(file)"
        case .finalizing: return "Finalizing installation"
        case .cancelling: return "Cancelling"
        case .discarding: return "Discarding download"
        case .cancelled: return "Download paused"
        case .recoverable: return "Saved download needs attention"
        case .installed: return "Model installed"
        case .failed: return "Installation failed"
        }
    }

    /// The runtime gates a reply-page fork shares with an ordinary run. A
    /// fork does not read the composer: its prompt is the reply text before
    /// the page, so the typed-prompt requirement in `canRun` does not apply.
    var canRunReplyFork: Bool {
        !isRunning && !externalRunActive
            && isModelAvailable && !loadState.isLoading
            && !hasStaleLoadedRuntime
    }

    public var canRun: Bool {
        let hasText = !promptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let hasImages = !pendingImages.isEmpty
        let hasDocuments = !pendingDocuments.isEmpty
        return !isRunning && !externalRunActive
            && isModelAvailable && !loadState.isLoading
            && !hasStaleLoadedRuntime
            && (hasText || hasImages || hasDocuments)
            && (!hasImages || supportsVision)
    }

    /// The selected install is one of the vision builds and is complete.
    public var supportsVision: Bool {
        !isAppleEngine
            && isModelInstalled
            && installDescriptor.requiresVision
            && (installDescriptor.architecture.isQwen3_6
                || installDescriptor.architecture.isQwen3_8
                || installDescriptor.architecture.isGemma4)
    }

    /// Attaching is offered only where the runtime can consume the image.
    public var canAttachImage: Bool {
        supportsVision && !isRunning && !loadState.isLoading
    }

    /// Document attachments: unavailable on the Apple engine, whose input
    /// is the composed prompt text only.
    public var canAttachDocuments: Bool {
        !isAppleEngine && !isRunning && !loadState.isLoading
    }

    public func addPendingImages(_ images: [AppPendingImage]) {
        guard canAttachImage else { return }
        let room = AppImageAttachment.maximumImagesPerTurn - pendingImages.count
        guard room > 0 else { return }
        pendingImages.append(contentsOf: images.prefix(room))
    }

    public func removePendingImage(id: UUID) {
        pendingImages.removeAll { $0.id == id }
    }

    public func clearPendingImages() {
        pendingImages.removeAll()
    }

    /// Characters of already-attached documents (truncated text as stored).
    public var pendingDocumentCharacters: Int {
        pendingDocuments.reduce(0) { $0 + $1.text.count }
    }

    /// How much extracted document text this turn may carry.
    ///
    /// Two characters per context token is deliberately conservative: the
    /// actual ratio is language-dependent, and the prompt, conversation
    /// history and the answer all need room beside the document. A 4K model
    /// therefore accepts roughly two thousand tokens of document text; the
    /// user can raise the context length for larger imports.
    public var documentCharacterBudget: Int {
        max(2_000, min(effectiveMaxContextTokens * 2, 400_000))
    }

    /// Budget left after the draft prompt and already-attached documents.
    /// The importer truncates to this, and reports the cut on the chip.
    public var remainingDocumentBudget: Int {
        max(0, documentCharacterBudget - promptText.count - pendingDocumentCharacters)
    }

    public func addPendingDocuments(_ documents: [AppPendingDocument]) {
        guard canAttachDocuments else { return }
        pendingDocuments.append(contentsOf: documents)
    }

    public func removePendingDocument(id: UUID) {
        pendingDocuments.removeAll { $0.id == id }
    }

    public func clearPendingDocuments() {
        pendingDocuments.removeAll()
    }

    public var canCancel: Bool {
        (isRunning || externalRunActive) && !isCancellationPending
    }

    public var hasOutputTranscript: Bool {
        !outputPromptText.isEmpty || !outputText.isEmpty
    }

    public var outputResponsePlainText: String {
        generationTranscriptMailbox?.completeText ?? outputText
    }

    public var outputConversationPlainText: String {
        let response = outputResponsePlainText
        switch (outputPromptText.isEmpty, response.isEmpty) {
        case (true, true):
            return ""
        case (false, true):
            return "You:\n\(outputPromptText)"
        case (true, false):
            return "Answer:\n\(response)"
        case (false, false):
            return "You:\n\(outputPromptText)\n\nAnswer:\n\(response)"
        }
    }

    public var liveTokensPerSecond: Double {
        liveElapsedDecodeSeconds > 0 ? Double(liveTokenCount) / liveElapsedDecodeSeconds : 0
    }

    public var presentation: AppPresentationState {
        AppPresentationState.resolve(AppPresentationSnapshot(
            requiresInstallation: requiresModelInstallation,
            installState: installState,
            installReadiness: installReadiness,
            loadState: loadState,
            hasStaleRuntime: hasStaleLoadedRuntime,
            isRunning: isRunning,
            isGenerationCancellationPending: isCancellationPending,
            generationPhase: phase,
            livePrefillDone: livePrefillDone,
            livePrefillTotal: livePrefillTotal,
            livePrefillCached: livePrefillCached,
            lastStopReason: diagnostics?.stopReason))
    }

    public var currentProcessMemoryBytes: UInt64? {
        guard loadState.isReady || isRunning else { return nil }
        if let reporter = client as? any AppInferenceMemoryReporting,
           let bytes = reporter.currentInferenceMemoryBytes {
            return bytes
        }
        return memorySampler.sample()
    }

    /// The jetsam ceiling for this process, when the platform reports one.
    ///
    /// Shown beside the live footprint so the cap in
    /// `AppModelMemoryBudget` can be checked against the machine it is
    /// running on instead of the iPhone figure it was priced for. nil on
    /// macOS, where no such limit exists.
    public var processMemoryLimitBytes: UInt64? {
        AppMemorySampler.memoryLimitBytes
    }

    public var generationTranscriptMailbox: GenerationTranscriptMailbox? {
        (client as? any AppInferenceTranscriptReporting)?.generationTranscriptMailbox
    }

    private var currentRuntimeKey: AppLoadedRuntimeKey {
        AppLoadedRuntimeKey(modelDirectory: URL(fileURLWithPath: modelPathText),
                            maxContextTokens: effectiveMaxContextTokens,
                            options: effectiveRuntimeOptions,
                            forceLogitsHead: currentForceLogitsHead)
    }

    private var currentForceLogitsHead: Bool {
        temperature != 0
    }

    public func setModelChoice(_ choice: AppModelChoice) {
        // A checkout resolves rows against `models/`; an app bundle (iOS) has
        // no checkout, so the row resolves to the app-owned Models directory.
        // Gating on `packageRootURL` here is what made every iOS selection a
        // silent no-op. A user-chosen download root overrides the destination.
        let root = customModelDownloadRoot
            ?? Self.defaultDownloadRoot(for: choice, packageRoot: packageRootURL)
        let destination = root.appendingPathComponent(choice.installName,
                                                      isDirectory: true)
        setModelURL(destination,
                    descriptor: choice.descriptor,
                    choice: choice,
                    downloadRoot: root,
                    isLocal: false)
    }

    private static func defaultDownloadRoot(
        for choice: AppModelChoice,
        packageRoot: URL?
    ) -> URL {
        AppModelLocation.installURL(for: choice, packageRoot: packageRoot)
            .deletingLastPathComponent()
    }

    /// Points the app at an existing `.finch` directory chosen by the user.
    ///
    /// A directory with no `manifest.json` is not a model, and selecting one
    /// must not silently fall back to the default descriptor — that turned
    /// "I picked the wrong folder" into "the app switched to Gemma and
    /// offered a download". The error is surfaced by the install screen and
    /// the current selection is left alone.
    public func setModelURL(_ url: URL) {
        let manifest = url.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manifest.path) else {
            modelSelectionError = url.lastPathComponent
                + " is not a .finch model folder: manifest.json was not found. "
                + "Choose the model directory itself, not its parent."
            return
        }
        modelSelectionError = nil
        let descriptor = AppModelInstallationProbe.matchingDescriptor(at: url)
        setModelURL(url,
                    descriptor: descriptor,
                    choice: Self.modelChoice(for: url, descriptor: descriptor),
                    downloadRoot: customModelDownloadRoot,
                    isLocal: true)
    }

    /// Reports a picker failure (the file importer's own error) in the same
    /// place as a rejected selection.
    public func reportModelSelectionError(_ message: String) {
        modelSelectionError = message
    }

    public func clearModelSelectionError() {
        modelSelectionError = nil
    }

    private func setModelURL(_ url: URL,
                             descriptor: AppModelInstallDescriptor,
                             choice: AppModelChoice?,
                             downloadRoot: URL?,
                             isLocal: Bool) {
        guard !isAnyRunActive else {
            reportModelSelectionError(
                "Stop the current generation before switching models.")
            return
        }
        modelSelectionError = nil
        let path = url.standardizedFileURL.path
        let newChoice = choice
            ?? Self.modelChoice(for: url, descriptor: descriptor)
            ?? (isLocal ? nil : Self.fallbackChoice(for: descriptor))
        let rootChanged = downloadRoot != customModelDownloadRoot
            || isLocal != isLocalModelSelection
        guard path != modelPathText || descriptor != installer.descriptor else {
            if rootChanged {
                customModelDownloadRoot = downloadRoot
                isLocalModelSelection = isLocal
                persistModelSelection()
            }
            return
        }

        pendingImages.removeAll()
        pendingDocuments.removeAll()
        modelPathText = path
        selectedModelChoice = newChoice
        customModelDownloadRoot = downloadRoot
        isLocalModelSelection = isLocal
        installer.cancel()
        installer = Self.makeInstaller(descriptor: descriptor)
        applyPersistedSettings(
            forModelDirectory: URL(fileURLWithPath: path, isDirectory: true))
        // The persistence store may be off (tests) or the loaded settings may
        // predate the model the row now selects; the current descriptor is the
        // authority either way.
        sanitizeRuntimeOptionsForCurrentModel()
        loadGeneration &+= 1
        loadTask?.cancel()
        loadTask = nil
        installGeneration &+= 1
        installTask?.cancel()
        installTask = nil
        resetInstallETA()
        installState = .idle
        pendingExplicitLoadRuntimeKey = nil
        activeRunRuntimeKey = nil
        loadedRuntimeKey = nil
        loadState = .notLoaded
        diagnostics = nil
        error = nil
        phase = .idle
        installationStatus = AppModelInstallationProbe.status(
            at: URL(fileURLWithPath: path), descriptor: descriptor)
        refreshInstallReadiness()
        persistModelSelection()

        if let lifecycle = client as? AppModelLifecycleClient {
            unloadGeneration &+= 1
            let generation = unloadGeneration
            let task = Task { [weak self, lifecycle] in
                await lifecycle.unload()
                self?.clearUnloadTask(generation: generation)
            }
            unloadTask = task
        }
    }

    private func persistModelSelection() {
        guard persistsModelSelection else { return }
        #if !canImport(AppKit)
        // A document-picker directory on iOS is only reachable through its
        // security scope; do not reopen a path the next launch cannot access.
        if isLocalModelSelection { return }
        #endif
        AppModelSelectionStore.save(AppModelSelectionSnapshot(
            path: modelPathText,
            choice: selectedModelChoice,
            customDownloadRoot: customModelDownloadRoot?.path,
            isLocal: isLocalModelSelection))
    }

    // MARK: - Model location choices

    public var canSelectModel: Bool {
        !isAnyRunActive && !isInstallingModel
    }

    /// The parent folder preset downloads use, or nil for a local-directory
    /// selection that is not a preset.
    public var modelDownloadRoot: URL? {
        guard !isLocalModelSelection else { return nil }
        if let customModelDownloadRoot { return customModelDownloadRoot }
        guard let choice = selectedModelChoice else { return nil }
        return Self.defaultDownloadRoot(for: choice, packageRoot: packageRootURL)
    }

    public var modelDownloadRootText: String? { modelDownloadRoot?.path }

    public var canChangeModelDownload: Bool {
        canSelectModel && !isLocalModelSelection && selectedModelChoice != nil
    }

    /// Points future preset downloads at a new parent folder and moves the
    /// current preset selection there (offering Download or Load for whatever
    /// already exists at the destination).
    public func setModelDownloadFolder(_ folder: URL) {
        guard !isAnyRunActive, !isInstallingModel else { return }
        guard !isLocalModelSelection, let choice = selectedModelChoice else {
            reportModelSelectionError(
                "Select a downloadable model preset before changing the download folder.")
            return
        }
        let root = folder.standardizedFileURL
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: root.path,
                                             isDirectory: &isDirectory),
              isDirectory.boolValue else {
            reportModelSelectionError("That download location is not a folder.")
            return
        }
        guard FileManager.default.isWritableFile(atPath: root.path) else {
            reportModelSelectionError("That download location is not writable.")
            return
        }
        customModelDownloadRoot = root
        setModelChoice(choice)
    }

    public func useDefaultModelDownloadFolder() {
        guard !isAnyRunActive, !isInstallingModel else { return }
        guard !isLocalModelSelection, let choice = selectedModelChoice else {
            reportModelSelectionError(
                "Select a downloadable model preset before changing the download folder.")
            return
        }
        customModelDownloadRoot = nil
        setModelChoice(choice)
    }

    public func installLocation(for choice: AppModelChoice) -> URL {
        let root = customModelDownloadRoot
            ?? Self.defaultDownloadRoot(for: choice, packageRoot: packageRootURL)
        return root.appendingPathComponent(choice.installName, isDirectory: true)
            .standardizedFileURL
    }

    public func installStatus(
        for choice: AppModelChoice
    ) -> AppModelInstallationStatus {
        AppModelInstallationProbe.status(
            at: installLocation(for: choice),
            descriptor: choice.descriptor)
    }


    public func loadModel() {
        guard canLoadModel else { return }
        beginLoad()
    }

    public func perform(_ action: AppModelAction) {
        switch action {
        case .install: installModel()
        case .cancelInstall: cancelInstall()
        case .load, .retryLoad: loadModel()
        case .cancelLoad: cancelLoad()
        case .reload: reloadModel()
        case .unload: unloadModel()
        }
    }

    public func setNewlineShortcut(_ shortcut: AppNewlineShortcut) {
        guard newlineShortcut != shortcut else { return }
        newlineShortcut = shortcut
        persistSettings()
    }

    public func setSentPromptBehavior(_ behavior: AppSentPromptBehavior) {
        guard sentPromptBehavior != behavior else { return }
        sentPromptBehavior = behavior
        persistSettings()
    }

    public func reloadModel() {
        guard canReloadModel else { return }
        beginLoad()
    }

    private func beginLoad() {
        guard let lifecycle = client as? AppModelLifecycleClient else {
            loadState = .failed(.modelLoadFailed("This client has no model load lifecycle."))
            return
        }
        let directory = URL(fileURLWithPath: modelPathText)
        let maxContext = effectiveMaxContextTokens
        let options = effectiveRuntimeOptions
        let forceLogitsHead = currentForceLogitsHead
        let runtimeKey = AppLoadedRuntimeKey(modelDirectory: directory,
                                             maxContextTokens: maxContext,
                                             options: options,
                                             forceLogitsHead: forceLogitsHead)
        let pendingUnload = unloadTask
        loadGeneration &+= 1
        let generation = loadGeneration
        pendingExplicitLoadRuntimeKey = runtimeKey
        error = nil
        loadState = .loading(.validatingDirectory)
        loadTask = Task.detached { [weak self, lifecycle, pendingUnload] in
            do {
                await pendingUnload?.value
                try Task.checkCancellation()
                try await lifecycle.ensureLoaded(modelDirectory: directory,
                                                 maxContextTokens: maxContext,
                                                 options: options,
                                                 forceLogitsHead: forceLogitsHead) { [weak self] state in
                    Task { @MainActor in
                        self?.applyLoadState(state, generation: generation)
                    }
                }
            } catch is CancellationError {
            } catch let appError as AppInferenceError {
                await self?.applyLoadState(.failed(appError), generation: generation)
            } catch {
                await self?.applyLoadState(
                    .failed(.modelLoadFailed("\(error)")),
                    generation: generation)
            }
            await self?.clearLoadTask(generation: generation)
        }
    }

    public func cancelLoad() {
        guard canCancelLoad, let lifecycle = client as? AppModelLifecycleClient else { return }
        loadState = .cancelling
        loadGeneration &+= 1
        loadTask?.cancel()
        loadTask = nil
        pendingExplicitLoadRuntimeKey = nil
        unloadGeneration &+= 1
        let generation = unloadGeneration
        unloadTask = Task { [weak self, lifecycle] in
            await lifecycle.unload()
            guard let self, generation == self.unloadGeneration else { return }
            self.loadedRuntimeKey = nil
            self.loadState = .notLoaded
            self.clearUnloadTask(generation: generation)
        }
    }

    public func unloadModel() {
        guard canUnloadModel, let lifecycle = client as? AppModelLifecycleClient else { return }
        loadState = .unloading
        unloadGeneration &+= 1
        let generation = unloadGeneration
        unloadTask = Task { [weak self, lifecycle] in
            await lifecycle.unload()
            guard let self, generation == self.unloadGeneration else { return }
            self.loadedRuntimeKey = nil
            self.liveMemoryBytes = nil
            self.loadState = .notLoaded
            self.clearUnloadTask(generation: generation)
        }
    }

    public func installModel() {
        guard !isRunning, !loadState.isLoading, !isInstallingModel,
              requiresModelInstallation else {
            return
        }
        refreshInstallReadiness()
        guard canInstallModel else { return }
        installTask?.cancel()
        installer.cancel()
        resetInstallETA()
        let outputDirectory = URL(fileURLWithPath: modelPathText)
        installGeneration &+= 1
        let generation = installGeneration
        installState = .checking
        installTask = Task { [weak self, installer] in
            do {
                for try await event in installer.installDefaultModel(outputDirectory: outputDirectory) {
                    guard let self else { return }
                    self.applyInstallEvent(event, generation: generation)
                }
                self?.finishInstallStream(generation: generation)
            } catch is CancellationError {
                self?.finishInstallCancellation(generation: generation)
            } catch {
                self?.finishInstallFailure(error, generation: generation)
            }
        }
    }

    public func cancelInstall() {
        guard canCancelInstall else { return }
        installState = .cancelling
        installer.cancel()
    }

    public var hasPartialModelDownload: Bool {
        guard let paths = try? RemoteInstallPaths(outputDirectory: modelPathText) else {
            return false
        }
        return FileManager.default.fileExists(atPath: paths.partialDirectory)
            || FileManager.default.fileExists(atPath: paths.checkpointFile)
    }

    public var canDiscardModelDownload: Bool {
        hasPartialModelDownload && !isInstallingModel && !isRunning
    }

    public func discardModelDownload() {
        guard canDiscardModelDownload else { return }
        let outputDirectory = URL(fileURLWithPath: modelPathText)
        installGeneration &+= 1
        let generation = installGeneration
        installState = .discarding
        installTask = Task { [weak self, installer] in
            do {
                try await installer.discardPartialInstall(
                    outputDirectory: outputDirectory)
                guard let self, generation == self.installGeneration else { return }
                self.installTask = nil
                self.installState = .idle
                self.refreshInstallReadiness()
            } catch {
                self?.finishInstallFailure(error, generation: generation)
            }
        }
    }

    public func refreshInstallReadiness() {
        refreshInstallReadiness(
            at: URL(fileURLWithPath: modelPathText, isDirectory: true).standardizedFileURL)
    }

    public func recheckModelAtCurrentLocation() {
        let directory = URL(fileURLWithPath: modelPathText, isDirectory: true)
            .standardizedFileURL
        modelPathText = directory.path
        refreshInstallReadiness(at: directory)
    }

    private func refreshInstallReadiness(at outputDirectory: URL) {
        installationStatus = AppModelInstallationProbe.status(
            at: outputDirectory,
            descriptor: installer.descriptor)
        guard !isModelInstalled else { return }
        installReadiness = .checking
        do {
            let requirement = try installer.checkInstallRequirement(
                outputDirectory: outputDirectory)
            installReadiness = requirement.canInstall
                ? .ready(requirement)
                : .insufficientSpace(requirement)
        } catch {
            installReadiness = .failed("\(error)")
        }
    }

    private func applyInstallEvent(_ event: AppModelInstallEvent, generation: UInt64) {
        guard generation == installGeneration else { return }
        switch event {
        case .checking:
            resetInstallETA()
            installState = .checking
        case .downloadingMetadata:
            resetInstallETA()
            installState = .downloadingMetadata
        case .planning:
            resetInstallETA()
            installState = .planning
        case .reservingOutput:
            resetInstallETA()
            installState = .reservingOutput
        case .copyingPayload(let reused, let downloadedThisRun, let total):
            installState = .copyingPayload(
                reusedBytes: reused,
                downloadedThisRunBytes: downloadedThisRun,
                totalBytes: total)
            updateInstallETA(
                reusedBytes: reused,
                downloadedThisRunBytes: downloadedThisRun,
                totalBytes: total)
        case .hashingOutput(let file):
            resetInstallETA()
            installState = .hashingOutput(file)
        case .finalizing:
            resetInstallETA()
            installState = .finalizing
        case .installed(let directory):
            resetInstallETA()
            let directory = directory.standardizedFileURL
            installationStatus = AppModelInstallationProbe.status(
                at: directory,
                descriptor: installer.descriptor)
            guard installationStatus == .complete else {
                finishInstallFailure(
                    RepackError.configurationInvalid(detail: "completed install did not pass metadata validation"),
                    generation: generation)
                return
            }
            installState = .installed(modelDirectory: directory)
            installTask = nil
            modelPathText = directory.path
            // The installer promotes into a `realpath`-resolved directory,
            // which can differ from the row's logical path (the checkout's
            // `models/` is a symlink; on iOS `/var` is). `modelChoice`
            // canonicalizes both sides. A custom download root is not one of
            // the default row paths, so keep the already-selected row rather
            // than clearing the highlight after a finished download.
            selectedModelChoice = Self.modelChoice(for: directory,
                                                   descriptor: installer.descriptor)
                ?? selectedModelChoice
            loadState = .notLoaded
            persistModelSelection()
        }
    }

    private func finishInstallStream(generation: UInt64) {
        guard generation == installGeneration, installTask != nil else { return }
        if installState == .cancelling {
            finishInstallCancellation(generation: generation)
        } else if !isModelInstalled {
            finishInstallFailure(
                RepackError.configurationInvalid(detail: "installer ended before completion"),
                generation: generation)
        }
    }

    private func finishInstallCancellation(generation: UInt64) {
        guard generation == installGeneration else { return }
        installTask = nil
        installState = .cancelled
        resetInstallETA()
        refreshInstallReadiness()
    }

    private func updateInstallETA(
        reusedBytes: UInt64,
        downloadedThisRunBytes: UInt64,
        totalBytes: UInt64
    ) {
        let observation = DownloadETAObservation(
            reusedBytes: reusedBytes,
            downloadedThisRunBytes: downloadedThisRunBytes,
            totalBytes: totalBytes)
        let timestamp = installETATimestamp
        setInstallETAPresentation(
            installETAEstimator.update(observation, timestamp: timestamp))
    }

    private var installETATimestamp: Double {
        let components = installETAOrigin.duration(to: installETAClock.now).components
        return Double(components.seconds)
            + Double(components.attoseconds) / 1_000_000_000_000_000_000
    }

    private func resetInstallETA() {
        installETAEstimator.reset()
        installETAPresentation = .hidden
        installETAText = nil
    }

    private func setInstallETAPresentation(
        _ presentation: DownloadETAPresentation
    ) {
        installETAPresentation = presentation
        installETAText = DownloadETAFormatter.string(for: presentation)
    }

    private func applyPersistedSettings(forModelDirectory modelDirectory: URL) {
        guard settingsPersistenceEnabled else { return }
        let settings = MacAppSettingsFileStore.loadOrCreate(
            forModelDirectory: modelDirectory)
        runtimeOptions = AppRuntimeOptions(persisted: settings)
        sanitizeRuntimeOptionsForCurrentModel()
        maxContextTokens = settings.contextTokens
        temperature = settings.temperature
        topKEnabled = settings.topKEnabled
        topK = settings.topK
        topPEnabled = settings.topPEnabled
        topP = settings.topP
        newlineShortcut = settings.newlineShortcut
        sentPromptBehavior = settings.sentPromptBehavior
        promptReuseEnabled = settings.promptReuseEnabled
    }

    /// Keeps a load-time option inside what the selected install can actually
    /// run. Int8 KV is Qwen 3.6 only; the runner traps rather than misread a
    /// 3.8 timeline, so the app must fall back before asking it to load.
    private func sanitizeRuntimeOptionsForCurrentModel() {
        if !runtimeOptions.kvCacheMode.isAvailable(
            for: installDescriptor.architecture) {
            runtimeOptions.kvCacheMode = .fp16
        }
        // 3.8 routes to ten experts per token; 8 slots cannot hold one
        // layer's working set and `makeExpertCachePlan` traps on it.
        let minimumSlots = installDescriptor.architecture.topKExperts
        if runtimeOptions.expertCacheSlots < minimumSlots,
           let replacement = AppRuntimeOptions.allowedSlotCounts.first(
               where: { $0 >= minimumSlots }) {
            runtimeOptions.expertCacheSlots = replacement
        }
        let maximumChunk = min(
            AppRuntimeOptions.maximumPrefillChunkTokens(
                for: installDescriptor.architecture),
            memoryCap?.prefillChunkTokens ?? Int.max)
        if runtimeOptions.prefillChunkTokens > maximumChunk {
            runtimeOptions.prefillChunkTokens = maximumChunk
        }
        let maximumSlots = min(
            AppRuntimeOptions.maximumExpertCacheSlots(
                for: installDescriptor.architecture),
            memoryCap?.expertCacheSlots ?? Int.max)
        if runtimeOptions.expertCacheSlots > maximumSlots {
            runtimeOptions.expertCacheSlots = maximumSlots
        }
    }

    /// Persists edits made in the Settings tab without waiting for the next
    /// chat send.
    public func saveSettingsNow() {
        persistSettings()
    }

    private func persistSettings() {
        guard settingsPersistenceEnabled else { return }
        let settings = MacAppSettings(
            contextTokens: maxContextTokens,
            expertCacheSlots: runtimeOptions.expertCacheSlots,
            temperature: temperature,
            topKEnabled: topKEnabled,
            topK: topK,
            topPEnabled: topPEnabled,
            topP: topP,
            prefillEnabled: runtimeOptions.prefillEnabled,
            prefillChunkTokens: runtimeOptions.prefillChunkTokens,
            prefillAuto: runtimeOptions.prefillAuto,
            expertCachePolicy: runtimeOptions.expertCachePolicy,
            promptReuseEnabled: promptReuseEnabled,
            modelVerification: runtimeOptions.modelVerification,
            newlineShortcut: newlineShortcut,
            sentPromptBehavior: sentPromptBehavior,
            kvCacheMode: runtimeOptions.kvCacheMode)
        let modelDirectory = URL(fileURLWithPath: modelPathText, isDirectory: true)
        try? MacAppSettingsFileStore.save(
            settings,
            forModelDirectory: modelDirectory)
    }

    private func finishInstallFailure(_ error: Error, generation: UInt64) {
        guard generation == installGeneration else { return }
        installTask = nil
        resetInstallETA()
        let hasSavedDownload = hasPartialModelDownload
        installState = hasSavedDownload ? .recoverable("\(error)") : .failed("\(error)")
        if let repackError = error as? RepackError,
           case .diskSpaceInsufficient(let path, let required, let available) = repackError {
            let requirement = AppModelInstallRequirement(probePath: path,
                                                          requiredBytes: required,
                                                          availableBytes: available)
            installReadiness = .insufficientSpace(requirement)
        } else {
            refreshInstallReadiness()
            if hasSavedDownload {
                installState = .recoverable("\(error)")
            }
        }
    }

    func applyLoadState(_ state: AppModelLoadState) {
        applyLoadState(state, generation: loadGeneration)
    }

    private func applyLoadState(_ state: AppModelLoadState, generation: UInt64) {
        guard generation == loadGeneration else { return }
        if case .ready(let directory, _) = state,
           directory.standardizedFileURL.path
            != URL(fileURLWithPath: modelPathText).standardizedFileURL.path {
            return
        }
        loadState = state
        switch state {
        case .notLoaded:
            loadedRuntimeKey = nil
        case .loading, .cancelling, .unloading:
            break
        case .ready(_, let seconds):
            loadedRuntimeKey = pendingExplicitLoadRuntimeKey
                ?? activeRunRuntimeKey
                ?? currentRuntimeKey
            pendingExplicitLoadRuntimeKey = nil
            _ = seconds
        case .failed(let loadError):
            pendingExplicitLoadRuntimeKey = nil
            error = loadError
        }
    }

    public func clearOutput() {
        guard !isRunning else { return }
        outputPromptText = ""
        outputText = ""
        pendingImages.removeAll()
        pendingDocuments.removeAll()
        generationTranscriptMailbox?.reset()
        diagnostics = nil
        error = nil
        clearActiveSessionMessages()
    }

    public func run() {
        guard pendingReplyFork != nil ? canRunReplyFork : canRun else {
            // Never leave a staged fork behind a refused run: the next
            // ordinary send would silently become a fork.
            pendingReplyFork = nil
            return
        }
        let replyFork = pendingReplyFork
        let request: AppGenerationRequest
        do {
            request = try makeRequest()
        } catch let appError as AppInferenceError {
            pendingReplyFork = nil
            error = appError
            return
        } catch {
            pendingReplyFork = nil
            let appError = AppInferenceError.unknown("\(error)")
            self.error = appError
            return
        }
        pendingReplyFork = nil
        persistSettings()

        generationTranscriptMailbox?.reset()
        outputPromptText = request.prompt
        outputText = replyFork?.prefixText ?? ""
        if let replyFork {
            // The model is replacing the last reply from inside it: no user
            // turn was sent and no new bubble is owed.
            beginReplyFork(prefixText: replyFork.prefixText)
        } else {
            // The bubble shows what the user typed; the documents are chips on
            // that turn. `request.prompt` is the composed text the model reads.
            beginChatExchange(prompt: promptText,
                              images: request.images,
                              documents: pendingDocuments)
        }
        diagnostics = nil
        error = nil
        hasHandledTerminalEvent = false
        activeRunRuntimeKey = AppLoadedRuntimeKey(
            modelDirectory: request.modelDirectory,
            maxContextTokens: request.maxContextTokens,
            options: request.runtimeOptions,
            forceLogitsHead: !request.isPureGreedy)
        isCancellationPending = false
        liveTokenCount = 0
        liveElapsedDecodeSeconds = 0
        livePrefillDone = 0
        livePrefillTotal = 0
        livePrefillCached = 0
        livePrefillElapsedSeconds = 0
        livePrefillTokensPerSecond = 0
        liveMemoryBytes = nil
        // An image turn spends its first seconds in the vision tower, before
        // the text engine has any prefill counts to report. Naming that phase
        // separately is what stops a phone from showing "Prefill" for a
        // picture that is still being encoded.
        phase = request.hasImageContent ? .processingImage : .prefill
        runState = .running
        if sentPromptBehavior == .clear, replyFork == nil {
            promptText = ""
            pendingImages.removeAll()
            pendingDocuments.removeAll()
        }

        runTask = Task.detached { [weak self, activeClient, request] in
            guard let self else { return }
            do {
                for try await event in activeClient.generate(request) {
                    await self.apply(event)
                }
            } catch let appError as AppInferenceError {
                await self.finishStreamFailure(appError)
            } catch {
                await self.finishStreamFailure(.unknown("\(error)"))
            }
        }
    }

    /// Runs one Code-tab turn over the same loaded model and client as chat.
    /// The caller owns the Code transcript; this method only serializes the
    /// inference slot and forwards events.
    public func runCodeTurn(
        prompt: String,
        history: [AppChatTurn],
        images: [AppImageAttachment] = [],
        maxNewTokens: Int? = nil,
        onEvent: @escaping @MainActor @Sendable (AppInferenceEvent) -> Void
    ) async throws {
        guard !isAnyRunActive else {
            throw AppInferenceError.invalidRequest(
                "A generation is already running.")
        }
        guard isModelAvailable else {
            throw AppInferenceError.modelNotLoaded
        }
        guard !loadState.isLoading else {
            throw AppInferenceError.invalidRequest("The model is still loading.")
        }
        guard !hasStaleLoadedRuntime else {
            throw AppInferenceError.reloadRequired
        }
        let request = AppGenerationRequest(
            modelDirectory: URL(fileURLWithPath: modelPathText),
            prompt: prompt,
            images: images,
            history: history,
            maxNewTokens: maxNewTokens
                ?? maxNewTokensOverride ?? Self.defaultMaxNewTokens,
            maxContextTokens: effectiveMaxContextTokens,
            temperature: Float(temperature),
            topK: topKEnabled ? topK : nil,
            topP: topKEnabled && topPEnabled ? Float(topP) : nil,
            repetitionPenalty: 1.0,
            runtimeOptions: effectiveRuntimeOptions,
            promptReuseEnabled: promptReuseEnabled)
        if !isAppleEngine {
            try request.validate(requireModelDirectory: true)
        }
        generationTranscriptMailbox?.reset()
        externalRunActive = true
        defer { externalRunActive = false }
        for try await event in activeClient.generate(request) {
            onEvent(event)
        }
    }

    public func cancelCodeTurn() {
        activeClient.cancel()
    }

    public func cancel() {
        guard canCancel else { return }
        if externalRunActive {
            activeClient.cancel()
            return
        }
        isCancellationPending = true
        activeClient.cancel()
    }

    public func makeRequest() throws -> AppGenerationRequest {
        // A reply-page fork does not render the conversation: the session
        // resumes the exact token stream the page was captured on. `prompt`
        // carries the visible reply text before the page, which the bubble
        // shows and the next turn's history carries.
        if let fork = pendingReplyFork {
            let request = AppGenerationRequest(
                modelDirectory: URL(fileURLWithPath: modelPathText),
                prompt: fork.prefixText,
                images: [],
                history: [],
                maxNewTokens: maxNewTokensOverride ?? Self.defaultMaxNewTokens,
                maxContextTokens: effectiveMaxContextTokens,
                temperature: Float(temperature),
                topK: topKEnabled ? topK : nil,
                topP: topKEnabled && topPEnabled ? Float(topP) : nil,
                repetitionPenalty: 1.0,
                runtimeOptions: effectiveRuntimeOptions,
                promptReuseEnabled: promptReuseEnabled,
                replyPagePosition: fork.position)
            if !isAppleEngine {
                try request.validate(requireModelDirectory: true)
            }
            return request
        }
        let basePrompt = AppDocumentPrompt.compose(
            prompt: promptText, documents: pendingDocuments)
        let request = AppGenerationRequest(
            modelDirectory: URL(fileURLWithPath: modelPathText),
            prompt: ChartPrompt.augment(basePrompt, userText: promptText),
            images: pendingImages.map(\.attachment),
            history: activeSession.replayableMessages.map { message in
                chatTurn(for: message)
            },
            maxNewTokens: maxNewTokensOverride ?? Self.defaultMaxNewTokens,
            maxContextTokens: effectiveMaxContextTokens,
            temperature: Float(temperature),
            topK: topKEnabled ? topK : nil,
            topP: topKEnabled && topPEnabled ? Float(topP) : nil,
            repetitionPenalty: 1.0,
            runtimeOptions: effectiveRuntimeOptions,
            promptReuseEnabled: promptReuseEnabled)
        // AFM has no directory to validate; the OS owns the model.
        if !isAppleEngine {
            try request.validate(requireModelDirectory: true)
        }
        return request
    }

    /// The new-token cap when nothing overrides it. The old default was the
    /// whole context, so a degenerating model at a large context could loop
    /// for tens of thousands of tokens — minutes of repetition that reads as
    /// "never stops". The client still clamps this against
    /// `context − prompt`; this only bounds the runaway tail.
    private static let defaultMaxNewTokens = 8_192

    func apply(_ event: AppInferenceEvent) {
        switch event {
        case .prefillProgress(let done, let total, let cached, let elapsedSeconds):
            phase = .prefill
            livePrefillDone = done
            livePrefillTotal = total
            livePrefillCached = cached
            let elapsed = elapsedSeconds.isFinite ? max(elapsedSeconds, 0) : 0
            livePrefillElapsedSeconds = elapsed
            let computed = max(done - cached, 0)
            livePrefillTokensPerSecond = elapsed > 0
                ? Double(computed) / elapsed
                : 0
        case .token(let token):
            phase = .decode
            liveTokenCount = token.index + 1
            liveElapsedDecodeSeconds = token.elapsedDecodeSeconds
            if let reporter = client as? any AppInferenceMemoryReporting {
                liveMemoryBytes = reporter.currentInferenceMemoryBytes
            } else {
                liveMemoryBytes = memorySampler.sample()
            }
            if !token.textDelta.isEmpty {
                outputText += token.textDelta
            }
            updateStreamingAssistantMessage(
                with: generationTranscriptMailbox?.completeText ?? outputText)
        case .finished(let diagnostics):
            finishSuccessfully(diagnostics)
        case .cancelled(let diagnostics):
            finishCancelled(diagnostics)
        case .failed(let appError, let partial):
            diagnostics = partial
            materializeServiceTranscript()
            finishWithError(appError)
        }
    }

    private func finishSuccessfully(_ diagnostics: AppDiagnostics) {
        guard !hasHandledTerminalEvent else { return }
        hasHandledTerminalEvent = true
        materializeServiceTranscript()
        self.diagnostics = diagnostics
        finishTerminalRun()
    }

    private func finishCancelled(_ diagnostics: AppDiagnostics) {
        guard !hasHandledTerminalEvent else { return }
        hasHandledTerminalEvent = true
        materializeServiceTranscript()
        self.diagnostics = diagnostics
        error = .cancelled
        finishTerminalRun()
    }

    private func materializeServiceTranscript() {
        guard let reporter = client as? any AppInferenceTranscriptReporting else { return }
        outputText = reporter.generationTranscriptMailbox.completeText
    }

    private func finishWithError(_ appError: AppInferenceError) {
        guard !hasHandledTerminalEvent else { return }
        hasHandledTerminalEvent = true
        error = appError
        finishTerminalRun()
    }

    private func finishStreamFailure(_ appError: AppInferenceError) {
        materializeServiceTranscript()
        finishWithError(appError)
    }

    private func finishTerminalRun() {
        phase = .idle
        runState = .idle
        isCancellationPending = false
        activeRunRuntimeKey = nil
        runTask = nil
        endChatExchange(failureText: chatFailureText(for: error))
    }

    private func clearLoadTask(generation: UInt64) {
        guard generation == loadGeneration else { return }
        loadTask = nil
        pendingExplicitLoadRuntimeKey = nil
    }

    private func clearUnloadTask(generation: UInt64) {
        guard generation == unloadGeneration else { return }
        unloadTask = nil
    }

    /// Picks the installer for a descriptor's route. There are two remote
    /// routes and they are not interchangeable: a published `.finch` has
    /// nothing to repack, and a safetensors checkpoint has no finished layout
    /// to fetch. A descriptor with neither falls back to the repack client,
    /// which is what the probe-only entries have always used and which reports
    /// `supportsRemoteInstall == false` for them either way.
    private static func makeInstaller(
        descriptor: AppModelInstallDescriptor
    ) -> any AppModelInstallerClient {
        if let distribution = FinchDistributionInstallerClient(descriptor: descriptor) {
            return distribution
        }
        return RepackModelInstallerClient(descriptor: descriptor)
    }

    /// A row's destination is checkout-relative on the Mac and app-owned inside
    /// a bundle; both sides are canonicalized before comparing, because
    /// installers hand back `realpath`-resolved directories (the checkout's
    /// `models/` is a symlink here, and `/var` is one on iOS) while the row
    /// path is the logical one.
    private static func modelChoice(for directory: URL,
                                    descriptor: AppModelInstallDescriptor) -> AppModelChoice? {
        let directory = canonicalURL(directory)
        let candidates = AppModelChoice.allCases.filter { $0.descriptor == descriptor }
        if let root = AppModelLocation.packageRootURL() {
            return candidates.first {
                canonicalURL($0.defaultURL(packageRoot: root)) == directory
            }
        }
        return candidates.first {
            canonicalURL(AppModelLocation.appInstallURL(for: $0)) == directory
        }
    }

    private static func fallbackChoice(
        for descriptor: AppModelInstallDescriptor
    ) -> AppModelChoice? {
        AppModelChoice.allCases.first { $0.descriptor == descriptor }
    }

    private static func canonicalURL(_ url: URL) -> URL {
        url.standardizedFileURL.resolvingSymlinksInPath().standardizedFileURL
    }

}
