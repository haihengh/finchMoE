import AppKit
import Foundation
import Observation
import FinchCodeHarness
import FinchHarnessRunner
import FinchHarnessClients
import FinchMoEAppCore

/// Drives the Harness tab: open a project folder, edit the per-role model
/// assignments, run the staged workflow, and show the gates, tasks, artifacts,
/// and per-call metrics. The harness core is shared with the CLI; this type
/// only owns the window state and the human-in-the-loop continuations.
@MainActor
@Observable
final class HarnessWorkspaceModel {
    struct PendingGate: Identifiable {
        let id = UUID()
        let gate: HarnessGate
        let artifact: String
    }

    struct PendingCommand: Identifiable {
        let id = UUID()
        let command: String
        let taskID: String?
    }

    struct PendingBlocked: Identifiable {
        let id = UUID()
        let reason: String
        let tasks: [HarnessTaskCard]
    }

    /// One task waiting on another agent pass or a human decision. Carries
    /// the reviewer/verifier feedback and target files so the UI can explain
    /// *what* needs revision, not just show a bare status badge.
    struct TaskAttention: Identifiable {
        let id: String
        let title: String
        let goal: String
        let files: [String]
        let status: HarnessTaskStatus
        let attempts: Int
        let maxAttempts: Int
        let feedback: String
    }

    struct MetricRow: Identifiable {
        let id = UUID()
        let kind: String
        let timestamp: Date?
        let stage: String
        let role: String?
        let profile: String?
        let taskID: String?
        let seconds: Double?
        let promptTokens: Int?
        let cachedPromptTokens: Int?
        let outputTokens: Int?
        let prefillTokens: Int?
        let prefillSeconds: Double?
        let prefillTokensPerSecond: Double?
        let decodeSeconds: Double?
        let decodeTokensPerSecond: Double?
        let command: String?
        let passed: Bool?
    }

    /// Totals over the whole metrics file. Weighted speeds use the summed
    /// tokens and seconds, so fast short calls do not outweigh long ones.
    struct MetricsSummary {
        var modelCalls = 0
        var verifyRuns = 0
        var wallSeconds = 0.0
        var promptTokens = 0
        var cachedPromptTokens = 0
        var outputTokens = 0
        var prefillTokens = 0
        var prefillSeconds = 0.0
        var decodeSeconds = 0.0
        var verifySeconds = 0.0

        var prefillTokensPerSecond: Double? {
            prefillSeconds > 0 ? Double(prefillTokens) / prefillSeconds : nil
        }

        var decodeTokensPerSecond: Double? {
            decodeSeconds > 0 ? Double(outputTokens) / decodeSeconds : nil
        }
    }

    enum InspectorMode: String, CaseIterable, Identifiable {
        case tasks = "Tasks"
        case artifacts = "Artifacts"
        case metrics = "Stats"
        var id: String { rawValue }
    }

    // Project + configuration
    private(set) var projectRoot: URL?
    var config = HarnessRunConfig()
    var briefText = ""
    var conventionsText = ""
    var configError: String?
    var configLoaded = false

    // Run state
    var isRunning = false
    var log: [String] = []
    var pendingGate: PendingGate?
    var pendingCommand: PendingCommand?
    var pendingBlocked: PendingBlocked?
    var lastSummary: HarnessRunSummary?
    var runError: String?

    // Mirrors of the on-disk project
    var project: HarnessProject?
    var artifactPaths: [String] = []
    var selectedArtifactPath: String?
    var artifactText = ""
    var inspectorMode = InspectorMode.tasks
    var metrics: [MetricRow] = []

    @ObservationIgnored private var gateContinuation: CheckedContinuation<Bool, Never>?
    @ObservationIgnored private var commandContinuation:
        CheckedContinuation<HarnessCommandDecision, Never>?
    @ObservationIgnored private var blockedContinuation:
        CheckedContinuation<HarnessBlockedDecision, Never>?
    @ObservationIgnored private var runTask: Task<Void, Never>?
    @ObservationIgnored private var pollTask: Task<Void, Never>?
    @ObservationIgnored private var client: HTTPModelClient?
    @ObservationIgnored private var saveTask: Task<Void, Never>?
    /// `finchModelOptions()` probes every preset's manifest on disk, so the
    /// result is cached until the project or an assignment changes.
    @ObservationIgnored private var cachedFinchModelOptions: [FinchModelOption]?
    /// The app's model state, used to list the Finch installs this Mac
    /// already has so a role's picker reads like the app's model menu.
    @ObservationIgnored private let appModel: AppModel?

    init(appModel: AppModel? = nil) {
        self.appModel = appModel
    }

    private struct MetricRecord: Decodable {
        var kind: String?
        var timestamp: Date?
        var stage: String
        var role: String?
        var profile: String?
        var taskID: String?
        var seconds: Double?
        var promptTokens: Int?
        var cachedPromptTokens: Int?
        var outputTokens: Int?
        var prefillTokens: Int?
        var prefillSeconds: Double?
        var prefillTokensPerSecond: Double?
        var decodeSeconds: Double?
        var decodeTokensPerSecond: Double?
        var command: String?
        var passed: Bool?
    }

    // MARK: - Projects

    func presentProjectPicker() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = true
        panel.prompt = "Open"
        panel.message = "Choose a project folder. Harness files are created in harness/ when absent."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        openProject(url.standardizedFileURL)
    }

    func openProject(_ url: URL) {
        do {
            var loaded = try HarnessProjectScaffold.create(projectRoot: url)
            var needsSave = false
            // A fresh scaffold carries two placeholder profiles ("large",
            // "small") pointing at /path/to. The app picks models from the
            // Finch installs it can see, so start from an empty registry
            // instead of showing placeholder names in every role picker.
            if Self.hasOnlyPlaceholderModels(loaded) {
                loaded.models = HarnessModelRegistry()
                needsSave = true
            } else if Self.raiseTruncatedOutputBudgets(&loaded) {
                needsSave = true
            }
            // A project edited outside the app may set token limits that the
            // profile's context cannot hold; make them fit before the first
            // run, not only on the next edit.
            if Self.fitProfileContexts(&loaded) {
                needsSave = true
            }
            let configuredServer = loaded.serverBinary
            let serverNeedsMigration = configuredServer == nil
                || configuredServer?.hasPrefix("/path/to/") == true
                || (configuredServer.map(HarnessProjectScaffold.isDebugServerPath) ?? false)
            if serverNeedsMigration,
               let binary = HarnessProjectScaffold.defaultServerBinaryPath(),
               binary != configuredServer {
                loaded.serverBinary = binary
                needsSave = true
            }
            if needsSave {
                try loaded.save(projectRoot: url)
            }
            projectRoot = url
            config = loaded
            configError = nil
            configLoaded = true
            refreshFinchModels()
            briefText = (try? String(contentsOf: loaded.briefURL(projectRoot: url),
                                     encoding: .utf8)) ?? ""
            conventionsText = (try? String(contentsOf: loaded.conventionsURL(projectRoot: url),
                                           encoding: .utf8)) ?? ""
            log = ["Opened \(url.path)"]
            lastSummary = nil
            runError = nil
            reloadFromDisk()
            loadMetrics()
        } catch {
            configError = "\(error)"
        }
    }

    func closeProject() {
        guard !isRunning else { return }
        projectRoot = nil
        configLoaded = false
        project = nil
        artifactPaths = []
        artifactText = ""
        metrics = []
        log = []
        lastSummary = nil
        runError = nil
    }

    /// Records that the brief gained requirements and moves the project back
    /// to planning. The next run plans only the new work, keeps existing
    /// tasks/approvals, and asks for a fresh plan approval. Returns false
    /// when the project has no plan yet (a normal first run will plan it).
    @discardableResult
    func requestRevision() -> Bool {
        guard !isRunning, let root = projectRoot else { return false }
        save()
        let store = HarnessProjectStore(
            root: root.appendingPathComponent("harness"))
        guard var loaded = try? store.load(),
              !loaded.tasks.isEmpty else { return false }
        loaded.stage = .plan
        loaded.revisionRequested = true
        loaded.approvedGates.remove(.plan)
        loaded.approvedGates.remove(.release)
        loaded.verificationPassed = false
        loaded.artifacts.removeAll { $0.kind == .release }
        do {
            try store.save(loaded)
            project = loaded
            appendNote("Requirements updated; Run to plan the new work.")
            return true
        } catch {
            runError = "Could not request a revision: \(error)"
            return false
        }
    }

    /// The folder a local harness project's code lives in, for handoff to the
    /// Code tab.
    var codeWorkspaceURL: URL? {
        projectRoot.map { config.workspaceURL(projectRoot: $0) }
    }

    /// Resets a task for another agent attempt with its previous feedback
    /// preserved, so the coder sees the reviewer/verifier notes on retry.
    /// A human uses this after fixing the cause (a missing tool, a bad verify
    /// command); the harness itself never silently retries past the attempts
    /// limit.
    func requeue(taskID: String) {
        guard !isRunning, let root = projectRoot else { return }
        let store = HarnessProjectStore(
            root: root.appendingPathComponent("harness"))
        guard var loaded = try? store.load(),
              let index = loaded.tasks.firstIndex(where: { $0.id == taskID })
        else { return }
        loaded.tasks[index].status = .needsRevision
        loaded.tasks[index].attempts = 0
        let existing = loaded.tasks[index].notes?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let marker = "Recovery attempt: implement the task files with finch-file blocks and re-run verify."
        if !existing.contains("Recovery attempt:") {
            loaded.tasks[index].notes = existing.isEmpty
                ? marker : existing + "\n\n" + marker
        }
        do {
            try store.save(loaded)
            project = loaded
            appendNote("Task \(taskID) will be retried by the agent with its previous feedback.")
        } catch {
            runError = "Could not requeue \(taskID): \(error)"
        }
    }

    // MARK: - Saving

    func save() {
        guard let root = projectRoot else { return }
        Self.fitProfileContexts(&config)
        do {
            try config.save(projectRoot: root)
            try Data(briefText.utf8).write(
                to: config.briefURL(projectRoot: root), options: .atomic)
            try Data(conventionsText.utf8).write(
                to: config.conventionsURL(projectRoot: root), options: .atomic)
        } catch {
            configError = "Could not save: \(error)"
            return
        }
        do {
            try config.validate()
            configError = nil
        } catch {
            configError = "\(error)"
        }
    }

    /// Debounced autosave for edits made in the setup panel.
    func saveSoon() {
        saveTask?.cancel()
        saveTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(700))
            guard !Task.isCancelled else { return }
            self?.save()
        }
    }

    func validateNow() {
        do {
            try config.validate()
            configError = nil
        } catch {
            configError = "\(error)"
        }
    }

    // MARK: - Finch models and API models

    /// One installed `.finch` install offered in a role's model menu. It is
    /// only a menu entry: picking it reuses (or creates) a profile whose
    /// directory is `url`, so two roles on one model share a load.
    struct FinchModelOption: Identifiable, Hashable {
        var id: String
        var title: String
        var url: URL
        var appChoice: AppModelChoice?
    }

    /// The Finch models a role can use: the app's installed presets, the
    /// model the app currently has selected, other `.finch` installs in the
    /// download folder, and local profiles already saved in the project.
    /// Deduplicated by directory so one model never appears twice.
    func finchModelOptions() -> [FinchModelOption] {
        if let cachedFinchModelOptions { return cachedFinchModelOptions }
        let options = computeFinchModelOptions()
        cachedFinchModelOptions = options
        return options
    }

    /// Re-probes the installed models; call after an install or when the tab
    /// reappears.
    func refreshFinchModels() {
        cachedFinchModelOptions = nil
    }

    private func computeFinchModelOptions() -> [FinchModelOption] {
        var seen = Set<String>()
        var options: [FinchModelOption] = []
        func add(_ option: FinchModelOption) {
            let key = option.url.standardizedFileURL.path
            guard seen.insert(key).inserted else { return }
            options.append(option)
        }
        if let appModel {
            for choice in appModel.modelChoices
            where appModel.installStatus(for: choice) == .complete {
                add(FinchModelOption(
                    id: "choice:\(choice.rawValue)",
                    title: choice.label,
                    url: appModel.installLocation(for: choice),
                    appChoice: choice))
            }
            if let current = finchModelFromApp(appModel) {
                add(current)
            }
            if let root = appModel.modelDownloadRoot {
                for url in Self.finchFolders(in: root) {
                    add(FinchModelOption(id: "path:\(url.path)",
                                         title: Self.modelTitle(for: url),
                                         url: url,
                                         appChoice: nil))
                }
            }
        }
        for profile in config.models.profiles where profile.isLocal {
            guard let directory = profile.directory,
                  Self.isFinchInstall(directory) else { continue }
            add(FinchModelOption(
                id: "profile:\(profile.id)",
                title: profile.displayName ?? Self.modelTitle(for: directory),
                url: directory,
                appChoice: nil))
        }
        return options
    }

    var externalProfiles: [HarnessModelProfile] {
        config.models.profiles.filter { $0.kind == .external }
    }

    var currentFinchModel: FinchModelOption? {
        appModel.flatMap(finchModelFromApp(_:))
    }

    var canUseCurrentModel: Bool { currentFinchModel != nil }

    private func finchModelFromApp(_ appModel: AppModel) -> FinchModelOption? {
        let url = URL(fileURLWithPath: appModel.modelPathText).standardizedFileURL
        guard Self.isFinchInstall(url) else { return nil }
        return FinchModelOption(id: "current",
                                title: appModel.installDescriptor.displayName,
                                url: url,
                                appChoice: appModel.selectedModelChoice)
    }

    /// Points a role at a Finch install, reusing an existing profile when the
    /// same directory is already configured.
    func assign(_ role: HarnessRole, toFinch option: FinchModelOption) {
        let url = option.url.standardizedFileURL
        if let existing = config.models.profiles.first(where: {
            $0.isLocal && $0.directory?.standardizedFileURL == url
        }) {
            config.models.assign(role, to: existing.id)
            return
        }
        let id = uniqueProfileID(Self.profileID(for: option))
        config.models.upsert(.local(id: id,
                                    directory: url,
                                    maxContextTokens: 8_192,
                                    defaultMaxOutputTokens: 4_096,
                                    displayName: option.title))
        config.models.assign(role, to: id)
        refreshFinchModels()
    }

    func assign(_ role: HarnessRole, toProfileID profileID: String) {
        config.models.assign(role, to: profileID)
    }

    func isRole(_ role: HarnessRole, assignedToFinch option: FinchModelOption) -> Bool {
        guard let id = config.models.assignments[role.rawValue],
              let profile = config.models.profile(id: id),
              profile.isLocal else { return false }
        return profile.directory?.standardizedFileURL
            == option.url.standardizedFileURL
    }

    func isRole(_ role: HarnessRole, assignedToProfileID profileID: String) -> Bool {
        config.models.assignments[role.rawValue] == profileID
    }

    func isRoleBound(_ role: HarnessRole) -> Bool {
        config.models.assignments[role.rawValue] != nil
    }

    var missingModelRoles: [HarnessRole] {
        HarnessModelRegistry.requiredRoles.filter {
            config.models.assignments[$0.rawValue] == nil
        }
    }

    func roleModelLabel(_ role: HarnessRole) -> String {
        guard let id = config.models.assignments[role.rawValue],
              let profile = config.models.profile(id: id) else {
            return "Choose a model…"
        }
        if profile.isLocal {
            let name: String
            if let displayName = profile.displayName {
                name = displayName
            } else if let directory = profile.directory {
                name = Self.modelTitle(for: directory)
            } else {
                name = profile.id
            }
            if let directory = profile.directory, !Self.isFinchInstall(directory) {
                return "\(name) (not found)"
            }
            return name
        }
        let provider = profile.provider?.displayName ?? "API"
        return profile.displayName ?? "\(provider) · \(profile.model ?? profile.id)"
    }

    func useCurrentModelForAllRoles() {
        guard let option = currentFinchModel else { return }
        for role in HarnessModelRegistry.requiredRoles {
            assign(role, toFinch: option)
        }
    }

    /// A folder the user picked in a role's menu. Any `.finch` install works,
    /// not only the app's presets.
    func chooseFinchFolder(for role: HarnessRole) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Use Model"
        panel.message = "Choose a .finch model folder (it contains manifest.json)."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let standardized = url.standardizedFileURL
        guard Self.isFinchInstall(standardized) else {
            configError = url.lastPathComponent
                + " is not a .finch model folder: manifest.json was not found."
            return
        }
        configError = nil
        assign(role, toFinch: FinchModelOption(
            id: "path:\(standardized.path)",
            title: Self.modelTitle(for: standardized),
            url: standardized,
            appChoice: nil))
    }

    func addExternalProfile(displayName: String,
                            provider: HarnessExternalProvider,
                            baseURL: URL,
                            modelID: String,
                            apiKeyVariable: String?) {
        let base = displayName.isEmpty ? modelID : displayName
        let id = uniqueProfileID(Self.sanitizedID(base))
        config.models.upsert(.external(
            id: id,
            provider: provider,
            baseURL: baseURL,
            model: modelID,
            apiKeyEnvironmentVariable: apiKeyVariable,
            displayName: displayName.isEmpty ? nil : displayName))
    }

    func removeProfile(id: String) {
        config.models.profiles.removeAll { $0.id == id }
        for (role, profileID) in config.models.assignments where profileID == id {
            config.models.assignments.removeValue(forKey: role)
        }
    }

    // MARK: - Token limits

    var usesDefaultTokenLimits: Bool { config.roleLimits == nil }

    func inputLimit(for role: HarnessRole) -> Int {
        config.roleLimits?[role.rawValue]?.inputTokens
            ?? HarnessRoleProfiles.profile(for: role).contextBudgetTokens
    }

    func outputLimit(for role: HarnessRole) -> Int {
        if let override = config.roleLimits?[role.rawValue]?.outputTokens {
            return override
        }
        if let id = config.models.assignments[role.rawValue],
           let profile = config.models.profile(id: id) {
            return profile.defaultMaxOutputTokens
        }
        return 4_096
    }

    func setTokenLimits(for role: HarnessRole,
                        input: Int? = nil,
                        output: Int? = nil) {
        var limits = config.roleLimits?[role.rawValue]
            ?? HarnessRoleTokenLimits(inputTokens: inputLimit(for: role),
                                      outputTokens: outputLimit(for: role))
        if let input {
            limits.inputTokens = min(max(input, 256), 131_072)
        }
        if let output {
            limits.outputTokens = min(max(output, 16), 65_536)
        }
        if config.roleLimits == nil { config.roleLimits = [:] }
        config.roleLimits?[role.rawValue] = limits
    }

    func resetTokenLimits() {
        config.roleLimits = nil
    }

    /// The effective context of each local model after the fit, so a user who
    /// sets large limits can see the bucket the server will actually use.
    var profileContextSummary: String {
        let locals = config.models.profiles.filter { $0.isLocal }
        guard !locals.isEmpty else { return "" }
        return "Model contexts: " + locals.map {
            "\($0.displayName ?? $0.id) \($0.maxContextTokens.formatted())"
        }.joined(separator: " · ")
    }

    /// The harness reserves input + output tokens in the model's context.
    /// A local profile's context is derived from the roles assigned to it
    /// (at least 8K), snapped to a FinchMoEServer bucket, so lowering a
    /// limit brings a previously grown context back down. External profiles
    /// are only ever grown. Returns whether anything changed.
    @discardableResult
    private static func fitProfileContexts(_ config: inout HarnessRunConfig) -> Bool {
        var changed = false
        for index in config.models.profiles.indices {
            let profile = config.models.profiles[index]
            var needed = 0
            for role in HarnessModelRegistry.requiredRoles
            where config.models.assignments[role.rawValue] == profile.id {
                let input = config.roleLimits?[role.rawValue]?.inputTokens
                    ?? HarnessRoleProfiles.profile(for: role).contextBudgetTokens
                let output = config.roleLimits?[role.rawValue]?.outputTokens
                    ?? profile.defaultMaxOutputTokens
                needed = max(needed, input + output)
            }
            let target: Int
            if profile.isLocal {
                target = FinchMoEServerContext.bucket(
                    atLeast: max(needed, 8_192))
            } else {
                target = max(needed, profile.maxContextTokens)
            }
            if target != profile.maxContextTokens {
                config.models.profiles[index].maxContextTokens = target
                changed = true
            }
        }
        return changed
    }

    func chooseServerBinary() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.prompt = "Choose"
        panel.message = "Choose the FinchMoEServer executable."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        config.serverBinary = url.path
    }

    private func uniqueProfileID(_ base: String) -> String {
        var candidate = base
        var suffix = 2
        let ids = Set(config.models.profiles.map(\.id))
        while ids.contains(candidate) {
            candidate = "\(base)-\(suffix)"
            suffix += 1
        }
        return candidate
    }

    private static func profileID(for option: FinchModelOption) -> String {
        if let choice = option.appChoice { return choice.rawValue }
        return sanitizedID(option.url.deletingPathExtension().lastPathComponent)
    }

    private static func sanitizedID(_ raw: String) -> String {
        let allowed = CharacterSet(charactersIn:
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
        let id = String(raw.unicodeScalars.map {
            allowed.contains($0) ? Character($0) : "-"
        })
        return id.isEmpty ? "model" : id
    }

    private static func modelTitle(for url: URL) -> String {
        let name = url.deletingPathExtension().lastPathComponent
        return name.isEmpty ? url.lastPathComponent : name
    }

    private static func isFinchInstall(_ url: URL) -> Bool {
        FileManager.default.fileExists(
            atPath: url.appendingPathComponent("manifest.json").path)
    }

    private static func finchFolders(in root: URL) -> [URL] {
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]) else { return [] }
        return entries
            .filter { $0.pathExtension == "finch" && isFinchInstall($0) }
            .sorted {
                $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent)
                    == .orderedAscending
            }
    }

    /// A scaffolded project starts with two `/path/to` placeholder profiles.
    /// They validate but mean nothing to the app user, who picks real Finch
    /// installs from a menu instead.
    private static func hasOnlyPlaceholderModels(_ config: HarnessRunConfig) -> Bool {
        guard !config.models.profiles.isEmpty else { return false }
        return config.models.profiles.allSatisfy {
            $0.isLocal && ($0.directory?.path.hasPrefix("/path/to/") ?? true)
        }
    }

    /// The first app builds created local profiles with a 2,048-token output
    /// cap, which truncates a multi-task planner JSON mid-object. Raise only
    /// those app-created profiles (they carry a display name and the exact
    /// 8,192/2,048 signature); hand-written configs are left alone.
    private static func raiseTruncatedOutputBudgets(_ config: inout HarnessRunConfig) -> Bool {
        var changed = false
        for index in config.models.profiles.indices {
            var profile = config.models.profiles[index]
            guard profile.isLocal,
                  profile.displayName != nil,
                  profile.maxContextTokens == 8_192,
                  profile.defaultMaxOutputTokens == 2_048 else { continue }
            profile.defaultMaxOutputTokens = 4_096
            config.models.profiles[index] = profile
            changed = true
        }
        return changed
    }

    // MARK: - Running

    func start() {
        guard !isRunning, let root = projectRoot else { return }
        save()
        do {
            try config.validate()
        } catch {
            runError = "\(error)"
            return
        }
        guard !briefText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            runError = "The project brief is empty."
            return
        }

        let options = HTTPModelClient.Options(
            serverBinary: config.serverBinary.map { URL(fileURLWithPath: $0) },
            serverPort: config.serverPort,
            serverArguments: config.serverArguments ?? [],
            logDirectory: root.appendingPathComponent("harness/logs"))
        let client = HTTPModelClient(options: options)
        self.client = client
        let interaction = HarnessUIInteraction(
            gateHandler: { [weak self] gate, artifact in
                await self?.requestGate(gate, artifact: artifact) ?? false
            },
            commandHandler: { [weak self] command, taskID in
                await self?.requestCommand(command, taskID: taskID) ?? .skip
            },
            blockedHandler: { [weak self] reason, tasks in
                await self?.requestBlocked(reason: reason, tasks: tasks) ?? .stop
            },
            noteHandler: { [weak self] message in
                await self?.appendNote(message)
            })
        let runner = HarnessRunner(projectRoot: root,
                                   config: config,
                                   client: client,
                                   interaction: interaction)
        isRunning = true
        runError = nil
        lastSummary = nil
        pendingGate = nil
        pendingCommand = nil
        pendingBlocked = nil
        log.removeAll()
        appendNote("Run started: \(config.projectName ?? root.lastPathComponent)")

        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(1_200))
                guard let self, self.isRunning else { return }
                self.reloadFromDisk()
                self.loadMetrics()
            }
        }
        runTask = Task { [weak self] in
            guard let self else { return }
            do {
                let summary = try await runner.run()
                self.finish(summary: summary, error: nil)
            } catch is CancellationError {
                self.finish(summary: nil, error: "Cancelled")
            } catch {
                self.finish(summary: nil, error: "\(error)")
            }
        }
    }

    func stop() {
        guard isRunning else { return }
        appendNote("Cancelling…")
        resolveGate(false)
        resolveCommand(.skip)
        resolveBlocked(.stop)
        runTask?.cancel()
    }

    private func finish(summary: HarnessRunSummary?, error: String?) {
        isRunning = false
        pendingBlocked = nil
        pollTask?.cancel()
        pollTask = nil
        if let summary {
            lastSummary = summary
            appendNote(summary.completed
                       ? "Finished: \(summary.stage.displayName) after \(summary.steps) steps, \(summary.modelCalls) model calls."
                       : "Stopped: \(summary.stage.displayName). \(summary.blockedReason ?? "")")
        }
        if let error {
            runError = error
            appendNote("Error: \(error)")
        }
        reloadFromDisk()
        loadMetrics()
        let client = self.client
        self.client = nil
        Task { await client?.shutdown() }
    }

    // MARK: - Gates and commands

    func requestGate(_ gate: HarnessGate, artifact: String) async -> Bool {
        if let continuation = gateContinuation {
            gateContinuation = nil
            continuation.resume(returning: false)
        }
        return await withCheckedContinuation { continuation in
            gateContinuation = continuation
            pendingGate = PendingGate(gate: gate, artifact: artifact)
        }
    }

    func resolveGate(_ approved: Bool) {
        pendingGate = nil
        let continuation = gateContinuation
        gateContinuation = nil
        continuation?.resume(returning: approved)
    }

    func requestCommand(_ command: String,
                        taskID: String?) async -> HarnessCommandDecision {
        if let continuation = commandContinuation {
            commandContinuation = nil
            continuation.resume(returning: .skip)
        }
        return await withCheckedContinuation { continuation in
            commandContinuation = continuation
            pendingCommand = PendingCommand(command: command, taskID: taskID)
        }
    }

    func resolveCommand(_ decision: HarnessCommandDecision) {
        pendingCommand = nil
        let continuation = commandContinuation
        commandContinuation = nil
        continuation?.resume(returning: decision)
    }

    func requestBlocked(reason: String,
                        tasks: [HarnessTaskCard]) async -> HarnessBlockedDecision {
        if let continuation = blockedContinuation {
            blockedContinuation = nil
            continuation.resume(returning: .stop)
        }
        return await withCheckedContinuation { continuation in
            blockedContinuation = continuation
            pendingBlocked = PendingBlocked(reason: reason, tasks: tasks)
        }
    }

    func resolveBlocked(_ decision: HarnessBlockedDecision) {
        pendingBlocked = nil
        let continuation = blockedContinuation
        blockedContinuation = nil
        continuation?.resume(returning: decision)
    }

    /// The workspace a verify command runs in, when a project is open.
    var workspaceURL: URL? {
        projectRoot.map { config.workspaceURL(projectRoot: $0) }
    }

    /// Drives the badge on the pending-command card. This is the same
    /// classifier the runner uses for in-workspace auto-approval.
    func isCommandInWorkspace(_ command: String) -> Bool {
        guard let workspaceURL else { return false }
        return HarnessCommandClassifier.isWorkspaceContained(
            command, workspace: workspaceURL)
    }

    func appendNote(_ message: String) {
        log.append(message)
        if log.count > 600 { log.removeFirst(log.count - 600) }
    }

    // MARK: - Disk mirrors

    func reloadFromDisk() {
        guard let root = projectRoot else { return }
        let store = HarnessProjectStore(root: root.appendingPathComponent("harness"))
        if store.exists(), let loaded = try? store.load() {
            project = loaded
        }
        let artifacts = HarnessArtifactStore(
            root: root.appendingPathComponent("harness/artifacts"))
        artifactPaths = artifacts.list()
        if let selectedArtifactPath, artifactPaths.contains(selectedArtifactPath) {
            loadArtifact(selectedArtifactPath)
        } else {
            selectedArtifactPath = nil
            artifactText = ""
        }
    }

    func loadArtifact(_ path: String) {
        guard let root = projectRoot else { return }
        let store = HarnessArtifactStore(
            root: root.appendingPathComponent("harness/artifacts"))
        selectedArtifactPath = path
        artifactText = (try? store.read(path)) ?? ""
    }

    func loadMetrics() {
        guard let root = projectRoot else {
            metrics = []
            return
        }
        let url = root.appendingPathComponent("harness/metrics.jsonl")
        guard let text = try? String(contentsOf: url, encoding: .utf8) else {
            metrics = []
            return
        }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        var rows: [MetricRow] = []
        for line in text.split(separator: "\n") {
            guard let data = line.data(using: .utf8),
                  let record = try? decoder.decode(MetricRecord.self, from: data)
            else { continue }
            rows.append(MetricRow(
                kind: record.kind ?? "model",
                timestamp: record.timestamp,
                stage: record.stage,
                role: record.role,
                profile: record.profile,
                taskID: record.taskID,
                seconds: record.seconds,
                promptTokens: record.promptTokens,
                cachedPromptTokens: record.cachedPromptTokens,
                outputTokens: record.outputTokens,
                prefillTokens: record.prefillTokens,
                prefillSeconds: record.prefillSeconds,
                prefillTokensPerSecond: record.prefillTokensPerSecond,
                decodeSeconds: record.decodeSeconds,
                decodeTokensPerSecond: record.decodeTokensPerSecond,
                command: record.command,
                passed: record.passed))
        }
        metrics = rows
    }

    var metricsSummary: MetricsSummary {
        var summary = MetricsSummary()
        for row in metrics {
            if row.kind == "verify" || row.kind == "setup" || row.kind == "repair" {
                summary.verifyRuns += 1
                summary.verifySeconds += row.seconds ?? 0
                continue
            }
            summary.modelCalls += 1
            summary.wallSeconds += row.seconds ?? 0
            summary.promptTokens += row.promptTokens ?? 0
            summary.cachedPromptTokens += row.cachedPromptTokens ?? 0
            summary.outputTokens += row.outputTokens ?? 0
            summary.prefillTokens += row.prefillTokens ?? 0
            summary.prefillSeconds += row.prefillSeconds ?? 0
            summary.decodeSeconds += row.decodeSeconds ?? 0
        }
        return summary
    }

    // MARK: - Presentation helpers

    /// True when the setup is complete enough to start: a model for each
    /// role, a non-empty brief, and a config that validates. The UI disables
    /// Run until this holds, so the first click never lands on an error.
    var canStart: Bool {
        guard configLoaded, !isRunning else { return false }
        guard missingModelRoles.isEmpty else { return false }
        guard !briefText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { return false }
        return (try? config.validate()) != nil
    }

    var stageLabel: String {
        project?.stage.displayName ?? "Not started"
    }

    var taskSummary: String {
        guard let project, !project.tasks.isEmpty else { return "No tasks yet" }
        let counts = Dictionary(grouping: project.tasks, by: \.status)
        return HarnessTaskStatus.allCases.compactMap { status in
            guard let group = counts[status], !group.isEmpty else { return nil }
            return "\(group.count) \(status.displayName)"
        }.joined(separator: " · ")
    }

    /// Tasks the user should be able to see without reading raw state:
    /// ones the agent will revise automatically, and ones that ran out of
    /// attempts and need a decision.
    var attentionTasks: [TaskAttention] {
        guard let project else { return [] }
        return project.tasks.filter(\.needsAttention).map { task in
            TaskAttention(id: task.id,
                          title: task.title,
                          goal: task.goal,
                          files: task.files,
                          status: task.status,
                          attempts: task.attempts,
                          maxAttempts: task.maxAttempts,
                          feedback: task.feedback ?? "")
        }
    }

    var attentionHeadline: String {
        let tasks = attentionTasks
        guard !tasks.isEmpty else { return "" }
        let blocked = tasks.filter { $0.status == .blocked }.count
        let revisions = tasks.count - blocked
        if blocked > 0 && revisions > 0 {
            return "\(blocked) blocked · \(revisions) need revision"
        }
        if blocked > 0 {
            return blocked == 1 ? "1 task is blocked" : "\(blocked) tasks are blocked"
        }
        return revisions == 1
            ? "1 task needs revision"
            : "\(revisions) tasks need revision"
    }

    var nextPhasesLabel: String {
        guard let project else { return "" }
        let phases = HarnessScheduler.upcomingPhases(for: project)
        guard !phases.isEmpty else { return "" }
        return phases.map { phase in
            let steps = phase.steps.prefix(3).map { "\($0)" }.joined(separator: ", ")
            let more = phase.steps.count > 3 ? ", …" : ""
            return "\(phase.profileID)\(phase.isLocal ? "" : " (external)"): \(steps)\(more)"
        }.joined(separator: "  →  ")
    }

    static func roleHint(_ role: HarnessRole) -> String {
        switch role {
        case .orchestrator:
            return "Breaks ties when the flow blocks — use your strongest reasoner."
        case .drafter:
            return "Writes the vision, concept and release note."
        case .planner:
            return "Turns the concept into task cards — complex reasoning; use the largest model."
        case .coder:
            return "Implements one small task at a time — a fast 35B is enough."
        case .reviewer:
            return "Checks work against the acceptance criteria — use the largest model."
        case .verifier:
            return "Runs commands; no model."
        }
    }
}

/// The interaction bridge: the runner calls these from its actor; each
/// closure hops to the main-actor model and waits for the human's decision.
struct HarnessUIInteraction: HarnessInteraction {
    let gateHandler: @Sendable (HarnessGate, String) async -> Bool
    let commandHandler: @Sendable (String, String?) async -> HarnessCommandDecision
    let blockedHandler: @Sendable (String, [HarnessTaskCard]) async -> HarnessBlockedDecision
    let noteHandler: @Sendable (String) async -> Void

    func approveGate(_ gate: HarnessGate, artifact: String) async -> Bool {
        await gateHandler(gate, artifact)
    }

    func confirmVerifyCommand(_ command: String,
                              taskID: String?) async -> HarnessCommandDecision {
        await commandHandler(command, taskID)
    }

    func resolveBlockedTasks(reason: String,
                             tasks: [HarnessTaskCard]) async -> HarnessBlockedDecision {
        await blockedHandler(reason, tasks)
    }

    func note(_ message: String) async {
        await noteHandler(message)
    }
}
