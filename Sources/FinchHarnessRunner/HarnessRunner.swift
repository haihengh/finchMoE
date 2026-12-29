import Foundation
import FinchCodeHarness

public struct HarnessRunSummary: Sendable, Equatable {
    public var projectName: String
    public var stage: HarnessStage
    public var completed: Bool
    public var steps: Int
    public var modelCalls: Int
    public var blockedReason: String?

    public init(projectName: String,
                stage: HarnessStage,
                completed: Bool,
                steps: Int,
                modelCalls: Int,
                blockedReason: String? = nil) {
        self.projectName = projectName
        self.stage = stage
        self.completed = completed
        self.steps = steps
        self.modelCalls = modelCalls
        self.blockedReason = blockedReason
    }
}

public enum HarnessRunnerError: Error, Equatable, CustomStringConvertible {
    case setup(String)
    case missingBrief(String)
    case unboundRole(HarnessRole)
    case artifactMissing(String)
    case invalidPlan(String)
    case invalidReview(String)
    case promptTooLarge(String)

    public var description: String {
        switch self {
        case .setup(let message): return "harness setup failed: \(message)"
        case .missingBrief(let path): return "the project brief is missing or empty: \(path)"
        case .unboundRole(let role): return "role \(role.rawValue) has no model assigned"
        case .artifactMissing(let path): return "required artifact is missing: \(path)"
        case .invalidPlan(let message): return "the planner's task list is invalid: \(message)"
        case .invalidReview(let message): return "the reviewer's verdicts are invalid: \(message)"
        case .promptTooLarge(let message): return "prompt budget: \(message)"
        }
    }
}

/// The step loop. One model call per step, one artifact per step, state saved
/// after every step, and a human gate wherever the scheduler asks for one.
/// The runner is an actor so a CLI and the future app cannot run two steps of
/// the same project concurrently by accident.
public actor HarnessRunner {
    public let projectRoot: URL
    public let config: HarnessRunConfig
    private let client: any HarnessModelClient
    private let interaction: any HarnessInteraction
    private let promptBuilder = HarnessPromptBuilder()

    private var project: HarnessProject
    private var artifacts: HarnessArtifactStore
    private var stateStore: HarnessProjectStore
    private var workspace: HarnessWorkspace
    private var verifier: HarnessVerifier
    private var brief = ""
    private var conventions = ""
    private var metricsURL: URL
    private var modelCalls = 0

    /// How verify commands are approved for the rest of this run. Set by the
    /// human's choice at a command prompt; never persisted.
    private enum CommandPolicy {
        case ask
        case inWorkspace
        case all
    }

    private var commandPolicy: CommandPolicy = .ask

    /// The last detected build system, and the package fingerprint whose
    /// Node dependencies this run has already installed.
    private var environment: HarnessEnvironment?
    private var installedNodeFingerprint: String?

    /// Automatic blocked-task retries used in this run. Once exhausted, the
    /// human is asked whether to retry again or stop.
    private var recoveryRounds = 0
    private let maxRecoveryRounds = 2

    public init(projectRoot: URL,
                config: HarnessRunConfig,
                client: any HarnessModelClient,
                interaction: any HarnessInteraction = AutoInteraction()) {
        self.projectRoot = projectRoot
        self.config = config
        self.client = client
        self.interaction = interaction
        let harnessRoot = projectRoot.appendingPathComponent("harness")
        self.artifacts = HarnessArtifactStore(
            root: harnessRoot.appendingPathComponent("artifacts"))
        self.stateStore = HarnessProjectStore(root: harnessRoot)
        self.workspace = HarnessWorkspace(
            root: config.workspaceURL(projectRoot: projectRoot))
        self.verifier = HarnessVerifier(
            workspace: config.workspaceURL(projectRoot: projectRoot))
        self.metricsURL = harnessRoot.appendingPathComponent("metrics.jsonl")
        self.project = HarnessProject(
            name: config.projectName ?? projectRoot.lastPathComponent)
    }

    public func run() async throws -> HarnessRunSummary {
        try await prepare()
        var steps = 0
        do {
            while steps < config.maxSteps {
                // A UI Stop or a cancelled CLI run must take effect between
                // steps, not only when the next model call happens to fail.
                try Task.checkCancellation()
                let step = HarnessScheduler.nextStep(for: project)
                steps += 1
                switch step {
                case .complete:
                    try save()
                    return summary(completed: true, steps: steps)

                case .blocked(let reason):
                    if try await recoverFromBlocked(reason: reason) {
                        continue
                    }
                    try save()
                    return summary(completed: false, steps: steps,
                                   blockedReason: reason)

                case .humanGate(let gate):
                    let approved = try await askGate(gate)
                    if approved {
                        project.approve(gate)
                    } else {
                        try save()
                        return summary(completed: false, steps: steps,
                                       blockedReason: "gate declined: \(gate.rawValue)")
                    }
                    try save()

                case .advanceStage(let stage):
                    try project.enter(stage)
                    try save()

                case .verify:
                    let passed = try await runProjectCheck()
                    try save()
                    if !passed {
                        return summary(
                            completed: false, steps: steps,
                            blockedReason: "the project check failed; fix the tasks or add new ones")
                    }

                case .draftVision, .draftConcept, .planTasks, .extendPlan,
                     .implement, .review, .draftRelease:
                    try await runModelStep(step)
                    try save()
                }
            }
            try save()
            return summary(completed: false, steps: steps,
                           blockedReason: "step limit \(config.maxSteps) reached")
        } catch {
            try? save()
            throw error
        }
    }

    // MARK: - Setup

    private func prepare() async throws {
        do {
            try config.validate()
        } catch {
            throw HarnessRunnerError.setup("\(error)")
        }
        let fileManager = FileManager.default
        var isDirectory: ObjCBool = false
        guard fileManager.fileExists(atPath: workspace.root.path,
                                     isDirectory: &isDirectory),
              isDirectory.boolValue else {
            throw HarnessRunnerError.setup(
                "workspace does not exist: \(workspace.root.path)")
        }
        let briefURL = config.briefURL(projectRoot: projectRoot)
        guard let briefText = try? String(contentsOf: briefURL, encoding: .utf8),
              !briefText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw HarnessRunnerError.missingBrief(briefURL.path)
        }
        brief = briefText
        let conventionsURL = config.conventionsURL(projectRoot: projectRoot)
        conventions = (try? String(contentsOf: conventionsURL, encoding: .utf8))
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .flatMap { $0.isEmpty ? nil : $0 }
            ?? "No additional conventions."

        try fileManager.createDirectory(
            at: metricsURL.deletingLastPathComponent(),
            withIntermediateDirectories: true)

        environment = HarnessEnvironmentProbe.detect(at: workspace.root)
        writeEnvironmentRecord()
        await interaction.note(
            "environment: \(environment?.summary ?? "not detected")")

        if stateStore.exists() {
            var loaded = try stateStore.load()
            loaded.models = config.models
            // A new run is an explicit retry: when the project would
            // otherwise stop immediately on blocked tasks, give those tasks
            // a fresh attempt instead of requiring a separate Requeue click.
            // Notes/attempts reset so the coder sees the current workspace
            // and the environment preflight can fix what blocked it before.
            var requeued = 0
            if case .blocked = HarnessScheduler.nextStep(for: loaded) {
                for index in loaded.tasks.indices
                where loaded.tasks[index].status == .blocked
                    || (loaded.tasks[index].attemptsExhausted
                        && loaded.tasks[index].status != .approved
                        && loaded.tasks[index].status != .done) {
                    // Keep the reviewer/verifier notes so the retry has the
                    // feedback; only the attempts are reset.
                    Self.markForRecovery(&loaded.tasks[index])
                    requeued += 1
                }
            }
            project = loaded
            if requeued > 0 {
                await interaction.note(
                    "harness: retrying \(requeued) blocked task(s) on this run")
            }
        } else {
            project = HarnessProject(
                name: config.projectName ?? projectRoot.lastPathComponent)
            project.models = config.models
        }
        try save()
        await interaction.note(
            "harness: project '\(project.name)' at stage \(project.stage.rawValue)")
    }

    // MARK: - Blocked-task recovery

    private func blockedTasks() -> [HarnessTaskCard] {
        project.tasks.filter {
            $0.status == .blocked
                || ($0.attemptsExhausted
                    && $0.status != .approved
                    && $0.status != .done)
        }
    }

    /// Retries blocked tasks before giving up: the coder gets the reviewer or
    /// verify notes again with fresh attempts. After the automatic rounds,
    /// the human is asked whether to retry once more or stop.
    private func recoverFromBlocked(reason: String) async throws -> Bool {
        let blocked = blockedTasks()
        guard !blocked.isEmpty else { return false }
        if recoveryRounds < maxRecoveryRounds {
            recoveryRounds += 1
            resetBlockedTasks(blocked)
            await interaction.note(
                "recovery: retrying \(blocked.count) blocked task(s) "
                    + "(round \(recoveryRounds)/\(maxRecoveryRounds))")
            try save()
            return true
        }
        let decision = await interaction.resolveBlockedTasks(
            reason: reason,
            tasks: blocked.compactMap { project.task($0.id) })
        guard decision == .retry else { return false }
        recoveryRounds = 0
        resetBlockedTasks(blocked)
        await interaction.note(
            "recovery: retrying \(blocked.count) blocked task(s) at the user's request")
        try save()
        return true
    }

    private func resetBlockedTasks(_ tasks: [HarnessTaskCard]) {
        for task in tasks {
            guard var card = project.task(task.id) else { continue }
            Self.markForRecovery(&card)
            project.updateTask(card)
        }
    }

    /// Resets a blocked task for another coder attempt while preserving the
    /// reviewer/verifier notes that say what to fix.
    private static func markForRecovery(_ card: inout HarnessTaskCard) {
        card.status = .needsRevision
        card.attempts = 0
        let existing = card.notes?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let marker = "Recovery attempt: implement the task files with finch-file blocks and re-run verify."
        if !existing.contains("Recovery attempt:") {
            card.notes = existing.isEmpty
                ? marker
                : existing + "\n\n" + marker
        }
    }

    // MARK: - Gates and the project check

    private func askGate(_ gate: HarnessGate) async throws -> Bool {
        if config.gateMode == .auto { return true }
        let text = try artifactText(for: gate)
        return await interaction.approveGate(gate, artifact: text)
    }

    private func artifactText(for gate: HarnessGate) throws -> String {
        let kind: HarnessArtifactKind
        switch gate {
        case .vision: kind = .vision
        case .conceptChoice: kind = .concept
        case .plan: kind = .plan
        case .release: kind = .release
        }
        guard let record = project.artifact(kind) else {
            throw HarnessRunnerError.artifactMissing(kind.rawValue)
        }
        return try artifacts.read(record.relativePath)
    }

    /// Runs the project-level check and records it. A missing command is a
    /// policy pass (per-task checks are still the real gates).
    private func runProjectCheck() async throws -> Bool {
        let command = config.projectVerifyCommand
            ?? "true  # no project check configured"
        let dependency = try await ensureNodeDependencies(taskID: nil)
        let result: HarnessVerifyResult
        if let dependency, !dependency.passed {
            result = dependency
        } else {
            let confirmed = await confirmCommand(command, taskID: nil)
            if confirmed {
                result = try verifier.run(command)
            } else {
                result = HarnessVerifyResult(command: command, exitCode: -2,
                                             timedOut: false, seconds: 0,
                                             output: "declined by the human")
            }
        }
        if dependency == nil || dependency?.passed == true {
            try recordVerify(result, taskID: nil)
        }
        let body = """
        # Verification

        command: \(result.command)
        exit: \(result.exitCode)\(result.timedOut ? " (timed out)" : "")
        seconds: \(String(format: "%.2f", result.seconds))
        passed: \(result.passed)

        ## Output
        ```
        \(result.output)
        ```
        """
        let path = try artifacts.write(kind: .verification,
                                       name: "verification.md",
                                       contents: body)
        project.record(HarnessArtifactRecord(
            kind: .verification, relativePath: path,
            summary: result.passed ? "passed" : "failed"))
        project.verificationPassed = result.passed
        await interaction.note(
            "verify: \(result.passed ? "passed" : "failed") (\(result.command))")
        return result.passed
    }

    // MARK: - Environment preparation

    /// Installs Node dependencies when package.json or a lockfile changed.
    /// Returns nil when there was nothing to do; otherwise the install's own
    /// result, which the caller uses as the verify failure when it did not
    /// pass. The install is recorded as a `setup` metric so its wall time is
    /// visible without being mistaken for a model call.
    private func ensureNodeDependencies(taskID: String?) async throws
        -> HarnessVerifyResult? {
        let detected = HarnessEnvironmentProbe.detect(at: workspace.root)
        environment = detected
        writeEnvironmentRecord()
        guard detected.kind == .node,
              let install = detected.installCommand,
              let fingerprint = detected.fingerprint else { return nil }

        let nodeModules = workspace.root.appendingPathComponent("node_modules")
        let stampURL = workspace.root
            .appendingPathComponent("harness/.node-install-stamp")
        let stamp = try? String(contentsOf: stampURL, encoding: .utf8)
        if FileManager.default.fileExists(atPath: nodeModules.path),
           installedNodeFingerprint == fingerprint || stamp == fingerprint {
            installedNodeFingerprint = fingerprint
            return nil
        }

        let confirmed = await confirmCommand(install, taskID: taskID)
        let result: HarnessVerifyResult
        if confirmed {
            await interaction.note(
                "environment: installing Node dependencies "
                    + "(\(detected.packageManager ?? "npm"))…")
            result = try verifier.run(install)
        } else {
            result = HarnessVerifyResult(
                command: install, exitCode: -2, timedOut: false, seconds: 0,
                output: "dependency install declined by the human")
        }
        try recordCommand(result, taskID: taskID, kind: "setup")
        if result.passed {
            installedNodeFingerprint = fingerprint
            try? FileManager.default.createDirectory(
                at: stampURL.deletingLastPathComponent(),
                withIntermediateDirectories: true)
            try? fingerprint.write(to: stampURL, atomically: true,
                                   encoding: .utf8)
            environment = HarnessEnvironmentProbe.detect(at: workspace.root)
            writeEnvironmentRecord()
            await interaction.note(
                "environment: installed Node dependencies "
                    + "(\(String(format: "%.1f", result.seconds)) s)")
        } else {
            await interaction.note(
                "environment: dependency install failed "
                    + "(\(firstLine(of: result.output)))")
        }
        return result
    }

    private func writeEnvironmentRecord() {
        guard let environment else { return }
        var record: [String: Any] = [
            "kind": environment.kind.rawValue,
            "summary": environment.summary,
            "nodeModulesPresent": environment.nodeModulesPresent,
            "updatedAt": ISO8601DateFormatter().string(from: Date()),
        ]
        if let manager = environment.packageManager {
            record["packageManager"] = manager
        }
        if let command = environment.installCommand {
            record["installCommand"] = command
        }
        if let fingerprint = environment.fingerprint {
            record["fingerprint"] = fingerprint
        }
        guard let data = try? JSONSerialization.data(
            withJSONObject: record,
            options: [.prettyPrinted, .sortedKeys]) else { return }
        let url = workspace.root
            .appendingPathComponent("harness/environment.json")
        try? FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        try? data.write(to: url, options: .atomic)
    }

    private func confirmCommand(_ command: String, taskID: String?) async -> Bool {
        if config.verifyMode == .auto { return true }
        switch commandPolicy {
        case .all:
            return true
        case .inWorkspace:
            if HarnessCommandClassifier.isWorkspaceContained(
                command, workspace: workspace.root) {
                return true
            }
        case .ask:
            break
        }
        let decision = await interaction.confirmVerifyCommand(command,
                                                              taskID: taskID)
        switch decision {
        case .runOnce:
            return true
        case .skip:
            return false
        case .runAndApproveInWorkspace:
            commandPolicy = .inWorkspace
            await interaction.note(
                "verify: auto-approving later commands that stay inside the workspace")
            return true
        case .runAndApproveAll:
            commandPolicy = .all
            await interaction.note(
                "verify: auto-approving every command for the rest of this run")
            return true
        }
    }

    // MARK: - Model steps

    private func runModelStep(_ step: HarnessStep) async throws {
        guard let role = HarnessScheduler.role(for: step) else {
            throw HarnessRunnerError.setup("step \(step) has no role")
        }
        guard let profile = project.models.profile(for: role) else {
            throw HarnessRunnerError.unboundRole(role)
        }
        let roleProfile = HarnessRoleProfiles.profile(for: role)
        let limits = config.roleLimits?[role.rawValue]
        let inputBudget = limits?.inputTokens ?? roleProfile.contextBudgetTokens
        let outputTokens = limits?.outputTokens ?? profile.defaultMaxOutputTokens
        let budget = min(inputBudget,
                         profile.maxContextTokens - outputTokens)
        guard budget >= 256 else {
            throw HarnessRunnerError.setup(
                "profile \(profile.id) leaves \(budget) prompt tokens for "
                    + "\(role.rawValue); lower its input/output limits or "
                    + "raise the model's context")
        }

        let task = stepTask(step)
        let excerpts = try stepExcerpts(step, budget: budget)
        func buildPrompt(_ files: [HarnessExcerpt]) throws -> HarnessPrompt {
            try promptBuilder.build(
                profile: roleProfile,
                projectBrief: brief,
                conventions: conventions,
                stageContext: stageContext(for: step),
                task: task,
                excerpts: files,
                instruction: instruction(for: step),
                budget: HarnessPromptBudget(maxPromptTokens: budget))
        }
        let prompt: HarnessPrompt
        do {
            prompt = try buildPrompt(excerpts)
        } catch HarnessPromptError.overBudget {
            // Supporting context never blocks a step; retry with only the
            // task's files.
            do {
                let fallback = try stepExcerpts(
                    step, budget: budget, includeSupporting: false)
                prompt = try buildPrompt(fallback)
            } catch {
                throw HarnessRunnerError.promptTooLarge("\(error)")
            }
        } catch {
            throw HarnessRunnerError.promptTooLarge("\(error)")
        }

        let request = HarnessModelRequest(
            profile: profile,
            role: role,
            stage: project.stage,
            taskID: task?.id,
            prompt: prompt.text,
            maxOutputTokens: outputTokens,
            temperature: config.temperature)
        await interaction.note(
            "call: \(role.rawValue) on \(profile.id) "
                + "(~\(prompt.estimatedTokens) prompt tokens)")
        let response = try await client.complete(request)
        modelCalls += 1
        try record(Metric(
            kind: "model",
            timestamp: Date(),
            stage: project.stage.rawValue,
            role: role.rawValue,
            profile: profile.id,
            taskID: task?.id,
            promptCharacters: prompt.text.count,
            responseCharacters: response.text.count,
            promptTokens: response.promptTokens,
            cachedPromptTokens: response.cachedPromptTokens,
            outputTokens: response.outputTokens,
            seconds: response.seconds,
            prefillTokens: response.prefillTokens,
            prefillSeconds: response.prefillSeconds,
            prefillTokensPerSecond: response.prefillTokensPerSecond,
            decodeSeconds: response.decodeSeconds,
            decodeTokensPerSecond: response.decodeTokensPerSecond))
        try recordTranscript(step: step,
                             role: role,
                             profile: profile,
                             prompt: prompt,
                             response: response)
        try await apply(step: step, text: response.text)
    }

    private func stepTask(_ step: HarnessStep) -> HarnessTaskCard? {
        if case .implement(let id) = step { return project.task(id) }
        return nil
    }

    /// Supporting context for a new-file task: package/config files and a
    /// couple of existing components. Bounded so a large project cannot crowd
    /// the task files out of the prompt.
    private func supportingExcerpts(for card: HarnessTaskCard,
                                    excluding taskFiles: Set<String>,
                                    budget: Int)
        throws -> [HarnessExcerpt] {
        let root = workspace.root
        let taskText = ([card.title, card.goal] + card.acceptance
                        + (card.notes.map { [$0] } ?? []))
            .joined(separator: " ").lowercased()
        func stem(_ path: String) -> String {
            ((path as NSString).lastPathComponent as NSString)
                .deletingPathExtension.lowercased()
        }
        var components: [String] = []
        for dir in ["components", "src/components"] {
            let url = root.appendingPathComponent(dir)
            guard let names = try? FileManager.default.contentsOfDirectory(
                atPath: url.path) else { continue }
            for name in names where !name.hasPrefix(".") {
                let relative = dir + "/" + name
                if !taskFiles.contains(relative) {
                    components.append(relative)
                }
            }
        }
        let matched = components.filter { taskText.contains(stem($0)) }
            .sorted { lhs, rhs in
                let l = taskText.range(of: stem(lhs))?.lowerBound
                    ?? taskText.endIndex
                let r = taskText.range(of: stem(rhs))?.lowerBound
                    ?? taskText.endIndex
                if l != r { return l < r }
                return lhs.localizedStandardCompare(rhs) == .orderedAscending
            }
        let base = components.filter {
            !matched.contains($0) && Self.isBaseComponent($0)
        }.sorted { $0.localizedStandardCompare($1) == .orderedAscending }
        var candidates = Array(matched.prefix(6))
        candidates.append(contentsOf: ["package.json", "tsconfig.json"])
        candidates.append(contentsOf: base.prefix(2))
        candidates.append(contentsOf: [
            "app/globals.css", "src/styles/global.css", "src/index.css",
            "app/layout.tsx", "src/layouts/Layout.astro",
        ])
        // Reserve room for the role prompt, brief, task card and task files;
        // the estimate is deliberately conservative (the builder measures
        // the whole prompt and retries without supporting context if needed).
        let cap = min(12_000, max(0, (budget - 2_000) * 4))
        guard cap >= 400 else { return [] }
        var excerpts: [HarnessExcerpt] = []
        var seen = taskFiles
        var total = 0
        for path in candidates where !seen.contains(path) {
            guard total < cap,
                  let contents = try? workspace.read(path) else { continue }
            seen.insert(path)
            let remaining = max(300, min(4_000, cap - total))
            let bounded = contents.count > remaining
                ? String(contents.prefix(remaining)) + "\n…(truncated)"
                : contents
            excerpts.append(HarnessExcerpt(path: path, content: bounded))
            total += bounded.count
        }
        return excerpts
    }

    private static func isBaseComponent(_ path: String) -> Bool {
        let name = (path as NSString).lastPathComponent.lowercased()
        return name.contains("glass") || name.contains("card")
            || name.contains("button") || name.contains("theme")
    }

    private func stepExcerpts(_ step: HarnessStep,
                              budget: Int = 3_072,
                              includeSupporting: Bool = true) throws -> [HarnessExcerpt] {
        switch step {
        case .draftConcept:
            return try [artifactExcerpt(kind: .vision)]
        case .planTasks:
            return try [artifactExcerpt(kind: .vision), artifactExcerpt(kind: .concept)]
        case .implement(let id):
            guard let card = project.task(id) else { return [] }
            var excerpts = try workspace.excerpts(for: card.files)
            // Give the coder the project's package/config and the existing
            // components it needs to match imports and style, without it
            // trying to inspect files with shell commands.
            if includeSupporting {
                let seen = Set(card.files)
                excerpts.append(contentsOf: try supportingExcerpts(
                    for: card, excluding: seen, budget: budget))
            }
            return excerpts
        case .review(let ids):
            var seen = Set<String>()
            var excerpts: [HarnessExcerpt] = []
            for id in ids {
                guard let card = project.task(id) else { continue }
                for path in card.files where seen.insert(path).inserted {
                    if let contents = try workspace.read(path) {
                        excerpts.append(HarnessExcerpt(path: path, content: contents))
                    }
                }
            }
            return excerpts
        case .draftRelease:
            var excerpts: [HarnessExcerpt] = []
            if let verification = project.artifact(.verification) {
                excerpts.append(try artifactExcerpt(relativePath: verification.relativePath))
            }
            if let plan = project.artifact(.plan) {
                excerpts.append(try artifactExcerpt(relativePath: plan.relativePath))
            }
            return excerpts
        default:
            return []
        }
    }

    private func artifactExcerpt(kind: HarnessArtifactKind) throws -> HarnessExcerpt {
        guard let record = project.artifact(kind) else {
            throw HarnessRunnerError.artifactMissing(kind.rawValue)
        }
        return try artifactExcerpt(relativePath: record.relativePath)
    }

    private func artifactExcerpt(relativePath: String) throws -> HarnessExcerpt {
        let text = try artifacts.read(relativePath)
        return HarnessExcerpt(path: "harness/artifacts/\(relativePath)",
                              content: text)
    }

    private func stageContext(for step: HarnessStep) -> String {
        var lines: [String] = []
        lines.append("Stage: \(project.stage.displayName).")
        let counts = Dictionary(grouping: project.tasks, by: \.status)
            .map { "\($0.key.rawValue) \($0.value.count)" }
            .sorted()
            .joined(separator: ", ")
        lines.append("Tasks: \(project.tasks.count) total (\(counts)).")
        let detected = HarnessEnvironmentProbe.detect(at: workspace.root)
        environment = detected
        lines.append("Environment: \(detected.promptLine)")
        switch step {
        case .implement(let id):
            if let card = project.task(id) {
                lines.append("Task \(id), attempt \(card.attempts + 1) of \(card.maxAttempts).")
                if let notes = card.notes?
                    .trimmingCharacters(in: .whitespacesAndNewlines),
                   !notes.isEmpty,
                   card.lastVerifyPassed == false
                       || card.status == .needsRevision
                       || card.status == .blocked {
                    if card.lastVerifyPassed == false {
                        let kind = HarnessFailureClassifier.classify(note: notes)
                        lines.append("Failure kind: \(kind.rawValue). \(kind.guidance)")
                        lines.append("The previous attempt failed:\n\(notes)")
                    } else {
                        lines.append("Feedback from the previous attempt:\n\(notes)")
                    }
                }
                let missing = workspace.missingFiles(among: card.files)
                if !missing.isEmpty {
                    lines.append("Files to create: \(missing.joined(separator: ", ")).")
                }
            }
        case .review(let ids):
            lines.append("Implemented tasks awaiting review: \(ids.joined(separator: ", ")).")
        case .draftRelease:
            lines.append(project.verificationPassed
                         ? "The project check passed."
                         : "No project check has run.")
        default:
            break
        }
        return lines.joined(separator: "\n")
    }

    private func instruction(for step: HarnessStep) -> String {
        switch step {
        case .draftVision:
            return """
            Draft the project vision from the brief. Reply in Markdown with \
            exactly these sections:
            ## Problem
            ## Users
            ## Success criteria
            ## Non-goals
            Keep it under 400 words.
            """
        case .draftConcept:
            return """
            Draft the concept from the approved vision. Reply in Markdown with \
            exactly these sections:
            ## Problem
            ## Options
            ### Option A/B/C (goal, rough plan, trade-offs)
            ## Recommendation
            ## Non-goals
            Keep it under 800 words.
            """
        case .planTasks:
            return "Produce the plan and the task cards as JSON."
        case .extendPlan:
            let existing = project.tasks
                .map { "\($0.id) \($0.title) [\($0.status.rawValue)]" }
                .joined(separator: "\n")
            let maxID = project.tasks.compactMap { Int($0.id) }.max() ?? 0
            let nextID = String(format: "%04d", maxID + 1)
            return """
            The project brief has new or expanded requirements. Plan only the
            new work; do not repeat existing tasks.

            Existing tasks:
            \(existing)

            Return the plan and ONLY the new task cards as JSON. Use ids
            continuing from \(nextID), and dependencies may name existing
            tasks above or other new tasks.
            """
        case .implement(let id):
            return """
            Implement task \(id) now, changing only its listed files. Files in \
            the Files section that are not in the task card's files list are \
            supporting project context: read them for imports and conventions, \
            but do not edit them. Create every file in the task card's files \
            list; do not use finch-run to inspect files.
            """
        case .review(let ids):
            let cards = ids.compactMap { project.task($0)?.promptText() }
                .joined(separator: "\n\n")
            return "Review these tasks against their acceptance criteria.\n\n\(cards)"
        case .draftRelease:
            return """
            Draft the release note from the plan, the task list and the \
            verification result. Reply in Markdown with exactly these sections:
            ## Summary
            ## What changed
            ## Verification
            ## Known issues
            Keep it under 400 words.
            """
        default:
            return ""
        }
    }

    // MARK: - Applying model output

    private func apply(step: HarnessStep, text: String) async throws {
        switch step {
        case .draftVision:
            try recordText(text, kind: .vision, name: "vision.md")
        case .draftConcept:
            try recordText(text, kind: .concept, name: "concept.md")
        case .planTasks:
            try await applyPlan(text)
        case .extendPlan:
            try await applyPlanExtension(text)
        case .implement(let id):
            try await applyImplementation(id, text: text)
        case .review(let ids):
            try await applyReview(ids, text: text)
        case .draftRelease:
            try recordText(text, kind: .release, name: "release.md")
        default:
            break
        }
    }

    private func recordText(_ text: String,
                            kind: HarnessArtifactKind,
                            name: String) throws {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw HarnessRunnerError.setup("the model returned an empty \(kind.rawValue) artifact")
        }
        let path = try artifacts.write(kind: kind, name: name, contents: text)
        project.record(HarnessArtifactRecord(kind: kind,
                                             relativePath: path,
                                             summary: firstLine(of: text)))
    }

    private func applyPlan(_ text: String) async throws {
        let plan: HarnessPlanResponse
        do {
            plan = try HarnessJSON.decode(HarnessPlanResponse.self, from: text)
        } catch {
            throw HarnessRunnerError.invalidPlan(
                "\(error) (the raw reply is saved under harness/runs/)")
        }
        let cards: [HarnessTaskCard]
        do {
            cards = try plan.validatedCards()
        } catch {
            throw HarnessRunnerError.invalidPlan(
                "\(error) (the raw reply is saved under harness/runs/)")
        }
        guard !cards.isEmpty else {
            throw HarnessRunnerError.invalidPlan("the planner returned no tasks")
        }
        var planBody = "# Plan\n\n"
        if let text = plan.plan, !text.isEmpty {
            planBody += text + "\n\n"
        }
        planBody += cards.map { $0.promptText() }.joined(separator: "\n\n")
        let planPath = try artifacts.write(kind: .plan, name: "plan.md", contents: planBody)
        for card in cards {
            try artifacts.write(kind: .task,
                                name: "\(card.id).md",
                                contents: card.promptText())
        }
        project.tasks = cards
        project.record(HarnessArtifactRecord(kind: .plan,
                                             relativePath: planPath,
                                             summary: "\(cards.count) tasks"))
        project.refreshReadiness()
        await interaction.note("plan: \(cards.count) tasks")
    }

    /// Merges tasks planned for a revised brief into the existing plan. The
    /// existing tasks and approvals stay; only the new work is added, and
    /// the plan gate is left unapproved so the human reviews the revision.
    private func applyPlanExtension(_ text: String) async throws {
        let plan: HarnessPlanResponse
        do {
            plan = try HarnessJSON.decode(HarnessPlanResponse.self, from: text)
        } catch {
            throw HarnessRunnerError.invalidPlan(
                "\(error) (the raw reply is saved under harness/runs/)")
        }
        let newCards = plan.tasks.map { $0.card() }
        guard !newCards.isEmpty else {
            throw HarnessRunnerError.invalidPlan(
                "the planner returned no new tasks for the revision")
        }
        let existingIDs = Set(project.tasks.map(\.id))
        do {
            for card in newCards {
                try HarnessTaskCardValidator.validate(card)
                guard !existingIDs.contains(card.id) else {
                    throw HarnessTaskCardError.duplicateID(card.id)
                }
            }
            try HarnessTaskCardValidator.validate(project.tasks + newCards)
        } catch {
            throw HarnessRunnerError.invalidPlan(
                "the revised task list is invalid: \(error)")
        }

        var planBody = "# Plan\n\n"
        if let summary = plan.plan, !summary.isEmpty {
            planBody += "## Revision\n\n\(summary)\n\n"
        }
        planBody += (project.tasks + newCards)
            .map { $0.promptText() }
            .joined(separator: "\n\n")
        let planPath = try artifacts.write(kind: .plan,
                                           name: "plan.md",
                                           contents: planBody)
        for card in newCards {
            try artifacts.write(kind: .task,
                                name: "\(card.id).md",
                                contents: card.promptText())
        }
        project.tasks.append(contentsOf: newCards)
        project.record(HarnessArtifactRecord(
            kind: .plan,
            relativePath: planPath,
            summary: "\(project.tasks.count) tasks (revised)"))
        project.revisionRequested = nil
        project.refreshReadiness()
        await interaction.note(
            "plan: added \(newCards.count) task(s) for the revised brief")
    }

    private func applyImplementation(_ id: String, text: String) async throws {
        guard var card = project.task(id) else {
            throw HarnessRunnerError.setup("implement step for unknown task \(id)")
        }
        card.attempts += 1
        card.status = .running
        card.lastVerifyPassed = nil

        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("BLOCKED:") {
            card.status = .blocked
            card.notes = String(trimmed.dropFirst("BLOCKED:".count))
                .trimmingCharacters(in: .whitespacesAndNewlines)
            project.updateTask(card)
            try writeImplementationArtifact(card, files: [:], verify: nil,
                                            note: "BLOCKED: \(card.notes ?? "")")
            await interaction.note("blocked: task \(id): \(card.notes ?? "")")
            return
        }

        let edits = HarnessFileEditParser.edits(in: text)
        let parsedCommands = HarnessShellCommandParser.commands(in: text)
        let hasPriorFeedback = !(card.notes?
            .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        // Repairs accompany file edits; they never replace them. A response
        // with only shell commands does not implement the task.
        let repairsAllowed = card.attempts > 1 || hasPriorFeedback
        let repairCommands = edits.isEmpty || !repairsAllowed
            ? [] : Array(parsedCommands.prefix(2))
        guard !edits.isEmpty else {
            card.status = .needsRevision
            card.notes = parsedCommands.isEmpty
                ? "the coder returned no closed finch-file blocks"
                : "the coder returned repair commands but no finch-file blocks; include the complete task files as finch-file blocks"
            if card.attempts >= card.maxAttempts { card.status = .blocked }
            project.updateTask(card)
            try writeImplementationArtifact(card, files: [:], verify: nil,
                                            note: card.notes ?? "")
            await interaction.note(
                "implement: task \(id) needs revision: "
                    + firstLine(of: card.notes ?? "no files written"))
            return
        }
        if !parsedCommands.isEmpty, !repairsAllowed {
            await interaction.note(
                "repair: task \(id) proposed commands on the first attempt; "
                    + "they were ignored (commands are allowed on a retry)")
        } else if parsedCommands.count > repairCommands.count {
            await interaction.note(
                "repair: only the first \(repairCommands.count) command(s) on task \(id) were considered")
        }
        for command in repairCommands
        where HarnessCommandClassifier.isForbiddenRepair(command.command) {
            card.status = .blocked
            card.notes = "the coder proposed a forbidden repair command: \(command.command)"
            project.updateTask(card)
            try writeImplementationArtifact(card, files: [:], verify: nil,
                                            note: card.notes ?? "")
            await interaction.note("blocked: task \(id): \(card.notes ?? "")")
            return
        }

        let allowed: Set<String>
        do {
            allowed = try Set(card.files.map { try canonicalWorkspacePath($0) })
        } catch {
            card.status = .blocked
            card.notes = "the task card lists an invalid file path: \(error)"
            project.updateTask(card)
            throw HarnessRunnerError.setup(card.notes ?? "")
        }

        // Validate every edit before writing any: a coder that strays out of
        // scope must leave the workspace untouched, not half-edited.
        var pending: [(path: String, content: String)] = []
        for edit in edits {
            let path: String
            do {
                path = try canonicalWorkspacePath(edit.path)
            } catch {
                card.status = .blocked
                card.notes = "the coder proposed an invalid path \(edit.path): \(error)"
                project.updateTask(card)
                try writeImplementationArtifact(card, files: [:], verify: nil,
                                                note: card.notes ?? "")
                return
            }
            guard allowed.contains(path) else {
                card.status = .blocked
                card.notes = "the coder wrote '\(path)', which the task did not list"
                project.updateTask(card)
                try writeImplementationArtifact(card, files: [:], verify: nil,
                                                note: card.notes ?? "")
                await interaction.note("blocked: task \(id): \(card.notes ?? "")")
                return
            }
            pending.append((path, edit.content))
        }

        var written: [String: String] = [:]
        for edit in pending {
            try workspace.write(edit.path, contents: edit.content)
            written[edit.path] = edit.content
        }

        let missing = workspace.missingFiles(among: card.files)
        if !missing.isEmpty {
            card.status = card.attempts >= card.maxAttempts ? .blocked
                : .needsRevision
            card.notes = "the coder did not create or update the task's files: "
                + missing.joined(separator: ", ")
            project.updateTask(card)
            try writeImplementationArtifact(card, files: written, verify: nil,
                                            note: card.notes ?? "")
            await interaction.note(
                "implement: task \(id) is missing files: "
                    + missing.joined(separator: ", "))
            return
        }

        // Environment repairs run after the file edits and before verify, so
        // a coder can install a package that package.json now references.
        var repairs: [HarnessVerifyResult] = []
        for command in repairCommands {
            if HarnessCommandClassifier.isReadOnlyDiagnostic(command.command) {
                await interaction.note(
                    "repair: task \(id) proposed a read-only command; ignored: "
                        + firstLine(of: command.command))
                continue
            }
            let confirmed = await confirmCommand(command.command, taskID: id)
            guard confirmed else {
                card.status = card.attempts >= card.maxAttempts ? .blocked
                    : .needsRevision
                card.notes = "the repair command was declined: \(command.command)"
                project.updateTask(card)
                try writeImplementationArtifact(card, files: written, verify: nil,
                                                note: card.notes ?? "",
                                                repairs: repairs)
                await interaction.note("repair: declined on task \(id)")
                return
            }
            let result = try verifier.run(command.command)
            repairs.append(result)
            try recordCommand(result, taskID: id, kind: "repair")
            if !result.passed {
                card.status = card.attempts >= card.maxAttempts ? .blocked
                    : .needsRevision
                card.notes = commandFailureSummary(result, label: "repair command")
                project.updateTask(card)
                try writeImplementationArtifact(card, files: written, verify: nil,
                                                note: card.notes ?? "",
                                                repairs: repairs)
                await interaction.note(
                    "repair: task \(id) failed: \(firstLine(of: result.output))")
                return
            }
            await interaction.note(
                "repair: task \(id) ran \(firstLine(of: command.command)) (passed)")
        }

        var verifyResult: HarnessVerifyResult?
        var usedDependencyResult = false
        if let command = card.verifyCommand {
            let dependency = try await ensureNodeDependencies(taskID: id)
            if let dependency, !dependency.passed {
                verifyResult = dependency
                usedDependencyResult = true
                card.lastVerifyPassed = false
            } else {
                let confirmed = await confirmCommand(command, taskID: id)
                if confirmed {
                    verifyResult = try verifier.run(command)
                    card.lastVerifyPassed = verifyResult?.passed
                } else {
                    card.status = .blocked
                    card.notes = "the verify command was declined"
                }
            }
        } else {
            card.lastVerifyPassed = true
        }

        if let verifyResult {
            if !usedDependencyResult {
                try recordVerify(verifyResult, taskID: id)
            }
            if verifyResult.passed {
                card.status = .done
                card.notes = nil
            } else {
                let kind = HarnessFailureClassifier.classify(
                    verifyResult.output, exitCode: verifyResult.exitCode)
                card.notes = verifySummary(verifyResult)
                    + "\nfailure kind: \(kind.rawValue)"
                card.status = card.attempts >= card.maxAttempts ? .blocked : .needsRevision
            }
        } else if card.status != .blocked {
            card.status = .done
        }

        project.updateTask(card)
        try writeImplementationArtifact(card, files: written, verify: verifyResult,
                                        note: card.notes ?? "implemented",
                                        repairs: repairs)
        var note = "implement: task \(id) \(card.status.rawValue)"
        if let verifyResult {
            if verifyResult.passed {
                note += " (verify passed)"
            } else {
                note += " (verify failed: \(firstLine(of: verifyResult.output)))"
            }
        }
        if !repairs.isEmpty {
            note += " (repairs: \(repairs.count))"
        }
        await interaction.note(note)
    }

    private func applyReview(_ ids: [String], text: String) async throws {
        let review: HarnessReviewResponse
        do {
            review = try HarnessJSON.decode(HarnessReviewResponse.self, from: text)
            try review.validate(taskIDs: ids)
        } catch {
            throw HarnessRunnerError.invalidReview("\(error)")
        }
        for verdict in review.verdicts {
            guard var card = project.task(verdict.taskID) else { continue }
            switch verdict.verdict {
            case .approve:
                card.status = .approved
                card.notes = verdict.notes.isEmpty ? nil : verdict.notes
            case .revise:
                card.status = .needsRevision
                card.notes = verdict.notes
                if card.attempts >= card.maxAttempts { card.status = .blocked }
                await interaction.note(
                    "review: task \(verdict.taskID) needs revision: "
                        + firstLine(of: verdict.notes))
            }
            project.updateTask(card)
        }
        let path = try artifacts.write(kind: .review,
                                       name: "\(ids.joined(separator: "-")).md",
                                       contents: text)
        project.record(HarnessArtifactRecord(
            kind: .review, relativePath: path,
            summary: review.summary ?? "reviewed \(ids.joined(separator: ", "))"))
        await interaction.note("review: \(ids.joined(separator: ", "))")
    }

    private func writeImplementationArtifact(_ card: HarnessTaskCard,
                                             files: [String: String],
                                             verify: HarnessVerifyResult?,
                                             note: String,
                                             repairs: [HarnessVerifyResult] = []) throws {
        var body = "# Implementation \(card.id) (attempt \(card.attempts))\n\n"
        body += "status: \(card.status.rawValue)\n\n"
        body += note + "\n"
        for path in files.keys.sorted() {
            body += "\n## \(path)\n```\n\(files[path] ?? "")\n```\n"
        }
        for repair in repairs {
            body += "\n## Repair command\n\ncommand: \(repair.command)\n"
            body += "exit: \(repair.exitCode)\(repair.timedOut ? " (timed out)" : "")\n"
            body += "```\n\(repair.output)\n```\n"
        }
        if let verify {
            body += "\n## Verify\n\ncommand: \(verify.command)\n"
            body += "exit: \(verify.exitCode)\(verify.timedOut ? " (timed out)" : "")\n"
            body += "```\n\(verify.output)\n```\n"
        }
        let name = "\(card.id)-\(card.attempts).md"
        let path = try artifacts.write(kind: .implementation,
                                       name: name, contents: body)
        project.record(HarnessArtifactRecord(
            kind: .implementation, relativePath: path,
            summary: "task \(card.id) \(card.status.rawValue)"))
    }

    private func canonicalWorkspacePath(_ path: String) throws -> String {
        let url = try workspace.resolve(path)
        let root = workspace.root.path
        guard url.path.hasPrefix(root + "/") else {
            throw HarnessWorkspace.PathError.escapes(path)
        }
        return String(url.path.dropFirst(root.count + 1))
    }

    private func verifySummary(_ result: HarnessVerifyResult) -> String {
        commandFailureSummary(result, label: "verify")
    }

    private func commandFailureSummary(_ result: HarnessVerifyResult,
                                       label: String) -> String {
        let status = result.timedOut ? "timed out" : "exit \(result.exitCode)"
        return "\(label) failed (\(status)):\n\(result.output)"
    }

    private func firstLine(of text: String) -> String {
        let line = text.split(separator: "\n", omittingEmptySubsequences: true)
            .first.map(String.init) ?? ""
        return line.count <= 120 ? line : String(line.prefix(120)) + "…"
    }

    // MARK: - State and metrics

    private func save() throws {
        project.updatedAt = Date()
        try stateStore.save(project)
    }

    private func summary(completed: Bool,
                         steps: Int,
                         blockedReason: String? = nil) -> HarnessRunSummary {
        HarnessRunSummary(projectName: project.name,
                          stage: project.stage,
                          completed: completed,
                          steps: steps,
                          modelCalls: modelCalls,
                          blockedReason: blockedReason)
    }

    /// One file per model call under harness/runs: the exact prompt and the
    /// raw response. Artifacts show what the harness accepted; this shows
    /// what the model actually said when it does not parse.
    private func recordTranscript(step: HarnessStep,
                                  role: HarnessRole,
                                  profile: HarnessModelProfile,
                                  prompt: HarnessPrompt,
                                  response: HarnessModelResponse) throws {
        let runs = projectRoot.appendingPathComponent("harness/runs")
        try FileManager.default.createDirectory(at: runs,
                                                withIntermediateDirectories: true)
        let taskSuffix = stepTask(step).map { "-\($0.id)" } ?? ""
        let name = String(format: "%03d-%@-%@%@.md",
                          modelCalls, project.stage.rawValue,
                          role.rawValue, taskSuffix)
        var body = "# \(role.rawValue) at \(project.stage.rawValue) on \(profile.id)\n\n"
        if let task = stepTask(step) { body += "task: \(task.id)\n" }
        body += "estimated prompt tokens: ~\(prompt.estimatedTokens)\n"
        if let tokens = response.promptTokens { body += "provider prompt tokens: \(tokens)\n" }
        if let tokens = response.outputTokens { body += "provider output tokens: \(tokens)\n" }
        if let cached = response.cachedPromptTokens {
            body += "cached prompt tokens: \(cached)\n"
        }
        if let tokens = response.prefillTokens, let seconds = response.prefillSeconds {
            let rate = response.prefillTokensPerSecond
                .map { String(format: " (%.0f tok/s)", $0) } ?? ""
            body += String(format: "prefill: %d tokens in %.2f s", tokens, seconds)
                + rate + "\n"
        }
        if let seconds = response.decodeSeconds, let tokens = response.outputTokens {
            let rate = response.decodeTokensPerSecond
                .map { String(format: " (%.1f tok/s)", $0) } ?? ""
            body += String(format: "decode: %d tokens in %.2f s", tokens, seconds)
                + rate + "\n"
        }
        if let seconds = response.seconds {
            body += String(format: "seconds: %.2f\n", seconds)
        }
        body += "\n## Prompt\n\n\(prompt.text)\n\n## Response\n\n\(response.text)\n"
        try Data(body.utf8).write(to: runs.appendingPathComponent(name),
                                   options: .atomic)
    }

    /// One line per model call or verify run. Optional fields keep the file
    /// readable and let older lines decode: model calls carry tokens, pp/tg
    /// timings and wall time; verify rows carry the command, exit and time.
    private struct Metric: Codable {
        var kind: String
        var timestamp: Date
        var stage: String
        var role: String? = nil
        var profile: String? = nil
        var taskID: String? = nil
        var promptCharacters: Int? = nil
        var responseCharacters: Int? = nil
        var promptTokens: Int? = nil
        var cachedPromptTokens: Int? = nil
        var outputTokens: Int? = nil
        var seconds: Double? = nil
        var prefillTokens: Int? = nil
        var prefillSeconds: Double? = nil
        var prefillTokensPerSecond: Double? = nil
        var decodeSeconds: Double? = nil
        var decodeTokensPerSecond: Double? = nil
        var command: String? = nil
        var exitCode: Int? = nil
        var passed: Bool? = nil
        var timedOut: Bool? = nil
    }

    private func recordVerify(_ result: HarnessVerifyResult,
                              taskID: String?) throws {
        try record(Metric(
            kind: "verify",
            timestamp: Date(),
            stage: project.stage.rawValue,
            taskID: taskID,
            seconds: result.seconds,
            command: result.command,
            exitCode: Int(result.exitCode),
            passed: result.passed,
            timedOut: result.timedOut))
    }

    private func recordCommand(_ result: HarnessVerifyResult,
                               taskID: String?,
                               kind: String) throws {
        try record(Metric(
            kind: kind,
            timestamp: Date(),
            stage: project.stage.rawValue,
            taskID: taskID,
            seconds: result.seconds,
            command: result.command,
            exitCode: Int(result.exitCode),
            passed: result.passed,
            timedOut: result.timedOut))
    }

    private func record(_ metric: Metric) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        var data = try encoder.encode(metric)
        data.append(0x0A)
        if !FileManager.default.fileExists(atPath: metricsURL.path) {
            try data.write(to: metricsURL, options: .atomic)
            return
        }
        let handle = try FileHandle(forWritingTo: metricsURL)
        defer { try? handle.close() }
        try handle.seekToEnd()
        try handle.write(contentsOf: data)
    }
}
