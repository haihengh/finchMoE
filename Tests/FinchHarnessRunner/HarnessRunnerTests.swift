import Testing
import Foundation
@testable import FinchCodeHarness
@testable import FinchHarnessRunner

/// A scripted model: returns one canned response per role and stage, with
/// per-task variants for the failure and revision paths. It records every
/// request so tests can assert the loop's shape.
final class ScriptedModelClient: HarnessModelClient, @unchecked Sendable {
    enum Behavior {
        case happy
        /// The coder writes a file the task card does not list.
        case unlistedFile
        /// The first review of task 0001 asks for a revision.
        case reviseFirst
        /// Task 0001 fails verify once, then the coder repairs the
        /// environment with a finch-run command on the retry.
        case environmentRepair
        /// The first coder reply writes an unlisted file; the retry stays
        /// in scope. Used to prove blocked-task recovery resumes the work.
        case unlistedThenHappy
        /// The coder replies with only a finch-run command, never files.
        case commandsOnly
        /// The coder writes only one of the task's two files.
        case partialFiles
    }

    let behavior: Behavior
    private let lock = NSLock()
    private var storedCalls: [HarnessModelRequest] = []
    private var reviewCounts: [String: Int] = [:]
    private var coderCounts: [String: Int] = [:]

    var calls: [HarnessModelRequest] {
        lock.lock()
        defer { lock.unlock() }
        return storedCalls
    }

    init(behavior: Behavior = .happy) {
        self.behavior = behavior
    }

    private func record(_ request: HarnessModelRequest) {
        lock.lock()
        defer { lock.unlock() }
        storedCalls.append(request)
    }

    /// The review count before this call, bumped atomically.
    private func countAndBumpReview(_ id: String) -> Int {
        lock.lock()
        defer { lock.unlock() }
        let prior = reviewCounts[id, default: 0]
        reviewCounts[id] = prior + 1
        return prior
    }

    /// The coder call count before this call, bumped atomically.
    private func countAndBumpCoder(_ id: String) -> Int {
        lock.lock()
        defer { lock.unlock() }
        let prior = coderCounts[id, default: 0]
        coderCounts[id] = prior + 1
        return prior
    }

    func complete(_ request: HarnessModelRequest) async throws -> HarnessModelResponse {
        record(request)

        switch (request.role, request.stage) {
        case (.drafter, .envision):
            return .init(text: "# Vision\n\nTwo small files in a demo repo.")
        case (.drafter, .concept):
            return .init(text: "# Concept\n\nOne option: write the files directly.")
        case (.planner, .plan):
            let text: String
            switch behavior {
            case .environmentRepair:
                text = request.prompt.contains("new or expanded requirements")
                    ? Self.revisionPlanJSON : Self.repairPlanJSON
            case .commandsOnly:
                text = Self.commandsOnlyPlanJSON
            case .partialFiles:
                text = Self.partialPlanJSON
            default:
                text = request.prompt.contains("new or expanded requirements")
                    ? Self.revisionPlanJSON : Self.planJSON
            }
            return .init(text: text,
                         promptTokens: 1_200,
                         outputTokens: 400,
                         seconds: 12.5,
                         cachedPromptTokens: 900,
                         prefillTokens: 300,
                         prefillSeconds: 0.5,
                         prefillTokensPerSecond: 600,
                         decodeSeconds: 10.0,
                         decodeTokensPerSecond: 40)
        case (.coder, .implementation):
            return .init(text: try coderOutput(taskID: request.taskID))
        case (.reviewer, .review):
            return .init(text: try reviewOutput(prompt: request.prompt))
        case (.drafter, .release):
            return .init(text: "# Release\n\nReady for use.")
        default:
            throw HarnessModelClientError.invalidResponse(
                "unexpected \(request.role.rawValue) call at stage \(request.stage.rawValue)")
        }
    }

    private func coderOutput(taskID: String?) throws -> String {
        switch taskID {
        case "0001":
            if behavior == .unlistedFile {
                return """
                ```finch-file other.txt
                not allowed
                ```
                """
            }
            if behavior == .environmentRepair {
                let attempt = countAndBumpCoder("0001")
                if attempt == 0 {
                    return """
                    ```finch-file greeting.txt
                    hello
                    ```
                    """
                }
                return """
                ```finch-file greeting.txt
                hello
                ```
                ```finch-run
                echo repaired > repair.marker
                ```
                """
            }
            if behavior == .unlistedThenHappy {
                let attempt = countAndBumpCoder("0001")
                if attempt == 0 {
                    return """
                    ```finch-file other.txt
                    not allowed
                    ```
                    """
                }
            }
            if behavior == .commandsOnly {
                return """
                ```finch-run
                echo ran > marker.txt
                ```
                """
            }
            if behavior == .partialFiles {
                return """
                ```finch-file greeting.txt
                hello
                ```
                """
            }
            return """
            ```finch-file greeting.txt
            hello
            ```
            """
        case "0002":
            return """
            ```finch-file README.md
            # Demo
            ```
            """
        case "0003":
            return """
            ```finch-file footer.txt
            footer
            ```
            """
        default:
            throw HarnessModelClientError.invalidResponse(
                "coder called for unknown task \(taskID ?? "nil")")
        }
    }

    private func reviewOutput(prompt: String) throws -> String {
        let ids = Self.awaitingReviewIDs(in: prompt)
        guard !ids.isEmpty else {
            throw HarnessModelClientError.invalidResponse(
                "review prompt named no tasks")
        }
        var verdicts: [String] = []
        for id in ids {
            var verdict = "approve"
            if behavior == .reviseFirst, id == "0001" {
                if countAndBumpReview(id) == 0 { verdict = "revise" }
            }
            verdicts.append(
                #"{"taskID":"\#(id)","verdict":"\#(verdict)","notes":"\#(verdict == "approve" ? "looks right" : "please tighten the greeting")"}"#)
        }
        return #"{"verdicts":[\#(verdicts.joined(separator: ","))],"summary":"reviewed"}"#
    }

    static func awaitingReviewIDs(in prompt: String) -> [String] {
        guard let range = prompt.range(of: "awaiting review: ") else { return [] }
        let rest = prompt[range.upperBound...].prefix { !$0.isNewline }
        return rest.split(whereSeparator: { $0 == "," || $0 == " " })
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines.union(CharacterSet(charactersIn: "."))) }
            .filter { !$0.isEmpty }
    }

    static let planJSON = """
    {
      "plan": "Create two small files.",
      "tasks": [
        {"id": "0001", "title": "Greeting", "goal": "Create greeting.txt",
         "files": ["greeting.txt"],
         "acceptance": ["greeting.txt contains hello"],
         "verifyCommand": "test -s greeting.txt",
         "contextBudgetTokens": 1024, "maxAttempts": 2, "dependsOn": []},
        {"id": "0002", "title": "Readme", "goal": "Create README.md",
         "files": ["README.md"],
         "acceptance": ["README.md exists"],
         "verifyCommand": "test -s README.md",
         "contextBudgetTokens": 1024, "maxAttempts": 2, "dependsOn": ["0001"]}
      ]
    }
    """

    static let commandsOnlyPlanJSON = """
    {
      "plan": "Create one file; the coder should never pass with commands only.",
      "tasks": [
        {"id": "0001", "title": "Greeting", "goal": "Create greeting.txt",
         "files": ["greeting.txt"],
         "acceptance": ["greeting.txt contains hello"],
         "verifyCommand": "true",
         "contextBudgetTokens": 1024, "maxAttempts": 2, "dependsOn": []}
      ]
    }
    """

    static let partialPlanJSON = """
    {
      "plan": "Create two files; the coder writes only one.",
      "tasks": [
        {"id": "0001", "title": "Greeting", "goal": "Create greeting.txt and note.txt",
         "files": ["greeting.txt", "note.txt"],
         "acceptance": ["both files exist"],
         "verifyCommand": "true",
         "contextBudgetTokens": 1024, "maxAttempts": 2, "dependsOn": []}
      ]
    }
    """

    static let repairPlanJSON = """
    {
      "plan": "Create two small files; the first verify needs a repair.",
      "tasks": [
        {"id": "0001", "title": "Greeting", "goal": "Create greeting.txt",
         "files": ["greeting.txt"],
         "acceptance": ["greeting.txt contains hello", "repair.marker exists"],
         "verifyCommand": "test -s greeting.txt && test -s repair.marker",
         "contextBudgetTokens": 1024, "maxAttempts": 2, "dependsOn": []},
        {"id": "0002", "title": "Readme", "goal": "Create README.md",
         "files": ["README.md"],
         "acceptance": ["README.md exists"],
         "verifyCommand": "test -s README.md",
         "contextBudgetTokens": 1024, "maxAttempts": 2, "dependsOn": ["0001"]}
      ]
    }
    """

    static let revisionPlanJSON = """
    {
      "plan": "Add a footer to the demo.",
      "tasks": [
        {"id": "0003", "title": "Footer", "goal": "Create footer.txt",
         "files": ["footer.txt"],
         "acceptance": ["footer.txt exists"],
         "verifyCommand": "test -s footer.txt",
         "contextBudgetTokens": 1024, "maxAttempts": 2, "dependsOn": ["0002"]}
      ]
    }
    """
}

/// Answers every verify prompt with the same decision and counts the prompts,
/// so a test can prove an auto-approval choice sticks for the rest of a run.
final class CountingApprovalInteraction: HarnessInteraction, @unchecked Sendable {
    let decision: HarnessCommandDecision
    private let lock = NSLock()
    private var prompts = 0

    init(decision: HarnessCommandDecision) {
        self.decision = decision
    }

    var commandPromptCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return prompts
    }

    func approveGate(_ gate: HarnessGate, artifact: String) async -> Bool {
        true
    }

    func confirmVerifyCommand(_ command: String,
                              taskID: String?) async -> HarnessCommandDecision {
        recordPrompt()
        return decision
    }

    private func recordPrompt() {
        lock.lock()
        defer { lock.unlock() }
        prompts += 1
    }

    func note(_ message: String) async {}
}

/// Counts blocked-task prompts and answers with a fixed decision, so a test
/// can prove the runner asks the human after its automatic recovery rounds.
final class BlockedPromptInteraction: HarnessInteraction, @unchecked Sendable {
    let decision: HarnessBlockedDecision
    private let lock = NSLock()
    private var prompts = 0

    init(decision: HarnessBlockedDecision) {
        self.decision = decision
    }

    var blockedPromptCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return prompts
    }

    func approveGate(_ gate: HarnessGate, artifact: String) async -> Bool {
        true
    }

    func confirmVerifyCommand(_ command: String,
                              taskID: String?) async -> HarnessCommandDecision {
        .runAndApproveAll
    }

    private func bumpPromptCount() {
        lock.lock()
        prompts += 1
        lock.unlock()
    }

    func resolveBlockedTasks(reason: String,
                             tasks: [HarnessTaskCard]) async -> HarnessBlockedDecision {
        bumpPromptCount()
        return decision
    }

    func note(_ message: String) async {}
}

@Suite struct HarnessRunnerTests {
    private struct Fixture {
        let root: URL
        let config: HarnessRunConfig
    }

    private func makeProject() throws -> Fixture {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("HarnessRunnerTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(at: root,
                                                withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("harness/artifacts"),
            withIntermediateDirectories: true)
        try "# Brief\n\nBuild two tiny files.\n".write(
            to: root.appendingPathComponent("harness/brief.md"),
            atomically: true, encoding: .utf8)
        try "No extra conventions.\n".write(
            to: root.appendingPathComponent("harness/conventions.md"),
            atomically: true, encoding: .utf8)
        let registry = HarnessModelRegistry.twoTier(
            large: .local(id: "large",
                          directory: URL(fileURLWithPath: "/models/large")),
            small: .local(id: "small",
                          directory: URL(fileURLWithPath: "/models/small")))
        let config = HarnessRunConfig(
            projectName: "Demo",
            projectVerifyCommand: "test -s greeting.txt && test -s README.md",
            models: registry,
            gateMode: .auto,
            verifyMode: .auto,
            maxSteps: 100,
            serverBinary: "/bin/true")
        try config.save(projectRoot: root)
        return Fixture(root: root, config: config)
    }

    private func state(_ root: URL) throws -> HarnessProject {
        try HarnessProjectStore(root: root.appendingPathComponent("harness")).load()
    }

    @Test func aSmallProjectRunsToCompletion() async throws {
        let fixture = try makeProject()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let client = ScriptedModelClient(behavior: .happy)
        let runner = HarnessRunner(projectRoot: fixture.root,
                                   config: fixture.config,
                                   client: client,
                                   interaction: AutoInteraction())

        let summary = try await runner.run()
        #expect(summary.completed)
        #expect(summary.stage == .done)
        #expect(summary.modelCalls == 8)
        #expect(summary.blockedReason == nil)

        let project = try state(fixture.root)
        #expect(project.stage == .done)
        #expect(project.tasks.map(\.status) == [.approved, .approved])
        #expect(project.approvedGates == Set(HarnessGate.allCases))
        #expect(project.verificationPassed)

        let workspace = HarnessWorkspace(root: fixture.root)
        #expect(try workspace.read("greeting.txt") == "hello\n")
        #expect(try workspace.read("README.md") == "# Demo\n")

        let artifacts = HarnessArtifactStore(
            root: fixture.root.appendingPathComponent("harness/artifacts"))
        let paths = Set(artifacts.list())
        for expected in ["vision/vision.md", "concept/concept.md",
                         "plan/plan.md", "tasks/0001.md", "tasks/0002.md",
                         "implementation/0001-1.md", "implementation/0002-1.md",
                         "review/0001.md", "review/0002.md",
                         "verification/verification.md", "release/release.md"] {
            #expect(paths.contains(expected), "missing artifact \(expected)")
        }

        let metrics = try String(contentsOf: fixture.root
            .appendingPathComponent("harness/metrics.jsonl"), encoding: .utf8)
        let lines = metrics.split(separator: "\n").filter { !$0.isEmpty }
        struct MetricLine: Decodable {
            var kind: String
            var role: String?
            var promptTokens: Int?
            var cachedPromptTokens: Int?
            var outputTokens: Int?
            var prefillTokens: Int?
            var prefillSeconds: Double?
            var prefillTokensPerSecond: Double?
            var decodeTokensPerSecond: Double?
        }
        let records = try lines.map {
            try JSONDecoder().decode(MetricLine.self, from: Data($0.utf8))
        }
        #expect(records.filter { $0.kind == "model" }.count == 8)
        #expect(records.filter { $0.kind == "verify" }.count == 3)

        // The runner persists the client's pp/tg timings for analytics.
        let planner = try #require(records.first { $0.role == "planner" })
        #expect(planner.promptTokens == 1_200)
        #expect(planner.cachedPromptTokens == 900)
        #expect(planner.outputTokens == 400)
        #expect(planner.prefillTokens == 300)
        #expect(planner.prefillSeconds == 0.5)
        #expect(planner.prefillTokensPerSecond == 600)
        #expect(planner.decodeTokensPerSecond == 40)

        // Dependencies delegated review of 0001 before 0002 could start.
        let reviewCalls = client.calls.filter { $0.role == .reviewer }
        #expect(reviewCalls.count == 2)
    }

    @Test func anEnvironmentRepairRunsBeforeVerify() async throws {
        let fixture = try makeProject()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let client = ScriptedModelClient(behavior: .environmentRepair)
        let runner = HarnessRunner(projectRoot: fixture.root,
                                   config: fixture.config,
                                   client: client,
                                   interaction: AutoInteraction())

        let summary = try await runner.run()
        #expect(summary.completed)
        #expect(summary.stage == .done)

        let project = try state(fixture.root)
        let first = try #require(project.task("0001"))
        #expect(first.status == .approved)

        // The command runs in the workspace, between the file edits and the
        // verify that needs its side effect.
        let workspace = HarnessWorkspace(root: fixture.root)
        #expect(workspace.exists("repair.marker"))

        let artifact = try String(
            contentsOf: fixture.root.appendingPathComponent(
                "harness/artifacts/implementation/0001-2.md"),
            encoding: .utf8)
        #expect(artifact.contains("## Repair command"))
        #expect(artifact.contains("echo repaired > repair.marker"))
        #expect(artifact.contains("status: done"))

        let metrics = try String(
            contentsOf: fixture.root.appendingPathComponent("harness/metrics.jsonl"),
            encoding: .utf8)
        #expect(metrics.contains("\"kind\":\"repair\""))
    }

    @Test func coderGetsSupportingProjectContextForNewFiles() async throws {
        let fixture = try makeProject()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        try FileManager.default.createDirectory(
            at: fixture.root.appendingPathComponent("components"),
            withIntermediateDirectories: true)
        try "export const GlassCard = 1\n".write(
            to: fixture.root.appendingPathComponent("components/GlassCard.tsx"),
            atomically: true, encoding: .utf8)
        try "{}\n".write(
            to: fixture.root.appendingPathComponent("tsconfig.json"),
            atomically: true, encoding: .utf8)

        let client = ScriptedModelClient(behavior: .happy)
        let runner = HarnessRunner(projectRoot: fixture.root,
                                   config: fixture.config,
                                   client: client,
                                   interaction: AutoInteraction())
        let summary = try await runner.run()
        #expect(summary.completed)
        let firstCoder = try #require(client.calls.first {
            $0.role == .coder && $0.taskID == "0001"
        })
        #expect(firstCoder.prompt.contains("components/GlassCard.tsx"))
        #expect(firstCoder.prompt.contains("tsconfig.json"))
        #expect(firstCoder.prompt.contains("supporting project context"))
    }

    @Test func anUnlistedFileBlocksTheRun() async throws {
        let fixture = try makeProject()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let client = ScriptedModelClient(behavior: .unlistedFile)
        let runner = HarnessRunner(projectRoot: fixture.root,
                                   config: fixture.config,
                                   client: client,
                                   interaction: AutoInteraction())

        let summary = try await runner.run()
        #expect(!summary.completed)
        #expect(summary.stage == .implementation)
        #expect(summary.blockedReason?.contains("0001") == true)

        let project = try state(fixture.root)
        let first = try #require(project.task("0001"))
        #expect(first.status == .blocked)
        #expect(first.notes?.contains("did not list") == true)

        // Validation happens before any write: the stray file never lands.
        let workspace = HarnessWorkspace(root: fixture.root)
        #expect(!workspace.exists("other.txt"))
        #expect(!workspace.exists("greeting.txt"))
    }

    @Test func aLaterRunRetriesBlockedTasks() async throws {
        let fixture = try makeProject()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let blocked = ScriptedModelClient(behavior: .unlistedFile)
        let firstRun = HarnessRunner(projectRoot: fixture.root,
                                     config: fixture.config,
                                     client: blocked,
                                     interaction: AutoInteraction())
        let firstSummary = try await firstRun.run()
        #expect(!firstSummary.completed)
        let afterFirst = try state(fixture.root)
        #expect(afterFirst.task("0001")?.status == .blocked)

        // Starting again retries the blocked task without a separate
        // Requeue click, now with a coder that stays in scope.
        let fixed = ScriptedModelClient(behavior: .happy)
        let secondRun = HarnessRunner(projectRoot: fixture.root,
                                      config: fixture.config,
                                      client: fixed,
                                      interaction: AutoInteraction())
        let secondSummary = try await secondRun.run()
        #expect(secondSummary.completed)
        #expect(secondSummary.stage == .done)
        let afterSecond = try state(fixture.root)
        #expect(afterSecond.task("0001")?.status == .approved)
        #expect(afterSecond.task("0001")?.attempts == 1)
    }

    @Test func aBlockedTaskIsRetriedAutomatically() async throws {
        let fixture = try makeProject()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let client = ScriptedModelClient(behavior: .unlistedThenHappy)
        let runner = HarnessRunner(projectRoot: fixture.root,
                                   config: fixture.config,
                                   client: client,
                                   interaction: AutoInteraction())

        let summary = try await runner.run()
        #expect(summary.completed)
        #expect(summary.stage == .done)

        let project = try state(fixture.root)
        #expect(project.task("0001")?.status == .approved)
        let coderCalls = client.calls.filter {
            $0.role == .coder && $0.taskID == "0001"
        }
        #expect(coderCalls.count == 2)
        #expect(coderCalls[1].prompt.contains("did not list"))
        #expect(coderCalls[1].prompt.contains("Recovery attempt"))
    }

    @Test func commandsOnlyResponseCannotCompleteATask() async throws {
        let fixture = try makeProject()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let client = ScriptedModelClient(behavior: .commandsOnly)
        let interaction = BlockedPromptInteraction(decision: .stop)
        let runner = HarnessRunner(projectRoot: fixture.root,
                                   config: fixture.config,
                                   client: client,
                                   interaction: interaction)

        let summary = try await runner.run()
        #expect(!summary.completed)
        #expect(summary.stage == .implementation)
        // The command was never run and the task never reached review.
        let workspace = HarnessWorkspace(root: fixture.root)
        #expect(!workspace.exists("marker.txt"))
        #expect(client.calls.filter { $0.role == .reviewer }.isEmpty)
        let project = try state(fixture.root)
        #expect(project.task("0001")?.status == .blocked)
        #expect(project.task("0001")?.notes?.contains("no finch-file blocks") == true)
        // Two automatic recovery rounds, then one human prompt.
        #expect(interaction.blockedPromptCount == 1)
    }

    @Test func missingTaskFilesAreRejected() async throws {
        let fixture = try makeProject()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let client = ScriptedModelClient(behavior: .partialFiles)
        let runner = HarnessRunner(projectRoot: fixture.root,
                                   config: fixture.config,
                                   client: client,
                                   interaction: AutoInteraction())

        let summary = try await runner.run()
        #expect(!summary.completed)
        #expect(summary.stage == .implementation)
        let project = try state(fixture.root)
        #expect(project.task("0001")?.status == .blocked)
        #expect(project.task("0001")?.notes?.contains("did not create or update") == true)
        #expect(project.task("0001")?.notes?.contains("note.txt") == true)
        #expect(client.calls.filter { $0.role == .reviewer }.isEmpty)
    }

    @Test func aReviewRevisionSendsTheTaskBack() async throws {
        let fixture = try makeProject()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let client = ScriptedModelClient(behavior: .reviseFirst)
        let runner = HarnessRunner(projectRoot: fixture.root,
                                   config: fixture.config,
                                   client: client,
                                   interaction: AutoInteraction())

        let summary = try await runner.run()
        #expect(summary.completed)
        #expect(summary.stage == .done)

        let project = try state(fixture.root)
        let first = try #require(project.task("0001"))
        #expect(first.attempts == 2)
        #expect(first.status == .approved)
        let reviewCalls = client.calls.filter { $0.role == .reviewer }
        #expect(reviewCalls.count == 3, "0001 revised then approved, 0002 approved")
        // The coder must see why the reviewer sent the task back.
        let coderCalls = client.calls.filter {
            $0.role == .coder && $0.taskID == "0001"
        }
        #expect(coderCalls.count == 2)
        #expect(coderCalls[1].prompt.contains("please tighten the greeting"))
    }

    @Test func roleTokenLimitsOverrideTheDefaults() async throws {
        let fixture = try makeProject()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        var config = fixture.config
        config.roleLimits = [
            "planner": HarnessRoleTokenLimits(inputTokens: 2_048,
                                              outputTokens: 3_500),
            "coder": HarnessRoleTokenLimits(inputTokens: 1_536,
                                            outputTokens: 2_500),
        ]
        let client = ScriptedModelClient(behavior: .happy)
        let runner = HarnessRunner(projectRoot: fixture.root,
                                   config: config,
                                   client: client,
                                   interaction: AutoInteraction())

        let summary = try await runner.run()
        #expect(summary.completed)

        let planner = try #require(client.calls.first { $0.role == .planner })
        #expect(planner.maxOutputTokens == 3_500)
        let coders = client.calls.filter { $0.role == .coder }
        #expect(!coders.isEmpty)
        #expect(coders.allSatisfy { $0.maxOutputTokens == 2_500 })
        // Roles without an override keep the assigned profile's default.
        let drafter = try #require(client.calls.first { $0.role == .drafter })
        #expect(drafter.maxOutputTokens == 1_024)
    }

    @Test func inProjectApprovalStopsAsking() async throws {
        let fixture = try makeProject()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        var config = fixture.config
        config.verifyMode = .ask
        let interaction = CountingApprovalInteraction(
            decision: .runAndApproveInWorkspace)
        let runner = HarnessRunner(projectRoot: fixture.root,
                                   config: config,
                                   client: ScriptedModelClient(behavior: .happy),
                                   interaction: interaction)

        let summary = try await runner.run()
        #expect(summary.completed)
        // Two task verifies and the project check are all in-project: the
        // first answer should cover the rest of the run.
        #expect(interaction.commandPromptCount == 1)
    }

    @Test func runOnceKeepsAskingForEveryCommand() async throws {
        let fixture = try makeProject()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        var config = fixture.config
        config.verifyMode = .ask
        let interaction = CountingApprovalInteraction(decision: .runOnce)
        let runner = HarnessRunner(projectRoot: fixture.root,
                                   config: config,
                                   client: ScriptedModelClient(behavior: .happy),
                                   interaction: interaction)

        let summary = try await runner.run()
        #expect(summary.completed)
        #expect(interaction.commandPromptCount == 3)
    }

    @Test func aRevisionExtendsThePlanAndCompletes() async throws {
        let fixture = try makeProject()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let first = HarnessRunner(projectRoot: fixture.root,
                                  config: fixture.config,
                                  client: ScriptedModelClient(behavior: .happy),
                                  interaction: AutoInteraction())
        let firstSummary = try await first.run()
        #expect(firstSummary.completed)

        // Stand in for the app's "Save & Rework": the brief gained a feature,
        // and the project returns to planning.
        let store = HarnessProjectStore(
            root: fixture.root.appendingPathComponent("harness"))
        var project = try store.load()
        project.stage = .plan
        project.revisionRequested = true
        project.approvedGates.remove(.plan)
        project.verificationPassed = false
        project.artifacts.removeAll { $0.kind == .release }
        try store.save(project)

        let client = ScriptedModelClient(behavior: .happy)
        let runner = HarnessRunner(projectRoot: fixture.root,
                                   config: fixture.config,
                                   client: client,
                                   interaction: AutoInteraction())
        let summary = try await runner.run()
        #expect(summary.completed)

        let updated = try store.load()
        #expect(updated.revisionRequested == nil)
        #expect(updated.tasks.map(\.id) == ["0001", "0002", "0003"])
        #expect(updated.tasks.allSatisfy { $0.status == .approved })
        // The planner was asked to extend the plan, not to replace it.
        let revisionPrompt = try #require(client.calls.first {
            $0.role == .planner
                && $0.prompt.contains("new or expanded requirements")
        })
        #expect(revisionPrompt.prompt.contains("0002"))
        let workspace = HarnessWorkspace(root: fixture.root)
        #expect(try workspace.read("footer.txt") == "footer\n")
    }
}
