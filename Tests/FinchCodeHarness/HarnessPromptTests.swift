import Testing
import Foundation
@testable import FinchCodeHarness

@Suite struct HarnessPromptTests {
    private let builder = HarnessPromptBuilder()
    private let budget = HarnessPromptBudget(maxPromptTokens: 2_560)

    private func prompt(task: HarnessTaskCard,
                        excerpts: [HarnessExcerpt] = [],
                        profile: HarnessRoleProfile = HarnessRoleProfiles.profile(for: .coder))
        throws -> HarnessPrompt {
        try builder.build(
            profile: profile,
            projectBrief: "Build a small task tracker.",
            conventions: "Swift 6, no new dependencies.",
            stageContext: "Implementation, task \(task.id).",
            task: task,
            excerpts: excerpts,
            instruction: "Implement this task.",
            budget: budget)
    }

    @Test func theStablePrefixIsIdenticalAcrossTasks() throws {
        let first = try prompt(task: HarnessFixtures.task("0001"))
        let second = try prompt(task: HarnessFixtures.task("0002"))
        #expect(first.stablePrefix == second.stablePrefix)
        #expect(first.volatile != second.volatile)
        #expect(first.volatile.contains("id: 0001"))
        #expect(second.volatile.contains("id: 0002"))
        #expect(first.stablePrefix.contains("finch-file"),
                "the coder contract must name the edit format")
        #expect(!first.stablePrefix.contains("0001"),
                "the prefix must not mention the task, or reuse breaks")
    }

    @Test func excerptsAppearInTheVolatilePart() throws {
        let prompt = try prompt(
            task: HarnessFixtures.task("0001"),
            excerpts: [HarnessExcerpt(path: "Sources/App/File0001.swift",
                                      content: "struct A {}\n")])
        #expect(prompt.text.contains("### Sources/App/File0001.swift"))
        #expect(!prompt.stablePrefix.contains("struct A"))
    }

    @Test func theTotalBudgetIsEnforced() {
        // Each excerpt is under the per-file limit; together they are not.
        let chunk = String(repeating: "x", count: 800 * 4)
        let excerpts = (1...4).map {
            HarnessExcerpt(path: "file\($0).swift", content: chunk)
        }
        #expect(throws: HarnessPromptError.self) {
            _ = try prompt(task: HarnessFixtures.task("0001"), excerpts: excerpts)
        }
    }

    @Test func oneExcerptCannotCrowdOutTheRest() {
        // Less than the total budget but more than the per-file limit.
        let perFile = max(128, budget.maxPromptTokens * 3 / 5)
        let content = String(repeating: "y", count: (perFile + 8) * 4)
        #expect(throws: HarnessPromptError.self) {
            _ = try prompt(task: HarnessFixtures.task("0001"),
                           excerpts: [HarnessExcerpt(path: "a.swift", content: content)])
        }
    }

    @Test func aTaskCannotAskForMoreThanTheBudget() {
        var card = HarnessFixtures.task("0001")
        card.contextBudgetTokens = 4_096
        #expect(throws: HarnessPromptError.taskBudgetExceedsLimit(
            taskID: "0001", taskTokens: 4_096, limit: 2_560)) {
            _ = try prompt(task: card)
        }
    }

    @Test func aPromptWithoutATaskIsAllowed() throws {
        let prompt = try builder.build(
            profile: HarnessRoleProfiles.profile(for: .drafter),
            projectBrief: "Brief",
            conventions: "None",
            stageContext: "Concept",
            task: nil,
            excerpts: [],
            instruction: "Draft the concept.",
            budget: HarnessPromptBudget(maxPromptTokens: 3_072))
        #expect(!prompt.volatile.contains("## Task card"))
        #expect(prompt.estimatedTokens > 0)
    }
}
