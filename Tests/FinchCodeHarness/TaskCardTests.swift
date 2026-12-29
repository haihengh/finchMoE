import Testing
import Foundation
@testable import FinchCodeHarness

@Suite struct TaskCardTests {
    @Test func aWellFormedCardPasses() throws {
        let card = HarnessFixtures.task("0001")
        try HarnessTaskCardValidator.validate([card])
    }

    @Test func idsAreFourDigits() {
        #expect(throws: HarnessTaskCardError.badID("1")) {
            try HarnessTaskCardValidator.validate(HarnessFixtures.task("1"))
        }
        #expect(throws: HarnessTaskCardError.badID("00001")) {
            try HarnessTaskCardValidator.validate(HarnessFixtures.task("00001"))
        }
        #expect(throws: HarnessTaskCardError.badID("00a1")) {
            try HarnessTaskCardValidator.validate(HarnessFixtures.task("00a1"))
        }
    }

    @Test func acceptanceCannotBeEmpty() {
        var card = HarnessFixtures.task("0001")
        card.acceptance = []
        #expect(throws: HarnessTaskCardError.emptyAcceptance(id: "0001")) {
            try HarnessTaskCardValidator.validate(card)
        }
        card.acceptance = ["  "]
        #expect(throws: HarnessTaskCardError.emptyAcceptance(id: "0001")) {
            try HarnessTaskCardValidator.validate(card)
        }
    }

    @Test func budgetsStayInsideTheSmallContextWindow() {
        var card = HarnessFixtures.task("0001")
        card.contextBudgetTokens = 128
        #expect(throws: HarnessTaskCardError.budgetOutOfRange(id: "0001", tokens: 128)) {
            try HarnessTaskCardValidator.validate(card)
        }
        card.contextBudgetTokens = 16_384
        #expect(throws: HarnessTaskCardError.budgetOutOfRange(id: "0001", tokens: 16_384)) {
            try HarnessTaskCardValidator.validate(card)
        }
    }

    @Test func filesMustStayInTheWorkspace() {
        var card = HarnessFixtures.task("0001")
        card.files = ["/etc/passwd"]
        #expect(throws: HarnessTaskCardError.absolutePath(id: "0001", path: "/etc/passwd")) {
            try HarnessTaskCardValidator.validate(card)
        }
        card.files = ["../outside.swift"]
        #expect(throws: HarnessTaskCardError.escapingPath(id: "0001", path: "../outside.swift")) {
            try HarnessTaskCardValidator.validate(card)
        }
    }

    @Test func dependenciesMustExistAndBeUnique() {
        let first = HarnessFixtures.task("0001")
        let second = HarnessFixtures.task("0002", dependsOn: ["0003"])
        #expect(throws: HarnessTaskCardError.unknownDependency(id: "0002", dependency: "0003")) {
            try HarnessTaskCardValidator.validate([first, second])
        }

        var duplicate = HarnessFixtures.task("0002", dependsOn: ["0001", "0001"])
        #expect(throws: HarnessTaskCardError.duplicateDependency(
            id: "0002", dependency: "0001")) {
            try HarnessTaskCardValidator.validate([first, duplicate])
        }

        duplicate.dependsOn = ["0002"]
        #expect(throws: HarnessTaskCardError.selfDependency(id: "0002")) {
            try HarnessTaskCardValidator.validate([first, duplicate])
        }
    }

    @Test func idsAreUniqueAcrossThePlan() {
        let a = HarnessFixtures.task("0001")
        let b = HarnessFixtures.task("0001")
        #expect(throws: HarnessTaskCardError.duplicateID("0001")) {
            try HarnessTaskCardValidator.validate([a, b])
        }
    }

    @Test func readinessWaitsForApprovedDependencies() {
        var project = HarnessFixtures.project(tasks: [
            HarnessFixtures.task("0001"),
            HarnessFixtures.task("0002", dependsOn: ["0001"]),
        ])
        project.refreshReadiness()
        #expect(project.task("0001")?.status == .ready)
        #expect(project.task("0002")?.status == .pending)
        #expect(project.nextRunnableTask()?.id == "0001")

        var first = project.task("0001")!
        first.status = .approved
        project.updateTask(first)
        project.refreshReadiness()
        #expect(project.task("0002")?.status == .ready)
    }

    @Test func seedAssignsLifecycleDefaults() {
        let seed = HarnessTaskCardSeed(
            id: "0003",
            title: "A seed",
            goal: "Prove defaults",
            acceptance: ["It decodes"])
        let card = seed.card()
        #expect(card.status == .pending)
        #expect(card.attempts == 0)
        #expect(card.contextBudgetTokens == 2_048)
        #expect(card.maxAttempts == 2)
        #expect(card.dependsOn.isEmpty)
    }

    @Test func attentionHelpersExplainRevisionAndBlockedTasks() {
        #expect(HarnessTaskStatus.needsRevision.displayName == "needs revision")
        #expect(HarnessTaskStatus.done.displayName == "awaiting review")

        var card = HarnessFixtures.task("0001", status: .needsRevision)
        card.notes = "  tighten the greeting  "
        #expect(card.needsAttention)
        #expect(card.feedback == "tighten the greeting")

        card.notes = "   "
        #expect(card.needsAttention)
        #expect(card.feedback == nil)

        let approvedAtMax = HarnessFixtures.task(
            "0002", status: .approved, attempts: 2, maxAttempts: 2)
        #expect(!approvedAtMax.needsAttention)
    }

    @Test func seedNumericHintsAreClampedToThePlannerRange() {
        // A model that rounds the budget below the floor, or above the
        // planner's ceiling, still produces a usable card.
        let low = HarnessTaskCardSeed(
            id: "0001", title: "Low", goal: "Low budget",
            acceptance: ["works"], contextBudgetTokens: 200, maxAttempts: 0).card()
        #expect(low.contextBudgetTokens == 1_024)
        #expect(low.maxAttempts == 1)

        let high = HarnessTaskCardSeed(
            id: "0002", title: "High", goal: "High budget",
            acceptance: ["works"], contextBudgetTokens: 9_999, maxAttempts: 3).card()
        #expect(high.contextBudgetTokens == 3_072)
        #expect(high.maxAttempts == 3)
    }
}
