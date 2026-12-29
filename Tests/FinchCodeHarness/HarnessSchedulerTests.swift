import Testing
import Foundation
@testable import FinchCodeHarness

@Suite struct HarnessSchedulerTests {
    @Test func theVisionConceptPlanFlowStopsAtEveryGate() throws {
        var project = HarnessFixtures.project(
            stage: .envision, gates: [], artifacts: [])

        #expect(HarnessScheduler.nextStep(for: project) == .draftVision)
        project.record(HarnessFixtures.artifact(.vision))
        #expect(HarnessScheduler.nextStep(for: project) == .humanGate(.vision))

        project.approve(.vision)
        #expect(HarnessScheduler.nextStep(for: project) == .advanceStage(.concept))
        try project.enter(.concept)

        #expect(HarnessScheduler.nextStep(for: project) == .draftConcept)
        project.record(HarnessFixtures.artifact(.concept))
        #expect(HarnessScheduler.nextStep(for: project) == .humanGate(.conceptChoice))

        project.approve(.conceptChoice)
        #expect(HarnessScheduler.nextStep(for: project) == .advanceStage(.plan))
        try project.enter(.plan)

        #expect(HarnessScheduler.nextStep(for: project) == .planTasks)
        project.tasks = [HarnessFixtures.task("0001")]
        #expect(HarnessScheduler.nextStep(for: project) == .humanGate(.plan))

        project.approve(.plan)
        #expect(HarnessScheduler.nextStep(for: project) == .advanceStage(.implementation))
        try project.enter(.implementation)
        #expect(HarnessScheduler.nextStep(for: project) == .implement(taskID: "0001"))
    }

    @Test func aRevisionExtendsThePlanBeforeImplementation() {
        var project = HarnessFixtures.project(
            stage: .plan,
            tasks: [HarnessFixtures.task("0001", status: .approved)],
            gates: [.vision, .conceptChoice],
            artifacts: [.vision, .concept])
        project.revisionRequested = true
        #expect(HarnessScheduler.nextStep(for: project) == .extendPlan)

        // Once the new tasks exist, the human reviews the revised plan before
        // implementation resumes.
        project.revisionRequested = nil
        #expect(HarnessScheduler.nextStep(for: project) == .humanGate(.plan))
        project.approve(.plan)
        #expect(HarnessScheduler.nextStep(for: project)
            == .advanceStage(.implementation))
    }

    @Test func implementationFollowsDependenciesThroughReview() throws {
        var project = HarnessFixtures.project(tasks: [
            HarnessFixtures.task("0001"),
            HarnessFixtures.task("0002", dependsOn: ["0001"]),
        ])
        #expect(HarnessScheduler.nextStep(for: project) == .implement(taskID: "0001"))

        var first = project.task("0001")!
        first.status = .done
        project.updateTask(first)
        #expect(HarnessScheduler.nextStep(for: project) == .advanceStage(.review))
        try project.enter(.review)

        #expect(HarnessScheduler.nextStep(for: project) == .review(taskIDs: ["0001"]))
        first.status = .approved
        project.updateTask(first)
        // Approving 0001 unblocked 0002: the reviewer's stage hands back to
        // implementation rather than declaring the project reviewed.
        #expect(HarnessScheduler.nextStep(for: project) == .advanceStage(.implementation))
        try project.enter(.implementation)
        #expect(HarnessScheduler.nextStep(for: project) == .implement(taskID: "0002"))
    }

    @Test func reviewBatchesEveryImplementedTask() {
        var project = HarnessFixtures.project(stage: .review, tasks: [
            HarnessFixtures.task("0001", status: .done),
            HarnessFixtures.task("0002", status: .done),
            HarnessFixtures.task("0003", status: .approved),
        ])
        #expect(HarnessScheduler.nextStep(for: project)
            == .review(taskIDs: ["0001", "0002"]))
        project.tasks[0].status = .approved
        project.tasks[1].status = .approved
        #expect(HarnessScheduler.nextStep(for: project)
            == .advanceStage(.verification))
    }

    @Test func exhaustedTasksBlockInsteadOfLooping() {
        var project = HarnessFixtures.project(tasks: [
            HarnessFixtures.task("0001", status: .needsRevision,
                                 attempts: 2, maxAttempts: 2),
        ])
        guard case .blocked(let reason) = HarnessScheduler.nextStep(for: project) else {
            Issue.record("expected blocked")
            return
        }
        #expect(reason.contains("0001"))

        // A task with attempts left is still runnable.
        project.tasks[0].attempts = 1
        #expect(HarnessScheduler.nextStep(for: project) == .implement(taskID: "0001"))
    }

    @Test func approvedTaskAtMaxAttemptsDoesNotBlockTheProject() {
        let project = HarnessFixtures.project(tasks: [
            HarnessFixtures.task("0001", status: .approved,
                                 attempts: 2, maxAttempts: 2),
            HarnessFixtures.task("0002", status: .blocked,
                                 attempts: 2, maxAttempts: 2),
            HarnessFixtures.task("0003", dependsOn: ["0002"],
                                 status: .pending),
        ])
        guard case .blocked(let reason) = HarnessScheduler.nextStep(for: project) else {
            Issue.record("expected blocked")
            return
        }
        #expect(reason.contains("0002"))
        #expect(!reason.contains("0001"))
    }

    @Test func verificationAndReleaseFinishTheFlow() throws {
        var project = HarnessFixtures.project(
            stage: .verification,
            tasks: [HarnessFixtures.task("0001", status: .approved)],
            verificationPassed: false)
        #expect(HarnessScheduler.nextStep(for: project) == .verify)
        project.verificationPassed = true
        #expect(HarnessScheduler.nextStep(for: project) == .advanceStage(.release))
        try project.enter(.release)

        #expect(HarnessScheduler.nextStep(for: project) == .draftRelease)
        project.record(HarnessFixtures.artifact(.release))
        #expect(HarnessScheduler.nextStep(for: project) == .humanGate(.release))
        project.approve(.release)
        #expect(HarnessScheduler.nextStep(for: project) == .advanceStage(.done))
        try project.enter(.done)
        #expect(HarnessScheduler.nextStep(for: project) == .complete)
    }

    @Test func stageGuardsNameWhatIsMissing() {
        let noWork = HarnessFixtures.project(stage: .implementation, tasks: [])
        #expect(throws: HarnessStageError.noImplementedTasks) {
            try noWork.validateEnter(.review)
        }

        let unreviewed = HarnessFixtures.project(
            stage: .review,
            tasks: [HarnessFixtures.task("0001", status: .done)])
        #expect(throws: HarnessStageError.tasksNotReviewed(["0001"])) {
            try unreviewed.validateEnter(.verification)
        }

        let failedCheck = HarnessFixtures.project(
            stage: .verification,
            tasks: [HarnessFixtures.task("0001", status: .approved)],
            verificationPassed: false)
        #expect(throws: HarnessStageError.verificationNotPassed) {
            try failedCheck.validateEnter(.release)
        }

        var release = failedCheck
        release.verificationPassed = true
        try? release.enter(.release)
        #expect(throws: HarnessStageError.gateNotApproved(.release)) {
            try release.validateEnter(.done)
        }

        let noArtifact = HarnessFixtures.project(
            stage: .envision, gates: [.vision], artifacts: [])
        #expect(throws: HarnessStageError.missingArtifact(.vision)) {
            try noArtifact.validateEnter(.concept)
        }
    }

    @Test func aReviewVerdictSendsTheTaskBack() {
        var project = HarnessFixtures.project(
            stage: .review,
            tasks: [HarnessFixtures.task("0001", status: .done)])
        project.tasks[0].status = .needsRevision
        #expect(HarnessScheduler.nextStep(for: project)
            == .advanceStage(.implementation))
    }

    @Test func phasesBatchByModelAndStopAtTheReleaseGate() {
        // Independent tasks: implementation batches all of them before the
        // review phase (a dependency would interleave review instead).
        let tasks = [
            HarnessFixtures.task("0001"),
            HarnessFixtures.task("0002"),
            HarnessFixtures.task("0003"),
        ]
        let project = HarnessFixtures.project(tasks: tasks)
        let phases = HarnessScheduler.upcomingPhases(for: project)

        #expect(phases.count == 2)
        #expect(phases.first == HarnessPhase(profileID: "small", isLocal: true, steps: [
            .implement(taskID: "0001"),
            .implement(taskID: "0002"),
            .implement(taskID: "0003"),
        ]))
        #expect(phases.last == HarnessPhase(profileID: "large", isLocal: true, steps: [
            .review(taskIDs: ["0001", "0002", "0003"]),
            .draftRelease,
        ]))
    }

    @Test func eachRoleCanUseItsOwnModel() {
        var registry = HarnessModelRegistry()
        for id in ["orchestrator-m", "drafter-m", "planner-m", "coder-m", "reviewer-m"] {
            registry.upsert(.local(id: id,
                                   directory: URL(fileURLWithPath: "/models/\(id)")))
        }
        registry.assign(.orchestrator, to: "orchestrator-m")
        registry.assign(.drafter, to: "drafter-m")
        registry.assign(.planner, to: "planner-m")
        registry.assign(.coder, to: "coder-m")
        registry.assign(.reviewer, to: "reviewer-m")

        let project = HarnessFixtures.project(
            tasks: [HarnessFixtures.task("0001"), HarnessFixtures.task("0002")],
            models: registry)
        let phases = HarnessScheduler.upcomingPhases(for: project)
        #expect(phases.map(\.profileID) == ["coder-m", "reviewer-m", "drafter-m"])
        #expect(phases.first?.steps == [
            .implement(taskID: "0001"), .implement(taskID: "0002"),
        ])
        #expect(phases.last?.steps == [.draftRelease])
    }

    @Test func externalProfilesSkipTheLocalLoad() {
        var registry = HarnessFixtures.registry()
        registry.upsert(.external(id: "claude",
                                  provider: .anthropic,
                                  baseURL: URL(string: "https://api.anthropic.com")!,
                                  model: "claude-opus-5-5",
                                  apiKeyEnvironmentVariable: "ANTHROPIC_API_KEY"))
        registry.assign(.reviewer, to: "claude")

        let project = HarnessFixtures.project(tasks: [HarnessFixtures.task("0001")],
                                              models: registry)
        let phases = HarnessScheduler.upcomingPhases(for: project)
        let review = phases.first { $0.steps.contains(.review(taskIDs: ["0001"])) }
        #expect(review?.profileID == "claude")
        #expect(review?.isLocal == false)
        #expect(phases.first?.isLocal == true, "the coder still runs locally")
    }

    @Test func anUnboundRoleStopsThePreview() {
        var registry = HarnessFixtures.registry()
        registry.assign(.coder, to: nil)
        let project = HarnessFixtures.project(tasks: [HarnessFixtures.task("0001")],
                                              models: registry)
        #expect(HarnessScheduler.upcomingPhases(for: project).isEmpty)
    }

    @Test func anUnplannedProjectPreviewsOnlyPlanning() {
        let project = HarnessFixtures.project(stage: .plan, tasks: [])
        let phases = HarnessScheduler.upcomingPhases(for: project)
        #expect(phases == [HarnessPhase(profileID: "large", isLocal: true,
                                       steps: [.planTasks])])
    }

    @Test func stepsMapToRolesAndModelClasses() {
        #expect(HarnessScheduler.role(for: .implement(taskID: "0001")) == .coder)
        #expect(HarnessScheduler.modelClass(for: .implement(taskID: "0001")) == .small)
        #expect(HarnessScheduler.role(for: .review(taskIDs: ["0001"])) == .reviewer)
        #expect(HarnessScheduler.modelClass(for: .review(taskIDs: ["0001"])) == .large)
        #expect(HarnessScheduler.modelClass(for: .verify) == .none)
        #expect(HarnessScheduler.modelClass(for: .advanceStage(.review)) == .none)
        #expect(!HarnessScheduler.requiresModel(.verify))
    }
}
