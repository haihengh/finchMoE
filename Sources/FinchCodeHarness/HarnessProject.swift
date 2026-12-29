import Foundation

/// The stages a project moves through. Each stage has one kind of work, one
/// model class in practice, and a small number of artifacts as its output; the
/// stage name is also what the human sees in the harness UI and logs.
public enum HarnessStage: String, Codable, CaseIterable, Sendable {
    case envision
    case concept
    case plan
    case implementation
    case review
    case verification
    case release
    case done

    public var displayName: String {
        switch self {
        case .envision: return "Envision"
        case .concept: return "Concept"
        case .plan: return "Plan"
        case .implementation: return "Implementation"
        case .review: return "Review"
        case .verification: return "Verification"
        case .release: return "Release"
        case .done: return "Done"
        }
    }
}

/// Points where the human must look before the harness spends hours of model
/// time or applies work. The vision and the plan are the two cheap places to
/// catch a wrong direction; the release gate is the last human check.
public enum HarnessGate: String, Codable, CaseIterable, Sendable {
    case vision
    case conceptChoice
    case plan
    case release
}

public enum HarnessStageError: Error, Equatable, CustomStringConvertible {
    case gateNotApproved(HarnessGate)
    case missingArtifact(HarnessArtifactKind)
    case noTasks
    case noImplementedTasks
    case tasksNotReviewed([String])
    case verificationNotPassed
    case invalidTransition(from: HarnessStage, to: HarnessStage)

    public var description: String {
        switch self {
        case .gateNotApproved(let gate):
            return "the \(gate.rawValue) gate has not been approved"
        case .missingArtifact(let kind):
            return "the \(kind.rawValue) artifact is missing"
        case .noTasks: return "the plan has no tasks"
        case .noImplementedTasks: return "no task has been implemented yet"
        case .tasksNotReviewed(let ids):
            return "tasks are not approved: \(ids.joined(separator: ", "))"
        case .verificationNotPassed:
            return "the full verification has not passed"
        case .invalidTransition(let from, let to):
            return "cannot move from \(from.rawValue) to \(to.rawValue)"
        }
    }
}

/// One artifact written by a step. The content lives on disk (the artifact
/// store); the project records only what exists and why, so the state JSON
/// stays small.
public struct HarnessArtifactRecord: Codable, Sendable, Equatable {
    public var kind: HarnessArtifactKind
    public var relativePath: String
    public var createdAt: Date
    public var summary: String?

    public init(kind: HarnessArtifactKind,
                relativePath: String,
                createdAt: Date = Date(),
                summary: String? = nil) {
        self.kind = kind
        self.relativePath = relativePath
        self.createdAt = createdAt
        self.summary = summary
    }
}

/// The whole workflow state. It is a value type so the scheduler can simulate
/// a project without touching the real one (the phase preview does exactly
/// that), and it is Codable so a run can be paused and resumed.
public struct HarnessProject: Codable, Sendable, Equatable {
    public var name: String
    public var stage: HarnessStage
    public var tasks: [HarnessTaskCard]
    public var approvedGates: Set<HarnessGate>
    public var artifacts: [HarnessArtifactRecord]
    public var models: HarnessModelRegistry
    /// Set by the verifier's full-project check. A failed check sends the
    /// project back to implementation; a passed one opens the release stage.
    public var verificationPassed: Bool
    /// Set when the brief gained new or expanded requirements. The scheduler
    /// extends the plan (new tasks only) before returning to implementation.
    public var revisionRequested: Bool?
    public var createdAt: Date
    public var updatedAt: Date

    public init(name: String,
                stage: HarnessStage = .envision,
                tasks: [HarnessTaskCard] = [],
                approvedGates: Set<HarnessGate> = [],
                artifacts: [HarnessArtifactRecord] = [],
                models: HarnessModelRegistry = HarnessModelRegistry(),
                verificationPassed: Bool = false,
                revisionRequested: Bool? = nil,
                createdAt: Date = Date(),
                updatedAt: Date = Date()) {
        self.name = name
        self.stage = stage
        self.tasks = tasks
        self.approvedGates = approvedGates
        self.artifacts = artifacts
        self.models = models
        self.verificationPassed = verificationPassed
        self.revisionRequested = revisionRequested
        self.createdAt = createdAt
        self.updatedAt = updatedAt
    }

    // MARK: - Lookups

    public func task(_ id: String) -> HarnessTaskCard? {
        tasks.first { $0.id == id }
    }

    public func hasArtifact(_ kind: HarnessArtifactKind) -> Bool {
        artifacts.contains { $0.kind == kind }
    }

    public func artifact(_ kind: HarnessArtifactKind) -> HarnessArtifactRecord? {
        artifacts.last { $0.kind == kind }
    }

    public var openTasks: [HarnessTaskCard] { tasks.filter { $0.status.isOpen } }

    public var allTasksApproved: Bool {
        !tasks.isEmpty && tasks.allSatisfy { $0.status == .approved }
    }

    // MARK: - Mutations the runner performs

    public mutating func approve(_ gate: HarnessGate) {
        approvedGates.insert(gate)
        updatedAt = Date()
    }

    public mutating func record(_ artifact: HarnessArtifactRecord) {
        // A newer artifact of the same kind supersedes the older record; the
        // file on disk is overwritten by the artifact store under a stable
        // path, so keeping history here would only confuse lookups.
        artifacts.removeAll { $0.kind == artifact.kind && $0.relativePath == artifact.relativePath }
        artifacts.append(artifact)
        updatedAt = Date()
    }

    public mutating func updateTask(_ card: HarnessTaskCard) {
        guard let index = tasks.firstIndex(where: { $0.id == card.id }) else {
            tasks.append(card)
            updatedAt = Date()
            return
        }
        tasks[index] = card
        updatedAt = Date()
    }

    /// Moves every dependency-satisfied task to `ready`. A dependency counts
    /// as satisfied only when it is approved: starting a dependent task on
    /// unreviewed work is how two mistakes compound across a slow loop.
    public mutating func refreshReadiness() {
        let approved = Set(tasks.filter { $0.status == .approved }.map(\.id))
        for index in tasks.indices {
            guard tasks[index].status == .pending else { continue }
            if tasks[index].dependsOn.allSatisfy(approved.contains) {
                tasks[index].status = .ready
            }
        }
    }

    /// The first task the implementation stage may run, in plan order.
    public func nextRunnableTask() -> HarnessTaskCard? {
        tasks.first { $0.isRunnable && !$0.attemptsExhausted }
    }

    /// Tasks whose implementation is complete and which no review has seen.
    public var tasksAwaitingReview: [HarnessTaskCard] {
        tasks.filter { $0.status == .done }
    }

    public var tasksNeedingRevision: [HarnessTaskCard] {
        tasks.filter { $0.status == .needsRevision }
    }

    /// True when the implementation stage has no runnable task and nothing
    /// is awaiting review: every open task is blocked on dependencies or
    /// attempts, which needs the orchestrator (or a human).
    public var implementationIsStuck: Bool {
        nextRunnableTask() == nil && tasksAwaitingReview.isEmpty
    }

    // MARK: - Stage transitions

    /// The guard for entering `stage` from the current one. Errors say which
    /// artifact, gate, or review is missing so the caller can name it.
    public func validateEnter(_ stage: HarnessStage) throws {
        guard stage != self.stage else {
            throw HarnessStageError.invalidTransition(from: self.stage, to: stage)
        }
        switch (self.stage, stage) {
        case (.envision, .concept):
            guard hasArtifact(.vision) else {
                throw HarnessStageError.missingArtifact(.vision)
            }
            guard approvedGates.contains(.vision) else {
                throw HarnessStageError.gateNotApproved(.vision)
            }
        case (.concept, .plan):
            guard hasArtifact(.concept) else {
                throw HarnessStageError.missingArtifact(.concept)
            }
            guard approvedGates.contains(.conceptChoice) else {
                throw HarnessStageError.gateNotApproved(.conceptChoice)
            }
        case (.plan, .implementation):
            guard approvedGates.contains(.plan) else {
                throw HarnessStageError.gateNotApproved(.plan)
            }
            guard !tasks.isEmpty else { throw HarnessStageError.noTasks }
        case (.implementation, .review):
            guard !tasksAwaitingReview.isEmpty else {
                throw HarnessStageError.noImplementedTasks
            }
        case (.review, .implementation):
            // A revise verdict, or an approval that unblocked a dependent
            // task, sends the project back to implementation. Only a project
            // whose every task is approved may skip this.
            guard !allTasksApproved else {
                throw HarnessStageError.invalidTransition(
                    from: self.stage, to: stage)
            }
        case (.review, .verification):
            let unapproved = tasks.filter { $0.status != .approved }.map(\.id)
            guard unapproved.isEmpty else {
                throw HarnessStageError.tasksNotReviewed(unapproved)
            }
        case (.verification, .implementation):
            // Only a failed check sends work back; the runner reopens the
            // failing tasks before entering implementation.
            guard !verificationPassed else {
                throw HarnessStageError.invalidTransition(
                    from: self.stage, to: stage)
            }
        case (.verification, .release):
            guard verificationPassed else {
                throw HarnessStageError.verificationNotPassed
            }
        case (.release, .done):
            guard approvedGates.contains(.release) else {
                throw HarnessStageError.gateNotApproved(.release)
            }
        default:
            throw HarnessStageError.invalidTransition(from: self.stage, to: stage)
        }
    }

    public mutating func enter(_ stage: HarnessStage) throws {
        try validateEnter(stage)
        self.stage = stage
        updatedAt = Date()
    }

    /// The stage the project should enter once the current stage's work is
    /// done, or nil when it must wait for a step. The scheduler uses this to
    /// know when a stage boundary has been reached; the runner calls `enter`.
    public func nextAutoStage() -> HarnessStage? {
        switch stage {
        case .implementation:
            if !tasksAwaitingReview.isEmpty { return .review }
            if allTasksApproved { return .verification }
            return nil
        case .review:
            if allTasksApproved { return .verification }
            if !tasksNeedingRevision.isEmpty { return .implementation }
            var refreshed = self
            refreshed.refreshReadiness()
            if refreshed.nextRunnableTask() != nil { return .implementation }
            return nil
        case .verification:
            return verificationPassed ? .release : .implementation
        default:
            return nil
        }
    }
}
