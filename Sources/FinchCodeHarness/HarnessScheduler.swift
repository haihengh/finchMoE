import Foundation

/// The single next thing the harness should do, derived deterministically
/// from the project state. Human gates and stage moves are steps too, so a
/// runner never has to re-derive the workflow in its own code.
public enum HarnessStep: Equatable, Sendable {
    case humanGate(HarnessGate)
    case draftVision
    case draftConcept
    case planTasks
    /// The brief gained requirements; plan only the new tasks, keeping the
    /// existing plan and approvals.
    case extendPlan
    case implement(taskID: String)
    case review(taskIDs: [String])
    case verify
    case draftRelease
    /// A bookkeeping move; no model runs. The runner applies it with
    /// `project.enter(_:)`, which re-checks the guards.
    case advanceStage(HarnessStage)
    case blocked(reason: String)
    case complete
}

/// The scheduler. Deterministic by design: the orchestrator model is only
/// consulted when this returns `blocked`, so the common path spends no model
/// tokens on bookkeeping.
public enum HarnessScheduler {
    public static func nextStep(for project: HarnessProject) -> HarnessStep {
        switch project.stage {
        case .envision:
            if !project.hasArtifact(.vision) { return .draftVision }
            if !project.approvedGates.contains(.vision) { return .humanGate(.vision) }
            return .advanceStage(.concept)

        case .concept:
            if !project.hasArtifact(.concept) { return .draftConcept }
            if !project.approvedGates.contains(.conceptChoice) {
                return .humanGate(.conceptChoice)
            }
            return .advanceStage(.plan)

        case .plan:
            if project.tasks.isEmpty { return .planTasks }
            if project.revisionRequested == true { return .extendPlan }
            if !project.approvedGates.contains(.plan) { return .humanGate(.plan) }
            return .advanceStage(.implementation)

        case .implementation:
            var refreshed = project
            refreshed.refreshReadiness()
            if let task = refreshed.nextRunnableTask() {
                return .implement(taskID: task.id)
            }
            if !project.tasksAwaitingReview.isEmpty {
                return .advanceStage(.review)
            }
            if project.allTasksApproved {
                return .advanceStage(.verification)
            }
            let exhausted = project.tasks.filter {
                $0.status == .blocked
                    || ($0.attemptsExhausted
                        && $0.status != .approved
                        && $0.status != .done)
            }
            if !exhausted.isEmpty {
                return .blocked(
                    reason: "tasks exhausted their attempts or were blocked: "
                        + blockedTaskSummary(exhausted))
            }
            let waiting = project.tasks
                .filter { $0.status == .pending }
                .map(\.id)
            return .blocked(
                reason: "no runnable task; waiting on dependencies: "
                    + waiting.joined(separator: ", "))

        case .review:
            let awaiting = project.tasksAwaitingReview.map(\.id)
            if !awaiting.isEmpty { return .review(taskIDs: awaiting) }
            if project.allTasksApproved {
                return .advanceStage(.verification)
            }
            // Review is interleaved with implementation when a dependency
            // made approval the next task's gate: approving 0001 can make
            // 0002 runnable, and that is implementation work again.
            if !project.tasksNeedingRevision.isEmpty
                || project.tasks.contains(where: { $0.status == .ready || $0.status == .pending }) {
                return .advanceStage(.implementation)
            }
            let blocked = project.tasks.filter {
                $0.status == .blocked
                    || ($0.attemptsExhausted
                        && $0.status != .approved
                        && $0.status != .done)
            }
            return .blocked(
                reason: "review has no task to look at; blocked: "
                    + blockedTaskSummary(blocked))

        case .verification:
            if project.verificationPassed { return .advanceStage(.release) }
            return .verify

        case .release:
            if !project.hasArtifact(.release) { return .draftRelease }
            if !project.approvedGates.contains(.release) {
                return .humanGate(.release)
            }
            return .advanceStage(.done)

        case .done:
            return .complete
        }
    }

    /// A blocked reason that carries *why* each task stopped (its last note),
    /// not only its id, so the UI and CLI show the failing command or test.
    private static func blockedTaskSummary(_ tasks: [HarnessTaskCard]) -> String {
        tasks.map { task in
            guard let notes = task.notes?
                .trimmingCharacters(in: .whitespacesAndNewlines),
                  !notes.isEmpty else { return task.id }
            let compact = notes.replacingOccurrences(of: "\n", with: " ")
                .trimmingCharacters(in: .whitespaces)
            let snippet = compact.count > 160
                ? String(compact.prefix(160)) + "…" : compact
            return "\(task.id) (\(snippet))"
        }.joined(separator: ", ")
    }

    /// The role a step runs as, if it runs on a model at all.
    public static func role(for step: HarnessStep) -> HarnessRole? {
        switch step {
        case .draftVision, .draftConcept, .draftRelease: return .drafter
        case .planTasks, .extendPlan: return .planner
        case .implement: return .coder
        case .review: return .reviewer
        case .verify: return .verifier
        case .humanGate, .advanceStage, .blocked, .complete: return nil
        }
    }

    public static func modelClass(for step: HarnessStep) -> HarnessModelClass {
        role(for: step)?.modelClass ?? .none
    }

    public static func requiresModel(_ step: HarnessStep) -> Bool {
        // The verifier is a model-free role even though it maps to a role:
        // it runs commands, and no assignment can make it need a model.
        modelClass(for: step) != .none
    }

    /// The model profile a step runs on, from the project's role assignments.
    /// Nil for model-free steps and for a role the user left unbound; the
    /// runner treats an unbound role as a blocked state, not as a crash.
    public static func profileID(for step: HarnessStep,
                                 in project: HarnessProject) -> String? {
        guard requiresModel(step), let role = role(for: step) else { return nil }
        return project.models.assignedProfileID(for: role)
    }
}

/// A run of consecutive steps that use one model profile. A phase is a model
/// the runner must have available: for a local profile that is a load, for an
/// external profile it is a client configuration (no local load). Steps are
/// grouped by the concrete profile, so two roles assigned to the same model
/// share a phase, and a role assigned its own model gets its own.
public struct HarnessPhase: Equatable, Sendable {
    public var profileID: String
    public var isLocal: Bool
    public var steps: [HarnessStep]

    public init(profileID: String, isLocal: Bool, steps: [HarnessStep]) {
        self.profileID = profileID
        self.isLocal = isLocal
        self.steps = steps
    }
}

public extension HarnessScheduler {
    /// A preview of the model phases the project would run if every upcoming
    /// step succeeded and every gate was already approved. Model-free steps
    /// (stage moves, verification) are not emitted; they are free, and a
    /// phase is a *model* load.
    ///
    /// The preview stops at the first human gate, at a stage whose outcome
    /// depends on model output the harness does not have yet (planning), or
    /// at a blocked/complete step. It is a scheduling aid, not a guarantee:
    /// the runner still asks `nextStep` after every real step.
    static func upcomingPhases(for project: HarnessProject,
                               limit: Int = 512) -> [HarnessPhase] {
        var simulation = project
        var phases: [HarnessPhase] = []

        // A model step with an unbound role cannot run; the preview stops
        // there and the runner reports the missing assignment.
        func append(_ step: HarnessStep) {
            guard requiresModel(step),
                  let role = role(for: step),
                  let profile = simulation.models.profile(for: role) else { return }
            if var last = phases.last, last.profileID == profile.id {
                last.steps.append(step)
                phases[phases.count - 1] = last
            } else {
                phases.append(HarnessPhase(profileID: profile.id,
                                           isLocal: profile.isLocal,
                                           steps: [step]))
            }
        }

        var steps = 0
        while steps < limit {
            let step = nextStep(for: simulation)
            steps += 1
            if requiresModel(step),
               profileID(for: step, in: simulation) == nil {
                return phases
            }
            switch step {
            case .humanGate, .blocked, .complete:
                return phases

            case .planTasks, .extendPlan:
                // The new task list does not exist yet, so nothing after
                // planning can be previewed. Show the planning step itself.
                append(step)
                return phases

            case .draftVision:
                simulation.record(HarnessArtifactRecord(kind: .vision, relativePath: "vision.md"))
                append(step)

            case .draftConcept:
                simulation.record(HarnessArtifactRecord(kind: .concept, relativePath: "concept.md"))
                append(step)

            case .implement(let id):
                guard var card = simulation.task(id) else { return phases }
                card.status = .done
                card.lastVerifyPassed = true
                simulation.updateTask(card)
                append(step)

            case .review(let ids):
                for id in ids {
                    guard var card = simulation.task(id) else { continue }
                    card.status = .approved
                    simulation.updateTask(card)
                }
                append(step)

            case .verify:
                simulation.verificationPassed = true
                append(step)

            case .draftRelease:
                simulation.record(HarnessArtifactRecord(kind: .release, relativePath: "release.md"))
                append(step)

            case .advanceStage(let stage):
                do {
                    try simulation.enter(stage)
                } catch {
                    return phases
                }
            }
        }
        return phases
    }
}
