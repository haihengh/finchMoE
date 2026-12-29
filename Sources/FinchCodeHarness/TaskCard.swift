import Foundation

/// Where a task is in its lifecycle. The stages that do work only ever move a
/// task one edge at a time; review is the only place that can send it back.
public enum HarnessTaskStatus: String, Codable, Sendable, CaseIterable {
    /// Not yet runnable: dependencies are not approved.
    case pending
    /// Runnable now.
    case ready
    /// A runner has the task in flight.
    case running
    /// Implemented, waiting for review.
    case done
    /// The reviewer asked for a change.
    case needsRevision
    /// Reviewed and accepted. A dependency may start once its task is here.
    case approved
    /// Attempts exhausted or the runner gave up; needs the orchestrator/human.
    case blocked

    public var isOpen: Bool {
        switch self {
        case .pending, .ready, .running, .done, .needsRevision: return true
        case .approved, .blocked: return false
        }
    }

    /// Short human-facing label for task lists and summaries. The raw value
    /// stays stable for persisted state; this is only for display.
    public var displayName: String {
        switch self {
        case .pending: return "waiting"
        case .ready: return "ready"
        case .running: return "coding"
        case .done: return "awaiting review"
        case .needsRevision: return "needs revision"
        case .approved: return "approved"
        case .blocked: return "blocked"
        }
    }
}

/// One unit of measurable work: small enough for one coder context, with
/// explicit acceptance criteria and, where possible, a command that decides
/// whether it worked. The card is the contract between the planner, the
/// coder, and the reviewer — nothing else needs to be re-derived per step.
public struct HarnessTaskCard: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var title: String
    public var goal: String
    /// Workspace-relative paths the task is allowed to touch. The coder is
    /// told to change only these; the reviewer may use them to scope.
    public var files: [String]
    public var acceptance: [String]
    /// Shell command that must succeed for the task to be considered
    /// implemented (build, test, or a check script). Nil for docs-only tasks.
    public var verifyCommand: String?
    public var contextBudgetTokens: Int
    public var maxAttempts: Int
    public var dependsOn: [String]
    public var status: HarnessTaskStatus
    public var attempts: Int
    /// The last verifier result, kept on the card so the next step (review or
    /// a repair attempt) does not have to re-read a log to know it failed.
    public var lastVerifyPassed: Bool?
    public var notes: String?

    public init(id: String,
                title: String,
                goal: String,
                files: [String] = [],
                acceptance: [String],
                verifyCommand: String? = nil,
                contextBudgetTokens: Int = 3_072,
                maxAttempts: Int = 2,
                dependsOn: [String] = [],
                status: HarnessTaskStatus = .pending,
                attempts: Int = 0,
                lastVerifyPassed: Bool? = nil,
                notes: String? = nil) {
        self.id = id
        self.title = title
        self.goal = goal
        self.files = files
        self.acceptance = acceptance
        self.verifyCommand = verifyCommand
        self.contextBudgetTokens = contextBudgetTokens
        self.maxAttempts = maxAttempts
        self.dependsOn = dependsOn
        self.status = status
        self.attempts = attempts
        self.lastVerifyPassed = lastVerifyPassed
        self.notes = notes
    }

    /// The compact form the coder and reviewer prompts render. Parameters are
    /// omitted when absent so a card never spends tokens on empty fields.
    public func promptText() -> String {
        var lines = [
            "id: \(id)",
            "title: \(title)",
            "goal: \(goal)",
        ]
        if !files.isEmpty {
            lines.append("files: " + files.joined(separator: ", "))
        }
        lines.append("acceptance:")
        lines.append(contentsOf: acceptance.map { "- \($0)" })
        if let verifyCommand { lines.append("verify: \(verifyCommand)") }
        lines.append("context budget: \(contextBudgetTokens) tokens")
        if !dependsOn.isEmpty {
            lines.append("depends on: " + dependsOn.joined(separator: ", "))
        }
        if let notes, !notes.isEmpty { lines.append("notes: \(notes)") }
        return lines.joined(separator: "\n")
    }

    public var isRunnable: Bool {
        status == .ready || status == .needsRevision
    }

    public var attemptsExhausted: Bool { attempts >= maxAttempts }

    /// True when the card is waiting on another agent pass or a human
    /// decision, so the UI can surface what failed instead of hiding it in
    /// a status badge.
    public var needsAttention: Bool {
        if status == .blocked || status == .needsRevision { return true }
        return attemptsExhausted && status != .approved && status != .done
    }

    /// The feedback the next attempt should act on (reviewer or verifier),
    /// trimmed for display.
    public var feedback: String? {
        let trimmed = notes?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return trimmed.isEmpty ? nil : trimmed
    }
}

/// The planner's wire form of a task. It carries no lifecycle fields; the
/// harness assigns them when it accepts the card into the project.
public struct HarnessTaskCardSeed: Codable, Sendable, Equatable {
    public var id: String
    public var title: String
    public var goal: String
    public var files: [String]?
    public var acceptance: [String]
    public var verifyCommand: String?
    public var contextBudgetTokens: Int?
    public var maxAttempts: Int?
    public var dependsOn: [String]?

    public init(id: String,
                title: String,
                goal: String,
                files: [String]? = nil,
                acceptance: [String],
                verifyCommand: String? = nil,
                contextBudgetTokens: Int? = nil,
                maxAttempts: Int? = nil,
                dependsOn: [String]? = nil) {
        self.id = id
        self.title = title
        self.goal = goal
        self.files = files
        self.acceptance = acceptance
        self.verifyCommand = verifyCommand
        self.contextBudgetTokens = contextBudgetTokens
        self.maxAttempts = maxAttempts
        self.dependsOn = dependsOn
    }

    /// The planner is told to keep budgets at 1024...3072 and attempts at
    /// least 1, but a model can round outside those hints. The budget is a
    /// hint, not a structural requirement, so seeds clamp it instead of
    /// aborting the whole plan; the harness's own role budget still enforces
    /// the real ceiling at prompt time.
    public func card(status: HarnessTaskStatus = .pending) -> HarnessTaskCard {
        let budget = min(max(contextBudgetTokens ?? 2_048, 1_024), 3_072)
        let attempts = max(1, maxAttempts ?? 2)
        return HarnessTaskCard(
            id: id,
            title: title,
            goal: goal,
            files: files ?? [],
            acceptance: acceptance,
            verifyCommand: verifyCommand,
            contextBudgetTokens: budget,
            maxAttempts: attempts,
            dependsOn: dependsOn ?? [],
            status: status)
    }
}

public enum HarnessTaskCardError: Error, Equatable, CustomStringConvertible {
    case badID(String)
    case emptyTitle(id: String)
    case emptyGoal(id: String)
    case emptyAcceptance(id: String)
    case budgetOutOfRange(id: String, tokens: Int)
    case badAttempts(id: String)
    case selfDependency(id: String)
    case duplicateDependency(id: String, dependency: String)
    case unknownDependency(id: String, dependency: String)
    case duplicateID(String)
    case absolutePath(id: String, path: String)
    case escapingPath(id: String, path: String)

    public var description: String {
        switch self {
        case .badID(let id): return "task id '\(id)' is not four digits"
        case .emptyTitle(let id): return "task \(id) has no title"
        case .emptyGoal(let id): return "task \(id) has no goal"
        case .emptyAcceptance(let id): return "task \(id) has no acceptance criteria"
        case .budgetOutOfRange(let id, let tokens):
            return "task \(id) budget \(tokens) is outside 256...8192"
        case .badAttempts(let id): return "task \(id) maxAttempts must be at least 1"
        case .selfDependency(let id): return "task \(id) depends on itself"
        case .duplicateDependency(let id, let dependency):
            return "task \(id) lists dependency \(dependency) twice"
        case .unknownDependency(let id, let dependency):
            return "task \(id) depends on unknown task \(dependency)"
        case .duplicateID(let id): return "duplicate task id \(id)"
        case .absolutePath(let id, let path):
            return "task \(id) lists an absolute path: \(path)"
        case .escapingPath(let id, let path):
            return "task \(id) lists a path that escapes the workspace: \(path)"
        }
    }
}

public enum HarnessTaskCardValidator {
    /// Validates a task card on its own. Dependencies are validated with
    /// `validate(_ tasks:)` because a single card cannot know its siblings.
    public static func validate(_ card: HarnessTaskCard) throws {
        let digits = card.id.count == 4 && card.id.allSatisfy(\.isNumber)
        guard digits else { throw HarnessTaskCardError.badID(card.id) }
        guard !card.title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { throw HarnessTaskCardError.emptyTitle(id: card.id) }
        guard !card.goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { throw HarnessTaskCardError.emptyGoal(id: card.id) }
        guard !card.acceptance.isEmpty,
              card.acceptance.allSatisfy({
                  !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
              })
        else { throw HarnessTaskCardError.emptyAcceptance(id: card.id) }
        guard (256...8_192).contains(card.contextBudgetTokens)
        else {
            throw HarnessTaskCardError.budgetOutOfRange(
                id: card.id, tokens: card.contextBudgetTokens)
        }
        guard card.maxAttempts >= 1 else {
            throw HarnessTaskCardError.badAttempts(id: card.id)
        }
        for path in card.files {
            guard !path.hasPrefix("/") else {
                throw HarnessTaskCardError.absolutePath(id: card.id, path: path)
            }
            let components = NSString(string: path).pathComponents
            guard !components.contains("..") else {
                throw HarnessTaskCardError.escapingPath(id: card.id, path: path)
            }
        }
    }

    /// Validates a task list as a whole: unique ids, dependencies that exist,
    /// no self or duplicate dependencies.
    public static func validate(_ cards: [HarnessTaskCard]) throws {
        var seen = Set<String>()
        for card in cards {
            try validate(card)
            guard seen.insert(card.id).inserted else {
                throw HarnessTaskCardError.duplicateID(card.id)
            }
        }
        let ids = Set(cards.map(\.id))
        for card in cards {
            var deps = Set<String>()
            for dependency in card.dependsOn {
                guard dependency != card.id else {
                    throw HarnessTaskCardError.selfDependency(id: card.id)
                }
                guard deps.insert(dependency).inserted else {
                    throw HarnessTaskCardError.duplicateDependency(
                        id: card.id, dependency: dependency)
                }
                guard ids.contains(dependency) else {
                    throw HarnessTaskCardError.unknownDependency(
                        id: card.id, dependency: dependency)
                }
            }
        }
    }
}
