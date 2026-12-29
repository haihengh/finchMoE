import Foundation

/// Locates and decodes the JSON object a role was asked to produce. Models
/// wrap JSON in fences or add a sentence despite the contract; the harness
/// tolerates that at the transport layer and validates the decoded type
/// strictly afterwards.
public enum HarnessJSON {
    public static func extract(from text: String) throws -> String {
        let characters = Array(text)
        guard let start = characters.firstIndex(where: { $0 == "{" || $0 == "[" })
        else { throw HarnessJSONError.noJSONObject }
        let opening = characters[start]
        let closing: Character = opening == "{" ? "}" : "]"
        var depth = 0
        var inString = false
        var escaped = false
        var index = start
        while index < characters.count {
            let character = characters[index]
            if inString {
                if escaped {
                    escaped = false
                } else if character == "\\" {
                    escaped = true
                } else if character == "\"" {
                    inString = false
                }
            } else {
                switch character {
                case "\"": inString = true
                case opening: depth += 1
                case closing:
                    depth -= 1
                    if depth == 0 {
                        return String(characters[start...index])
                    }
                default: break
                }
            }
            index += 1
        }
        // A '{' or '[' was found but never closed: the usual cause is the
        // model hitting its output-token limit mid-JSON. Reporting that as
        // "no JSON" hides the real problem.
        throw HarnessJSONError.incompleteJSON
    }

    public static func decode<T: Decodable>(_ type: T.Type,
                                            from text: String) throws -> T {
        let json = try extract(from: text)
        do {
            return try JSONDecoder().decode(T.self, from: Data(json.utf8))
        } catch {
            throw HarnessJSONError.decoding("\(error)")
        }
    }
}

public enum HarnessJSONError: Error, Equatable, CustomStringConvertible {
    case noJSONObject
    case incompleteJSON
    case decoding(String)

    public var description: String {
        switch self {
        case .noJSONObject:
            return "the response contains no JSON object or array"
        case .incompleteJSON:
            return "the response started a JSON value but ended before it was "
                + "complete — the model likely hit its output-token limit"
        case .decoding(let message):
            return "the response JSON does not match the contract: \(message)"
        }
    }
}

// MARK: - Planner

public struct HarnessPlanResponse: Codable, Sendable, Equatable {
    public var plan: String?
    public var tasks: [HarnessTaskCardSeed]

    public init(plan: String? = nil, tasks: [HarnessTaskCardSeed]) {
        self.plan = plan
        self.tasks = tasks
    }

    public func cards() -> [HarnessTaskCard] {
        tasks.map { $0.card() }
    }

    /// The planner's task list, checked as a whole (ids, dependencies,
    /// budgets). Implementation refuses to start on an invalid plan.
    public func validatedCards() throws -> [HarnessTaskCard] {
        let cards = cards()
        try HarnessTaskCardValidator.validate(cards)
        return cards
    }
}

// MARK: - Reviewer

public enum HarnessReviewVerdictValue: String, Codable, Sendable {
    case approve
    case revise
}

public struct HarnessReviewVerdict: Codable, Sendable, Equatable {
    public var taskID: String
    public var verdict: HarnessReviewVerdictValue
    public var notes: String

    public init(taskID: String,
                verdict: HarnessReviewVerdictValue,
                notes: String) {
        self.taskID = taskID
        self.verdict = verdict
        self.notes = notes
    }
}

public struct HarnessReviewResponse: Codable, Sendable, Equatable {
    public var verdicts: [HarnessReviewVerdict]
    public var summary: String?

    public init(verdicts: [HarnessReviewVerdict], summary: String? = nil) {
        self.verdicts = verdicts
        self.summary = summary
    }

    public enum ValidationError: Error, Equatable, CustomStringConvertible {
        case duplicateTask(String)
        case unknownTask(String)
        case missingVerdicts([String])

        public var description: String {
            switch self {
            case .duplicateTask(let id): return "duplicate verdict for task \(id)"
            case .unknownTask(let id): return "verdict for unknown task \(id)"
            case .missingVerdicts(let ids):
                return "no verdict for: \(ids.joined(separator: ", "))"
            }
        }
    }

    /// A review must cover every task it was shown, exactly once, and no
    /// others. A partial review would leave tasks in limbo.
    public func validate(taskIDs: [String]) throws {
        let expected = Set(taskIDs)
        var seen = Set<String>()
        for verdict in verdicts {
            guard expected.contains(verdict.taskID) else {
                throw ValidationError.unknownTask(verdict.taskID)
            }
            guard seen.insert(verdict.taskID).inserted else {
                throw ValidationError.duplicateTask(verdict.taskID)
            }
        }
        let missing = taskIDs.filter { !seen.contains($0) }
        guard missing.isEmpty else {
            throw ValidationError.missingVerdicts(missing)
        }
    }
}

// MARK: - Orchestrator

public enum HarnessOrchestratorAction: String, Codable, Sendable, CaseIterable {
    case continueWork = "continue"
    case requeue
    case splitTask
    case addTask
    case stop
}

public struct HarnessOrchestratorResponse: Codable, Sendable, Equatable {
    public var action: HarnessOrchestratorAction
    public var taskID: String?
    public var reason: String
    public var task: HarnessTaskCardSeed?

    public init(action: HarnessOrchestratorAction,
                taskID: String? = nil,
                reason: String,
                task: HarnessTaskCardSeed? = nil) {
        self.action = action
        self.taskID = taskID
        self.reason = reason
        self.task = task
    }

    public enum ValidationError: Error, Equatable, CustomStringConvertible {
        case missingTaskID(HarnessOrchestratorAction)
        case missingTask

        public var description: String {
            switch self {
            case .missingTaskID(let action):
                return "action '\(action.rawValue)' needs a taskID"
            case .missingTask:
                return "splitTask/addTask need a task"
            }
        }
    }

    public func validate() throws {
        switch action {
        case .requeue:
            guard taskID != nil else { throw ValidationError.missingTaskID(action) }
        case .splitTask, .addTask:
            guard task != nil else { throw ValidationError.missingTask }
        case .continueWork, .stop:
            break
        }
    }
}

// MARK: - Coder output

/// One complete file the coder proposed. The format matches the app's chat
/// `finch-file` blocks so a harness run and a chat turn produce the same
/// review surface; the harness keeps its own copy of the parser until the two
/// are unified in the app.
public struct HarnessFileEdit: Codable, Sendable, Equatable, Identifiable {
    public var path: String
    public var content: String

    public var id: String { path }

    public init(path: String, content: String) {
        self.path = path
        self.content = content
    }
}

public enum HarnessFileEditParser {
    private static let tag = "finch-file"

    /// Closed `finch-file` blocks only: a block cut off by the token limit
    /// would otherwise write truncated files. The last block for a path wins,
    /// preserving the order in which winning paths first appeared.
    public static func edits(in text: String) -> [HarnessFileEdit] {
        let lines = text.components(separatedBy: "\n")
        var edits: [HarnessFileEdit] = []
        var index = 0
        while index < lines.count {
            guard let opening = fence(in: lines[index]),
                  let path = path(fromFenceInfo: opening.info) else {
                index += 1
                continue
            }
            var body: [String] = []
            var cursor = index + 1
            var closed = false
            while cursor < lines.count {
                if isClosingFence(lines[cursor],
                                  character: opening.character,
                                  count: opening.count) {
                    closed = true
                    break
                }
                body.append(lines[cursor])
                cursor += 1
            }
            guard closed else { break }
            edits.append(HarnessFileEdit(
                path: path,
                content: normalizedContent(body.joined(separator: "\n"))))
            index = cursor + 1
        }

        var result: [HarnessFileEdit] = []
        for edit in edits {
            if let existing = result.firstIndex(where: { $0.path == edit.path }) {
                result[existing] = edit
            } else {
                result.append(edit)
            }
        }
        return result
    }

    public static func path(fromFenceInfo info: String) -> String? {
        let trimmed = info.trimmingCharacters(in: .whitespaces)
        let lower = trimmed.lowercased()
        guard lower == tag || lower.hasPrefix(tag + " ")
                || lower.hasPrefix(tag + ":")
                || lower.hasPrefix(tag + "\t") else {
            return nil
        }
        var rest = trimmed.dropFirst(tag.count)
            .trimmingCharacters(in: .whitespaces)
        if rest.hasPrefix(":") {
            rest = rest.dropFirst().trimmingCharacters(in: .whitespaces)
        }
        if rest.lowercased().hasPrefix("path") {
            let afterPath = rest.dropFirst(4).trimmingCharacters(in: .whitespaces)
            if afterPath.hasPrefix("=") {
                rest = afterPath.dropFirst().trimmingCharacters(in: .whitespaces)
            }
        }
        let value: String
        if rest.hasPrefix("\"") {
            let remainder = rest.dropFirst()
            guard let end = remainder.firstIndex(of: "\"") else { return nil }
            value = String(remainder[..<end])
        } else if rest.hasPrefix("'") {
            let remainder = rest.dropFirst()
            guard let end = remainder.firstIndex(of: "'") else { return nil }
            value = String(remainder[..<end])
        } else {
            value = rest.split(whereSeparator: { $0 == " " || $0 == "\t" })
                .first.map(String.init) ?? ""
        }
        let path = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return path.isEmpty ? nil : path
    }

    private struct Fence {
        var character: Character
        var count: Int
        var info: String
    }

    private static func fence(in line: String) -> Fence? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard let first = trimmed.first,
              first == "`" || first == "~" else { return nil }
        let count = trimmed.prefix { $0 == first }.count
        guard count >= 3 else { return nil }
        let info = String(trimmed.dropFirst(count))
            .trimmingCharacters(in: .whitespaces)
        return Fence(character: first, count: count, info: info)
    }

    private static func isClosingFence(_ line: String,
                                       character: Character,
                                       count: Int) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return false }
        let run = trimmed.prefix { $0 == character }.count
        guard run >= count else { return false }
        return trimmed.dropFirst(run)
            .trimmingCharacters(in: .whitespaces).isEmpty
    }

    public static func normalizedContent(_ raw: String) -> String {
        var content = raw
        if content.hasPrefix("\n") { content.removeFirst() }
        if !content.isEmpty, !content.hasSuffix("\n") {
            content += "\n"
        }
        return content
    }
}

/// One environment repair the coder proposed. The harness asks the human
/// before running it; the command itself is not a file edit and is not
/// confined to the task card's file list.
public struct HarnessShellCommand: Codable, Sendable, Equatable, Identifiable {
    public var command: String

    public var id: String { command }

    public init(command: String) {
        self.command = command
    }
}

/// Closed `finch-run` blocks. A truncated command is dropped for the same
/// reason a truncated file is: half a command is worse than none.
public enum HarnessShellCommandParser {
    private static let tag = "finch-run"

    public static func commands(in text: String) -> [HarnessShellCommand] {
        let lines = text.components(separatedBy: "\n")
        var commands: [HarnessShellCommand] = []
        var index = 0
        while index < lines.count {
            guard let opening = fence(in: lines[index]),
                  isRunFence(opening.info) else {
                index += 1
                continue
            }
            var body: [String] = []
            var cursor = index + 1
            var closed = false
            while cursor < lines.count {
                if isClosingFence(lines[cursor],
                                  character: opening.character,
                                  count: opening.count) {
                    closed = true
                    break
                }
                body.append(lines[cursor])
                cursor += 1
            }
            guard closed else { break }
            let command = body.joined(separator: "\n")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !command.isEmpty,
               !commands.contains(where: { $0.command == command }) {
                commands.append(HarnessShellCommand(command: command))
            }
            index = cursor + 1
        }
        return commands
    }

    private static func isRunFence(_ info: String) -> Bool {
        let trimmed = info.trimmingCharacters(in: .whitespaces).lowercased()
        return trimmed == tag
            || trimmed.hasPrefix(tag + " ")
            || trimmed.hasPrefix(tag + ":")
            || trimmed.hasPrefix(tag + "\t")
    }

    private struct Fence {
        var character: Character
        var count: Int
        var info: String
    }

    private static func fence(in line: String) -> Fence? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard let first = trimmed.first,
              first == "`" || first == "~" else { return nil }
        let count = trimmed.prefix { $0 == first }.count
        guard count >= 3 else { return nil }
        let info = String(trimmed.dropFirst(count))
            .trimmingCharacters(in: .whitespaces)
        return Fence(character: first, count: count, info: info)
    }

    private static func isClosingFence(_ line: String,
                                       character: Character,
                                       count: Int) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return false }
        let run = trimmed.prefix { $0 == character }.count
        guard run >= count else { return false }
        return trimmed.dropFirst(run)
            .trimmingCharacters(in: .whitespaces).isEmpty
    }
}
