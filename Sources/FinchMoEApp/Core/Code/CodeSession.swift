import Foundation

/// One prose turn in a Code conversation. Tool calls will add their own
/// transcript entry type later; keeping this type separate from the Chat
/// archive means tool history cannot corrupt a chat session.
public struct CodeMessage: Identifiable, Codable, Equatable, Sendable {
    public var id: UUID
    public var role: ChatRole
    /// What the transcript shows.
    public var text: String
    /// What was sent to the model when it differs from `text` (the workspace
    /// context prepended to a user turn). Optional so older archives decode.
    public var modelText: String?
    public var createdAt: Date
    public var isComplete: Bool
    public var failureText: String?
    /// True when the engine stopped this reply at the output-token limit
    /// instead of end of turn. The text is incomplete and can be continued.
    public var hitOutputLimit: Bool?
    /// Images attached to a user turn, stored in `code-attachments`.
    public var attachments: [ChatImageAttachment]?
    /// Text documents attached to a user turn.
    public var documents: [ChatDocumentAttachment]?
    /// Results of commands the model proposed and the user approved, stored
    /// as a synthetic user turn between assistant replies.
    public var commandResults: [CodeCommandResult]?

    public init(id: UUID = UUID(),
                role: ChatRole,
                text: String,
                modelText: String? = nil,
                createdAt: Date = Date(),
                isComplete: Bool = true,
                failureText: String? = nil,
                hitOutputLimit: Bool? = nil,
                attachments: [ChatImageAttachment]? = nil,
                documents: [ChatDocumentAttachment]? = nil,
                commandResults: [CodeCommandResult]? = nil) {
        self.id = id
        self.role = role
        self.text = text
        self.modelText = modelText
        self.createdAt = createdAt
        self.isComplete = isComplete
        self.failureText = failureText
        self.hitOutputLimit = hitOutputLimit
        self.attachments = attachments
        self.documents = documents
        self.commandResults = commandResults
    }

    /// The value type the existing chat bubble understands.
    public var chatMessage: ChatMessage {
        ChatMessage(id: id, role: role, text: text,
                    createdAt: createdAt, isComplete: isComplete,
                    failureText: failureText,
                    attachments: attachments,
                    documents: documents)
    }

    public var isReplayable: Bool {
        isComplete && failureText == nil
            && (!(modelText ?? text).isEmpty
                || !(attachments?.isEmpty ?? true)
                || !(documents?.isEmpty ?? true))
    }
}

/// One persistent Code conversation, tied to a workspace folder.
public struct CodeSession: Identifiable, Codable, Equatable, Sendable {
    public static let untitledTitle = "New Code Session"
    public static let titleCharacterLimit = 44

    public var id: UUID
    public var title: String
    public var createdAt: Date
    public var updatedAt: Date
    public var workspacePath: String?
    /// Security-scoped bookmark for the workspace. Harmless while the Mac app
    /// is unsandboxed, required if it is ever sandboxed.
    public var workspaceBookmark: Data?
    public var messages: [CodeMessage]

    public init(id: UUID = UUID(),
                title: String = "",
                createdAt: Date = Date(),
                updatedAt: Date = Date(),
                workspacePath: String? = nil,
                workspaceBookmark: Data? = nil,
                messages: [CodeMessage] = []) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.workspacePath = workspacePath
        self.workspaceBookmark = workspaceBookmark
        self.messages = messages
    }

    public var hasMessages: Bool { !messages.isEmpty }

    public var isUntitled: Bool {
        title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    public var displayTitle: String {
        isUntitled ? Self.derivedTitle(from: messages) : title
    }

    public var lastUserMessage: CodeMessage? {
        messages.last { $0.role == .user }
    }

    public var lastAssistantMessage: CodeMessage? {
        messages.last { $0.role == .assistant }
    }

    public var replayableMessages: [CodeMessage] {
        messages.filter(\.isReplayable)
    }

    public mutating func append(_ message: CodeMessage) {
        messages.append(message)
        updatedAt = message.createdAt
    }

    public mutating func removeAllMessages() {
        messages.removeAll()
        updatedAt = Date()
    }

    public static func derivedTitle(from messages: [CodeMessage]) -> String {
        guard let first = messages.first(where: { $0.role == .user }) else {
            return untitledTitle
        }
        guard let line = first.text
            .split(whereSeparator: \.isNewline)
            .map({ $0.trimmingCharacters(in: .whitespaces) })
            .first(where: { !$0.isEmpty })
        else { return untitledTitle }
        let collapsed = line.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        guard collapsed.count > titleCharacterLimit else { return collapsed }
        let clipped = collapsed.prefix(titleCharacterLimit)
            .trimmingCharacters(in: .whitespaces)
        return clipped + "\u{2026}"
    }
}

public struct CodeSessionArchive: Codable, Equatable, Sendable {
    public static let currentVersion = 1

    public var version: Int
    public var sessions: [CodeSession]
    public var activeSessionID: UUID?

    public init(version: Int = currentVersion,
                sessions: [CodeSession] = [],
                activeSessionID: UUID? = nil) {
        self.version = version
        self.sessions = sessions
        self.activeSessionID = activeSessionID
    }
}
