import FinchMoE
import Foundation

public enum ToolMode: String, Codable, CaseIterable, Sendable, Identifiable {
    case chat
    case code

    public var id: String { rawValue }
    public var title: String { self == .chat ? "Chat" : "Code" }
}

/// A tool can carry more than one risk (a 3D renderer writes an artifact and
/// may use the GPU; a search tool uses the network). An option set keeps the
/// UI honest without a combinatorial enum.
public struct ToolRisk: OptionSet, Hashable, Sendable {
    public let rawValue: Int

    public init(rawValue: Int) {
        self.rawValue = rawValue
    }

    public static let readOnly = ToolRisk(rawValue: 1 << 0)
    public static let network = ToolRisk(rawValue: 1 << 1)
    public static let writesFiles = ToolRisk(rawValue: 1 << 2)
    public static let executesCommands = ToolRisk(rawValue: 1 << 3)
    public static let renders = ToolRisk(rawValue: 1 << 4)

    public var labels: [String] {
        var result: [String] = []
        if contains(.readOnly) { result.append("Read-only") }
        if contains(.network) { result.append("Network") }
        if contains(.writesFiles) { result.append("Writes files") }
        if contains(.executesCommands) { result.append("Runs commands") }
        if contains(.renders) { result.append("Renders") }
        return result
    }
}

public enum ToolApprovalPolicy: String, Codable, CaseIterable, Sendable, Identifiable {
    case automatic
    case askEachTime
    case blocked

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .automatic: return "Automatic"
        case .askEachTime: return "Ask each time"
        case .blocked: return "Blocked"
        }
    }
}

public enum ToolAvailability: Equatable, Sendable {
    case available
    case planned
    case unavailable(String)

    public var label: String {
        switch self {
        case .available: return "Available"
        case .planned: return "Planned"
        case .unavailable(let reason): return reason
        }
    }

    public var isAvailable: Bool {
        if case .available = self { return true }
        return false
    }
}

public struct ToolDescriptor: Identifiable, Equatable, Sendable {
    public var id: String
    public var displayName: String
    public var summary: String
    public var systemImage: String
    public var modes: Set<ToolMode>
    public var risks: ToolRisk
    public var defaultApproval: ToolApprovalPolicy
    public var availability: ToolAvailability
    /// JSON Schema object handed to the model when the tool is enabled.
    public var parameters: JSONValue

    public init(id: String,
                displayName: String,
                summary: String,
                systemImage: String,
                modes: Set<ToolMode>,
                risks: ToolRisk,
                defaultApproval: ToolApprovalPolicy,
                availability: ToolAvailability = .planned,
                parameters: JSONValue = .object([
                    "type": .string("object"),
                    "properties": .object([:]),
                ])) {
        self.id = id
        self.displayName = displayName
        self.summary = summary
        self.systemImage = systemImage
        self.modes = modes
        self.risks = risks
        self.defaultApproval = defaultApproval
        self.availability = availability
        self.parameters = parameters
    }
}

public struct ToolCall: Identifiable, Equatable, Sendable {
    public var id: String
    public var name: String
    public var argumentsJSON: String

    public init(id: String, name: String, argumentsJSON: String) {
        self.id = id
        self.name = name
        self.argumentsJSON = argumentsJSON
    }
}

public struct ToolResult: Equatable, Sendable {
    public var content: String
    public var isError: Bool

    public init(content: String, isError: Bool = false) {
        self.content = content
        self.isError = isError
    }
}

public struct ToolExecutionContext: Sendable {
    public var mode: ToolMode
    public var workspaceURL: URL?
    public var sessionID: UUID?

    public init(mode: ToolMode, workspaceURL: URL? = nil,
                sessionID: UUID? = nil) {
        self.mode = mode
        self.workspaceURL = workspaceURL
        self.sessionID = sessionID
    }
}

public enum ToolError: Error, Equatable, LocalizedError, Sendable {
    case unavailable(String)
    case outsideWorkspace
    case invalidArguments(String)
    case executionFailed(String)

    public var errorDescription: String? {
        switch self {
        case .unavailable(let reason): return reason
        case .outsideWorkspace: return "The tool tried to leave the workspace."
        case .invalidArguments(let reason): return reason
        case .executionFailed(let reason): return reason
        }
    }
}

/// The extension point for native tools. A tool supplies its descriptor and
/// schema, then executes a model-provided call. The agent loop and the Settings
/// UI only know this protocol, so adding web search or a 3D renderer does not
/// require changing either.
public protocol FinchTool: Sendable {
    var descriptor: ToolDescriptor { get }
    func execute(_ call: ToolCall,
                 context: ToolExecutionContext) async throws -> ToolResult
}
