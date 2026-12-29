import FinchMoE
import Foundation

public struct ToolRegistry: Sendable {
    public let descriptors: [ToolDescriptor]
    private let executors: [String: any FinchTool]

    public init(descriptors: [ToolDescriptor],
                tools: [any FinchTool] = []) {
        self.descriptors = descriptors
        var executors: [String: any FinchTool] = [:]
        for tool in tools {
            executors[tool.descriptor.id] = tool
        }
        self.executors = executors
    }

    public static let builtIn = ToolRegistry(
        descriptors: BuiltInToolCatalog.descriptors)

    public func descriptors(for mode: ToolMode) -> [ToolDescriptor] {
        descriptors
            .filter { $0.modes.contains(mode) }
            .sorted { $0.displayName.localizedStandardCompare($1.displayName)
                == .orderedAscending }
    }

    public func descriptor(named id: String) -> ToolDescriptor? {
        descriptors.first { $0.id == id }
    }

    public func tool(named id: String) -> (any FinchTool)? {
        executors[id]
    }

    /// The tools the agent loop may execute for a mode and user selection.
    /// Phase 1 registers descriptors only, so this returns no tools.
    public func executableTools(for mode: ToolMode,
                                enabledIDs: Set<String>) -> [any FinchTool] {
        descriptors(for: mode).compactMap { descriptor in
            guard descriptor.availability.isAvailable,
                  enabledIDs.contains(descriptor.id) else { return nil }
            return executors[descriptor.id]
        }
    }
}

/// The Phase-1 catalog. Everything is marked planned: the descriptors, JSON
/// schemas, modes, risks, and approval defaults are the contract the Phase-2
/// executors will implement. No tool is sent to the model yet.
public enum BuiltInToolCatalog {
    public static let descriptors: [ToolDescriptor] = [
        ToolDescriptor(
            id: "fs.list",
            displayName: "List files",
            summary: "List the entries in a workspace folder.",
            systemImage: "folder",
            modes: [.code],
            risks: .readOnly,
            defaultApproval: .automatic,
            parameters: objectSchema(
                properties: [
                    "path": stringSchema("Workspace-relative folder (empty for the root)."),
                ],
                required: [])),
        ToolDescriptor(
            id: "fs.read",
            displayName: "Read file",
            summary: "Read a UTF-8 text file from the workspace.",
            systemImage: "doc.text",
            modes: [.code],
            risks: .readOnly,
            defaultApproval: .automatic,
            parameters: objectSchema(
                properties: [
                    "path": stringSchema("Workspace-relative file path."),
                    "start_line": integerSchema("Optional first line, 1-based."),
                    "end_line": integerSchema("Optional last line, inclusive."),
                ],
                required: ["path"])),
        ToolDescriptor(
            id: "fs.write",
            displayName: "Write file",
            summary: "Create or replace a text file in the workspace.",
            systemImage: "square.and.pencil",
            modes: [.code],
            risks: .writesFiles,
            defaultApproval: .askEachTime,
            parameters: objectSchema(
                properties: [
                    "path": stringSchema("Workspace-relative file path."),
                    "content": stringSchema("Full file contents."),
                ],
                required: ["path", "content"])),
        ToolDescriptor(
            id: "fs.edit",
            displayName: "Edit file",
            summary: "Replace an exact text fragment in a workspace file.",
            systemImage: "pencil.and.outline",
            modes: [.code],
            risks: .writesFiles,
            defaultApproval: .askEachTime,
            parameters: objectSchema(
                properties: [
                    "path": stringSchema("Workspace-relative file path."),
                    "old_text": stringSchema("Exact text to replace."),
                    "new_text": stringSchema("Replacement text."),
                ],
                required: ["path", "old_text", "new_text"])),
        ToolDescriptor(
            id: "shell.run",
            displayName: "Run command",
            summary: "Run a command in the workspace and return its output.",
            systemImage: "terminal",
            modes: [.code],
            risks: .executesCommands,
            defaultApproval: .askEachTime,
            parameters: objectSchema(
                properties: [
                    "command": stringSchema("Command line to run."),
                    "timeout_seconds": integerSchema("Optional timeout, up to 120."),
                ],
                required: ["command"])),
        ToolDescriptor(
            id: "web.search",
            displayName: "Web search",
            summary: "Search the internet and return short snippets with URLs.",
            systemImage: "globe",
            modes: [.chat, .code],
            risks: .network,
            defaultApproval: .askEachTime,
            parameters: objectSchema(
                properties: [
                    "query": stringSchema("Search query."),
                    "max_results": integerSchema("Optional result count, 1-10."),
                ],
                required: ["query"])),
        ToolDescriptor(
            id: "chart.render",
            displayName: "Render chart",
            summary: "Render a chart from a JSON specification inline in Chat or Code.",
            systemImage: "chart.xyaxis.line",
            modes: [.chat, .code],
            risks: [.renders, .writesFiles],
            defaultApproval: .askEachTime,
            parameters: objectSchema(
                properties: [
                    "spec": stringSchema(
                        "JSON chart spec with type, title, xLabel, yLabel, and series points."),
                ],
                required: ["spec"])),
        ToolDescriptor(
            id: "render.3d",
            displayName: "3D render",
            summary: "Render a 3D scene or preview an artifact in the workspace.",
            systemImage: "cube.transparent",
            modes: [.code],
            risks: [.writesFiles, .renders],
            defaultApproval: .askEachTime,
            parameters: objectSchema(
                properties: [
                    "scene": stringSchema("Scene description or source."),
                    "format": stringSchema("Output format, such as png or usdz."),
                ],
                required: ["scene"])),
    ]

    private static func objectSchema(properties: [String: JSONValue],
                                     required: [String]) -> JSONValue {
        .object([
            "type": .string("object"),
            "properties": .object(properties),
            "required": .array(required.map { .string($0) }),
        ])
    }

    private static func stringSchema(_ description: String) -> JSONValue {
        .object([
            "type": .string("string"),
            "description": .string(description),
        ])
    }

    private static func integerSchema(_ description: String) -> JSONValue {
        .object([
            "type": .string("integer"),
            "description": .string(description),
        ])
    }
}
