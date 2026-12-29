import Foundation
import Observation

public struct ToolPreferences: Codable, Equatable, Sendable {
    public static let currentVersion = 1

    public var version: Int
    /// tool ID -> mode raw value -> enabled.
    public var enabled: [String: [String: Bool]]
    /// tool ID -> approval override.
    public var approval: [String: ToolApprovalPolicy]

    public init(version: Int = currentVersion,
                enabled: [String: [String: Bool]] = [:],
                approval: [String: ToolApprovalPolicy] = [:]) {
        self.version = version
        self.enabled = enabled
        self.approval = approval
    }

    private enum CodingKeys: String, CodingKey {
        case version, enabled, approval
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        version = try container.decodeIfPresent(
            Int.self, forKey: .version) ?? Self.currentVersion
        enabled = try container.decodeIfPresent(
            [String: [String: Bool]].self, forKey: .enabled) ?? [:]
        let rawApproval = try container.decodeIfPresent(
            [String: String].self, forKey: .approval) ?? [:]
        approval = rawApproval.compactMapValues(ToolApprovalPolicy.init(rawValue:))
    }

    public func isEnabled(_ toolID: String, mode: ToolMode) -> Bool {
        enabled[toolID]?[mode.rawValue] ?? false
    }

    public mutating func setEnabled(_ toolID: String, mode: ToolMode,
                                    _ value: Bool) {
        var modes = enabled[toolID] ?? [:]
        modes[mode.rawValue] = value
        enabled[toolID] = modes
    }

    public func approval(for toolID: String,
                         descriptor: ToolDescriptor) -> ToolApprovalPolicy {
        approval[toolID] ?? descriptor.defaultApproval
    }

    public mutating func setApproval(_ policy: ToolApprovalPolicy,
                                     for toolID: String) {
        approval[toolID] = policy
    }
}

public struct ToolPreferencesStore: Sendable {
    public static let fileName = "tool-preferences.json"

    public let fileURL: URL

    public init(fileURL: URL) {
        self.fileURL = fileURL
    }

    public static func defaultFileURL(
        fileManager: FileManager = .default
    ) -> URL {
        ChatSessionFileStore.defaultFileURL(fileManager: fileManager)
            .deletingLastPathComponent()
            .appendingPathComponent(fileName, isDirectory: false)
    }

    public func load() -> ToolPreferences? {
        guard let data = try? Data(contentsOf: fileURL) else { return nil }
        guard let preferences = try? JSONDecoder().decode(
            ToolPreferences.self, from: data) else { return nil }
        guard preferences.version == ToolPreferences.currentVersion else {
            return nil
        }
        return preferences
    }

    public func save(_ preferences: ToolPreferences) throws {
        try FileManager.default.createDirectory(
            at: fileURL.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        var data = try encoder.encode(preferences)
        data.append(0x0A)
        try data.write(to: fileURL, options: .atomic)
    }
}

@MainActor
@Observable
public final class ToolPreferencesModel {
    public let registry: ToolRegistry
    public private(set) var preferences: ToolPreferences
    private let store: ToolPreferencesStore?

    public init(registry: ToolRegistry = .builtIn,
                store: ToolPreferencesStore? = nil,
                preferences: ToolPreferences? = nil) {
        self.registry = registry
        self.store = store
        self.preferences = preferences ?? store?.load() ?? ToolPreferences()
    }

    public func descriptors(for mode: ToolMode) -> [ToolDescriptor] {
        registry.descriptors(for: mode)
    }

    public func isEnabled(_ toolID: String, mode: ToolMode) -> Bool {
        preferences.isEnabled(toolID, mode: mode)
    }

    public func setEnabled(_ toolID: String, mode: ToolMode, _ value: Bool) {
        preferences.setEnabled(toolID, mode: mode, value)
        persist()
    }

    public func approval(for descriptor: ToolDescriptor) -> ToolApprovalPolicy {
        preferences.approval(for: descriptor.id, descriptor: descriptor)
    }

    public func setApproval(_ policy: ToolApprovalPolicy,
                            for descriptor: ToolDescriptor) {
        preferences.setApproval(policy, for: descriptor.id)
        persist()
    }

    /// This build registers descriptors only. Phase 2 flips this when the
    /// agent loop and native tool calling land.
    public var isExecutionEnabled: Bool { false }

    private func persist() {
        guard let store else { return }
        try? store.save(preferences)
    }
}
