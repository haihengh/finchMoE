import Foundation
import Testing
@testable import FinchMoEAppCore

@Suite struct ToolPreferencesTests {
    @Test func registryFiltersByMode() {
        let registry = ToolRegistry.builtIn
        let chatIDs = Set(registry.descriptors(for: .chat).map(\.id))
        let codeIDs = Set(registry.descriptors(for: .code).map(\.id))

        #expect(chatIDs.contains("web.search"))
        #expect(chatIDs.contains("chart.render"))
        #expect(!chatIDs.contains("fs.read"))
        #expect(codeIDs.contains("fs.read"))
        #expect(codeIDs.contains("render.3d"))
        #expect(codeIDs.contains("chart.render"))
        #expect(!registry.descriptors(for: .code).isEmpty)
        #expect(registry.executableTools(for: .code,
                                         enabledIDs: ["fs.read"]).isEmpty)
    }

    @Test func preferencesPersistPerModeAndTool() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ToolPreferencesTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        let store = ToolPreferencesStore(
            fileURL: directory.appendingPathComponent("tools.json"))

        var preferences = ToolPreferences()
        preferences.setEnabled("web.search", mode: .chat, true)
        preferences.setEnabled("web.search", mode: .code, false)
        preferences.setApproval(.automatic, for: "web.search")
        try store.save(preferences)

        let loaded = try #require(store.load())
        #expect(loaded.isEnabled("web.search", mode: .chat))
        #expect(!loaded.isEnabled("web.search", mode: .code))
        #expect(loaded.approval["web.search"] == .automatic)
    }

    @Test func unknownApprovalValuesFallBackToTheDescriptor() throws {
        let descriptor = try #require(
            ToolRegistry.builtIn.descriptor(named: "web.search"))
        let preferences = ToolPreferences()
        #expect(preferences.approval(for: descriptor.id,
                                     descriptor: descriptor)
                == descriptor.defaultApproval)

        let data = try JSONEncoder().encode(preferences)
        var object = try #require(
            JSONSerialization.jsonObject(with: data) as? [String: Any])
        object["approval"] = ["web.search": "future-policy"]
        let decoded = try JSONDecoder().decode(
            ToolPreferences.self,
            from: JSONSerialization.data(withJSONObject: object))
        #expect(decoded.approval(for: descriptor.id,
                                 descriptor: descriptor)
                == descriptor.defaultApproval)
    }

    @MainActor
    @Test func modelSavesTogglesImmediately() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ToolModelTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        let store = ToolPreferencesStore(
            fileURL: directory.appendingPathComponent("tools.json"))
        let model = ToolPreferencesModel(store: store)

        model.setEnabled("fs.read", mode: .code, true)
        #expect(model.isEnabled("fs.read", mode: .code))
        #expect(store.load()?.isEnabled("fs.read", mode: .code) == true)
        #expect(!model.isExecutionEnabled)
    }
}
