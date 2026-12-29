import Foundation
import Testing
@testable import FinchMoEAppCore

@Suite struct AppModelSelectionStoreTests {
    @Test func roundTripsPresetSelectionAndDownloadRoot() throws {
        let name = "AppModelSelectionStoreTests-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: name))
        defer { defaults.removePersistentDomain(forName: name) }

        let selection = AppModelSelectionSnapshot(
            path: "/tmp/Qwen3.6-35B-A3B-3bit.finch",
            choice: .qwen3_6_3bit,
            customDownloadRoot: "/Volumes/Models",
            isLocal: false)
        AppModelSelectionStore.save(selection, defaults: defaults)

        #expect(AppModelSelectionStore.load(defaults: defaults) == selection)
    }

    @Test func roundTripsLocalSelectionWithoutDownloadRoot() throws {
        let name = "AppModelSelectionStoreTests-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: name))
        defer { defaults.removePersistentDomain(forName: name) }

        let selection = AppModelSelectionSnapshot(
            path: "/tmp/custom-model.finch",
            choice: nil,
            customDownloadRoot: nil,
            isLocal: true)
        AppModelSelectionStore.save(selection, defaults: defaults)

        #expect(AppModelSelectionStore.load(defaults: defaults) == selection)
    }

    @Test func clearingRemovesTheStoredSelection() throws {
        let name = "AppModelSelectionStoreTests-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: name))
        defer { defaults.removePersistentDomain(forName: name) }

        AppModelSelectionStore.save(AppModelSelectionSnapshot(
            path: "/tmp/model.finch", choice: .qwen3_6,
            customDownloadRoot: nil, isLocal: false), defaults: defaults)
        AppModelSelectionStore.save(nil, defaults: defaults)

        #expect(AppModelSelectionStore.load(defaults: defaults) == nil)
    }

    @MainActor
    @Test func changingDownloadFolderReselectsThePreset() throws {
        let appModel = AppModel(client: MockInferenceClient())
        appModel.setModelChoice(.qwen3_6_3bit)

        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("AppModelDownload-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        appModel.setModelDownloadFolder(root)

        let destination = URL(fileURLWithPath: appModel.modelPathText,
                              isDirectory: true)
        #expect(destination.deletingLastPathComponent().standardizedFileURL
                == root.standardizedFileURL)
        #expect(destination.lastPathComponent
                == AppModelChoice.qwen3_6_3bit.installName)
        #expect(appModel.customModelDownloadRoot?.standardizedFileURL
                == root.standardizedFileURL)
        #expect(appModel.selectedModelChoice == .qwen3_6_3bit)
        #expect(!appModel.isLocalModelSelection)
    }
}
