import Testing
import Foundation
@testable import FinchCodeHarness

@Suite struct HarnessArtifactStoreTests {
    private func makeDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("FinchCodeHarnessTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: url, withIntermediateDirectories: true)
        return url
    }

    @Test func artifactNamesAndPathsAreConfined() {
        for name in ["a/b", "..", ".", "", "sp ace", "a\\b"] {
            #expect(throws: HarnessArtifactError.self) {
                try HarnessArtifactStore.validateName(name)
            }
        }
        for path in ["/etc/passwd", "a//b", "a/../b", "", "a/./b"] {
            #expect(throws: HarnessArtifactError.self) {
                try HarnessArtifactStore.validateRelativePath(path)
            }
        }
        for path in ["vision/vision.md", "tasks/0001.md", "a/b-c_d.e"] {
            #expect(throws: Never.self) {
                try HarnessArtifactStore.validateRelativePath(path)
            }
        }
    }

    @Test func writeReadAndListRoundTrip() throws {
        let root = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = HarnessArtifactStore(root: root)

        let relative = try store.write(kind: .vision,
                                       name: "vision.md",
                                       contents: "# Vision\n")
        #expect(relative == "vision/vision.md")
        #expect(try store.read(relative) == "# Vision\n")
        #expect(try store.exists(relative))
        #expect(store.list() == ["vision/vision.md"])

        // A second write replaces the file, not the list order.
        try store.write(kind: .vision, name: "vision.md", contents: "# Vision 2\n")
        #expect(try store.read(relative) == "# Vision 2\n")
        #expect(store.list().count == 1)

        #expect(throws: HarnessArtifactError.missing("vision/nope.md")) {
            _ = try store.read("vision/nope.md")
        }
    }

    @Test func theProjectStateRoundTrips() throws {
        let root = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = HarnessProjectStore(root: root)

        let date = Date(timeIntervalSince1970: 1_700_000_000)
        var project = HarnessFixtures.project(stage: .plan, tasks: [
            HarnessFixtures.task("0001", status: .ready),
            HarnessFixtures.task("0002", dependsOn: ["0001"]),
        ], date: date)
        project.createdAt = date
        project.updatedAt = date
        project.approvedGates = [.vision, .conceptChoice]
        try store.save(project)

        let loaded = try store.load()
        #expect(loaded == project)
        #expect(store.exists())
    }

    @Test func savingCreatesTheHarnessDirectory() throws {
        let root = try makeDirectory()
            .appendingPathComponent("nested/harness", isDirectory: true)
        defer {
            try? FileManager.default.removeItem(
                at: root.deletingLastPathComponent().deletingLastPathComponent())
        }
        let store = HarnessProjectStore(root: root)
        try store.save(HarnessFixtures.project())
        #expect(store.exists())
    }
}
