import Foundation
import Testing
@testable import FinchMoEAppCore

@Suite struct CodeAttachmentStoreTests {
    @Test func savesReadsAndRemovesImages() throws {
        let directory = try temporaryDirectory()
        let store = CodeAttachmentStore(directory: directory)
        let relative = "session/message/image.jpg"
        let data = Data([1, 2, 3, 4])

        try store.save(data, relativePath: relative)
        #expect(store.data(relativePath: relative) == data)

        store.remove(relativePath: relative)
        #expect(store.data(relativePath: relative) == nil)
    }

    @Test func refusesPathsOutsideItsDirectory() throws {
        let directory = try temporaryDirectory()
        let store = CodeAttachmentStore(directory: directory)

        #expect(throws: Error.self) {
            try store.save(Data([1]), relativePath: "../escape.jpg")
        }
        #expect(store.data(relativePath: "/etc/passwd") == nil)
    }

    @Test func removingASessionRemovesItsSubtree() throws {
        let directory = try temporaryDirectory()
        let store = CodeAttachmentStore(directory: directory)
        let relative = "session/message/image.jpg"
        try store.save(Data([1]), relativePath: relative)

        store.removeDirectory(relativePath: "session")
        #expect(store.data(relativePath: relative) == nil)
    }

    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(
                "CodeAttachmentStoreTests-\(UUID().uuidString)",
                isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        return directory
    }
}
