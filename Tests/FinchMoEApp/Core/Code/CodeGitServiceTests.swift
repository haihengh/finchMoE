#if canImport(AppKit)
import Foundation
import Testing
@testable import FinchMoEAppCore

@Suite struct CodeGitServiceTests {
    @Test func includesTrackedAndUntrackedChanges() async throws {
        let root = try makeRepository()
        try "one\nmodified\n".write(
            to: root.appendingPathComponent("tracked.txt"),
            atomically: true, encoding: .utf8)
        try "brand new\n".write(
            to: root.appendingPathComponent("new.txt"),
            atomically: true, encoding: .utf8)

        let result = await CodeGitService().diff(workspace: root)
        #expect(result.isRepository)
        #expect(result.error == nil)
        #expect(result.text.contains("tracked.txt"))
        #expect(result.text.contains("new.txt"))
        #expect(result.text.contains("+brand new"))
    }

    @Test func worksFromASubdirectoryOfTheRepository() async throws {
        let root = try makeRepository()
        let sub = root.appendingPathComponent("sub", isDirectory: true)
        try FileManager.default.createDirectory(
            at: sub, withIntermediateDirectories: true)
        try "inside\n".write(to: sub.appendingPathComponent("a.txt"),
                             atomically: true, encoding: .utf8)
        try git(["add", "."], in: root)
        try git(["commit", "-m", "sub"], in: root)

        try "inside\nchanged\n".write(
            to: sub.appendingPathComponent("a.txt"),
            atomically: true, encoding: .utf8)
        try "new\n".write(to: sub.appendingPathComponent("b.txt"),
                          atomically: true, encoding: .utf8)
        // A change outside the chosen workspace must not leak in.
        try "outside\n".write(
            to: root.appendingPathComponent("root-new.txt"),
            atomically: true, encoding: .utf8)

        let result = await CodeGitService().diff(workspace: sub)
        #expect(result.isRepository)
        #expect(result.text.contains("a.txt"))
        #expect(result.text.contains("b.txt"))
        #expect(!result.text.contains("root-new.txt"))
    }

    @Test func aCleanRepositoryHasNoDiff() async throws {
        let root = try makeRepository()
        let result = await CodeGitService().diff(workspace: root)
        #expect(result.isRepository)
        #expect(result.error == nil)
        #expect(result.text.trimmingCharacters(
            in: .whitespacesAndNewlines).isEmpty)
    }

    @Test func aPlainFolderIsNotARepository() async throws {
        let directory = try temporaryDirectory()
        let result = await CodeGitService().diff(workspace: directory)
        #expect(!result.isRepository)
        #expect(result.text.isEmpty)
    }

    private func makeRepository() throws -> URL {
        let root = try temporaryDirectory()
        try git(["init", "-q"], in: root)
        try git(["config", "user.email", "test@example.com"], in: root)
        try git(["config", "user.name", "Finch Test"], in: root)
        try "one\n".write(to: root.appendingPathComponent("tracked.txt"),
                          atomically: true, encoding: .utf8)
        try git(["add", "."], in: root)
        try git(["commit", "-q", "-m", "initial"], in: root)
        return root
    }

    private func git(_ arguments: [String], in directory: URL) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/git")
        process.arguments = arguments
        process.currentDirectoryURL = directory
        process.standardOutput = Pipe()
        process.standardError = Pipe()
        try process.run()
        process.waitUntilExit()
        #expect(process.terminationStatus == 0)
    }

    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("CodeGitServiceTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        return directory
    }
}
#endif
