import Testing
import Foundation
@testable import FinchCodeHarness
@testable import FinchHarnessRunner

@Suite struct HarnessWorkspaceTests {
    private func makeRoot() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("HarnessWorkspaceTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(at: root,
                                                withIntermediateDirectories: true)
        return root
    }

    @Test func pathsStayInsideTheWorkspace() {
        let workspace = HarnessWorkspace(root: URL(fileURLWithPath: "/tmp/ws"))
        #expect(throws: HarnessWorkspace.PathError.empty) {
            _ = try workspace.resolve("")
        }
        #expect(throws: HarnessWorkspace.PathError.absolute("/etc/passwd")) {
            _ = try workspace.resolve("/etc/passwd")
        }
        #expect(throws: HarnessWorkspace.PathError.self) {
            _ = try workspace.resolve("../outside.txt")
        }
        #expect(throws: Never.self) {
            _ = try workspace.resolve("Sources/App/File.swift")
        }
    }

    @Test func readsWritesAndExcerpts() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let workspace = HarnessWorkspace(root: root)

        #expect(try workspace.read("a.txt") == nil)
        try workspace.write("Sources/a.swift", contents: "struct A {}\n")
        #expect(try workspace.read("Sources/a.swift") == "struct A {}\n")
        #expect(workspace.exists("Sources/a.swift"))
        #expect(workspace.missingFiles(among: ["Sources/a.swift", "Sources/b.swift"])
            == ["Sources/b.swift"])

        let excerpts = try workspace.excerpts(for: ["Sources/a.swift", "Sources/b.swift"])
        #expect(excerpts.map(\.path) == ["Sources/a.swift"])
        #expect(excerpts.first?.content == "struct A {}\n")
    }

    @Test func oversizedFilesAreRefused() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let workspace = HarnessWorkspace(root: root, maximumReadBytes: 8)
        try workspace.write("big.txt", contents: String(repeating: "x", count: 16))
        #expect(throws: HarnessWorkspace.PathError.self) {
            _ = try workspace.read("big.txt")
        }
    }
}

@Suite struct HarnessVerifierTests {
    private func makeWorkspace() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("HarnessVerifierTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(at: root,
                                                withIntermediateDirectories: true)
        return root
    }

    @Test func aPassingCommandReportsZero() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let verifier = HarnessVerifier(workspace: root)
        let result = try verifier.run("echo ok")
        #expect(result.passed)
        #expect(result.exitCode == 0)
        #expect(result.output.contains("ok"))
    }

    @Test func aFailingCommandReportsItsExitAndOutput() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let verifier = HarnessVerifier(workspace: root)
        let result = try verifier.run("echo failing >&2; exit 3")
        #expect(!result.passed)
        #expect(result.exitCode == 3)
        #expect(result.output.contains("failing"))
    }

    @Test func commandsRunInTheWorkspace() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try "hello".write(to: root.appendingPathComponent("data.txt"),
                          atomically: true, encoding: .utf8)
        let verifier = HarnessVerifier(workspace: root)
        let result = try verifier.run("test -s data.txt")
        #expect(result.passed)
    }

    @Test func theOutputTailIsBounded() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let verifier = HarnessVerifier(workspace: root, outputLimit: 32)
        let result = try verifier.run("printf 'abcdefghijklmnopqrstuvwxyz0123456789'")
        #expect(result.output.contains("…(truncated)"))
        #expect(result.output.count < 80)
    }
}
