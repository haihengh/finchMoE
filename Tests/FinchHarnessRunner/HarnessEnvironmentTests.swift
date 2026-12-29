import Testing
import Foundation
@testable import FinchHarnessRunner

@Suite struct HarnessEnvironmentTests {
    private func makeRoot() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("HarnessEnvironmentTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(at: root,
                                                withIntermediateDirectories: true)
        return root
    }

    @Test func nodeDefaultsToNPM() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try #"{"name":"demo"}"#.write(
            to: root.appendingPathComponent("package.json"),
            atomically: true, encoding: .utf8)
        let env = HarnessEnvironmentProbe.detect(at: root)
        #expect(env.kind == .node)
        #expect(env.packageManager == "npm")
        #expect(env.installCommand == "npm install")
        #expect(env.nodeModulesPresent == false)
        #expect(env.fingerprint != nil)
    }

    @Test func packageManagerFieldWins() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try #"{"name":"demo","packageManager":"pnpm@9.12.0"}"#.write(
            to: root.appendingPathComponent("package.json"),
            atomically: true, encoding: .utf8)
        let env = HarnessEnvironmentProbe.detect(at: root)
        #expect(env.packageManager == "pnpm")
        #expect(env.installCommand == "pnpm install")
    }

    @Test func lockfilesChooseTheManager() throws {
        for (lock, manager) in [("pnpm-lock.yaml", "pnpm"),
                                ("yarn.lock", "yarn"),
                                ("bun.lockb", "bun"),
                                ("package-lock.json", "npm")] {
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            try #"{"name":"demo"}"#.write(
                to: root.appendingPathComponent("package.json"),
                atomically: true, encoding: .utf8)
            try "lock".write(to: root.appendingPathComponent(lock),
                             atomically: true, encoding: .utf8)
            #expect(HarnessEnvironmentProbe.packageManager(at: root) == manager,
                    "expected \(manager) for \(lock)")
        }
    }

    @Test func fingerprintChangesWithTheManifest() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let manifest = root.appendingPathComponent("package.json")
        try #"{"name":"demo","dependencies":{"next":"14"}}"#.write(
            to: manifest, atomically: true, encoding: .utf8)
        let first = HarnessEnvironmentProbe.fingerprint(at: root)
        try #"{"name":"demo","dependencies":{"next":"15"}}"#.write(
            to: manifest, atomically: true, encoding: .utf8)
        let second = HarnessEnvironmentProbe.fingerprint(at: root)
        #expect(first != nil)
        #expect(second != nil)
        #expect(first != second)
    }

    @Test func nodeModulesDirectoryIsDetected() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        #expect(!HarnessEnvironmentProbe.nodeModulesPresent(at: root))
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("node_modules"),
            withIntermediateDirectories: true)
        #expect(HarnessEnvironmentProbe.nodeModulesPresent(at: root))
    }

    @Test func otherToolchainsAreNamed() throws {
        for (file, kind) in [("pyproject.toml", HarnessEnvironment.Kind.python),
                             ("Cargo.toml", .rust),
                             ("go.mod", .go)] {
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            try "x".write(to: root.appendingPathComponent(file),
                          atomically: true, encoding: .utf8)
            #expect(HarnessEnvironmentProbe.detect(at: root).kind == kind)
        }
    }

    @Test func failureClassifierReadsTheCommonSignals() {
        #expect(HarnessFailureClassifier.classify(
            "sh: next: command not found", exitCode: 127) == .missingCommand)
        #expect(HarnessFailureClassifier.classify(
            "Error: Cannot find module 'next'") == .missingDependency)
        #expect(HarnessFailureClassifier.classify(
            "Error: Configuring Next.js via 'next.config.ts' is not supported") == .toolchainVersion)
        #expect(HarnessFailureClassifier.classify(
            "permission denied: ./build.sh") == .permission)
        #expect(HarnessFailureClassifier.classify(
            "FAILED tests/test_app.py::test_home - AssertionError") == .test)
        #expect(HarnessFailureClassifier.classify(
            "failed to compile: error TS2307") == .build)
    }
}
