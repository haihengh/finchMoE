import Testing
import Foundation
@testable import FinchCodeHarness
@testable import FinchHarnessRunner

@Suite struct HarnessRunConfigTests {
    private let fixtureRegistry = HarnessModelRegistry.twoTier(
        large: .local(id: "large",
                      directory: URL(fileURLWithPath: "/models/large")),
        small: .local(id: "small",
                      directory: URL(fileURLWithPath: "/models/small")))

    private func makeProject() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("HarnessConfigTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(at: root,
                                                withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("harness"),
            withIntermediateDirectories: true)
        return root
    }

    @Test func aSavedConfigLoadsBack() throws {
        let root = try makeProject()
        defer { try? FileManager.default.removeItem(at: root) }
        var config = HarnessRunConfig(projectName: "Demo", models: fixtureRegistry,
                                      serverBinary: "/bin/true")
        config.projectVerifyCommand = "swift build"
        try config.save(projectRoot: root)

        let loaded = try HarnessRunConfig.load(projectRoot: root)
        #expect(loaded == config)
        try loaded.validate()
    }

    @Test func theDocumentedShapeDecodes() throws {
        let json = """
        {
          "projectName": "Demo",
          "workspace": ".",
          "briefPath": "harness/brief.md",
          "conventionsPath": "harness/conventions.md",
          "models": {
            "profiles": [
              {"id": "large", "kind": "local",
               "directory": "file:///models/large",
               "maxContextTokens": 32768, "defaultMaxOutputTokens": 4096},
              {"id": "small", "kind": "local",
               "directory": "file:///models/small",
               "maxContextTokens": 8192, "defaultMaxOutputTokens": 2048}
            ],
            "assignments": {
              "orchestrator": "large", "drafter": "large", "planner": "large",
              "coder": "small", "reviewer": "large"
            }
          },
          "gateMode": "auto",
          "verifyMode": "auto",
          "maxSteps": 50,
          "temperature": 0.2,
          "serverBinary": "/bin/true",
          "serverPort": 8100
        }
        """
        let config = try JSONDecoder().decode(
            HarnessRunConfig.self, from: Data(json.utf8))
        try config.validate()
        #expect(config.models.profile(for: .coder)?.id == "small")
        #expect(config.gateMode == .auto)
    }

    @Test func knobsAreValidated() {
        var config = HarnessRunConfig(models: fixtureRegistry, serverBinary: "/bin/true")
        config.maxSteps = 0
        #expect(throws: HarnessConfigError.self) { try config.validate() }

        config.maxSteps = 10
        config.temperature = 3
        #expect(throws: HarnessConfigError.self) { try config.validate() }

        config.temperature = 0.2
        config.serverPort = 0
        #expect(throws: HarnessConfigError.self) { try config.validate() }
    }

    @Test func localModelsRequireAServerBinary() {
        let config = HarnessRunConfig(models: fixtureRegistry, serverBinary: nil)
        #expect(throws: HarnessConfigError.self) { try config.validate() }
    }

    @Test func roleTokenLimitsAreValidated() {
        var config = HarnessRunConfig(models: fixtureRegistry,
                                      serverBinary: "/bin/true")
        config.roleLimits = ["planner": HarnessRoleTokenLimits(
            inputTokens: 2_048, outputTokens: 4_096)]
        #expect((try? config.validate()) != nil)

        config.roleLimits = ["planner": HarnessRoleTokenLimits(
            inputTokens: 100, outputTokens: 4_096)]
        #expect(throws: HarnessConfigError.self) { try config.validate() }

        config.roleLimits = ["planner": HarnessRoleTokenLimits(
            inputTokens: 2_048, outputTokens: 4)]
        #expect(throws: HarnessConfigError.self) { try config.validate() }

        config.roleLimits = ["wizard": HarnessRoleTokenLimits(
            inputTokens: 2_048, outputTokens: 4_096)]
        #expect(throws: HarnessConfigError.self) { try config.validate() }
    }

    @Test func aMissingConfigNamesInit() {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("HarnessMissing-\(UUID().uuidString)")
        #expect(throws: HarnessConfigError.self) {
            _ = try HarnessRunConfig.load(projectRoot: root)
        }
    }
    @Test func debugServerBinariesAreRecognized() {
        #expect(HarnessProjectScaffold.isDebugServerPath(
            "/repo/.build/debug/FinchMoEServer"))
        #expect(HarnessProjectScaffold.isDebugServerPath(
            "/repo/.build/out/Products/Debug/FinchMoEServer"))
        #expect(!HarnessProjectScaffold.isDebugServerPath(
            "/repo/.build/out/Products/Release/FinchMoEServer"))
        #expect(!HarnessProjectScaffold.isDebugServerPath(
            "/Applications/FinchMoE.app/Contents/MacOS/FinchMoEServer"))
    }
}
