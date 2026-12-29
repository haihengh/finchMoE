import Testing
import Foundation
@testable import FinchCodeHarness

@Suite struct HarnessModelRegistryTests {
    @Test func twoTierBindsTheDefaultRoles() throws {
        let registry = HarnessFixtures.registry()
        try registry.validate()
        #expect(registry.profile(for: .coder)?.id == "small")
        #expect(registry.profile(for: .planner)?.id == "large")
        #expect(registry.profile(for: .orchestrator)?.id == "large")
        #expect(registry.profile(for: .verifier) == nil,
                "the verifier is model-free")
    }

    @Test func aRoleCanBeReboundToAnyProfile() throws {
        var registry = HarnessFixtures.registry()
        registry.assign(.coder, to: "large")
        try registry.validate()
        #expect(registry.profile(for: .coder)?.id == "large")

        registry.assign(.coder, to: nil)
        #expect(registry.profile(for: .coder) == nil)
        #expect(throws: HarnessModelRegistryError.roleUnbound(.coder)) {
            try registry.validate()
        }
    }

    @Test func theDocumentedConfigDecodesAndValidates() throws {
        let json = """
        {
          "profiles": [
            {"id": "planner-125b", "kind": "local",
             "directory": "file:///models/125b", "maxContextTokens": 32768,
             "defaultMaxOutputTokens": 4096},
            {"id": "coder-35b", "kind": "local",
             "directory": "file:///models/35b", "maxContextTokens": 8192,
             "defaultMaxOutputTokens": 2048},
            {"id": "claude-reviewer", "kind": "external",
             "provider": "anthropic", "baseURL": "https://api.anthropic.com",
             "model": "claude-opus-5-5",
             "apiKeyEnvironmentVariable": "ANTHROPIC_API_KEY",
             "maxContextTokens": 200000, "defaultMaxOutputTokens": 8192}
          ],
          "assignments": {
            "orchestrator": "planner-125b",
            "drafter": "planner-125b",
            "planner": "planner-125b",
            "coder": "coder-35b",
            "reviewer": "claude-reviewer"
          }
        }
        """
        let registry = try JSONDecoder().decode(
            HarnessModelRegistry.self, from: Data(json.utf8))
        try registry.validate()
        #expect(registry.profile(for: .coder)?.isLocal == true)
        let reviewer = try #require(registry.profile(for: .reviewer))
        #expect(reviewer.kind == .external)
        #expect(reviewer.provider == .anthropic)
        #expect(reviewer.model == "claude-opus-5-5")
        #expect(reviewer.apiKeyEnvironmentVariable == "ANTHROPIC_API_KEY",
                "the config stores the environment variable's name, never the key")
    }

    @Test func localProfilesNeedADirectoryAndNoExternalFields() {
        let noDirectory = HarnessModelProfile(id: "x", kind: .local)
        #expect(throws: HarnessModelRegistryError.localNeedsDirectory("x")) {
            try HarnessModelRegistry(profiles: [noDirectory]).validate()
        }

        let mixed = HarnessModelProfile(
            id: "x", kind: .local,
            directory: URL(fileURLWithPath: "/models/x"),
            provider: .anthropic)
        #expect(throws: HarnessModelRegistryError.localHasExternalFields("x")) {
            try HarnessModelRegistry(profiles: [mixed]).validate()
        }
    }

    @Test func externalProfilesNeedProviderBaseURLAndModel() {
        let noProvider = HarnessModelProfile(
            id: "x", kind: .external,
            baseURL: URL(string: "https://example.com")!,
            model: "m")
        #expect(throws: HarnessModelRegistryError.externalNeedsProvider("x")) {
            try HarnessModelRegistry(profiles: [noProvider]).validate()
        }

        let noBaseURL = HarnessModelProfile(
            id: "x", kind: .external, provider: .openAICompatible, model: "m")
        #expect(throws: HarnessModelRegistryError.externalNeedsBaseURL("x")) {
            try HarnessModelRegistry(profiles: [noBaseURL]).validate()
        }

        let noModel = HarnessModelProfile(
            id: "x", kind: .external, provider: .openAICompatible,
            baseURL: URL(string: "https://example.com")!)
        #expect(throws: HarnessModelRegistryError.externalNeedsModel("x")) {
            try HarnessModelRegistry(profiles: [noModel]).validate()
        }

        let withLocalFields = HarnessModelProfile(
            id: "x", kind: .external,
            directory: URL(fileURLWithPath: "/models/x"),
            provider: .openAICompatible,
            baseURL: URL(string: "https://example.com")!, model: "m")
        #expect(throws: HarnessModelRegistryError.externalHasLocalFields("x")) {
            try HarnessModelRegistry(profiles: [withLocalFields]).validate()
        }
    }

    @Test func apiKeyReferencesMustBeEnvironmentVariableNames() {
        for reference in ["123KEY", "API-KEY", "", "API KEY"] {
            let profile = HarnessModelProfile.external(
                id: "x", provider: .openAICompatible,
                baseURL: URL(string: "https://example.com")!, model: "m",
                apiKeyEnvironmentVariable: reference)
            #expect(throws: HarnessModelRegistryError.badAPIKeyReference(
                id: "x", reference: reference)) {
                try HarnessModelRegistry(profiles: [profile]).validate()
            }
        }
        // A keyless local proxy is allowed.
        let keyless = HarnessModelProfile.external(
            id: "x", provider: .openAICompatible,
            baseURL: URL(string: "http://127.0.0.1:8099/v1")!, model: "m")
        let fixture = HarnessFixtures.registry()
        #expect(throws: Never.self) {
            try HarnessModelRegistry(
                profiles: fixture.profiles + [keyless],
                assignments: fixture.assignments).validate()
        }
    }

    @Test func idsAreUniqueAndAssignmentsMustExist() {
        let a = HarnessModelProfile.local(id: "dup",
                                          directory: URL(fileURLWithPath: "/a"))
        let b = HarnessModelProfile.local(id: "dup",
                                          directory: URL(fileURLWithPath: "/b"))
        #expect(throws: HarnessModelRegistryError.duplicateProfileID("dup")) {
            try HarnessModelRegistry(profiles: [a, b]).validate()
        }

        var unknownProfile = HarnessFixtures.registry()
        unknownProfile.assign(.coder, to: "ghost")
        #expect(throws: HarnessModelRegistryError.unknownProfile(
            role: .coder, profileID: "ghost")) {
            try unknownProfile.validate()
        }

        var unknownRole = HarnessFixtures.registry()
        unknownRole.assignments["wizard"] = "large"
        #expect(throws: HarnessModelRegistryError.unknownRole("wizard")) {
            try unknownRole.validate()
        }
    }

    @Test func tokenLimitsAreSane() {
        var profile = HarnessModelProfile.local(
            id: "x", directory: URL(fileURLWithPath: "/x"),
            maxContextTokens: 0)
        #expect(throws: HarnessModelRegistryError.badContextTokens("x")) {
            try HarnessModelRegistry(profiles: [profile]).validate()
        }

        profile.maxContextTokens = 4_096
        profile.defaultMaxOutputTokens = 8_192
        #expect(throws: HarnessModelRegistryError.badOutputTokens("x")) {
            try HarnessModelRegistry(profiles: [profile]).validate()
        }

        profile.defaultMaxOutputTokens = 0
        #expect(throws: HarnessModelRegistryError.badOutputTokens("x")) {
            try HarnessModelRegistry(profiles: [profile]).validate()
        }
    }

    @Test func profilesCanBeUpserted() throws {
        var registry = HarnessFixtures.registry()
        var small = try #require(registry.profile(id: "small"))
        small.maxContextTokens = 16_384
        registry.upsert(small)
        #expect(registry.profile(id: "small")?.maxContextTokens == 16_384)
        #expect(registry.profiles.count == 2)
        try registry.validate()
    }
}
