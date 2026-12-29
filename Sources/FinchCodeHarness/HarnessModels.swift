import Foundation

/// How a model is reached. A local model is one the runner may load and
/// unload (a `.finch` install, or a server it owns); an external model is an
/// HTTP API the user chooses to call instead. Only local models cost a model
/// load, so only they constrain the phase schedule to one model at a time.
public enum HarnessBackendKind: String, Codable, Sendable, CaseIterable {
    case local
    case external
}

/// The external APIs the runner knows how to speak. The user picks one model
/// per role; a role can use a local install or any of these, mixed freely.
public enum HarnessExternalProvider: String, Codable, Sendable, CaseIterable {
    /// `/v1/chat/completions` with an optional Bearer key. Also covers local
    /// OpenAI-compatible servers (the Finch server itself, Ollama, vLLM, or a
    /// company gateway) by pointing `baseURL` at them.
    case openAICompatible
    /// The Anthropic Messages API (`/v1/messages`, `x-api-key`).
    case anthropic

    public var displayName: String {
        switch self {
        case .openAICompatible: return "OpenAI-compatible"
        case .anthropic: return "Anthropic"
        }
    }
}

/// One model the harness can route a role to. The same list holds local
/// installs and external APIs; `kind` decides which fields are meaningful.
///
/// The API key is never stored here — only the *name* of the environment
/// variable the runner reads it from (`apiKeyEnvironmentVariable`). That keeps
/// `state.json` and shared configs free of secrets.
public struct HarnessModelProfile: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var displayName: String?
    public var kind: HarnessBackendKind
    public var maxContextTokens: Int
    public var defaultMaxOutputTokens: Int

    // Local
    public var directory: URL?
    /// Extra load-time options a runner needs to reproduce the same session
    /// (KV storage, expert slots, ...). Opaque to the core.
    public var localOptions: [String: String]?

    // External
    public var provider: HarnessExternalProvider?
    /// The API root (e.g. `https://api.openai.com/v1`, `https://api.anthropic.com`).
    public var baseURL: URL?
    /// The provider's model id (e.g. `claude-opus-5-5`).
    public var model: String?
    /// Name of the environment variable holding the key; the value is never
    /// stored here. Optional for keyless local proxies.
    public var apiKeyEnvironmentVariable: String?

    public init(id: String,
                displayName: String? = nil,
                kind: HarnessBackendKind,
                maxContextTokens: Int = 8_192,
                defaultMaxOutputTokens: Int = 1_024,
                directory: URL? = nil,
                localOptions: [String: String]? = nil,
                provider: HarnessExternalProvider? = nil,
                baseURL: URL? = nil,
                model: String? = nil,
                apiKeyEnvironmentVariable: String? = nil) {
        self.id = id
        self.displayName = displayName
        self.kind = kind
        self.maxContextTokens = maxContextTokens
        self.defaultMaxOutputTokens = defaultMaxOutputTokens
        self.directory = directory
        self.localOptions = localOptions
        self.provider = provider
        self.baseURL = baseURL
        self.model = model
        self.apiKeyEnvironmentVariable = apiKeyEnvironmentVariable
    }

    public static func local(id: String,
                             directory: URL,
                             maxContextTokens: Int = 8_192,
                             defaultMaxOutputTokens: Int = 1_024,
                             options: [String: String] = [:],
                             displayName: String? = nil) -> HarnessModelProfile {
        HarnessModelProfile(
            id: id,
            displayName: displayName,
            kind: .local,
            maxContextTokens: maxContextTokens,
            defaultMaxOutputTokens: defaultMaxOutputTokens,
            directory: directory,
            localOptions: options.isEmpty ? nil : options)
    }

    public static func external(id: String,
                                provider: HarnessExternalProvider,
                                baseURL: URL,
                                model: String,
                                apiKeyEnvironmentVariable: String? = nil,
                                maxContextTokens: Int = 200_000,
                                defaultMaxOutputTokens: Int = 8_192,
                                displayName: String? = nil) -> HarnessModelProfile {
        HarnessModelProfile(
            id: id,
            displayName: displayName,
            kind: .external,
            maxContextTokens: maxContextTokens,
            defaultMaxOutputTokens: defaultMaxOutputTokens,
            provider: provider,
            baseURL: baseURL,
            model: model,
            apiKeyEnvironmentVariable: apiKeyEnvironmentVariable)
    }

    public var isLocal: Bool { kind == .local }

    /// What a picker shows.
    public var label: String {
        if let displayName, !displayName.isEmpty { return displayName }
        switch kind {
        case .local:
            return "\(id) (local)"
        case .external:
            return "\(id) (\(provider?.displayName ?? "external") \(model ?? ""))"
        }
    }
}

public enum HarnessModelRegistryError: Error, Equatable, CustomStringConvertible {
    case emptyProfileID
    case duplicateProfileID(String)
    case badContextTokens(String)
    case badOutputTokens(String)
    case localNeedsDirectory(String)
    case localHasExternalFields(String)
    case externalNeedsProvider(String)
    case externalNeedsBaseURL(String)
    case externalNeedsModel(String)
    case externalHasLocalFields(String)
    case badAPIKeyReference(id: String, reference: String)
    case unknownRole(String)
    case unknownProfile(role: HarnessRole, profileID: String)
    case roleUnbound(HarnessRole)

    public var description: String {
        switch self {
        case .emptyProfileID:
            return "a model profile needs a non-empty id"
        case .duplicateProfileID(let id):
            return "duplicate model profile id '\(id)'"
        case .badContextTokens(let id):
            return "profile '\(id)' needs a positive maxContextTokens"
        case .badOutputTokens(let id):
            return "profile '\(id)' needs defaultMaxOutputTokens in 1...maxContextTokens"
        case .localNeedsDirectory(let id):
            return "local profile '\(id)' needs a model directory"
        case .localHasExternalFields(let id):
            return "local profile '\(id)' must not set external fields (provider/baseURL/model/key)"
        case .externalNeedsProvider(let id):
            return "external profile '\(id)' needs a provider"
        case .externalNeedsBaseURL(let id):
            return "external profile '\(id)' needs a base URL"
        case .externalNeedsModel(let id):
            return "external profile '\(id)' needs a model id"
        case .externalHasLocalFields(let id):
            return "external profile '\(id)' must not set local fields (directory/options)"
        case .badAPIKeyReference(let id, let reference):
            return "profile '\(id)' key reference '\(reference)' is not an environment variable name"
        case .unknownRole(let role):
            return "assignment names unknown role '\(role)'"
        case .unknownProfile(let role, let profileID):
            return "role '\(role.rawValue)' is assigned to unknown profile '\(profileID)'"
        case .roleUnbound(let role):
            return "role '\(role.rawValue)' has no model assigned"
        }
    }
}

/// The models a run may use and which role runs on which. One profile can
/// serve several roles; a role maps to exactly one profile. This whole
/// registry is part of the project state, so a run records exactly what it
/// used (never the key, only the reference).
public struct HarnessModelRegistry: Codable, Sendable, Equatable {
    public var profiles: [HarnessModelProfile]
    /// Role raw value -> profile id. Kept as a string map so the JSON is
    /// stable and editable by hand; unknown keys are rejected by validation.
    public var assignments: [String: String]

    public init(profiles: [HarnessModelProfile] = [],
                assignments: [String: String] = [:]) {
        self.profiles = profiles
        self.assignments = assignments
    }

    /// Roles the workflow can call a model for. The verifier is model-free.
    public static let requiredRoles: [HarnessRole] = [
        .orchestrator, .drafter, .planner, .coder, .reviewer,
    ]

    public func profile(id: String) -> HarnessModelProfile? {
        profiles.first { $0.id == id }
    }

    public func profile(for role: HarnessRole) -> HarnessModelProfile? {
        guard let id = assignments[role.rawValue] else { return nil }
        return profile(id: id)
    }

    public func assignedProfileID(for role: HarnessRole) -> String? {
        assignments[role.rawValue]
    }

    public mutating func assign(_ role: HarnessRole, to profileID: String?) {
        if let profileID, !profileID.isEmpty {
            assignments[role.rawValue] = profileID
        } else {
            assignments.removeValue(forKey: role.rawValue)
        }
    }

    public mutating func upsert(_ profile: HarnessModelProfile) {
        if let index = profiles.firstIndex(where: { $0.id == profile.id }) {
            profiles[index] = profile
        } else {
            profiles.append(profile)
        }
    }

    /// The quick two-model setup: one large profile and one small profile,
    /// bound by each role's default tier. Explicit assignments can override
    /// any of them afterwards.
    public static func twoTier(large: HarnessModelProfile,
                               small: HarnessModelProfile) -> HarnessModelRegistry {
        var registry = HarnessModelRegistry(profiles: [large, small])
        for role in HarnessRole.allCases where role.modelClass != .none {
            registry.assign(role, to: role.modelClass == .large ? large.id : small.id)
        }
        return registry
    }

    public func validate() throws {
        var seen = Set<String>()
        for profile in profiles {
            guard !profile.id.isEmpty else {
                throw HarnessModelRegistryError.emptyProfileID
            }
            guard seen.insert(profile.id).inserted else {
                throw HarnessModelRegistryError.duplicateProfileID(profile.id)
            }
            guard profile.maxContextTokens > 0 else {
                throw HarnessModelRegistryError.badContextTokens(profile.id)
            }
            guard profile.defaultMaxOutputTokens > 0,
                  profile.defaultMaxOutputTokens <= profile.maxContextTokens else {
                throw HarnessModelRegistryError.badOutputTokens(profile.id)
            }
            if let reference = profile.apiKeyEnvironmentVariable,
               !Self.isEnvironmentVariableName(reference) {
                throw HarnessModelRegistryError.badAPIKeyReference(
                    id: profile.id, reference: reference)
            }
            switch profile.kind {
            case .local:
                guard profile.directory != nil else {
                    throw HarnessModelRegistryError.localNeedsDirectory(profile.id)
                }
                guard profile.provider == nil,
                      profile.baseURL == nil,
                      profile.model == nil else {
                    throw HarnessModelRegistryError.localHasExternalFields(profile.id)
                }
            case .external:
                guard profile.provider != nil else {
                    throw HarnessModelRegistryError.externalNeedsProvider(profile.id)
                }
                guard profile.baseURL != nil else {
                    throw HarnessModelRegistryError.externalNeedsBaseURL(profile.id)
                }
                guard let model = profile.model, !model.isEmpty else {
                    throw HarnessModelRegistryError.externalNeedsModel(profile.id)
                }
                guard profile.directory == nil,
                      profile.localOptions == nil else {
                    throw HarnessModelRegistryError.externalHasLocalFields(profile.id)
                }
            }
        }

        let profileIDs = Set(profiles.map(\.id))
        for (roleName, profileID) in assignments {
            guard let role = HarnessRole(rawValue: roleName) else {
                throw HarnessModelRegistryError.unknownRole(roleName)
            }
            guard profileIDs.contains(profileID) else {
                throw HarnessModelRegistryError.unknownProfile(
                    role: role, profileID: profileID)
            }
        }
        for role in Self.requiredRoles where assignments[role.rawValue] == nil {
            throw HarnessModelRegistryError.roleUnbound(role)
        }
    }

    static func isEnvironmentVariableName(_ name: String) -> Bool {
        guard let first = name.first,
              first == "_" || first.isLetter else { return false }
        return name.dropFirst().allSatisfy {
            $0 == "_" || $0.isLetter || $0.isNumber
        }
    }
}
