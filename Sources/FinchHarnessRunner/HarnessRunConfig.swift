import Foundation
import FinchCodeHarness

/// Whether a gate stops for a human decision or is approved automatically.
/// Auto mode still *records* the approval in the state, so a batch run leaves
/// the same audit trail as an interactive one.
public enum HarnessGateMode: String, Codable, Sendable {
    case ask
    case auto
}

/// Whether a verify command is confirmed before it runs. Commands come from
/// model output; the default asks, and `--yes` exists for unattended runs.
public enum HarnessVerifyMode: String, Codable, Sendable {
    case ask
    case auto
}

/// Per-role token limits. Input is the prompt budget the harness may spend on
/// the role's request; output is the reply cap passed to the model. They
/// override the role's built-in prompt budget and the model profile's default
/// output cap. The runner still clamps the prompt to what the profile's
/// context leaves after the output, and the app grows a model's context to
/// fit the sum the user asked for.
public struct HarnessRoleTokenLimits: Codable, Sendable, Equatable {
    public var inputTokens: Int
    public var outputTokens: Int

    public init(inputTokens: Int, outputTokens: Int) {
        self.inputTokens = inputTokens
        self.outputTokens = outputTokens
    }
}

/// Everything a run needs that is not project state: where the code lives,
/// where the brief and conventions are, which models each role uses, and the
/// safety/reporting knobs. Stored as `harness/config.json`.
public struct HarnessRunConfig: Codable, Sendable, Equatable {
    public var projectName: String?
    /// The directory the coder edits and the verifier runs in, relative to
    /// the project root (or absolute).
    public var workspace: String
    public var briefPath: String
    public var conventionsPath: String
    /// The project-level check run in the verification stage. Nil means the
    /// per-task checks are the only gates and the stage reports as passed by
    /// policy.
    public var projectVerifyCommand: String?
    public var models: HarnessModelRegistry
    public var gateMode: HarnessGateMode
    public var verifyMode: HarnessVerifyMode
    public var maxSteps: Int
    public var temperature: Double
    /// Required when a local model is assigned: the FinchMoEServer binary the
    /// runner starts and stops per local phase.
    public var serverBinary: String?
    public var serverPort: Int
    /// Extra arguments appended to every local server launch, e.g.
    /// `["--kv-cache", "fp16", "--prefill-ring", "auto"]`.
    public var serverArguments: [String]?
    /// Role raw value -> token limits. Missing roles use their built-in
    /// prompt budget and the assigned profile's default output cap.
    public var roleLimits: [String: HarnessRoleTokenLimits]?

    public init(projectName: String? = nil,
                workspace: String = ".",
                briefPath: String = "harness/brief.md",
                conventionsPath: String = "harness/conventions.md",
                projectVerifyCommand: String? = nil,
                models: HarnessModelRegistry = HarnessModelRegistry(),
                gateMode: HarnessGateMode = .ask,
                verifyMode: HarnessVerifyMode = .ask,
                maxSteps: Int = 200,
                temperature: Double = 0.2,
                serverBinary: String? = nil,
                serverPort: Int = 8_100,
                serverArguments: [String]? = nil,
                roleLimits: [String: HarnessRoleTokenLimits]? = nil) {
        self.projectName = projectName
        self.workspace = workspace
        self.briefPath = briefPath
        self.conventionsPath = conventionsPath
        self.projectVerifyCommand = projectVerifyCommand
        self.models = models
        self.gateMode = gateMode
        self.verifyMode = verifyMode
        self.maxSteps = maxSteps
        self.temperature = temperature
        self.serverBinary = serverBinary
        self.serverPort = serverPort
        self.serverArguments = serverArguments
        self.roleLimits = roleLimits
    }

    public static let fileName = "config.json"

    // MARK: - Loading and validation

    public static func configURL(projectRoot: URL) -> URL {
        projectRoot.appendingPathComponent("harness/\(fileName)")
    }

    public static func load(projectRoot: URL) throws -> HarnessRunConfig {
        let url = configURL(projectRoot: projectRoot)
        guard let data = try? Data(contentsOf: url) else {
            throw HarnessConfigError.missingConfig(url.path)
        }
        do {
            return try JSONDecoder().decode(HarnessRunConfig.self, from: data)
        } catch {
            throw HarnessConfigError.invalidConfig("\(error)")
        }
    }

    public func save(projectRoot: URL) throws {
        let url = Self.configURL(projectRoot: projectRoot)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try encoder.encode(self).write(to: url, options: .atomic)
    }

    public var harnessDirectory: String { "harness" }

    private func resolve(_ path: String, against root: URL) -> URL {
        if path.hasPrefix("/") {
            return URL(fileURLWithPath: path).standardizedFileURL
        }
        return root.appendingPathComponent(path).standardizedFileURL
    }

    public func workspaceURL(projectRoot: URL) -> URL {
        resolve(workspace, against: projectRoot)
    }

    public func briefURL(projectRoot: URL) -> URL {
        resolve(briefPath, against: projectRoot)
    }

    public func conventionsURL(projectRoot: URL) -> URL {
        resolve(conventionsPath, against: projectRoot)
    }

    /// Checks what can be checked without a model or a network: the registry,
    /// the numeric knobs, and a local server binary when local models are
    /// assigned. File existence is checked at run start.
    public func validate() throws {
        try models.validate()
        guard maxSteps > 0, maxSteps <= 10_000 else {
            throw HarnessConfigError.invalidConfig(
                "maxSteps must be in 1...10000")
        }
        guard temperature >= 0, temperature <= 2 else {
            throw HarnessConfigError.invalidConfig(
                "temperature must be in 0...2")
        }
        guard (1...65_535).contains(serverPort) else {
            throw HarnessConfigError.invalidConfig(
                "serverPort must be in 1...65535")
        }
        if let roleLimits {
            for (roleName, limits) in roleLimits {
                guard HarnessRole(rawValue: roleName) != nil else {
                    throw HarnessConfigError.invalidConfig(
                        "roleLimits names unknown role '\(roleName)'")
                }
                guard (256...1_000_000).contains(limits.inputTokens) else {
                    throw HarnessConfigError.invalidConfig(
                        "role '\(roleName)' inputTokens must be in 256...1000000")
                }
                guard (16...1_000_000).contains(limits.outputTokens) else {
                    throw HarnessConfigError.invalidConfig(
                        "role '\(roleName)' outputTokens must be in 16...1000000")
                }
            }
        }
        let needsLocalServer = models.profiles.contains {
            $0.isLocal && models.assignments.values.contains($0.id)
        }
        if needsLocalServer, serverBinary == nil {
            throw HarnessConfigError.invalidConfig(
                "a local model is assigned, so serverBinary must name the FinchMoEServer executable")
        }
        if let reference = serverBinary, reference.isEmpty {
            throw HarnessConfigError.invalidConfig("serverBinary is empty")
        }
    }
}

public enum HarnessConfigError: Error, Equatable, CustomStringConvertible {
    case missingConfig(String)
    case invalidConfig(String)

    public var description: String {
        switch self {
        case .missingConfig(let path):
            return "no harness config at \(path); run `FinchHarness init <project>` first"
        case .invalidConfig(let message):
            return "invalid harness config: \(message)"
        }
    }
}
