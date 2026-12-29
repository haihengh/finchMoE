import Foundation
import FinchCodeHarness

/// One completion request. The runner assembles the prompt and names the
/// profile; the client decides how to reach it (local engine or external
/// API) and returns the raw text plus any usage the provider reported.
public struct HarnessModelRequest: Sendable {
    public var profile: HarnessModelProfile
    public var role: HarnessRole
    public var stage: HarnessStage
    public var taskID: String?
    public var prompt: String
    public var maxOutputTokens: Int
    public var temperature: Double

    public init(profile: HarnessModelProfile,
                role: HarnessRole,
                stage: HarnessStage,
                taskID: String? = nil,
                prompt: String,
                maxOutputTokens: Int,
                temperature: Double) {
        self.profile = profile
        self.role = role
        self.stage = stage
        self.taskID = taskID
        self.prompt = prompt
        self.maxOutputTokens = maxOutputTokens
        self.temperature = temperature
    }
}

public struct HarnessModelResponse: Sendable, Equatable {
    public var text: String
    public var promptTokens: Int?
    public var outputTokens: Int?
    /// Wall time of the call, measured by the client when it can (includes a
    /// local model load on the first call after a switch).
    public var seconds: Double?
    /// Prompt tokens actually processed (the rest came from the prefix
    /// cache). Local servers report this; external APIs usually do not.
    public var cachedPromptTokens: Int?
    public var prefillTokens: Int?
    public var prefillSeconds: Double?
    public var prefillTokensPerSecond: Double?
    public var decodeSeconds: Double?
    public var decodeTokensPerSecond: Double?

    public init(text: String,
                promptTokens: Int? = nil,
                outputTokens: Int? = nil,
                seconds: Double? = nil,
                cachedPromptTokens: Int? = nil,
                prefillTokens: Int? = nil,
                prefillSeconds: Double? = nil,
                prefillTokensPerSecond: Double? = nil,
                decodeSeconds: Double? = nil,
                decodeTokensPerSecond: Double? = nil) {
        self.text = text
        self.promptTokens = promptTokens
        self.outputTokens = outputTokens
        self.seconds = seconds
        self.cachedPromptTokens = cachedPromptTokens
        self.prefillTokens = prefillTokens
        self.prefillSeconds = prefillSeconds
        self.prefillTokensPerSecond = prefillTokensPerSecond
        self.decodeSeconds = decodeSeconds
        self.decodeTokensPerSecond = decodeTokensPerSecond
    }
}

public protocol HarnessModelClient: Sendable {
    func complete(_ request: HarnessModelRequest) async throws -> HarnessModelResponse
}

public enum HarnessModelClientError: Error, Equatable, CustomStringConvertible {
    case http(status: Int, body: String)
    case missingAPIKey(String)
    case invalidResponse(String)
    case transport(String)
    case localEngineFailed(String)

    public var description: String {
        switch self {
        case .http(let status, let body):
            return "the model API returned HTTP \(status): \(body)"
        case .missingAPIKey(let name):
            return "the environment variable \(name) is not set"
        case .invalidResponse(let message):
            return "the model API response could not be read: \(message)"
        case .transport(let message):
            return "the model API request failed: \(message)"
        case .localEngineFailed(let message):
            return "the local engine failed: \(message)"
        }
    }
}
