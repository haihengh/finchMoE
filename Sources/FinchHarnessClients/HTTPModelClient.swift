import Foundation
#if canImport(Darwin)
import Darwin
#endif
import FinchCodeHarness
import FinchHarnessRunner

/// The context sizes `FinchMoEServer` accepts for `--max-context`. The
/// server rejects anything else, so anything that derives a context from
/// token budgets (the app's input + output fit, for example) must snap up
/// to one of these buckets before launching it.
public enum FinchMoEServerContext {
    public static let supportedTokens = [4_096, 8_192, 16_384, 32_768,
                                         65_536, 131_072, 262_144]

    public static func bucket(atLeast tokens: Int) -> Int {
        supportedTokens.first { $0 >= tokens } ?? supportedTokens.last!
    }
}

/// HTTP model client for the harness. External profiles go straight to their
/// provider; local profiles are served by a FinchMoEServer the client starts
/// and stops, one at a time, so a run never holds two local models.
public actor HTTPModelClient: HarnessModelClient {
    public struct Options: Sendable {
        public var serverBinary: URL?
        public var serverPort: Int
        public var serverArguments: [String]
        public var logDirectory: URL?
        public var startupTimeout: TimeInterval
        public var requestTimeout: TimeInterval

        public init(serverBinary: URL? = nil,
                    serverPort: Int = 8_100,
                    serverArguments: [String] = [],
                    logDirectory: URL? = nil,
                    startupTimeout: TimeInterval = 300,
                    requestTimeout: TimeInterval = 900) {
            self.serverBinary = serverBinary
            self.serverPort = serverPort
            self.serverArguments = serverArguments
            self.logDirectory = logDirectory
            self.startupTimeout = startupTimeout
            self.requestTimeout = requestTimeout
        }
    }

    private struct RunningEngine {
        var profileID: String
        var process: Process
        var baseURL: URL
        var logURL: URL
    }

    private let options: Options
    private let session: URLSession
    private var engine: RunningEngine?

    public init(options: Options) {
        self.options = options
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = options.requestTimeout
        configuration.timeoutIntervalForResource = options.requestTimeout + 300
        self.session = URLSession(configuration: configuration)
    }

    /// Stops any local engine this client started. Call at the end of a run
    /// and on cancellation; an abruptly killed CLI can leave the child behind.
    public func shutdown() {
        stopEngine()
    }

    public func complete(_ request: HarnessModelRequest) async throws -> HarnessModelResponse {
        let started = Date()
        let response: HarnessModelResponse
        switch request.profile.kind {
        case .local:
            let base = try await ensureEngine(for: request.profile)
            var local = try await callOpenAICompatible(
                baseURL: base,
                model: request.profile.id,
                apiKey: nil,
                request: request)
            // The server's live metrics still describe the request that just
            // finished. Accept them only when they clearly belong to it (the
            // completion-token count matches), so a concurrent caller cannot
            // misattribute another request's timings.
            if let metrics = await liveMetrics(baseURL: base),
               metrics.phase == "idle",
               metrics.completionTokens == nil
                || local.outputTokens == nil
                || metrics.completionTokens == local.outputTokens {
                local.cachedPromptTokens = metrics.cachedTokens
                local.prefillTokens = metrics.computedPrefillTokens
                local.prefillSeconds = metrics.prefillSeconds
                local.prefillTokensPerSecond = metrics.prefillTokensPerSecond
                local.decodeSeconds = metrics.decodeSeconds
                local.decodeTokensPerSecond = metrics.decodeTokensPerSecond
            }
            response = local
        case .external:
            guard let provider = request.profile.provider else {
                throw HarnessModelClientError.invalidResponse(
                    "external profile \(request.profile.id) has no provider")
            }
            switch provider {
            case .openAICompatible:
                guard let baseURL = request.profile.baseURL else {
                    throw HarnessModelClientError.invalidResponse(
                        "profile \(request.profile.id) has no base URL")
                }
                response = try await callOpenAICompatible(
                    baseURL: baseURL,
                    model: request.profile.model ?? request.profile.id,
                    apiKey: try apiKey(for: request.profile),
                    request: request)
            case .anthropic:
                guard let baseURL = request.profile.baseURL else {
                    throw HarnessModelClientError.invalidResponse(
                        "profile \(request.profile.id) has no base URL")
                }
                response = try await callAnthropic(
                    baseURL: baseURL,
                    model: request.profile.model ?? request.profile.id,
                    apiKey: try apiKey(for: request.profile),
                    request: request)
            }
        }
        var timed = response
        timed.seconds = Date().timeIntervalSince(started)
        return timed
    }

    private func apiKey(for profile: HarnessModelProfile) throws -> String? {
        guard let reference = profile.apiKeyEnvironmentVariable else { return nil }
        guard let value = ProcessInfo.processInfo.environment[reference],
              !value.isEmpty else {
            throw HarnessModelClientError.missingAPIKey(reference)
        }
        return value
    }

    // MARK: - OpenAI-compatible

    private struct OpenAIMessage: Codable {
        var role: String
        var content: String
    }

    private struct OpenAIRequest: Codable {
        var model: String
        var messages: [OpenAIMessage]
        var temperature: Double
        var max_tokens: Int
        var stream: Bool
    }

    private struct OpenAIResponse: Decodable {
        struct Choice: Decodable {
            struct Message: Decodable {
                var content: String?
            }
            var message: Message
        }
        struct Usage: Decodable {
            var prompt_tokens: Int?
            var completion_tokens: Int?
        }
        var choices: [Choice]
        var usage: Usage?
    }

    private func callOpenAICompatible(baseURL: URL,
                                      model: String,
                                      apiKey: String?,
                                      request: HarnessModelRequest) async throws -> HarnessModelResponse {
        var url = baseURL
        if !url.path.hasSuffix("/v1") && !url.path.contains("/v1/") {
            url.appendPathComponent("v1")
        }
        url.appendPathComponent("chat/completions")
        let body = OpenAIRequest(
            model: model,
            messages: [OpenAIMessage(role: "user", content: request.prompt)],
            temperature: request.temperature,
            max_tokens: request.maxOutputTokens,
            stream: false)
        var headers = ["content-type": "application/json"]
        if let apiKey {
            headers["authorization"] = "Bearer \(apiKey)"
        }
        let data = try await post(url: url, headers: headers, body: body)
        let decoded: OpenAIResponse
        do {
            decoded = try JSONDecoder().decode(OpenAIResponse.self, from: data)
        } catch {
            throw HarnessModelClientError.invalidResponse(
                "\(error); body: \(bodyTail(data))")
        }
        guard let text = decoded.choices.first?.message.content else {
            throw HarnessModelClientError.invalidResponse(
                "no choices[0].message.content; body: \(bodyTail(data))")
        }
        return HarnessModelResponse(text: text,
                                    promptTokens: decoded.usage?.prompt_tokens,
                                    outputTokens: decoded.usage?.completion_tokens)
    }

    // MARK: - Anthropic

    private struct AnthropicRequest: Codable {
        var model: String
        var max_tokens: Int
        var temperature: Double
        var messages: [OpenAIMessage]
    }

    private struct AnthropicResponse: Decodable {
        struct Block: Decodable {
            var type: String
            var text: String?
        }
        struct Usage: Decodable {
            var input_tokens: Int?
            var output_tokens: Int?
        }
        var content: [Block]
        var usage: Usage?
    }

    private func callAnthropic(baseURL: URL,
                               model: String,
                               apiKey: String?,
                               request: HarnessModelRequest) async throws -> HarnessModelResponse {
        var url = baseURL
        if !url.path.hasSuffix("/v1") {
            url.appendPathComponent("v1")
        }
        url.appendPathComponent("messages")
        let body = AnthropicRequest(
            model: model,
            max_tokens: request.maxOutputTokens,
            temperature: request.temperature,
            messages: [OpenAIMessage(role: "user", content: request.prompt)])
        var headers = [
            "content-type": "application/json",
            "anthropic-version": "2023-06-01",
        ]
        if let apiKey {
            headers["x-api-key"] = apiKey
        }
        let data = try await post(url: url, headers: headers, body: body)
        let decoded: AnthropicResponse
        do {
            decoded = try JSONDecoder().decode(AnthropicResponse.self, from: data)
        } catch {
            throw HarnessModelClientError.invalidResponse(
                "\(error); body: \(bodyTail(data))")
        }
        let text = decoded.content
            .filter { $0.type == "text" }
            .compactMap(\.text)
            .joined()
        guard !text.isEmpty else {
            throw HarnessModelClientError.invalidResponse(
                "no text block; body: \(bodyTail(data))")
        }
        return HarnessModelResponse(text: text,
                                    promptTokens: decoded.usage?.input_tokens,
                                    outputTokens: decoded.usage?.output_tokens)
    }

    // MARK: - HTTP

    /// The `/v1/metrics` snapshot of the last request the local server ran.
    private struct LiveMetrics: Decodable {
        var phase: String?
        var cachedTokens: Int?
        var computedPrefillTokens: Int?
        var prefillSeconds: Double?
        var prefillTokensPerSecond: Double?
        var decodeSeconds: Double?
        var decodeTokensPerSecond: Double?
        var completionTokens: Int?

        enum CodingKeys: String, CodingKey {
            case phase
            case cachedTokens = "cached_tokens"
            case computedPrefillTokens = "computed_prefill_tokens"
            case prefillSeconds = "prefill_seconds"
            case prefillTokensPerSecond = "prefill_tokens_per_second"
            case decodeSeconds = "decode_seconds"
            case decodeTokensPerSecond = "decode_tokens_per_second"
            case completionTokens = "completion_tokens"
        }
    }

    private func liveMetrics(baseURL: URL) async -> LiveMetrics? {
        var request = URLRequest(
            url: baseURL.appendingPathComponent("v1/metrics"))
        request.timeoutInterval = 3
        do {
            let (data, response) = try await session.data(for: request)
            guard (response as? HTTPURLResponse)?.statusCode == 200 else {
                return nil
            }
            return try JSONDecoder().decode(LiveMetrics.self, from: data)
        } catch {
            return nil
        }
    }

    private func post<T: Encodable>(url: URL,
                                    headers: [String: String],
                                    body: T) async throws -> Data {
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        for (key, value) in headers {
            request.setValue(value, forHTTPHeaderField: key)
        }
        do {
            request.httpBody = try JSONEncoder().encode(body)
        } catch {
            throw HarnessModelClientError.invalidResponse("could not encode the request: \(error)")
        }
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: request)
        } catch {
            throw HarnessModelClientError.transport("\(error)")
        }
        guard let http = response as? HTTPURLResponse else {
            throw HarnessModelClientError.transport("no HTTP response from \(url)")
        }
        guard (200..<300).contains(http.statusCode) else {
            throw HarnessModelClientError.http(status: http.statusCode,
                                               body: bodyTail(data))
        }
        return data
    }

    private func bodyTail(_ data: Data) -> String {
        let text = String(decoding: data, as: UTF8.self)
        return text.count <= 800 ? text : "…" + String(text.suffix(800))
    }

    // MARK: - Local engine lifecycle

    private func ensureEngine(for profile: HarnessModelProfile) async throws -> URL {
        if let engine, engine.profileID == profile.id, engine.process.isRunning {
            return engine.baseURL
        }
        stopEngine()
        guard let directory = profile.directory else {
            throw HarnessModelClientError.localEngineFailed(
                "profile \(profile.id) has no directory")
        }
        guard let binary = options.serverBinary else {
            throw HarnessModelClientError.localEngineFailed(
                "no server binary configured")
        }
        guard FileManager.default.fileExists(atPath: binary.path) else {
            throw HarnessModelClientError.localEngineFailed(
                "server binary not found: \(binary.path)")
        }

        // A server left behind by an earlier run can hold the configured
        // port. Starting on a free port avoids sending one model's id to a
        // different model's server; the model-id check below is the final
        // guard against that.
        guard let port = availablePort(near: options.serverPort) else {
            throw HarnessModelClientError.localEngineFailed(
                "no free loopback port near \(options.serverPort)")
        }
        if port != options.serverPort {
            clientLog("port \(options.serverPort) is in use; "
                      + "starting \(profile.id) on \(port)")
        }

        var arguments = [
            "--model", directory.path,
            "--model-id", profile.id,
            "--port", String(port),
            "--max-context", String(
                FinchMoEServerContext.bucket(atLeast: profile.maxContextTokens)),
            "--kv-cache", "fp16",
            "--verify", "auto",
        ]
        arguments.append(contentsOf: options.serverArguments)
        if let localOptions = profile.localOptions {
            for (key, value) in localOptions.sorted(by: { $0.key < $1.key }) {
                guard key.range(of: "^[a-z0-9-]+$", options: .regularExpression) != nil else {
                    throw HarnessModelClientError.localEngineFailed(
                        "invalid local option key '\(key)'")
                }
                arguments.append("--\(key)")
                arguments.append(value)
            }
        }

        let logURL: URL
        let logHandle: FileHandle?
        if let logDirectory = options.logDirectory {
            try? FileManager.default.createDirectory(
                at: logDirectory, withIntermediateDirectories: true)
            logURL = logDirectory.appendingPathComponent("server-\(profile.id).log")
            FileManager.default.createFile(atPath: logURL.path, contents: nil)
            logHandle = try? FileHandle(forWritingTo: logURL)
        } else {
            logURL = URL(fileURLWithPath: "/dev/null")
            logHandle = nil
        }

        let process = Process()
        process.executableURL = binary
        process.arguments = arguments
        if let logHandle {
            process.standardOutput = logHandle
            process.standardError = logHandle
        }

        do {
            try process.run()
        } catch {
            throw HarnessModelClientError.localEngineFailed(
                "could not start \(binary.path): \(error)")
        }
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!

        let deadline = Date().addingTimeInterval(options.startupTimeout)
        while Date() < deadline {
            if !process.isRunning {
                let status = process.terminationStatus
                throw HarnessModelClientError.localEngineFailed(
                    "the server exited with status \(status); log tail:\n\(logTail(logURL))")
            }
            if await isHealthy(baseURL: baseURL) {
                let ids = await modelIDs(baseURL: baseURL)
                guard let ids, ids.contains(profile.id) else {
                    terminate(process)
                    throw HarnessModelClientError.localEngineFailed(
                        "the server on port \(port) reports "
                        + (ids.map { $0.joined(separator: ", ") } ?? "no models")
                        + ", not \(profile.id); another server may still be running")
                }
                engine = RunningEngine(profileID: profile.id,
                                       process: process,
                                       baseURL: baseURL,
                                       logURL: logURL)
                clientLog("started \(profile.id) on port \(port)")
                return baseURL
            }
            try await Task.sleep(for: .milliseconds(500))
        }
        terminate(process)
        throw HarnessModelClientError.localEngineFailed(
            "the server did not become healthy in \(Int(options.startupTimeout)) s; "
                + "log tail:\n\(logTail(logURL))")
    }

    private func isHealthy(baseURL: URL) async -> Bool {
        var request = URLRequest(url: baseURL.appendingPathComponent("health"))
        request.timeoutInterval = 5
        do {
            let (_, response) = try await session.data(for: request)
            return (response as? HTTPURLResponse)?.statusCode == 200
        } catch {
            return false
        }
    }

    private func stopEngine() {
        guard let engine else { return }
        self.engine = nil
        clientLog("stopping \(engine.profileID) "
                  + "(pid \(engine.process.processIdentifier))")
        terminate(engine.process)
    }

    /// SIGTERM, wait up to five seconds, then SIGKILL. The handler is
    /// installed before `terminate()` so a fast exit cannot be missed.
    private func terminate(_ process: Process) {
        guard process.isRunning else { return }
        let done = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in done.signal() }
        process.terminate()
        if done.wait(timeout: .now() + 5) == .timedOut {
            kill(process.processIdentifier, SIGKILL)
        }
    }

    // MARK: - Ports, models, client log

    private func availablePort(near preferred: Int) -> Int? {
#if canImport(Darwin)
        let upper = min(preferred + 32, 65_535)
        guard preferred >= 1, preferred <= upper else { return nil }
        for port in preferred...upper where isPortAvailable(port) {
            return port
        }
        return nil
#else
        return preferred
#endif
    }

#if canImport(Darwin)
    private func isPortAvailable(_ port: Int) -> Bool {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var reuse: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR,
                   &reuse, socklen_t(MemoryLayout<Int32>.size))
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = in_port_t(UInt16(port).bigEndian)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        let result = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        return result == 0
    }
#endif

    private struct ModelList: Decodable {
        struct Entry: Decodable { var id: String }
        var data: [Entry]
    }

    private func modelIDs(baseURL: URL) async -> [String]? {
        var request = URLRequest(
            url: baseURL.appendingPathComponent("v1/models"))
        request.timeoutInterval = 5
        guard let (data, response) = try? await session.data(for: request),
              (response as? HTTPURLResponse)?.statusCode == 200,
              let list = try? JSONDecoder().decode(ModelList.self, from: data)
        else { return nil }
        return list.data.map(\.id)
    }

    /// A small sidecar log beside the server logs, so a run that picks a
    /// different port (or stops a stale engine) leaves a trace.
    private func clientLog(_ message: String) {
        guard let directory = options.logDirectory else { return }
        do {
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            let url = directory.appendingPathComponent("client.log")
            let line = "[\(Date().ISO8601Format())] \(message)\n"
            if FileManager.default.fileExists(atPath: url.path) {
                let handle = try FileHandle(forWritingTo: url)
                defer { try? handle.close() }
                try handle.seekToEnd()
                try handle.write(contentsOf: Data(line.utf8))
            } else {
                try Data(line.utf8).write(to: url)
            }
        } catch {
            // Logging must never fail a run.
        }
    }

    private func logTail(_ url: URL, bytes: Int = 2_000) -> String {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return "" }
        defer { try? handle.close() }
        let size = (try? handle.seekToEnd()) ?? 0
        let start = size > UInt64(bytes) ? size - UInt64(bytes) : 0
        try? handle.seek(toOffset: start)
        let data = (try? handle.readToEnd()) ?? Data()
        return String(decoding: data, as: UTF8.self)
    }
}
