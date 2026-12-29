import Foundation

/// The outcome of a verify command. `output` is the tail of the combined
/// stdout/stderr, which is what the reviewer and the next attempt are shown.
public struct HarnessVerifyResult: Sendable, Equatable {
    public let command: String
    public let exitCode: Int32
    public let timedOut: Bool
    public let seconds: Double
    public let output: String

    public var passed: Bool { !timedOut && exitCode == 0 }
}

public enum HarnessVerifierError: Error, Equatable, CustomStringConvertible {
    case launchFailed(String)
    case outputUnavailable(String)

    public var description: String {
        switch self {
        case .launchFailed(let message): return "could not launch the verify command: \(message)"
        case .outputUnavailable(let message): return "could not read the verify output: \(message)"
        }
    }
}

/// Runs model-authored shell commands inside the workspace, with a timeout
/// and a bounded output tail. Confirmation is the caller's job: the runner
/// asks the interaction before calling this.
public struct HarnessVerifier: Sendable {
    public let workspace: URL
    public var timeout: TimeInterval
    public var outputLimit: Int

    public init(workspace: URL, timeout: TimeInterval = 600, outputLimit: Int = 4_000) {
        self.workspace = workspace
        self.timeout = timeout
        self.outputLimit = outputLimit
    }

    public func run(_ command: String) throws -> HarnessVerifyResult {
        let outputURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("finch-harness-verify-\(UUID().uuidString).log")
        FileManager.default.createFile(atPath: outputURL.path, contents: nil)
        defer { try? FileManager.default.removeItem(at: outputURL) }

        let writeHandle: FileHandle
        do {
            writeHandle = try FileHandle(forWritingTo: outputURL)
        } catch {
            throw HarnessVerifierError.outputUnavailable("\(error)")
        }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/zsh")
        process.arguments = ["-lc", command]
        process.currentDirectoryURL = workspace
        process.standardOutput = writeHandle
        process.standardError = writeHandle

        let finished = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in finished.signal() }
        let started = Date()
        do {
            try process.run()
        } catch {
            try? writeHandle.close()
            throw HarnessVerifierError.launchFailed("\(error)")
        }

        var timedOut = false
        if finished.wait(timeout: .now() + timeout) == .timedOut {
            timedOut = true
            process.terminate()
            if finished.wait(timeout: .now() + 2) == .timedOut {
                kill(process.processIdentifier, SIGKILL)
                _ = finished.wait(timeout: .now() + 2)
            }
        }
        let seconds = Date().timeIntervalSince(started)
        try? writeHandle.close()

        let output = readTail(of: outputURL)
        return HarnessVerifyResult(
            command: command,
            exitCode: timedOut ? -1 : process.terminationStatus,
            timedOut: timedOut,
            seconds: seconds,
            output: output)
    }

    private func readTail(of url: URL) -> String {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return "" }
        defer { try? handle.close() }
        let size = (try? handle.seekToEnd()) ?? 0
        let limit = UInt64(max(outputLimit, 0))
        let start = size > limit ? size - limit : 0
        try? handle.seek(toOffset: start)
        let data = (try? handle.readToEnd()) ?? Data()
        let text = String(decoding: data, as: UTF8.self)
        return start > 0 ? "…(truncated)\n" + text : text
    }
}
