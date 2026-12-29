import Foundation

/// A shell command the model proposed in a `finch-run` block. The app asks
/// the user to approve it before running anything in the workspace.
public enum CodeCommandParser {
    private static let tag = "finch-run"

    public static func commands(in text: String) -> [String] {
        let lines = text.components(separatedBy: "\n")
        var commands: [String] = []
        var index = 0
        while index < lines.count {
            guard let opening = fence(in: lines[index]),
                  isRunFence(opening.info) else {
                index += 1
                continue
            }
            var body: [String] = []
            var cursor = index + 1
            var closed = false
            while cursor < lines.count {
                if isClosingFence(lines[cursor],
                                  character: opening.character,
                                  count: opening.count) {
                    closed = true
                    break
                }
                body.append(lines[cursor])
                cursor += 1
            }
            guard closed else { break }
            let command = body.joined(separator: "\n")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !command.isEmpty, !commands.contains(command) {
                commands.append(command)
            }
            index = cursor + 1
        }
        return commands
    }

    private static func isRunFence(_ info: String) -> Bool {
        let trimmed = info.trimmingCharacters(in: .whitespaces).lowercased()
        return trimmed == tag
            || trimmed.hasPrefix(tag + " ")
            || trimmed.hasPrefix(tag + ":")
            || trimmed.hasPrefix(tag + "\t")
    }

    private struct Fence {
        var character: Character
        var count: Int
        var info: String
    }

    private static func fence(in line: String) -> Fence? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard let first = trimmed.first,
              first == "`" || first == "~" else { return nil }
        let count = trimmed.prefix { $0 == first }.count
        guard count >= 3 else { return nil }
        let info = String(trimmed.dropFirst(count))
            .trimmingCharacters(in: .whitespaces)
        return Fence(character: first, count: count, info: info)
    }

    private static func isClosingFence(_ line: String,
                                       character: Character,
                                       count: Int) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return false }
        let run = trimmed.prefix { $0 == character }.count
        guard run >= count else { return false }
        return trimmed.dropFirst(run)
            .trimmingCharacters(in: .whitespaces).isEmpty
    }
}

/// What the human chose at the Code command approval gate.
public enum CodeCommandDecision: Sendable, Equatable {
    /// Run this command once; ask again for the next one.
    case runOnce
    /// Run this command and auto-approve later commands that the heuristic
    /// considers contained in the workspace, for the rest of this turn.
    case runAndApproveWorkspace
    /// Do not run this command.
    case skip
}

/// Result of one proposed command, stored in the transcript and fed back to
/// the model on its next turn.
public struct CodeCommandResult: Codable, Equatable, Sendable {
    public var command: String
    public var output: String
    public var exitCode: Int32
    public var timedOut: Bool
    public var seconds: Double
    public var skipped: Bool

    public var passed: Bool {
        !skipped && !timedOut && exitCode == 0
    }

    public var ran: Bool { !skipped }

    public init(command: String,
                output: String,
                exitCode: Int32,
                timedOut: Bool = false,
                seconds: Double = 0,
                skipped: Bool = false) {
        self.command = command
        self.output = output
        self.exitCode = exitCode
        self.timedOut = timedOut
        self.seconds = seconds
        self.skipped = skipped
    }

    public static func skipped(_ command: String) -> CodeCommandResult {
        CodeCommandResult(command: command, output: "",
                          exitCode: -1, skipped: true)
    }

    public static func failure(command: String,
                               message: String) -> CodeCommandResult {
        CodeCommandResult(command: command, output: message,
                          exitCode: -1)
    }

    public var promptText: String {
        let status: String
        if skipped {
            status = "skipped by user"
        } else if timedOut {
            status = "timed out"
        } else {
            status = "exit \(exitCode)"
        }
        let body = output.trimmingCharacters(in: .whitespacesAndNewlines)
        return "Command: \(command)\nStatus: \(status)\nOutput:\n"
            + (body.isEmpty ? "(no output)" : body)
    }
}

public enum CodeCommandPrompts {
    public static func resultsText(_ results: [CodeCommandResult]) -> String {
        results.map(\.promptText).joined(separator: "\n\n")
    }

    public static func continuation(_ results: [CodeCommandResult]) -> String {
        """
        Command results from the commands you proposed:

        \(resultsText(results))

        Continue the task using these results. If you need another command, \
        emit another finch-run block. If you need to change files, emit \
        finch-file or finch-copy blocks. Otherwise give the final answer \
        without a finch-run block.
        """
    }
}

/// Conservative heuristic used for the approval card and "Approve In
/// Workspace" policy. It is not a sandbox: commands such as `npm run build`
/// execute project code, so approving is a trust decision.
public enum CodeCommandSafety {
    private static let outsideMarkers = [
        "$(", "`", "../", "~/", "$home", "${home}",
        "eval ", "exec ", "source ",
        "sh -c", "bash -c", "zsh -c", "xargs",
        " -exec", " -execdir",
        "sudo ", "brew ", "launchctl ", "defaults ",
        "kill ", "killall ", "pkill ", "osascript ",
        "security ", "diskutil ", "mount ", "umount ",
        "softwareupdate ", "shutdown", "reboot",
        "systemsetup ", "spctl ", "csrutil ",
    ]

    public static func isWorkspaceContained(_ command: String,
                                            workspace: URL) -> Bool {
        let workspacePath = workspace.standardizedFileURL.path
        let lowered = command.lowercased()
        if outsideMarkers.contains(where: { lowered.contains($0) }) {
            return false
        }
        let separators = CharacterSet(charactersIn: " \t\n;|&()<>=,")
        for raw in command.components(separatedBy: separators) {
            let token = raw.trimmingCharacters(
                in: CharacterSet(charactersIn: "\"'"))
            guard token.hasPrefix("/") else { continue }
            if token == "/dev/null" || token == "/dev/stdout"
                || token == "/dev/stderr" {
                continue
            }
            let path = URL(fileURLWithPath: token).standardizedFileURL.path
            if path != workspacePath
                && !path.hasPrefix(workspacePath + "/") {
                return false
            }
        }
        return true
    }
}

/// Runs an approved model-authored command in the workspace root with a
/// timeout and bounded output. Only available on macOS; other platforms
/// report an unsupported error.
public struct CodeCommandRunner: Sendable {
    public static var isSupported: Bool {
        #if os(macOS)
        return true
        #else
        return false
        #endif
    }

    public let workspace: URL
    public var timeout: TimeInterval
    public var outputLimit: Int

    public init(workspace: URL,
                timeout: TimeInterval = 300,
                outputLimit: Int = 6_000) {
        self.workspace = workspace
        self.timeout = timeout
        self.outputLimit = outputLimit
    }

    public func run(_ command: String) throws -> CodeCommandResult {
        #if os(macOS)
        let outputURL = FileManager.default.temporaryDirectory
            .appendingPathComponent(
                "finch-code-command-\(UUID().uuidString).log")
        FileManager.default.createFile(atPath: outputURL.path,
                                       contents: nil)
        defer { try? FileManager.default.removeItem(at: outputURL) }

        let writeHandle = try FileHandle(forWritingTo: outputURL)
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
            throw CodeCommandError.launchFailed("\(error)")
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
        return CodeCommandResult(
            command: command,
            output: output,
            exitCode: timedOut ? -1 : process.terminationStatus,
            timedOut: timedOut,
            seconds: seconds)
        #else
        throw CodeCommandError.unsupported
        #endif
    }

    #if os(macOS)
    private func readTail(of url: URL) -> String {
        guard let handle = try? FileHandle(forReadingFrom: url) else {
            return ""
        }
        defer { try? handle.close() }
        let size = (try? handle.seekToEnd()) ?? 0
        let limit = UInt64(max(outputLimit, 0))
        let start = size > limit ? size - limit : 0
        try? handle.seek(toOffset: start)
        let data = (try? handle.readToEnd()) ?? Data()
        let text = String(decoding: data, as: UTF8.self)
        return start > 0 ? "…(truncated)\n" + text : text
    }
    #endif
}

public enum CodeCommandError: Error, LocalizedError, Sendable {
    case unsupported
    case launchFailed(String)

    public var errorDescription: String? {
        switch self {
        case .unsupported:
            return "Running shell commands is only available in the Mac app."
        case .launchFailed(let message):
            return "Could not launch the command: \(message)"
        }
    }
}
