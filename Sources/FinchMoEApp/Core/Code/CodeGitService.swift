import Foundation

public struct CodeDiffResult: Equatable, Sendable {
    public var text: String
    public var isRepository: Bool
    public var error: String?

    public init(text: String, isRepository: Bool, error: String? = nil) {
        self.text = text
        self.isRepository = isRepository
        self.error = error
    }
}

/// Read-only `git diff` for the Code tab. It runs as a child process because
/// the current Mac build is unsandboxed; iOS gets a clear unavailable result.
public struct CodeGitService: Sendable {
    public static let maximumDiffBytes = 4_000_000
    public static let timeout: TimeInterval = 10

    public init() {}

    public func diff(workspace: URL) async -> CodeDiffResult {
        #if canImport(AppKit)
        return await Task.detached(priority: .userInitiated) {
            Self.runDiff(workspace: workspace)
        }.value
        #else
        return CodeDiffResult(
            text: "",
            isRepository: false,
            error: "Diff is available in the Mac app.")
        #endif
    }

    /// A short, synchronous working-tree summary used in the Code prompt.
    /// Runs only on macOS, where the app is unsandboxed.
    public static func statusSummary(workspace: URL,
                                     maximumCharacters: Int = 1_500,
                                     timeout: TimeInterval = 0.75) -> String? {
        #if canImport(AppKit)
        let fileManager = FileManager.default
        let root = workspace.standardizedFileURL.resolvingSymlinksInPath()
        var isDirectory: ObjCBool = false
        guard fileManager.fileExists(atPath: root.path,
                                     isDirectory: &isDirectory),
              isDirectory.boolValue else {
            return nil
        }
        let gitURL = URL(fileURLWithPath: "/usr/bin/git")
        guard fileManager.isExecutableFile(atPath: gitURL.path) else {
            return nil
        }
        // The workspace may be a subfolder of the repository; asking git is
        // more reliable than looking for a `.git` marker at its root.
        let inside = runGit(
            gitURL: gitURL, root: root,
            arguments: ["rev-parse", "--is-inside-work-tree"],
            timeout: timeout)
        guard inside.status == 0,
              inside.text.trimmingCharacters(in: .whitespacesAndNewlines)
                == "true" else {
            return nil
        }
        let result = runGit(
            gitURL: gitURL, root: root,
            arguments: ["status", "--short", "--branch",
                        "--untracked-files=normal", "--", "."],
            timeout: timeout)
        guard result.status == 0 else { return nil }
        let text = result.text.trimmingCharacters(
            in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return nil }
        return String(text.prefix(max(200, maximumCharacters)))
        #else
        return nil
        #endif
    }

    #if canImport(AppKit)
    private static func runDiff(workspace: URL) -> CodeDiffResult {
        let fileManager = FileManager.default
        let root = workspace.standardizedFileURL
        var isDirectory: ObjCBool = false
        guard fileManager.fileExists(atPath: root.path,
                                     isDirectory: &isDirectory),
              isDirectory.boolValue else {
            return CodeDiffResult(
                text: "", isRepository: false,
                error: "The workspace folder is no longer available.")
        }
        let gitURL = URL(fileURLWithPath: "/usr/bin/git")
        guard fileManager.isExecutableFile(atPath: gitURL.path) else {
            // This path only runs on macOS (iOS returns its own
            // unavailable result from `diff`), so /usr/bin/git is the
            // honest diagnostic there.
            return CodeDiffResult(
                text: "", isRepository: false,
                error: "git was not found at /usr/bin/git.")
        }

        // The workspace may be a subfolder of the repository, so a `.git`
        // marker at its root is not required. `--relative` keeps the diff to
        // the chosen folder and makes the paths match the file tree.
        let inside = runGit(
            gitURL: gitURL, root: root,
            arguments: ["rev-parse", "--is-inside-work-tree"])
        guard inside.status == 0,
              inside.text.trimmingCharacters(in: .whitespacesAndNewlines)
                == "true" else {
            return CodeDiffResult(text: "", isRepository: false)
        }

        var pieces: [String] = []
        var errors: [String] = []

        let head = runGit(gitURL: gitURL, root: root,
                          arguments: ["rev-parse", "--verify", "--quiet", "HEAD"])
        if head.status == 0 {
            let tracked = runGit(
                gitURL: gitURL, root: root,
                arguments: ["diff", "--no-color", "--no-ext-diff",
                            "--unified=3", "--relative", "HEAD", "--", "."])
            if tracked.status == 0 {
                if !tracked.text.isEmpty { pieces.append(tracked.text) }
            } else {
                errors.append(tracked.text)
            }
        } else {
            // No commits yet: compare the index and the working tree
            // separately; neither command has a HEAD to compare against.
            for arguments in [
                ["diff", "--no-color", "--no-ext-diff", "--unified=3",
                 "--relative", "--cached", "--", "."],
                ["diff", "--no-color", "--no-ext-diff", "--unified=3",
                 "--relative", "--", "."],
            ] {
                let result = runGit(gitURL: gitURL, root: root,
                                    arguments: arguments)
                if result.status == 0 {
                    if !result.text.isEmpty { pieces.append(result.text) }
                } else {
                    errors.append(result.text)
                }
            }
        }

        // `git diff` never includes untracked files, which is what a brand
        // new prototype page looks like. Render each one as a new-file diff.
        let untracked = runGit(
            gitURL: gitURL, root: root,
            arguments: ["-c", "core.quotepath=false",
                        "ls-files", "--others", "--exclude-standard",
                        "-z", "--", "."])
        if untracked.status == 0 {
            let paths = untracked.text
                .split(separator: "\0", omittingEmptySubsequences: true)
                .map(String.init)
            for path in paths.prefix(200) {
                let components = path.split(separator: "/")
                    .map(String.init)
                if components.contains(where: {
                    CodeFileService.ignoredDirectoryNames.contains($0)
                }) {
                    continue
                }
                let fileURL = root.appendingPathComponent(path)
                let values = try? fileURL.resourceValues(
                    forKeys: [.fileSizeKey, .isDirectoryKey])
                if values?.isDirectory == true { continue }
                if let size = values?.fileSize, size > 2_000_000 {
                    pieces.append(
                        "diff --git a/\(path) b/\(path)\n"
                        + "new file\n[index too large to display]")
                    continue
                }
                let result = runGit(
                    gitURL: gitURL, root: root,
                    arguments: ["diff", "--no-color", "--no-ext-diff",
                                "--unified=3", "--no-index",
                                "--", "/dev/null", path])
                // `--no-index` reports a difference with status 1.
                if result.status == 0 || result.status == 1 {
                    if !result.text.isEmpty { pieces.append(result.text) }
                } else if !result.text.isEmpty {
                    errors.append(result.text)
                }
            }
        }

        if pieces.isEmpty, let firstError = errors.first {
            return CodeDiffResult(
                text: "",
                isRepository: true,
                error: firstError.trimmingCharacters(
                    in: .whitespacesAndNewlines))
        }
        let text = pieces.joined(separator: "\n")
        return CodeDiffResult(
            text: String(text.prefix(maximumDiffBytes)),
            isRepository: true)
    }

    private struct GitRun {
        var status: Int32
        var text: String
    }

    private static func runGit(gitURL: URL, root: URL,
                               arguments: [String],
                               timeout: TimeInterval = Self.timeout) -> GitRun {
        let process = Process()
        process.executableURL = gitURL
        process.arguments = arguments
        process.currentDirectoryURL = root
        var environment = ProcessInfo.processInfo.environment
        environment["GIT_PAGER"] = "cat"
        environment["GIT_OPTIONAL_LOCKS"] = "0"
        environment["LC_ALL"] = "C"
        process.environment = environment

        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe

        do {
            try process.run()
        } catch {
            return GitRun(status: -1, text: "Could not run git: \(error)")
        }

        let watchdog = DispatchWorkItem {
            if process.isRunning { process.terminate() }
        }
        DispatchQueue.global().asyncAfter(deadline: .now() + timeout,
                                          execute: watchdog)
        defer { watchdog.cancel() }

        var data = Data()
        let handle = pipe.fileHandleForReading
        while true {
            guard let chunk = try? handle.read(upToCount: 65_536),
                  !chunk.isEmpty else { break }
            data.append(chunk)
            if data.count > maximumDiffBytes {
                process.terminate()
                break
            }
        }
        process.waitUntilExit()
        return GitRun(
            status: process.terminationStatus,
            text: String(data: data, encoding: .utf8) ?? "")
    }
    #endif
}
