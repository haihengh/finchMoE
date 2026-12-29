import Foundation

/// A deliberately conservative heuristic for the approval gate: does this
/// model-authored command *appear* to stay inside the workspace? Commands
/// that reference paths outside the workspace, home-directory shortcuts,
/// shell substitution, or system-modifying tools are treated as outside, so
/// the human is asked again. False negatives are fine (an extra prompt);
/// false positives are what this exists to avoid.
///
/// It is not a sandbox. A command such as `npm run build` executes whatever
/// the project's package scripts contain, so auto-approving in-workspace
/// commands is a trust decision about the project, not a guarantee.
public enum HarnessCommandClassifier {
    /// Shell constructs that can hide a path or run arbitrary code, and
    /// tools that change the machine outside the workspace.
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

        // Every absolute-path token must lie inside the workspace. /dev/null
        // and the standard streams are allowed: they are common, harmless
        // redirection targets and touch nothing outside.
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

    /// Commands a model may never run as an environment repair, even when the
    /// human chose "approve all". The approval gate is the real control; this
    /// is a last-resort guard against a catastrophic model mistake.
    private static let forbiddenRepairMarkers = [
        "sudo ", "rm -rf /", "rm -fr /", "mkfs", "dd if=",
        "shutdown", "reboot", "launchctl ", "diskutil ", "security ",
        "osascript ", ":(){", "chmod -r 777 /",
        "| sh", "| bash", "| zsh",
        "git push", "git reset --hard", "git clean -fd",
        "git checkout", "git restore", "git stash",
    ]

    public static func isForbiddenRepair(_ command: String) -> Bool {
        let lowered = command.lowercased()
        return forbiddenRepairMarkers.contains(where: { lowered.contains($0) })
    }

    /// Commands that only inspect the workspace. The coder cannot see their
    /// output, so accepting them as a "repair" is misleading and wastes a
    /// retry; the repair channel is for installs/upgrades and other changes.
    public static func isReadOnlyDiagnostic(_ command: String) -> Bool {
        let trimmed = command.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        guard !trimmed.isEmpty else { return false }
        if trimmed.hasPrefix("npm ls") || trimmed.hasPrefix("npm list") {
            return true
        }
        let first = trimmed.split(whereSeparator: { $0 == " " || $0 == "\t" })
            .first.map(String.init) ?? ""
        let tools: Set<String> = [
            "cat", "ls", "pwd", "which", "head", "tail", "find", "grep",
            "tree", "du", "stat", "file", "wc", "printenv", "env",
        ]
        return tools.contains(first)
    }
}
