import Foundation

/// A coarse, deterministic reading of a verify failure's tail. The coder
/// still sees the full output; this tag exists so the prompt can say what
/// kind of repair is likely needed and so the runner can decide whether a
/// dependency install is worth retrying.
public enum HarnessFailureKind: String, Codable, Sendable, Equatable {
    case missingCommand = "missing command"
    case missingDependency = "missing dependency"
    case toolchainVersion = "toolchain version"
    case permission = "permission"
    case timeout = "timeout"
    case build = "build"
    case test = "test"
    case unknown = "unknown"

    /// Guidance appended to the failure note shown to the next coder attempt.
    public var guidance: String {
        switch self {
        case .missingCommand, .missingDependency:
            return "This looks like an environment or dependency problem. On a retry, use a finch-run block with the project's install or upgrade command (for example `npm install` or `npm install next@15`)."
        case .toolchainVersion:
            return "The installed tool or package version is incompatible with the generated files. On a retry, use a finch-run block to install a compatible version."
        case .permission:
            return "A path or executable is not writable. Fix the command or file permissions inside the workspace."
        case .timeout:
            return "The command exceeded its time limit. Reduce the work or raise the timeout."
        case .build, .test, .unknown:
            return "Fix the reported source error; this is not necessarily an environment issue."
        }
    }
}

public enum HarnessFailureClassifier {
    public static func classify(_ text: String,
                                exitCode: Int32? = nil) -> HarnessFailureKind {
        let lowered = text.lowercased()
        if exitCode == 127
            || lowered.contains("command not found")
            || lowered.contains("exit 127") {
            return .missingCommand
        }
        if lowered.contains("cannot find module")
            || lowered.contains("module_not_found")
            || lowered.contains("modulenotfounderror")
            || lowered.contains("no module named")
            || lowered.contains("could not find a version that satisfies")
            || lowered.contains("is not installed")
            || lowered.contains("package not found")
            || (lowered.contains("err_module_not_found")) {
            return .missingDependency
        }
        if (lowered.contains("next.config.ts") && lowered.contains("not supported"))
            || lowered.contains("unsupported engine")
            || lowered.contains("requires node")
            || lowered.contains("engine \"node\"")
            || (lowered.contains("incompatible") && lowered.contains("version")) {
            return .toolchainVersion
        }
        if lowered.contains("permission denied")
            || lowered.contains("eacces")
            || lowered.contains("operation not permitted") {
            return .permission
        }
        if lowered.contains("timed out") || lowered.contains("timeout") {
            return .timeout
        }
        if lowered.contains("failed to compile")
            || lowered.contains("build failed")
            || lowered.contains("compilation failed")
            || lowered.contains("error ts") {
            return .build
        }
        if lowered.contains("test failed")
            || lowered.contains("tests failed")
            || lowered.contains("assertionerror")
            || lowered.contains("assertion failed") {
            return .test
        }
        return .unknown
    }

    /// The failure kind for a verify note. Notes carry the command output and
    /// often an `exit N` prefix, so the classifier reads the same text the
    /// coder does.
    public static func classify(note: String) -> HarnessFailureKind {
        classify(note, exitCode: nil)
    }
}
