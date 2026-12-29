import Foundation

/// What kind of build system the workspace looks like, and how the harness
/// can prepare it before a verify command runs.
///
/// Detection is deliberately file-based and conservative: it only names an
/// install command for Node projects, because `node_modules` is the one
/// dependency store the harness can prove is missing. Python, Rust, and Go
/// are reported so the coder prompt can mention them, but their installs stay
/// with the project's own tool or a human-approved repair command.
public struct HarnessEnvironment: Sendable, Equatable {
    public enum Kind: String, Codable, Sendable, Equatable {
        case node
        case python
        case rust
        case go
        case unknown
    }

    public var kind: Kind
    /// `npm`, `pnpm`, `yarn`, or `bun` for Node projects.
    public var packageManager: String?
    /// The command the harness may run before verify, e.g. `npm install`.
    public var installCommand: String?
    /// Stable hash of package.json plus every lockfile; changes trigger a
    /// fresh install.
    public var fingerprint: String?
    public var nodeModulesPresent: Bool
    public var summary: String

    public init(kind: Kind,
                packageManager: String? = nil,
                installCommand: String? = nil,
                fingerprint: String? = nil,
                nodeModulesPresent: Bool = false,
                summary: String) {
        self.kind = kind
        self.packageManager = packageManager
        self.installCommand = installCommand
        self.fingerprint = fingerprint
        self.nodeModulesPresent = nodeModulesPresent
        self.summary = summary
    }

    /// A one-line fact the coder prompt can include in its current state.
    public var promptLine: String {
        if kind == .node, let packageManager {
            let state = nodeModulesPresent ? "dependencies present" : "dependencies missing"
            return "Node project using \(packageManager) (\(state)). The harness installs dependencies before verify when package.json or a lockfile changes."
        }
        return summary
    }
}

public enum HarnessEnvironmentProbe {
    private static let packageFiles = [
        "package.json",
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "bun.lockb",
        "bun.lock",
    ]

    public static func detect(at root: URL) -> HarnessEnvironment {
        let fm = FileManager.default
        func exists(_ name: String) -> Bool {
            fm.fileExists(atPath: root.appendingPathComponent(name).path)
        }

        if exists("package.json") {
            let manager = packageManager(at: root)
            let present = nodeModulesPresent(at: root)
            return HarnessEnvironment(
                kind: .node,
                packageManager: manager,
                installCommand: "\(manager) install",
                fingerprint: fingerprint(at: root),
                nodeModulesPresent: present,
                summary: "Node project using \(manager); \(present ? "dependencies are present" : "node_modules is missing").")
        }
        if exists("pyproject.toml") || exists("requirements.txt") {
            return HarnessEnvironment(
                kind: .python,
                summary: "Python project; dependencies are managed by the project's own tool.")
        }
        if exists("Cargo.toml") {
            return HarnessEnvironment(
                kind: .rust,
                summary: "Rust project; cargo resolves dependencies during build and test.")
        }
        if exists("go.mod") {
            return HarnessEnvironment(
                kind: .go,
                summary: "Go project; the go tool resolves modules during build and test.")
        }
        return HarnessEnvironment(
            kind: .unknown,
            summary: "No recognized build system at the workspace root.")
    }

    /// Node only: the manager named in package.json wins, then the first
    /// lockfile in precedence order, then npm.
    public static func packageManager(at root: URL) -> String {
        if let data = try? Data(contentsOf: root.appendingPathComponent("package.json")),
           let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let spec = object["packageManager"] as? String {
            let name = spec.split(separator: "@", maxSplits: 1)
                .first.map(String.init)?.lowercased()
            if let name, ["npm", "pnpm", "yarn", "bun"].contains(name) {
                return name
            }
        }
        let fm = FileManager.default
        for (file, manager) in [("pnpm-lock.yaml", "pnpm"),
                                ("yarn.lock", "yarn"),
                                ("bun.lockb", "bun"),
                                ("bun.lock", "bun"),
                                ("package-lock.json", "npm")] {
            if fm.fileExists(atPath: root.appendingPathComponent(file).path) {
                return manager
            }
        }
        return "npm"
    }

    public static func nodeModulesPresent(at root: URL) -> Bool {
        var isDirectory: ObjCBool = false
        let path = root.appendingPathComponent("node_modules").path
        return FileManager.default.fileExists(atPath: path,
                                             isDirectory: &isDirectory)
            && isDirectory.boolValue
    }

    /// FNV-1a over the package and lock files. This is a change detector, not
    /// a security hash; the stamp only decides whether to run an idempotent
    /// install again.
    public static func fingerprint(at root: URL) -> String? {
        var hash: UInt64 = 14_695_981_039_346_656_037
        var sawFile = false
        for name in packageFiles {
            guard let data = try? Data(contentsOf: root.appendingPathComponent(name))
            else { continue }
            sawFile = true
            for byte in Data(name.utf8) {
                hash = (hash ^ UInt64(byte)) &* 1_099_511_628_211
            }
            for byte in data {
                hash = (hash ^ UInt64(byte)) &* 1_099_511_628_211
            }
        }
        return sawFile ? String(hash, radix: 16) : nil
    }
}
