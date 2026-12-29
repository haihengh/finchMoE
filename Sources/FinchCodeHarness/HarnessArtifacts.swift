import Foundation

/// Kinds of artifact a run writes. The kind decides the directory; the name
/// decides the file. Artifacts are plain text (Markdown or JSON) on purpose:
/// they are the harness's memory, its audit log, and what a human reviews at
/// the gates.
public enum HarnessArtifactKind: String, Codable, CaseIterable, Sendable {
    case vision
    case concept
    case plan
    /// A task card, one file per task (`tasks/0001.md`).
    case task
    case implementation
    case review
    case verification
    case release

    public var directory: String {
        switch self {
        case .vision: return "vision"
        case .concept: return "concept"
        case .plan: return "plan"
        case .task: return "tasks"
        case .implementation: return "implementation"
        case .review: return "review"
        case .verification: return "verification"
        case .release: return "release"
        }
    }
}

public enum HarnessArtifactError: Error, Equatable, CustomStringConvertible {
    case invalidName(String)
    case invalidPath(String)
    case missing(String)

    public var description: String {
        switch self {
        case .invalidName(let name):
            return "artifact name '\(name)' must be 1-128 characters of letters, digits, '.', '_' or '-'"
        case .invalidPath(let path):
            return "artifact path '\(path)' is not a confined relative path"
        case .missing(let path):
            return "artifact '\(path)' does not exist"
        }
    }
}

/// Files under the project's `harness/` directory. Everything the harness
/// writes goes through here so path confinement and atomic replacement are
/// enforced in one place.
public struct HarnessArtifactStore: Sendable {
    public let root: URL

    public init(root: URL) {
        self.root = root
    }

    // MARK: - Paths

    public static func validateName(_ name: String) throws {
        guard !name.isEmpty, name.count <= 128 else {
            throw HarnessArtifactError.invalidName(name)
        }
        let allowed = CharacterSet(charactersIn:
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
        guard name.unicodeScalars.allSatisfy(allowed.contains) else {
            throw HarnessArtifactError.invalidName(name)
        }
        guard name != ".", name != ".." else {
            throw HarnessArtifactError.invalidName(name)
        }
    }

    /// A relative path under the store root. Rejected: absolute paths, empty
    /// components, `..`, and characters outside the artifact alphabet.
    public static func validateRelativePath(_ path: String) throws {
        guard !path.isEmpty, !path.hasPrefix("/") else {
            throw HarnessArtifactError.invalidPath(path)
        }
        let components = path.split(separator: "/", omittingEmptySubsequences: false)
        guard !components.isEmpty else {
            throw HarnessArtifactError.invalidPath(path)
        }
        for component in components {
            try validateName(String(component))
        }
    }

    public func url(for relativePath: String) throws -> URL {
        try Self.validateRelativePath(relativePath)
        return root.appendingPathComponent(relativePath)
    }

    // MARK: - Writes and reads

    /// Writes `contents` at `<kind>/<name>` and returns the relative path.
    /// Atomic: a crash mid-write leaves the old artifact intact.
    @discardableResult
    public func write(kind: HarnessArtifactKind,
                      name: String,
                      contents: String) throws -> String {
        try Self.validateName(name)
        let relativePath = "\(kind.directory)/\(name)"
        let destination = try url(for: relativePath)
        try FileManager.default.createDirectory(
            at: destination.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        try Data(contents.utf8).write(to: destination, options: .atomic)
        return relativePath
    }

    public func read(_ relativePath: String) throws -> String {
        let source = try url(for: relativePath)
        guard let data = try? Data(contentsOf: source),
              let text = String(data: data, encoding: .utf8) else {
            throw HarnessArtifactError.missing(relativePath)
        }
        return text
    }

    public func exists(_ relativePath: String) throws -> Bool {
        let candidate = try url(for: relativePath)
        return FileManager.default.fileExists(atPath: candidate.path)
    }

    /// The store's contents as paths relative to the root, for diagnostics
    /// and tests. Missing directories are simply absent.
    public func list() -> [String] {
        let fileManager = FileManager.default
        let resolvedRoot = root.resolvingSymlinksInPath().pathComponents
        guard let enumerator = fileManager.enumerator(
            at: root,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]) else {
            return []
        }
        var paths: [String] = []
        for case let url as URL in enumerator {
            let values = try? url.resourceValues(forKeys: [.isRegularFileKey])
            guard values?.isRegularFile == true else { continue }
            let components = url.resolvingSymlinksInPath().pathComponents
            guard components.count > resolvedRoot.count else { continue }
            paths.append(components.dropFirst(resolvedRoot.count)
                .joined(separator: "/"))
        }
        return paths.sorted()
    }
}

/// The workflow state file (`state.json`) at the root of the harness
/// directory. Kept separate from the artifact store so a runner can list or
/// inspect artifacts without understanding the project schema.
public struct HarnessProjectStore: Sendable {
    public let root: URL
    public static let fileName = "state.json"

    public init(root: URL) {
        self.root = root
    }

    public var stateURL: URL { root.appendingPathComponent(Self.fileName) }

    public func exists() -> Bool {
        FileManager.default.fileExists(atPath: stateURL.path)
    }

    public func save(_ project: HarnessProject) throws {
        try FileManager.default.createDirectory(
            at: root, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(project)
        try data.write(to: stateURL, options: .atomic)
    }

    public func load() throws -> HarnessProject {
        let data = try Data(contentsOf: stateURL)
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try decoder.decode(HarnessProject.self, from: data)
    }
}
