import Foundation
import FinchCodeHarness

/// The code workspace: confined reads and atomic writes. All task and edit
/// paths are relative to this root; a path that resolves outside it is
/// rejected before any filesystem call.
public struct HarnessWorkspace: Sendable {
    public let root: URL
    /// Files larger than this are refused rather than loaded: a task that
    /// needs a bigger file is a planning error for a small-context coder.
    public var maximumReadBytes: Int

    public init(root: URL, maximumReadBytes: Int = 2 << 20) {
        self.root = root.standardizedFileURL
        self.maximumReadBytes = maximumReadBytes
    }

    public enum PathError: Error, Equatable, CustomStringConvertible {
        case empty
        case absolute(String)
        case escapes(String)
        case fileTooLarge(path: String, bytes: Int, limit: Int)

        public var description: String {
            switch self {
            case .empty: return "an empty workspace path"
            case .absolute(let path): return "path '\(path)' is absolute"
            case .escapes(let path): return "path '\(path)' escapes the workspace"
            case .fileTooLarge(let path, let bytes, let limit):
                return "file '\(path)' is \(bytes) B, over the \(limit) B read limit"
            }
        }
    }

    /// The confined absolute URL for a workspace-relative path. The path is
    /// appended explicitly (not resolved relative to the root URL) so the
    /// result does not depend on whether the root exists yet.
    public func resolve(_ relativePath: String) throws -> URL {
        guard !relativePath.isEmpty else { throw PathError.empty }
        guard !relativePath.hasPrefix("/") else {
            throw PathError.absolute(relativePath)
        }
        let candidate = root.appendingPathComponent(relativePath).standardizedFileURL
        let rootPath = root.path
        let candidatePath = candidate.path
        guard candidatePath == rootPath
                || candidatePath.hasPrefix(rootPath + "/") else {
            throw PathError.escapes(relativePath)
        }
        return candidate
    }

    public func exists(_ relativePath: String) -> Bool {
        guard let url = try? resolve(relativePath) else { return false }
        return FileManager.default.fileExists(atPath: url.path)
    }

    /// Contents, or nil when the file does not exist. Throws when the path is
    /// invalid or the file is over the read limit.
    public func read(_ relativePath: String) throws -> String? {
        let url = try resolve(relativePath)
        let attributes = try? FileManager.default.attributesOfItem(atPath: url.path)
        guard let size = attributes?[.size] as? NSNumber else { return nil }
        guard size.intValue <= maximumReadBytes else {
            throw PathError.fileTooLarge(path: relativePath,
                                         bytes: size.intValue,
                                         limit: maximumReadBytes)
        }
        guard let data = try? Data(contentsOf: url) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    public func write(_ relativePath: String, contents: String) throws {
        let url = try resolve(relativePath)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(contents.utf8).write(to: url, options: .atomic)
    }

    /// The existing files among `paths` as prompt excerpts. Missing files are
    /// simply absent; the caller names them in the stage context so the coder
    /// knows it is creating them.
    public func excerpts(for paths: [String]) throws -> [HarnessExcerpt] {
        var excerpts: [HarnessExcerpt] = []
        for path in paths {
            if let contents = try read(path) {
                excerpts.append(HarnessExcerpt(path: path, content: contents))
            }
        }
        return excerpts
    }

    public func missingFiles(among paths: [String]) -> [String] {
        paths.filter { !exists($0) }
    }
}
