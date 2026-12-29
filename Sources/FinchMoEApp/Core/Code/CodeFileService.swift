import Foundation
import UniformTypeIdentifiers

/// What kind of preview a workspace file needs. Text-like files still travel
/// through `readFile`; images, video, and PDFs are loaded from their URL by the
/// native viewers.
public enum CodeFileKind: Equatable, Sendable {
    case text(language: String?)
    case markdown
    case html
    case svg
    case image
    case video
    case pdf
    case binary

    public var isTextual: Bool {
        switch self {
        case .text, .markdown, .html, .svg: return true
        case .image, .video, .pdf, .binary: return false
        }
    }

    public var language: String? {
        switch self {
        case .text(let language): return language
        case .markdown: return "markdown"
        case .html: return "html"
        case .svg: return "xml"
        case .image, .video, .pdf, .binary: return nil
        }
    }

    public var label: String {
        switch self {
        case .text(let language): return language?.uppercased() ?? "Text"
        case .markdown: return "Markdown"
        case .html: return "HTML"
        case .svg: return "SVG"
        case .image: return "Image"
        case .video: return "Video"
        case .pdf: return "PDF"
        case .binary: return "Binary"
        }
    }
}

public enum CodeFileError: Error, Equatable, LocalizedError, Sendable {
    case workspaceMissing
    case notADirectory
    case notAFile
    case outsideWorkspace
    case binaryFile
    case notText
    case tooLarge
    case invalidName
    case alreadyExists
    case cannotMove

    public var errorDescription: String? {
        switch self {
        case .workspaceMissing: return "The workspace folder is no longer available."
        case .notADirectory: return "That path is not a folder."
        case .notAFile: return "That path is not a file."
        case .outsideWorkspace: return "That path is outside the workspace."
        case .binaryFile: return "That file looks binary and cannot be shown as text."
        case .notText: return "That file is not valid UTF-8 text."
        case .tooLarge: return "That file is too large to open."
        case .invalidName: return "That file name is not valid."
        case .alreadyExists: return "A file or folder with that name already exists."
        case .cannotMove: return "That item cannot be moved there."
        }
    }
}

public struct CodeFileEntry: Identifiable, Hashable, Sendable {
    public var path: String
    public var name: String
    public var isDirectory: Bool
    public var size: Int64

    public var id: String { path }

    public init(path: String, name: String, isDirectory: Bool, size: Int64) {
        self.path = path
        self.name = name
        self.isDirectory = isDirectory
        self.size = size
    }
}

public struct CodeDirectoryListing: Sendable {
    public var entries: [CodeFileEntry]
    public var total: Int
    public var truncated: Bool

    public init(entries: [CodeFileEntry], total: Int, truncated: Bool) {
        self.entries = entries
        self.total = total
        self.truncated = truncated
    }
}

public struct CodeFileContents: Sendable {
    public var path: String
    public var text: String
    public var language: String?
    public var byteCount: Int
    public var truncated: Bool

    public init(path: String, text: String, language: String?,
                byteCount: Int, truncated: Bool) {
        self.path = path
        self.text = text
        self.language = language
        self.byteCount = byteCount
        self.truncated = truncated
    }
}

/// Filesystem access for the Code tab. Every path is resolved inside the
/// workspace root, and symlinks are resolved before the containment check.
public struct CodeFileService: Sendable {
    public static let maximumDirectoryEntries = 5_000
    public static let maximumFileBytes = 2_000_000

    /// Folders that are large, generated, or not useful to a code agent.
    public static let ignoredDirectoryNames: Set<String> = [
        ".git", ".build", ".swiftpm", ".gradle", "DerivedData",
        "node_modules", "Pods", "build", "dist", ".next", ".turbo",
    ]

    public init() {}

    public func resolve(workspace: URL,
                        relativePath: String) throws -> URL {
        let fileManager = FileManager.default
        let root = workspace.standardizedFileURL.resolvingSymlinksInPath()
        var isDirectory: ObjCBool = false
        guard fileManager.fileExists(atPath: root.path, isDirectory: &isDirectory),
              isDirectory.boolValue else {
            throw CodeFileError.workspaceMissing
        }
        guard !relativePath.hasPrefix("/") else {
            throw CodeFileError.outsideWorkspace
        }
        let components = relativePath.split(separator: "/",
                                            omittingEmptySubsequences: true)
        guard !components.contains(where: { $0 == ".." || $0 == "." }) else {
            throw CodeFileError.outsideWorkspace
        }
        let candidate = components.isEmpty
            ? root
            : root.appendingPathComponent(relativePath)
        let resolved = candidate.standardizedFileURL.resolvingSymlinksInPath()
        guard resolved.path == root.path
                || resolved.path.hasPrefix(root.path + "/") else {
            throw CodeFileError.outsideWorkspace
        }
        return resolved
    }

    public func directoryListing(workspace: URL,
                                 relativePath: String,
                                 showHidden: Bool) throws -> CodeDirectoryListing {
        let fileManager = FileManager.default
        let directory = try resolve(workspace: workspace,
                                    relativePath: relativePath)
        var isDirectory: ObjCBool = false
        guard fileManager.fileExists(atPath: directory.path,
                                     isDirectory: &isDirectory),
              isDirectory.boolValue else {
            throw CodeFileError.notADirectory
        }
        let keys: [URLResourceKey] = [.isDirectoryKey, .fileSizeKey]
        let urls = try fileManager.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: keys,
            options: [.skipsPackageDescendants])
        let root = workspace.standardizedFileURL.resolvingSymlinksInPath()
        let rootPrefix = root.path + "/"
        var entries: [CodeFileEntry] = []
        var total = 0
        for url in urls {
            let name = url.lastPathComponent
            if !showHidden && name.hasPrefix(".") { continue }
            if Self.ignoredDirectoryNames.contains(name) { continue }
            let values = try? url.resourceValues(forKeys: Set(keys))
            let isDirectory = values?.isDirectory ?? false
            let size = Int64(values?.fileSize ?? 0)
            total += 1
            guard entries.count < Self.maximumDirectoryEntries else { continue }
            let resolvedPath = url.standardizedFileURL
                .resolvingSymlinksInPath().path
            let relative = resolvedPath.hasPrefix(rootPrefix)
                ? String(resolvedPath.dropFirst(rootPrefix.count))
                : name
            entries.append(CodeFileEntry(
                path: relative,
                name: name,
                isDirectory: isDirectory,
                size: size))
        }
        entries.sort {
            if $0.isDirectory != $1.isDirectory { return $0.isDirectory }
            return $0.name.localizedStandardCompare($1.name) == .orderedAscending
        }
        return CodeDirectoryListing(
            entries: entries,
            total: total,
            truncated: total > entries.count)
    }

    public func isDirectory(workspace: URL, relativePath: String) -> Bool {
        guard let url = try? resolve(workspace: workspace,
                                     relativePath: relativePath) else {
            return false
        }
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path,
                                              isDirectory: &isDirectory)
            && isDirectory.boolValue
    }

    public func readFile(workspace: URL,
                         relativePath: String,
                         maximumBytes: Int = Self.maximumFileBytes) throws -> CodeFileContents {
        let url = try resolve(workspace: workspace, relativePath: relativePath)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path,
                                             isDirectory: &isDirectory),
              !isDirectory.boolValue else {
            throw CodeFileError.notAFile
        }
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let data = try handle.read(upToCount: maximumBytes + 1) ?? Data()
        let truncated = data.count > maximumBytes
        let slice = data.prefix(maximumBytes)
        guard !slice.contains(0) else { throw CodeFileError.binaryFile }
        guard let text = String(data: slice, encoding: .utf8) else {
            throw CodeFileError.notText
        }
        return CodeFileContents(
            path: relativePath,
            text: text,
            language: Self.language(for: relativePath),
            byteCount: slice.count,
            truncated: truncated)
    }

    // MARK: - Editing

    /// Resolves a path that may not exist yet. Existing ancestors are resolved
    /// so a symlink cannot carry a write outside the workspace.
    public func resolveForWriting(workspace: URL,
                                  relativePath: String) throws -> URL {
        let root = try resolvedWorkspace(workspace)
        var trimmed = relativePath.trimmingCharacters(
            in: .whitespacesAndNewlines)
        while trimmed.hasPrefix("./") {
            trimmed.removeFirst(2)
        }
        guard !trimmed.isEmpty, !trimmed.hasPrefix("/") else {
            throw CodeFileError.invalidName
        }
        let components = trimmed.split(separator: "/",
                                       omittingEmptySubsequences: false)
        guard !components.isEmpty,
              !components.contains(where: {
                  $0.isEmpty || $0 == "." || $0 == ".."
                      || Self.ignoredDirectoryNames.contains(String($0))
              }) else {
            throw CodeFileError.outsideWorkspace
        }
        let target = root.appendingPathComponent(trimmed).standardizedFileURL
        guard target.path.hasPrefix(root.path + "/") else {
            throw CodeFileError.outsideWorkspace
        }

        // A symlinked ancestor may point outside even though the path text
        // looks contained. Resolve the deepest existing parent and check it.
        var parent = target.deletingLastPathComponent()
        while parent.path != root.path {
            var isDirectory: ObjCBool = false
            if FileManager.default.fileExists(atPath: parent.path,
                                              isDirectory: &isDirectory) {
                let resolved = parent.standardizedFileURL
                    .resolvingSymlinksInPath()
                guard resolved.path == root.path
                        || resolved.path.hasPrefix(root.path + "/") else {
                    throw CodeFileError.outsideWorkspace
                }
                break
            }
            parent = parent.deletingLastPathComponent()
        }

        // An existing symlink at the target itself is also a write escape.
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: target.path,
                                          isDirectory: &isDirectory) {
            let resolved = target.standardizedFileURL
                .resolvingSymlinksInPath()
            guard resolved.path == root.path
                    || resolved.path.hasPrefix(root.path + "/") else {
                throw CodeFileError.outsideWorkspace
            }
        }
        return target
    }

    public func writeFile(workspace: URL,
                          relativePath: String,
                          contents: String) throws -> String {
        let target = try resolveForWriting(workspace: workspace,
                                           relativePath: relativePath)
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: target.path,
                                          isDirectory: &isDirectory) {
            guard !isDirectory.boolValue else { throw CodeFileError.notAFile }
        }
        try FileManager.default.createDirectory(
            at: target.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        guard let data = contents.data(using: .utf8) else {
            throw CodeFileError.notText
        }
        try data.write(to: target, options: .atomic)
        return try workspaceRelativePath(of: target, workspace: workspace)
    }

    /// Copies an existing workspace file (for example a binary image) to a
    /// new workspace path, replacing an existing file at the destination.
    /// Both paths are confined to the workspace and symlinks are resolved
    /// before copying; folders are not copied by this operation.
    public func copy(workspace: URL,
                     relativePath: String,
                     to destinationPath: String) throws -> String {
        let source = try resolve(workspace: workspace,
                                 relativePath: relativePath)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: source.path,
                                             isDirectory: &isDirectory),
              !isDirectory.boolValue else {
            throw CodeFileError.notAFile
        }
        let target = try resolveForWriting(workspace: workspace,
                                           relativePath: destinationPath)
        var targetIsDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: target.path,
                                          isDirectory: &targetIsDirectory),
           targetIsDirectory.boolValue {
            throw CodeFileError.notAFile
        }
        let relative = try workspaceRelativePath(of: target,
                                                 workspace: workspace)
        guard source.path != target.path else { return relative }
        try FileManager.default.createDirectory(
            at: target.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        let temporary = target.deletingLastPathComponent()
            .appendingPathComponent(".finch-copy-\(UUID().uuidString)")
        do {
            try FileManager.default.copyItem(at: source, to: temporary)
            if FileManager.default.fileExists(atPath: target.path) {
                _ = try FileManager.default.replaceItemAt(
                    target, withItemAt: temporary)
            } else {
                try FileManager.default.moveItem(at: temporary, to: target)
            }
        } catch {
            try? FileManager.default.removeItem(at: temporary)
            throw error
        }
        return relative
    }

    public func createFile(workspace: URL,
                           directory: String,
                           name: String,
                           contents: String = "") throws -> String {
        let target = try targetURL(workspace: workspace,
                                   directory: directory, name: name)
        guard !FileManager.default.fileExists(atPath: target.path) else {
            throw CodeFileError.alreadyExists
        }
        try FileManager.default.createDirectory(
            at: target.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        guard let data = contents.data(using: .utf8) else {
            throw CodeFileError.notText
        }
        try data.write(to: target, options: .atomic)
        return try workspaceRelativePath(of: target, workspace: workspace)
    }

    public func createDirectory(workspace: URL,
                                directory: String,
                                name: String) throws -> String {
        let target = try targetURL(workspace: workspace,
                                   directory: directory, name: name)
        guard !FileManager.default.fileExists(atPath: target.path) else {
            throw CodeFileError.alreadyExists
        }
        try FileManager.default.createDirectory(
            at: target.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: target, withIntermediateDirectories: false)
        return try workspaceRelativePath(of: target, workspace: workspace)
    }

    public func rename(workspace: URL,
                       relativePath: String,
                       to newName: String) throws -> String {
        let source = try resolve(workspace: workspace,
                                 relativePath: relativePath)
        let root = try resolvedWorkspace(workspace)
        guard source.path != root.path else { throw CodeFileError.cannotMove }
        let name = try validatedName(newName)
        let target = source.deletingLastPathComponent()
            .appendingPathComponent(name).standardizedFileURL
        guard target.path.hasPrefix(root.path + "/") else {
            throw CodeFileError.outsideWorkspace
        }
        if target.path != source.path,
           FileManager.default.fileExists(atPath: target.path) {
            // Allow a case-only rename on a case-insensitive volume.
            let samePath = source.path.compare(
                target.path, options: .caseInsensitive) == .orderedSame
            guard samePath else { throw CodeFileError.alreadyExists }
            let temporary = source.deletingLastPathComponent()
                .appendingPathComponent(".finch-rename-\(UUID().uuidString)")
            try FileManager.default.moveItem(at: source, to: temporary)
            do {
                try FileManager.default.moveItem(at: temporary, to: target)
            } catch {
                try? FileManager.default.moveItem(at: temporary, to: source)
                throw error
            }
            return try workspaceRelativePath(of: target, workspace: workspace)
        }
        guard target.path != source.path else {
            return try workspaceRelativePath(of: source, workspace: workspace)
        }
        try FileManager.default.moveItem(at: source, to: target)
        return try workspaceRelativePath(of: target, workspace: workspace)
    }

    public func move(workspace: URL,
                     relativePath: String,
                     toDirectory directory: String) throws -> String {
        let source = try resolve(workspace: workspace,
                                 relativePath: relativePath)
        let root = try resolvedWorkspace(workspace)
        guard source.path != root.path else { throw CodeFileError.cannotMove }
        let destinationDirectory = try resolve(workspace: workspace,
                                               relativePath: directory)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: destinationDirectory.path,
                                             isDirectory: &isDirectory),
              isDirectory.boolValue else {
            throw CodeFileError.notADirectory
        }
        let destination = destinationDirectory
            .appendingPathComponent(source.lastPathComponent)
            .standardizedFileURL
        guard destination.path.hasPrefix(root.path + "/") else {
            throw CodeFileError.outsideWorkspace
        }
        if source.path == destination.path {
            return try workspaceRelativePath(of: source, workspace: workspace)
        }
        if Self.isDirectory(source),
           destinationDirectory.path == source.path
            || destinationDirectory.path.hasPrefix(source.path + "/") {
            throw CodeFileError.cannotMove
        }
        guard !FileManager.default.fileExists(atPath: destination.path) else {
            throw CodeFileError.alreadyExists
        }
        try FileManager.default.moveItem(at: source, to: destination)
        return try workspaceRelativePath(of: destination, workspace: workspace)
    }

    /// Copies or moves a file or folder into the workspace. A name that is
    /// already present gets a numbered suffix rather than overwriting it.
    public func importItem(from source: URL,
                           into directory: String,
                           workspace: URL,
                           move: Bool) throws -> String {
        let root = try resolvedWorkspace(workspace)
        let destinationDirectory = try resolve(workspace: workspace,
                                               relativePath: directory)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: destinationDirectory.path,
                                             isDirectory: &isDirectory),
              isDirectory.boolValue else {
            throw CodeFileError.notADirectory
        }
        let normalizedSource = source.standardizedFileURL
        var destination = destinationDirectory
            .appendingPathComponent(normalizedSource.lastPathComponent)
            .standardizedFileURL
        guard destination.path.hasPrefix(root.path + "/") else {
            throw CodeFileError.outsideWorkspace
        }
        if normalizedSource.path == destination.path {
            return try workspaceRelativePath(of: normalizedSource, workspace: workspace)
        }
        if Self.isDirectory(normalizedSource),
           destinationDirectory.path == normalizedSource.path
            || destinationDirectory.path.hasPrefix(normalizedSource.path + "/") {
            throw CodeFileError.cannotMove
        }
        if FileManager.default.fileExists(atPath: destination.path) {
            destination = Self.uniqueURL(for: destination)
        }
        if move {
            try FileManager.default.moveItem(at: normalizedSource,
                                             to: destination)
        } else {
            try FileManager.default.copyItem(at: normalizedSource,
                                             to: destination)
        }
        return try workspaceRelativePath(of: destination, workspace: workspace)
    }

    #if canImport(AppKit)
    public func moveToTrash(workspace: URL,
                            relativePath: String) throws {
        let source = try resolve(workspace: workspace,
                                 relativePath: relativePath)
        let root = try resolvedWorkspace(workspace)
        guard source.path != root.path else { throw CodeFileError.cannotMove }
        try FileManager.default.trashItem(at: source,
                                          resultingItemURL: nil)
    }
    #endif

    public func workspaceRelativePath(of url: URL,
                                      workspace: URL) throws -> String {
        let root = try resolvedWorkspace(workspace)
        let candidate = url.standardizedFileURL
        guard candidate.path.hasPrefix(root.path + "/") else {
            throw CodeFileError.outsideWorkspace
        }
        return String(candidate.path.dropFirst(root.path.count + 1))
    }

    private func resolvedWorkspace(_ workspace: URL) throws -> URL {
        let root = workspace.standardizedFileURL.resolvingSymlinksInPath()
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: root.path,
                                             isDirectory: &isDirectory),
              isDirectory.boolValue else {
            throw CodeFileError.workspaceMissing
        }
        return root
    }

    private func targetURL(workspace: URL,
                           directory: String,
                           name: String) throws -> URL {
        let root = try resolvedWorkspace(workspace)
        let validated = try validatedName(name)
        let parent = try resolve(workspace: root, relativePath: directory)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: parent.path,
                                             isDirectory: &isDirectory),
              isDirectory.boolValue else {
            throw CodeFileError.notADirectory
        }
        let target = parent.appendingPathComponent(validated)
            .standardizedFileURL
        guard target.path.hasPrefix(root.path + "/") else {
            throw CodeFileError.outsideWorkspace
        }
        return target
    }

    private func validatedName(_ name: String) throws -> String {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != ".", trimmed != "..",
              !trimmed.contains("/"), !trimmed.contains("\0") else {
            throw CodeFileError.invalidName
        }
        return trimmed
    }

    private static func isDirectory(_ url: URL) -> Bool {
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path,
                                              isDirectory: &isDirectory)
            && isDirectory.boolValue
    }

    private static func uniqueURL(for url: URL) -> URL {
        let directory = url.deletingLastPathComponent()
        let base = url.deletingPathExtension().lastPathComponent
        let ext = url.pathExtension
        for index in 2...999 {
            let name = ext.isEmpty
                ? "\(base) \(index)"
                : "\(base) \(index).\(ext)"
            let candidate = directory.appendingPathComponent(name)
            if !FileManager.default.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        let fallback = UUID().uuidString
        return directory.appendingPathComponent(
            ext.isEmpty ? fallback : "\(fallback).\(ext)")
    }

    public static func kind(for path: String) -> CodeFileKind {
        let ext = (path as NSString).pathExtension.lowercased()
        switch ext {
        case "md", "markdown": return .markdown
        case "html", "htm": return .html
        case "svg": return .svg
        case "pdf": return .pdf
        case "png", "jpg", "jpeg", "gif", "heic", "heif",
             "tif", "tiff", "bmp", "webp", "ico":
            return .image
        case "mp4", "mov", "m4v", "avi", "mkv", "webm":
            return .video
        default:
            break
        }
        if let type = UTType(filenameExtension: ext) {
            if type.conforms(to: .image) { return .image }
            if type.conforms(to: .movie) { return .video }
            if type.conforms(to: .pdf) { return .pdf }
            if type.conforms(to: .text) {
                return .text(language: language(for: path))
            }
        }
        if let language = language(for: path) {
            return .text(language: language)
        }
        if ext.isEmpty {
            // README, LICENSE and similar extensionless files are usually
            // text; `readFile` still rejects binary content.
            return .text(language: nil)
        }
        return .binary
    }

    public static func language(for path: String) -> String? {
        switch (path as NSString).pathExtension.lowercased() {
        case "swift": return "swift"
        case "py", "pyi": return "python"
        case "js", "mjs", "cjs": return "javascript"
        case "ts", "tsx": return "typescript"
        case "jsx": return "javascript"
        case "json", "jsonl": return "json"
        case "md", "markdown": return "markdown"
        case "sh", "zsh", "bash": return "bash"
        case "c", "h": return "c"
        case "cc", "cpp", "cxx", "hpp", "hh": return "cpp"
        case "rs": return "rust"
        case "go": return "go"
        case "java", "kt", "kts": return "java"
        case "rb": return "ruby"
        case "yml", "yaml": return "yaml"
        case "toml", "ini", "cfg": return "ini"
        case "html", "htm": return "html"
        case "astro", "svelte", "vue": return "html"
        case "css", "scss": return "css"
        case "sql": return "sql"
        default: return nil
        }
    }
}
