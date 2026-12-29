import Foundation

/// Persistent store for Code conversations. Mirrors `ChatSessionFileStore`:
/// user data is never deleted just because one file cannot be decoded.
public struct CodeSessionStore: Sendable {
    public static let fileName = "code-sessions.json"

    public let fileURL: URL

    public init(fileURL: URL) {
        self.fileURL = fileURL
    }

    public init(directory: URL) {
        self.init(fileURL: directory.appendingPathComponent(
            Self.fileName, isDirectory: false))
    }

    public static func defaultFileURL(
        fileManager: FileManager = .default
    ) -> URL {
        ChatSessionFileStore.defaultFileURL(fileManager: fileManager)
            .deletingLastPathComponent()
            .appendingPathComponent(fileName, isDirectory: false)
    }

    public func load(fileManager: FileManager = .default) -> CodeSessionArchive? {
        guard let data = try? Data(contentsOf: fileURL) else { return nil }
        guard let archive = try? JSONDecoder().decode(
            CodeSessionArchive.self,
            from: data) else { return nil }
        guard archive.version == CodeSessionArchive.currentVersion else { return nil }
        return archive
    }

    public func save(_ archive: CodeSessionArchive,
                     fileManager: FileManager = .default) throws {
        try fileManager.createDirectory(
            at: fileURL.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        var data = try encoder.encode(archive)
        // Same trailing newline as the chat archive: a file that ends in a
        // newline diffs cleanly and is friendlier to text tooling.
        data.append(0x0A)
        try data.write(to: fileURL, options: .atomic)
    }
}
