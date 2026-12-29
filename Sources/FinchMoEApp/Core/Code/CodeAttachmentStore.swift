import Foundation

/// Stores Code-tab images beside the Code session archive. Kept separate from
/// Chat's attachment folder so clearing one conversation type cannot remove
/// the other's images.
public struct CodeAttachmentStore: Sendable {
    public let directory: URL

    // NSCache is documented as thread-safe; the annotation only waives the
    // compiler's conservative global-state check.
    nonisolated(unsafe) private static let cache = NSCache<NSString, NSData>()

    public init(directory: URL = Self.defaultDirectory()) {
        self.directory = directory
    }

    public static func defaultDirectory(
        fileManager: FileManager = .default
    ) -> URL {
        CodeSessionStore.defaultFileURL(fileManager: fileManager)
            .deletingLastPathComponent()
            .appendingPathComponent("code-attachments", isDirectory: true)
    }

    public func data(relativePath: String) -> Data? {
        guard let url = url(for: relativePath) else { return nil }
        let key = url.path as NSString
        if let cached = Self.cache.object(forKey: key) {
            return cached as Data
        }
        guard let data = try? Data(contentsOf: url) else { return nil }
        Self.cache.setObject(data as NSData, forKey: key, cost: data.count)
        return data
    }

    public func save(_ data: Data, relativePath: String) throws {
        guard let url = url(for: relativePath) else {
            throw CocoaError(.fileWriteInvalidFileName)
        }
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
        Self.cache.setObject(data as NSData,
                             forKey: url.path as NSString,
                             cost: data.count)
    }

    public func remove(relativePath: String) {
        guard let url = url(for: relativePath) else { return }
        Self.cache.removeObject(forKey: url.path as NSString)
        try? FileManager.default.removeItem(at: url)
    }

    public func removeDirectory(relativePath: String) {
        guard let url = url(for: relativePath) else { return }
        Self.cache.removeAllObjects()
        try? FileManager.default.removeItem(at: url)
    }

    private func url(for relativePath: String) -> URL? {
        let components = relativePath.split(separator: "/",
                                            omittingEmptySubsequences: true)
        guard !components.isEmpty,
              !relativePath.hasPrefix("/"),
              !components.contains(where: { $0 == ".." || $0 == "." }) else {
            return nil
        }
        var url = directory
        for component in components {
            url.appendPathComponent(String(component), isDirectory: false)
        }
        return url
    }
}
