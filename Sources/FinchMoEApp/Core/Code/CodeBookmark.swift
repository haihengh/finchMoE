import Foundation

/// Security-scoped bookmark helpers for a Code workspace. The Mac app is
/// currently unsandboxed, where the bookmark is a no-op, but persisting it
/// keeps a future sandboxed build working without a migration.
public enum CodeBookmark {
    public static func make(for url: URL) -> Data? {
        #if canImport(AppKit)
        if let data = try? url.bookmarkData(
            options: .withSecurityScope,
            includingResourceValuesForKeys: nil,
            relativeTo: nil) {
            return data
        }
        return try? url.bookmarkData()
        #else
        return nil
        #endif
    }

    public static func resolve(_ data: Data) -> URL? {
        #if canImport(AppKit)
        var stale = false
        guard let url = try? URL(
            resolvingBookmarkData: data,
            options: .withSecurityScope,
            relativeTo: nil,
            bookmarkDataIsStale: &stale) else { return nil }
        return url
        #else
        return nil
        #endif
    }

    @discardableResult
    public static func startAccessing(_ url: URL) -> Bool {
        #if canImport(AppKit)
        return url.startAccessingSecurityScopedResource()
        #else
        return false
        #endif
    }

    public static func stopAccessing(_ url: URL) {
        #if canImport(AppKit)
        url.stopAccessingSecurityScopedResource()
        #endif
    }
}
