import Foundation
import UniformTypeIdentifiers
#if canImport(WebKit)
@preconcurrency import WebKit

/// Serves a workspace directory to a WKWebView under a private custom scheme.
///
/// A built static site references its assets from the web root
/// (`href="/_astro/app.css"`). Loading the page through `file://` resolves
/// those against the filesystem root, so the stylesheet never loads; loading
/// through this scheme makes the page's directory behave like a web root.
/// Only files inside that one directory are served: `..`, absolute paths and
/// symlinks that leave the root are rejected.
@MainActor
final class WorkspacePreviewSchemeHandler: NSObject, WKURLSchemeHandler {
    static let scheme = "finch-preview"
    static let host = "workspace"

    let root: URL

    init(root: URL) {
        self.root = root.standardizedFileURL.resolvingSymlinksInPath()
    }

    /// The document URL for a workspace HTML file. The file's directory is
    /// the web root, so `/foo` means `<directory>/foo`.
    static func documentURL(for fileURL: URL) -> URL? {
        var components = URLComponents()
        components.scheme = scheme
        components.host = host
        components.path = "/" + fileURL.lastPathComponent
        return components.url
    }

    func webView(_ webView: WKWebView, start task: WKURLSchemeTask) {
        guard let url = task.request.url else {
            fail(task, "the request has no URL")
            return
        }
        guard let file = Self.resolve(relativePath: url.path, root: root),
              let data = try? Data(contentsOf: file) else {
            fail(task, "not found: \(url.path)")
            return
        }
        let mime = Self.mimeType(for: file)
        let response = URLResponse(
            url: url,
            mimeType: mime,
            expectedContentLength: data.count,
            textEncodingName: mime.hasPrefix("text/") ? "utf-8" : nil)
        task.didReceive(response)
        task.didReceive(data)
        task.didFinish()
    }

    func webView(_ webView: WKWebView, stop task: WKURLSchemeTask) {}

    /// Maps a URL path to a regular file under `root`; nil when the path is
    /// missing, escapes the root, or is a directory.
    static func resolve(relativePath: String, root: URL) -> URL? {
        var path = relativePath
        if path.isEmpty || path == "/" {
            path = "/index.html"
        }
        guard !path.contains("..") else { return nil }
        let trimmed = path.hasPrefix("/") ? String(path.dropFirst()) : path
        guard !trimmed.isEmpty else { return nil }
        let rootPath = root.standardizedFileURL
            .resolvingSymlinksInPath().path
        let candidate = root.appendingPathComponent(trimmed)
            .standardizedFileURL.resolvingSymlinksInPath()
        guard candidate.path.hasPrefix(rootPath + "/") else { return nil }
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: candidate.path,
                                             isDirectory: &isDirectory),
              !isDirectory.boolValue else { return nil }
        return candidate
    }

    static func mimeType(for url: URL) -> String {
        switch url.pathExtension.lowercased() {
        case "html", "htm": return "text/html"
        case "css": return "text/css"
        case "js", "mjs": return "text/javascript"
        case "json", "jsonl": return "application/json"
        case "svg": return "image/svg+xml"
        case "png": return "image/png"
        case "jpg", "jpeg": return "image/jpeg"
        case "webp": return "image/webp"
        case "gif": return "image/gif"
        case "ico": return "image/x-icon"
        case "woff2": return "font/woff2"
        case "woff": return "font/woff"
        case "ttf": return "font/ttf"
        case "otf": return "font/otf"
        case "wasm": return "application/wasm"
        case "txt": return "text/plain"
        case "xml": return "application/xml"
        case "pdf": return "application/pdf"
        default:
            return UTType(filenameExtension: url.pathExtension)?
                .preferredMIMEType ?? "application/octet-stream"
        }
    }

    private func fail(_ task: WKURLSchemeTask, _ message: String) {
        task.didFailWithError(NSError(
            domain: "FinchWorkspacePreview",
            code: 1,
            userInfo: [NSLocalizedDescriptionKey: message]))
    }
}
#endif
