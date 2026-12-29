import SwiftUI
#if canImport(AppKit)
import AppKit
#endif
#if canImport(UIKit)
import UIKit
#endif
// WebKit's ObjC-imported async APIs (rule-list compilation) bridge their
// String/NSString arguments through non-Sendable regions; the preconcurrency
// import is the sanctioned way to take those call-site checks as warnings.
@preconcurrency import WebKit

/// A live, scripted web preview for model-authored HTML.
///
/// This is the artifact-style renderer: JavaScript runs, so a three.js scene
/// the model wrote draws itself in the chat window. The page is locked down —
/// no network beyond a small CDN allowlist, no file access, no links out, no
/// JavaScript bridge into the app — and it is only offered where WebKit's
/// content process can be relied on, which is inside the packaged app. The
/// bare SwiftPM executable (snapshots and development) keeps the static
/// `HTMLPreviewView`, so golden images stay stable.
public struct WebContentPreviewView: View {
    public let html: String

    public init(html: String) {
        self.html = html
    }

    /// Whether a live WebKit view can be used in this process. The packaged
    /// app carries a bundle identifier; the bare executable does not, and
    /// WebKit's content process is unreliable there.
    public static var isAvailable: Bool {
        Bundle.main.bundleIdentifier != nil
    }

    public var body: some View {
        PlatformWebView(html: html)
    }

    #if DEBUG && canImport(AppKit)
    /// Renders `html` through the production lockdown and returns the page's
    /// own composited pixels via WebKit's `takeSnapshot`, so a model-authored
    /// page can be verified offscreen. Exists for the snapshot harness: the
    /// bare test runner cannot start WebKit's content process, while the
    /// packaged (debug) app can — this runs there, with the exact
    /// configuration and refusal behavior the chat preview uses.
    @MainActor
    public static func renderOffscreenSnapshot(
        html: String,
        size: CGSize = CGSize(width: 720, height: 420),
        timeout: TimeInterval = 20
    ) async -> NSImage? {
        final class SnapshotDelegate: NSObject,
            WKNavigationDelegate, WKUIDelegate {

            let lockdown = WebPreviewLockdown()
            var onFinish: (@Sendable () -> Void)?
            private var finished = false

            func webView(
                _ webView: WKWebView,
                decidePolicyFor navigationAction: WKNavigationAction,
                decisionHandler: @escaping @MainActor (WKNavigationActionPolicy) -> Void
            ) {
                lockdown.webView(
                    webView,
                    decidePolicyFor: navigationAction,
                    decisionHandler: decisionHandler)
            }

            func webView(
                _ webView: WKWebView,
                createWebViewWith configuration: WKWebViewConfiguration,
                for navigationAction: WKNavigationAction,
                windowFeatures: WKWindowFeatures
            ) -> WKWebView? {
                lockdown.webView(
                    webView,
                    createWebViewWith: configuration,
                    for: navigationAction,
                    windowFeatures: windowFeatures)
            }

            func webView(_ webView: WKWebView,
                         didFinish navigation: WKNavigation!) {
                guard !finished else { return }
                finished = true
                onFinish?()
            }

            func webView(
                _ webView: WKWebView,
                didFail navigation: WKNavigation!,
                withError error: Error
            ) {
                recordFailure(error)
            }

            func webView(
                _ webView: WKWebView,
                didFailProvisionalNavigation navigation: WKNavigation!,
                withError error: Error
            ) {
                recordFailure(error)
            }

            private func recordFailure(_ error: Error) {
                guard !finished else { return }
                finished = true
                FileHandle.standardError.write(
                    Data("web snapshot: load failed: \(error)\n".utf8))
                onFinish?()
            }
        }

        let webView = WKWebView(
            frame: NSRect(origin: .zero, size: size),
            configuration: WebPreviewSecurity.makeConfiguration())
        // WebKit will not launch its content process for a windowless view
        // in this offscreen harness; a real window is what makes the load
        // run, and the app has to be active before the compositor will
        // paint the page's frames — an inactive, ordered-but-never-key
        // window captures transparent pixels.
        _ = NSApplication.shared
        NSApp.setActivationPolicy(.regular)
        let window = NSWindow(
            contentRect: NSRect(origin: .zero, size: size),
            styleMask: [.borderless],
            backing: .buffered,
            defer: false)
        window.contentView = webView
        window.orderFront(nil)
        window.makeKey()
        NSApp.activate(ignoringOtherApps: true)
        defer {
            window.orderOut(nil)
            window.contentView = nil
        }
        let delegate = SnapshotDelegate()
        webView.navigationDelegate = delegate
        webView.uiDelegate = delegate
        if let rules = await WebPreviewSecurity.compileRules() {
            webView.configuration.userContentController.add(rules)
        }

        // Load, bounded by the timeout; the finish continuation and the
        // timer race each other in a task group so a page that never
        // finishes cannot hang the harness.
        // Load, bounded by the timeout; the finish continuation and the
        // timer race each other in a task group so a page that never
        // finishes cannot hang the harness. The group body runs in this
        // function's MainActor context, so the load itself happens on the
        // main thread, where WebKit requires it.
        let finished = await withTaskGroup(of: Bool.self) { group in
            group.addTask {
                try? await Task.sleep(for: .seconds(timeout))
                return false
            }
            await withCheckedContinuation { continuation in
                delegate.onFinish = { continuation.resume() }
                webView.loadHTMLString(html, baseURL: nil)
            }
            return true
        }
        guard finished else { return nil }

        // Probe the content process: if the document's own scripted state is
        // present — title set, canvas painted — the page really rendered
        // there, which is what the on-screen preview depends on. A dev-tool
        // diagnostic, stderr only.
        if let title = (try? await webView.evaluateJavaScript(
            "document.title")) as? String {
            FileHandle.standardError.write(
                Data("web snapshot: page title: \(title)\n".utf8))
        } else {
            FileHandle.standardError.write(
                Data("web snapshot: page title probe failed\n".utf8))
        }
        if let pixel = (try? await webView.evaluateJavaScript(
            "(function(){const c=document.getElementById('c');"
            + "if(!c)return null;"
            + "const d=c.getContext('2d').getImageData(60,60,1,1).data;"
            + "return Array.from(d).join(',');})()")) as? String {
            FileHandle.standardError.write(
                Data("web snapshot: canvas pixel: \(pixel)\n".utf8))
        }
        if let counts = (try? await webView.evaluateJavaScript(
            "(function(){return document.querySelectorAll('canvas').length"
            + "+':'+document.readyState+':'+(window.THREE?'umd':'none');})()")) as? String {
            FileHandle.standardError.write(
                Data("web snapshot: canvas count/state/three: \(counts)\n".utf8))
        }

        // Give the page's scripts and the window compositor a real chance to
        // paint before the snapshot is taken.
        window.displayIfNeeded()
        try? await Task.sleep(for: .seconds(1.5))
        let configuration = WKSnapshotConfiguration()
        configuration.rect = NSRect(origin: .zero, size: size)
        // Capture the current state instead of waiting for the next screen
        // update: in this offscreen harness the update never comes, and
        // waiting for it is what yields a fully transparent image.
        configuration.afterScreenUpdates = false
        return await withCheckedContinuation { continuation in
            webView.takeSnapshot(with: configuration) { image, _ in
                continuation.resume(returning: image)
            }
        }
    }
    #endif
}

/// The lockdown every live preview shares. One rule list, compiled once.
enum WebPreviewSecurity {
    /// Hosts a model-authored page may load subresources from. Everything
    /// else — other network, file, blob, websocket — is blocked, so a page
    /// can pull three.js from a CDN but cannot phone home or read the disk.
    static let allowedHosts = [
        "cdnjs.cloudflare.com",
        "cdn.jsdelivr.net",
        "unpkg.com",
        "fonts.googleapis.com",
        "fonts.gstatic.com",
    ]

    /// Blocks every resource load except the allowlisted CDN hosts and
    /// `data:` URIs. The `document` resource type is deliberately left off
    /// the block trigger: the main document of `loadHTMLString` must always
    /// paint, and every real *navigation* is refused by `WebPreviewLockdown`
    /// instead. A `let`, not a computed property: the string is handed to
    /// the async rule compiler, and a computed value carries a non-Sendable
    /// region under strict concurrency.
    static let ruleListSource: String = {
        let hosts = allowedHosts
            .map { $0.replacingOccurrences(of: ".", with: "\\.") }
            .joined(separator: "|")
        return """
        [{
          "trigger": {
            "url-filter": ".*",
            "resource-type": ["script", "image", "media", "font",
                              "style-sheet", "fetch", "xmlhttprequest",
                              "websocket", "ping", "csp-report", "other"]
          },
          "action": {"type": "block"}
        },{
          "trigger": {"url-filter": "https?://(\(hosts))(?:[:/].*)?"},
          "action": {"type": "ignore-previous-rules"}
        },{
          "trigger": {"url-filter": "^data:.*"},
          "action": {"type": "ignore-previous-rules"}
        }]
        """
    }()

    @MainActor
    static func makeConfiguration() -> WKWebViewConfiguration {
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        configuration.preferences.javaScriptCanOpenWindowsAutomatically = false
        return configuration
    }

    /// A Sendable wrapper so the compiled list can cross the callback's
    /// `@Sendable` boundary (WKContentRuleList itself is not Sendable).
    private struct RuleListBox: @unchecked Sendable {
        let value: WKContentRuleList?
    }

    /// The callback-based API rather than the async import: the async
    /// translation sends its bridged `String!` arguments across a
    /// `@Sendable` boundary, which strict concurrency refuses.
    @MainActor
    static func compileRules() async -> WKContentRuleList? {
        await withCheckedContinuation { continuation in
            WKContentRuleListStore.default().compileContentRuleList(
                forIdentifier: "finch-web-preview",
                encodedContentRuleList: ruleListSource
            ) { ruleList, _ in
                continuation.resume(returning: RuleListBox(value: ruleList))
            }
        }.value
    }

    /// A rule list for a workspace preview: the same network lockdown as the
    /// chat preview, plus an exception for the private scheme a workspace
    /// directory is served under. That scheme handler is itself confined to
    /// the file's directory, so the exception cannot reach the rest of disk.
    @MainActor
    static func compileWorkspaceRules() async -> WKContentRuleList? {
        let hosts = allowedHosts
            .map { $0.replacingOccurrences(of: ".", with: "\\.") }
            .joined(separator: "|")
        let scheme = WorkspacePreviewSchemeHandler.scheme
        let host = WorkspacePreviewSchemeHandler.host
        let source = """
        [{
          "trigger": {
            "url-filter": ".*",
            "resource-type": ["script", "image", "media", "font",
                              "style-sheet", "fetch", "xmlhttprequest",
                              "websocket", "ping", "csp-report", "other"]
          },
          "action": {"type": "block"}
        },{
          "trigger": {"url-filter": "https?://(\(hosts))(?:[:/].*)?"},
          "action": {"type": "ignore-previous-rules"}
        },{
          "trigger": {"url-filter": "^data:.*"},
          "action": {"type": "ignore-previous-rules"}
        },{
          "trigger": {"url-filter": "^\(scheme)://\(host)/.*"},
          "action": {"type": "ignore-previous-rules"}
        }]
        """
        return await withCheckedContinuation { continuation in
            WKContentRuleListStore.default().compileContentRuleList(
                forIdentifier: "finch-workspace-preview",
                encodedContentRuleList: source
            ) { ruleList, _ in
                continuation.resume(returning: RuleListBox(value: ruleList))
            }
        }.value
    }

    /// A rule list permitting `file://` subresources under one directory —
    /// the workspace folder of a file the Code pane previews. The static
    /// list blocks every `file://` read; a page previewing its own sibling
    /// assets (relative CSS/JS/images) gets this list compiled for its
    /// directory, cached by path. Only that directory's files load —
    /// nothing else on disk.
    @MainActor
    static func compileDirectoryRules(for directory: URL) async -> WKContentRuleList? {
        let directory = directory.standardizedFileURL
        let escaped = NSRegularExpression.escapedPattern(for: directory.path)
        let identifier = "finch-file-dir-" + directory.path
        let source = """
        [{
          "trigger": {"url-filter": "^file://\(escaped)/.*"},
          "action": {"type": "ignore-previous-rules"}
        }]
        """
        return await withCheckedContinuation { continuation in
            WKContentRuleListStore.default().compileContentRuleList(
                forIdentifier: identifier,
                encodedContentRuleList: source
            ) { ruleList, _ in
                continuation.resume(returning: RuleListBox(value: ruleList))
            }
        }.value
    }
}

/// The navigation and window-open refusal every live preview delegates to.
///
/// A separate type from the view coordinators so the production lockdown is
/// one place and the unit tests can drive the exact same object.
@MainActor
final class WebPreviewLockdown: NSObject, WKNavigationDelegate, WKUIDelegate {
    /// A specific main-frame file URL the preview may load: the workspace
    /// file in the Code file pane, which is the user's own file. Chat
    /// previews leave this nil and only ever load the handed HTML.
    var allowedDocumentURL: URL?

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping @MainActor (WKNavigationActionPolicy) -> Void
    ) {
        // The navigations this view performs are the initial load of the
        // HTML it was handed — which WebKit presents as an empty-URL or
        // `about:blank` main-frame action — and, in the file pane, the
        // workspace file itself. Everything else — links, forms, meta
        // refreshes, `window.location` — is refused, so the page can never
        // leave the document it was given.
        if navigationAction.targetFrame?.isMainFrame == true {
            if let url = navigationAction.request.url {
                if url.absoluteString.isEmpty || url.absoluteString == "about:blank" {
                    decisionHandler(.allow)
                    return
                }
                if let allowed = allowedDocumentURL {
                    if url.scheme == allowed.scheme,
                       url.host == allowed.host,
                       url.path == allowed.path {
                        decisionHandler(.allow)
                        return
                    }
                    if allowed.isFileURL,
                       url.standardizedFileURL == allowed.standardizedFileURL {
                        decisionHandler(.allow)
                        return
                    }
                }
            } else {
                decisionHandler(.allow)
                return
            }
        }
        decisionHandler(.cancel)
    }

    func webView(
        _ webView: WKWebView,
        createWebViewWith configuration: WKWebViewConfiguration,
        for navigationAction: WKNavigationAction,
        windowFeatures: WKWindowFeatures
    ) -> WKWebView? {
        nil
    }
}

/// Shared coordinator for the Code file pane's live HTML preview on macOS
/// and iOS: the workspace scheme handler, one rule list, navigation lockdown.
@MainActor
final class WebFilePreviewCoordinator {
    private let lockdown = WebPreviewLockdown()
    private var loadedKey: (URL, String)?
    private var rules: WKContentRuleList?

    func attach(to webView: WKWebView) {
        webView.navigationDelegate = lockdown
        webView.uiDelegate = lockdown
        webView.allowsBackForwardNavigationGestures = false
        #if canImport(AppKit)
        webView.allowsMagnification = true
        #endif
    }

    func load(fileURL: URL, html: String, into webView: WKWebView) {
        guard let documentURL = WorkspacePreviewSchemeHandler
            .documentURL(for: fileURL) else { return }
        let key = (documentURL, html)
        if let current = loadedKey,
           current.0 == key.0, current.1 == key.1 {
            return
        }
        loadedKey = key
        lockdown.allowedDocumentURL = documentURL

        Task { @MainActor in
            if self.rules == nil {
                self.rules = await WebPreviewSecurity.compileWorkspaceRules()
            }
            guard let current = self.loadedKey,
                  current.0 == key.0, current.1 == key.1 else { return }
            let controller = webView.configuration.userContentController
            controller.removeAllContentRuleLists()
            if let rules = self.rules {
                try? controller.add(rules)
            }
            webView.load(URLRequest(url: documentURL))
        }
    }
}

#if canImport(AppKit)
@MainActor
private struct PlatformWebView: NSViewRepresentable {
    let html: String

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> WKWebView {
        let webView = WKWebView(
            frame: .zero,
            configuration: WebPreviewSecurity.makeConfiguration())
        context.coordinator.attach(to: webView)
        return webView
    }

    func updateNSView(_ webView: WKWebView, context: Context) {
        context.coordinator.load(html, into: webView)
    }

    /// Holds the lockdown and the one-time rule compile.
    @MainActor
    final class Coordinator {
        private let lockdown = WebPreviewLockdown()
        private(set) var loadedHTML: String?
        private var rules: WKContentRuleList?

        func attach(to webView: WKWebView) {
            webView.navigationDelegate = lockdown
            webView.uiDelegate = lockdown
            webView.allowsMagnification = true
            webView.allowsBackForwardNavigationGestures = false
        }

        func load(_ html: String, into webView: WKWebView) {
            guard html != loadedHTML else { return }
            loadedHTML = html
            if let rules {
                apply(rules, to: webView)
                webView.loadHTMLString(html, baseURL: nil)
            } else {
                // The rules compile once per process; until they land the
                // page waits, so a first paint never happens before the
                // lockdown is in place. A failed compile (an OS corner) still
                // renders — the lockdown above remains.
                Task { @MainActor in
                    let compiled = await WebPreviewSecurity.compileRules()
                    self.rules = compiled
                    // A newer html may have arrived while the rules compiled;
                    // never paint a stale document.
                    guard html == self.loadedHTML else { return }
                    if let compiled {
                        apply(compiled, to: webView)
                    }
                    webView.loadHTMLString(html, baseURL: nil)
                }
            }
        }

        private func apply(_ rules: WKContentRuleList, to webView: WKWebView) {
            let controller = webView.configuration.userContentController
            controller.removeAllContentRuleLists()
            controller.add(rules)
        }
    }
}

/// The Code file pane's live renderer for a workspace HTML file. Unlike the
/// chat preview — which loads model-authored HTML from a string — this loads
/// the user's own file with read access to its directory, so relative
/// CSS/JS/images resolve, while network access stays locked to the CDN
/// allowlist and every other `file://` path stays blocked.
@MainActor
struct WebFilePreviewView: NSViewRepresentable {
    let fileURL: URL
    let html: String

    init(fileURL: URL, html: String) {
        self.fileURL = fileURL
        self.html = html
    }

    func makeCoordinator() -> WebFilePreviewCoordinator {
        WebFilePreviewCoordinator()
    }

    func makeNSView(context: Context) -> WKWebView {
        let configuration = WebPreviewSecurity.makeConfiguration()
        // The page is served as if its directory were a web root, so a built
        // site's root-absolute `/_astro/...` assets resolve. Keep one view
        // per directory (the caller keys the view by directory), because a
        // scheme handler is fixed to the configuration it was installed on.
        configuration.setURLSchemeHandler(
            WorkspacePreviewSchemeHandler(
                root: fileURL.deletingLastPathComponent()),
            forURLScheme: WorkspacePreviewSchemeHandler.scheme)
        let webView = WKWebView(frame: .zero, configuration: configuration)
        context.coordinator.attach(to: webView)
        return webView
    }

    func updateNSView(_ webView: WKWebView, context: Context) {
        context.coordinator.load(fileURL: fileURL, html: html, into: webView)
    }
}
#elseif canImport(UIKit)
@MainActor
private struct PlatformWebView: UIViewRepresentable {
    let html: String

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> WKWebView {
        let webView = WKWebView(
            frame: .zero,
            configuration: WebPreviewSecurity.makeConfiguration())
        context.coordinator.attach(to: webView)
        return webView
    }

    func updateUIView(_ webView: WKWebView, context: Context) {
        context.coordinator.load(html, into: webView)
    }

    @MainActor
    final class Coordinator {
        private let lockdown = WebPreviewLockdown()
        private(set) var loadedHTML: String?
        private var rules: WKContentRuleList?

        func attach(to webView: WKWebView) {
            webView.navigationDelegate = lockdown
            webView.uiDelegate = lockdown
            webView.allowsBackForwardNavigationGestures = false
        }

        func load(_ html: String, into webView: WKWebView) {
            guard html != loadedHTML else { return }
            loadedHTML = html
            if let rules {
                apply(rules, to: webView)
                webView.loadHTMLString(html, baseURL: nil)
            } else {
                Task { @MainActor in
                    let compiled = await WebPreviewSecurity.compileRules()
                    self.rules = compiled
                    guard html == self.loadedHTML else { return }
                    if let compiled {
                        apply(compiled, to: webView)
                    }
                    webView.loadHTMLString(html, baseURL: nil)
                }
            }
        }

        private func apply(_ rules: WKContentRuleList, to webView: WKWebView) {
            let controller = webView.configuration.userContentController
            controller.removeAllContentRuleLists()
            controller.add(rules)
        }
    }
}

/// The Code file pane's live HTML preview on iOS: the same workspace scheme
/// handler, rule list and lockdown as the Mac.
@MainActor
struct WebFilePreviewView: UIViewRepresentable {
    let fileURL: URL
    let html: String

    init(fileURL: URL, html: String) {
        self.fileURL = fileURL
        self.html = html
    }

    func makeCoordinator() -> WebFilePreviewCoordinator {
        WebFilePreviewCoordinator()
    }

    func makeUIView(context: Context) -> WKWebView {
        let configuration = WebPreviewSecurity.makeConfiguration()
        configuration.setURLSchemeHandler(
            WorkspacePreviewSchemeHandler(
                root: fileURL.deletingLastPathComponent()),
            forURLScheme: WorkspacePreviewSchemeHandler.scheme)
        let webView = WKWebView(frame: .zero, configuration: configuration)
        context.coordinator.attach(to: webView)
        return webView
    }

    func updateUIView(_ webView: WKWebView, context: Context) {
        context.coordinator.load(fileURL: fileURL, html: html, into: webView)
    }
}
#endif

#if DEBUG && canImport(AppKit)
/// Debug probe: loads a workspace HTML file through the exact production
/// scheme handler, rule list and lockdown, then reports whether the page's
/// stylesheets and scripts landed. Run it from the packaged debug app:
///
///     dist/FinchMoE.app/Contents/MacOS/FinchMoE \
///       --diagnose-web-file ~/Desktop/site/dist/index.html
@MainActor
public enum WebFilePreviewDiagnostics {
    public static func diagnose(fileURL: URL,
                                timeout: TimeInterval = 20,
                                snapshotPath: String? = nil) async -> String {
        final class LoadWaiter: NSObject, WKNavigationDelegate, WKUIDelegate {
            let lockdown = WebPreviewLockdown()
            var onFinish: (@Sendable () -> Void)?
            private var finished = false

            func webView(
                _ webView: WKWebView,
                decidePolicyFor navigationAction: WKNavigationAction,
                decisionHandler: @escaping @MainActor (WKNavigationActionPolicy) -> Void
            ) {
                lockdown.webView(
                    webView,
                    decidePolicyFor: navigationAction,
                    decisionHandler: decisionHandler)
            }

            func webView(
                _ webView: WKWebView,
                createWebViewWith configuration: WKWebViewConfiguration,
                for navigationAction: WKNavigationAction,
                windowFeatures: WKWindowFeatures
            ) -> WKWebView? {
                lockdown.webView(
                    webView,
                    createWebViewWith: configuration,
                    for: navigationAction,
                    windowFeatures: windowFeatures)
            }

            func webView(_ webView: WKWebView,
                         didFinish navigation: WKNavigation!) {
                finish()
            }

            func webView(_ webView: WKWebView,
                         didFail navigation: WKNavigation!,
                         withError error: Error) {
                finish()
            }

            func webView(
                _ webView: WKWebView,
                didFailProvisionalNavigation navigation: WKNavigation!,
                withError error: Error
            ) {
                finish()
            }

            private func finish() {
                guard !finished else { return }
                finished = true
                onFinish?()
            }
        }

        guard let documentURL = WorkspacePreviewSchemeHandler
            .documentURL(for: fileURL) else {
            return "no document URL"
        }
        let configuration = WebPreviewSecurity.makeConfiguration()
        configuration.setURLSchemeHandler(
            WorkspacePreviewSchemeHandler(
                root: fileURL.deletingLastPathComponent()),
            forURLScheme: WorkspacePreviewSchemeHandler.scheme)
        let webView = WKWebView(
            frame: NSRect(x: 0, y: 0, width: 900, height: 700),
            configuration: configuration)
        _ = NSApplication.shared
        NSApp.setActivationPolicy(.regular)
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 900, height: 700),
            styleMask: [.borderless],
            backing: .buffered,
            defer: false)
        window.contentView = webView
        window.orderFront(nil)
        window.makeKey()
        NSApp.activate(ignoringOtherApps: true)
        defer {
            window.orderOut(nil)
            window.contentView = nil
        }

        let waiter = LoadWaiter()
        waiter.lockdown.allowedDocumentURL = documentURL
        webView.navigationDelegate = waiter
        webView.uiDelegate = waiter
        if let rules = await WebPreviewSecurity.compileWorkspaceRules() {
            webView.configuration.userContentController.add(rules)
        }

        let loaded = await withTaskGroup(of: Bool.self) { group in
            group.addTask {
                try? await Task.sleep(for: .seconds(timeout))
                return false
            }
            await withCheckedContinuation { continuation in
                waiter.onFinish = { continuation.resume() }
                webView.load(URLRequest(url: documentURL))
            }
            return true
        }
        guard loaded else { return "timed out after \(Int(timeout))s" }
        try? await Task.sleep(for: .seconds(0.8))

        let title = (try? await webView.evaluateJavaScript(
            "document.title")) as? String ?? "nil"
        let ready = (try? await webView.evaluateJavaScript(
            "document.readyState")) as? String ?? "nil"
        let sheets = (try? await webView.evaluateJavaScript(
            "document.styleSheets.length")) as? Int
        let hrefs = (try? await webView.evaluateJavaScript(
            "Array.from(document.styleSheets).map(function(s){return s.href})"
            + ".join(' ')")) as? String ?? "nil"
        let background = (try? await webView.evaluateJavaScript(
            "getComputedStyle(document.body).backgroundColor")) as? String
            ?? "nil"
        let storage = (try? await webView.evaluateJavaScript(
            "(function(){try{localStorage.setItem('finch-preview-probe','1');"
            + "localStorage.removeItem('finch-preview-probe');return 'ok';}"
            + "catch(error){return 'error:'+error.name;}})()")) as? String
            ?? "nil"
        if let snapshotPath {
            let snapshotConfiguration = WKSnapshotConfiguration()
            snapshotConfiguration.rect = NSRect(x: 0, y: 0,
                                                width: 900, height: 700)
            snapshotConfiguration.afterScreenUpdates = false
            let image = await withCheckedContinuation { continuation in
                webView.takeSnapshot(with: snapshotConfiguration) {
                    image, _ in
                    continuation.resume(returning: image)
                }
            }
            if let image,
               let tiff = image.tiffRepresentation,
               let representation = NSBitmapImageRep(data: tiff),
               let png = representation.representation(
                using: .png, properties: [:]) {
                try? png.write(to: URL(fileURLWithPath: snapshotPath))
            }
        }
        return "title=\(title) ready=\(ready) "
            + "sheets=\(sheets.map(String.init) ?? "nil") "
            + "bg=\(background) storage=\(storage) hrefs=\(hrefs)"
    }
}
#endif
