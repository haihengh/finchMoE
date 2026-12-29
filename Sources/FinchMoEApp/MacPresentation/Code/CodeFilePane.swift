import AVKit
import FinchMoEAppCore
import PDFKit
import SwiftUI
#if canImport(AppKit)
import AppKit
#else
import UIKit
#endif

public enum CodePreviewMode: String, CaseIterable, Identifiable, Sendable {
    case rendered
    case source

    public var id: String { rawValue }
    public var title: String { self == .rendered ? "Rendered" : "Source" }
}

/// The file pane takes the full width of the Code tab. Text/code uses the
/// native highlighter; media uses native viewers; Markdown and HTML can switch
/// between rendered and source.
public struct CodeFilePane: View {
    let workspace: CodeWorkspaceModel
    @Binding var previewMode: CodePreviewMode
    @Environment(\.finchAccentColor) private var accentColor

    public init(workspace: CodeWorkspaceModel,
                previewMode: Binding<CodePreviewMode>) {
        self.workspace = workspace
        self._previewMode = previewMode
    }

    public var body: some View {
        VStack(spacing: 0) {
            if let path = workspace.selectedFilePath {
                header(path)
                Divider()
                content
            } else {
                emptyPane(icon: "doc.text.magnifyingglass",
                          title: "Select a file",
                          detail: "Choose a file in the workspace tree to preview it.")
            }
        }
        .background(FinchPlatformColors.windowBackground)
    }

    private func header(_ path: String) -> some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text(path)
                    .font(.caption.weight(.medium))
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(path)
                HStack(spacing: 6) {
                    if let kind = workspace.selectedFileKind {
                        Text(kind.label)
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(kind.tint)
                    }
                    if let bytes = workspace.selectedFileByteCount {
                        Text(fileSize(bytes))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    if let file = workspace.selectedFile, file.truncated {
                        Text("truncated")
                            .font(.caption2)
                            .foregroundStyle(.orange)
                    }
                }
            }
            Spacer()
            if showsPreviewSwitch {
                previewSwitch
            }
            #if canImport(AppKit)
            if workspace.selectedFileKind == .html {
                Button {
                    openInBrowser(path)
                } label: {
                    Image(systemName: "safari")
                }
                .buttonStyle(.borderless)
                .help("Open in your browser")
                .accessibilityLabel("Open HTML in browser")
            }
            #endif
            Button {
                Clipboard.copy(path)
            } label: {
                Image(systemName: "doc.on.doc")
            }
            .buttonStyle(.borderless)
            .help("Copy path")
            #if canImport(AppKit)
            Button {
                revealInFinder(path)
            } label: {
                Image(systemName: "arrow.right.circle")
            }
            .buttonStyle(.borderless)
            .help("Reveal in Finder")
            #endif
            Button {
                workspace.refreshSelectedFile()
            } label: {
                Image(systemName: "arrow.clockwise")
            }
            .buttonStyle(.borderless)
            .help("Reload file")
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 9)
    }

    private var showsPreviewSwitch: Bool {
        switch workspace.selectedFileKind {
        case .markdown, .html: return true
        default: return false
        }
    }

    private var previewSwitch: some View {
        HStack(spacing: 2) {
            ForEach(CodePreviewMode.allCases) { mode in
                let selected = previewMode == mode
                Button(mode.title) {
                    previewMode = mode
                }
                .buttonStyle(.plain)
                .font(.caption2.weight(selected ? .semibold : .regular))
                .foregroundStyle(selected ? accentColor : Color.secondary)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background {
                    if selected {
                        Capsule().fill(accentColor.opacity(0.14))
                    }
                }
            }
        }
        .padding(2)
        .background {
            Capsule().fill(FinchPlatformColors.controlBackground)
        }
    }

    @ViewBuilder
    private var content: some View {
        if let error = workspace.selectedFileError {
            emptyPane(icon: "doc.badge.ellipsis",
                      title: "Cannot preview file", detail: error)
        } else {
            switch workspace.selectedFileKind {
            case .text(let language):
                textContent(language: language)
            case .markdown:
                if previewMode == .rendered {
                    markdownContent
                } else {
                    textContent(language: "markdown")
                }
            case .html:
                if previewMode == .rendered,
                   let url = workspace.selectedFileURL,
                   let file = workspace.selectedFile {
                    // Live, scripted rendering of the workspace file itself.
                    // It is served under a private scheme rooted at the
                    // file's directory, so a built site's root-absolute
                    // `/_astro/...` assets resolve. The static importer
                    // (no CSS layout or JS) remains the fallback where
                    // WebKit's content process is unavailable.
                    if WebContentPreviewView.isAvailable {
                        WebFilePreviewView(fileURL: url, html: file.text)
                            .id(url.deletingLastPathComponent()
                                .standardizedFileURL.path)
                    } else {
                        staticHTMLPreview(file: file, url: url)
                    }
                } else {
                    textContent(language: "html")
                }
            case .svg:
                if let url = workspace.selectedFileURL {
                    CodeImageView(url: url)
                } else {
                    emptyPane(icon: "photo", title: "Cannot load SVG",
                              detail: "The file could not be resolved.")
                }
            case .image:
                if let url = workspace.selectedFileURL {
                    CodeImageView(url: url)
                } else {
                    emptyPane(icon: "photo", title: "Cannot load image",
                              detail: "The file could not be resolved.")
                }
            case .video:
                if let url = workspace.selectedFileURL {
                    CodeVideoView(url: url)
                } else {
                    emptyPane(icon: "film", title: "Cannot load video",
                              detail: "The file could not be resolved.")
                }
            case .pdf:
                if let url = workspace.selectedFileURL {
                    CodePDFView(url: url)
                } else {
                    emptyPane(icon: "doc.text", title: "Cannot load PDF",
                              detail: "The file could not be resolved.")
                }
            case .binary:
                emptyPane(icon: "doc.questionmark",
                          title: "Preview unavailable",
                          detail: "This file type cannot be shown in the viewer.")
            case .none:
                if workspace.selectedFilePath != nil {
                    ProgressView()
                        .controlSize(.small)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    emptyPane(icon: "doc.text.magnifyingglass",
                              title: "Select a file",
                              detail: "Choose a file in the workspace tree to preview it.")
                }
            }
        }
    }

    @ViewBuilder
    private func textContent(language: String?) -> some View {
        if let file = workspace.selectedFile {
            CodeTextView(text: file.text, language: language ?? file.language)
        } else {
            ProgressView()
                .controlSize(.small)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var markdownContent: some View {
        ScrollView {
            MarkdownBlockView(
                document: MarkdownDocumentCache.document(
                    for: workspace.selectedFile?.text ?? ""))
                .padding(24)
                .frame(maxWidth: 980, alignment: .leading)
                .frame(maxWidth: .infinity)
        }
        .textSelection(.enabled)
    }

    /// The static fallback: Foundation's HTML importer renders text styles
    /// but not a built site's external CSS or scripts. Say so, instead of
    /// silently showing a broken-looking page; the header's open-in-browser
    /// button remains the full-fidelity option here.
    private func staticHTMLPreview(file: CodeFileContents,
                                   url: URL) -> some View {
        VStack(spacing: 0) {
            HStack(spacing: 6) {
                Image(systemName: "exclamationmark.triangle.fill")
                Text("Static preview. Live HTML, CSS and scripts need the WebKit preview, available in the packaged app.")
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 4)
            }
            .font(.caption2)
            .foregroundStyle(.orange)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.orange.opacity(0.08))
            HTMLPreviewView(html: file.text,
                            baseURL: url.deletingLastPathComponent())
        }
    }

    private func emptyPane(icon: String, title: String, detail: String) -> some View {
        VStack(spacing: 8) {
            Image(systemName: icon)
                .font(.system(size: 26, weight: .light))
                .foregroundStyle(.secondary)
            Text(title)
                .font(.callout.weight(.medium))
            Text(detail)
                .font(.caption)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 360)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(20)
    }

    private func fileSize(_ bytes: Int) -> String {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        formatter.allowedUnits = [.useBytes, .useKB, .useMB, .useGB]
        formatter.includesUnit = true
        formatter.isAdaptive = true
        return formatter.string(fromByteCount: Int64(bytes))
    }

    #if canImport(AppKit)
    private func revealInFinder(_ relativePath: String) {
        guard let root = workspace.workspaceRoot else { return }
        NSWorkspace.shared.activateFileViewerSelecting(
            [root.appendingPathComponent(relativePath)])
    }

    private func openInBrowser(_ relativePath: String) {
        guard let root = workspace.workspaceRoot else { return }
        NSWorkspace.shared.open(root.appendingPathComponent(relativePath))
    }
    #endif
}

extension CodeFileKind {
    var systemImage: String {
        switch self {
        case .text: return "chevron.left.forwardslash.chevron.right"
        case .markdown: return "doc.richtext"
        case .html: return "globe"
        case .svg: return "photo"
        case .image: return "photo"
        case .video: return "film"
        case .pdf: return "doc.text.fill"
        case .binary: return "doc.questionmark"
        }
    }

    var tint: Color {
        switch self {
        case .text: return .secondary
        case .markdown: return .blue
        case .html: return .orange
        case .svg: return .orange
        case .image: return .purple
        case .video: return .pink
        case .pdf: return .red
        case .binary: return .secondary
        }
    }
}

private struct CodeImageView: View {
    let url: URL

    var body: some View {
        #if canImport(AppKit)
        if let image = NSImage(contentsOf: url) {
            Image(nsImage: image)
                .resizable()
                .interpolation(.high)
                .scaledToFit()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .padding(20)
                .background(FinchPlatformColors.controlBackground.opacity(0.35))
        } else {
            CodePreviewUnavailable(message: "The image could not be decoded.")
        }
        #else
        if let image = UIImage(contentsOfFile: url.path) {
            Image(uiImage: image)
                .resizable()
                .scaledToFit()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .padding(20)
        } else {
            CodePreviewUnavailable(message: "The image could not be decoded.")
        }
        #endif
    }
}

#if canImport(AppKit)
/// `AVPlayerView` directly rather than SwiftUI's `VideoPlayer`: the latter's
/// wrapper fails to instantiate in the bare SPM executable used by the app
/// and the snapshot harness.
private struct CodeVideoView: NSViewRepresentable {
    let url: URL

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView()
        view.controlsStyle = .inline
        view.videoGravity = .resizeAspect
        view.showsFullScreenToggleButton = true
        install(url, in: view, coordinator: context.coordinator)
        return view
    }

    func updateNSView(_ view: AVPlayerView, context: Context) {
        if context.coordinator.url != url {
            install(url, in: view, coordinator: context.coordinator)
        }
    }

    static func dismantleNSView(_ view: AVPlayerView, coordinator: Coordinator) {
        view.player?.pause()
        view.player = nil
    }

    private func install(_ url: URL, in view: AVPlayerView,
                         coordinator: Coordinator) {
        coordinator.url = url
        view.player?.pause()
        view.player = AVPlayer(url: url)
    }

    final class Coordinator {
        var url: URL?
    }
}
#else
private struct CodeVideoView: View {
    let url: URL
    @State private var player: AVPlayer?

    var body: some View {
        VideoPlayer(player: player)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .padding(16)
            .onAppear {
                if player == nil { player = AVPlayer(url: url) }
            }
            .onDisappear {
                player?.pause()
            }
    }
}
#endif

private struct CodePreviewUnavailable: View {
    let message: String

    var body: some View {
        VStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle")
                .font(.system(size: 24, weight: .light))
                .foregroundStyle(.secondary)
            Text(message)
                .font(.caption)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(20)
    }
}

#if canImport(AppKit)
/// Draws each page synchronously instead of using `PDFView`. PDFKit's view
/// renders page contents into an internal tiled layer that neither offscreen
/// snapshots nor the bare SPM executable reliably show, so a small fit-to-width
/// renderer keeps the preview dependable and still crisp at any window size.
private struct CodePDFView: View {
    let url: URL
    @State private var document: PDFDocument?

    init(url: URL) {
        self.url = url
        _document = State(initialValue: PDFDocument(url: url))
    }

    var body: some View {
        GeometryReader { proxy in
            ScrollView {
                if let document, document.pageCount > 0 {
                    VStack(spacing: 20) {
                        ForEach(0..<document.pageCount, id: \.self) { index in
                            if let page = document.page(at: index) {
                                pageView(page, availableWidth: proxy.size.width)
                            }
                        }
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 24)
                } else {
                    CodePreviewUnavailable(
                        message: "The PDF could not be decoded.")
                }
            }
        }
        .background(FinchPlatformColors.controlBackground.opacity(0.45))
        .onChange(of: url) { _, newURL in
            document = PDFDocument(url: newURL)
        }
    }

    @ViewBuilder
    private func pageView(_ page: PDFPage, availableWidth: CGFloat) -> some View {
        let size = page.bounds(for: .mediaBox).size
        let width = min(max(availableWidth - 48, 160), 1_000)
        let scale = width / max(size.width, 1)
        PDFPageView(page: page)
            .frame(width: width, height: max(size.height * scale, 40))
            .background(Color.white)
            .shadow(color: .black.opacity(0.18), radius: 8, y: 2)
    }
}

private struct PDFPageView: NSViewRepresentable {
    let page: PDFPage

    func makeNSView(context: Context) -> PDFPageCanvas {
        let view = PDFPageCanvas()
        view.page = page
        return view
    }

    func updateNSView(_ view: PDFPageCanvas, context: Context) {
        if view.page !== page {
            view.page = page
        }
    }
}

private final class PDFPageCanvas: NSView {
    var page: PDFPage? {
        didSet { needsDisplay = true }
    }

    override var isFlipped: Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        guard let page, let context = NSGraphicsContext.current?.cgContext else {
            return
        }
        NSColor.white.setFill()
        bounds.fill()

        let pageBounds = page.bounds(for: .mediaBox)
        guard pageBounds.width > 0, pageBounds.height > 0 else { return }
        let scale = min(bounds.width / pageBounds.width,
                        bounds.height / pageBounds.height)
        let width = pageBounds.width * scale
        let height = pageBounds.height * scale
        let rect = CGRect(x: (bounds.width - width) / 2,
                          y: (bounds.height - height) / 2,
                          width: width,
                          height: height)

        context.saveGState()
        context.translateBy(x: rect.minX, y: rect.maxY)
        context.scaleBy(x: scale, y: -scale)
        page.draw(with: .mediaBox, to: context)
        context.restoreGState()
    }
}
#else
private struct CodePDFView: UIViewRepresentable {
    let url: URL

    func makeUIView(context: Context) -> PDFView {
        let view = PDFView()
        view.autoScales = true
        view.displayMode = .singlePageContinuous
        view.displayDirection = .vertical
        view.document = PDFDocument(url: url)
        return view
    }

    func updateUIView(_ view: PDFView, context: Context) {
        if view.document?.documentURL != url {
            view.document = PDFDocument(url: url)
        }
    }
}
#endif
