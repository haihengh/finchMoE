#if DEBUG
import AppKit
import AVFoundation
import FinchMoEAppCore
import FinchMoEMacPresentation
import PDFKit
import SwiftUI

/// Renders the whole window offscreen to a PNG.
///
/// The chat layout is the kind of thing that either reads right or does not,
/// and this box has no screen-recording permission for `screencapture`, so the
/// only way to look at a change here is to draw it ourselves:
///
///     .build/debug/FinchMoEMac --snapshot /tmp/chat.png
enum SnapshotHarness {
    @MainActor
    static func runIfRequested(
        arguments: [String] = CommandLine.arguments
    ) {
        if let index = arguments.firstIndex(of: "--snapshot"),
           arguments.indices.contains(index + 1) {
            var tab = AppTab.chat
            if let tabIndex = arguments.firstIndex(of: "--snapshot-tab"),
               arguments.indices.contains(tabIndex + 1),
               let parsed = AppTab(rawValue: arguments[tabIndex + 1]) {
                tab = parsed
            }
            var size = CGSize(width: 1240, height: 800)
            if let sizeIndex = arguments.firstIndex(of: "--snapshot-size"),
               arguments.indices.contains(sizeIndex + 1) {
                let parts = arguments[sizeIndex + 1].split(separator: "x")
                if parts.count == 2,
                   let width = Double(parts[0]),
                   let height = Double(parts[1]) {
                    size = CGSize(width: width, height: height)
                }
            }
            var codePane = CodeWorkspaceModel.RightPane.file
            if let paneIndex = arguments.firstIndex(of: "--snapshot-pane"),
               arguments.indices.contains(paneIndex + 1),
               arguments[paneIndex + 1] == "changes" {
                codePane = .changes
            }
            var codeFile = "python"
            if let fileIndex = arguments.firstIndex(of: "--snapshot-file"),
               arguments.indices.contains(fileIndex + 1) {
                codeFile = arguments[fileIndex + 1]
            }
            if let previewIndex = arguments.firstIndex(of: "--snapshot-preview"),
               arguments.indices.contains(previewIndex + 1),
               arguments[previewIndex + 1] == "source" {
                CodeWorkspaceView.debugInitialPreviewMode = .source
            }
            var harnessProject: URL?
            if let harnessIndex = arguments.firstIndex(of: "--snapshot-harness-project"),
               arguments.indices.contains(harnessIndex + 1) {
                harnessProject = URL(fileURLWithPath: arguments[harnessIndex + 1])
            }
            var harnessCommand: String?
            if let commandIndex = arguments.firstIndex(of: "--snapshot-harness-command"),
               arguments.indices.contains(commandIndex + 1) {
                harnessCommand = arguments[commandIndex + 1]
            }
            render(to: arguments[index + 1], tab: tab, size: size,
                   codePane: codePane, codeFile: codeFile,
                   codeEdits: arguments.contains("--snapshot-edits"),
                   codeAttachments: arguments.contains("--snapshot-attachments"),
                   harnessProject: harnessProject,
                   harnessStats: arguments.contains("--snapshot-harness-stats"),
                   harnessCommand: harnessCommand,
                   codeHarnessLink: arguments.contains("--snapshot-code-harness"))
        }
        if let index = arguments.firstIndex(of: "--snapshot-messages"),
           arguments.indices.contains(index + 1) {
            renderMessages(to: arguments[index + 1])
        }
        if let index = arguments.firstIndex(of: "--snapshot-model-panel"),
           arguments.indices.contains(index + 1) {
            renderModelPanel(to: arguments[index + 1])
        }
        if let index = arguments.firstIndex(of: "--snapshot-chart"),
           arguments.indices.contains(index + 1) {
            var sourceText: String?
            if let sourceIndex = arguments.firstIndex(of: "--snapshot-chart-source"),
               arguments.indices.contains(sourceIndex + 1) {
                sourceText = try? String(contentsOfFile: arguments[sourceIndex + 1],
                                         encoding: .utf8)
            }
            renderChart(to: arguments[index + 1], text: sourceText)
        }
        if let index = arguments.firstIndex(of: "--diagnose-web-file"),
           arguments.indices.contains(index + 1) {
            let url = URL(fileURLWithPath: arguments[index + 1])
            final class ResultBox {
                var text: String?
                var done = false
            }
            let box = ResultBox()
            var snapshotPath: String?
            if let snapshotIndex = arguments.firstIndex(
                of: "--diagnose-web-snapshot"),
               arguments.indices.contains(snapshotIndex + 1) {
                snapshotPath = arguments[snapshotIndex + 1]
            }
            let task = Task {
                box.text = await WebFilePreviewDiagnostics.diagnose(
                    fileURL: url, snapshotPath: snapshotPath)
                box.done = true
            }
            let deadline = Date().addingTimeInterval(35)
            while !box.done && Date() < deadline {
                RunLoop.current.run(mode: .default,
                                    before: Date().addingTimeInterval(0.05))
            }
            task.cancel()
            print(box.text ?? "diagnose failed")
            exit(box.text == nil ? 1 : 0)
        }
        if let index = arguments.firstIndex(of: "--snapshot-web"),
           arguments.indices.contains(index + 1) {
            var sourceText = Self.demoWebPage
            if let sourceIndex = arguments.firstIndex(of: "--snapshot-web-source"),
               arguments.indices.contains(sourceIndex + 1) {
                sourceText = (try? String(contentsOfFile: arguments[sourceIndex + 1],
                                          encoding: .utf8)) ?? sourceText
            }
            renderWebPage(to: arguments[index + 1], text: sourceText)
        }
    }

    /// The page a bare `--snapshot-web` renders: an inline-script canvas,
    /// no CDN needed, so the lockdown's network block cannot interfere.
    private static let demoWebPage = """
    <!doctype html>
    <html><head>
    <script>document.title = "finch-live-demo";</script>
    </head><body style="margin:0;background:#16213a">
    <canvas id="c"></canvas>
    <script>
    const c = document.getElementById("c");
    const x = c.getContext("2d");
    c.width = 720; c.height = 420;
    x.fillStyle = "#2f7a4f";
    x.fillRect(0, 0, 720, 420);
    x.fillStyle = "#ffffff";
    x.font = "28px sans-serif";
    x.fillText("Finch live preview", 40, 220);
    </script>
    </body></html>
    """

    /// Renders a page through the production web-preview lockdown and writes
    /// WebKit's own composited pixels — canvas included — to `path`. The
    /// bare test runner cannot start WebKit's content process, so this is
    /// the way a model-authored page gets verified; it runs the packaged
    /// debug app, whose bundle identifier also unlocks the live preview.
    ///
    /// The stderr probes (`page title`, `canvas pixel`) are the real
    /// assertion: they prove the page's scripts ran in the content process
    /// with the lockdown active. The PNG itself is best effort — in this
    /// offscreen harness the remote WebKit layer often captures transparent,
    /// which says nothing about the on-screen preview.
    @MainActor
    static func renderWebPage(to path: String, text: String) {
        final class ResultBox {
            var image: NSImage?
            var done = false
        }
        let box = ResultBox()
        let task = Task {
            box.image = await WebContentPreviewView.renderOffscreenSnapshot(
                html: text)
            box.done = true
        }
        let deadline = Date().addingTimeInterval(35)
        while !box.done && Date() < deadline {
            RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.05))
        }
        task.cancel()
        guard box.done, let image = box.image else {
            FileHandle.standardError.write(Data("web snapshot: render failed\n".utf8))
            exit(1)
        }

        let size = image.size
        guard let bitmap = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: Int(size.width),
            pixelsHigh: Int(size.height),
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0) else {
            FileHandle.standardError.write(Data("web snapshot: no bitmap\n".utf8))
            exit(1)
        }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
        image.draw(in: NSRect(origin: .zero, size: size))
        NSGraphicsContext.restoreGraphicsState()

        guard let png = bitmap.representation(using: .png, properties: [:]) else {
            FileHandle.standardError.write(Data("web snapshot: png failed\n".utf8))
            exit(1)
        }
        try? png.write(to: URL(fileURLWithPath: path))
        print("snapshot written to \(path)")
        exit(0)
    }

    /// A complete assistant turn containing a `finch-chart` fence, rendered
    /// through the same bubble/markdown path Chat uses. Pass `text` to render
    /// an actual model answer, including one that was cut off mid-JSON.
    @MainActor
    static func renderChart(to path: String, text sourceText: String? = nil) {
        let size = CGSize(width: 920, height: 780)
        let text = sourceText ?? """
        Here is the year-over-year sales trend.

        ```finch-chart
        {"type":"bar","title":"Sales by year","xLabel":"Year","yLabel":"Revenue (USD thousands)","series":[{"name":"Sales","points":[{"x":"2021","y":820},{"x":"2022","y":940},{"x":"2023","y":1120},{"x":"2024","y":1380}]}]}
        ```

        Revenue increased each year, with the largest jump in 2024.
        """
        let message = ChatMessage(role: .assistant, text: text)
        let content = ChatMessageBubble(
            message: message,
            canRegenerate: false,
            onRegenerate: {},
            maxAssistantWidth: 860)
            .padding(28)
            .frame(width: size.width, height: size.height,
                   alignment: .topLeading)
            .background(FinchPlatformColors.windowBackground)
        write(content, to: path, size: size)
    }

    /// The model popover content, rendered standalone so its dense layout can
    /// be inspected offscreen (native popovers do not capture).
    @MainActor
    static func renderModelPanel(to path: String) {
        let model = makeModel()
        let size = CGSize(width: 460, height: 640)
        let content = ModelPickerPanel(model: model)
            .frame(width: 460, height: 640, alignment: .top)
            .background(FinchPlatformColors.windowBackground)
        write(content, to: path, size: size)
    }

    /// Renders just the message rows, with the exact container modifiers
    /// `ChatTranscriptView` uses. The window render cannot show them: a
    /// `LazyVStack` inside a `ScrollView` lays out nothing offscreen.
    @MainActor
    static func renderMessages(
        to path: String,
        width: CGFloat = 820,
        height: CGFloat = 1800
    ) {
        let model = makeModel()
        let content = VStack(alignment: .leading, spacing: 18) {
            ForEach(model.activeMessages) { message in
                ChatMessageBubble(
                    message: message,
                    streamingText: nil,
                    canRegenerate: false,
                    onRegenerate: {})
            }
        }
        .padding(.horizontal, 28)
        .padding(.vertical, 24)
        .frame(maxWidth: 820, alignment: .leading)
        .frame(maxWidth: .infinity)
        .frame(width: width, height: height, alignment: .top)
        .background(Color(nsColor: .windowBackgroundColor))

        write(content, to: path, size: CGSize(width: width, height: height))
    }

    @MainActor
    static func render(
        to path: String,
        tab: AppTab = .chat,
        size: CGSize = CGSize(width: 1240, height: 800),
        codePane: CodeWorkspaceModel.RightPane = .file,
        codeFile: String = "python",
        codeEdits: Bool = false,
        codeAttachments: Bool = false,
        harnessProject: URL? = nil,
        harnessStats: Bool = false,
        harnessCommand: String? = nil,
        codeHarnessLink: Bool = false
    ) {
        let model = makeModel()
        let codeModel = tab == .code
            ? makeCodeFixture(model: model, pane: codePane, file: codeFile,
                              edits: codeEdits,
                              attachments: codeAttachments)
            : CodeWorkspaceModel(appModel: model)
        if codeHarnessLink {
            codeModel.linkHarnessProject(
                URL(fileURLWithPath: "/tmp/FinchDemo", isDirectory: true))
        }
        let tools = ToolPreferencesModel()
        let harness = HarnessWorkspaceModel(appModel: model)
        if let harnessProject {
            harness.openProject(harnessProject)
            if harnessStats { harness.inspectorMode = .metrics }
            if let harnessCommand {
                harness.pendingCommand = HarnessWorkspaceModel.PendingCommand(
                    command: harnessCommand, taskID: "0002")
            }
        }
        write(
            RootView(model: model,
                     codeModel: codeModel,
                     harness: harness,
                     tools: tools,
                     selectedTab: .constant(tab))
                .frame(width: size.width, height: size.height),
            to: path,
            size: size)
    }

    /// A hermetic Code tab for the snapshot: one workspace, one file, one
    /// exchange. The real model loads from Application Support; the snapshot
    /// must not depend on the developer's folders.
    @MainActor
    private static func makeCodeFixture(
        model: AppModel,
        pane: CodeWorkspaceModel.RightPane,
        file: String,
        edits: Bool = false,
        attachments: Bool = false
    ) -> CodeWorkspaceModel {
        let store = CodeSessionStore(fileURL: URL(
            fileURLWithPath: "/tmp/finch-snapshot-code-sessions.json"))
        let code = CodeWorkspaceModel(appModel: model, store: store)
        let root = URL(fileURLWithPath: "/tmp/FinchDemo", isDirectory: true)
        let fileManager = FileManager.default
        try? fileManager.removeItem(at: root)
        try? fileManager.createDirectory(at: root,
                                         withIntermediateDirectories: true)

        let pythonSource = """
        def sum_to(n):
            total = 0
            for i in range(1, n + 1):
                total += i
            return total

        def test_sum_to():
            assert sum_to(5) == 15
            assert sum_to(0) == 0
        """
        let pythonContents = CodeFileContents(
            path: "src/math_utils.py",
            text: pythonSource,
            language: "python",
            byteCount: pythonSource.utf8.count,
            truncated: false)
        var entries: [String: [CodeFileEntry]] = [
            "": [
                CodeFileEntry(path: "src", name: "src",
                              isDirectory: true, size: 0),
                CodeFileEntry(path: "tests", name: "tests",
                              isDirectory: true, size: 0),
            ],
            "src": [
                CodeFileEntry(path: "src/math_utils.py",
                              name: "math_utils.py",
                              isDirectory: false, size: 180),
            ],
            "tests": [
                CodeFileEntry(path: "tests/test_math_utils.py",
                              name: "test_math_utils.py",
                              isDirectory: false, size: 260),
            ],
        ]
        var expandedPaths: Set<String> = ["", "src", "tests"]
        var selectedPath: String? = "src/math_utils.py"
        var contents: CodeFileContents? = pythonContents

        switch file.lowercased() {
        case "chat":
            selectedPath = nil
            contents = nil
        case "markdown":
            let text = """
            # Finch Demo

            A small Markdown fixture for the rendered/source switch.

            - sessions and files
            - a full-width viewer
            - **rendered** formatting

            ```python
            def add(a, b):
                return a + b
            ```
            """
            try? text.write(to: root.appendingPathComponent("README.md"),
                            atomically: true, encoding: .utf8)
            entries = ["": [
                CodeFileEntry(path: "README.md", name: "README.md",
                              isDirectory: false,
                              size: Int64(text.utf8.count)),
            ]]
            expandedPaths = [""]
            selectedPath = "README.md"
            contents = CodeFileContents(
                path: "README.md", text: text, language: "markdown",
                byteCount: text.utf8.count, truncated: false)
        case "html":
            let text = """
            <!doctype html>
            <html><head><meta charset="utf-8">
            <style>
              body { font: 16px -apple-system; margin: 32px; color: #222; }
              h1 { color: #2b6cb0; }
              .card { padding: 16px; border: 1px solid #ddd; border-radius: 12px; }
            </style></head>
            <body><div class="card"><h1>Finch HTML preview</h1>
            <p>This is rendered HTML, not shown as source.</p>
            </div></body></html>
            """
            try? text.write(to: root.appendingPathComponent("index.html"),
                            atomically: true, encoding: .utf8)
            entries = ["": [
                CodeFileEntry(path: "index.html", name: "index.html",
                              isDirectory: false,
                              size: Int64(text.utf8.count)),
            ]]
            expandedPaths = [""]
            selectedPath = "index.html"
            contents = CodeFileContents(
                path: "index.html", text: text, language: "html",
                byteCount: text.utf8.count, truncated: false)
        case "svg":
            let text = """
            <svg xmlns="http://www.w3.org/2000/svg" width="320" height="180" viewBox="0 0 320 180">
              <rect width="320" height="180" rx="18" fill="#e8f4ec"/>
              <circle cx="90" cy="90" r="46" fill="#78d6a8"/>
              <text x="160" y="98" font-family="-apple-system" font-size="20" fill="#244">Finch SVG</text>
            </svg>
            """
            try? text.write(to: root.appendingPathComponent("icon.svg"),
                            atomically: true, encoding: .utf8)
            entries = ["": [
                CodeFileEntry(path: "icon.svg", name: "icon.svg",
                              isDirectory: false,
                              size: Int64(text.utf8.count)),
            ]]
            expandedPaths = [""]
            selectedPath = "icon.svg"
            contents = CodeFileContents(
                path: "icon.svg", text: text, language: "xml",
                byteCount: text.utf8.count, truncated: false)
        case "image":
            if let icon = Bundle.module.url(
                forResource: "finchmoe-app-icon", withExtension: "png") {
                try? fileManager.copyItem(
                    at: icon, to: root.appendingPathComponent("icon.png"))
            }
            entries = ["": [
                CodeFileEntry(path: "icon.png", name: "icon.png",
                              isDirectory: false, size: 86_000),
            ]]
            expandedPaths = [""]
            selectedPath = "icon.png"
            contents = nil
        case "pdf":
            let url = root.appendingPathComponent("report.pdf")
            writePDFFixture(to: url)
            entries = ["": [
                CodeFileEntry(path: "report.pdf", name: "report.pdf",
                              isDirectory: false, size: fileSize(url)),
            ]]
            expandedPaths = [""]
            selectedPath = "report.pdf"
            contents = nil
        case "video":
            let url = root.appendingPathComponent("clip.mp4")
            writeVideoFixture(to: url)
            entries = ["": [
                CodeFileEntry(path: "clip.mp4", name: "clip.mp4",
                              isDirectory: false, size: fileSize(url)),
            ]]
            expandedPaths = [""]
            selectedPath = "clip.mp4"
            contents = nil
        default:
            break
        }

        let diff = CodeDiffResult(
            text: """
            diff --git a/src/math_utils.py b/src/math_utils.py
            --- a/src/math_utils.py
            +++ b/src/math_utils.py
            @@ -1,4 +1,4 @@
             def sum_to(n):
                 total = 0
            -    for i in range(1, n):
            +    for i in range(1, n + 1):
                     total += i
                 return total
            """,
            isRepository: true)
        let messages: [CodeMessage]
        if edits {
            selectedPath = nil
            contents = nil
            messages = [
                CodeMessage(role: .user,
                            text: "Create a prototype HTML site for Finch."),
                CodeMessage(role: .assistant, text: """
                I will create the page and its stylesheet.

                ```finch-file path=index.html
                <!doctype html>
                <html>
                <head><link rel="stylesheet" href="styles.css"></head>
                <body><h1>Finch prototype</h1></body>
                </html>
                ```

                ```finch-file path=styles.css
                body { font-family: -apple-system; margin: 32px; }
                h1 { color: #2f7a4f; }
                ```

                Review and apply them below.
                """),
            ]
        } else {
            messages = [
                CodeMessage(role: .user,
                            text: "Why does test_sum_to fail?"),
                CodeMessage(role: .assistant,
                            text: """
                            `sum_to` excludes `n`. The loop stops at `n - 1`, so \
                            `sum_to(5)` is 10 instead of 15.

                            ```python
                            for i in range(1, n + 1):
                                total += i
                            ```

                            With that change both tests pass.
                            """),
            ]
        }
        code.debugPresent(
            workspaceRoot: root,
            fileTree: entries,
            expandedPaths: expandedPaths,
            selectedFilePath: selectedPath,
            selectedFile: contents,
            diff: diff,
            messages: messages,
            rightPane: selectedPath == nil ? .chat : pane)
        if edits {
            code.debugPresentFileEdits([
                FinchFileEdit(path: "index.html", content: """
                <!doctype html>
                <html>
                <head><link rel="stylesheet" href="styles.css"></head>
                <body><h1>Finch prototype</h1></body>
                </html>
                """),
                FinchFileEdit(path: "styles.css", content: """
                body { font-family: -apple-system; margin: 32px; }
                h1 { color: #2f7a4f; }
                """),
            ])
        }
        if attachments {
            var images: [AppPendingImage] = []
            if let icon = Bundle.module.url(
                forResource: "finchmoe-app-icon", withExtension: "png"),
               let data = try? Data(contentsOf: icon) {
                images = [AppPendingImage(
                    data: data, mediaType: "image/png")]
            }
            code.debugPresentAttachments(
                images: images,
                documents: [AppPendingDocument(
                    name: "requirements.txt",
                    text: "Prototype landing page with a green theme.")])
        }
        return code
    }

    private static func fileSize(_ url: URL) -> Int64 {
        guard let attributes = try? FileManager.default.attributesOfItem(
            atPath: url.path),
            let size = attributes[.size] as? NSNumber else { return 0 }
        return size.int64Value
    }

    /// A one-page raster PDF so the PDFKit path can be rendered offscreen.
    private static func writePDFFixture(to url: URL) {
        let pageSize = NSSize(width: 612, height: 792)
        let image = NSImage(size: pageSize)
        image.lockFocus()
        NSColor(calibratedWhite: 0.985, alpha: 1).setFill()
        NSRect(origin: .zero, size: pageSize).fill()

        let accent = NSColor(calibratedRed: 0.20, green: 0.48, blue: 0.31,
                             alpha: 1)
        accent.setFill()
        NSBezierPath(roundedRect: NSRect(x: 72, y: 560, width: 468, height: 120),
                     xRadius: 16, yRadius: 16).fill()

        let title = "Finch PDF preview" as NSString
        title.draw(at: NSPoint(x: 96, y: 610), withAttributes: [
            .font: NSFont.systemFont(ofSize: 30, weight: .semibold),
            .foregroundColor: NSColor.white,
        ])
        let subtitle = "A PDFKit view inside the Code tab." as NSString
        subtitle.draw(at: NSPoint(x: 96, y: 582), withAttributes: [
            .font: NSFont.systemFont(ofSize: 14),
            .foregroundColor: NSColor.white.withAlphaComponent(0.85),
        ])

        let body = """
        This page is generated by the snapshot harness so the native PDF \
        preview can be checked without a real document. The viewer fills the \
        file pane, scales the page to fit, and scrolls continuously.
        """ as NSString
        body.draw(in: NSRect(x: 72, y: 420, width: 468, height: 110),
                  withAttributes: [
                    .font: NSFont.systemFont(ofSize: 14),
                    .foregroundColor: NSColor(calibratedWhite: 0.25, alpha: 1),
                  ])

        image.unlockFocus()

        guard let page = PDFPage(image: image) else { return }
        let document = PDFDocument()
        document.insert(page, at: 0)
        document.write(to: url)
    }

    /// A two-second H.264 clip with a moving dot. `VideoPlayer` needs a real
    /// asset to attach to; the snapshot only proves the player chrome and
    /// pane layout, because AVPlayerLayer content does not draw offscreen.
    private static func writeVideoFixture(to url: URL) {
        try? FileManager.default.removeItem(at: url)
        let width = 640
        let height = 360
        guard let writer = try? AVAssetWriter(outputURL: url, fileType: .mp4) else {
            return
        }
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
        ])
        input.expectsMediaDataInRealTime = false
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String:
                    kCVPixelFormatType_32ARGB,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height,
            ])
        guard writer.canAdd(input) else { return }
        writer.add(input)
        guard writer.startWriting() else { return }
        writer.startSession(atSourceTime: .zero)
        guard let pool = adaptor.pixelBufferPool else {
            writer.cancelWriting()
            return
        }

        let frameCount = 60
        for frame in 0..<frameCount {
            while !input.isReadyForMoreMediaData { usleep(500) }
            var pixelBuffer: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pixelBuffer)
                    == kCVReturnSuccess,
                  let buffer = pixelBuffer else { break }
            CVPixelBufferLockBaseAddress(buffer, [])
            guard let context = CGContext(
                data: CVPixelBufferGetBaseAddress(buffer),
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue) else {
                CVPixelBufferUnlockBaseAddress(buffer, [])
                break
            }
            let progress = CGFloat(frame) / CGFloat(frameCount - 1)
            context.setFillColor(CGColor(red: 0.07, green: 0.12, blue: 0.10,
                                          alpha: 1))
            context.fill(CGRect(x: 0, y: 0, width: width, height: height))
            context.setFillColor(CGColor(red: 0.35, green: 0.78, blue: 0.55,
                                          alpha: 1))
            let dot = CGRect(x: 40 + progress * CGFloat(width - 140),
                             y: 130, width: 100, height: 100)
            context.fillEllipse(in: dot)
            CVPixelBufferUnlockBaseAddress(buffer, [])
            let time = CMTime(value: CMTimeValue(frame), timescale: 30)
            if !adaptor.append(buffer, withPresentationTime: time) {
                break
            }
        }
        input.markAsFinished()
        let semaphore = DispatchSemaphore(value: 0)
        writer.finishWriting { semaphore.signal() }
        _ = semaphore.wait(timeout: .now() + 20)
    }

    /// Draws the view through a real (offscreen) window rather than through
    /// `ImageRenderer`.
    ///
    /// `ImageRenderer` draws a `ScrollView`'s frame and nothing inside it — an
    /// answer's code panels and tables are scrollable, so they came out as
    /// empty boxes. A hosted window lays the view out for real, so what lands
    /// in the PNG is what the window shows.
    @MainActor
    private static func write<V: View>(
        _ content: V,
        to path: String,
        size: CGSize
    ) {
        let hosting = NSHostingView(
            rootView: content.frame(width: size.width, height: size.height))
        hosting.frame = CGRect(origin: .zero, size: size)

        let window = NSWindow(
            contentRect: hosting.frame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false)
        window.contentView = hosting
        window.layoutIfNeeded()
        hosting.layoutSubtreeIfNeeded()

        // PDFKit and AVKit views finish their first draw on a later run-loop
        // turn; without one they capture as blank. The process exits right
        // after the snapshot, so spinning the loop here is harmless.
        RunLoop.current.run(until: Date().addingTimeInterval(0.4))
        window.displayIfNeeded()
        hosting.displayIfNeeded()

        let scale: CGFloat = 2
        guard let bitmap = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: Int(size.width * scale),
            pixelsHigh: Int(size.height * scale),
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0) else {
            FileHandle.standardError.write(Data("snapshot: no bitmap\n".utf8))
            exit(1)
        }
        bitmap.size = size
        hosting.cacheDisplay(in: hosting.bounds, to: bitmap)

        guard let png = bitmap.representation(using: .png, properties: [:]) else {
            FileHandle.standardError.write(Data("snapshot: render failed\n".utf8))
            exit(1)
        }
        do {
            try png.write(to: URL(fileURLWithPath: path))
        } catch {
            FileHandle.standardError.write(
                Data("snapshot: \(error)\n".utf8))
            exit(1)
        }
        print("snapshot written to \(path)")
        exit(0)
    }

    @MainActor
    private static func makeModel() -> AppModel {
        let arguments = CommandLine.arguments
        var state = "loaded"
        if let stateIndex = arguments.firstIndex(of: "--snapshot-model-state"),
           arguments.indices.contains(stateIndex + 1) {
            state = arguments[stateIndex + 1]
        }

        let model: AppModel
        if state == "missing" {
            let directory = URL(fileURLWithPath: "/tmp/FinchSnapshotMissingModel",
                                isDirectory: true)
            try? FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            model = AppModel(modelDirectory: directory)
        } else {
            model = AppModel()
        }
        if state == "loaded" || state == "metrics" {
            let directory = URL(fileURLWithPath: model.modelPathText)
            model.loadState = .ready(modelDirectory: directory, loadSeconds: 1.4)
        }
        if state == "installing" {
            model.installState = .copyingPayload(
                reusedBytes: 4_000_000_000,
                downloadedThisRunBytes: 2_200_000_000,
                totalBytes: 14_620_479_420)
        }
        if state == "custom-root" {
            let root = URL(fileURLWithPath: "/tmp/FinchSnapshotModels",
                           isDirectory: true)
            try? FileManager.default.createDirectory(
                at: root, withIntermediateDirectories: true)
            model.setModelChoice(.qwen3_6_3bit)
            model.setModelDownloadFolder(root)
        }
        let sessions = debugSessions()
        model.debugReplaceChatSessions(sessions, activeSessionID: sessions[0].id)
        // Session fixtures reset the last-run diagnostics, so install the
        // metrics after the transcript is in place.
        if state == "metrics" {
            model.diagnostics = AppDiagnostics(
                generatedTokens: 128,
                stopReason: .endOfTurn,
                promptTokenCount: 3_200,
                cachedPromptTokens: 2_048,
                prefillSeconds: 12,
                timeToFirstTokenSeconds: 0.5,
                decodeSeconds: 10,
                tokensPerSecond: 12.8,
                peakMemoryBytes: nil,
                runtimeOptions: AppRuntimeOptions())
        }
        return model
    }

    private static func debugSessions() -> [ChatSession] {
        let now = Date()
        let conversation = ChatSession(
            title: "",
            createdAt: now.addingTimeInterval(-3_600),
            updatedAt: now,
            messages: [
                ChatMessage(
                    role: .user,
                    text: "Why does a mixture-of-experts layer keep only a few experts hot, and what does that mean for memory?",
                    createdAt: now.addingTimeInterval(-120)),
                ChatMessage(
                    role: .assistant,
                    text: """
                    A sparse MoE layer routes each token to a **small subset** of \
                    experts, so decode touches far fewer weights than the parameter \
                    count suggests.

                    ## What stays resident

                    1. The router and shared expert, always.
                    2. Only the experts the token selected.

                    ```swift
                    let selected = router.topK(token, k: 8)
                    for expert in selected { expert.apply(token) }
                    ```

                    > Memory is therefore set by the cache, not by the checkpoint.

                    - 4-bit experts stream in from disk
                    - the LRU cache decides how often

                    ---

                    That trade is why expert-cache slots matter more than raw RAM.
                    """,
                    createdAt: now.addingTimeInterval(-110)),
                ChatMessage(
                    role: .user,
                    text: "Compare the quantization options, with numbers.",
                    createdAt: now.addingTimeInterval(-60)),
                // The rendering regression case: a title, a markdown table, a
                // box-drawing table, an ASCII chart in a fence, generics in
                // prose, and an unterminated fence. Every one of these used to
                // take the whole answer down to plain text.
                ChatMessage(
                    role: .assistant,
                    text: """
                    ## Where the 4-bit install lands

                    | Precision | Size | Speed | Notes |
                    |:----------|-----:|------:|:------|
                    | 4-bit     | 1.95 GB | 11.4 tok/s | the default |
                    | 3-bit     | 1.4 GB | 12.4 tok/s | quality cliff |
                    | GGUF Q4_K | 20 GB | 1.7 tok/s | streaming |

                    The same numbers as a box table, which the model draws by hand:

                    ┌───────────┬────────┬────────────┐
                    │ Precision │  Size  │   Speed    │
                    ├───────────┼────────┼────────────┤
                    │ 4-bit     │ 1.95GB │ 11.4 tok/s │
                    │ 3-bit     │ 1.40GB │ 12.4 tok/s │
                    └───────────┴────────┴────────────┘

                    And the decode rate as a chart:

                    ```text
                    tok/s
                     14 |        ███
                     12 |  ███   ███
                     10 |  ███   ███
                      8 |  ███   ███   ███
                        +------------------
                          4bit  3bit  GGUF
                    ```

                    1. The router picks experts per token.
                       - `Array<Int>` indices, k = 8
                       - the rest stay on disk
                    2. Only the hot set stays resident.

                    ```swift
                    let experts: [Int] = router.topK(token, k: 8)
                    ```
                    """,
                    createdAt: now.addingTimeInterval(-50)),
                // The live-web case: an HTML fence with inline script, which
                // the packaged app renders in a locked-down WebKit view and
                // the bare executable renders statically.
                ChatMessage(
                    role: .user,
                    text: "Draw me a tiny live page.",
                    createdAt: now.addingTimeInterval(-40)),
                ChatMessage(
                    role: .assistant,
                    text: """
                    Here is a tiny live page.

                    ```html
                    <!doctype html>
                    <html><body style="margin:0;background:#16213a">
                    <canvas id="c"></canvas>
                    <script>
                    const c = document.getElementById("c");
                    const x = c.getContext("2d");
                    c.width = 520; c.height = 180;
                    x.fillStyle = "#2f7a4f";
                    x.fillRect(0, 0, 520, 180);
                    x.fillStyle = "#ffffff";
                    x.font = "24px sans-serif";
                    x.fillText("Finch live preview", 28, 100);
                    </script>
                    </body></html>
                    ```

                    The canvas draws itself when the page loads.
                    """,
                    createdAt: now.addingTimeInterval(-30)),
            ])
        let earlier = ChatSession(
            title: "",
            createdAt: now.addingTimeInterval(-86_400),
            updatedAt: now.addingTimeInterval(-3_600),
            messages: [
                ChatMessage(
                    role: .user,
                    text: "Explain chunked prefill",
                    createdAt: now.addingTimeInterval(-3_700)),
                ChatMessage(
                    role: .assistant,
                    text: "It bounds peak memory by processing the prompt in chunks.",
                    createdAt: now.addingTimeInterval(-3_600)),
            ])
        let renamed = ChatSession(
            title: "Metal kernel notes",
            createdAt: now.addingTimeInterval(-172_800),
            updatedAt: now.addingTimeInterval(-90_000),
            messages: [
                ChatMessage(
                    role: .user,
                    text: "How do I size threadgroups for the int4 GEMV?",
                    createdAt: now.addingTimeInterval(-90_100)),
            ])
        return [conversation, earlier, renamed]
    }
}
#endif
