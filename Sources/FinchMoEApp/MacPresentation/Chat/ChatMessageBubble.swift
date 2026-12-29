import FinchMoEAppCore
import SwiftUI
import UniformTypeIdentifiers

/// One message in the transcript.
///
/// User turns are the filled bubble on the right, assistant turns the wide
/// panel on the left, which is what makes the conversation scannable the way a
/// normal chat app is. A finished answer is rendered as markdown blocks; a
/// still-streaming one stays plain text, because re-parsing markdown on every
/// token costs more than the formatting is worth mid-flight.
///
/// A bubble can be copied two ways: the buttons that fade in under it on
/// hover, and the right-click menu, which is where the second kind of copy —
/// the answer as markdown rather than as it reads — lives.
public struct ChatMessageBubble: View {
    let message: ChatMessage
    /// Non-nil only for the reply currently being written.
    var streamingText: String?
    /// Bytes for the user turn's persisted images, in attachment order.
    var attachmentImages: [Data]
    var canRegenerate: Bool
    var onRegenerate: () -> Void
    /// The last reply can be extended from where it stopped.
    var canContinue: Bool
    var onContinue: () -> Void
    /// The turn is editable: a user message is re-sent from the edit, a reply
    /// is replaced and continued.
    var canEdit: Bool
    var onEdit: () -> Void
    /// The last reply can be regenerated from a captured point inside it.
    var canRegenerateFromPage: Bool
    var onRegenerateFromPage: () -> Void
    /// Optional caps supplied by a transcript that scales with the window.
    /// Nil keeps the historical fixed caps used by other hosts.
    var maxUserWidth: CGFloat?
    var maxAssistantWidth: CGFloat?

    public init(
        message: ChatMessage,
        streamingText: String? = nil,
        attachmentImages: [Data] = [],
        canRegenerate: Bool = false,
        onRegenerate: @escaping () -> Void = {},
        canContinue: Bool = false,
        onContinue: @escaping () -> Void = {},
        canEdit: Bool = false,
        onEdit: @escaping () -> Void = {},
        canRegenerateFromPage: Bool = false,
        onRegenerateFromPage: @escaping () -> Void = {},
        maxUserWidth: CGFloat? = nil,
        maxAssistantWidth: CGFloat? = nil
    ) {
        self.message = message
        self.streamingText = streamingText
        self.attachmentImages = attachmentImages
        self.canRegenerate = canRegenerate
        self.onRegenerate = onRegenerate
        self.canContinue = canContinue
        self.onContinue = onContinue
        self.canEdit = canEdit
        self.onEdit = onEdit
        self.canRegenerateFromPage = canRegenerateFromPage
        self.onRegenerateFromPage = onRegenerateFromPage
        self.maxUserWidth = maxUserWidth
        self.maxAssistantWidth = maxAssistantWidth
    }

    @State private var isHovering = false
    @State private var copyFeedback = false
    @State private var exportRequest: ExportRequest?
    @State private var exportError: String?
    @Environment(\.finchAccentColor) private var accentColor

    private var isUser: Bool { message.role == .user }

    private struct ExportRequest: Identifiable {
        let id = UUID()
        let data: Data
        let contentType: UTType
        let filename: String
    }

    public var body: some View {
        content
            .fileExporter(
                isPresented: Binding(
                    get: { exportRequest != nil },
                    set: { if !$0 { exportRequest = nil } }),
                document: exportRequest.map {
                    AppExportFileDocument(data: $0.data)
                },
                contentType: exportRequest?.contentType ?? .pdf,
                defaultFilename: exportRequest?.filename
            ) { result in
                if case .failure(let error) = result {
                    exportError = error.localizedDescription
                }
            }
            .alert(
                "Export failed",
                isPresented: Binding(
                    get: { exportError != nil },
                    set: { if !$0 { exportError = nil } })
            ) {
                Button("OK") { exportError = nil }
            } message: {
                Text(exportError ?? "")
            }
    }

    @ViewBuilder
    private var content: some View {
        // A message with nothing to copy and nothing to regenerate offers no
        // menu at all, rather than an empty one.
        if hasMenuItems {
            row.contextMenu { menuItems }
        } else {
            row
        }
    }

    private var row: some View {
        // The row is a single full-width view aligned to the correct edge
        // rather than an HStack of content plus Spacer: a Spacer only pushes
        // when the container proposes the full width, which a lazy stack does
        // not always do, and then every bubble ends up hugging the left.
        VStack(alignment: isUser ? .trailing : .leading, spacing: 6) {
            bubble
            if isHovering && !isStreaming {
                actions
            }
        }
        .frame(maxWidth: .infinity, alignment: isUser ? .trailing : .leading)
        .onHover { hovering in
            withAnimation(.easeOut(duration: 0.12)) { isHovering = hovering }
        }
        .task(id: copyFeedback) {
            guard copyFeedback else { return }
            try? await Task.sleep(for: .seconds(1.2))
            guard !Task.isCancelled else { return }
            withAnimation(.easeOut(duration: 0.15)) { copyFeedback = false }
        }
    }

    private var isStreaming: Bool { streamingText != nil }

    /// What the bubble is showing, which while a reply streams is the partial
    /// answer rather than the message it is filling in.
    private var visibleText: String { streamingText ?? message.text }

    @ViewBuilder
    private var bubble: some View {
        if isUser {
            VStack(alignment: .trailing, spacing: 6) {
                if let documents = message.documents, !documents.isEmpty {
                    VStack(alignment: .trailing, spacing: 4) {
                        ForEach(documents) { document in
                            DocumentAttachmentChip(
                                name: document.name,
                                characterCount: document.text.count,
                                isTruncated: document.isTruncated,
                                tint: .white)
                        }
                    }
                }
                if !attachmentImages.isEmpty {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(Array(attachmentImages.enumerated()), id: \.offset) {
                                AttachmentThumbnail(data: $0.element,
                                                    size: 180,
                                                    cornerRadius: 14)
                            }
                        }
                    }
                    .frame(maxWidth: maxUserWidth ?? 560, alignment: .trailing)
                }
                if !message.text.isEmpty {
                    Text(message.text)
                        .font(.body)
                        .foregroundStyle(.white)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 10)
                        .background(accentColor, in: .rect(cornerRadius: 18))
                }
            }
            // The cap goes on the content so the text wraps short of the
            // cap; the backgrounds above have already hugged what is left.
            .frame(maxWidth: maxUserWidth ?? 560, alignment: .trailing)
        } else {
            assistantContent
                .padding(.horizontal, 16)
                .padding(.vertical, 14)
                .background {
                    RoundedRectangle(cornerRadius: 16)
                        .fill(FinchPlatformColors.controlBackground)
                        .overlay {
                            RoundedRectangle(cornerRadius: 16)
                                .stroke(.separator.opacity(0.7), lineWidth: 0.6)
                        }
                }
                .frame(maxWidth: maxAssistantWidth ?? 680, alignment: .leading)
        }
    }

    @ViewBuilder
    private var assistantContent: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let streamingText {
                if streamingText.isEmpty {
                    TypingIndicator()
                } else {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack(alignment: .bottom, spacing: 3) {
                            Text(streamingText)
                                .font(.body)
                                .textSelection(.enabled)
                                .fixedSize(horizontal: false, vertical: true)
                            StreamingCaret()
                        }
                        if let liveHTML = liveStreamingHTML(in: streamingText) {
                            streamingLivePreview(liveHTML)
                        }
                    }
                }
            } else if message.text.isEmpty {
                Text("No response was produced.")
                    .font(.body)
                    .foregroundStyle(.secondary)
            } else {
                MarkdownBlockView(
                    document: MarkdownDocumentCache.document(for: message.text))
            }

            if let failure = message.failureText {
                Divider().padding(.vertical, 2)
                Label(failure, systemImage: "exclamationmark.triangle.fill")
                    .font(.callout)
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    /// The body of the last page the reply has completed so far — a closed
    /// HTML fence or a fence-less document closed by `</html>` — where a
    /// live preview can run. The scan is a line walk, not a markdown parse,
    /// so it is cheap enough to re-run on every streaming token.
    private func liveStreamingHTML(in streamingText: String) -> String? {
        guard WebContentPreviewView.isAvailable else { return nil }
        return MarkdownDocument.lastRenderableHTML(in: streamingText)
    }

    /// A live render of the HTML fence the reply just closed. It appears the
    /// moment the closing fence streams in — before the reply ends — so a
    /// prototype draws itself while the model is still talking. Keyed by the
    /// page itself, so per-token re-renders reuse the same web view and only
    /// a *new* page reloads it.
    private func streamingLivePreview(_ html: String) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Image(systemName: "play.circle.fill")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(.orange)
                Text("Live preview")
                    .font(.caption.weight(.semibold))
                Text("rendered in chat")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
                Spacer()
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            Divider()
            WebContentPreviewView(html: html)
                .id(html)
                .frame(height: 340)
        }
        .background {
            RoundedRectangle(cornerRadius: 10)
                .fill(FinchPlatformColors.textBackground)
                .overlay {
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(.separator.opacity(0.5), lineWidth: 0.5)
                }
        }
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }

    // MARK: - Copying

    /// True when there is something for "Copy" to put on the clipboard.
    private var canCopy: Bool { !visibleText.isEmpty }

    private var hasMenuItems: Bool {
        canCopy || canRegenerate || canContinue || canEdit || canRegenerateFromPage
    }

    /// The right-click menu.
    ///
    /// The answer is parsed here rather than in `body` so that the transcript
    /// does not rebuild every answer's plain text on every render — the
    /// menu's contents are only ever wanted once it is open.
    @ViewBuilder
    private var menuItems: some View {
        if canCopy {
            Button("Copy", action: copyPlainText)
            // A streaming reply is plain text on screen and a user's own turn
            // is not markdown, so neither has a second form to offer.
            if !isUser, !isStreaming {
                Button("Copy as Markdown") { copyText(message.text) }
                codeItems
            }
            if !isStreaming {
                Divider()
                Button("Export PDF…") { export(.pdf) }
                Button("Export Word (.docx)…") { export(.docx) }
            }
        }
        if canEdit {
            if canCopy { Divider() }
            Button("Edit…", action: onEdit)
        }
        if canRegenerateFromPage {
            if canCopy || canEdit { Divider() }
            Button("Regenerate from Here…", action: onRegenerateFromPage)
        }
        if canRegenerate {
            if canCopy || canEdit || canRegenerateFromPage { Divider() }
            Button("Regenerate Reply", action: onRegenerate)
        }
        if canContinue {
            if canCopy || canEdit || canRegenerateFromPage || canRegenerate {
                Divider()
            }
            Button("Continue Reply", action: onContinue)
        }
    }

    /// One code block copies on click; several need a submenu, because a
    /// single "Copy Code" would have to guess which one is meant.
    @ViewBuilder
    private var codeItems: some View {
        let blocks = MessageCopyFormatter.codeBlocks(
            of: MarkdownDocumentCache.document(for: message.text))
        if blocks.count == 1 {
            Button("Copy Code") { copyText(blocks[0]) }
        } else if !blocks.isEmpty {
            Menu("Copy Code") {
                ForEach(Array(blocks.enumerated()), id: \.offset) { index, code in
                    Button(MessageCopyFormatter.codeBlockLabel(for: code, index: index)) {
                        copyText(code)
                    }
                }
            }
        }
    }

    /// What "Copy" means: the answer as it reads. A finished reply is written
    /// in markdown, so copying its source would paste the `**` and the `#`
    /// along with it.
    private func copyPlainText() {
        if isUser || isStreaming {
            copyText(visibleText)
        } else {
            copyText(MessageCopyFormatter.plainText(
                of: MarkdownDocumentCache.document(for: message.text)))
        }
    }

    private func copyText(_ text: String) {
        Clipboard.copy(text)
        withAnimation(.easeIn(duration: 0.12)) { copyFeedback = true }
    }

    // MARK: - Exporting

    private func export(_ format: AppDocumentExportFormat) {
        let document = MarkdownDocumentCache.document(for: message.text)
        do {
            let data: Data
            switch format {
            case .pdf:
                data = try AppDocumentExport.pdfData(for: document)
            case .docx:
                data = try AppDocumentExport.docxData(for: document)
            }
            exportRequest = ExportRequest(
                data: data,
                contentType: AppDocumentExport.contentType(for: format),
                filename: AppDocumentExport.suggestedFileName(
                    for: document, format: format))
        } catch {
            exportError = (error as? LocalizedError)?.errorDescription
                ?? error.localizedDescription
        }
    }

    private var actions: some View {
        HStack(spacing: 4) {
            actionButton(
                systemName: copyFeedback ? "checkmark.circle.fill" : "doc.on.doc",
                label: copyFeedback ? "Copied" : "Copy",
                tint: copyFeedback ? accentColor : .secondary,
                action: copyPlainText)
            if canRegenerate {
                actionButton(
                    systemName: "arrow.clockwise",
                    label: "Regenerate",
                    tint: .secondary,
                    action: onRegenerate)
            }
            if canContinue {
                actionButton(
                    systemName: "arrow.right.circle",
                    label: "Continue",
                    tint: .secondary,
                    action: onContinue)
            }
        }
        .padding(.leading, isUser ? 0 : 4)
    }

    private func actionButton(
        systemName: String,
        label: String,
        tint: Color,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.caption)
                .foregroundStyle(tint)
                .frame(width: 22, height: 22)
                .contentShape(Rectangle())
        }
        .buttonStyle(.borderless)
        .help(label)
        .accessibilityLabel(label)
    }
}

/// Three dots that rise in turn while the model is still prefilling.
private struct TypingIndicator: View {
    public var body: some View {
        HStack(spacing: 4) {
            ForEach(0..<3, id: \.self) { index in
                Circle()
                    .fill(.secondary)
                    .frame(width: 6, height: 6)
                    .phaseAnimator([0.25, 1.0]) { dot, opacity in
                        dot.opacity(opacity)
                    } animation: { _ in
                        .easeInOut(duration: 0.55).delay(Double(index) * 0.15)
                    }
            }
        }
        .frame(height: 18)
        .accessibilityLabel("Waiting for the first token")
    }
}

/// A cursor at the end of the reply being written.
private struct StreamingCaret: View {
    @Environment(\.finchAccentColor) private var accentColor

    public var body: some View {
        RoundedRectangle(cornerRadius: 1)
            .fill(accentColor)
            .frame(width: 2.5, height: 14)
            .phaseAnimator([1.0, 0.15]) { caret, opacity in
                caret.opacity(opacity)
            } animation: { _ in
                .easeInOut(duration: 0.6)
            }
            .accessibilityHidden(true)
    }
}
