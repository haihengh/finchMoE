import FinchMoEAppCore
import SwiftUI
import UniformTypeIdentifiers

/// The conversation list down the left edge: every chat the user has had, with
/// the newest at the top, plus the actions that manage them.
public struct ChatSessionSidebar: View {
    let model: AppModel
    /// The Mac's three-column layout keeps the historical width; the iOS
    /// slide-out drawer asks for a wider panel.
    var width: CGFloat = 236
    /// Non-nil where the panel can be slid away — the iOS drawer and the
    /// iPad shell's standing column — so the header gets a close control.
    var onClose: (() -> Void)?
    /// False when a window-level tab strip already owns the traffic-light
    /// clearance and drag region above this sidebar.
    var showsTitleBarDragArea: Bool

    public init(model: AppModel,
                width: CGFloat = 236,
                onClose: (() -> Void)? = nil,
                showsTitleBarDragArea: Bool = true) {
        self.model = model
        self.width = width
        self.onClose = onClose
        self.showsTitleBarDragArea = showsTitleBarDragArea
    }

    @State private var renameTarget: ChatSession?
    @State private var renameDraft = ""
    @State private var isConfirmingDeleteAll = false
    @State private var exportRequest: ExportRequest?
    @State private var exportError: String?
    @Environment(\.finchAccentColor) private var accentColor

    private struct ExportRequest: Identifiable {
        let id = UUID()
        let data: Data
        let contentType: UTType
        let filename: String
    }

    public var body: some View {
        VStack(spacing: 0) {
            if showsTitleBarDragArea {
                titleBarDragArea
            }
            header
            Divider()
            list
                // Kept off the outer stack: a second alert on the same view
                // would compete with the rename alert attached below.
                .alert("Export failed", isPresented: Binding(
                    get: { exportError != nil },
                    set: { if !$0 { exportError = nil } })) {
                    Button("OK") { exportError = nil }
                } message: {
                    Text(exportError ?? "")
                }
            Divider()
            footer
        }
        .frame(width: width)
        .background(FinchPlatformColors.underPageBackground)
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
        .alert("Rename Chat", isPresented: renameBinding) {
            TextField("Name", text: $renameDraft)
            Button("Cancel", role: .cancel) { renameTarget = nil }
            Button("Rename") {
                if let target = renameTarget {
                    model.renameSession(target.id, to: renameDraft)
                }
                renameTarget = nil
            }
        }
        .confirmationDialog(
            "Delete every chat?",
            isPresented: $isConfirmingDeleteAll,
            titleVisibility: .visible
        ) {
            Button("Delete All Chats", role: .destructive) {
                model.deleteAllSessions()
            }
        } message: {
            Text("This removes the whole chat history and cannot be undone.")
        }
    }

    /// The traffic lights float over the top-left of the window, so the list
    /// starts below them and this strip keeps the window draggable.
    ///
    /// `WindowDragGesture` is macOS-only, and the iOS drawer sits inside the
    /// safe area with no window frame to drag, so the strip is omitted there.
    private var titleBarDragArea: some View {
        #if canImport(AppKit)
        Color.clear
            .frame(height: 38)
            .contentShape(Rectangle())
            .gesture(WindowDragGesture())
        #else
        EmptyView()
        #endif
    }

    private var header: some View {
        HStack(spacing: 8) {
            if let onClose {
                Button(action: onClose) {
                    Label("Close chat list", systemImage: "chevron.left")
                        .labelStyle(.iconOnly)
                        .frame(width: 26, height: 26)
                        .contentShape(Circle())
                }
                .buttonStyle(.borderless)
                .help("Close chat list")
                .accessibilityLabel("Close chat list")
            }
            Text("Chats")
                .font(.headline)
            Spacer()
            Button(action: model.newSession) {
                Label("New Chat", systemImage: "square.and.pencil")
                    .labelStyle(.iconOnly)
                    .frame(width: 26, height: 26)
                    .contentShape(Circle())
            }
            .buttonStyle(.borderless)
            .disabled(!model.canStartNewSession)
            .help("New chat (\u{2318}N)")
            .accessibilityLabel("New chat")
        }
        .padding(.horizontal, 14)
        .padding(.bottom, 10)
    }

    private var list: some View {
        ScrollView {
            LazyVStack(spacing: 2) {
                ForEach(model.sessions) { session in
                    row(for: session)
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 8)
        }
    }

    private func row(for session: ChatSession) -> some View {
        let isActive = session.id == model.activeSessionID
        return Button {
            model.selectSession(session.id)
        } label: {
            HStack(spacing: 8) {
                Image(systemName: isActive ? "bubble.left.fill" : "bubble.left")
                    .font(.caption)
                    .foregroundStyle(isActive
                                     ? accentColor
                                     : Color.secondary)
                    .frame(width: 14)
                VStack(alignment: .leading, spacing: 1) {
                    Text(session.displayTitle)
                        .font(.callout)
                        .lineLimit(1)
                        .foregroundStyle(.primary)
                    Text(subtitle(for: session))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 7)
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(.rect(cornerRadius: 8))
        }
        .buttonStyle(.plain)
        .background {
            RoundedRectangle(cornerRadius: 8)
                .fill(isActive
                      ? accentColor.opacity(0.16)
                      : Color.clear)
        }
        .disabled(!model.canStartNewSession)
        .contextMenu {
            Button("Rename\u{2026}") {
                renameDraft = session.title
                renameTarget = session
            }
            Button("Copy Conversation") {
                Clipboard.copy(session.plainTextTranscript)
            }
            .disabled(session.messages.isEmpty)
            Button("Export Conversation as PDF…") {
                exportConversation(session, format: .pdf)
            }
            .disabled(session.messages.isEmpty)
            Button("Export Conversation as Word…") {
                exportConversation(session, format: .docx)
            }
            .disabled(session.messages.isEmpty)
            Divider()
            Button("Delete", role: .destructive) {
                model.deleteSession(session.id)
            }
        }
        .accessibilityLabel(session.displayTitle)
        .accessibilityValue(isActive ? "Current chat" : "")
    }

    private func exportConversation(_ session: ChatSession,
                                    format: AppDocumentExportFormat) {
        let markdown = Self.markdownTranscript(session)
        let document = MarkdownDocument.parse(markdown)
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

    static func markdownTranscript(_ session: ChatSession) -> String {
        var parts = ["# \(session.displayTitle)"]
        for message in session.messages where message.isComplete {
            guard !message.text.isEmpty
                    || !(message.documents?.isEmpty ?? true) else { continue }
            let speaker = message.role == .user ? "You" : "FinchMoE"
            var text = message.text
            if let documents = message.documents, !documents.isEmpty {
                let names = documents.map(\.name).joined(separator: ", ")
                if !text.isEmpty { text += "\n\n" }
                text += "*Attached documents: \(names)*"
            }
            parts.append("## \(speaker)\n\n\(text)")
        }
        return parts.joined(separator: "\n\n")
    }

    private func subtitle(for session: ChatSession) -> String {
        let turns = session.messages.count
        let stamp = session.updatedAt.formatted(.relative(presentation: .numeric))
        guard turns > 0 else { return stamp }
        return "\(turns) message\(turns == 1 ? "" : "s") \u{00B7} \(stamp)"
    }

    private var footer: some View {
        HStack(spacing: 8) {
            Button("Delete All\u{2026}") {
                isConfirmingDeleteAll = true
            }
            .buttonStyle(.borderless)
            .font(.caption)
            .foregroundStyle(.secondary)
            .disabled(!model.canStartNewSession || model.sessions.count <= 1)
            Spacer()
            Text("\(model.sessions.count)")
                .font(.caption.monospacedDigit())
                .foregroundStyle(.tertiary)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
    }

    private var renameBinding: Binding<Bool> {
        Binding {
            renameTarget != nil
        } set: { isPresented in
            if !isPresented { renameTarget = nil }
        }
    }

}
