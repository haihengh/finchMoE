import FinchMoEAppCore
import SwiftUI

/// The scrolling conversation.
///
/// The reply being written is polled out of the generation mailbox at ~11 Hz
/// rather than driven by the model's token events: those are throttled for the
/// metrics HUD, while the mailbox is the lossless text channel, so this is what
/// keeps streaming smooth without making every token re-render the whole app.
public struct ChatTranscriptView: View {
    let model: AppModel

    public init(model: AppModel) {
        self.model = model
    }

    @State private var liveReplyText = ""
    @State private var isPinnedToBottom = true
    @State private var transcriptWidth: CGFloat = 0
    @State private var editingMessage: ChatMessage?
    @State private var regeneratingFromPageOf: ChatMessage?

    private var streamingMessageID: UUID? {
        guard model.isRunning, let last = model.activeMessages.last,
              last.role == .assistant else { return nil }
        return last.id
    }

    public var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                // A plain VStack, not a LazyVStack: laziness is worth little at
                // conversation sizes, and a lazy container does not always
                // propose the full width to its rows, which is what breaks
                // left/right bubble alignment. Finished answers are parsed
                // through `MarkdownDocumentCache`, so re-rendering the whole
                // stack while a reply streams stays cheap.
                VStack(alignment: .leading, spacing: 18) {
                    if model.activeMessages.isEmpty {
                        ChatEmptyStateView(model: model)
                            .padding(.top, 40)
                    } else {
                        ForEach(model.activeMessages) { message in
                            ChatMessageBubble(
                                message: message,
                                streamingText: message.id == streamingMessageID
                                    ? liveReplyText
                                    : nil,
                                attachmentImages: (message.attachments ?? [])
                                    .compactMap { model.attachmentData($0) },
                                canRegenerate: canRegenerate(message),
                                onRegenerate: model.regenerateLastReply,
                                canContinue: canContinue(message),
                                onContinue: model.continueLastReply,
                                canEdit: canEdit(message),
                                onEdit: { editingMessage = message },
                                canRegenerateFromPage: canRegenerateFromPage(message),
                                onRegenerateFromPage: {
                                    regeneratingFromPageOf = message
                                },
                                maxUserWidth: bubbleUserWidth,
                                maxAssistantWidth: bubbleAssistantWidth)
                                .id(message.id)
                        }
                    }
                }
                .padding(.horizontal, 28)
                .padding(.vertical, 24)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background {
                    GeometryReader { proxy in
                        Color.clear.preference(
                            key: ChatTranscriptWidthKey.self,
                            value: proxy.size.width)
                    }
                }
            }
            .onPreferenceChange(ChatTranscriptWidthKey.self) { width in
                if width > 0 { transcriptWidth = width }
            }
            .textSelection(.enabled)
            .defaultScrollAnchor(.bottom)
            #if canImport(UIKit)
            // Dragging the transcript puts the keyboard away instead of
            // leaving it to block the lower UI.
            .scrollDismissesKeyboard(.interactively)
            #endif
            .onScrollGeometryChange(for: Bool.self) { geometry in
                geometry.contentSize.height
                    - geometry.contentOffset.y
                    - geometry.containerSize.height < 120
            } action: { _, pinned in
                isPinnedToBottom = pinned
            }
            .onChange(of: model.activeMessages.count) { _, _ in
                scrollToBottom(proxy, animated: true)
            }
            .onChange(of: liveReplyText) { _, _ in
                guard isPinnedToBottom else { return }
                scrollToBottom(proxy, animated: false)
            }
            .onChange(of: model.activeSessionID) { _, _ in
                isPinnedToBottom = true
                scrollToBottom(proxy, animated: false)
            }
        }
        .task(id: streamPollKey) {
            liveReplyText = ""
            guard model.isRunning else { return }
            while !Task.isCancelled {
                let text = model.generationTranscriptMailbox?.completeText
                    ?? model.outputText
                if text != liveReplyText { liveReplyText = text }
                try? await Task.sleep(for: .milliseconds(90))
            }
        }
        .sheet(item: $editingMessage) { message in
            MessageEditSheet(message: message) { text in
                if message.role == .assistant {
                    model.resumeFromEditedReply(id: message.id, text: text)
                } else {
                    model.resendUserMessage(id: message.id, text: text)
                }
            }
        }
        .sheet(item: $regeneratingFromPageOf) { message in
            ReplyPageSheet(message: message,
                           pages: model.availableReplyPages) { page in
                model.regenerateLastReply(fromPage: page)
            }
        }
    }

    /// Restarts the poll when a run starts, stops, or the user switches chats.
    private var streamPollKey: String {
        "\(model.activeSessionID.uuidString)-\(model.isRunning)"
    }

    private func canRegenerate(_ message: ChatMessage) -> Bool {
        model.canRegenerateLastReply
            && message.role == .assistant
            && message.id == model.activeMessages.last?.id
    }

    /// The last reply can be extended from where it stopped. Only the last
    /// message qualifies — continuing an older reply would ignore everything
    /// after it.
    private func canContinue(_ message: ChatMessage) -> Bool {
        model.canContinueLastReply
            && message.role == .assistant
            && message.id == model.activeMessages.last?.id
    }

    /// A mid-reply regenerate only makes sense for the reply that just
    /// streamed: its pages describe the KV the session is still holding.
    private func canRegenerateFromPage(_ message: ChatMessage) -> Bool {
        model.canRegenerateFromReplyPage
            && message.role == .assistant
            && message.id == model.activeMessages.last?.id
    }

    /// User turns are editable anywhere (the edit drops the turns after it);
    /// a reply only while it is the last turn, because editing it replaces
    /// the reply and continues from the new text.
    private func canEdit(_ message: ChatMessage) -> Bool {
        guard !model.isRunning else { return false }
        if message.role == .assistant {
            return model.canContinueLastReply
                && message.id == model.activeMessages.last?.id
        }
        return true
    }

    private var bubbleUserWidth: CGFloat? {
        guard transcriptWidth > 0 else { return nil }
        return min(max(360, transcriptWidth * 0.66), 900)
    }

    private var bubbleAssistantWidth: CGFloat? {
        guard transcriptWidth > 0 else { return nil }
        return min(max(520, transcriptWidth * 0.9), 1_200)
    }

    private func scrollToBottom(_ proxy: ScrollViewProxy, animated: Bool) {
        guard let last = model.activeMessages.last else { return }
        if animated {
            withAnimation(.easeOut(duration: 0.2)) {
                proxy.scrollTo(last.id, anchor: .bottom)
            }
        } else {
            proxy.scrollTo(last.id, anchor: .bottom)
        }
    }
}

private struct ChatTranscriptWidthKey: PreferenceKey {
    static let defaultValue: CGFloat = 0

    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = max(value, nextValue())
    }
}

/// Shown when the active conversation has no messages yet.
private struct ChatEmptyStateView: View {
    let model: AppModel

    public var body: some View {
        VStack(spacing: 10) {
            Image(systemName: "bubble.left.and.bubble.right")
                .font(.system(size: 30))
                .foregroundStyle(.quaternary)
                .padding(.bottom, 2)
                .accessibilityHidden(true)

            Text("Start a conversation")
                .font(.title3.weight(.semibold))

            Text("Ask a question, or describe what you want written, explained, or planned.")
                .font(.callout)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 420)

            if let hint = statusHint {
                Text(hint)
                    .font(.callout)
                    .foregroundStyle(.tertiary)
                    .padding(.top, 2)
            }
            if let detail = model.presentation.detail {
                Text(detail)
                    .font(.caption)
                    .foregroundStyle(model.presentation.severity == .error ? .red : .secondary)
                    .multilineTextAlignment(.center)
            }
            if model.canLoadModel || model.canReloadModel {
                Button(model.canReloadModel ? "Reload Model" : "Load Model") {
                    if model.canReloadModel {
                        model.reloadModel()
                    } else {
                        model.loadModel()
                    }
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .padding(.top, 6)
            }
        }
        .frame(maxWidth: .infinity)
    }

    private var statusHint: String? {
        if case .loading = model.loadState { return "Loading the model" }
        if model.loadState.isFailed { return "The model could not be loaded" }
        if model.hasStaleLoadedRuntime { return "Reload the model to use changed settings" }
        if !model.loadState.isReady { return "Load the model to begin" }
        return nil
    }
}
