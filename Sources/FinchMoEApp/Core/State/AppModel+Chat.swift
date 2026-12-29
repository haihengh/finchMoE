import Foundation

/// Chat sessions and turns, split out of `AppModel.swift` because they are a
/// different concern from model loading and installation: this file owns the
/// conversation, that file owns the runtime.
extension AppModel {
    // MARK: - Reading

    /// The conversation on screen. Falls back to a session carrying the
    /// current id so the value is stable even if the list is momentarily
    /// inconsistent; `sessions` is never left empty by the mutators below.
    public var activeSession: ChatSession {
        sessions.first { $0.id == activeSessionID }
            ?? sessions.first
            ?? ChatSession(id: activeSessionID)
    }

    public var activeMessages: [ChatMessage] { activeSession.messages }

    /// True while a reply is streaming into the active conversation, which is
    /// what the transcript uses to decide whether the last bubble is still
    /// being written.
    public var isStreamingIntoActiveSession: Bool {
        guard let id = streamingAssistantMessageID else { return false }
        return activeSession.messages.contains { $0.id == id }
    }

    public var canStartNewSession: Bool { !isRunning }

    /// Regenerating re-asks the last question, so it needs a completed
    /// exchange to replace and a model that is ready to answer.
    public var canRegenerateLastReply: Bool {
        !isRunning && isModelAvailable && !loadState.isLoading && !hasStaleLoadedRuntime
            && activeSession.lastAssistantMessage != nil
            && activeSession.lastUserMessage != nil
    }

    // MARK: - Session lifecycle

    /// Starts a new conversation. A no-op when the conversation on screen is
    /// already empty, so repeatedly pressing New Chat does not pile up blank
    /// sessions in the sidebar.
    public func newSession() {
        guard canStartNewSession else { return }
        guard activeSession.hasMessages else { return }
        let session = ChatSession()
        sessions.insert(session, at: 0)
        activeSessionID = session.id
        syncLegacyTranscriptFromActiveSession()
        persistChatSessions()
    }

    public func selectSession(_ id: UUID) {
        guard canStartNewSession, id != activeSessionID else { return }
        guard sessions.contains(where: { $0.id == id }) else { return }
        activeSessionID = id
        syncLegacyTranscriptFromActiveSession()
        persistChatSessions()
    }

    public func deleteSession(_ id: UUID) {
        guard canStartNewSession else { return }
        chatStore?.removeAttachmentDirectory(relativePath: id.uuidString)
        ChatAttachmentImageCache.removeAll()
        sessions.removeAll { $0.id == id }
        if sessions.isEmpty { sessions = [ChatSession()] }
        if activeSessionID == id { activeSessionID = sessions[0].id }
        syncLegacyTranscriptFromActiveSession()
        persistChatSessions()
    }

    public func deleteAllSessions() {
        guard canStartNewSession else { return }
        if let chatStore {
            try? FileManager.default.removeItem(
                at: chatStore.attachmentsDirectory)
        }
        ChatAttachmentImageCache.removeAll()
        let session = ChatSession()
        sessions = [session]
        activeSessionID = session.id
        syncLegacyTranscriptFromActiveSession()
        persistChatSessions()
    }

    public func renameSession(_ id: UUID, to title: String) {
        guard let index = sessions.firstIndex(where: { $0.id == id }) else { return }
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard sessions[index].title != trimmed else { return }
        sessions[index].title = trimmed
        persistChatSessions()
    }

    /// Drops every message from the conversation on screen but keeps the
    /// session itself, so "Clear" reads as clearing the chat rather than
    /// silently starting a new one.
    func clearActiveSessionMessages() {
        var session = activeSession
        guard session.hasMessages else {
            persistChatSessions()
            return
        }
        chatStore?.removeAttachmentDirectory(
            relativePath: session.id.uuidString)
        ChatAttachmentImageCache.removeAll()
        session.removeAllMessages()
        replaceActiveSession(session)
        persistChatSessions()
    }

    /// Asks the last question again, dropping the reply being replaced so the
    /// model does not see its own previous answer as context.
    public func regenerateLastReply() {
        guard canRegenerateLastReply,
              let lastUser = activeSession.lastUserMessage else { return }
        let question = lastUser.text
        pendingImages = chatTurn(for: lastUser).images.map {
            AppPendingImage(id: $0.id,
                            data: $0.data,
                            mediaType: $0.mediaType,
                            pixelWidth: $0.pixelWidth,
                            pixelHeight: $0.pixelHeight)
        }
        pendingDocuments = (lastUser.documents ?? []).map {
            AppPendingDocument(id: $0.id,
                               name: $0.name,
                               text: $0.text,
                               originalCharacterCount: $0.originalCharacterCount,
                               isTruncated: $0.isTruncated)
        }
        var session = activeSession
        if session.messages.last?.role == .assistant {
            session.messages.removeLast()
        }
        if session.messages.last?.role == .user {
            session.messages.removeLast()
        }
        replaceActiveSession(session)
        deleteAttachments(for: lastUser)
        promptText = question
        run()
    }

    /// Asks the model to keep going from the end of the last reply. Unlike
    /// Regenerate, the partial reply stays in the history; the directive is a
    /// visible user turn (the chat template needs one), and the session's
    /// continuation cache resumes from the KV the reply wrote, so only the
    /// directive is prefilled.
    public static let continueDirective = "Continue exactly where you left off."

    /// True when there is a finished assistant turn to extend and the model
    /// is ready. A trailing user turn (typed but not sent) blocks it: the
    /// directive would land after that question.
    public var canContinueLastReply: Bool {
        !isRunning && isModelAvailable && !loadState.isLoading && !hasStaleLoadedRuntime
            && activeSession.messages.last?.role == .assistant
    }

    public func continueLastReply() {
        guard canContinueLastReply else { return }
        promptText = Self.continueDirective
        run()
    }

    /// Replaces a user turn with edited text, drops everything the model said
    /// after it, and asks again from there. The edited message is re-sent as a
    /// fresh turn; the ladder's earlier turn point can still resume behind the
    /// edit whenever the prefix before the change is token-identical.
    public func resendUserMessage(id: UUID, text: String) {
        guard !isRunning,
              let index = activeSession.messages.firstIndex(where: {
                  $0.id == id && $0.role == .user
              }) else { return }
        let edited = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !edited.isEmpty else { return }
        let message = activeSession.messages[index]
        let turn = chatTurn(for: message)
        pendingImages = turn.images.map {
            AppPendingImage(id: $0.id,
                            data: $0.data,
                            mediaType: $0.mediaType,
                            pixelWidth: $0.pixelWidth,
                            pixelHeight: $0.pixelHeight)
        }
        pendingDocuments = (message.documents ?? []).map {
            AppPendingDocument(id: $0.id,
                               name: $0.name,
                               text: $0.text,
                               originalCharacterCount: $0.originalCharacterCount,
                               isTruncated: $0.isTruncated)
        }
        var session = activeSession
        session.messages.removeSubrange(index...)
        replaceActiveSession(session)
        deleteAttachments(for: message)
        promptText = edited
        run()
    }

    /// Replaces the last reply with edited text and asks the model to keep
    /// going from it. The edited text cannot be vouched for by the
    /// continuation cache (decode did not write it), so the turn-boundary
    /// point re-prefills the edited reply before the directive. Editing a
    /// reply down to nothing is Regenerate by another name.
    public func resumeFromEditedReply(id: UUID, text: String) {
        guard canContinueLastReply,
              let last = activeSession.messages.last,
              last.id == id, last.role == .assistant else { return }
        var session = activeSession
        session.messages[session.messages.count - 1].text = text
        replaceActiveSession(session)
        promptText = Self.continueDirective
        run()
    }

    /// Replaces the last reply from one of its captured reply pages: the
    /// conversation up to the page is kept, the text after it is dropped, and
    /// the model decodes a new tail without prefilling anything. The pages
    /// come from the session's own decode, so they are only offered while the
    /// session still holds the KV that backs them.
    public var canRegenerateFromReplyPage: Bool {
        !isRunning && isModelAvailable && !loadState.isLoading && !hasStaleLoadedRuntime
            && promptReuseEnabled
            // A greedy turn runs the fused head, which never writes the logits
            // row a page resumes from.
            && temperature > 0
            && activeSession.messages.last?.role == .assistant
            && !availableReplyPages.isEmpty
    }

    public func regenerateLastReply(fromPage page: AppReplyPage) {
        guard canRegenerateFromReplyPage,
              let last = activeSession.messages.last,
              last.role == .assistant,
              page.textLength <= last.text.count else { return }
        let prefix = String(last.text.prefix(page.textLength))
        guard !prefix.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { return }
        pendingReplyFork = ReplyFork(position: page.position,
                                     prefixText: prefix)
        run()
    }

    /// Truncates the last reply to the fork's prefix and turns its bubble into
    /// the streaming target; no user turn is appended.
    func beginReplyFork(prefixText: String) {
        var session = activeSession
        guard let index = session.messages.indices.last,
              session.messages[index].role == .assistant else { return }
        session.messages[index].text = prefixText
        session.messages[index].isComplete = false
        streamingAssistantMessageID = session.messages[index].id
        session.updatedAt = Date()
        replaceActiveSession(session, moveToFront: true)
    }

    // MARK: - Turns

    /// Records the user's question and the assistant bubble that the running
    /// generation will fill in.
    func beginChatExchange(prompt: String,
                           images: [AppImageAttachment] = [],
                           documents: [AppPendingDocument] = []) {
        var session = activeSession
        let now = Date()
        let userID = UUID()
        var stored: [ChatImageAttachment] = []
        if let chatStore {
            for image in images {
                let ext = image.mediaType == "image/png" ? "png" : "jpg"
                let relative = "\(session.id.uuidString)/\(userID.uuidString)/\(image.id.uuidString).\(ext)"
                do {
                    try chatStore.saveAttachment(image.data, relativePath: relative)
                    stored.append(ChatImageAttachment(
                        id: image.id,
                        fileName: relative,
                        mediaType: image.mediaType,
                        pixelWidth: image.pixelWidth,
                        pixelHeight: image.pixelHeight))
                } catch {
                    // A file that cannot be written cannot be shown or
                    // replayed; the text turn still goes through.
                }
            }
        }
        session.append(ChatMessage(
            id: userID,
            role: .user,
            text: prompt,
            createdAt: now,
            attachments: stored.isEmpty ? nil : stored,
            documents: documents.isEmpty ? nil : documents.map(\.attachment)))
        let reply = ChatMessage(
            role: .assistant,
            text: "",
            createdAt: now,
            isComplete: false)
        streamingAssistantMessageID = reply.id
        session.append(reply)
        session.updatedAt = now
        replaceActiveSession(session, moveToFront: true)
    }

    /// Rebuilds one replayable turn, reloading its images from the attachment
    /// directory. Missing files are skipped rather than failing the turn.
    func chatTurn(for message: ChatMessage) -> AppChatTurn {
        let images = (message.attachments ?? []).compactMap { attachment -> AppImageAttachment? in
            guard let data = attachmentData(attachment) else { return nil }
            return AppImageAttachment(id: attachment.id,
                                      mediaType: attachment.mediaType,
                                      data: data,
                                      pixelWidth: attachment.pixelWidth,
                                      pixelHeight: attachment.pixelHeight)
        }
        return AppChatTurn(
            role: message.role,
            text: AppDocumentPrompt.compose(prompt: message.text,
                                              documents: message.documents ?? []),
            images: images)
    }

    /// Removes every persisted image belonging to one message (and the
    /// now-empty parent directories).
    func deleteAttachments(for message: ChatMessage) {
        guard let chatStore else { return }
        let sessionID = activeSessionID.uuidString
        for attachment in message.attachments ?? [] {
            ChatAttachmentImageCache.remove(fileName: attachment.fileName)
            chatStore.removeAttachment(relativePath: attachment.fileName)
        }
        chatStore.removeAttachmentDirectory(
            relativePath: "\(sessionID)/\(message.id.uuidString)")
    }

    /// Bytes for a persisted image, cached for the lifetime of the view.
    public func attachmentData(_ attachment: ChatImageAttachment) -> Data? {
        ChatAttachmentImageCache.data(attachment, store: chatStore)
    }

    /// Streams text into the bubble being written.
    func updateStreamingAssistantMessage(with text: String) {
        guard let id = streamingAssistantMessageID else { return }
        var session = activeSession
        guard let index = session.messages.firstIndex(where: { $0.id == id }),
              session.messages[index].text != text else { return }
        session.messages[index].text = text
        replaceActiveSession(session)
    }

    /// Closes the exchange once the run reaches a terminal state, keeping
    /// whatever was streamed and noting the error beside it.
    func endChatExchange(failureText: String?) {
        guard let id = streamingAssistantMessageID else { return }
        streamingAssistantMessageID = nil

        var session = activeSession
        guard let index = session.messages.firstIndex(where: { $0.id == id }) else {
            persistChatSessions()
            return
        }
        var reply = session.messages[index]
        if reply.text.isEmpty {
            reply.text = Self.longestStreamedText(
                generationTranscriptMailbox?.completeText ?? "",
                outputText)
        }
        reply.isComplete = true
        reply.failureText = failureText
        session.messages[index] = reply
        session.updatedAt = Date()
        replaceActiveSession(session)
        persistChatSessions()
    }

    /// A user-stopped generation is not a failure: the partial reply is still
    /// the model's answer, so it gets no error note.
    func chatFailureText(for error: AppInferenceError?) -> String? {
        guard let error else { return nil }
        if case .cancelled = error { return nil }
        return error.userMessage
    }

    // MARK: - Storage

    /// Rebuilds the session list from disk, or starts one empty conversation
    /// when there is nothing stored yet.
    func restoreChatSessions() {
        if let archive = chatStore?.load(), !archive.sessions.isEmpty {
            sessions = archive.sessions.sorted { $0.updatedAt > $1.updatedAt }
            if let stored = archive.activeSessionID,
               sessions.contains(where: { $0.id == stored }) {
                activeSessionID = stored
            } else {
                activeSessionID = sessions[0].id
            }
        } else {
            let session = ChatSession()
            sessions = [session]
            activeSessionID = session.id
        }
        syncLegacyTranscriptFromActiveSession()
    }

    func persistChatSessions() {
        guard let chatStore else { return }
        let archive = ChatSessionArchive(
            sessions: sessions,
            activeSessionID: activeSessionID)
        try? chatStore.save(archive)
    }

    /// Points the legacy single-exchange transcript mirrors at the active
    /// conversation, so the status HUD and the copy actions keep describing
    /// what is actually on screen after a session switch.
    func syncLegacyTranscriptFromActiveSession() {
        let session = activeSession
        outputPromptText = session.lastUserMessage?.text ?? ""
        outputText = session.lastAssistantMessage?.text ?? ""
        generationTranscriptMailbox?.reset()
        diagnostics = nil
        error = nil
    }

    // MARK: - Helpers

    private func replaceActiveSession(
        _ session: ChatSession,
        moveToFront: Bool = false
    ) {
        if let index = sessions.firstIndex(where: { $0.id == session.id }) {
            sessions[index] = session
            if moveToFront, index != 0 {
                sessions.remove(at: index)
                sessions.insert(session, at: 0)
            }
        } else {
            sessions.insert(session, at: 0)
        }
    }

    /// The mailbox is the lossless channel and `outputText` the delta-merged
    /// one; whichever saw more of the reply is the one to keep.
    static func longestStreamedText(_ lhs: String, _ rhs: String) -> String {
        lhs.count >= rhs.count ? lhs : rhs
    }
}

#if DEBUG
extension AppModel {
    /// Development hook: installs a conversation without loading a model, so
    /// previews and the offscreen snapshot renderer can show the chat UI with
    /// real content.
    public func debugReplaceChatSessions(
        _ sessions: [ChatSession],
        activeSessionID: UUID? = nil
    ) {
        self.sessions = sessions.isEmpty ? [ChatSession()] : sessions
        self.activeSessionID = activeSessionID ?? self.sessions[0].id
        syncLegacyTranscriptFromActiveSession()
    }
}
#endif
