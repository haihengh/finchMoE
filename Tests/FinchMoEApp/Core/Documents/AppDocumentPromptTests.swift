import Foundation
import Testing
@testable import FinchMoEAppCore

@Suite struct AppDocumentPromptTests {
    @Test func wrapsDocumentsBeforeTheUserPrompt() {
        let document = AppPendingDocument(
            name: "notes.txt",
            text: "Alpha beta")
        let prompt = AppDocumentPrompt.compose(
            prompt: "Summarize this.",
            documents: [document])
        #expect(prompt == """
        <document name="notes.txt">
        Alpha beta
        </document>

        Summarize this.
        """)
    }

    @Test func documentOnlyTurnsNeedNoTypedPrompt() {
        let prompt = AppDocumentPrompt.compose(
            prompt: "   ",
            documents: [AppPendingDocument(name: "a.pdf", text: "Body")])
        #expect(prompt.hasSuffix("</document>"))
        #expect(!prompt.contains("\n\n   "))
    }

    @Test func aDocumentNameCannotBreakTheFraming() {
        let name = "line one\nline \"two\""
        let prompt = AppDocumentPrompt.compose(
            prompt: "",
            documents: [AppPendingDocument(name: name, text: "Body")])
        #expect(prompt.contains("<document name=\"line one line 'two'\">"))
    }

    @Test func chatMessagesCarryDocumentsThroughTheArchive() throws {
        let message = ChatMessage(
            role: .user,
            text: "",
            documents: [ChatDocumentAttachment(name: "a.txt", text: "Alpha")])
        #expect(message.isReplayable)
        let encoded = try JSONEncoder().encode(message)
        let decoded = try JSONDecoder().decode(ChatMessage.self, from: encoded)
        #expect(decoded.documents?.first?.text == "Alpha")
    }

    @Test func aDocumentOnlySessionIsTitledByItsFile() {
        let session = ChatSession(messages: [
            ChatMessage(
                role: .user,
                text: "",
                documents: [ChatDocumentAttachment(name: "notes.txt", text: "Alpha")]),
        ])
        #expect(session.displayTitle == "notes.txt")
    }

    @MainActor
    @Test func appModelSendsAndReplaysAttachedDocumentText() throws {
        let model = AppModel()
        model.modelPathText = FileManager.default.temporaryDirectory.path
        model.loadState = .ready(
            modelDirectory: FileManager.default.temporaryDirectory,
            loadSeconds: 1)
        model.addPendingDocuments([AppPendingDocument(
            name: "notes.txt",
            text: "Alpha beta")])
        #expect(model.canRun)

        let request = try model.makeRequest()
        #expect(request.prompt.contains("<document name=\"notes.txt\">"))
        #expect(request.prompt.contains("Alpha beta"))

        model.beginChatExchange(prompt: "", documents: model.pendingDocuments)
        let user = try #require(model.activeSession.messages.first)
        #expect(user.role == .user)
        #expect(user.text.isEmpty)
        #expect(user.documents?.count == 1)

        let turn = model.chatTurn(for: user)
        #expect(turn.text.contains("<document name=\"notes.txt\">"))
        #expect(turn.text.contains("Alpha beta"))
    }
}
