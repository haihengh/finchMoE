import Foundation
import Testing
@testable import FinchMoEAppCore

@Suite struct CodeSessionStoreTests {
    @Test func savesAndLoadsCodeSessions() throws {
        let directory = try temporaryDirectory()
        let store = CodeSessionStore(directory: directory)
        let session = CodeSession(
            title: "Fix the tests",
            workspacePath: "/tmp/project",
            messages: [
                CodeMessage(role: .user, text: "Fix it",
                            modelText: "You are Finch Code.\n\nFix it"),
                CodeMessage(role: .assistant, text: "Done"),
            ])
        let archive = CodeSessionArchive(sessions: [session],
                                         activeSessionID: session.id)

        try store.save(archive)
        let loaded = store.load()

        #expect(loaded == archive)
        #expect(loaded?.sessions.first?.messages.first?.modelText
                == "You are Finch Code.\n\nFix it")
    }

    @Test func leavesCorruptArchivesAlone() throws {
        let directory = try temporaryDirectory()
        let store = CodeSessionStore(directory: directory)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        try Data("not json".utf8).write(to: store.fileURL)

        #expect(store.load() == nil)
        #expect(FileManager.default.fileExists(atPath: store.fileURL.path))
    }

    @Test func roundTripsAttachmentsAndDocuments() throws {
        let directory = try temporaryDirectory()
        let store = CodeSessionStore(directory: directory)
        let image = ChatImageAttachment(
            fileName: "code-attachments/session/message/image.jpg",
            mediaType: "image/jpeg",
            pixelWidth: 320,
            pixelHeight: 200)
        let document = ChatDocumentAttachment(
            name: "spec.txt", text: "A small specification.")
        let message = CodeMessage(
            role: .user,
            text: "Use these.",
            attachments: [image],
            documents: [document])
        let session = CodeSession(messages: [message])
        try store.save(CodeSessionArchive(sessions: [session],
                                          activeSessionID: session.id))

        let loaded = try #require(store.load()?.sessions.first?.messages.first)
        #expect(loaded.attachments == [image])
        #expect(loaded.documents == [document])
        #expect(loaded.isReplayable)
    }

    @Test func roundTripsAssistantFailureAndCompletionState() throws {
        let directory = try temporaryDirectory()
        let store = CodeSessionStore(directory: directory)
        let message = CodeMessage(role: .assistant, text: "partial",
                                  isComplete: true, failureText: "stopped")
        let session = CodeSession(messages: [message])
        try store.save(CodeSessionArchive(sessions: [session],
                                          activeSessionID: session.id))

        let loaded = try #require(store.load()?.sessions.first?.messages.first)
        #expect(loaded.isComplete)
        #expect(loaded.failureText == "stopped")
    }

    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("CodeSessionStoreTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        return directory
    }
}
