import Foundation

/// Text extracted from a document the user attached to one user turn.
///
/// Unlike images, the extracted text is stored inline in the chat archive:
/// it is what the model replays on later turns, so moving the attachment
/// directory must not change the conversation's meaning. The original file
/// name is kept for the bubble's chip; the bytes themselves are not retained.
public struct ChatDocumentAttachment: Codable, Equatable, Sendable, Identifiable {
    public var id: UUID
    public var name: String
    public var text: String
    /// Characters in the source document before the context budget cut it.
    /// Equal to `text.count` when `isTruncated` is false.
    public var originalCharacterCount: Int
    public var isTruncated: Bool

    public init(id: UUID = UUID(),
                name: String,
                text: String,
                originalCharacterCount: Int? = nil,
                isTruncated: Bool = false) {
        self.id = id
        self.name = name
        self.text = text
        self.originalCharacterCount = originalCharacterCount ?? text.count
        self.isTruncated = isTruncated
    }
}
