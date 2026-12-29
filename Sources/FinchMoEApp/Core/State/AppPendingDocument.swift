import Foundation

/// A text document the user attached to the draft but has not sent yet.
///
/// Only extracted text is kept: the source bytes are read once by
/// `AppDocumentImport` and never stored, which is what lets a PDF's text be
/// replayed on later turns without carrying the PDF itself.
public struct AppPendingDocument: Identifiable, Equatable, Sendable {
    public let id: UUID
    public var name: String
    public var text: String
    /// Characters in the source document before the context budget cut it.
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

    public var attachment: ChatDocumentAttachment {
        ChatDocumentAttachment(id: id,
                               name: name,
                               text: text,
                               originalCharacterCount: originalCharacterCount,
                               isTruncated: isTruncated)
    }
}
