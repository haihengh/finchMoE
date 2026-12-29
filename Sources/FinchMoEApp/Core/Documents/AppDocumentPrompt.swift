import Foundation

/// Wraps extracted document text into the user turn the model sees.
///
/// The delimiters are plain text, not a chat-template construct: every family
/// tokenizes them as ordinary tokens, and the user can edit them out of the
/// prompt after import. A document name is reduced to one line before it is
/// placed in the opening tag so a file name cannot break the framing.
public enum AppDocumentPrompt {
    public static func compose(prompt: String,
                               documents: [AppPendingDocument]) -> String {
        compose(prompt: prompt, documents: documents.map(\.attachment))
    }

    public static func compose(prompt: String,
                               documents: [ChatDocumentAttachment]) -> String {
        guard !documents.isEmpty else { return prompt }

        var parts: [String] = []
        parts.reserveCapacity(documents.count + 1)
        for document in documents {
            parts.append(
                "<document name=\"\(sanitizedName(document.name))\">\n"
                + document.text
                + "\n</document>")
        }
        if !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            parts.append(prompt)
        }
        return parts.joined(separator: "\n\n")
    }

    static func sanitizedName(_ name: String) -> String {
        let oneLine = name
            .replacingOccurrences(of: "\r", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "\"", with: "'")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return oneLine.isEmpty ? "document" : oneLine
    }
}
