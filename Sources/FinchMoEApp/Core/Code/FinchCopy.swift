import Foundation

/// One copy of an existing workspace file (usually a binary asset such as an
/// image) proposed by the model. Paths are relative to the workspace root; the
/// app validates them and asks the user before copying.
public struct FinchCopyOperation: Equatable, Sendable, Identifiable, Codable {
    public var source: String
    public var destination: String

    public var id: String { source + "->" + destination }

    public init(source: String, destination: String) {
        self.source = source
        self.destination = destination
    }
}

/// A parsed copy proposal waiting for the user's Apply action.
public struct PendingFileCopy: Identifiable, Equatable, Sendable {
    public var copy: FinchCopyOperation
    public var validationError: String?

    public var id: String { copy.id }

    public init(copy: FinchCopyOperation, validationError: String? = nil) {
        self.copy = copy
        self.validationError = validationError
    }
}

/// Reads the model's `finch-copy` blocks. Binary assets cannot travel inside a
/// text `finch-file` block (an LLM cannot reproduce PNG/JPEG bytes), so moving
/// or copying an existing asset is expressed as a path copy instead:
///
/// ```finch-copy
/// from: asset/finchmoe-app-icon.png
/// to: public/asset/finchmoe-app-icon.png
/// ```
public enum FinchCopyParser {
    private static let tag = "finch-copy"

    public static func copies(in text: String) -> [FinchCopyOperation] {
        let lines = text.components(separatedBy: "\n")
        var copies: [FinchCopyOperation] = []
        var index = 0
        while index < lines.count {
            guard let opening = fence(in: lines[index]),
                  opening.info.lowercased() == tag else {
                index += 1
                continue
            }
            var body: [String] = []
            var cursor = index + 1
            var closed = false
            while cursor < lines.count {
                if isClosingFence(lines[cursor],
                                  character: opening.character,
                                  count: opening.count) {
                    closed = true
                    break
                }
                body.append(lines[cursor])
                cursor += 1
            }
            guard closed else { break }
            var source: String?
            var destination: String?
            for line in body {
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                guard let colon = trimmed.firstIndex(of: ":") else { continue }
                let key = trimmed[..<colon].trimmingCharacters(in: .whitespaces)
                    .lowercased()
                var value = trimmed[trimmed.index(after: colon)...]
                    .trimmingCharacters(in: .whitespaces)
                if value.count >= 2,
                   (value.hasPrefix("\"") && value.hasSuffix("\""))
                    || (value.hasPrefix("'") && value.hasSuffix("'")) {
                    value = String(value.dropFirst().dropLast())
                }
                if key == "from" {
                    source = value
                } else if key == "to" {
                    destination = value
                }
            }
            if let source, let destination,
               !source.isEmpty, !destination.isEmpty {
                copies.append(FinchCopyOperation(source: source,
                                                 destination: destination))
            }
            index = cursor + 1
        }
        return copies
    }

    private struct Fence {
        var character: Character
        var count: Int
        var info: String
    }

    private static func fence(in line: String) -> Fence? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard let first = trimmed.first,
              first == "`" || first == "~" else {
            return nil
        }
        let count = trimmed.prefix { $0 == first }.count
        guard count >= 3 else { return nil }
        let info = String(trimmed.dropFirst(count))
            .trimmingCharacters(in: .whitespaces)
        return Fence(character: first, count: count, info: info)
    }

    private static func isClosingFence(_ line: String,
                                       character: Character,
                                       count: Int) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return false }
        let run = trimmed.prefix { $0 == character }.count
        guard run >= count else { return false }
        return trimmed.dropFirst(run)
            .trimmingCharacters(in: .whitespaces).isEmpty
    }
}
