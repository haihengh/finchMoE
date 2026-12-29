import Foundation

/// One complete file the model proposes. The path is relative to the
/// workspace root; the app validates it and asks the user before writing.
public struct FinchFileEdit: Equatable, Sendable, Identifiable, Codable {
    public var path: String
    public var content: String

    public var id: String { path }

    public init(path: String, content: String) {
        self.path = path
        self.content = content
    }

    public var lineCount: Int {
        var body = content
        if body.hasSuffix("\n") { body.removeLast() }
        guard !body.isEmpty else { return 0 }
        return body.split(separator: "\n",
                          omittingEmptySubsequences: false).count
    }
}

/// A parsed file proposal waiting for the user's Apply action.
public struct PendingFileEdit: Identifiable, Equatable, Sendable {
    public var edit: FinchFileEdit
    public var isNewFile: Bool
    public var validationError: String?

    public var id: String { edit.path }

    public init(edit: FinchFileEdit,
                isNewFile: Bool,
                validationError: String? = nil) {
        self.edit = edit
        self.isNewFile = isNewFile
        self.validationError = validationError
    }
}

/// Reads the model's `finch-file` blocks. The format is deliberately a fence
/// with the path on the opening line rather than JSON: a whole HTML page
/// inside a JSON string spends tokens on escaping and is easy to break.
public enum FinchFileEditParser {
    private static let tag = "finch-file"

    public static func edits(in text: String) -> [FinchFileEdit] {
        let lines = text.components(separatedBy: "\n")
        var edits: [FinchFileEdit] = []
        var index = 0

        while index < lines.count {
            guard let opening = fence(in: lines[index]),
                  let path = path(fromFenceInfo: opening.info) else {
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

            // An unfinished block was cut off mid-file. Do not propose
            // writing truncated content.
            guard closed else { break }
            edits.append(FinchFileEdit(path: path,
                                       content: normalizedContent(
                                        body.joined(separator: "\n"))))
            index = cursor + 1
        }

        // The last block for a path wins, preserving the order of the winning
        // blocks.
        var result: [FinchFileEdit] = []
        for edit in edits {
            if let existing = result.firstIndex(where: {
                $0.path == edit.path
            }) {
                result[existing] = edit
            } else {
                result.append(edit)
            }
        }
        return result
    }

    /// Parses the part of a fence line after the backticks. Returns nil unless
    /// this is a `finch-file` fence with a path.
    public static func path(fromFenceInfo info: String) -> String? {
        let trimmed = info.trimmingCharacters(in: .whitespaces)
        let lower = trimmed.lowercased()
        guard lower == tag || lower.hasPrefix(tag + " ")
                || lower.hasPrefix(tag + ":")
                || lower.hasPrefix(tag + "\t") else {
            return nil
        }

        var rest = trimmed.dropFirst(tag.count)
            .trimmingCharacters(in: .whitespaces)
        if rest.hasPrefix(":") {
            rest = rest.dropFirst().trimmingCharacters(in: .whitespaces)
        }
        if rest.lowercased().hasPrefix("path") {
            let afterPath = rest.dropFirst(4)
                .trimmingCharacters(in: .whitespaces)
            if afterPath.hasPrefix("=") {
                rest = afterPath.dropFirst()
                    .trimmingCharacters(in: .whitespaces)
            }
        }

        let value: String
        if rest.hasPrefix("\"") {
            let remainder = rest.dropFirst()
            guard let end = remainder.firstIndex(of: "\"") else { return nil }
            value = String(remainder[..<end])
        } else if rest.hasPrefix("'") {
            let remainder = rest.dropFirst()
            guard let end = remainder.firstIndex(of: "'") else { return nil }
            value = String(remainder[..<end])
        } else {
            value = rest.split(whereSeparator: {
                $0 == " " || $0 == "\t"
            }).first.map(String.init) ?? ""
        }
        let path = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return path.isEmpty ? nil : path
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

    public static func normalizedContent(_ raw: String) -> String {
        var content = raw
        if content.hasPrefix("\n") { content.removeFirst() }
        if !content.isEmpty, !content.hasSuffix("\n") {
            content += "\n"
        }
        return content
    }
}

/// Adds the file-proposal format only to Code turns that look like a request
/// to create or change project files, keeping ordinary questions small.
public enum FileEditPrompt {
    private static let intentWords: Set<String> = [
        "create", "created", "build", "built", "make", "generate",
        "implement", "write", "add", "update", "edit", "modify",
        "change", "fix", "refactor", "scaffold", "prototype", "save",
        "rename", "delete", "move", "website", "site", "page", "pages",
        "app", "component", "project", "html", "css", "javascript",
        "swift", "python", "file", "files",
    ]

    public static func isFileEditRequest(_ text: String) -> Bool {
        let words = text.lowercased().split {
            !$0.isLetter && !$0.isNumber
        }
        return words.contains { intentWords.contains(String($0)) }
    }

    public static let instruction = """
    When the user asks you to create or change project files, include one \
    fenced block per file. Put the relative path on the opening fence:
    ```finch-file path=index.html
    <!doctype html>
    ...
    ```
    Put the complete file content inside the block, not a summary or a diff. \
    When changing an existing file, preserve its existing layout, copy, \
    styles, class names, imports, and unrelated code. Make only the change \
    the user asked for; do not replace the page with a generic redesign. If \
    you change a component's props, exports, or imports, also include every \
    file that uses it so the project still builds. The current file contents \
    included in the prompt are authoritative; ignore earlier code in the \
    conversation when it differs. Use paths relative to the workspace root; \
    quote a path that contains spaces. \
    You cannot read or write binary files (images, PDFs, video); their \
    contents are not included. Never write a text placeholder to a binary \
    path such as .png, .jpg, or .pdf. To copy or move an existing binary asset \
    inside the workspace (for example into public/), emit a finch-copy block:
    ```finch-copy
    from: asset/icon.png
    to: public/asset/icon.png
    ```
    Use one finch-copy block per copy; the app shows every proposed copy and \
    performs it only after the user applies the changes. \
    To propose a shell command (git, build, test, listing, etc.), emit a \
    finch-run block with the command on the following line:
    ```finch-run
    git status --short
    ```
    Use one command per block. The app asks the user to approve each command \
    and runs it in the workspace root; its exit code and output come back in \
    the next turn. Do not invent command output and do not claim a command ran \
    before you receive its result. Never use shell commands to create or edit \
    project files (use finch-file or finch-copy). For a git commit and push, \
    emit the git commands you want to run as finch-run blocks. The app shows \
    files to the user and writes them only after the user applies them. Put \
    the finch-file block(s) first and keep any explanation to at most one \
    sentence. If you are only explaining or answering a question, do not \
    include finch-file blocks. If a file contains three backticks, use four \
    backticks for the outer fence.
    """

    public static func augment(_ prompt: String,
                               userText: String) -> String {
        guard isFileEditRequest(userText) else { return prompt }
        return instruction + "\n\n" + prompt
    }
}
