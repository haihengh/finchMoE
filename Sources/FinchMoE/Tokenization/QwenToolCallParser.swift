import Foundation

/// Parser for Qwen 3.6/3.8 native tool calls.
///
/// The checkpoint's chat template asks the model to emit:
///
///     <tool_call>
///     <function=name>
///     <parameter=key>
///     value
///     </parameter>
///     </function>
///     </tool_call>
///
/// The Finch server previously only understood Gemma's `call:name{...}`
/// markers, so Qwen tool calls arrived as plain content and standard OpenAI
/// clients never saw `tool_calls`. This parser converts the blocks into the
/// same `ParsedToolCall` the Gemma path already emits.
public enum QwenToolCallParserError: Error, Equatable {
    case malformed
    case unknownTool(String)
    case oversized
}

public struct QwenToolCallParser: Sendable {
    public static let maximumBytes = 256 * 1024

    public struct Result: Equatable, Sendable {
        /// Parsed calls in document order.
        public let calls: [ParsedToolCall]
        /// The assistant text with the tool-call blocks removed. Prose before
        /// and after a call is preserved; the XML is not echoed back to the
        /// client as content.
        public let content: String

        public init(calls: [ParsedToolCall], content: String) {
            self.calls = calls
            self.content = content
        }
    }

    public init() {}

    public func parse(_ text: String,
                      allowedTools: Set<String>,
                      parameterTypes: [String: [String: String]] = [:],
                      idGenerator: @Sendable () -> String = {
                          "call_" + (0..<24).map { _ in
                              String(format: "%x", UInt8.random(in: 0...15))
                          }.joined()
                      }) throws -> Result {
        guard text.utf8.count <= Self.maximumBytes else {
            throw QwenToolCallParserError.oversized
        }
        var calls: [ParsedToolCall] = []
        var prose: [String] = []
        var cursor = text.startIndex
        while let callStart = text.range(of: "<tool_call>", range: cursor..<text.endIndex) {
            prose.append(String(text[cursor..<callStart.lowerBound]))
            guard let callEnd = text.range(of: "</tool_call>",
                                           range: callStart.upperBound..<text.endIndex) else {
                throw QwenToolCallParserError.malformed
            }
            let body = text[callStart.upperBound..<callEnd.lowerBound]
            calls.append(try parseBlock(String(body),
                                        allowedTools: allowedTools,
                                        parameterTypes: parameterTypes,
                                        id: idGenerator()))
            cursor = callEnd.upperBound
        }
        prose.append(String(text[cursor...]))
        let content = prose
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .joined(separator: "\n\n")
        return Result(calls: calls, content: content)
    }

    private func parseBlock(_ body: String,
                            allowedTools: Set<String>,
                            parameterTypes: [String: [String: String]],
                            id: String) throws -> ParsedToolCall {
        guard let functionStart = body.range(of: "<function=") else {
            throw QwenToolCallParserError.malformed
        }
        guard let nameEnd = body[functionStart.upperBound...].firstIndex(of: ">") else {
            throw QwenToolCallParserError.malformed
        }
        let name = body[functionStart.upperBound..<nameEnd]
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty,
              name.allSatisfy({ $0.isLetter || $0.isNumber || "_-.$".contains($0) }) else {
            throw QwenToolCallParserError.malformed
        }
        guard allowedTools.contains(name) else {
            throw QwenToolCallParserError.unknownTool(name)
        }
        guard let functionEnd = body.range(of: "</function>",
                                           range: nameEnd..<body.endIndex) else {
            throw QwenToolCallParserError.malformed
        }
        guard !body[functionEnd.upperBound...]
            .contains(where: { !$0.isWhitespace }) else {
            throw QwenToolCallParserError.malformed
        }
        var arguments: [String: JSONValue] = [:]
        var parameterCursor = nameEnd
        while let parameterStart = body.range(of: "<parameter=",
                                               range: parameterCursor..<functionEnd.lowerBound) {
            guard let keyEnd = body[parameterStart.upperBound...].firstIndex(of: ">") else {
                throw QwenToolCallParserError.malformed
            }
            let key = body[parameterStart.upperBound..<keyEnd]
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard GemmaToolCallParser.isRepresentableObjectKey(key) else {
                throw QwenToolCallParserError.malformed
            }
            guard let valueEnd = body.range(of: "</parameter>",
                                            range: keyEnd..<functionEnd.lowerBound) else {
                throw QwenToolCallParserError.malformed
            }
            let raw = body[body.index(after: keyEnd)..<valueEnd.lowerBound]
            let value = stripTemplateNewlines(String(raw))
            guard arguments[key] == nil else {
                throw QwenToolCallParserError.malformed
            }
            arguments[key] = decodeParameterValue(
                value,
                expectedType: parameterTypes[name]?[key])
            parameterCursor = valueEnd.upperBound
        }
        let object = JSONValue.object(arguments)
        return ParsedToolCall(id: id,
                              name: name,
                              arguments: object,
                              argumentsJSON: try object.encoded())
    }

    /// The template puts each value on its own line. Remove one framing
    /// newline from each edge, but preserve a value that intentionally ends
    /// with blank lines (code often does).
    private func stripTemplateNewlines(_ value: String) -> String {
        var result = value
        if result.hasPrefix("\n") { result.removeFirst() }
        if result.hasSuffix("\n") { result.removeLast() }
        return result
    }

    /// The template renders string values raw and non-strings as JSON. A raw
    /// value that happens to be valid JSON (a number, `true`, an object) is
    /// decoded; everything else stays a string.
    private func decodeParameterValue(_ value: String,
                                      expectedType: String?) -> JSONValue {
        if expectedType == "string" {
            // A string parameter can legitimately begin with `{` or `[` —
            // file content is the common case. The schema wins over the
            // syntax heuristic; only unquote a JSON-quoted string.
            if value.first == "\"",
               let data = value.data(using: .utf8),
               let decoded = try? JSONDecoder().decode(String.self, from: data) {
                return .string(decoded)
            }
            return .string(value)
        }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let first = trimmed.first,
              "{[-\"0123456789tfn".contains(first),
              let data = trimmed.data(using: .utf8),
              let decoded = try? JSONDecoder().decode(JSONValue.self, from: data) else {
            return .string(value)
        }
        if case .string(let string) = decoded {
            return .string(string)
        }
        return decoded
    }
}
