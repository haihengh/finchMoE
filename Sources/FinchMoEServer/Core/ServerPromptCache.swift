import Foundation
import FinchMoE

/// Opt-in diagnostics for the single-prefix cache. Set
/// `FINCH_PROMPT_CACHE_DEBUG=1` in the server environment to emit one line per
/// publish/match decision. Off by default; the lines are intentionally
/// metadata-only (counts and token ids, never prompt content).
enum PromptCacheDebug {
    static let enabled =
        ProcessInfo.processInfo.environment["FINCH_PROMPT_CACHE_DEBUG"] == "1"

    static func log(_ message: @autoclosure () -> String) {
        guard enabled else { return }
        FileHandle.standardError.write(Data(("[prompt-cache] " + message() + "\n").utf8))
    }
}

public enum ServerPromptCacheMode: String, Sendable, Equatable {
    case off
    case singlePrefix = "single-prefix"
}

struct ServerPromptCacheDomain: Sendable, Equatable {
    let modelID: String
    let sourceSnapshotHash: String?
    let runtimeProfileHash: String
    let maximumContext: Int
    let kvStorage: String
    let fp16RingEnabled: Bool
    let templateSHA256: String
}

struct CachedAssistantTurn: Sendable, Equatable {
    let message: GFTokenizer.Message
    let rawStopReason: StopReason
}

struct ServerPromptCacheEntry: Sendable, Equatable {
    let domain: ServerPromptCacheDomain
    let inputMessages: [GFTokenizer.Message]
    let tools: [GFTokenizer.FunctionDefinition]
    let assistantTurn: CachedAssistantTurn
    let kvBackedTokenIDs: [Int32]
    let uncommittedBoundaryTokenIDs: [Int32]
    let kvPosition: Int
}

enum ServerPromptCacheMatch: Sendable, Equatable {
    case miss
    case hit(effectivePromptIDs: [Int32], cachedPromptTokens: Int)
}

struct ServerPromptCache: Sendable {
    private(set) var entry: ServerPromptCacheEntry?

    mutating func invalidate() {
        entry = nil
    }

    mutating func publish(
        domain: ServerPromptCacheDomain,
        request: ValidatedChatRequest,
        content: String,
        calls: [ParsedToolCall],
        result: RawDecodeResult,
        stopStringFiltered: Bool = false
    ) {
        let rejection: String?
        if result.kvPosition != result.kvBackedTokenIDs.count {
            rejection = "kv_position"
        } else if result.kvBackedTokenIDs.isEmpty {
            rejection = "empty_history"
        } else if result.uncommittedBoundaryTokenIDs.count != 1 {
            rejection = "boundary_count"
        } else if stopStringFiltered {
            rejection = "stop_string_filtered"
        } else if result.reason == .endOfTurn
                    || result.reason == .toolCalls
                    || result.reason == .maxTokens
                    // A tool-call turn can close with EOS instead of the
                    // tool-response token. The EOS is the uncommitted
                    // boundary, so the tool-result continuation can still
                    // resume at kvPosition. Text turns ending in EOS remain
                    // uncacheable (their continuation template expects EOT).
                    || (result.reason == .eos && !calls.isEmpty) {
            rejection = nil
        } else {
            rejection = "reason"
        }
        guard rejection == nil else {
            entry = nil
            PromptCacheDebug.log(
                "drop why=\(rejection ?? "?") raw=\(result.reason) "
                + "kv_position=\(result.kvPosition) "
                + "backed=\(result.kvBackedTokenIDs.count) "
                + "boundary=\(result.uncommittedBoundaryTokenIDs) "
                + "stop_filtered=\(stopStringFiltered) calls=\(calls.count)")
            return
        }
        let historicalCalls = calls.map {
            GFTokenizer.HistoricalToolCall(
                id: $0.id,
                name: $0.name,
                arguments: $0.arguments)
        }
        // Keep prose that preceded a tool call: clients echo the assistant
        // message back verbatim on the next turn, and the replay matcher must
        // compare against what was actually sent. Dropping it made every
        // tool-call turn with a preamble miss the message-level continuation.
        let assistant = GFTokenizer.Message(
            role: .assistant,
            content: content,
            toolCalls: historicalCalls)
        entry = ServerPromptCacheEntry(
            domain: domain,
            inputMessages: request.messages,
            tools: request.tools,
            assistantTurn: CachedAssistantTurn(
                message: assistant,
                rawStopReason: result.reason),
            kvBackedTokenIDs: result.kvBackedTokenIDs,
            uncommittedBoundaryTokenIDs: result.uncommittedBoundaryTokenIDs,
            kvPosition: result.kvPosition)
        PromptCacheDebug.log(
            "publish raw=\(result.reason) kv_position=\(result.kvPosition) "
            + "backed=\(result.kvBackedTokenIDs.count) "
            + "boundary=\(result.uncommittedBoundaryTokenIDs) "
            + "calls=\(calls.count) content_bytes=\(content.utf8.count)")
    }

    func match(
        domain: ServerPromptCacheDomain,
        request: ValidatedChatRequest,
        renderedPromptIDs: [Int32],
        tokenizer: GFTokenizer
    ) -> ServerPromptCacheMatch {
        guard let entry else {
            PromptCacheDebug.log("miss why=no_entry")
            return .miss
        }
        guard entry.domain == domain else {
            PromptCacheDebug.log("miss why=domain")
            return .miss
        }
        guard entry.tools == request.tools else {
            PromptCacheDebug.log(
                "miss why=tools cached=\(entry.tools.count) incoming=\(request.tools.count)")
            return .miss
        }
        guard entry.kvPosition == entry.kvBackedTokenIDs.count,
              entry.kvPosition > 0,
              entry.uncommittedBoundaryTokenIDs.count == 1 else {
            PromptCacheDebug.log(
                "miss why=entry_state kv_position=\(entry.kvPosition) "
                + "backed=\(entry.kvBackedTokenIDs.count) "
                + "boundary_count=\(entry.uncommittedBoundaryTokenIDs.count) "
                + "raw=\(entry.assistantTurn.rawStopReason)")
            return .miss
        }

        if renderedPromptIDs.count > entry.kvPosition,
           renderedPromptIDs.prefix(entry.kvPosition)
            .elementsEqual(entry.kvBackedTokenIDs) {
            PromptCacheDebug.log(
                "hit why=prefix cached=\(entry.kvPosition) "
                + "rendered=\(renderedPromptIDs.count) "
                + "raw=\(entry.assistantTurn.rawStopReason) "
                + "calls=\(entry.assistantTurn.message.toolCalls.count)")
            return .hit(
                effectivePromptIDs: renderedPromptIDs,
                cachedPromptTokens: entry.kvPosition)
        }

        let inputCount = entry.inputMessages.count
        guard request.messages.count > inputCount + 1 else {
            PromptCacheDebug.log(
                "miss why=message_shape input=\(inputCount) incoming=\(request.messages.count)")
            return .miss
        }
        guard request.messages.prefix(inputCount)
                .elementsEqual(entry.inputMessages) else {
            PromptCacheDebug.log(
                "miss why=input_prefix input=\(inputCount) incoming=\(request.messages.count)")
            return .miss
        }
        guard assistantMatches(
                request.messages[inputCount],
                entry.assistantTurn.message) else {
            let incoming = request.messages[inputCount]
            PromptCacheDebug.log(
                "miss why=assistant incoming_calls=\(incoming.toolCalls.count) "
                + "cached_calls=\(entry.assistantTurn.message.toolCalls.count) "
                + "incoming_ids=\(incoming.toolCalls.map(\.id)) "
                + "cached_ids=\(entry.assistantTurn.message.toolCalls.map(\.id)) "
                + "incoming_content=\(incoming.content?.utf8.count ?? -1) "
                + "cached_content=\(entry.assistantTurn.message.content?.utf8.count ?? -1)")
            return .miss
        }
        let continuation = Array(request.messages.dropFirst(inputCount + 1))
        PromptCacheDebug.log(
            "msg_continue raw=\(entry.assistantTurn.rawStopReason) "
            + "calls=\(entry.assistantTurn.message.toolCalls.count) "
            + "continuation=\(continuation.count) "
            + "roles=\(continuation.map(\.role.rawValue))")

        if entry.assistantTurn.message.toolCalls.isEmpty {
            return matchTextContinuation(
                entry: entry,
                continuation: continuation,
                tokenizer: tokenizer)
        }
        return matchToolContinuation(
            entry: entry,
            request: request,
            continuation: continuation,
            tokenizer: tokenizer)
    }

    private func assistantMatches(
        _ incoming: GFTokenizer.Message,
        _ cached: GFTokenizer.Message
    ) -> Bool {
        guard incoming.role == .assistant,
              cached.role == .assistant,
              incoming.toolCalls == cached.toolCalls,
              incoming.toolCallID == cached.toolCallID,
              incoming.name == cached.name else {
            return false
        }
        // Tool-call turns may carry assistant prose before the call; compare
        // it like any other content. Normalize nil/empty so clients that send
        // null and servers that stored "" still match.
        return (incoming.content ?? "") == (cached.content ?? "")
    }

    private func matchTextContinuation(
        entry: ServerPromptCacheEntry,
        continuation: [GFTokenizer.Message],
        tokenizer: GFTokenizer
    ) -> ServerPromptCacheMatch {
        guard continuation.count == 1,
              continuation[0].role == .user,
              let content = continuation[0].content,
              continuation[0].toolCalls.isEmpty,
              continuation[0].toolCallID == nil,
              entry.assistantTurn.rawStopReason == .endOfTurn
                || entry.assistantTurn.rawStopReason == .maxTokens else {
            PromptCacheDebug.log(
                "miss why=text_shape continuation=\(continuation.count) "
                + "raw=\(entry.assistantTurn.rawStopReason)")
            return .miss
        }
        var bridge = tokenizer.encodeTextContinuation(userContent: content)
        if entry.assistantTurn.rawStopReason == .maxTokens {
            bridge = entry.uncommittedBoundaryTokenIDs + bridge
        } else if bridge.first != entry.uncommittedBoundaryTokenIDs.first {
            PromptCacheDebug.log(
                "miss why=text_boundary bridge_first=\(bridge.first ?? -1) "
                + "boundary=\(entry.uncommittedBoundaryTokenIDs.first ?? -1)")
            return .miss
        }
        PromptCacheDebug.log(
            "hit why=text_continuation raw=\(entry.assistantTurn.rawStopReason) "
            + "cached=\(entry.kvPosition) bridge=\(bridge.count)")
        return .hit(
            effectivePromptIDs: entry.kvBackedTokenIDs + bridge,
            cachedPromptTokens: entry.kvPosition)
    }

    private func matchToolContinuation(
        entry: ServerPromptCacheEntry,
        request: ValidatedChatRequest,
        continuation: [GFTokenizer.Message],
        tokenizer: GFTokenizer
    ) -> ServerPromptCacheMatch {
        let calls = entry.assistantTurn.message.toolCalls
        let rawStop = entry.assistantTurn.rawStopReason
        guard rawStop == .toolCalls || rawStop == .endOfTurn || rawStop == .eos,
              continuation.count == calls.count,
              zip(continuation, calls).allSatisfy({ message, call in
                  message.role == .tool
                    && message.toolCallID == call.id
                    && (message.name == nil || message.name == call.name)
                    && message.content != nil
                    && message.toolCalls.isEmpty
              }) else {
            PromptCacheDebug.log(
                "miss why=tool_shape raw=\(entry.assistantTurn.rawStopReason) "
                + "calls=\(calls.count) continuation=\(continuation.count) "
                + "roles=\(continuation.map(\.role.rawValue)) "
                + "result_ids=\(continuation.map { $0.toolCallID ?? "nil" }) "
                + "expected_ids=\(calls.map(\.id))")
            return .miss
        }
        let bridge: [Int32]
        do {
            bridge = try tokenizer.encodeToolResultContinuation(
                cachedMessages: entry.inputMessages,
                assistant: entry.assistantTurn.message,
                incomingMessages: request.messages,
                tools: request.tools)
        } catch {
            PromptCacheDebug.log(
                "miss why=tool_bridge_error raw=\(entry.assistantTurn.rawStopReason) "
                + "calls=\(calls.count) error=\(error)")
            return .miss
        }
        let boundary = entry.uncommittedBoundaryTokenIDs.first
        switch rawStop {
        case .toolCalls:
            // The model stopped on <|tool_response|>. That token is the
            // uncommitted boundary and is discarded; the bridge starts with
            // whichever token the template emits after the call (Gemma:
            // tool-response, Qwen: <|im_end|>), so it need not equal the
            // boundary.
            guard boundary == tokenizer.toolResponseID else {
                PromptCacheDebug.log(
                    "miss why=tool_boundary boundary=\(boundary ?? -1) raw=\(rawStop)")
                return .miss
            }
        case .endOfTurn, .eos:
            // The model closed with a terminal token (observed on Qwen: EOT)
            // instead of <|tool_response|>. The boundary token is
            // uncommitted, so resume at kvPosition and prefill the bridge,
            // which starts with whatever the template emits after the call
            // (Qwen re-emits <|im_end|>; Gemma starts at <|tool_response|>).
            let expected = rawStop == .endOfTurn ? tokenizer.endOfTurnID : tokenizer.eosID
            guard boundary == expected else {
                PromptCacheDebug.log(
                    "miss why=tool_terminal_boundary raw=\(rawStop) "
                    + "boundary=\(boundary ?? -1) expected=\(expected)")
                return .miss
            }
        default:
            return .miss
        }
        PromptCacheDebug.log(
            "hit why=tool_continuation raw=\(rawStop) "
            + "cached=\(entry.kvPosition) bridge=\(bridge.count) "
            + "bridge_first=\(bridge.first ?? -1) boundary=\(boundary ?? -1) "
            + "calls=\(calls.count)")
        return .hit(
            effectivePromptIDs: entry.kvBackedTokenIDs + bridge,
            cachedPromptTokens: entry.kvPosition)
    }
}
