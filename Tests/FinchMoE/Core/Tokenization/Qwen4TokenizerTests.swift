import Testing
import Foundation
@testable import FinchMoE

/// Qwen4-35B-A3B tokenizer behavior against the REAL install's tokenizer
/// sidecar. Skipped when the install is not present. The family must be
/// detected as the qwen4-specific one (`qwen4_moe` in the sidecar config),
/// whose chat template differs from the 3.6/3.8 form: the reasoning-effort
/// system turn opens the conversation and the thinking-disabled generation
/// cue is `<think></think>` with no trailing newline. Getting this wrong is
/// what made the model drift into literal `</think>` tags and loop.
@Suite("Qwen4 tokenizer")
struct Qwen4TokenizerTests {

    private static let installPath =
        "/Users/hai/qwen4-bench/Qwen4-35B-A3B-4bit-vision.finch"

    private static var installExists: Bool {
        FileManager.default.fileExists(atPath: installPath + "/manifest.json")
    }

    private func tokenizer() async throws -> GFTokenizer {
        try await GFTokenizer.load(forModelDirectory:
            URL(fileURLWithPath: Self.installPath))
    }

    @Test("Family is detected as qwen4 from the install", .enabled(if: installExists))
    func familyDetected() async throws {
        let tok = try await tokenizer()
        #expect(tok.family == .qwen4)
        #expect(tok.vocabSize == 248_320)
    }

    @Test("Stop set and special ids match the 3.8 vocabulary",
          .enabled(if: installExists))
    func stopSet() async throws {
        let tok = try await tokenizer()
        // Same vocabulary as Qwen3.8: <|im_end|> 248046 stops the turn,
        // <|endoftext|> 248044 is the model config's eos.
        #expect(tok.stopTokenIDs.contains(248_046))
        #expect(tok.stopTokenIDs.contains(248_044))
        #expect(tok.endOfTurnID == 248_046)
        #expect(tok.bosID == 248_044)
    }

    @Test("Template opens with the reasoning-effort system turn",
          .enabled(if: installExists))
    func templateEffortTurn() async throws {
        let tok = try await tokenizer()
        let rendered = try tok.applyChatTemplate([
            GFTokenizer.Message(role: .user, content: "Hi")
        ])
        // Qwen4's template replaces the conversation's opening with the
        // effort line; missing it is the observed degeneration trigger.
        #expect(rendered.hasPrefix(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"))
        #expect(rendered.contains("<|im_start|>user\nHi<|im_end|>\n"))
    }

    @Test("Thinking-disabled generation cue is a closed think block without a trailing newline",
          .enabled(if: installExists))
    func templateGenerationCue() async throws {
        let tok = try await tokenizer()
        let rendered = try tok.applyChatTemplate([
            GFTokenizer.Message(role: .user, content: "Hi")
        ])
        // `enable_thinking=false` renders `<|im_start|>assistant\n<think></think>`
        // and the answer begins immediately — no inner or trailing newlines,
        // unlike the 3.6 form `<think>\n\n</think>\n\n`.
        #expect(rendered.hasSuffix("<|im_start|>assistant\n<think></think>"))
        #expect(!rendered.hasSuffix("\n"))
        #expect(!rendered.contains("<think>\n\n</think>\n\n"))
    }

    @Test("History assistant turns are framed inside the closed think block",
          .enabled(if: installExists))
    func templateAssistantHistory() async throws {
        let tok = try await tokenizer()
        let rendered = try tok.applyChatTemplate([
            GFTokenizer.Message(role: .user, content: "Question"),
            GFTokenizer.Message(role: .assistant, content: "Answer"),
        ])
        #expect(rendered.contains(
            "<|im_start|>assistant\n<think></think>Answer<|im_end|>\n"))
    }

    @Test("Text continuation mirrors the generation cue", .enabled(if: installExists))
    func textContinuation() async throws {
        let tok = try await tokenizer()
        let ids = tok.encodeTextContinuation(userContent: "Follow up")
        let text = tok.decode(Array(ids.dropFirst()), skipSpecialTokens: false)
        // The continuation closes the turn, opens the user turn, and ends on
        // the same closed think block as the fresh template.
        #expect(text.contains("<|im_start|>user\nFollow up<|im_end|>"))
        #expect(text.hasSuffix("<|im_start|>assistant\n<think></think>"))
    }
}
