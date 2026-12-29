import Foundation
import Testing
@testable import FinchMoE
@testable import FinchMoEServerCore

/// Install-gated: the real Qwen 3.6 tokenizer and templates must render a
/// system head that is a *token prefix* of the full prompt — the premise the
/// server's head-state ladder checks at runtime. A template change that
/// reorders or merges across the boundary would silently disable the head
/// point (or, if the runtime check were ever loosened, resume from state that
/// never existed); this test makes that loud without loading the model.
@Suite struct ServerHeadStateInstallTests {
    static let installPath =
        "/Volumes/samsung 2t/code/finchMoE/models/Qwen3.6-35B-A3B-4bit.finch"

    static var installExists: Bool {
        FileManager.default.fileExists(atPath:
            installPath + "/tokenizer/tokenizer.json")
    }

    private func makeTokenizer() async throws -> GFTokenizer {
        try await GFTokenizer.load(from: URL(fileURLWithPath:
            Self.installPath + "/tokenizer"))
    }

    private var system: GFTokenizer.Message {
        GFTokenizer.Message(role: .system,
                            content: String(repeating: "You are a careful assistant. ",
                                            count: 50))
    }

    private var user: GFTokenizer.Message {
        GFTokenizer.Message(role: .user, content: "Reply with one word.")
    }

    @Test(.enabled(if: installExists))
    func theSystemHeadIsATokenPrefixOfTheFullPrompt() async throws {
        let tokenizer = try await makeTokenizer()
        let fullIDs = tokenizer.encode(
            try tokenizer.applyChatTemplate([system, user]), addBOS: false)
        let headIDs = tokenizer.encode(
            try tokenizer.applyChatTemplateBody([system]), addBOS: false)

        #expect(headIDs.count >= 256,
                "the fixture system prompt must clear the head floor")
        #expect(fullIDs.starts(with: headIDs),
                "the hand-rolled template's head render is not a token prefix")
    }

    @Test(.enabled(if: installExists))
    func theToolTemplatedHeadIsATokenPrefixOfTheFullPrompt() async throws {
        let tokenizer = try await makeTokenizer()
        let tools = [GFTokenizer.FunctionDefinition(
            name: "read_file",
            description: "Read a file from the workspace.",
            parameters: .object([
                "type": .string("object"),
                "properties": .object([
                    "path": .object(["type": .string("string")]),
                ]),
                "required": .array([.string("path")]),
            ]))]
        let fullIDs = try tokenizer.encodeToolChat(messages: [system, user],
                                                   tools: tools)
        // The template refuses a head-only render, so the runtime renders the
        // head with an empty user and strips that ChatML block's tokens. The
        // test mirrors that path so a template change breaks here first.
        let emptyUser = GFTokenizer.Message(role: .user, content: "")
        let sentinelIDs = try tokenizer.encodeToolChat(
            messages: [system, emptyUser], tools: tools,
            addGenerationPrompt: false)
        let emptyBlock = tokenizer.encode("<|im_start|>user\n<|im_end|>\n",
                                          addBOS: false)
        #expect(!emptyBlock.isEmpty)
        #expect(sentinelIDs.count > emptyBlock.count)
        #expect(sentinelIDs.suffix(emptyBlock.count).elementsEqual(emptyBlock),
                "the empty user does not render as the expected ChatML block")
        let headIDs = Array(sentinelIDs.prefix(sentinelIDs.count - emptyBlock.count))

        #expect(headIDs.count >= 256,
                "the tool-templated head must clear the floor")
        #expect(fullIDs.starts(with: headIDs),
                "the jinja tool template's head render is not a token prefix")
    }
}
