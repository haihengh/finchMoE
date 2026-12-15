import Testing
import Foundation
import Metal
@testable import FinchMoE

/// Install-gated: the full mid-reply path on the real Qwen 3.6 engine —
/// capture reply pages during decode, then resume from one without running
/// any prefill. With exact storage the resumed continuation must equal the
/// original token for token; that is the engine half of “regenerate from
/// here”. The int8 storage is the one the app will use by default, so it is
/// held to the same first token and measured for drift after that.
@Suite struct ReplyPointResumeInstallTests {
    static let installPath =
        "/Volumes/samsung 2t/code/finchmoe/models/Qwen3.6-35B-A3B-4bit.finch"

    static var installExists: Bool {
        FileManager.default.fileExists(atPath: installPath + "/manifest.json")
    }

    struct Outcome {
        let promptTokens: Int
        let position: Int
        let savedArgmax: Int
        let original: [Int32]
        let replayed: [Int32]
        let prefillSeconds: Double
    }

    private static func run(storage: RealForwardRunner.StateCheckpointStorage) async throws -> Outcome {
        let ctx = try MetalContext()
        let runtime = RuntimeConfiguration(forceLogitsHead: true)
        let model = try Model.load(
            directoryURL: URL(fileURLWithPath: installPath),
            device: ctx.device,
            expecting: .qwen3_6_35B_A3B,
            streamingMode: .pread(slotCount: runtime.expertCacheSlots))
        let runner = try RealForwardRunner(model: model, context: ctx,
                                           maxContext: 8_192,
                                           runtimeConfiguration: runtime)
        let tokenizer = try await GFTokenizer.load(from: URL(fileURLWithPath:
            installPath + "/tokenizer"))
        let scratch = try RawCompletionScratch(
            context: ctx, vocab: model.config.vocabSize,
            logitSoftcap: Float(model.config.finalLogitSoftcap))
        let prompt = tokenizer.encode("The capital of France is", addBOS: false)
        let config = GenerationConfig(maxNewTokens: 12, temperature: 0,
                                      topK: nil, topP: nil,
                                      repetitionPenalty: 1)

        var points: [(position: Int, checkpoint: RealForwardRunner.StateCheckpoint,
                       logits: Data)] = []
        let first = try await runRawCompletion(
            producer: runner, tokenizer: tokenizer, promptIds: prompt,
            config: config, context: ctx, scratch: scratch,
            replyPointInterval: 4, replyPointStorage: storage,
            onReplyPoint: { position, _, checkpoint, logits in
                points.append((position, checkpoint, logits))
            },
            onProgress: { _ in })

        #expect(points.count == 2, "twelve tokens at a four-token interval")
        let point = try #require(points.first)
        let prefix = Array(first.kvBackedTokenIDs.prefix(point.position))
        #expect(point.position > prompt.count,
                "the point must sit inside the reply")
        #expect(point.position == prefix.count)

        let resumed = try await runRawCompletion(
            producer: runner, tokenizer: tokenizer, promptIds: prefix,
            config: GenerationConfig(maxNewTokens: 12, temperature: 0,
                                     topK: nil, topP: nil,
                                     repetitionPenalty: 1),
            context: ctx, scratch: scratch,
            start: .reset,
            replyPoint: ReplyPointResume(checkpoint: point.checkpoint,
                                         logits: point.logits),
            onProgress: { _ in })

        let original = Array(first.kvBackedTokenIDs.dropFirst(prefix.count))
        let replayed = Array(resumed.kvBackedTokenIDs.dropFirst(prefix.count))
        let savedArgmax: Int = point.logits.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Float16.self)
            var best = 0
            var bestV = -Float.infinity
            for i in 0..<p.count where Float(p[i]) > bestV {
                bestV = Float(p[i])
                best = i
            }
            return best
        }
        #expect(resumed.cachedPromptTokens == prefix.count,
                "a reply-point resume reports the whole stream as cached")
        #expect(resumed.computedPrefillTokens == 0)
        return Outcome(promptTokens: prompt.count, position: point.position,
                       savedArgmax: savedArgmax, original: original,
                       replayed: replayed,
                       prefillSeconds: resumed.prefillSeconds)
    }

    @Test(.enabled(if: installExists), .timeLimit(.minutes(10)))
    func anExactReplyPointReplaysTheOriginalContinuation() async throws {
        let o = try await Self.run(storage: .exact)
        print("reply point (exact): prompt=\(o.promptTokens) position=\(o.position) "
              + "savedArgmax=\(o.savedArgmax) originalFirst=\(o.original.first ?? -1) "
              + "original=\(o.original) replayed=\(o.replayed) "
              + "prefill=\(o.prefillSeconds)s")
        #expect(o.original.first == Int32(o.savedArgmax),
                "the saved row must be the distribution the original sampled")
        // The original run's budget ends where it hit `maxNewTokens`, so its
        // stream stops before the resumed run's fresh budget does. As far as
        // the original went, the replay must be token-for-token identical.
        #expect(o.replayed.count >= o.original.count)
        #expect(Array(o.replayed.prefix(o.original.count)) == o.original,
                "a resumed continuation must replay the original tokens")
        #expect(o.prefillSeconds < 0.5,
                "a reply-point resume must not prefill")
    }

    @Test(.enabled(if: installExists), .timeLimit(.minutes(10)))
    func anInt8ReplyPointSamplesTheSavedRow() async throws {
        let o = try await Self.run(storage: .int8)
        let diverge = zip(o.replayed, o.original).enumerated()
            .first { $0.element.0 != $0.element.1 }?.offset
        print("reply point (int8): position=\(o.position) savedArgmax=\(o.savedArgmax) "
              + "originalFirst=\(o.original.first ?? -1) "
              + "original=\(o.original) replayed=\(o.replayed) "
              + "divergeAt=\(diverge.map(String.init) ?? "none") "
              + "prefill=\(o.prefillSeconds)s")
        // The logits row is stored exactly regardless of the state codec, so
        // the first token — the sample off that row — must match. Later
        // tokens carry the codec's state error and are allowed to drift.
        #expect(o.replayed.first == o.original.first,
                "the saved row must sample the original's first token")
        #expect(o.prefillSeconds < 0.5,
                "a reply-point resume must not prefill")
    }
}
