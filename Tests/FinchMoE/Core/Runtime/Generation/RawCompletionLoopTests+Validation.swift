import Testing

@testable import FinchMoE

extension RawCompletionLoopTests {
    @Test func rawCompletionRejectsContextOverflowBeforeReset() async throws {
        let context = try MetalContext()
        let tokenizer = try await GFTokenizer.load()
        let tokenA = tokenizer.encode("a", addBOS: false).first!
        let promptIDs = tokenizer.encode("one two three", addBOS: true)
        let producer = CountingProducer(
            vocabSize: tokenizer.vocabSize,
            maxContext: promptIDs.count,
            step: automaton([tokenA], end: tokenizer.eosID))
        let scratch = try RawCompletionScratch(context: context, vocab: tokenizer.vocabSize)

        do {
            _ = try await runRawCompletion(
                producer: producer,
                tokenizer: tokenizer,
                promptIds: promptIDs,
                config: GenerationConfig(maxNewTokens: 1, temperature: 0),
                context: context,
                scratch: scratch,
                prefillConfig: .off) { _ in }
            Issue.record("expected context overflow")
        } catch let error as GeneratorError {
            guard case .contextOverflow(let prompt, let maxNew, let maxContext) = error else {
                Issue.record("unexpected GeneratorError \(error)")
                return
            }
            #expect(prompt == promptIDs.count)
            #expect(maxNew == 1)
            #expect(maxContext == promptIDs.count)
        }

        #expect(producer.resetCalls == 0)
        #expect(producer.produceCalls == 0)
    }

    /// Gemma's plain-position multimodal path carries an empty `positions`
    /// array (token `i` uses position `i`). The generic pre-prefill coverage
    /// check used to reject that shape with "positions cover 0 tokens" before
    /// the family-aware validator could accept it.
    @Test func rawCompletionAcceptsGemmaPlainPositions() async throws {
        let context = try MetalContext()
        let tokenizer = try await GFTokenizer.load()
        let tokenA = tokenizer.encode("a", addBOS: false).first!
        let promptIDs = tokenizer.encode("go", addBOS: true)
        let producer = ChunkedTestProducer(
            vocabSize: tokenizer.vocabSize,
            firstToken: tokenA)
        let scratch = try RawCompletionScratch(
            context: context, vocab: tokenizer.vocabSize)
        let hiddenRows = try #require(context.device.makeBuffer(
            length: MemoryLayout<Float16>.size * 2,
            options: .storageModeShared))
        let multimodal = MultimodalPrefillInput(
            positions: [],
            hiddenRows: hiddenRows,
            hiddenRowPositions: [],
            mropeSection: [],
            decodePositionOffset: 0,
            visionBlocks: [])

        let result = try await runRawCompletion(
            producer: producer,
            tokenizer: tokenizer,
            promptIds: promptIDs,
            config: GenerationConfig(maxNewTokens: 1, temperature: 0),
            context: context,
            scratch: scratch,
            prefillConfig: .production(chunkTokens: 32),
            multimodal: multimodal) { _ in }

        #expect(result.newTokens == 1)
        #expect(producer.chunkedCalls == 1)
        #expect(producer.lastMultimodal?.usesPlainPositions == true)
    }

    /// The allowance is only for the plain-position shape. An mRoPE timeline
    /// that names no tokens is still a mismatch and must be rejected before
    /// the producer resets.
    @Test func rawCompletionStillRejectsAMissingMRoPETimeline() async throws {
        let context = try MetalContext()
        let tokenizer = try await GFTokenizer.load()
        let tokenA = tokenizer.encode("a", addBOS: false).first!
        let promptIDs = tokenizer.encode("go", addBOS: true)
        let producer = ChunkedTestProducer(
            vocabSize: tokenizer.vocabSize,
            firstToken: tokenA)
        let scratch = try RawCompletionScratch(
            context: context, vocab: tokenizer.vocabSize)
        let hiddenRows = try #require(context.device.makeBuffer(
            length: MemoryLayout<Float16>.size * 2,
            options: .storageModeShared))
        let multimodal = MultimodalPrefillInput(
            positions: [],
            hiddenRows: hiddenRows,
            hiddenRowPositions: [],
            mropeSection: [11, 11, 10],
            decodePositionOffset: 0)

        do {
            _ = try await runRawCompletion(
                producer: producer,
                tokenizer: tokenizer,
                promptIds: promptIDs,
                config: GenerationConfig(maxNewTokens: 1, temperature: 0),
                context: context,
                scratch: scratch,
                prefillConfig: .production(chunkTokens: 32),
                multimodal: multimodal) { _ in }
            Issue.record("expected the missing mRoPE timeline to be rejected")
        } catch let error as PrefillError {
            guard case .multimodalUnsupported(let reason) = error else {
                Issue.record("unexpected PrefillError \(error)")
                return
            }
            #expect(reason.contains("positions cover 0"))
        }
        #expect(producer.resetCalls == 0)
        #expect(producer.chunkedCalls == 0)
    }

    @Test func rawCompletionRejectsZeroMaxNewBeforeReset() async throws {
        let context = try MetalContext()
        let tokenizer = try await GFTokenizer.load()
        let tokenA = tokenizer.encode("a", addBOS: false).first!
        let promptIDs = tokenizer.encode("one two three", addBOS: true)
        let producer = CountingProducer(
            vocabSize: tokenizer.vocabSize,
            step: automaton([tokenA], end: tokenizer.eosID))
        let scratch = try RawCompletionScratch(context: context, vocab: tokenizer.vocabSize)

        do {
            _ = try await runRawCompletion(
                producer: producer,
                tokenizer: tokenizer,
                promptIds: promptIDs,
                config: GenerationConfig(maxNewTokens: 0, temperature: 0),
                context: context,
                scratch: scratch,
                prefillConfig: .off) { _ in }
            Issue.record("expected invalid generation config")
        } catch let error as GeneratorError {
            guard case .invalidGenerationConfig(let reason) = error else {
                Issue.record("unexpected GeneratorError \(error)")
                return
            }
            #expect(reason.contains("maxNewTokens"))
        }

        #expect(producer.resetCalls == 0)
        #expect(producer.produceCalls == 0)
    }

    @Test func rawCompletionRejectsEmptyPromptBeforeReset() async throws {
        let context = try MetalContext()
        let tokenizer = try await GFTokenizer.load()
        let tokenA = tokenizer.encode("a", addBOS: false).first!
        let producer = CountingProducer(
            vocabSize: tokenizer.vocabSize,
            step: automaton([tokenA], end: tokenizer.eosID))
        let scratch = try RawCompletionScratch(context: context, vocab: tokenizer.vocabSize)

        do {
            _ = try await runRawCompletion(
                producer: producer,
                tokenizer: tokenizer,
                promptIds: [],
                config: GenerationConfig(maxNewTokens: 1, temperature: 0),
                context: context,
                scratch: scratch,
                prefillConfig: .off) { _ in }
            Issue.record("expected empty prompt rejection")
        } catch let error as GeneratorError {
            #expect(error == .emptyPrompt)
        }

        #expect(producer.resetCalls == 0)
        #expect(producer.produceCalls == 0)
    }
}
