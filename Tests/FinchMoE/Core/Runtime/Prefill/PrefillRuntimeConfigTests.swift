import Testing
@testable import FinchMoE

@Suite struct PrefillRuntimeConfigTests {
    @Test(arguments: [32, 64, 128])
    func productionUsesCompleteChunkedPath(_ chunkTokens: Int) throws {
        let config = PrefillRuntimeConfig.production(chunkTokens: chunkTokens)
        #expect(config.mode == .chunked)
        #expect(config.chunkTokens == chunkTokens)
    }

    @Test func offDisablesChunkedPrefill() {
        let config = PrefillRuntimeConfig.off
        #expect(config.mode == .off)
        #expect(!config.enabled)
    }

    @Test func plannerUsesConfiguredChunkSize() {
        let spans = PrefillChunkPlanner.spans(
            tokenCount: 130,
            startPosition: 7,
            config: .production(chunkTokens: 64),
            tier: .internalWarm)
        #expect(spans.map(\.tokenCount) == [64, 64, 2])
        #expect(spans.map(\.startPosition) == [7, 71, 135])
    }

    @Test func plannerKeepsImageBlocksInsideOneSpan() throws {
        // The block starts inside the first nominal chunk, so the planner must
        // stop before it and start the next span at the block.
        let split = try PrefillChunkPlanner.spans(
            tokenCount: 600,
            startPosition: 0,
            chunkTokens: 256,
            protectedRanges: [100..<300])
        #expect(split.map(\.tokenOffset) == [0, 100, 356])
        #expect(split.map(\.tokenCount) == [100, 256, 244])
        for span in split {
            let lower = span.startPosition
            let upper = span.startPosition + span.tokenCount
            let overlaps = lower < 300 && upper > 100
            let containsBlock = lower <= 100 && upper >= 300
            #expect(!overlaps || containsBlock,
                    "span \(lower)..<\(upper) splits the image block")
        }

        // A block that fits inside the nominal chunk does not force a cut.
        let contained = try PrefillChunkPlanner.spans(
            tokenCount: 600,
            startPosition: 0,
            chunkTokens: 512,
            protectedRanges: [100..<380])
        #expect(contained.map(\.tokenOffset) == [0, 512])
        #expect(contained.map(\.tokenCount) == [512, 88])

        // The block starting at the span boundary extends the span's end by
        // its own length, still within the chunk budget.
        let atOffset = try PrefillChunkPlanner.spans(
            tokenCount: 800,
            startPosition: 0,
            chunkTokens: 512,
            protectedRanges: [400..<680])
        #expect(atOffset.map(\.tokenOffset) == [0, 400])
        #expect(atOffset.map(\.tokenCount) == [400, 400])
    }

    @Test func plannerRejectsAnImageBlockLongerThanTheChunk() {
        #expect(throws: PrefillError.self) {
            _ = try PrefillChunkPlanner.spans(
                tokenCount: 600,
                startPosition: 0,
                chunkTokens: 128,
                protectedRanges: [100..<380])
        }
    }

    @Test func diagnosticsPreserveUnknownValues() {
        let diagnostics = PrefillExecutionDiagnostics(
            config: .production(chunkTokens: 128),
            executedMode: .unsupported,
            kvStorageMode: nil,
            unsupportedReason: "unavailable")
        #expect(diagnostics.kvStorageMode == nil)
        #expect(diagnostics.chunkCompleteness == .unsupported)
        #expect(diagnostics.unsupportedReason == "unavailable")
    }
}
