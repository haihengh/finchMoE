import Testing
@testable import FinchMoE

/// The prompt planner's host model, ported from Strata's
/// `prefill_plan_test.cpp` (#2824) with Finch's measured tiers added. Pure
/// arithmetic — no GPU, no model.
@Suite struct PrefillPlanTests {
    // MARK: balanced_chunk — Strata's cases, verbatim

    @Test func balancedChunkMatchesStrataCases() {
        // request-sized chunks: a prompt that fits today's 8192 stays one
        // chunk; a longer one is cut into equal chunks of at most the plan's
        #expect(PrefillPlan.balancedChunk(tokens: 4101, cap: 8192, plan: 3840) == 4352)
        #expect(PrefillPlan.balancedChunk(tokens: 8192, cap: 8192, plan: 3840) == 8192)
        #expect(PrefillPlan.balancedChunk(tokens: 300, cap: 8192, plan: 3840) == 512)
        // 6 equal chunks (last 2,480), no stub
        #expect(PrefillPlan.balancedChunk(tokens: 20400, cap: 8192, plan: 3840) == 3584)
        // 8 chunks: 7 x 3840 + 2,007
        #expect(PrefillPlan.balancedChunk(tokens: 28887, cap: 8192, plan: 3840) == 3840)
        // 3 chunks of 2,816 instead of 3,840 + 3,840 + 520
        #expect(PrefillPlan.balancedChunk(tokens: 8200, cap: 8192, plan: 3840) == 2816)
        // no plan: today's cap
        #expect(PrefillPlan.balancedChunk(tokens: 20400, cap: 8192, plan: 0) == 8192)
    }

    @Test func balancedChunkPropertySweep() {
        for t in stride(from: 8193, to: 40000, by: 37) {
            let c = PrefillPlan.balancedChunk(tokens: t, cap: 8192, plan: 3840)
            let n = (t + c - 1) / c
            #expect(c % 256 == 0 && c <= 8192, "chunk \(c) for tokens \(t)")
            #expect((t - (n - 1) * c) * 5 >= c * 2 || n == 1,
                    "last chunk stub for tokens \(t) with chunk \(c)")
            #expect(c <= 3840)
            #expect(n <= (t + 3839) / 3840 + 1)
        }
    }

    @Test func balancedChunkEdgeCases() {
        #expect(PrefillPlan.balancedChunk(tokens: 0, cap: 8192, plan: 3840) == 0)
        #expect(PrefillPlan.balancedChunk(tokens: 100, cap: 0, plan: 3840) == 0)
        // Fits the cap: one chunk, rounded to 256.
        #expect(PrefillPlan.balancedChunk(tokens: 2940, cap: 4096, plan: 1024) == 3072)
        #expect(PrefillPlan.balancedChunk(tokens: 4096, cap: 4096, plan: 1024) == 4096)
        // Longer than the cap: equal chunks of at most the plan.
        #expect(PrefillPlan.balancedChunk(tokens: 32230, cap: 4096, plan: 1024) == 1024)
        // plan >= cap: today's fixed-cap behavior.
        #expect(PrefillPlan.balancedChunk(tokens: 8200, cap: 4096, plan: 4096) == 4096)
    }

    // MARK: predictedSeconds — the model reproduces the measured matrix

    @Test func modelTracksMeasuredCellsWithinTolerance() {
        // (tier, tokens, chunk, measured seconds, tolerance)
        let cells: [(PrefillPlanTier, Int, Int, Double, Double)] = [
            (.internalWarm, 2940, 1024, 24.1, 0.15),
            (.internalWarm, 8798, 4096, 65.5, 0.15),
            (.internalWarm, 32230, 2048, 269.5, 0.15),
            (.internalCold, 2940, 4096, 18.5, 0.15),
            (.internalCold, 32230, 1024, 206.1, 0.15),
            (.externalWarm, 2940, 1024, 36.2, 0.15),
            (.externalWarm, 8798, 2048, 96.8, 0.15),
            (.externalWarm, 32230, 4096, 308.1, 0.15),
            (.externalCold, 8798, 512, 120.2, 0.17),
            (.externalCold, 32230, 2048, 252.9, 0.15),
        ]
        for (tier, tokens, chunk, measured, tolerance) in cells {
            let predicted = PrefillPlan.predictedSeconds(tokens: tokens,
                                                         chunkTokens: chunk,
                                                         tier: tier)
            let ratio = predicted / measured
            #expect(abs(ratio - 1) <= tolerance,
                    "\(tier.name) tokens=\(tokens) chunk=\(chunk): predicted \(predicted) vs measured \(measured)")
        }
    }

    // MARK: choose — the ranking decision and its hysteresis

    @Test func choosePicksTheLargestChunkWhereMeasuredBestIsLargest() {
        // Every measured leg's fastest chunk is 4096 (the only flat tail is
        // 32K internal cold, and even there 4096 is marginally fastest), so
        // the planner must move to 4096 from today's 1024 baseline at the
        // long contexts where the saving clears the hysteresis.
        for tier in [PrefillPlanTier.internalWarm, .internalCold,
                     .externalWarm, .externalCold] {
            let pick = PrefillPlan.choose(tokens: 32230,
                                          candidates: [512, 1024, 2048, 4096],
                                          tier: tier,
                                          baseline: 1024)
            #expect(pick.chunkTokens == 4096, "\(tier.name): chose \(pick.chunkTokens)")
            #expect(pick.changed)
        }
    }

    @Test func chooseKeepsBaselineOnNearTies() {
        // A compute-heavy tier where every chunk predicts within 2 s of the
        // best: the pick is never taken, per the ≥5 % AND ≥2 s rule.
        let tier = PrefillPlanTier(name: "compute-heavy",
                                   readGbps: 100,
                                   pleMsPerToken: 0,
                                   computeTokensPerSecond: 100)
        let pick = PrefillPlan.choose(tokens: 3000,
                                      candidates: [512, 1024, 2048, 4096],
                                      tier: tier,
                                      baseline: 1024)
        #expect(pick.chunkTokens == 1024)
        #expect(!pick.changed)
    }

    @Test func chooseKeepsBaselineWhenThePickFallsUnderTheGainGate() {
        // 2.9K on the internal warm tier: the model's best is 4096, but it
        // predicts only ~1.3 s over the 2048 baseline — under the ≥2 s gate,
        // so the baseline survives despite not being the model's fastest.
        let pick = PrefillPlan.choose(tokens: 2940,
                                      candidates: [512, 1024, 2048, 4096],
                                      tier: .internalWarm,
                                      baseline: 2048)
        #expect(pick.chunkTokens == 2048, "kept baseline, not \(pick.chunkTokens)")
        #expect(!pick.changed)
    }

    // MARK: spans — the request shaping in the planner

    @Test func spansShapeBalancedChunksWhenEnabled() {
        // A prompt that fits one chunk of the cap reads in ONE rounded chunk —
        // which covers the whole prompt when the prompt is smaller than the
        // rounded chunk.
        let single = PrefillChunkPlanner.spans(tokenCount: 2940,
                                               startPosition: 0,
                                               chunkTokens: 1024,
                                               balanced: true)
        #expect(single.count == 1)
        #expect(single.first?.tokenCount == 2940)

        // Fixed chunking keeps today's three-chunk shape with a stub tail.
        let fixed = PrefillChunkPlanner.spans(tokenCount: 2940,
                                              startPosition: 0,
                                              chunkTokens: 1024)
        #expect(fixed.map(\.tokenCount) == [1024, 1024, 892])

        // A long request balances to equal chunks, no stub: 8200 tokens at
        // plan 2048 -> four 1792 + one 1032 (Strata's 2816-case shape).
        let long = PrefillChunkPlanner.spans(tokenCount: 8200,
                                             startPosition: 0,
                                             chunkTokens: 2048,
                                             balanced: true)
        #expect(long.count == 5)
        #expect(long.map(\.tokenCount) == [1792, 1792, 1792, 1792, 1032])
        #expect(long.last.map { $0.tokenCount * 5 >= 1792 * 2 } == true)

        // Balanced spans stay in position order and cover the whole prompt.
        var covered = 0
        var position = 0
        for span in long {
            #expect(span.startPosition == position)
            covered += span.tokenCount
            position += span.tokenCount
        }
        #expect(covered == 8200)
    }

    // MARK: auto — the per-request choice through the planner

    @Test func spansAutoChoosesTheChunkAgainstTheTier() {
        // 32K on the external warm tier: the model moves 1024 -> 4096, and
        // the planner path reaches the same pick through the config.
        let config = PrefillRuntimeConfig.auto(baselineChunkTokens: 1024)
        let spans = PrefillChunkPlanner.spans(tokenCount: 32230,
                                              startPosition: 0,
                                              config: config,
                                              tier: .externalWarm)
        #expect(spans.count == 8)
        #expect(spans.first?.tokenCount == 4096)
        #expect(spans.map(\.tokenCount).reduce(0, +) == 32230)

        // A small prompt on the fast tier: the model moves 1024 -> 4096
        // (it saves ~2.5 s), and a prompt that fits one rounded chunk of the
        // cap still reads in ONE span covering the whole prompt.
        let small = PrefillChunkPlanner.spans(tokenCount: 2940,
                                              startPosition: 0,
                                              config: config,
                                              tier: .internalWarm)
        #expect(small.count == 1)
        #expect(small.map(\.tokenCount).reduce(0, +) == 2940)
    }
}
