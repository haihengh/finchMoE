import Foundation

/// The prompt path's chunk choice, priced against the host as well as the
/// GPU — a port of Strata's `prefill_plan.hpp` (#2824) reshaped for Finch's
/// unified-memory engine.
///
/// Strata prices two host tiers (page cache and SSD) plus a GPU copy; Finch
/// reads every non-resident expert straight from one file tier, so the model
/// reduces to three additive terms:
///
///     wall = tokens / computeTokensPerSecond
///          + n · expertBytesPerChunk(chunk) / readGbps
///          + tokens · pleMsPerToken
///
/// with n = ceil(tokens / chunk). The constants are the Phase 0 matrix
/// measurements on Qwen4 4-bit (`benchmark-results/prefill-phase0/`):
/// `expertBytesPerChunk` is the measured per-chunk read volume (~12.4 GB
/// fixed + 0.71 KB per chunk token), `readGbps` the measured effective
/// bandwidth at the engine's ~6.5-way concurrency (internal ~9.4 GB/s warm
/// / ~10.3 cold under `FINCHMOE_IO_NOCACHE`, external ~2.85 GB/s),
/// `pleMsPerToken` the PLE host gather per token (~1.0 ms internal warm,
/// ~2.7 ms external warm, ~0.02 ms when the expert streamer bypasses the
/// page cache), and `computeTokensPerSecond` the GPU floor from the bucket
/// split (~169 tok/s).
///
/// The model's job is ordering the options, not absolute prediction (rms
/// ~13 s over cells spanning 18–580 s), and `choose` keeps today's chunk
/// unless the pick is clearly better — Strata's ≥5 % and ≥2 s hysteresis.
/// All of it is pure arithmetic: no GPU, no model, testable on the CPU.

/// One host configuration, measured rather than probed: the Phase 0 matrix
/// recorded all four named tiers, and the model only interpolates between
/// them. A future planner pass can sample the live I/O counters to pick the
/// tier at request time.
public struct PrefillPlanTier: Sendable, Equatable {
    public let name: String
    /// Effective expert-read bandwidth in GB/s at the engine's concurrency.
    public let readGbps: Double
    /// PLE host gather wall per prompt token, milliseconds.
    public let pleMsPerToken: Double
    /// Prompt compute without I/O, tokens per second (the GPU floor).
    public let computeTokensPerSecond: Double

    public init(name: String,
                readGbps: Double,
                pleMsPerToken: Double,
                computeTokensPerSecond: Double = 169) {
        self.name = name
        self.readGbps = readGbps
        self.pleMsPerToken = pleMsPerToken
        self.computeTokensPerSecond = computeTokensPerSecond
    }

    public static let internalWarm = PrefillPlanTier(
        name: "internal-warm", readGbps: 9.4, pleMsPerToken: 1.0)
    public static let internalCold = PrefillPlanTier(
        name: "internal-cold", readGbps: 10.3, pleMsPerToken: 0.02)
    public static let externalWarm = PrefillPlanTier(
        name: "external-warm", readGbps: 2.85, pleMsPerToken: 2.7)
    public static let externalCold = PrefillPlanTier(
        name: "external-cold", readGbps: 2.85, pleMsPerToken: 0.02)
}

/// The planner's verdict for one request.
public struct PrefillPlanChoice: Sendable, Equatable {
    public let chunkTokens: Int
    public let predictedSeconds: Double
    public let chunkCount: Int
    /// Whether the pick differs from the request's baseline chunk.
    public let changed: Bool
}

public enum PrefillPlan {
    /// Expert bytes one chunk reads, in megabytes: the Phase 0 linear fit
    /// over chunk sizes 512–4,096 (12,810 / 13,940 / 14,830 / 15,394 MB at
    /// 2.9K; the same shape holds at 8K/32K — the per-chunk volume is
    /// chunk-determined, not context-determined).
    public static func expertBytesPerChunkMB(chunkTokens: Int) -> Double {
        12_400.0 + 0.71 * Double(chunkTokens)
    }

    /// Predicted prefill wall for `tokens` tokens read in chunks of
    /// `chunkTokens` on `tier`.
    public static func predictedSeconds(tokens: Int,
                                        chunkTokens: Int,
                                        tier: PrefillPlanTier) -> Double {
        guard tokens > 0, chunkTokens > 0 else { return 0 }
        let chunks = (tokens + chunkTokens - 1) / chunkTokens
        let io = Double(chunks) * expertBytesPerChunkMB(chunkTokens: chunkTokens)
            / 1_024.0 / tier.readGbps
        let ple = Double(tokens) * tier.pleMsPerToken / 1_000.0
        let compute = Double(tokens) / tier.computeTokensPerSecond
        return compute + io + ple
    }

    /// The option with the least predicted time. The `baseline` (today's
    /// chunk) is kept unless the pick saves at least `minGain` of its time
    /// AND at least `minSaveSeconds` seconds — Strata's rule: near-ties keep
    /// the established behaviour.
    public static func choose(tokens: Int,
                              candidates: [Int],
                              tier: PrefillPlanTier,
                              baseline: Int,
                              minGain: Double = 0.05,
                              minSaveSeconds: Double = 2.0) -> PrefillPlanChoice {
        precondition(!candidates.isEmpty, "choose needs at least one candidate")
        func priced(_ chunk: Int) -> PrefillPlanChoice {
            PrefillPlanChoice(
                chunkTokens: chunk,
                predictedSeconds: predictedSeconds(tokens: tokens,
                                                   chunkTokens: chunk,
                                                   tier: tier),
                chunkCount: chunk > 0 ? (tokens + chunk - 1) / chunk : 1,
                changed: chunk != baseline)
        }
        let baselineCost = priced(baseline)
        var best = baselineCost
        for chunk in candidates where chunk != baseline {
            let cost = priced(chunk)
            if cost.predictedSeconds < best.predictedSeconds - 1e-9
                || (abs(cost.predictedSeconds - best.predictedSeconds) <= 1e-9
                    && cost.chunkTokens > best.chunkTokens) {
                best = cost
            }
        }
        guard best.chunkTokens != baseline else { return baselineCost }
        let saving = baselineCost.predictedSeconds - best.predictedSeconds
        if saving < minGain * baselineCost.predictedSeconds
            || saving < minSaveSeconds {
            return baselineCost
        }
        return best
    }

    /// The chunk a request of `tokens` reads in when the plan chose `plan`
    /// < `cap` (the buffers' chunk): a prompt that fits one chunk of `cap`
    /// keeps ONE chunk (rounded to 256) — one pass reads each expert once,
    /// so it cannot thrash the page cache and splitting it only adds a
    /// pass — and a longer one reads in n = ceil(tokens / plan) chunks of
    /// equal size (rounded up to 256, at most `cap`), so there is never a
    /// stub of a tail.
    ///
    /// Verbatim port of Strata's `balanced_chunk` (prefill_plan.hpp); the
    /// test cases are theirs, run unchanged.
    public static func balancedChunk(tokens: Int, cap: Int, plan: Int) -> Int {
        guard tokens > 0, cap > 0 else { return 0 }
        let one = (tokens + 255) / 256 * 256
        if plan <= 0 || plan >= cap || one <= cap {
            return min(one, cap)
        }
        // n chunks of the plan's size or a little less (never more: the loan
        // the plan priced stays the loan), the first size whose last chunk is
        // at least 40 % of a chunk; failing that, the one with the longest
        // last chunk.
        let n = (tokens + plan - 1) / plan
        var c = min((tokens + n - 1) / n + 255, plan + 255) / 256 * 256
        var best = c
        var bestTail = -1.0
        for _ in 0..<8 where c >= 256 {
            let nn = (tokens + c - 1) / c
            let tail = tokens - (nn - 1) * c
            if tail * 5 >= c * 2 { return c }
            let ratio = Double(tail) / Double(c)
            if ratio > bestTail {
                bestTail = ratio
                best = c
            }
            c -= 256
        }
        return best
    }
}
