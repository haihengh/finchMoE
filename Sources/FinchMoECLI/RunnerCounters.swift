import Foundation
import FinchMoE

/// A whole-number snapshot of `RealForwardRunner`'s decode counters.
///
/// Deliberately a plain POD with a memberwise init: the app target's
/// `RunnerCounterSnapshot` (`FinchMoEApp/Core/Inference/RealInferenceClient.swift`)
/// is private to that module, so the half that is worth sharing is mirrored
/// here rather than imported. Keeping it free of `RealForwardRunner` also makes
/// the formatter testable without a Metal device, which is the whole reason
/// `RunnerCounters.line` takes this type and not the runner.
public struct RunnerCounterValues: Equatable, Sendable {
    public var forwards: UInt64
    public var cb1Nanos: UInt64
    public var cb1OtherNanos: UInt64
    public var cb1AttentionNanos: UInt64
    public var cb1GdnProjNanos: UInt64
    public var cb1GdnConvGateNanos: UInt64
    public var cb1GdnRecurrentNanos: UInt64
    public var cb1RouterNanos: UInt64
    public var cb1WaitNanos: UInt64
    public var cb2Nanos: UInt64
    public var ioNanos: UInt64
    public var ioPlanNanos: UInt64
    public var ioDispatchNanos: UInt64
    public var ioReadNanos: UInt64
    public var ioTailNanos: UInt64
    public var ioFanoutNanos: UInt64
    public var ioSpanNanos: UInt64
    public var ioDrainNanos: UInt64
    public var ioThreadNanos: UInt64
    public var ioPreadNanos: UInt64
    public var ioCopyNanos: UInt64
    /// Per-read latency, log2-bucketed by nanosecond. The only field here that
    /// is a distribution rather than a sum, and the only one that can say
    /// whether a mean is made of its reads or of a tail among them.
    public var ioLatencyHistogram: [UInt64]
    public var headNanos: UInt64
    public var expertHits: UInt64
    public var expertMisses: UInt64
    public var pleGatherNanos: UInt64
    public var plePartOpens: UInt64
    /// Bytes the PLE gather requested. Paired with `pleGathers` it gives the
    /// per-token figure directly, which is what prices the table's layout.
    public var pleRowBytes: UInt64
    public var pleGathers: UInt64
    public var indexerRankedLayers: UInt64
    public var commandBuffers: UInt64
    /// Prefill-side commits, counted separately for the reason the runner gives:
    /// both profiles commit through the same queue. Printed as `cbs` on a
    /// `scope=prefill` line, where the decode count is zero by construction.
    /// The GDN sub-stage split (`FQ_GDN_SPLIT=1`), prefill only. Zero everywhere
    /// else: the decode path does not split, and the split is off by default.
    public var gdnProjNanos: UInt64
    public var gdnConvNanos: UInt64
    public var gdnScanNanos: UInt64
    public var gdnOutProjNanos: UInt64
    public var prefillCommandBuffers: UInt64
    /// Prefill-side expert misses, counted separately for the same reason as
    /// `prefillCommandBuffers`: the chunked prefill loops stream tiles through
    /// their own `fetch` bindings and never call `encodeRoutedTail`, so
    /// `expertMisses` is structurally zero on the chunked path. Folded into
    /// `misses`/`io_mb` on a `scope=prefill` line rather than printed under a
    /// second name — see the fold in `line(_:)`, which is also where the
    /// asymmetry with `hits` is explained. Multiply by `expert_stride` on the
    /// same line for bytes, the same print-time multiplication the decode path
    /// does; `FQ_PREFILL_COUNTERS` prints the same total directly.
    public var prefillExpertMisses: UInt64
    /// The prefill's CPU cost, measured at the layer call site: wall over each
    /// whole layer, so it includes the layer's own `waitUntilCompleted`.
    /// Printed with prefill units and divided by `prefillCb1Layers`, never by
    /// `forwards` — which is zero on a prefill line, so `msPerStep` would
    /// silently divide by 1. Not the decode `cb1` fields, because the counter
    /// struct is read as a delta and a decode line taken after a prefill would
    /// otherwise report the prefill's encode time as decode work.
    public var prefillCb1Nanos: UInt64
    /// The blocked part of `prefillCb1Nanos`. `prefillCb1 - prefillCb1Wait` is
    /// what the CPU spent encoding, which is the quantity D4 is about; the
    /// `await` in the tile loop lands here too, as an executor hop.
    public var prefillCb1WaitNanos: UInt64
    public var prefillCb1Layers: UInt64
    public var prefillCb1FullAttnLayers: UInt64
    public var gpuCb1Nanos: UInt64
    public var gpuCb1FullAttnNanos: UInt64
    public var gpuCb1GdnNanos: UInt64
    public var gpuRoutedNanos: UInt64
    public var gpuSamples: UInt64
    /// Qwen4 prefill-stage buckets (`FQ_QWEN4_BUCKETS=1`): PLE key/value
    /// projections, PLE gate, PLE conv, the hyper-connection mix, the QSA
    /// indexer, the QSA sparse attention, and the regions between the named
    /// buckets (GDN body, attention projections/epilogue). Prefill-only GPU
    /// wall; zero unless the split flag is set, like the GDN sub-stage split.
    public var pleKeyValueGpuNanos: UInt64
    public var pleGateGpuNanos: UInt64
    public var pleConvGpuNanos: UInt64
    public var hcMixGpuNanos: UInt64
    public var qsaIndexerGpuNanos: UInt64
    public var qsaAttentionGpuNanos: UInt64
    public var qwen4OtherGpuNanos: UInt64

    public init(forwards: UInt64 = 0,
                cb1Nanos: UInt64 = 0,
                cb1OtherNanos: UInt64 = 0,
                cb1AttentionNanos: UInt64 = 0,
                cb1GdnProjNanos: UInt64 = 0,
                cb1GdnConvGateNanos: UInt64 = 0,
                cb1GdnRecurrentNanos: UInt64 = 0,
                cb1RouterNanos: UInt64 = 0,
                cb1WaitNanos: UInt64 = 0,
                cb2Nanos: UInt64 = 0,
                ioNanos: UInt64 = 0,
                ioPlanNanos: UInt64 = 0,
                ioDispatchNanos: UInt64 = 0,
                ioReadNanos: UInt64 = 0,
                ioTailNanos: UInt64 = 0,
                ioFanoutNanos: UInt64 = 0,
                ioSpanNanos: UInt64 = 0,
                ioDrainNanos: UInt64 = 0,
                ioThreadNanos: UInt64 = 0,
                ioPreadNanos: UInt64 = 0,
                ioCopyNanos: UInt64 = 0,
                ioLatencyHistogram: [UInt64] = [],
                headNanos: UInt64 = 0,
                expertHits: UInt64 = 0,
                expertMisses: UInt64 = 0,
                pleGatherNanos: UInt64 = 0,
                plePartOpens: UInt64 = 0,
                pleRowBytes: UInt64 = 0,
                pleGathers: UInt64 = 0,
                indexerRankedLayers: UInt64 = 0,
                commandBuffers: UInt64 = 0,
                prefillCommandBuffers: UInt64 = 0,
                prefillExpertMisses: UInt64 = 0,
                gdnProjNanos: UInt64 = 0,
                gdnConvNanos: UInt64 = 0,
                gdnScanNanos: UInt64 = 0,
                gdnOutProjNanos: UInt64 = 0,
                prefillCb1Nanos: UInt64 = 0,
                prefillCb1WaitNanos: UInt64 = 0,
                prefillCb1Layers: UInt64 = 0,
                prefillCb1FullAttnLayers: UInt64 = 0,
                gpuCb1Nanos: UInt64 = 0,
                gpuCb1FullAttnNanos: UInt64 = 0,
                gpuCb1GdnNanos: UInt64 = 0,
                gpuRoutedNanos: UInt64 = 0,
                gpuSamples: UInt64 = 0,
                pleKeyValueGpuNanos: UInt64 = 0,
                pleGateGpuNanos: UInt64 = 0,
                pleConvGpuNanos: UInt64 = 0,
                hcMixGpuNanos: UInt64 = 0,
                qsaIndexerGpuNanos: UInt64 = 0,
                qsaAttentionGpuNanos: UInt64 = 0,
                qwen4OtherGpuNanos: UInt64 = 0) {
        self.forwards = forwards
        self.cb1Nanos = cb1Nanos
        self.cb1OtherNanos = cb1OtherNanos
        self.cb1AttentionNanos = cb1AttentionNanos
        self.cb1GdnProjNanos = cb1GdnProjNanos
        self.cb1GdnConvGateNanos = cb1GdnConvGateNanos
        self.cb1GdnRecurrentNanos = cb1GdnRecurrentNanos
        self.cb1RouterNanos = cb1RouterNanos
        self.cb1WaitNanos = cb1WaitNanos
        self.cb2Nanos = cb2Nanos
        self.ioNanos = ioNanos
        self.ioPlanNanos = ioPlanNanos
        self.ioDispatchNanos = ioDispatchNanos
        self.ioReadNanos = ioReadNanos
        self.ioTailNanos = ioTailNanos
        self.ioFanoutNanos = ioFanoutNanos
        self.ioSpanNanos = ioSpanNanos
        self.ioDrainNanos = ioDrainNanos
        self.ioThreadNanos = ioThreadNanos
        self.ioPreadNanos = ioPreadNanos
        self.ioCopyNanos = ioCopyNanos
        self.ioLatencyHistogram = ioLatencyHistogram
        self.headNanos = headNanos
        self.expertHits = expertHits
        self.expertMisses = expertMisses
        self.pleGatherNanos = pleGatherNanos
        self.plePartOpens = plePartOpens
        self.pleRowBytes = pleRowBytes
        self.pleGathers = pleGathers
        self.indexerRankedLayers = indexerRankedLayers
        self.commandBuffers = commandBuffers
        self.prefillCommandBuffers = prefillCommandBuffers
        self.prefillExpertMisses = prefillExpertMisses
        self.gdnProjNanos = gdnProjNanos
        self.gdnConvNanos = gdnConvNanos
        self.gdnScanNanos = gdnScanNanos
        self.gdnOutProjNanos = gdnOutProjNanos
        self.prefillCb1Nanos = prefillCb1Nanos
        self.prefillCb1WaitNanos = prefillCb1WaitNanos
        self.prefillCb1Layers = prefillCb1Layers
        self.prefillCb1FullAttnLayers = prefillCb1FullAttnLayers
        self.gpuCb1Nanos = gpuCb1Nanos
        self.gpuCb1FullAttnNanos = gpuCb1FullAttnNanos
        self.gpuCb1GdnNanos = gpuCb1GdnNanos
        self.gpuRoutedNanos = gpuRoutedNanos
        self.gpuSamples = gpuSamples
        self.pleKeyValueGpuNanos = pleKeyValueGpuNanos
        self.pleGateGpuNanos = pleGateGpuNanos
        self.pleConvGpuNanos = pleConvGpuNanos
        self.hcMixGpuNanos = hcMixGpuNanos
        self.qsaIndexerGpuNanos = qsaIndexerGpuNanos
        self.qsaAttentionGpuNanos = qsaAttentionGpuNanos
        self.qwen4OtherGpuNanos = qwen4OtherGpuNanos
    }

    public static let zero = RunnerCounterValues()

    /// Component-wise difference, saturating at zero.
    ///
    /// Saturating rather than `&-`: a counter that went backwards means the
    /// snapshot is not a prefix of the later one, and a wrapped `UInt64` would
    /// print as ~1.8e19 — a number that reads like a units bug rather than like
    /// the mistake it is. Zero is at least visibly wrong for a timing field.
    public func delta(from base: RunnerCounterValues) -> RunnerCounterValues {
        func d(_ now: UInt64, _ was: UInt64) -> UInt64 { now > was ? now - was : 0 }
        // Bucket-wise for the histogram: the same saturating rule, applied per
        // bucket rather than to the array as a whole. A length mismatch means
        // the two snapshots were taken by different builds, and returning the
        // later one whole is the least misleading thing to do with it.
        func dh(_ now: [UInt64], _ was: [UInt64]) -> [UInt64] {
            guard now.count == was.count else { return now }
            return zip(now, was).map { d($0, $1) }
        }
        return RunnerCounterValues(
            forwards: d(forwards, base.forwards),
            cb1Nanos: d(cb1Nanos, base.cb1Nanos),
            cb1OtherNanos: d(cb1OtherNanos, base.cb1OtherNanos),
            cb1AttentionNanos: d(cb1AttentionNanos, base.cb1AttentionNanos),
            cb1GdnProjNanos: d(cb1GdnProjNanos, base.cb1GdnProjNanos),
            cb1GdnConvGateNanos: d(cb1GdnConvGateNanos, base.cb1GdnConvGateNanos),
            cb1GdnRecurrentNanos: d(cb1GdnRecurrentNanos, base.cb1GdnRecurrentNanos),
            cb1RouterNanos: d(cb1RouterNanos, base.cb1RouterNanos),
            cb1WaitNanos: d(cb1WaitNanos, base.cb1WaitNanos),
            cb2Nanos: d(cb2Nanos, base.cb2Nanos),
            ioNanos: d(ioNanos, base.ioNanos),
            ioPlanNanos: d(ioPlanNanos, base.ioPlanNanos),
            ioDispatchNanos: d(ioDispatchNanos, base.ioDispatchNanos),
            ioReadNanos: d(ioReadNanos, base.ioReadNanos),
            ioTailNanos: d(ioTailNanos, base.ioTailNanos),
            ioFanoutNanos: d(ioFanoutNanos, base.ioFanoutNanos),
            ioSpanNanos: d(ioSpanNanos, base.ioSpanNanos),
            ioDrainNanos: d(ioDrainNanos, base.ioDrainNanos),
            ioThreadNanos: d(ioThreadNanos, base.ioThreadNanos),
            ioPreadNanos: d(ioPreadNanos, base.ioPreadNanos),
            ioCopyNanos: d(ioCopyNanos, base.ioCopyNanos),
            ioLatencyHistogram: dh(ioLatencyHistogram, base.ioLatencyHistogram),
            headNanos: d(headNanos, base.headNanos),
            expertHits: d(expertHits, base.expertHits),
            expertMisses: d(expertMisses, base.expertMisses),
            pleGatherNanos: d(pleGatherNanos, base.pleGatherNanos),
            plePartOpens: d(plePartOpens, base.plePartOpens),
            pleRowBytes: d(pleRowBytes, base.pleRowBytes),
            pleGathers: d(pleGathers, base.pleGathers),
            indexerRankedLayers: d(indexerRankedLayers, base.indexerRankedLayers),
            commandBuffers: d(commandBuffers, base.commandBuffers),
            prefillCommandBuffers: d(prefillCommandBuffers, base.prefillCommandBuffers),
            prefillExpertMisses: d(prefillExpertMisses, base.prefillExpertMisses),
            gdnProjNanos: d(gdnProjNanos, base.gdnProjNanos),
            gdnConvNanos: d(gdnConvNanos, base.gdnConvNanos),
            gdnScanNanos: d(gdnScanNanos, base.gdnScanNanos),
            gdnOutProjNanos: d(gdnOutProjNanos, base.gdnOutProjNanos),
            prefillCb1Nanos: d(prefillCb1Nanos, base.prefillCb1Nanos),
            prefillCb1WaitNanos: d(prefillCb1WaitNanos, base.prefillCb1WaitNanos),
            prefillCb1Layers: d(prefillCb1Layers, base.prefillCb1Layers),
            prefillCb1FullAttnLayers: d(prefillCb1FullAttnLayers,
                                        base.prefillCb1FullAttnLayers),
            gpuCb1Nanos: d(gpuCb1Nanos, base.gpuCb1Nanos),
            gpuCb1FullAttnNanos: d(gpuCb1FullAttnNanos, base.gpuCb1FullAttnNanos),
            gpuCb1GdnNanos: d(gpuCb1GdnNanos, base.gpuCb1GdnNanos),
            gpuRoutedNanos: d(gpuRoutedNanos, base.gpuRoutedNanos),
            gpuSamples: d(gpuSamples, base.gpuSamples),
            pleKeyValueGpuNanos: d(pleKeyValueGpuNanos, base.pleKeyValueGpuNanos),
            pleGateGpuNanos: d(pleGateGpuNanos, base.pleGateGpuNanos),
            pleConvGpuNanos: d(pleConvGpuNanos, base.pleConvGpuNanos),
            hcMixGpuNanos: d(hcMixGpuNanos, base.hcMixGpuNanos),
            qsaIndexerGpuNanos: d(qsaIndexerGpuNanos, base.qsaIndexerGpuNanos),
            qsaAttentionGpuNanos: d(qsaAttentionGpuNanos, base.qsaAttentionGpuNanos),
            qwen4OtherGpuNanos: d(qwen4OtherGpuNanos, base.qwen4OtherGpuNanos))
    }
}

extension RunnerCounterValues {
    /// The only Metal-touching part of this file: everything else works on the
    /// POD above, so the formatter can be tested without a device.
    public init(_ runner: RealForwardRunner) {
        self.init(forwards: runner.totalForwards,
                  cb1Nanos: runner.totalCb1Nanos,
                  cb1OtherNanos: runner.totalCb1OtherNanos,
                  cb1AttentionNanos: runner.totalCb1AttentionNanos,
                  cb1GdnProjNanos: runner.totalCb1GdnProjNanos,
                  cb1GdnConvGateNanos: runner.totalCb1GdnConvGateNanos,
                  cb1GdnRecurrentNanos: runner.totalCb1GdnRecurrentNanos,
                  cb1RouterNanos: runner.totalCb1RouterNanos,
                  cb1WaitNanos: runner.totalCb1WaitNanos,
                  cb2Nanos: runner.totalCb2Nanos,
                  ioNanos: runner.totalIoNanos,
                  ioPlanNanos: runner.totalIoPlanNanos,
                  ioDispatchNanos: runner.totalIoDispatchNanos,
                  ioReadNanos: runner.totalIoReadNanos,
                  ioTailNanos: runner.totalIoTailNanos,
                  ioFanoutNanos: runner.totalIoFanoutNanos,
                  ioSpanNanos: runner.totalIoSpanNanos,
                  ioDrainNanos: runner.totalIoDrainNanos,
                  ioThreadNanos: runner.totalIoThreadNanos,
                  ioPreadNanos: runner.totalIoPreadNanos,
                  ioCopyNanos: runner.totalIoCopyNanos,
                  ioLatencyHistogram: runner.totalIoLatencyHistogram,
                  // Summed, as the app does: which of the two carries the head
                  // depends on whether the run took the fused-greedy path, and
                  // a reader wants the cost, not the path.
                  headNanos: runner.totalHeadNanos &+ runner.totalHeadFusedNanos,
                  expertHits: runner.totalExpertHits,
                  expertMisses: runner.totalExpertMisses,
                  pleGatherNanos: runner.totalPleGatherNanos,
                  plePartOpens: runner.totalPlePartOpens,
                  pleRowBytes: runner.totalPleRowBytes,
                  pleGathers: runner.totalPleGathers,
                  indexerRankedLayers: runner.totalIndexerRankedLayers,
                  commandBuffers: runner.totalDecodeCommandBuffers,
                  prefillCommandBuffers: runner.totalPrefillCommandBuffers,
                  prefillExpertMisses: runner.totalPrefillExpertMisses,
                  gdnProjNanos: runner.totalGpuGdnProjNanos,
                  gdnConvNanos: runner.totalGpuGdnConvNanos,
                  gdnScanNanos: runner.totalGpuGdnScanNanos,
                  gdnOutProjNanos: runner.totalGpuGdnOutProjNanos,
                  prefillCb1Nanos: runner.totalPrefillCb1Nanos,
                  prefillCb1WaitNanos: runner.totalPrefillCb1WaitNanos,
                  prefillCb1Layers: runner.totalPrefillCb1Layers,
                  prefillCb1FullAttnLayers: runner.totalPrefillCb1FullAttnLayers,
                  gpuCb1Nanos: runner.totalGpuCb1Nanos,
                  gpuCb1FullAttnNanos: runner.totalGpuCb1FullAttnNanos,
                  gpuCb1GdnNanos: runner.totalGpuCb1GdnNanos,
                  gpuRoutedNanos: runner.totalGpuRoutedNanos,
                  gpuSamples: runner.totalGpuSamples,
                  pleKeyValueGpuNanos: runner.totalGpuPleKeyValueNanos,
                  pleGateGpuNanos: runner.totalGpuPleGateNanos,
                  pleConvGpuNanos: runner.totalGpuPleConvNanos,
                  hcMixGpuNanos: runner.totalGpuHcMixNanos,
                  qsaIndexerGpuNanos: runner.totalGpuQsaIndexerNanos,
                  qsaAttentionGpuNanos: runner.totalGpuQsaAttentionNanos,
                  qwen4OtherGpuNanos: runner.totalGpuQwen4OtherNanos)
    }
}

/// Renders `RunnerCounterValues` as the one-line `--counters` readout.
public enum RunnerCounters {
    /// Nanoseconds per millisecond, as a `Double` divisor.
    private static let nanosPerMilli = 1_000_000.0

    /// What is left of the `io` window once its three measured parts are
    /// subtracted. Saturating for the same reason `delta` is: a negative here
    /// means the parts were snapshotted across a fetch that completed between
    /// the two reads, not that the window is shorter than its own contents, and
    /// a wrapped `UInt64` would print as ~1.8e19.
    private static func ioHandoff(_ values: RunnerCounterValues) -> UInt64 {
        let accounted = values.ioDispatchNanos &+ values.ioReadNanos
            &+ values.ioTailNanos
        return values.ioNanos > accounted ? values.ioNanos - accounted : 0
    }

    /// `io_thread / io_span`: how many reads were in flight at once, on average.
    ///
    /// A ratio and not a duration, which is why it carries no `_wall` suffix —
    /// it is not another part of the window. It is also the one quantity in the
    /// read split that no wall clock can show on its own: a batch that ran
    /// six-up and a batch that ran one at a time for six times as long have the
    /// same span, and only the summed thread time tells them apart.
    ///
    /// Under `FINCHMOE_IO_READ_WAVE` this is an average over the whole window
    /// and not the peak, because the span includes the barriers between waves
    /// with nothing in flight. So a width of 3 prints below 3, by an amount
    /// that is itself the cost of having waved the batch at all.
    private static func ioConcurrency(_ values: RunnerCounterValues) -> String {
        guard values.ioSpanNanos > 0 else { return "n/a" }
        return String(format: "%.2f",
                      Double(values.ioThreadNanos) / Double(values.ioSpanNanos))
    }

    /// p50/p90/p99 of the per-read latency, in milliseconds, off the log2
    /// histogram — the shape behind `io_thread_wall / misses`.
    ///
    /// Every other read number in this line is a sum, and a sum cannot say
    /// whether 4.65 ms per read is every read or a few of them. The count is
    /// printed with the percentiles because it is a *different* denominator
    /// from `misses` when a wave is set: it counts iterations that took a mark,
    /// which is what the percentiles are actually over.
    ///
    /// Each bucket spans a factor of two, so the reported value is the bucket's
    /// **lower edge** — the only part of the bucket that is a measurement
    /// rather than an interpolation. Read it as "the median read is at least
    /// this slow", never as an estimate of the median. A uniform shift moves
    /// these numbers; a tail moves only p90/p99.
    ///
    /// `fast=` is the share of reads below 0.262 ms, and it is a *population*
    /// check rather than a latency one. Nothing this volume serves cold can
    /// land there: a cold 1.69 MiB expert read is ~0.48 ms at its 3.5 GB/s
    /// single-queue rate, and a cold 2.64 MiB one is ~0.75 ms. So `fast`
    /// counts reads that something other than the drive answered.
    ///
    /// That something is **not** the evictable page cache, which is what the
    /// threshold was first taken to mean. 17 GiB of unrelated streaming
    /// through the cache -- more than RAM -- leaves 3.6 at 38.7% and 3.8 at
    /// 11.4%, stable to 0.3 points across four rounds, and it only removes the
    /// *wholly* cached round (98.9% -> 38.7%). The mechanism is unidentified;
    /// what matters here is that the share is a cache benefit that differs by
    /// install, by working-set-to-RAM ratio, and by process -- the engine sees
    /// 17.0% and 2.2% where a bare replay of the same trace sees 38.7% and
    /// 11.4% -- so two rates are not comparable until this is out of the way.
    ///
    /// Percentiles alone cannot substitute for it: a run that is half cached
    /// puts p50 exactly on the boundary bucket, which is a shape a fully
    /// drive-served run also produces. See IO-20.
    private static func ioReadLatency(_ values: RunnerCounterValues) -> String {
        let histogram = values.ioLatencyHistogram
        let count = histogram.reduce(0, &+)
        guard count > 0 else { return "none" }
        func edge(_ quantile: Double) -> Double {
            let target = UInt64((Double(count) * quantile).rounded(.up))
            var seen: UInt64 = 0
            for (bucket, n) in histogram.enumerated() {
                seen &+= n
                if seen >= target {
                    return Double(UInt64(1) << UInt64(bucket)) / 1_000_000.0
                }
            }
            return 0
        }
        // 2^18 ns = 0.262 ms, the first bucket a cold read of an expert this
        // install's size can reach. Buckets are lower edges, so <= 17 is
        // "strictly under".
        let fast = histogram.prefix(18).reduce(0, &+)
        let share = 100.0 * Double(fast) / Double(count)
        return String(format: "p50=%.2f p90=%.2f p99=%.2f fast=%.1f%% n=%llu",
                      edge(0.50), edge(0.90), edge(0.99), share, count)
    }

    /// Whether `io_fanout + io_span + io_drain` is exactly `io_read`.
    ///
    /// It always should be: the streamer computes the three from one timestamp
    /// pair per miss, so they telescope into the batch window by construction.
    /// That is exactly why anything other than `exact` is worth printing — it
    /// means the snapshot was taken across a fetch in flight, and the four
    /// numbers beside it do not all belong to the same call.
    private static func ioReadIdentity(_ values: RunnerCounterValues) -> String {
        let tiled = values.ioFanoutNanos &+ values.ioSpanNanos &+ values.ioDrainNanos
        if tiled == values.ioReadNanos {
            return tiled == 0 ? "none" : "exact"
        }
        return "OFF(\(Int64(bitPattern: tiled) - Int64(bitPattern: values.ioReadNanos))ns)"
    }

    /// Fields that are per-step are suffixed `/step`; counts are not. Every
    /// duration key carries its clock kind, because these numbers are not one
    /// timescale:
    ///
    /// - `_cpu` — an encode-and-commit clock. It measures *encoding the
    ///   dispatch*, not running the kernel, and it excludes the pipeline wait
    ///   that `cb1` itself excludes. Printing these beside a wall clock without
    ///   the suffix is exactly the confusion `docs/SYSTEM_DESIGN.md` warns
    ///   about.
    /// - `_wall` — a wall clock. `io` is awaited read time and `head` wraps a
    ///   synchronous submit-and-wait, so both include the time they waited.
    ///
    /// `scope` says what the numbers cover. `decode` means the caller took a
    /// snapshot at the prefill/decode boundary and passed the difference, which
    /// is the only way the counts come out decode-only: an `.off` prefill runs
    /// the decode path once per prompt token.
    ///
    /// `identity` is the reconciliation check described in
    /// `docs/SYSTEM_DESIGN.md`. It compares `cb1` against the sum of its
    /// sub-buckets, which the cursor tiling makes exact — so anything other
    /// than `exact` means a span is double-counted and the split must not be
    /// quoted.
    /// `slots` is printed because it is the swept variable in the item 2.1
    /// study: a line without it is only identifiable by which file captured it.
    public static func line(_ values: RunnerCounterValues,
                            expertStride: UInt64?,
                            slots: Int? = nil,
                            scope: String = "decode") -> String {
        let steps = max(values.forwards, 1)
        let n = Double(steps)

        // A `scope=prefill` line is taken at the prefill/decode boundary, where
        // `forwards` is still zero, so the divisor above is 1 and every number
        // on it is already a total. Label it that way: a `/step` suffix on a
        // prefill total invites dividing it by a decode step count that was
        // never involved.
        let unit = scope == "prefill" ? "" : "/step"
        // `cbs` is the commit count for whichever profile the line describes;
        // the decode counter is zero on a prefill-scoped line, so printing it
        // there would report a coverage of zero for a run that committed
        // thousands of buffers.
        let commits = scope == "prefill" ? values.prefillCommandBuffers
                                         : values.commandBuffers
        // The same reasoning applies to the expert counters, and here the wrong
        // choice is worse than a zero coverage figure: the chunked prefill
        // streams tiles through their own `fetch` bindings and never calls
        // `encodeRoutedTail`, so `expertMisses` is structurally zero on a
        // prefill line, and `io_mb` beside it reads as a measured "the prefill
        // read no expert bytes" on the run that reads the most. `hits` has no
        // prefill counterpart — prefill planning counts misses only — so it
        // stays the decode count.
        let misses = scope == "prefill" ? values.prefillExpertMisses
                                        : values.expertMisses

        func msPerStep(_ nanos: UInt64) -> String {
            String(format: "%.2f", Double(nanos) / nanosPerMilli / n)
        }

        // The prefill CPU buckets need their own divisor, and it is not
        // `forwards`: that is zero on a prefill line, so `msPerStep` would
        // divide by 1 and print a whole-chunk total beside a `/step` label that
        // invites dividing it again. Layer count is the divisor that means
        // something — 48 on 3.8, 40 on 3.6 — and `for per layer` is the unit the
        // question is asked in, since these are per-layer encode loops.
        let prefillLayers = max(values.prefillCb1Layers, 1)
        func msPerPrefillLayer(_ nanos: UInt64) -> String {
            String(format: "%.2f", Double(nanos) / nanosPerMilli / Double(prefillLayers))
        }
        // The two prefill totals come from different clock readings — `cb1` at
        // the layer call site, `wait` at the wait sites inside the body — so
        // they are not tiled the way the decode buckets are, and the split has
        // to be checked rather than assumed. `wait` above `cb1` can only mean a
        // wait was counted that the layer total did not cover, which is the one
        // way this instrumentation could lie.
        let prefillSplit: String
        if values.prefillCb1Layers == 0 {
            prefillSplit = "none"
        } else if values.prefillCb1WaitNanos > values.prefillCb1Nanos {
            prefillSplit = "OFF(wait>cb1)"
        } else {
            prefillSplit = "ok"
        }
        // Signed so an off split prints a negative number instead of wrapping to
        // ~5.8e8 seconds and looking like a real measurement.
        let prefillEncodeNanos = Int64(bitPattern: values.prefillCb1Nanos)
            &- Int64(bitPattern: values.prefillCb1WaitNanos)
        func msPerPrefillLayerSigned(_ nanos: Int64) -> String {
            String(format: "%.2f", Double(nanos) / nanosPerMilli / Double(prefillLayers))
        }
        func secondsSigned(_ nanos: Int64) -> String {
            String(format: "%.2f", Double(nanos) / 1e9)
        }

        // The sub-buckets must tile `cb1` exactly: the cursor skips the wait
        // rather than attributing it, and `cb1` is computed from the same
        // clock reading the final lapse leaves behind.
        //
        // The discriminator is `tiled == 0`, not `cb1 == 0`. Only the Qwen
        // bodies are instrumented, so a Gemma run reports zero for every
        // bucket against a real `cb1` — and there "the sum matches" would be
        // vacuous. `other` is accumulated unconditionally in the instrumented
        // bodies precisely so that a zero sum can only mean "not instrumented",
        // never "every span happened to be empty".
        let tiled = values.cb1OtherNanos &+ values.cb1AttentionNanos
            &+ values.cb1GdnProjNanos &+ values.cb1GdnConvGateNanos
            &+ values.cb1GdnRecurrentNanos &+ values.cb1RouterNanos
        let identity: String
        if tiled == 0 {
            identity = "none"
        } else if tiled == values.cb1Nanos {
            identity = "exact"
        } else {
            identity = "OFF(\(Int64(bitPattern: tiled) - Int64(bitPattern: values.cb1Nanos))ns)"
        }

        var fields: [String] = [
            "scope=\(scope)",
            "forwards=\(values.forwards)",
        ]
        if let slots { fields.append("slots=\(slots)") }
        fields.append(contentsOf: [
            "cb1_cpu_ms\(unit)=\(msPerStep(values.cb1Nanos))",
            "other_cpu_ms\(unit)=\(msPerStep(values.cb1OtherNanos))",
            "attention_cpu_ms\(unit)=\(msPerStep(values.cb1AttentionNanos))",
            "gdn_proj_cpu_ms\(unit)=\(msPerStep(values.cb1GdnProjNanos))",
            "gdn_conv_gate_cpu_ms\(unit)=\(msPerStep(values.cb1GdnConvGateNanos))",
            "gdn_recurrent_cpu_ms\(unit)=\(msPerStep(values.cb1GdnRecurrentNanos))",
            "router_cpu_ms\(unit)=\(msPerStep(values.cb1RouterNanos))",
            "wait_cpu_ms\(unit)=\(msPerStep(values.cb1WaitNanos))",
            "identity=\(identity)",
            "cb2_cpu_ms\(unit)=\(msPerStep(values.cb2Nanos))",
            "io_wall_ms\(unit)=\(msPerStep(values.ioNanos))",
            // The `io` window split, and the one place the suffix rule earns
            // its keep: `plan` is CPU work that happens *outside* the window
            // (between the router readback and the fetch) and is printed beside
            // it rather than inside it. The three `_wall` terms below do not
            // tile `io` — `handoff` is the remainder, and it is the
            // continuation hops, the `streamersQueue.sync` and the
            // `ensureLayerOpened` check. That remainder is per-layer fixed cost
            // on a path that runs once per layer per token, which is the
            // quantity this split exists to expose.
            "io_plan_cpu_ms\(unit)=\(msPerStep(values.ioPlanNanos))",
            "io_dispatch_wall_ms\(unit)=\(msPerStep(values.ioDispatchNanos))",
            "io_read_wall_ms\(unit)=\(msPerStep(values.ioReadNanos))",
            // The read window split. `fanout + span + drain` is `io_read_wall`
            // exactly, and `read_identity` is the check that says so; `io_conc`
            // is the achieved parallelism, summed thread time over the span.
            // The four together replace a single number that could not
            // distinguish a slow drive from a fan-out that never widened.
            "io_fanout_wall_ms\(unit)=\(msPerStep(values.ioFanoutNanos))",
            "io_span_wall_ms\(unit)=\(msPerStep(values.ioSpanNanos))",
            "io_drain_wall_ms\(unit)=\(msPerStep(values.ioDrainNanos))",
            "io_thread_wall_ms\(unit)=\(msPerStep(values.ioThreadNanos))",
            "io_conc=\(ioConcurrency(values))",
            "io_read_identity=\(ioReadIdentity(values))",
            // The read split by operation rather than by thread. With
            // staging off the whole of `io_thread_wall` is charged to
            // `pread` and `copy` is zero, because there was no copy.
            "io_pread_wall_ms\(unit)=\(msPerStep(values.ioPreadNanos))",
            "io_copy_wall_ms\(unit)=\(msPerStep(values.ioCopyNanos))",
            // The shape behind `io_thread_wall / misses`. On 3.8 that mean is
            // 4.65 ms per read where an offline replay of the identical offsets
            // at the same depth reads at 2.62 ms, and only these say whether
            // the difference is in every read or in a tail of them.
            "io_read_latency_ms=\(ioReadLatency(values))",
            "io_tail_wall_ms\(unit)=\(msPerStep(values.ioTailNanos))",
            "io_handoff_wall_ms\(unit)=\(msPerStep(ioHandoff(values)))",
            "head_wall_ms\(unit)=\(msPerStep(values.headNanos))",
            "ple_wall_ms\(unit)=\(msPerStep(values.pleGatherNanos))",
            "hits=\(values.expertHits)",
            "misses=\(misses)",
            "ple_opens=\(values.plePartOpens)",
            "ple_bytes=\(values.pleRowBytes)",
            "ple_bytes/token=\(values.pleGathers > 0 ? String(format: "%.0f", Double(values.pleRowBytes) / Double(values.pleGathers)) : "-")",
            "indexer_ranked=\(values.indexerRankedLayers)",
            "cbs=\(commits)",
            "gpu_cb1_wall_ms\(unit)=\(msPerStep(values.gpuCb1Nanos))",
            // The two stacks are alternatives, so these are compared per layer,
            // not per step: divide by the full-attention and GDN layer counts.
            // They sum to `gpu_cb1` on a Qwen install (and are both zero on
            // Gemma, which is not instrumented — the same signature its CPU
            // buckets show).
            "gpu_cb1_fullattn_wall_ms\(unit)=\(msPerStep(values.gpuCb1FullAttnNanos))",
            "gpu_cb1_gdn_wall_ms\(unit)=\(msPerStep(values.gpuCb1GdnNanos))",
            "gpu_routed_wall_ms\(unit)=\(msPerStep(values.gpuRoutedNanos))",
            // Zero unless FQ_GDN_SPLIT=1, which is stated in the field name so a
            // reader does not read "no GDN time" out of an unset knob.
            "gpu_gdn_proj_ms/split=\(msPerStep(values.gdnProjNanos))",
            "gpu_gdn_conv_ms/split=\(msPerStep(values.gdnConvNanos))",
            "gpu_gdn_scan_ms/split=\(msPerStep(values.gdnScanNanos))",
            "gpu_gdn_outproj_ms/split=\(msPerStep(values.gdnOutProjNanos))",
            "gpu_samples=\(values.gpuSamples)",
        ])
        // Appended after the array rather than spread into it: `...(cond ? [] : [])`
        // inside an array literal parses as a range operator, not a spread.
        if scope == "prefill" {
            fields.append(contentsOf: [
                "prefill_cb1_cpu_ms=\(msPerPrefillLayer(values.prefillCb1Nanos))",
                "prefill_cb1_wait_cpu_ms=\(msPerPrefillLayer(values.prefillCb1WaitNanos))",
                "prefill_cb1_encode_cpu_ms=\(msPerPrefillLayerSigned(prefillEncodeNanos))",
                "prefill_cb1_layers=\(values.prefillCb1Layers)",
                "prefill_cb1_fullattn_layers=\(values.prefillCb1FullAttnLayers)",
                "prefill_cb1_total_s=\(String(format: "%.2f", Double(values.prefillCb1Nanos) / 1e9))",
                "prefill_cb1_wait_total_s=\(String(format: "%.2f", Double(values.prefillCb1WaitNanos) / 1e9))",
                "prefill_cb1_encode_total_s=\(secondsSigned(prefillEncodeNanos))",
                "prefill_cb1_identity=\(prefillSplit)",
            ])
        } else {
            // The per-step commit form is decode-only. On a prefill line `unit`
            // is `""`, which used to emit a *second* literal `cbs=` immediately
            // after the real commit count — a 6,779-buffer prefill printed
            // `cbs=6779 cbs=0.0`, two agreeable-looking numbers where the second
            // is the decode counter (zero there) divided by 1.
            fields.append("cbs\(unit)=\(String(format: "%.1f", Double(values.commandBuffers) / n))")
        }

        if let stride = expertStride {
            // Exact, not an estimate: every miss reads exactly one expert
            // stride (`PreadExpertStreamer.readFull(count:)`). Multiplied here,
            // at print time, rather than per layer — the only per-layer byte
            // accessor takes a lock and opens the layer, which would add the
            // very per-layer overhead item 2.2 exists to remove.
            let bytes = Double(misses &* stride)
            fields.append("io_mb\(unit)=\(String(format: "%.1f", bytes / 1_048_576.0 / n))")
            fields.append("expert_stride=\(stride)")
        }

        return "[counters " + fields.joined(separator: " ") + "]"
    }
}
