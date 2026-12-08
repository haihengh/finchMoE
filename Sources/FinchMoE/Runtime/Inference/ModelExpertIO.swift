import Foundation
import Metal
import FinchMoEFormat

public struct RoutedExpertFetchPlan: Sendable {
    public let layer: Int
    public let cachePlan: ExpertCachePlan

    public var experts: [Int] { cachePlan.experts }
    public var misses: [Int] { cachePlan.misses }
    public var hits: Int { cachePlan.hits }
    public var assignedSlots: [Int] { cachePlan.assignedSlots }

    public init(layer: Int, cachePlan: ExpertCachePlan) {
        self.layer = layer
        self.cachePlan = cachePlan
    }
}

extension Model {
    public func routedExpertOffsets(layer: Int) -> MoEExpertOffsets {
        let expert = packedExpertsLayout.expert(layer: layer, expert: 0)
        func offset(_ role: String) -> UInt32 {
            guard let tensor = expert.subTensors[role],
                  let offset = UInt32(exactly: tensor.offset) else {
                preconditionFailure("invalid routed expert metadata for role \(role)")
            }
            return offset
        }
        return MoEExpertOffsets(
            gateWOff: offset("gate"),
            gateSOff: offset("gate_scales"),
            gateBOff: offset("gate_biases"),
            upWOff: offset("up"),
            upSOff: offset("up_scales"),
            upBOff: offset("up_biases"),
            downWOff: offset("down"),
            downSOff: offset("down_scales"),
            downBOff: offset("down_biases"))
    }

    public func routedExpertPhysicalOffsets(layer: Int) -> [UInt64] {
        packedExpertsLayout.layers[layer].experts.map(\.offset)
    }

    public func adviseRoutedExperts(layer: Int,
                                    experts: [Int]) throws -> ExpertIOAdviceResult {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        return streamer.adviseExpertMisses(experts: experts)
    }

    public func routedExpertAdviceByteEstimate(layer: Int,
                                               missCount: Int) throws -> UInt64 {
        guard missCount > 0 else { return 0 }
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        return UInt64(missCount) * streamer.layout.expertStride
    }

    /// Decode's planner. Under `directExpertCache` every expert is planned as
    /// a miss and read on every token; otherwise the per-layer LFU cache plans
    /// hits and misses as usual.
    public func planRoutedExperts(layer: Int,
                                  experts: [Int],
                                  avoidingSlots: Set<Int> = []) throws -> RoutedExpertFetchPlan? {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        let validSlots = Set(avoidingSlots.filter { $0 >= 0 && $0 < streamer.slotCount })
        if directExpertCache {
            return RoutedExpertFetchPlan(
                layer: layer,
                cachePlan: streamer.planExpertsDirect(experts: experts,
                                                      avoidingSlots: validSlots))
        }
        return RoutedExpertFetchPlan(
            layer: layer,
            cachePlan: streamer.planExpertsCached(experts: experts, avoidingSlots: validSlots))
    }

    /// Prefill's planner: always cache-backed, even when decode is running in
    /// direct mode. Prefill reuses a layer's routed-expert pool across a whole
    /// chunk, so losing those hits would multiply its I/O.
    public func planRoutedExpertsCached(layer: Int,
                                        experts: [Int],
                                        avoidingSlots: Set<Int> = []) throws -> RoutedExpertFetchPlan? {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        let validSlots = Set(avoidingSlots.filter { $0 >= 0 && $0 < streamer.slotCount })
        return RoutedExpertFetchPlan(
            layer: layer,
            cachePlan: streamer.planExpertsCached(experts: experts, avoidingSlots: validSlots))
    }

    public func planRoutedExpertsIfPossible(layer: Int,
                                            experts: [Int],
                                            avoidingSlots: Set<Int> = []) throws
        -> RoutedExpertFetchPlan? {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        let validSlots = Set(avoidingSlots.filter { $0 >= 0 && $0 < streamer.slotCount })
        guard let cachePlan = streamer.planExpertsCachedIfPossible(
            experts: experts,
            avoidingSlots: validSlots)
        else {
            return nil
        }
        return RoutedExpertFetchPlan(layer: layer, cachePlan: cachePlan)
    }

    public func routedExpertCacheSlotCount(layer _: Int) -> Int? {
        guard case .pread(let slotCount) = streamingMode else { return nil }
        return slotCount
    }

    /// Bytes a single routed-expert miss reads. Unlike
    /// `routedExpertAdviceByteEstimate` this takes no lock and opens no layer:
    /// the stride is fixed metadata, so it can be read on the reporting path
    /// without disturbing the streaming machinery it is measuring.
    public func routedExpertStrideBytes() -> UInt64 {
        packedExpertsLayout.expertStride
    }

    public func routedExpertBuffers(for plan: RoutedExpertFetchPlan) throws -> [TensorView] {
        try ensureLayerOpened(plan.layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[plan.layer]! }
        return Self.makeExpertViews(
            streamer.expertCachePlanBuffers(plan.cachePlan),
            layer: plan.layer,
            experts: plan.experts)
    }

    public func adviseRoutedExperts(plan: RoutedExpertFetchPlan) throws -> ExpertIOAdviceResult {
        try ensureLayerOpened(plan.layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[plan.layer]! }
        return streamer.adviseExpertCachePlanMisses(plan.cachePlan)
    }

    public func fetchRoutedExperts(plan: RoutedExpertFetchPlan,
                                   noCache: Bool = false) async throws -> [TensorView] {
        try ensureLayerOpened(plan.layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[plan.layer]! }
        // Hoisted out of the closure: capturing `self` there would capture the
        // whole non-Sendable `Model`, where the box is the only part needed.
        let box = streamersBox
        // The submit-to-entry gap is the price of the third dispatch level: the
        // caller's wall clock starts before the `await`, and this closure does
        // not run until the global queue has a thread for it.
        let dispatched = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let entered = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                do {
                    let buffers = try streamer.executeExpertCachePlan(plan.cachePlan,
                                                                      noCache: noCache)
                    box.ioDispatchNanos &+= entered &- dispatched
                    box.ioReadNanos &+= streamer.lastReadNanos
                    box.ioTailNanos &+= streamer.lastTailNanos
                    box.ioFanoutNanos &+= streamer.lastReadFanoutNanos
                    box.ioSpanNanos &+= streamer.lastReadSpanNanos
                    box.ioDrainNanos &+= streamer.lastReadDrainNanos
                    box.ioThreadNanos &+= streamer.lastReadThreadNanos
                    box.ioPreadNanos &+= streamer.lastReadPreadNanos
                    box.ioCopyNanos &+= streamer.lastReadCopyNanos
                    box.addIoLatency(streamer.lastReadLatencyHistogram)
                    continuation.resume(returning: Self.makeExpertViews(
                        buffers,
                        layer: plan.layer,
                        experts: plan.experts))
                } catch {
                    box.ioDispatchNanos &+= entered &- dispatched
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    public func fetchRoutedExperts(layer: Int,
                                   experts: [Int],
                                   direct: Bool = false,
                                   noCache: Bool = false) async throws -> [TensorView] {
        try ensureLayerOpened(layer)
        let streamer = streamersQueue.sync { streamersBox.streamers[layer]! }
        let box = streamersBox
        let dispatched = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let entered = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                do {
                    let buffers = direct
                        ? try streamer.loadExpertsDirect(experts: experts, noCache: noCache)
                        : try streamer.loadExpertsCached(experts: experts, noCache: noCache)
                    box.ioDispatchNanos &+= entered &- dispatched
                    box.ioReadNanos &+= streamer.lastReadNanos
                    box.ioTailNanos &+= streamer.lastTailNanos
                    box.ioFanoutNanos &+= streamer.lastReadFanoutNanos
                    box.ioSpanNanos &+= streamer.lastReadSpanNanos
                    box.ioDrainNanos &+= streamer.lastReadDrainNanos
                    box.ioThreadNanos &+= streamer.lastReadThreadNanos
                    box.ioPreadNanos &+= streamer.lastReadPreadNanos
                    box.ioCopyNanos &+= streamer.lastReadCopyNanos
                    box.addIoLatency(streamer.lastReadLatencyHistogram)
                    continuation.resume(returning: Self.makeExpertViews(
                        buffers,
                        layer: layer,
                        experts: experts))
                } catch {
                    box.ioDispatchNanos &+= entered &- dispatched
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    /// The `io` window's parts. Unlike the fetches above these take no lock:
    /// they are read at the prefill/decode boundary and after the run, both of
    /// which are outside any fetch, which is also why the box's fields need no
    /// atomic.
    public func routedIoDispatchNanos() -> UInt64 { streamersBox.ioDispatchNanos }
    public func routedIoReadNanos() -> UInt64 { streamersBox.ioReadNanos }
    public func routedIoTailNanos() -> UInt64 { streamersBox.ioTailNanos }
    public func routedIoFanoutNanos() -> UInt64 { streamersBox.ioFanoutNanos }
    public func routedIoSpanNanos() -> UInt64 { streamersBox.ioSpanNanos }
    public func routedIoDrainNanos() -> UInt64 { streamersBox.ioDrainNanos }
    public func routedIoThreadNanos() -> UInt64 { streamersBox.ioThreadNanos }
    public func routedIoPreadNanos() -> UInt64 { streamersBox.ioPreadNanos }
    public func routedIoCopyNanos() -> UInt64 { streamersBox.ioCopyNanos }
    public func routedIoLatencyHistogram() -> [UInt64] { streamersBox.ioLatencyHistogram }

    private static func makeExpertViews(
        _ buffers: [(buffer: MTLBuffer, offset: UInt64, size: UInt64)],
        layer: Int,
        experts: [Int]
    ) -> [TensorView] {
        buffers.enumerated().map { index, entry in
            TensorView(
                buffer: entry.buffer,
                offset: entry.offset,
                length: entry.size,
                scaleOffset: 0,
                scaleLength: 0,
                biasOffset: 0,
                biasLength: 0,
                shape: (UInt32(layer), UInt32(experts[index]), 0, 0),
                dtype: FinchFormatV1.DType.u32.rawValue)
        }
    }

    // MARK: - Cross-layer expert ring (Phase 5)

    /// The process-level override: nil means the model's option decides,
    /// `FQ_PREFILL_RING=1` forces the ring on (A/B), `=0` forces it off.
    static let prefillRingOverride: Bool? =
        ProcessInfo.processInfo.environment["FQ_PREFILL_RING"].map { $0 != "0" }

    /// Whether this model streams experts through the cross-layer ring.
    public var prefillRingEnabled: Bool {
        Self.prefillRingOverride ?? prefillRing
    }

    /// Whether the ring is on and healthy. The tile loops consult this per
    /// tile, so it takes the streamer queue only to read the disabled flag.
    /// A cache that can already hold a whole layer table (the 256-slot
    /// resident mode) makes the ring redundant — and its whole-table reads
    /// would only add traffic — so the ring stands down there.
    public var ringIsActive: Bool {
        guard prefillRingEnabled else { return false }
        guard case .pread(let slots) = streamingMode,
              slots < packedExpertsLayout.expertsPerLayer else { return false }
        return !streamersQueue.sync(execute: { streamersBox.ringDisabled })
    }

    /// Below this many tokens a prefill keeps the slot path. The ring reads a
    /// whole layer table per chunk whatever the chunk's size, so a resumed
    /// 29-token suffix pays ~1.5× the bytes for no overlap to hide.
    public static let prefillRingMinTokens = 2_048

    /// A segment holds one layer's whole expert file. The cap keeps an
    /// accidental 3.8-shaped file (1.35 GB) from taking 2.7 GB on a host
    /// where the A/B was not meant to run; the knob is opt-in.
    static let ringMaxSegmentBytes = 2 << 30

    /// Start reading `layer`'s whole expert file into its ring segment. No-op
    /// when the segment already holds that layer (the files are immutable for
    /// a run), so a repeat call costs nothing.
    public func beginRingFill(layer L: Int) throws {
        guard prefillRingEnabled else { return }
        guard L >= 0, L < packedExpertsLayout.numLayers else { return }
        if streamersQueue.sync(execute: { streamersBox.ringDisabled }) { return }
        try ensureLayerOpened(L)
        let streamer = streamersQueue.sync { streamersBox.streamers[L]! }
        let length = streamer.ringFillSource.length
        guard length > 0 else { return }
        guard length <= Self.ringMaxSegmentBytes else {
            disableRing()
            return
        }
        let store: RingExpertStore
        if let existing = streamersQueue.sync(execute: { streamersBox.ring }) {
            guard existing.segmentBytes == length else {
                disableRing()
                return
            }
            store = existing
        } else {
            let created = try RingExpertStore(device: device,
                                             segmentBytes: length)
            streamersQueue.sync { streamersBox.ring = created }
            store = created
        }
        if !store.holdsOrFills(layer: L) {
            try store.beginFill(layer: L,
                                fd: streamer.ringFillSource.descriptor,
                                length: length)
        }
    }

    /// Views for `experts` inside `layer`'s ring segment, waiting for the
    /// fill. Nil when the ring is off or has been disabled; a thrown error is
    /// the fill's. The views are `(segment buffer, expert file offset)`, the
    /// same shape `fetchRoutedExperts` returns from its slots.
    public func ringExpertViews(layer L: Int, experts: [Int]) throws -> [TensorView]? {
        guard prefillRingEnabled else { return nil }
        if streamersQueue.sync(execute: { streamersBox.ringDisabled }) { return nil }
        try beginRingFill(layer: L)
        guard let store = streamersQueue.sync(execute: { streamersBox.ring }) else {
            return nil
        }
        try store.waitForFill(layer: L)
        guard let buffer = store.buffer(for: L) else { return nil }
        return experts.map { E in
            let entry = packedExpertsLayout.expert(layer: L, expert: E)
            return TensorView(
                buffer: buffer,
                offset: entry.offset,
                length: entry.size,
                scaleOffset: 0,
                scaleLength: 0,
                biasOffset: 0,
                biasLength: 0,
                shape: (UInt32(L), UInt32(E), 0, 0),
                dtype: FinchFormatV1.DType.u32.rawValue)
        }
    }

    /// Drop the ring after a failure; the runner falls back to the normal
    /// fetch for the rest of the process.
    public func disableRing() {
        streamersQueue.sync {
            streamersBox.ringDisabled = true
            streamersBox.ring?.invalidate()
            streamersBox.ring = nil
        }
    }
}
