import Foundation
import Metal
import Darwin

enum PrefillGroupedRoutedMoEBufferIndex {
    static let hidden = 0
    static let sortedPairs = 1
    static let routePartials = 5
    static let gateUpActScratch = 7
    static let downScratch = 8
    static let expertArgumentState = 9
    static let params = 10
    /// Tiled path only: per-slot `(start, end)` pair ranges within the current
    /// microbatch. See `PrefillMoEGroupedRoutes.pairRanges(forExpertIDs:)`.
    static let tilePairRanges = 11
}

struct PrefillGroupedRoutedMoEStreamedMetadataBuffers {
    let sortedPairs: MTLBuffer
}

struct PrefillStreamedTileArgumentBuffer {
    let buffer: MTLBuffer
}

public struct PrefillStreamedTileFetchResult {
    public let expertIDs: [Int]
    public let binding: PrefillStreamedTileBinding
    public let usedPlannedFetch: Bool
    public let plannedHits: Int
    public let plannedMissIndices: [Int]
    public let plannedAssignedSlots: [Int]
    public let plannedMissSlots: [Int]

    public init(expertIDs: [Int],
                binding: PrefillStreamedTileBinding,
                usedPlannedFetch: Bool,
                plannedHits: Int,
                plannedMissIndices: [Int],
                plannedAssignedSlots: [Int],
                plannedMissSlots: [Int]) {
        self.expertIDs = expertIDs
        self.binding = binding
        self.usedPlannedFetch = usedPlannedFetch
        self.plannedHits = plannedHits
        self.plannedMissIndices = plannedMissIndices
        self.plannedAssignedSlots = plannedAssignedSlots
        self.plannedMissSlots = plannedMissSlots
    }
}

enum PrefillStreamedTileLifetimeError: Error, Equatable, CustomStringConvertible {
    case duplicateSlots(tileIndex: Int, slots: [Int])
    case slotReuseBeforeCompletion(tileIndex: Int, conflictingTileIndex: Int, slots: [Int])
    case completeWithoutInFlightTile(tileIndex: Int)

    public var description: String {
        switch self {
        case .duplicateSlots(let tileIndex, let slots):
            return "prefill streamed tile \(tileIndex) has duplicate planned slots \(slots)"
        case .slotReuseBeforeCompletion(let tileIndex, let conflictingTileIndex, let slots):
            return "prefill streamed tile \(tileIndex) would reuse planned slots \(slots) while tile \(conflictingTileIndex) is in flight"
        case .completeWithoutInFlightTile(let tileIndex):
            return "prefill streamed tile \(tileIndex) completed without a matching in-flight tile"
        }
    }
}

struct PrefillStreamedTileSlotLifetime: Sendable, Equatable {
    private var inFlightSlotsByTile: [Int: Set<Int>] = [:]

    init() {}

    mutating func begin(tileIndex: Int, plannedSlots: [Int]) throws {
        let slots = try normalizedSlots(tileIndex: tileIndex, plannedSlots: plannedSlots)
        for (otherTile, otherSlots) in inFlightSlotsByTile {
            let overlap = slots.intersection(otherSlots)
            if !overlap.isEmpty {
                throw PrefillStreamedTileLifetimeError.slotReuseBeforeCompletion(
                    tileIndex: tileIndex,
                    conflictingTileIndex: otherTile,
                    slots: overlap.sorted())
            }
        }
        inFlightSlotsByTile[tileIndex] = slots
    }

    mutating func complete(tileIndex: Int) throws {
        guard inFlightSlotsByTile.removeValue(forKey: tileIndex) != nil else {
            throw PrefillStreamedTileLifetimeError.completeWithoutInFlightTile(tileIndex: tileIndex)
        }
    }

    private func normalizedSlots(tileIndex: Int, plannedSlots: [Int]) throws -> Set<Int> {
        var slots = Set<Int>()
        for slot in plannedSlots {
            guard slots.insert(slot).inserted else {
                throw PrefillStreamedTileLifetimeError.duplicateSlots(
                    tileIndex: tileIndex,
                    slots: plannedSlots.sorted())
            }
        }
        return slots
    }
}

struct PrefillGroupedRoutedMoEStreamedParams: Equatable, Sendable {
    var pairStart: UInt32
    var pairCount: UInt32
    var d: UInt32
    var routedIntermediate: UInt32
    var topK: UInt32
    var hiddenStrideElements: UInt32
    var liveExpertCount: UInt32
    var localExpert0: UInt32
    var localExpert1: UInt32
    var localExpert2: UInt32
    var localExpert3: UInt32
    var localExpert4: UInt32
    var localExpert5: UInt32
    var localExpert6: UInt32
    var localExpert7: UInt32
    var localExpert8: UInt32
    var localExpert9: UInt32
    var localExpert10: UInt32
    var localExpert11: UInt32
    var localExpert12: UInt32
    var localExpert13: UInt32
    var localExpert14: UInt32
    var localExpert15: UInt32
    var gateWOff: UInt32
    var gateSOff: UInt32
    var gateBOff: UInt32
    var upWOff: UInt32
    var upSOff: UInt32
    var upBOff: UInt32
    var downWOff: UInt32
    var downSOff: UInt32
    var downBOff: UInt32

    init(pairStart: UInt32,
                pairCount: UInt32,
                d: UInt32,
                routedIntermediate: UInt32,
                topK: UInt32,
                hiddenStrideElements: UInt32,
                binding: PrefillStreamedTileBinding,
                offsets: MoEExpertOffsets) {
        var ids = Array(repeating: UInt32.max, count: 16)
        for (index, expert) in binding.expertIDs.enumerated() {
            ids[index] = UInt32(expert)
        }
        self.pairStart = pairStart
        self.pairCount = pairCount
        self.d = d
        self.routedIntermediate = routedIntermediate
        self.topK = topK
        self.hiddenStrideElements = hiddenStrideElements
        self.liveExpertCount = UInt32(binding.expertIDs.count)
        self.localExpert0 = ids[0]
        self.localExpert1 = ids[1]
        self.localExpert2 = ids[2]
        self.localExpert3 = ids[3]
        self.localExpert4 = ids[4]
        self.localExpert5 = ids[5]
        self.localExpert6 = ids[6]
        self.localExpert7 = ids[7]
        self.localExpert8 = ids[8]
        self.localExpert9 = ids[9]
        self.localExpert10 = ids[10]
        self.localExpert11 = ids[11]
        self.localExpert12 = ids[12]
        self.localExpert13 = ids[13]
        self.localExpert14 = ids[14]
        self.localExpert15 = ids[15]
        self.gateWOff = offsets.gateWOff
        self.gateSOff = offsets.gateSOff
        self.gateBOff = offsets.gateBOff
        self.upWOff = offsets.upWOff
        self.upSOff = offsets.upSOff
        self.upBOff = offsets.upBOff
        self.downWOff = offsets.downWOff
        self.downSOff = offsets.downSOff
        self.downBOff = offsets.downBOff
    }
}

public struct PrefillStreamedTileBinding: Sendable, Equatable {
    public let expertIDs: [Int]
    public let views: [TensorView]

    public init(expertIDs: [Int], views: [TensorView]) throws {
        guard !expertIDs.isEmpty else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding("tile binding must include at least one expert")
        }
        guard expertIDs.count <= 16 else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                "tile binding has \(expertIDs.count) experts; maximum is 16")
        }
        guard expertIDs.count == views.count else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                "expertIDs.count \(expertIDs.count) != views.count \(views.count)")
        }
        var seen = Set<Int>()
        for expert in expertIDs {
            guard expert >= 0 else {
                throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                    "expert id \(expert) must be non-negative")
            }
            guard seen.insert(expert).inserted else {
                throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                    "duplicate expert id \(expert) in tile binding")
            }
        }
        self.expertIDs = expertIDs
        self.views = views
    }

    public func localSlot(for expert: UInt32) -> Int? {
        expertIDs.firstIndex(of: Int(expert))
    }

    public static func expertIDs(forTile tileIndex: Int,
                                 routes: PrefillMoEGroupedRoutes) throws -> [Int] {
        guard routes.tiles.indices.contains(tileIndex) else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                "tile index \(tileIndex) is out of range")
        }
        let tile = routes.tiles[tileIndex]
        let groupStart = Int(tile.groupStart)
        let groupCount = Int(tile.groupCount)
        guard groupCount > 0, groupCount <= 16 else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                "tile has \(groupCount) live experts; expected 1...16")
        }
        guard groupStart >= 0, groupStart + groupCount <= routes.groups.count else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                "tile group range \(groupStart)..<\(groupStart + groupCount) exceeds \(routes.groups.count)")
        }
        return routes.groups[groupStart..<(groupStart + groupCount)].map { Int($0.expert) }
    }

    public static func fetchBindingForTile(model: Model,
                                           layer: Int,
                                           tileIndex: Int,
                                           routes: PrefillMoEGroupedRoutes,
                                           plannedFetch: RoutedExpertFetchPlan? = nil,
                                           avoidingSlots: Set<Int> = [],
                                           noCache: Bool = false,
                                           ring: Bool = false) async throws
        -> PrefillStreamedTileFetchResult {
        let expertIDs = try expertIDs(forTile: tileIndex, routes: routes)
        // The cross-layer ring already holds the layer's whole file, so every
        // tile binds straight out of the segment: no cache plan, no slots, no
        // read. A fill failure disables the ring for the process and falls
        // through to the slot path below.
        if ring && model.ringIsActive {
            do {
                if let views = try model.ringExpertViews(layer: layer,
                                                         experts: expertIDs) {
                    // Fill the next layer while this layer's tiles compute.
                    // The first tile starts it; later tiles see the segment
                    // already claimed and no-op.
                    if layer + 1 < model.config.numLayers {
                        try? model.beginRingFill(layer: layer + 1)
                    }
                    let binding = try PrefillStreamedTileBinding(
                        expertIDs: expertIDs, views: views)
                    return PrefillStreamedTileFetchResult(
                        expertIDs: expertIDs,
                        binding: binding,
                        usedPlannedFetch: false,
                        plannedHits: 0,
                        plannedMissIndices: [],
                        plannedAssignedSlots: [],
                        plannedMissSlots: [])
                }
            } catch {
                model.disableRing()
            }
        }
        let plan = try plannedFetch ?? model.planRoutedExpertsCached(layer: layer,
                                                                     experts: expertIDs,
                                                                     avoidingSlots: avoidingSlots)
        let views: [TensorView]
        let usedPlannedFetch: Bool
        let plannedHits: Int
        let plannedMissIndices: [Int]
        let plannedAssignedSlots: [Int]
        let plannedMissSlots: [Int]
        if let plan {
            guard plan.layer == layer, plan.experts == expertIDs else {
                throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                    "preplanned fetch does not match tile \(tileIndex)")
            }
            views = try await model.fetchRoutedExperts(plan: plan, noCache: noCache)
            usedPlannedFetch = true
            plannedHits = plan.hits
            plannedMissIndices = plan.misses
            plannedAssignedSlots = plan.assignedSlots
            plannedMissSlots = plan.misses.map { plan.assignedSlots[$0] }
        } else {
            views = try await model.fetchRoutedExperts(layer: layer,
                                                       experts: expertIDs,
                                                       noCache: noCache)
            usedPlannedFetch = false
            plannedHits = 0
            plannedMissIndices = []
            plannedAssignedSlots = []
            plannedMissSlots = []
        }
        let binding = try PrefillStreamedTileBinding(expertIDs: expertIDs, views: views)
        return PrefillStreamedTileFetchResult(expertIDs: expertIDs,
                                             binding: binding,
                                             usedPlannedFetch: usedPlannedFetch,
                                             plannedHits: plannedHits,
                                             plannedMissIndices: plannedMissIndices,
                                             plannedAssignedSlots: plannedAssignedSlots,
                                             plannedMissSlots: plannedMissSlots)
    }

    public func validateCoversPairs(_ pairs: [PrefillTokenExpertPair],
                                    pairStart: Int,
                                    pairCount: Int) throws {
        guard pairStart >= 0, pairCount >= 0, pairStart + pairCount <= pairs.count else {
            throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                "pair range \(pairStart)..<\(pairStart + pairCount) exceeds \(pairs.count)")
        }
        for pair in pairs[pairStart..<(pairStart + pairCount)] {
            guard localSlot(for: pair.expert) != nil else {
                throw PrefillGroupedRoutedMoEError.invalidStreamedTileBinding(
                    "route expert \(pair.expert) is not bound in tile")
            }
        }
    }

    public static func == (lhs: PrefillStreamedTileBinding,
                           rhs: PrefillStreamedTileBinding) -> Bool {
        guard lhs.expertIDs == rhs.expertIDs, lhs.views.count == rhs.views.count else {
            return false
        }
        for index in lhs.views.indices {
            let l = lhs.views[index]
            let r = rhs.views[index]
            guard l.buffer === r.buffer,
                  l.offset == r.offset,
                  l.length == r.length,
                  l.scaleOffset == r.scaleOffset,
                  l.scaleLength == r.scaleLength,
                  l.biasOffset == r.biasOffset,
                  l.biasLength == r.biasLength,
                  l.shape == r.shape,
                  l.dtype == r.dtype else {
                return false
            }
        }
        return true
    }
}

enum PrefillGroupedRoutedMoEError: Error, Equatable, CustomStringConvertible {
    case invalidStreamedTileBinding(String)
    case allocationFailed(String)

    public var description: String {
        switch self {
        case .invalidStreamedTileBinding(let reason):
            return "invalid streamed tile binding: \(reason)"
        case .allocationFailed(let label):
            return "failed to allocate \(label)"
        }
    }
}

final class PrefillGroupedRoutedMoE {
    private let batchedPhase1PSO: MTLComputePipelineState
    private let batchedPhase1SiluPSO: MTLComputePipelineState
    private let batchedDownPSO: MTLComputePipelineState
    // INT2 twins (2-bit routed-expert experiment).
    private let batchedPhase1Int2PSO: MTLComputePipelineState
    private let batchedPhase1Int2SiluPSO: MTLComputePipelineState
    private let batchedDownInt2PSO: MTLComputePipelineState
    // INT3 twins (3-bit routed-expert experiment).
    private let batchedPhase1Int3PSO: MTLComputePipelineState
    private let batchedPhase1Int3SiluPSO: MTLComputePipelineState
    private let batchedDownInt3PSO: MTLComputePipelineState
    /// Phase 3 tiled variants (int4 silu only), behind `FQ_PREFILL_MOE_TILED`.
    private let tiledPhase1PSO: MTLComputePipelineState
    private let tiledDownPSO: MTLComputePipelineState
    private let streamedArgEncoder: MTLArgumentEncoder

    func makeStreamedArgumentBuffer(device: MTLDevice,
                                           binding: PrefillStreamedTileBinding) throws -> PrefillStreamedTileArgumentBuffer {
        guard let buffer = device.makeBuffer(length: streamedArgEncoder.encodedLength,
                                             options: .storageModeShared) else {
            throw PrefillGroupedRoutedMoEError.allocationFailed("prefill streamed expert argument buffer")
        }
        buffer.label = "prefill.groupedMoe.streamedArgumentBuffer"

        streamedArgEncoder.setArgumentBuffer(buffer, offset: 0)
        for index in binding.views.indices {
            let view = binding.views[index]
            streamedArgEncoder.setBuffer(view.buffer, offset: Int(view.offset), index: index)
        }

        return PrefillStreamedTileArgumentBuffer(buffer: buffer)
    }

    init(context: MetalContext) throws {
        self.batchedPhase1PSO = try context.pipeline("prefill_grouped_routed_moe_batched_phase1")
        self.batchedPhase1SiluPSO = try context.pipeline(
            "prefill_grouped_routed_moe_batched_phase1",
            constants: [MetalFunctionConstant(index: 77, value: .bool(true))])
        self.batchedDownPSO = try context.pipeline("prefill_grouped_routed_moe_batched_down")
        self.batchedPhase1Int2PSO = try context.pipeline(
            "prefill_grouped_routed_moe_batched_phase1_int2")
        self.batchedPhase1Int2SiluPSO = try context.pipeline(
            "prefill_grouped_routed_moe_batched_phase1_int2",
            constants: [MetalFunctionConstant(index: 77, value: .bool(true))])
        self.batchedDownInt2PSO = try context.pipeline(
            "prefill_grouped_routed_moe_batched_down_int2")
        self.batchedPhase1Int3PSO = try context.pipeline(
            "prefill_grouped_routed_moe_batched_phase1_int3")
        self.batchedPhase1Int3SiluPSO = try context.pipeline(
            "prefill_grouped_routed_moe_batched_phase1_int3",
            constants: [MetalFunctionConstant(index: 77, value: .bool(true))])
        self.batchedDownInt3PSO = try context.pipeline(
            "prefill_grouped_routed_moe_batched_down_int3")
        self.tiledPhase1PSO = try context.pipeline(
            "prefill_grouped_routed_moe_tiled_phase1",
            constants: [MetalFunctionConstant(index: 77, value: .bool(true))])
        self.tiledDownPSO = try context.pipeline(
            "prefill_grouped_routed_moe_tiled_down")
        guard let streamedFn = context.library.makeFunction(name: "prefill_grouped_routed_moe_batched_phase1") else {
            throw MetalError.missingFunction("prefill_grouped_routed_moe_batched_phase1")
        }
        self.streamedArgEncoder = streamedFn.makeArgumentEncoder(
            bufferIndex: PrefillGroupedRoutedMoEBufferIndex.expertArgumentState)
    }

    func makeStreamedMetadataBuffers(
        device: MTLDevice,
        routes: PrefillMoEGroupedRoutes
    ) throws -> PrefillGroupedRoutedMoEStreamedMetadataBuffers {
        let bytes = routes.sortedPairs.count * MemoryLayout<PrefillTokenExpertPair>.stride
        guard let sortedPairs = routes.sortedPairs.withUnsafeBufferPointer({ ptr in
            device.makeBuffer(bytes: ptr.baseAddress!,
                              length: bytes,
                              options: .storageModeShared)
        }) else {
            throw PrefillGroupedRoutedMoEError.allocationFailed("prefill sorted route pairs")
        }
        return PrefillGroupedRoutedMoEStreamedMetadataBuffers(sortedPairs: sortedPairs)
    }

    @discardableResult
    func encodeStreamedBatched(commandBuffer: MTLCommandBuffer,
                                      hidden: MTLBuffer,
                                      hiddenOffset: Int = 0,
                                      sortedPairs: MTLBuffer,
                                      sortedPairsOffset: Int = 0,
                                      routePartials: MTLBuffer,
                                      routePartialsOffset: Int = 0,
                                      gateUpActScratch: MTLBuffer,
                                      gateUpActScratchOffset: Int = 0,
                                      downScratch: MTLBuffer,
                                      downScratchOffset: Int = 0,
                                      argumentBuffer: PrefillStreamedTileArgumentBuffer,
                                      binding: PrefillStreamedTileBinding,
                                      params: PrefillGroupedRoutedMoEStreamedParams,
                                      tilePairRanges: [SIMD2<UInt32>]? = nil,
                                      pairMicrobatchRows: Int = 32,
                                      activation: SharedExpertActivation = .gelu,
                                      expertBits: Int = 4) -> Int {
        guard params.pairCount > 0,
              params.liveExpertCount == UInt32(binding.views.count),
              pairMicrobatchRows > 0 else { return 0 }
        // Phase 3 tiled kernels, opt-in: one threadgroup per (expert, output
        // block) with the packed weight tile dequantized once per K-step and
        // reused across the expert's token rows — bit-identical math, far
        // fewer redundant weight reads.
        let useTiled = Self.tiledEnabled
        if useTiled {
            precondition(tilePairRanges?.count == binding.views.count,
                         "the tiled path needs one pair range per bound expert")
        }
        let phase1PSO: MTLComputePipelineState
        let downPSO: MTLComputePipelineState
        switch (activation, expertBits) {
        case (.silu, 2):
            phase1PSO = batchedPhase1Int2SiluPSO
            downPSO = batchedDownInt2PSO
        case (_, 2):
            phase1PSO = batchedPhase1Int2PSO
            downPSO = batchedDownInt2PSO
        case (.silu, 3):
            phase1PSO = batchedPhase1Int3SiluPSO
            downPSO = batchedDownInt3PSO
        case (_, 3):
            phase1PSO = batchedPhase1Int3PSO
            downPSO = batchedDownInt3PSO
        case (.silu, _):
            phase1PSO = useTiled ? tiledPhase1PSO : batchedPhase1SiluPSO
            downPSO = useTiled ? tiledDownPSO : batchedDownPSO
        case (_, _):
            phase1PSO = batchedPhase1PSO
            downPSO = batchedDownPSO
        }
        var consumed: UInt32 = 0
        var microbatchCount = 0
        while consumed < params.pairCount {
            var p = params
            p.pairStart = params.pairStart + consumed
            p.pairCount = min(UInt32(pairMicrobatchRows), params.pairCount - consumed)

            // The tiled kernels index their slot's pair range directly. Clamp
            // the tile's global range to this microbatch; a slot with no pairs
            // in the slice gets (0, 0) and returns immediately.
            var localRanges: [SIMD2<UInt32>] = []
            if useTiled, let tilePairRanges {
                let mbStart = Int(p.pairStart)
                let mbEnd = mbStart + Int(p.pairCount)
                localRanges = tilePairRanges.map { range in
                    let start = max(Int(range.x), mbStart)
                    let end = min(Int(range.y), mbEnd)
                    return start < end
                        ? SIMD2<UInt32>(UInt32(start - mbStart), UInt32(end - mbStart))
                        : SIMD2<UInt32>(0, 0)
                }
            }

            if let enc = commandBuffer.makeComputeCommandEncoder() {
                enc.setComputePipelineState(phase1PSO)
                enc.setBuffer(hidden, offset: hiddenOffset, index: PrefillGroupedRoutedMoEBufferIndex.hidden)
                enc.setBuffer(sortedPairs, offset: sortedPairsOffset, index: PrefillGroupedRoutedMoEBufferIndex.sortedPairs)
                enc.setBuffer(gateUpActScratch, offset: gateUpActScratchOffset,
                              index: PrefillGroupedRoutedMoEBufferIndex.gateUpActScratch)
                enc.setBuffer(argumentBuffer.buffer, offset: 0,
                              index: PrefillGroupedRoutedMoEBufferIndex.expertArgumentState)
                enc.setBytes(&p,
                             length: MemoryLayout<PrefillGroupedRoutedMoEStreamedParams>.stride,
                             index: PrefillGroupedRoutedMoEBufferIndex.params)
                for view in binding.views {
                    enc.useResource(view.buffer, usage: .read)
                }
                if useTiled {
                    localRanges.withUnsafeBytes { raw in
                        enc.setBytes(raw.baseAddress!,
                                     length: raw.count,
                                     index: PrefillGroupedRoutedMoEBufferIndex.tilePairRanges)
                    }
                    let fBlocks = (Int(p.routedIntermediate) + 63) / 64
                    let mBlocks = (Int(p.pairCount) + 7) / 8
                    enc.dispatchThreadgroups(
                        MTLSize(width: fBlocks * Int(p.liveExpertCount) * mBlocks,
                                height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 8, depth: 1))
                } else {
                    enc.dispatchThreads(MTLSize(width: Int(p.routedIntermediate),
                                                height: Int(p.pairCount),
                                                depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
                }
                enc.endEncoding()
            }

            if let enc = commandBuffer.makeComputeCommandEncoder() {
                enc.setComputePipelineState(downPSO)
                enc.setBuffer(sortedPairs, offset: sortedPairsOffset, index: PrefillGroupedRoutedMoEBufferIndex.sortedPairs)
                enc.setBuffer(routePartials, offset: routePartialsOffset,
                              index: PrefillGroupedRoutedMoEBufferIndex.routePartials)
                enc.setBuffer(gateUpActScratch, offset: gateUpActScratchOffset,
                              index: PrefillGroupedRoutedMoEBufferIndex.gateUpActScratch)
                enc.setBuffer(downScratch, offset: downScratchOffset,
                              index: PrefillGroupedRoutedMoEBufferIndex.downScratch)
                enc.setBuffer(argumentBuffer.buffer, offset: 0,
                              index: PrefillGroupedRoutedMoEBufferIndex.expertArgumentState)
                enc.setBytes(&p,
                             length: MemoryLayout<PrefillGroupedRoutedMoEStreamedParams>.stride,
                             index: PrefillGroupedRoutedMoEBufferIndex.params)
                for view in binding.views {
                    enc.useResource(view.buffer, usage: .read)
                }
                if useTiled {
                    localRanges.withUnsafeBytes { raw in
                        enc.setBytes(raw.baseAddress!,
                                     length: raw.count,
                                     index: PrefillGroupedRoutedMoEBufferIndex.tilePairRanges)
                    }
                    let dBlocks = (Int(p.d) + 63) / 64
                    let mBlocks = (Int(p.pairCount) + 7) / 8
                    enc.dispatchThreadgroups(
                        MTLSize(width: dBlocks * Int(p.liveExpertCount) * mBlocks,
                                height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 8, depth: 1))
                } else {
                    enc.dispatchThreads(MTLSize(width: Int(p.d),
                                                height: Int(p.pairCount),
                                                depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
                }
                enc.endEncoding()
            }

            consumed += p.pairCount
            microbatchCount += 1
        }
        return microbatchCount
    }


    /// `FQ_PREFILL_MOE_TILED=1`: route the (silu, int4) grouped MoE stage
    /// through the Phase 3 tiled kernels instead of the scalar batched ones.
    /// A/B knob; the tiled math is bit-identical by construction.
    static let tiledEnabled =
        ProcessInfo.processInfo.environment["FQ_PREFILL_MOE_TILED"] == "1"
}
