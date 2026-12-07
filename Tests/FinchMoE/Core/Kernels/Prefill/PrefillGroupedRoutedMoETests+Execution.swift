import Metal
import Testing
import FinchMoEValidationSupport

@testable import FinchMoE

extension PrefillGroupedRoutedMoETests {

  private static func runStreamedBatched(
    activation: SharedExpertActivation,
    expertBits: Int = 4,
    dimension: Int = 64,
    intermediate: Int = 64,
    expertSortKeys: [UInt64]? = nil,
    customPairs: [PrefillTokenExpertPair]? = nil,
    microbatchRows: Int = 4
  ) throws -> Int {
    let d = dimension
    let f = intermediate
    let pairs = customPairs ?? [
      Self.pair(token: 0, expert: 2, rank: 0),
      Self.pair(token: 0, expert: 0, rank: 1),
      Self.pair(token: 1, expert: 1, rank: 0),
      Self.pair(token: 1, expert: 2, rank: 1),
      Self.pair(token: 2, expert: 0, rank: 0),
      Self.pair(token: 2, expert: 1, rank: 1),
    ]
    let rows = pairs.map { Int($0.token) }.max().map { $0 + 1 } ?? 1
    let topK = pairs.map { Int($0.rank) }.max().map { $0 + 1 } ?? 1
    let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
      pairs,
      queryCount: rows,
      topK: topK,
      numExperts: 16,
      tileExpertCount: 16,
      expertSortKeys: expertSortKeys)
    let pool = Self.makeSyntheticExpertPool(numExperts: 16, d: d, f: f,
                                            bits: expertBits)
    let hidden = (0..<(rows * d)).map { i in
      Float16(Float((i % 17) - 8) * 0.01)
    }
    let expected = Self.cpuSyntheticRoutePartials(
      routes: routes,
      hidden: hidden,
      hiddenStride: d,
      pool: pool,
      topK: topK,
      d: d,
      f: f,
      activation: activation,
      bits: expertBits)

    let ctx = try MetalContext()
    let grouped = try PrefillGroupedRoutedMoE(context: ctx)
    guard let hiddenBuffer = Fp16Buffer.make(ctx.device, halves: hidden),
      let pairBuffer = ctx.device.makeBuffer(
        bytes: routes.sortedPairs,
        length: routes.sortedPairs.count * MemoryLayout<PrefillTokenExpertPair>.stride,
        options: .storageModeShared),
      let outputBuffer = Fp16Buffer.make(
        ctx.device,
        halves: [Float16](repeating: -77, count: rows * topK * d)),
      let activationScratch = ctx.device.makeBuffer(
        length: 3 * microbatchRows * f * MemoryLayout<Float16>.stride,
        options: .storageModePrivate),
      let downScratch = ctx.device.makeBuffer(
        length: microbatchRows * d * MemoryLayout<Float16>.stride,
        options: .storageModePrivate),
      let commandBuffer = ctx.queue.makeCommandBuffer()
    else {
      Issue.record("allocation failed")
      return 0
    }

    let expertIDs = Array(0..<16)
    let binding = try PrefillStreamedTileBinding(
      expertIDs: expertIDs,
      views: Self.streamedViewsWithNonzeroOffsets(
        device: ctx.device,
        pool: pool,
        expertIDs: expertIDs))
    let params = PrefillGroupedRoutedMoEStreamedParams(
      pairStart: 0,
      pairCount: UInt32(routes.sortedPairs.count),
      d: UInt32(d),
      routedIntermediate: UInt32(f),
      topK: UInt32(topK),
      hiddenStrideElements: UInt32(d),
      binding: binding,
      offsets: pool.offsets)
    let argumentBuffer = try grouped.makeStreamedArgumentBuffer(
      device: ctx.device,
      binding: binding)
    let microbatches = grouped.encodeStreamedBatched(
      commandBuffer: commandBuffer,
      hidden: hiddenBuffer,
      sortedPairs: pairBuffer,
      routePartials: outputBuffer,
      gateUpActScratch: activationScratch,
      downScratch: downScratch,
      argumentBuffer: argumentBuffer,
      binding: binding,
      params: params,
      tilePairRanges: routes.pairRanges(forExpertIDs: expertIDs),
      pairMicrobatchRows: microbatchRows,
      activation: activation,
      expertBits: expertBits)

    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    if let error = commandBuffer.error { throw error }

    let actual = Fp16Buffer.readHalf(outputBuffer, count: rows * topK * d)
    let maxAbsoluteError = zip(actual, expected).reduce(Float(0)) {
      max($0, abs(Float($1.0) - Float($1.1)))
    }
    #expect(microbatches == (routes.sortedPairs.count + microbatchRows - 1) / microbatchRows)
    #expect(maxAbsoluteError <= 0.0015, "maxAbsoluteError=\(maxAbsoluteError)")
    #expect(binding.views.allSatisfy { $0.offset > 0 })
    return microbatches
  }

  @Test func streamedBatchedMatchesReferenceAcrossPartialMicrobatch() throws {
    _ = try Self.runStreamedBatched(activation: .gelu)
  }

  @Test func streamedBatchedSiluMatchesReferenceAcrossPartialMicrobatch() throws {
    // The Qwen 3.6 routed-expert activation: the silu phase-1 variant built
    // with FC_PREFILL_MOE_ACT_SILU (index 77).
    _ = try Self.runStreamedBatched(activation: .silu)
  }

  /// The streamed prefill sorts pairs by the experts' physical offsets, not by
  /// id. The tiled path used to binary-search the pair array by expert id,
  /// which found empty ranges in that order; its kernels now take the ranges
  /// from the grouping. This is the sorted-by-offset case.
  @Test func streamedBatchedSiluWithPhysicalOffsetSort() throws {
    // Keys descending in expert id: the pair order is experts 2, 1, 0.
    let keys = (0..<16).map { UInt64(15 - $0) }
    _ = try Self.runStreamedBatched(activation: .silu, expertSortKeys: keys)
  }

  /// The real streamed shape: an expert's range can exceed one 8-row
  /// m-block (16 rows here, two full blocks), and a 32-pair microbatch can
  /// hold two experts' ranges. The base test only ever had ≤2 rows/expert.
  @Test func streamedBatchedSiluSkewedMicrobatch() throws {
    var pairs: [PrefillTokenExpertPair] = []
    for token in 0..<16 {
      for rank in 0..<8 {
        pairs.append(Self.pair(token: UInt32(token), expert: UInt32(rank),
                               rank: UInt32(rank)))
      }
    }
    _ = try Self.runStreamedBatched(activation: .silu,
                                    customPairs: pairs,
                                    microbatchRows: 32)
  }

  @Test func int3BatchedMatchesReferenceAcrossPartialMicrobatch() throws {
    _ = try Self.runStreamedBatched(activation: .gelu, expertBits: 3)
  }

  @Test func int3BatchedSiluMatchesReferenceAcrossPartialMicrobatch() throws {
    // The Qwen 3.6 routed-expert activation on 3-bit weights (24-bit
    // triplet packing, the experiment's shipping shape).
    _ = try Self.runStreamedBatched(activation: .silu, expertBits: 3)
  }

  @Test func int2BatchedSiluMatchesReferenceAcrossPartialMicrobatch() throws {
    _ = try Self.runStreamedBatched(activation: .silu, expertBits: 2)
  }

  @Test func int2BatchedRealisticDimsMatchesReference() throws {
    _ = try Self.runStreamedBatched(activation: .silu, expertBits: 2,
                                    dimension: 512, intermediate: 512)
  }

  @Test func int3BatchedRealisticDimsMatchesReference() throws {
    // Multi-group rows (8 groups of 64): the small-dims int3 tests used one
    // group per row, which is how a group-striding bug escapes them.
    _ = try Self.runStreamedBatched(activation: .silu, expertBits: 3,
                                    dimension: 512, intermediate: 512)
  }

}
