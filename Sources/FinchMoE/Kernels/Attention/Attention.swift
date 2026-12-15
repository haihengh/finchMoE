import Foundation
import Metal


struct AttentionSplitGeometry: Sendable, Equatable {
    let effectiveLength: Int
    let numChunks: Int
    let chunkLength: Int
    let partialThreadgroups: Int
    let useSWAGroupedPartial: Bool
}


/// Swift wrapper for sliding-window and full-causal decode attention.
///
/// The kernels assume a single decoded query token (`M_q = 1`) and a
/// contiguous KV cache of length `seqLen`. The MPP-tensor-core prefill path
/// (`M_q > 1`) is separate.
///
/// Buffer contracts (FP16 throughout):
///   - `q`   : `[numQHeads, headDim]`
///   - `k`   : `[seqLen, numKVHeads, headDim]`
///   - `v`   : same shape as `k`. Full-layer K and V must remain distinct after
///             their separate per-head normalization and RoPE paths.
///   - `out` : `[numQHeads, headDim]`
/// The int8 K/V timelines an attention pass reads instead of fp16.
///
/// `values` are int8 rows and `scales` one fp16 scale per 64-element block,
/// both laid out per token exactly as `KVCacheManager.int8Target` writes them.
struct AttentionInt8KV {
    let keyValues: MTLBuffer
    let keyScales: MTLBuffer
    let valueValues: MTLBuffer
    let valueScales: MTLBuffer
}

final class Attention {
    private let ctx: MetalContext
    private let psoPartial: MTLComputePipelineState
    private let psoGQAPartial: MTLComputePipelineState
    private let psoCombine: MTLComputePipelineState
    /// QSA sparse partial — walks an explicit cell list instead of a range.
    private let psoCellsPartial: MTLComputePipelineState
    private let psoPartialSWA: MTLComputePipelineState
    private let psoPartialFull: MTLComputePipelineState
    private let psoGQAPartialSWA: MTLComputePipelineState
    private let psoGQAPartialSWAChunks16: MTLComputePipelineState
    private let psoPartialFullChunks16: MTLComputePipelineState
    private let psoCombineSWA: MTLComputePipelineState
    private let psoCombineFull: MTLComputePipelineState
    private let psoCombineSWAChunks16: MTLComputePipelineState
    private let psoCombineFullChunks16: MTLComputePipelineState

    /// Mirrors `kAttnThreads` in `attention.metal`. The kernel was authored
    /// with a hardcoded 256-thread group so its threadgroup-memory scratch
    /// (q_smem[512] + reduce[8] + bcast) sizes are correct.
    static let threadsPerGroup: Int = 256

    /// Project ceilings for the split-KV partial scratch. `kAttnMaxHeadDim` in
    /// attention.metal is 512; `maxChunks` bounds the split factor and
    /// therefore the scratch size (32·64·512 FP32 ≈ 4 MB).
    ///
    /// 16 Q heads was the 3.6/Gemma4 ceiling; Qwen 3.8 has 24, which is why
    /// this is 32. The kernels index the scratch by the *runtime* geometry
    /// (`[num_q_heads * num_chunks * head_dim]`), so these are projections that
    /// must cover the model, not layouts the kernel assumes — under-sizing them
    /// is caught by the precondition rather than silently corrupting.
    static let maxQHeads = 32
    static let maxHeadDim = 512
    static let maxChunks = 64
    /// Full attention uses 16 base chunks by default.
    private static let defaultFullChunks = 16
    private static let defaultGQASWAChunks = 8

    // Partial state written by pass 1, read by pass 2. One shared allocation:
    // attention runs once per layer, serially, and pass 2 hazard-tracks pass 1
    // within the same command buffer — no race (mirrors MoE.routerLogits).
    private let mPartial: MTLBuffer
    private let dPartial: MTLBuffer
    private let oPartial: MTLBuffer

    init(context: MetalContext) throws {
        self.ctx = context
        self.psoPartial = try context.pipeline("attention_decode_partial")
        self.psoGQAPartial = try context.pipeline("attention_decode_gqa_swa_partial")
        self.psoCombine = try context.pipeline("attention_decode_combine")
        self.psoCellsPartial = try context.pipeline("attention_decode_cells_partial")
        self.psoPartialSWA = try Self.specializedPipeline(context,
                                                          "attention_decode_partial",
                                                          headDim: 256,
                                                          numQHeads: 16,
                                                          numKVHeads: 8)
        self.psoPartialFull = try Self.specializedPipeline(context,
                                                           "attention_decode_partial",
                                                           headDim: 512,
                                                           numQHeads: 16,
                                                           numKVHeads: 2)
        self.psoGQAPartialSWA = try Self.specializedPipeline(context,
                                                             "attention_decode_gqa_swa_partial",
                                                             headDim: 256,
                                                             numQHeads: 16,
                                                             numKVHeads: 8)
        self.psoGQAPartialSWAChunks16 = try Self.specializedPipeline(context,
                                                                     "attention_decode_gqa_swa_partial",
                                                                     headDim: 256,
                                                                     numQHeads: 16,
                                                                     numKVHeads: 8,
                                                                     numChunks: 16)
        self.psoPartialFullChunks16 = try Self.specializedPipeline(context,
                                                                   "attention_decode_partial",
                                                                   headDim: 512,
                                                                   numQHeads: 16,
                                                                   numKVHeads: 2,
                                                                   numChunks: 16)
        self.psoCombineSWA = try Self.specializedPipeline(context,
                                                          "attention_decode_combine",
                                                          headDim: 256,
                                                          numQHeads: 16,
                                                          numKVHeads: 8)
        self.psoCombineFull = try Self.specializedPipeline(context,
                                                           "attention_decode_combine",
                                                           headDim: 512,
                                                           numQHeads: 16,
                                                           numKVHeads: 2)
        self.psoCombineSWAChunks16 = try Self.specializedPipeline(context,
                                                                  "attention_decode_combine",
                                                                  headDim: 256,
                                                                  numQHeads: 16,
                                                                  numKVHeads: 8,
                                                                  numChunks: 16)
        self.psoCombineFullChunks16 = try Self.specializedPipeline(context,
                                                                   "attention_decode_combine",
                                                                   headDim: 512,
                                                                   numQHeads: 16,
                                                                   numKVHeads: 2,
                                                                   numChunks: 16)
        let md = Self.maxQHeads * Self.maxChunks
        guard let m = context.device.makeBuffer(length: md * MemoryLayout<Float>.size,
                                                options: .storageModeShared),
	              let d = context.device.makeBuffer(length: md * MemoryLayout<Float>.size,
	                                                options: .storageModeShared),
	              let o = context.device.makeBuffer(length: md * Self.maxHeadDim * MemoryLayout<Float>.size,
	                                                options: .storageModeShared) else {
            throw MetalError.missingFunction("attention split-KV scratch")
        }
        self.mPartial = m; self.dPartial = d; self.oPartial = o
    }

    /// Number of K/V chunks for a range of `effLen` positions — the split
    /// factor used by the production split path.
    static func chunkCount(effLen: Int, preferGQASWA: Bool = false) -> Int {
        let eff = max(1, effLen)
        let defaultChunks = preferGQASWA ? defaultGQASWAChunks : defaultFullChunks
        return max(1, min(defaultChunks, min(maxChunks, eff)))
    }

    static func splitGeometry(numQHeads: UInt32,
                                     numKVHeads: UInt32,
                                     seqLen: UInt32,
                                     kvStart: UInt32,
                                     preferGQASWA: Bool) -> AttentionSplitGeometry {
        let qPerKV = Int(numQHeads / numKVHeads)
        let useSWAGQAPartial = preferGQASWA && qPerKV <= 2
        let effectiveLength = Int(seqLen) - Int(kvStart)
        let baseChunks = Self.chunkCount(effLen: effectiveLength,
                                         preferGQASWA: useSWAGQAPartial)
        let numChunks = useSWAGQAPartial
            ? max(baseChunks, min(Self.maxChunks, baseChunks * qPerKV))
            : baseChunks
        let chunkLength = (max(1, effectiveLength) + numChunks - 1) / numChunks
        let partialHeadGroups = useSWAGQAPartial ? Int(numKVHeads) : Int(numQHeads)
        return AttentionSplitGeometry(effectiveLength: effectiveLength,
                                      numChunks: numChunks,
                                      chunkLength: chunkLength,
                                      partialThreadgroups: partialHeadGroups * numChunks,
                                      useSWAGroupedPartial: useSWAGQAPartial)
    }


    /// Sliding-window attention. `window` caps the K/V positions to the most
    /// recent `window` entries (`[max(0, seqLen-window), seqLen)`).
    /// `scale` defaults to `rsqrt(head_dim)` for generic callers;
    /// Gemma 4 callers pass 1.0 because the model's configured attention scale
    /// is 1.0.
    func encodeSWA(commandBuffer: MTLCommandBuffer,
                          q: MTLBuffer, qOffset: Int = 0,
                          k: MTLBuffer, kOffset: Int = 0,
                          v: MTLBuffer, vOffset: Int = 0,
                          out: MTLBuffer, outOffset: Int = 0,
                          headDim: UInt32,
                          numQHeads: UInt32,
                          numKVHeads: UInt32,
                          seqLen: UInt32,
                          window: UInt32,
                          scale: Float? = nil,
                          ringCapacity: UInt32 = 0) {
        precondition(numQHeads % numKVHeads == 0,
                     "numQHeads must be a multiple of numKVHeads for GQA")
        precondition(headDim <= 512,
                     "head_dim must be <= 512 (kernel scratch is sized for the full-attn case)")
        let sc = scale ?? Self.defaultScale(headDim: headDim)
        let kvStart = seqLen > window ? seqLen - window : 0

        encodeSplit(commandBuffer: commandBuffer,
                    q: q, qOffset: qOffset, k: k, kOffset: kOffset,
                    v: v, vOffset: vOffset, out: out, outOffset: outOffset,
                    headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
                    seqLen: seqLen, kvStart: kvStart, scale: sc,
                    preferGQASWA: true,
                    ringCapacity: ringCapacity)
    }

    /// Full attention. Gemma 4 reuses the raw K projection as raw V input, but
    /// separate normalization and RoPE make the cache streams distinct here.
    /// `scale` mirrors `encodeSWA`.
    func encodeFull(commandBuffer: MTLCommandBuffer,
                           q: MTLBuffer, qOffset: Int = 0,
                           k: MTLBuffer, kOffset: Int = 0,
                           v: MTLBuffer, vOffset: Int = 0,
                           out: MTLBuffer, outOffset: Int = 0,
                           headDim: UInt32,
                           numQHeads: UInt32,
                           numKVHeads: UInt32,
                           seqLen: UInt32,
                           scale: Float? = nil,
                           int8: AttentionInt8KV? = nil) {
        precondition(numQHeads % numKVHeads == 0,
                     "numQHeads must be a multiple of numKVHeads for GQA")
        precondition(headDim <= 512,
                     "head_dim must be <= 512 (kernel scratch is sized for the full-attn case)")
        precondition(seqLen > 0, "full attention requires at least one KV position")
        if int8 != nil {
            precondition(headDim % 64 == 0,
                         "int8 KV storage needs a head_dim that is a whole number of 64-element blocks")
        }
        let sc = scale ?? Self.defaultScale(headDim: headDim)


        encodeSplit(commandBuffer: commandBuffer,
                    q: q, qOffset: qOffset, k: k, kOffset: kOffset,
                    v: v, vOffset: vOffset, out: out, outOffset: outOffset,
                    headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
                    seqLen: seqLen, kvStart: 0, scale: sc,
                    preferGQASWA: false, int8: int8)
    }

    /// Full attention restricted to an explicit ascending list of K/V cells —
    /// the attention body under QSA's indexer mask.
    ///
    /// `encodeFull` attends to the dense range `[0, seqLen)`; this attends to
    /// exactly the cells in `cells[0..<nCells)`, which the indexer selected.
    /// Cells outside the list are absent from the running softmax maximum, so
    /// they contribute no probability mass — the mask is applied by omission.
    /// That is the engine's stand-in for llama's `-INF`-filled `kq_mask`,
    /// which this runtime has no room for: a dense mask would be `[n_kv]` of
    /// FP16, but only the attention body can apply it, and it is written
    /// per query row.
    ///
    /// Pass 1 splits over the LIST (chunk c owns list entries
    /// `[c·chunk_len, min((c+1)·chunk_len, n_cells))`), so pass 2 is the same
    /// `attention_decode_combine` the dense path uses and nothing about the
    /// merge narrows. The two paths share `chunkCount`, so a cell list of
    /// `0..<n` with `nCells == seqLen` reproduces `encodeFull` instruction for
    /// instruction (the partials are identical, hence the output is too).
    ///
    /// `cells` must be ascending; the kernel does not require it, but the
    /// chunk split only partitions the list if it is, and out-of-order entries
    /// would put different cells in different chunks between runs.
    func encodeFullCells(commandBuffer: MTLCommandBuffer,
                         q: MTLBuffer, qOffset: Int = 0,
                         k: MTLBuffer, kOffset: Int = 0,
                         v: MTLBuffer, vOffset: Int = 0,
                         cells: MTLBuffer, cellsOffset: Int = 0,
                         out: MTLBuffer, outOffset: Int = 0,
                         headDim: UInt32,
                         numQHeads: UInt32,
                         numKVHeads: UInt32,
                         nCells: UInt32,
                         scale: Float? = nil,
                         int8: AttentionInt8KV? = nil) {
        precondition(numQHeads % numKVHeads == 0,
                     "numQHeads must be a multiple of numKVHeads for GQA")
        precondition(headDim <= 512,
                     "head_dim must be <= 512 (kernel scratch is sized for the full-attn case)")
        precondition(Int(numQHeads) <= Self.maxQHeads,
                     "numQHeads \(numQHeads) exceeds split-KV scratch (max \(Self.maxQHeads))")
        precondition(Int(headDim) <= Self.maxHeadDim,
                     "head_dim \(headDim) exceeds split-KV scratch (max \(Self.maxHeadDim))")
        precondition(nCells > 0, "sparse full attention needs at least one selected cell")
        let sc = scale ?? Self.defaultScale(headDim: headDim)

        let nChunks = Self.chunkCount(effLen: Int(nCells))
        let chunkLen = (Int(nCells) + nChunks - 1) / nChunks
        let cellsPSO = int8 == nil
            ? psoCellsPartial
            : Self.int8CellsPipeline(ctx,
                                     headDim: headDim,
                                     numQHeads: numQHeads,
                                     numKVHeads: numKVHeads,
                                     numChunks: nChunks)

        guard let p1 = commandBuffer.makeComputeCommandEncoder() else { return }
        p1.setComputePipelineState(cellsPSO)
        p1.setBuffer(q,     offset: qOffset,     index: 0)
        p1.setBuffer(k,     offset: kOffset,     index: 1)
        p1.setBuffer(v,     offset: vOffset,     index: 2)
        p1.setBuffer(mPartial, offset: 0, index: 3)
        p1.setBuffer(dPartial, offset: 0, index: 4)
        p1.setBuffer(oPartial, offset: 0, index: 5)
        p1.setBuffer(cells, offset: cellsOffset, index: 6)
        var hd = headDim, nq = numQHeads, nkv = numKVHeads
        var nc = UInt32(nCells), cl = UInt32(chunkLen), nch = UInt32(nChunks)
        var scv = sc
        p1.setBytes(&hd,   length: MemoryLayout<UInt32>.size, index: 7)
        p1.setBytes(&nq,   length: MemoryLayout<UInt32>.size, index: 8)
        p1.setBytes(&nkv,  length: MemoryLayout<UInt32>.size, index: 9)
        p1.setBytes(&nc,   length: MemoryLayout<UInt32>.size, index: 10)
        p1.setBytes(&cl,   length: MemoryLayout<UInt32>.size, index: 11)
        p1.setBytes(&nch,  length: MemoryLayout<UInt32>.size, index: 12)
        p1.setBytes(&scv,  length: MemoryLayout<Float>.size,  index: 13)
        p1.setBuffer(int8?.keyValues ?? k, offset: 0, index: 14)
        p1.setBuffer(int8?.keyScales ?? k, offset: 0, index: 15)
        p1.setBuffer(int8?.valueValues ?? v, offset: 0, index: 16)
        p1.setBuffer(int8?.valueScales ?? v, offset: 0, index: 17)
        let tgWidth = min(Self.threadsPerGroup,
                          Int(psoCellsPartial.maxTotalThreadsPerThreadgroup))
        p1.dispatchThreadgroups(
            MTLSize(width: Int(numQHeads) * nChunks, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
        p1.endEncoding()

        guard let p2 = commandBuffer.makeComputeCommandEncoder() else { return }
        let combinePSO = combinePipeline(headDim: headDim,
                                         numQHeads: numQHeads,
                                         numKVHeads: numKVHeads,
                                         numChunks: nChunks)
        p2.setComputePipelineState(combinePSO)
        p2.setBuffer(mPartial, offset: 0, index: 0)
        p2.setBuffer(dPartial, offset: 0, index: 1)
        p2.setBuffer(oPartial, offset: 0, index: 2)
        p2.setBuffer(out, offset: outOffset, index: 3)
        var hd2 = headDim, nc2 = UInt32(nChunks)
        p2.setBytes(&hd2, length: MemoryLayout<UInt32>.size, index: 4)
        p2.setBytes(&nc2, length: MemoryLayout<UInt32>.size, index: 5)
        let combineTGWidth = min(Self.threadsPerGroup,
                                 Int(combinePSO.maxTotalThreadsPerThreadgroup))
        p2.dispatchThreadgroups(MTLSize(width: Int(numQHeads), height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: combineTGWidth,
                                                               height: 1, depth: 1))
        p2.endEncoding()
    }


    /// Row-batched counterparts of `encodeFull` / `encodeFullCells` for the
    /// chunked prefill: one pass-1 dispatch and one pass-2 dispatch for a
    /// group of rows, instead of two per row.
    ///
    /// The per-threadgroup math is the decode kernels' (same body, same
    /// accumulation order), so a batch is bit-identical to the per-row
    /// dispatches it replaces. The caller groups rows by `numChunks` — the
    /// split geometry is a function of the row's sequence length — and passes
    /// the group's first row's sequence base. The partials go to the caller's
    /// scratch at `[row][head][chunk]`, so the group needs
    /// `rows · numQHeads · numChunks` floats (and `· head_dim` for the output
    /// partials). `Attention.rowBatchMaxChunks` bounds that count for sizing.
    ///
    /// `q` and `out` point at the group's first row; rows are the compacted
    /// `[row][numQHeads][headDim]` layout the prefill epilogue writes.
    func encodeFullRows(commandBuffer: MTLCommandBuffer,
                        q: MTLBuffer, qOffset: Int = 0,
                        k: MTLBuffer, v: MTLBuffer,
                        out: MTLBuffer, outOffset: Int = 0,
                        rows: Int, seqBase: UInt32,
                        mPartial: MTLBuffer, dPartial: MTLBuffer,
                        oPartial: MTLBuffer,
                        headDim: UInt32, numQHeads: UInt32, numKVHeads: UInt32,
                        numChunks: Int, scale: Float? = nil) {
        precondition(rows > 0, "a row batch needs at least one row")
        precondition(numQHeads % numKVHeads == 0,
                     "numQHeads must be a multiple of numKVHeads for GQA")
        precondition(Int(numQHeads) <= Self.maxQHeads && Int(headDim) <= Self.maxHeadDim,
                     "row batch exceeds the split-KV scratch ceilings")
        precondition((1...Self.maxChunks).contains(numChunks),
                     "row batch chunk count \(numChunks) outside 1...\(Self.maxChunks)")
        let pso = batchPipeline("attention_decode_partial_rows")
        let sc = scale ?? Self.defaultScale(headDim: headDim)
        let tgWidth = min(Self.threadsPerGroup, Int(pso.maxTotalThreadsPerThreadgroup))

        guard let p1 = commandBuffer.makeComputeCommandEncoder() else { return }
        p1.setComputePipelineState(pso)
        p1.setBuffer(q, offset: qOffset, index: 0)
        p1.setBuffer(k, offset: 0, index: 1)
        p1.setBuffer(v, offset: 0, index: 2)
        p1.setBuffer(mPartial, offset: 0, index: 3)
        p1.setBuffer(dPartial, offset: 0, index: 4)
        p1.setBuffer(oPartial, offset: 0, index: 5)
        var hd = headDim, nq = numQHeads, nkv = numKVHeads
        var sb = seqBase, nc = UInt32(numChunks), scv = sc
        p1.setBytes(&hd,  length: MemoryLayout<UInt32>.size, index: 6)
        p1.setBytes(&nq,  length: MemoryLayout<UInt32>.size, index: 7)
        p1.setBytes(&nkv, length: MemoryLayout<UInt32>.size, index: 8)
        p1.setBytes(&sb,  length: MemoryLayout<UInt32>.size, index: 9)
        p1.setBytes(&nc,  length: MemoryLayout<UInt32>.size, index: 10)
        p1.setBytes(&scv, length: MemoryLayout<Float>.size,  index: 11)
        p1.dispatchThreadgroups(
            MTLSize(width: rows * Int(numQHeads) * numChunks, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
        // Same diagnostic barrier the per-row path offers — the batch scratch
        // is one buffer shared by every row group, so this is the region the
        // long-prefill nondeterminism note points at.
        if Self.explicitSplitBarrier {
            p1.memoryBarrier(scope: .buffers)
        }
        p1.endEncoding()

        encodeBatchCombine(commandBuffer: commandBuffer,
                           out: out, outOffset: outOffset,
                           rows: rows, mPartial: mPartial, dPartial: dPartial,
                           oPartial: oPartial, headDim: headDim,
                           numQHeads: numQHeads, numChunks: numChunks)
    }

    /// Row-batched cells attention. All rows in the group share one cell-list
    /// width `nCells` (a row past the selection width fills it exactly) and
    /// `numChunks = chunkCount(nCells)`, so only the list base and the row's
    /// Q/output slices vary. `cells` points at the group's first row.
    func encodeFullCellsRows(commandBuffer: MTLCommandBuffer,
                             q: MTLBuffer, qOffset: Int = 0,
                             k: MTLBuffer, v: MTLBuffer,
                             cells: MTLBuffer, cellsOffset: Int = 0,
                             nCells: UInt32,
                             out: MTLBuffer, outOffset: Int = 0,
                             rows: Int,
                             mPartial: MTLBuffer, dPartial: MTLBuffer,
                             oPartial: MTLBuffer,
                             headDim: UInt32, numQHeads: UInt32, numKVHeads: UInt32,
                             numChunks: Int, scale: Float? = nil) {
        precondition(rows > 0, "a row batch needs at least one row")
        precondition(nCells > 0, "sparse full attention needs at least one selected cell")
        precondition(numQHeads % numKVHeads == 0,
                     "numQHeads must be a multiple of numKVHeads for GQA")
        precondition(Int(numQHeads) <= Self.maxQHeads && Int(headDim) <= Self.maxHeadDim,
                     "row batch exceeds the split-KV scratch ceilings")
        precondition((1...Self.maxChunks).contains(numChunks),
                     "row batch chunk count \(numChunks) outside 1...\(Self.maxChunks)")
        let pso = batchPipeline("attention_decode_cells_partial_rows")
        let sc = scale ?? Self.defaultScale(headDim: headDim)
        let tgWidth = min(Self.threadsPerGroup, Int(pso.maxTotalThreadsPerThreadgroup))

        guard let p1 = commandBuffer.makeComputeCommandEncoder() else { return }
        p1.setComputePipelineState(pso)
        p1.setBuffer(q, offset: qOffset, index: 0)
        p1.setBuffer(k, offset: 0, index: 1)
        p1.setBuffer(v, offset: 0, index: 2)
        p1.setBuffer(mPartial, offset: 0, index: 3)
        p1.setBuffer(dPartial, offset: 0, index: 4)
        p1.setBuffer(oPartial, offset: 0, index: 5)
        p1.setBuffer(cells, offset: cellsOffset, index: 6)
        var hd = headDim, nq = numQHeads, nkv = numKVHeads
        var ncl = nCells, nc = UInt32(numChunks), scv = sc
        p1.setBytes(&hd,  length: MemoryLayout<UInt32>.size, index: 7)
        p1.setBytes(&nq,  length: MemoryLayout<UInt32>.size, index: 8)
        p1.setBytes(&nkv, length: MemoryLayout<UInt32>.size, index: 9)
        p1.setBytes(&ncl, length: MemoryLayout<UInt32>.size, index: 10)
        p1.setBytes(&nc,  length: MemoryLayout<UInt32>.size, index: 11)
        p1.setBytes(&scv, length: MemoryLayout<Float>.size,  index: 12)
        p1.dispatchThreadgroups(
            MTLSize(width: rows * Int(numQHeads) * numChunks, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
        if Self.explicitSplitBarrier {
            p1.memoryBarrier(scope: .buffers)
        }
        p1.endEncoding()

        encodeBatchCombine(commandBuffer: commandBuffer,
                           out: out, outOffset: outOffset,
                           rows: rows, mPartial: mPartial, dPartial: dPartial,
                           oPartial: oPartial, headDim: headDim,
                           numQHeads: numQHeads, numChunks: numChunks)
    }

    private func encodeBatchCombine(commandBuffer: MTLCommandBuffer,
                                    out: MTLBuffer, outOffset: Int,
                                    rows: Int,
                                    mPartial: MTLBuffer, dPartial: MTLBuffer,
                                    oPartial: MTLBuffer,
                                    headDim: UInt32, numQHeads: UInt32,
                                    numChunks: Int) {
        let pso = batchPipeline("attention_decode_combine_rows")
        guard let p2 = commandBuffer.makeComputeCommandEncoder() else { return }
        p2.setComputePipelineState(pso)
        p2.setBuffer(mPartial, offset: 0, index: 0)
        p2.setBuffer(dPartial, offset: 0, index: 1)
        p2.setBuffer(oPartial, offset: 0, index: 2)
        p2.setBuffer(out, offset: outOffset, index: 3)
        var hd = headDim, nc = UInt32(numChunks), nq = numQHeads
        p2.setBytes(&hd, length: MemoryLayout<UInt32>.size, index: 4)
        p2.setBytes(&nc, length: MemoryLayout<UInt32>.size, index: 5)
        p2.setBytes(&nq, length: MemoryLayout<UInt32>.size, index: 6)
        let tgWidth = min(Self.threadsPerGroup, Int(pso.maxTotalThreadsPerThreadgroup))
        p2.dispatchThreadgroups(
            MTLSize(width: rows * Int(numQHeads), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
        p2.endEncoding()
    }

    /// The row-batch kernels need no function constants: their geometry is the
    /// runtime-argument path `attn_fc_*` already takes for the Qwen 3.8 prefill
    /// (`psoPartial`/`psoCombine` are unspecialized for that geometry too),
    /// so one pipeline per kernel serves every chunk count.
    private func batchPipeline(_ name: String) -> MTLComputePipelineState {
        do {
            return try ctx.pipeline(name)
        } catch {
            preconditionFailure("failed to build \(name): \(error)")
        }
    }

    /// How many rows one batched attention dispatch covers. `FQ_ATTN_ROW_BATCH`
    /// overrides it; 0 restores the per-row split (the A/B control). Bounded
    /// by the prefill scratch's row batch: 256 rows is 64–96 MiB of partials on
    /// Qwen 3.8/Qwen 4, and the caller tiles a longer chunk into batches of it.
    static let rowBatchRows: Int = {
        let raw = ProcessInfo.processInfo.environment["FQ_ATTN_ROW_BATCH"]
        let parsed = raw.flatMap(Int.init) ?? 256
        return max(0, parsed)
    }()

    /// The largest chunk split a batched row can have: `chunkCount`'s ceiling
    /// for full attention. The batch scratch is sized from it.
    static var rowBatchMaxChunks: Int { defaultFullChunks }

    /// Two-pass split-KV (Flash-Decoding) dispatch shared by SWA and full
    /// attention — they differ only by `kvStart`. Pass 1 fans the head's
    /// `[kvStart, seqLen)` range across `chunkCount` threadgroups per head;
    /// pass 2 merges the partials. Both encoders go on the same command buffer
    /// so pass 2 hazard-tracks the partial scratch written by pass 1.
    private func encodeSplit(commandBuffer: MTLCommandBuffer,
                             q: MTLBuffer, qOffset: Int,
                             k: MTLBuffer, kOffset: Int,
                             v: MTLBuffer, vOffset: Int,
                             out: MTLBuffer, outOffset: Int,
                             headDim: UInt32, numQHeads: UInt32, numKVHeads: UInt32,
                             seqLen: UInt32, kvStart: UInt32, scale: Float,
                             preferGQASWA: Bool,
                             ringCapacity: UInt32 = 0,
                             int8: AttentionInt8KV? = nil) {
        precondition(Int(numQHeads) <= Self.maxQHeads,
                     "numQHeads \(numQHeads) exceeds split-KV scratch (max \(Self.maxQHeads))")
        precondition(Int(headDim) <= Self.maxHeadDim,
                     "head_dim \(headDim) exceeds split-KV scratch (max \(Self.maxHeadDim))")
        precondition(ringCapacity == 0 || preferGQASWA,
                     "FP16 KV ring is only valid for SWA attention")
        let geometry = Self.splitGeometry(numQHeads: numQHeads,
                                          numKVHeads: numKVHeads,
                                          seqLen: seqLen,
                                          kvStart: kvStart,
                                          preferGQASWA: preferGQASWA)
        let useSWAGQAPartial = geometry.useSWAGroupedPartial
        let nChunks = geometry.numChunks
        let chunkLen = geometry.chunkLength
        let partialPSO: MTLComputePipelineState
        if int8 != nil {
            precondition(ringCapacity == 0 && !useSWAGQAPartial,
                         "int8 KV storage is only available on the dense full-attention path")
            partialPSO = Self.int8PartialPipeline(ctx,
                                                  headDim: headDim,
                                                  numQHeads: numQHeads,
                                                  numKVHeads: numKVHeads,
                                                  numChunks: nChunks)
        } else {
            partialPSO = partialPipeline(headDim: headDim,
                                         numQHeads: numQHeads,
                                         numKVHeads: numKVHeads,
                                         numChunks: nChunks,
                                         useGQAPartial: useSWAGQAPartial,
                                         ringCapacity: ringCapacity)
        }
        let tgWidth = min(Self.threadsPerGroup, Int(partialPSO.maxTotalThreadsPerThreadgroup))

        guard let p1 = commandBuffer.makeComputeCommandEncoder() else { return }
        p1.setComputePipelineState(partialPSO)
        p1.setBuffer(q, offset: qOffset, index: 0)
        p1.setBuffer(k, offset: kOffset, index: 1)
        p1.setBuffer(v, offset: vOffset, index: 2)
        p1.setBuffer(mPartial, offset: 0, index: 3)
        p1.setBuffer(dPartial, offset: 0, index: 4)
        p1.setBuffer(oPartial, offset: 0, index: 5)
        var hd = headDim, nq = numQHeads, nkv = numKVHeads, sl = seqLen, ks = kvStart
        var cl = UInt32(chunkLen), nc = UInt32(nChunks), sc = scale
        p1.setBytes(&hd,  length: MemoryLayout<UInt32>.size, index: 6)
        p1.setBytes(&nq,  length: MemoryLayout<UInt32>.size, index: 7)
        p1.setBytes(&nkv, length: MemoryLayout<UInt32>.size, index: 8)
        p1.setBytes(&sl,  length: MemoryLayout<UInt32>.size, index: 9)
        p1.setBytes(&ks,  length: MemoryLayout<UInt32>.size, index: 10)
        p1.setBytes(&cl,  length: MemoryLayout<UInt32>.size, index: 11)
        p1.setBytes(&nc,  length: MemoryLayout<UInt32>.size, index: 12)
        p1.setBytes(&sc,  length: MemoryLayout<Float>.size,  index: 13)
        // Bound unconditionally: the fp16 specialization folds these reads
        // away, but a declared parameter still has to name a buffer.
        p1.setBuffer(int8?.keyValues ?? k, offset: 0, index: 14)
        p1.setBuffer(int8?.keyScales ?? k, offset: 0, index: 15)
        p1.setBuffer(int8?.valueValues ?? v, offset: 0, index: 16)
        p1.setBuffer(int8?.valueScales ?? v, offset: 0, index: 17)
        let partialGroups = geometry.partialThreadgroups
        p1.dispatchThreadgroups(MTLSize(width: partialGroups, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
        // `FQ_ATTN_BARRIER=1`: an explicit buffer barrier between the split's
        // two passes. These buffers are `makeBuffer`-allocated and therefore
        // hazard-tracked, so by the documentation this is redundant — which is
        // exactly why it is the experiment: the second long-prefill
        // non-reproducibility shows one row of one layer's attention output
        // differing with every input the map hashes bit-identical, and the one
        // thing it cannot see is the scratch these two passes share across rows
        // and layers. If the divergence stops under this barrier, the ordering
        // was the mechanism and the tracking was not covering it.
        if Self.explicitSplitBarrier {
            p1.memoryBarrier(scope: .buffers)
        }
        p1.endEncoding()

        guard let p2 = commandBuffer.makeComputeCommandEncoder() else { return }
        let combinePSO = combinePipeline(headDim: headDim,
                                         numQHeads: numQHeads,
                                         numKVHeads: numKVHeads,
                                         numChunks: nChunks)
        p2.setComputePipelineState(combinePSO)
        p2.setBuffer(mPartial, offset: 0, index: 0)
        p2.setBuffer(dPartial, offset: 0, index: 1)
        p2.setBuffer(oPartial, offset: 0, index: 2)
        p2.setBuffer(out, offset: outOffset, index: 3)
        var hd2 = headDim, nc2 = UInt32(nChunks)
        p2.setBytes(&hd2, length: MemoryLayout<UInt32>.size, index: 4)
        p2.setBytes(&nc2, length: MemoryLayout<UInt32>.size, index: 5)
        let combineTGWidth = min(Self.threadsPerGroup,
                                 Int(combinePSO.maxTotalThreadsPerThreadgroup))
        p2.dispatchThreadgroups(MTLSize(width: Int(numQHeads), height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: combineTGWidth, height: 1, depth: 1))
        p2.endEncoding()
    }

    /// The split-KV accumulator scratch, for the prefill row-fingerprint
    /// instrument only. These are the one set of buffers in the attention path
    /// that no stage hashes — everything the split's kernels *read* is
    /// fingerprinted, and this is what they write and re-read between their two
    /// passes, shared by every row of every layer. Exposed so a divergence can
    /// be asked whether it came from here rather than argued about.
    var splitScratchForDiagnostics: (m: MTLBuffer, d: MTLBuffer, o: MTLBuffer) {
        (mPartial, dPartial, oPartial)
    }

    /// Whether to put an explicit buffer barrier between the split-KV passes.
    /// Diagnostic: `FQ_ATTN_BARRIER=1`. Off by default, because the scratch is
    /// hazard-tracked and the barrier should be redundant — see the experiment
    /// note at its use in `encodeSplit`.
    static let explicitSplitBarrier =
        ProcessInfo.processInfo.environment["FQ_ATTN_BARRIER"] == "1"

    /// `1 / sqrt(head_dim)` — the classic transformer scaling. Used as the
    /// default for non-Gemma callers (and for the existing tests that pre-date
    /// the runtime scale arg).
    static func defaultScale(headDim: UInt32) -> Float {
        Float(1.0) / Float(headDim).squareRoot()
    }

    private static func specializedPipeline(_ context: MetalContext,
                                            _ name: String,
                                            headDim: UInt32,
                                            numQHeads: UInt32,
                                            numKVHeads: UInt32,
                                            numChunks: UInt32? = nil,
                                            ringCapacity: UInt32? = nil,
                                            int8: Bool = false) throws -> MTLComputePipelineState {
        var constants = [
            MetalFunctionConstant(index: 60, value: .uint32(headDim)),
            MetalFunctionConstant(index: 61, value: .uint32(numQHeads)),
            MetalFunctionConstant(index: 62, value: .uint32(numKVHeads)),
            MetalFunctionConstant(index: 63, value: .bool(true)),
        ]
        if let numChunks {
            constants.append(MetalFunctionConstant(index: 65, value: .uint32(numChunks)))
        }
        if let ringCapacity {
            constants.append(MetalFunctionConstant(index: 69, value: .uint32(ringCapacity)))
        }
        if int8 {
            constants.append(MetalFunctionConstant(index: 74, value: .bool(true)))
        }
        return try context.pipeline(name, constants: constants)
    }

    /// The int8 specializations of the two decode partials. Built on demand
    /// (they are cached by `MetalContext`) because the chunk count varies with
    /// context length.
    private static func int8PartialPipeline(_ context: MetalContext,
                                            headDim: UInt32,
                                            numQHeads: UInt32,
                                            numKVHeads: UInt32,
                                            numChunks: Int) -> MTLComputePipelineState {
        do {
            return try specializedPipeline(context,
                                           "attention_decode_partial",
                                           headDim: headDim,
                                           numQHeads: numQHeads,
                                           numKVHeads: numKVHeads,
                                           numChunks: UInt32(numChunks),
                                           int8: true)
        } catch {
            preconditionFailure("failed to build int8 KV decode attention pipeline: \(error)")
        }
    }

    private static func int8CellsPipeline(_ context: MetalContext,
                                          headDim: UInt32,
                                          numQHeads: UInt32,
                                          numKVHeads: UInt32,
                                          numChunks: Int) -> MTLComputePipelineState {
        do {
            return try specializedPipeline(context,
                                           "attention_decode_cells_partial",
                                           headDim: headDim,
                                           numQHeads: numQHeads,
                                           numKVHeads: numKVHeads,
                                           numChunks: UInt32(numChunks),
                                           int8: true)
        } catch {
            preconditionFailure("failed to build int8 KV cells attention pipeline: \(error)")
        }
    }

    private func partialPipeline(headDim: UInt32,
                                 numQHeads: UInt32,
                                 numKVHeads: UInt32,
                                 numChunks: Int,
                                 useGQAPartial: Bool,
                                 ringCapacity: UInt32 = 0) -> MTLComputePipelineState {
        if ringCapacity > 0 {
            let name = useGQAPartial ? "attention_decode_gqa_swa_partial" : "attention_decode_partial"
            let specializedChunks = numChunks == 16 ? Optional(UInt32(numChunks)) : nil
            do {
                return try Self.specializedPipeline(ctx,
                                                    name,
                                                    headDim: headDim,
                                                    numQHeads: numQHeads,
                                                    numKVHeads: numKVHeads,
                                                    numChunks: specializedChunks,
                                                    ringCapacity: ringCapacity)
            } catch {
                preconditionFailure("failed to build FP16 KV ring attention pipeline: \(error)")
            }
        }
        if useGQAPartial && headDim == 256 && numQHeads == 16 && numKVHeads == 8 {
            if numChunks == 16 {
                return psoGQAPartialSWAChunks16
            }
            return psoGQAPartialSWA
        }
        if !useGQAPartial && headDim == 256 && numQHeads == 16 && numKVHeads == 8 {
            return psoPartialSWA
        }
        if !useGQAPartial && headDim == 512 && numQHeads == 16 && numKVHeads == 2 {
            if numChunks == 16 {
                return psoPartialFullChunks16
            }
            return psoPartialFull
        }
        return useGQAPartial ? psoGQAPartial : psoPartial
    }

    private func combinePipeline(headDim: UInt32,
                                 numQHeads: UInt32,
                                 numKVHeads: UInt32,
                                 numChunks: Int) -> MTLComputePipelineState {
        if headDim == 256 && numQHeads == 16 && numKVHeads == 8 {
            return numChunks == 16 ? psoCombineSWAChunks16 : psoCombineSWA
        }
        if headDim == 512 && numQHeads == 16 && numKVHeads == 2 {
            return numChunks == 16 ? psoCombineFullChunks16 : psoCombineFull
        }
        return psoCombine
    }
}
