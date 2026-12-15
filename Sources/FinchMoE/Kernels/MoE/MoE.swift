import Foundation
import Metal

@frozen
public struct MoEExpertOffsets {
    public var gateWOff: UInt32
    public var gateSOff: UInt32
    public var gateBOff: UInt32
    public var upWOff: UInt32
    public var upSOff: UInt32
    public var upBOff: UInt32
    public var downWOff: UInt32
    public var downSOff: UInt32
    public var downBOff: UInt32

    public init(gateWOff: UInt32, gateSOff: UInt32, gateBOff: UInt32,
                upWOff: UInt32, upSOff: UInt32, upBOff: UInt32,
                downWOff: UInt32, downSOff: UInt32, downBOff: UInt32) {
        self.gateWOff = gateWOff
        self.gateSOff = gateSOff
        self.gateBOff = gateBOff
        self.upWOff = upWOff
        self.upSOff = upSOff
        self.upBOff = upBOff
        self.downWOff = downWOff
        self.downSOff = downSOff
        self.downBOff = downBOff
    }
}

final class MoE {
    /// Routed-expert streaming cap (select winners + arg-buffer blob slots).
    /// Keep in lockstep with `kMaxStreamedExperts` in Metal/MoE/moe.metal:
    /// 8 covers Gemma 4 / Qwen 3.6 (top-8); Qwen 3.8 Flash-Next routes
    /// top-10 over 512 experts.
    static let maxStreamedExperts = 10

    private static let realDecodeD: UInt32 = 2816
    private static let realDecodeF: UInt32 = 704
    private static let realDecodeTopK: UInt32 = 8
    private static let realDecodeNumExperts: UInt32 = 128
    private static let realDecodeMoEConstants: [MetalFunctionConstant] = [
        MetalFunctionConstant(index: 0, value: .uint32(realDecodeD)),
        MetalFunctionConstant(index: 1, value: .uint32(realDecodeF)),
        MetalFunctionConstant(index: 2, value: .uint32(realDecodeTopK)),
        MetalFunctionConstant(index: 3, value: .bool(true)),
    ]
    private static let realDecodeRouterConstants: [MetalFunctionConstant] = [
        MetalFunctionConstant(index: 40, value: .uint32(realDecodeNumExperts)),
        MetalFunctionConstant(index: 41, value: .uint32(realDecodeD)),
        MetalFunctionConstant(index: 42, value: .uint32(realDecodeTopK)),
        MetalFunctionConstant(index: 43, value: .bool(true)),
    ]
    /// FC_MOE_ACT_SILU (index 4): Qwen 3.6 routed-expert activation.
    private static let siluActivationConstants: [MetalFunctionConstant] = [
        MetalFunctionConstant(index: 4, value: .bool(true)),
    ]
    private static let realDecodeMoESiluConstants: [MetalFunctionConstant] =
        realDecodeMoEConstants + siluActivationConstants

    private let routerGemvPSO: MTLComputePipelineState
    private let routerGemvSpecializedPSO: MTLComputePipelineState
    private let routerSelectK8PSO: MTLComputePipelineState
    private let routerSelectK8SpecializedPSO: MTLComputePipelineState
    private let routerLogits: MTLBuffer
    private let phase1U16PSO: MTLComputePipelineState
    private let phase1U16SpecializedPSO: MTLComputePipelineState
    private let phase1U16SiluPSO: MTLComputePipelineState
    private let phase1U16SiluSpecializedPSO: MTLComputePipelineState
    private let phase1SubsetU16PSO: MTLComputePipelineState
    private let phase1SubsetU16SpecializedPSO: MTLComputePipelineState
    private let phase1SubsetU16SiluPSO: MTLComputePipelineState
    private let phase1SubsetU16SiluSpecializedPSO: MTLComputePipelineState
    private let phase2ReduceK8PSO: MTLComputePipelineState
    private let phase2ReduceK8SpecializedPSO: MTLComputePipelineState
    // INT3 twins (3-bit routed-expert experiment). Same layouts and dispatch
    // shape; only the weight unpacking differs (24-bit triplets).
    // INT2 twins (2-bit routed-expert experiment).
    private let phase1Int2PSO: MTLComputePipelineState
    private let phase1Int2SpecializedPSO: MTLComputePipelineState
    private let phase1Int2SiluPSO: MTLComputePipelineState
    private let phase1Int2SiluSpecializedPSO: MTLComputePipelineState
    private let phase1SubsetInt2PSO: MTLComputePipelineState
    private let phase1SubsetInt2SpecializedPSO: MTLComputePipelineState
    private let phase1SubsetInt2SiluPSO: MTLComputePipelineState
    private let phase1SubsetInt2SiluSpecializedPSO: MTLComputePipelineState
    private let phase2ReduceK8Int2PSO: MTLComputePipelineState
    private let phase2ReduceK8Int2SpecializedPSO: MTLComputePipelineState
    private let phase1Int3PSO: MTLComputePipelineState
    private let phase1Int3SpecializedPSO: MTLComputePipelineState
    private let phase1Int3SiluPSO: MTLComputePipelineState
    private let phase1Int3SiluSpecializedPSO: MTLComputePipelineState
    private let phase1SubsetInt3PSO: MTLComputePipelineState
    private let phase1SubsetInt3SpecializedPSO: MTLComputePipelineState
    private let phase1SubsetInt3SiluPSO: MTLComputePipelineState
    private let phase1SubsetInt3SiluSpecializedPSO: MTLComputePipelineState
    private let phase2ReduceK8Int3PSO: MTLComputePipelineState
    private let phase2ReduceK8Int3SpecializedPSO: MTLComputePipelineState
    private let routedArgEncoder: MTLArgumentEncoder
    private let reusableRoutedArgBuffer: MTLBuffer

    init(context: MetalContext) throws {
        let routerName = "router_gemv_gemma4_r4"
        self.routerGemvPSO = try context.pipeline(
            routerName,
            constants: [],
            maxTotalThreadsPerThreadgroup: 512)
        self.routerGemvSpecializedPSO = try context.pipeline(
            routerName,
            constants: Self.realDecodeRouterConstants,
            maxTotalThreadsPerThreadgroup: 512)
        self.routerSelectK8PSO = try context.pipeline("router_topk_select_k8")
        self.routerSelectK8SpecializedPSO = try context.pipeline(
            "router_topk_select_k8",
            constants: Self.realDecodeRouterConstants)
        self.phase1U16PSO = try context.pipeline("moe_phase1_gate_up_act_u16load")
        self.phase1U16SpecializedPSO = try context.pipeline(
            "moe_phase1_gate_up_act_u16load",
            constants: Self.realDecodeMoEConstants)
        self.phase1U16SiluPSO = try context.pipeline(
            "moe_phase1_gate_up_act_u16load",
            constants: Self.siluActivationConstants)
        self.phase1U16SiluSpecializedPSO = try context.pipeline(
            "moe_phase1_gate_up_act_u16load",
            constants: Self.realDecodeMoESiluConstants)
        self.phase1SubsetU16PSO = try context.pipeline("moe_phase1_gate_up_act_subset_u16load")
        self.phase1SubsetU16SpecializedPSO = try context.pipeline(
            "moe_phase1_gate_up_act_subset_u16load",
            constants: Self.realDecodeMoEConstants)
        self.phase1SubsetU16SiluPSO = try context.pipeline(
            "moe_phase1_gate_up_act_subset_u16load",
            constants: Self.siluActivationConstants)
        self.phase1SubsetU16SiluSpecializedPSO = try context.pipeline(
            "moe_phase1_gate_up_act_subset_u16load",
            constants: Self.realDecodeMoESiluConstants)
        self.phase2ReduceK8PSO = try context.pipeline("moe_phase2_down_reduce_k8")
        self.phase2ReduceK8SpecializedPSO = try context.pipeline(
            "moe_phase2_down_reduce_k8",
            constants: Self.realDecodeMoEConstants)

        self.phase1Int2PSO = try context.pipeline("moe_phase1_gate_up_act_int2")
        self.phase1Int2SpecializedPSO = try context.pipeline(
            "moe_phase1_gate_up_act_int2",
            constants: Self.realDecodeMoEConstants)
        self.phase1Int2SiluPSO = try context.pipeline(
            "moe_phase1_gate_up_act_int2",
            constants: Self.siluActivationConstants)
        self.phase1Int2SiluSpecializedPSO = try context.pipeline(
            "moe_phase1_gate_up_act_int2",
            constants: Self.realDecodeMoESiluConstants)
        self.phase1SubsetInt2PSO = try context.pipeline("moe_phase1_gate_up_act_subset_int2")
        self.phase1SubsetInt2SpecializedPSO = try context.pipeline(
            "moe_phase1_gate_up_act_subset_int2",
            constants: Self.realDecodeMoEConstants)
        self.phase1SubsetInt2SiluPSO = try context.pipeline(
            "moe_phase1_gate_up_act_subset_int2",
            constants: Self.siluActivationConstants)
        self.phase1SubsetInt2SiluSpecializedPSO = try context.pipeline(
            "moe_phase1_gate_up_act_subset_int2",
            constants: Self.realDecodeMoESiluConstants)
        self.phase2ReduceK8Int2PSO = try context.pipeline("moe_phase2_down_reduce_k8_int2")
        self.phase2ReduceK8Int2SpecializedPSO = try context.pipeline(
            "moe_phase2_down_reduce_k8_int2",
            constants: Self.realDecodeMoEConstants)

        self.phase1Int3PSO = try context.pipeline("moe_phase1_gate_up_act_int3")
        self.phase1Int3SpecializedPSO = try context.pipeline(
            "moe_phase1_gate_up_act_int3",
            constants: Self.realDecodeMoEConstants)
        self.phase1Int3SiluPSO = try context.pipeline(
            "moe_phase1_gate_up_act_int3",
            constants: Self.siluActivationConstants)
        self.phase1Int3SiluSpecializedPSO = try context.pipeline(
            "moe_phase1_gate_up_act_int3",
            constants: Self.realDecodeMoESiluConstants)
        self.phase1SubsetInt3PSO = try context.pipeline("moe_phase1_gate_up_act_subset_int3")
        self.phase1SubsetInt3SpecializedPSO = try context.pipeline(
            "moe_phase1_gate_up_act_subset_int3",
            constants: Self.realDecodeMoEConstants)
        self.phase1SubsetInt3SiluPSO = try context.pipeline(
            "moe_phase1_gate_up_act_subset_int3",
            constants: Self.siluActivationConstants)
        self.phase1SubsetInt3SiluSpecializedPSO = try context.pipeline(
            "moe_phase1_gate_up_act_subset_int3",
            constants: Self.realDecodeMoESiluConstants)
        self.phase2ReduceK8Int3PSO = try context.pipeline("moe_phase2_down_reduce_k8_int3")
        self.phase2ReduceK8Int3SpecializedPSO = try context.pipeline(
            "moe_phase2_down_reduce_k8_int3",
            constants: Self.realDecodeMoEConstants)

        // One fp32 logit per expert; 512 = the largest expert count in the
        // fleet (Qwen 3.8 Flash-Next, 512 experts top-10).
        guard let logits = context.device.makeBuffer(
            length: 512 * MemoryLayout<Float>.stride,
            options: .storageModeShared),
              let phase1Function = context.library.makeFunction(
                name: "moe_phase1_gate_up_act_u16load") else {
            throw MetalError.noDevice
        }
        self.routerLogits = logits
        self.routedArgEncoder = phase1Function.makeArgumentEncoder(bufferIndex: 0)
        guard let reusable = context.device.makeBuffer(
            length: routedArgEncoder.encodedLength,
            options: .storageModeShared) else {
            throw MetalError.noDevice
        }
        self.reusableRoutedArgBuffer = reusable
    }

    func encodeRouterGemma4(commandBuffer: MTLCommandBuffer,
                                   weights: MTLBuffer, weightsOffset: Int = 0,
                                   scales: MTLBuffer, scalesOffset: Int = 0,
                                   biases: MTLBuffer, biasesOffset: Int = 0,
                                   hidden: MTLBuffer,
                                   effectiveScale: MTLBuffer, effectiveScaleOffset: Int = 0,
                                   perExpertScale: MTLBuffer, perExpertScaleOffset: Int = 0,
                                   outIndices: MTLBuffer,
                                   outWeights: MTLBuffer,
                                   numExperts: UInt32,
                                   d: UInt32,
                                   topK: UInt32) {
        precondition(d.isMultiple(of: UInt32(Quantization.groupSize)))
        precondition(numExperts <= 512, "router logits buffer holds 512 entries")
        precondition(topK <= UInt32(Self.maxStreamedExperts))
        precondition(topK <= numExperts)

        var expertCount = numExperts
        var dimension = d
        let useSpecialized = numExperts == Self.realDecodeNumExperts
            && d == Self.realDecodeD
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(
                useSpecialized ? routerGemvSpecializedPSO : routerGemvPSO)
            encoder.setBuffer(weights, offset: weightsOffset, index: 0)
            encoder.setBuffer(scales, offset: scalesOffset, index: 1)
            encoder.setBuffer(biases, offset: biasesOffset, index: 2)
            encoder.setBuffer(hidden, offset: 0, index: 3)
            encoder.setBuffer(effectiveScale, offset: effectiveScaleOffset, index: 4)
            encoder.setBuffer(routerLogits, offset: 0, index: 5)
            encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
            encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 7)
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(numExperts) + 3) / 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encoder.endEncoding()
        }

        var topKVar = topK
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(
                useSpecialized ? routerSelectK8SpecializedPSO : routerSelectK8PSO)
            encoder.setBuffer(routerLogits, offset: 0, index: 0)
            encoder.setBuffer(perExpertScale, offset: perExpertScaleOffset, index: 1)
            encoder.setBuffer(outIndices, offset: 0, index: 2)
            encoder.setBuffer(outWeights, offset: 0, index: 3)
            encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 4)
            encoder.setBytes(&topKVar, length: MemoryLayout<UInt32>.stride, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            encoder.endEncoding()
        }
    }

    func makeRoutedArgumentBuffer(routedBlobs: [MTLBuffer],
                                  routedBlobOffsets: [Int]? = nil,
                                  topK: UInt32) -> MTLBuffer? {
        validate(routedBlobs: routedBlobs, topK: topK)
        guard let buffer = routedBlobs.first?.device.makeBuffer(
            length: routedArgEncoder.encodedLength,
            options: .storageModeShared) else {
            return nil
        }
        encodeRoutedArgumentBuffer(buffer,
                                   routedBlobs: routedBlobs,
                                   routedBlobOffsets: routedBlobOffsets)
        return buffer
    }

    func makeReusedRoutedArgumentBuffer(routedBlobs: [MTLBuffer],
                                        routedBlobOffsets: [Int]? = nil,
                                        topK: UInt32) -> MTLBuffer {
        validate(routedBlobs: routedBlobs, topK: topK)
        encodeRoutedArgumentBuffer(reusableRoutedArgBuffer,
                                   routedBlobs: routedBlobs,
                                   routedBlobOffsets: routedBlobOffsets)
        return reusableRoutedArgBuffer
    }

    func encodeRoutedPersistentPhase1U16Load(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedOffsets: MoEExpertOffsets,
        x: MTLBuffer,
        acts: MTLBuffer,
        d: UInt32,
        f: UInt32,
        topK: UInt32,
        activation: SharedExpertActivation = .gelu,
        expertBits: Int = 4
    ) {
        validate(routedBlobs: routedBlobs, topK: topK)
        var dimension = d
        var intermediate = f
        var expertCount = topK
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        let pso: MTLComputePipelineState
        switch (activation, expertBits) {
        case (.gelu, 2):
            pso = useRealDecodeConstants(d: d, f: f)
                ? phase1Int2SpecializedPSO
                : phase1Int2PSO
        case (.silu, 2):
            pso = useRealDecodeConstants(d: d, f: f)
                ? phase1Int2SiluSpecializedPSO
                : phase1Int2SiluPSO
        case (.gelu, 3):
            pso = useRealDecodeConstants(d: d, f: f)
                ? phase1Int3SpecializedPSO
                : phase1Int3PSO
        case (.silu, 3):
            pso = useRealDecodeConstants(d: d, f: f)
                ? phase1Int3SiluSpecializedPSO
                : phase1Int3SiluPSO
        case (.gelu, _):
            pso = useRealDecodeConstants(d: d, f: f)
                ? phase1U16SpecializedPSO
                : phase1U16PSO
        case (.silu, _):
            pso = useRealDecodeConstants(d: d, f: f)
                ? phase1U16SiluSpecializedPSO
                : phase1U16SiluPSO
        }
        encoder.setComputePipelineState(pso)
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        for buffer in routedBlobs { encoder.useResource(buffer, usage: .read) }
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: 0, index: 2)
        encoder.setBuffer(acts, offset: 0, index: 3)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(topK * f) + 7) / 8, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func encodeRoutedPersistentPhase1SubsetU16Load(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedOffsets: MoEExpertOffsets,
        x: MTLBuffer,
        acts: MTLBuffer,
        activeSlots: MTLBuffer,
        activeSlotIndices: [UInt32],
        activeCount: UInt32,
        d: UInt32,
        f: UInt32,
        topK: UInt32,
        activation: SharedExpertActivation = .gelu,
        expertBits: Int = 4
    ) {
        guard activeCount > 0 else { return }
        validate(routedBlobs: routedBlobs, topK: topK)
        precondition(activeSlotIndices.count == Int(activeCount))
        var dimension = d
        var intermediate = f
        var expertCount = topK
        var active = activeCount
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        let pso: MTLComputePipelineState
        switch (activation, expertBits) {
        case (.gelu, 2):
            pso = useRealDecodeConstants(d: d, f: f)
                ? phase1SubsetInt2SpecializedPSO
                : phase1SubsetInt2PSO
        case (.silu, 2):
            pso = useRealDecodeConstants(d: d, f: f)
                ? phase1SubsetInt2SiluSpecializedPSO
                : phase1SubsetInt2SiluPSO
        case (.gelu, 3):
            pso = useRealDecodeConstants(d: d, f: f)
                ? phase1SubsetInt3SpecializedPSO
                : phase1SubsetInt3PSO
        case (.silu, 3):
            pso = useRealDecodeConstants(d: d, f: f)
                ? phase1SubsetInt3SiluSpecializedPSO
                : phase1SubsetInt3SiluPSO
        case (.gelu, _):
            pso = useRealDecodeConstants(d: d, f: f)
                ? phase1SubsetU16SpecializedPSO
                : phase1SubsetU16PSO
        case (.silu, _):
            pso = useRealDecodeConstants(d: d, f: f)
                ? phase1SubsetU16SiluSpecializedPSO
                : phase1SubsetU16SiluPSO
        }
        encoder.setComputePipelineState(pso)
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        for slot in activeSlotIndices {
            encoder.useResource(routedBlobs[Int(slot)], usage: .read)
        }
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: 0, index: 2)
        encoder.setBuffer(acts, offset: 0, index: 3)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 5)
        encoder.setBytes(&expertCount, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBuffer(activeSlots, offset: 0, index: 7)
        encoder.setBytes(&active, length: MemoryLayout<UInt32>.stride, index: 8)
        encoder.dispatchThreadgroups(
            MTLSize(width: (Int(activeCount * f) + 7) / 8, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func encodeRoutedPersistentPhase2Reduce(
        commandBuffer: MTLCommandBuffer,
        routedArgBuffer: MTLBuffer,
        routedBlobs: [MTLBuffer],
        routedOffsets: MoEExpertOffsets,
        acts: MTLBuffer,
        routingWeights: MTLBuffer,
        residual: MTLBuffer,
        y: MTLBuffer,
        d: UInt32,
        f: UInt32,
        topK: UInt32,
        expertBits: Int = 4
    ) {
        validate(routedBlobs: routedBlobs, topK: topK)
        var dimension = d
        var intermediate = f
        var topKVar = topK
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(
            useRealDecodeConstants(d: d, f: f)
                ? (expertBits == 2 ? phase2ReduceK8Int2SpecializedPSO
                   : expertBits == 3 ? phase2ReduceK8Int3SpecializedPSO
                                     : phase2ReduceK8SpecializedPSO)
                : (expertBits == 2 ? phase2ReduceK8Int2PSO
                   : expertBits == 3 ? phase2ReduceK8Int3PSO
                                     : phase2ReduceK8PSO))
        encoder.setBuffer(routedArgBuffer, offset: 0, index: 0)
        for buffer in routedBlobs { encoder.useResource(buffer, usage: .read) }
        var offsets = routedOffsets
        encoder.setBytes(&offsets, length: MemoryLayout<MoEExpertOffsets>.stride, index: 1)
        encoder.setBuffer(acts, offset: 0, index: 2)
        encoder.setBuffer(routingWeights, offset: 0, index: 3)
        encoder.setBuffer(residual, offset: 0, index: 4)
        encoder.setBuffer(y, offset: 0, index: 5)
        encoder.setBytes(&dimension, length: MemoryLayout<UInt32>.stride, index: 6)
        encoder.setBytes(&intermediate, length: MemoryLayout<UInt32>.stride, index: 7)
        encoder.setBytes(&topKVar, length: MemoryLayout<UInt32>.stride, index: 8)
        encoder.dispatchThreadgroups(
            MTLSize(width: Int(d), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    private func validate(routedBlobs: [MTLBuffer], topK: UInt32) {
        precondition(topK <= UInt32(Self.maxStreamedExperts))
        precondition(routedBlobs.count == Int(topK))
    }

    private func encodeRoutedArgumentBuffer(_ buffer: MTLBuffer,
                                            routedBlobs: [MTLBuffer],
                                            routedBlobOffsets: [Int]? = nil) {
        precondition(routedBlobOffsets == nil
                        || routedBlobOffsets!.count == routedBlobs.count,
                     "one blob offset per routed expert")
        routedArgEncoder.setArgumentBuffer(buffer, offset: 0)
        for (index, blob) in routedBlobs.enumerated() {
            // The per-expert slot path binds at 0; the cross-layer ring binds
            // each expert at its offset inside the shared segment buffer.
            routedArgEncoder.setBuffer(blob,
                                       offset: routedBlobOffsets?[index] ?? 0,
                                       index: index)
        }
    }

    private func useRealDecodeConstants(d: UInt32, f: UInt32) -> Bool {
        d == Self.realDecodeD && f == Self.realDecodeF
    }
}
