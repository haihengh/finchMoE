import Testing
import Foundation
@testable import FinchMoE

/// Qwen4-35B-A3B is the Qwen3.8-Flash-Next stack (QSA, PLE n-gram,
/// hyper-connections) at the Qwen3.6 35B geometry.
@Suite struct Qwen4ArchModelTests {
    @Test func qwen4PresetMatchesSnapshotConfigFieldByField() {
        let a = ArchConfig.qwen4_35B_A3B
        #expect(a.hiddenSize == 2048)
        #expect(a.intermediateSize == 512)
        #expect(a.moeIntermediateSize == 512)
        #expect(a.numHeads == 16)
        #expect(a.numKVHeads == 2)
        #expect(a.numFullKVHeads == 2)
        #expect(a.headDim == 128)
        #expect(a.fullHeadDim == 256)
        #expect(a.vocabSize == 248320)
        #expect(a.slidingWindow == 0)
        #expect(a.finalLogitSoftcap == 0)
        #expect(a.ropeTheta == 10_000_000)
        #expect(a.fullRopeTheta == 10_000_000)
        #expect(a.partialRotaryFactor == 0.25)
        #expect(a.numLayers == 40)
        #expect(a.numExperts == 256)
        #expect(a.topKExperts == 8)
        #expect(!a.tieWordEmbeddings)
        #expect(!a.attentionKEqV)
        #expect(a.hiddenActivation == "silu")
        #expect(a.linearNumKeyHeads == 16)
        #expect(a.linearNumValueHeads == 32)
        #expect(a.linearKeyHeadDim == 128)
        #expect(a.linearValueHeadDim == 128)
        #expect(a.linearConvKernelDim == 4)
        #expect(a.attnOutputGate)
        #expect(a.hyperConnectionCount == 4)
        #expect(a.hyperConnectionLowrank == 256)
        #expect(a.hyperConnectionDim == 4 * 2048)
        #expect(a.indexerNumHeads == 4)
        #expect(a.indexerKVHeads == 1)
        #expect(a.indexerHeadDim == 128)
        #expect(a.indexerBudget == 2048)
        #expect(a.indexerCompressRatio == 4)
        #expect(a.ngramSize == 3)
        #expect(a.headsPerNgram == 8)
        #expect(a.ngramRowDim == 128)
        #expect(a.ngramPartCount == 128)
        #expect(a.ngramPartRows == 1_250_028)
        #expect(a.pleLayerIndexes == [1])
        #expect(a.pleConvKernelSize == 4)
        #expect(a.pleHeadCount == 16)
    }

    @Test func qwen4MaskFlagsEveryFourthLayerFromThree() {
        let a = ArchConfig.qwen4_35B_A3B
        #expect(a.fullAttentionLayerMask.count == 40)
        let fulls = a.fullAttentionLayerMask.indices
            .filter { a.fullAttentionLayerMask[$0] != 0 }
        #expect(fulls == Array(stride(from: 3, through: 39, by: 4)))
        #expect(fulls.count == 10)
    }

    @Test func qwen4DispatchesAsTheQwen4ArchitectureStack() {
        let a = ArchConfig.qwen4_35B_A3B
        #expect(a.isQwen4)
        #expect(a.isQwen3_8)
        #expect(a.isQwenHybrid)
        #expect(!a.isQwen3_6)
        #expect(ArchConfig.preset(forModelFamily: ArchConfig.qwen4Family)
                == .qwen4_35B_A3B)
        #expect(ArchConfig.qwen4Family != ArchConfig.qwen3_8Family)
        #expect(ArchConfig.qwen3_8_flashNext_125B.isQwen3_8)
        #expect(!ArchConfig.qwen3_8_flashNext_125B.isQwen4)
    }

    @Test func qwen4TokenizerUsesTheQwenChatMLFamily() {
        let config: [String: Any] = [
            "text_config": ["model_type": "qwen4_moe_text"],
        ]
        // Qwen4 has its own template (effort system turn, closed think
        // block); it must not fall into the 3.6/3.8 handling family.
        #expect(GFTokenizerFamily.detect(configJSON: config) == .qwen4)
    }
}
