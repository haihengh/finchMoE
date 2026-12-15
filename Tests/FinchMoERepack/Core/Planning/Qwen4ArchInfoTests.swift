import Foundation
import Testing
@testable import FinchMoERepackCore

@Suite struct Qwen4ArchInfoTests {
    @Test func detectsQwen4MoEBeforeTheGDNHeuristic() {
        let tc: [String: Any] = [
            "model_type": "qwen4_moe_text",
            "linear_num_key_heads": 16,
        ]
        #expect(ArchInfo.family(from: tc) == ArchInfo.qwen4Family)
        #expect(ArchInfo.family(from: ["model_type": "qwen4_exp_text"])
                == ArchInfo.qwen38Family)
        #expect(ArchInfo.usesQwen4Layout(ArchInfo.qwen4Family))
        #expect(ArchInfo.usesQwen4Layout(ArchInfo.qwen38Family))
        #expect(!ArchInfo.usesQwen4Layout(ArchInfo.qwen36Family))
    }

    @Test func loadsQwen4GeometryAndDerivesThePleRows() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("Qwen4ArchInfoTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let text: [String: Any] = [
            "attention_bias": false,
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "head_dim": 256,
            "heads_per_ngram": 8,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "layer_types": Array(repeating: "linear_attention", count: 40)
                .enumerated().map { $0.offset % 4 == 3 ? "full_attention"
                                                        : "linear_attention" },
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "model_type": "qwen4_moe_text",
            "moe_intermediate_size": 512,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10_000_000,
            "num_attention_heads": 16,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 40,
            "num_key_value_heads": 2,
            "output_gate_type": "sigmoid",
            "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "rope_parameters": [
                "partial_rotary_factor": 0.25,
                "rope_theta": 10_000_000,
            ],
            "shared_expert_intermediate_size": 512,
            "split_ngram_parts": 128,
            "tie_word_embeddings": false,
            "vocab_size": 248320,
        ]
        let root: [String: Any] = [
            "model_type": "qwen4_moe",
            "text_config": text,
        ]
        let path = directory.appendingPathComponent("config.json")
        try JSONSerialization.data(withJSONObject: root)
            .write(to: path)

        let arch = try ArchInfo.load(configPath: path.path)
        #expect(arch.modelFamily == ArchInfo.qwen4Family)
        #expect(arch.hiddenSize == 2048)
        #expect(arch.numLayers == 40)
        #expect(arch.numExperts == 256)
        #expect(arch.topKExperts == 8)
        #expect(arch.hyperConnectionCount == 4)
        #expect(arch.hyperConnectionLowrank == 256)
        #expect(arch.indexerNumHeads == 4)
        #expect(arch.indexerBudget == 2048)
        #expect(arch.ngramSize == 3)
        #expect(arch.headsPerNgram == 8)
        #expect(arch.ngramRowDim == 128)       // ple_embed_dim / 16 heads
        #expect(arch.ngramPartCount == 128)
        #expect(arch.pleLayerIndexes == [1])   // config [2] is 1-based
        #expect(arch.pleEosTokenId == 248044)
    }

    @Test func qwen4UsesTheShallowResidentNames() {
        #expect(QwenRepackPlanner.residentName(
            for: "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            family: ArchInfo.qwen4Family)
            == "language_model.layers.0.linear_attn.in_proj_qkv.weight")
        #expect(QwenRepackPlanner.residentName(
            for: "model.language_model.embed_tokens.weight",
            family: ArchInfo.qwen4Family)
            == "language_model.embed_tokens.weight")
    }
}
