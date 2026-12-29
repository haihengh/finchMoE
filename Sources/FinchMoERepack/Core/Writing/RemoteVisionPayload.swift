import Foundation

/// A vision payload assembled from *remote* source ranges.
///
/// The Gemma install route streams only the tensors it needs out of the
/// safetensors shards. The vision tower is one such set, and this plan describes
/// a standalone safetensors container for it: the header and exact size are
/// built here, while `RangeCopyPlanner` turns each placement into a source-range
/// copy with a destination offset inside the payload region.
///
/// The container format is shared with the local Qwen writer
/// (`VisionPayloadWriter.makePayload(tensors:)`) so both routes produce the
/// same safetensors layout.
struct RemoteVisionPayloadPlan: Sendable {
    /// `manifest.files` key and destination relative to the partial install.
    static let relativePath = VisionPayloadWriter.relativePath

    /// Tensors that belong in a Gemma vision payload. Kept adjacent to
    /// `RepackPlanner.multimodalTensorPrefixes` (which also includes audio) so
    /// a new Gemma vision tensor name is not silently dropped.
    static let tensorPrefixes = ["vision_tower.", "embed_vision."]

    /// Source files copied beside the payload, keyed by their
    /// `manifest.files` destination. Gemma ships `processor_config.json`;
    /// the destination keeps the generic `preprocessor_config.json` name the
    /// install probe and vision runtime already require for every vision row.
    static let configSources: [(source: String, relativePath: String)] = [
        ("config.json", "vision/model_config.json"),
        ("processor_config.json", "vision/preprocessor_config.json"),
    ]

    let payload: VisionPayloadWriter.Payload
    /// Names included in the payload, so the audit does not report them as
    /// dropped multimodal tensors.
    let includedTensorNames: Set<String>

    var fileBytes: UInt64 { payload.fileBytes }

    static func make(shardHeaders: [Safetensors.Header]) throws -> RemoteVisionPayloadPlan {
        var byName: [String: SourceTensor] = [:]
        for header in shardHeaders {
            for tensor in header.tensors
            where tensorPrefixes.contains(where: { tensor.name.hasPrefix($0) }) {
                byName[tensor.name] = tensor
            }
        }
        guard !byName.isEmpty else {
            throw RepackError.missingTensor(name: "vision_tower.*")
        }
        let payload = try VisionPayloadWriter.makePayload(tensors: Array(byName.values))
        return RemoteVisionPayloadPlan(payload: payload,
                                       includedTensorNames: Set(byName.keys))
    }
}
