import Darwin
import Foundation
import Testing
@testable import FinchMoERepackCore

/// The Gemma vision container is planned before any byte is downloaded: its
/// header, tensor set, destination offsets and total size all come from the
/// source shard headers. These tests pin that plan without a 15 GB checkout.
@Suite
struct RemoteVisionPayloadTests {
    @Test func plansEveryGemmaVisionTensorAndTheirOffsets() throws {
        let snapshotDirectory = temporaryRoot("snapshot")
        let outputDirectory = temporaryRoot("output")
        defer { clean(snapshotDirectory, outputDirectory) }

        let snapshot = try SyntheticSnapshot.build(
            at: snapshotDirectory,
            seed: 0x5151_2026)
        let header = try parseHeader(path: snapshot.shardPath)
        let payload = try RemoteVisionPayloadPlan.make(shardHeaders: [header])

        // SyntheticSnapshot emits one BF16 layer norm plus the quantized
        // q_proj and embed_vision triples.
        let expected = Set([
            "vision_tower.encoder.layers.0.input_layernorm.weight",
            "vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight",
            "vision_tower.encoder.layers.0.self_attn.q_proj.linear.scales",
            "vision_tower.encoder.layers.0.self_attn.q_proj.linear.biases",
            "embed_vision.embedding_projection.weight",
            "embed_vision.embedding_projection.scales",
            "embed_vision.embedding_projection.biases",
        ])
        #expect(payload.includedTensorNames == expected)
        #expect(payload.payload.placements.count == expected.count)

        let headerLength = UInt64(8 + payload.payload.header.count)
        #expect(payload.fileBytes == headerLength + payloadOccupancy(payload.payload))
        #expect(headerLength % 8 == 0)

        let object = try JSONSerialization.jsonObject(
            with: payload.payload.header) as? [String: Any]
        let entries = try #require(object)
        for placement in payload.payload.placements {
            let entry = try #require(entries[placement.tensor.name] as? [String: Any])
            let offsets = try #require(entry["data_offsets"] as? [NSNumber])
            #expect(offsets[0].uint64Value == placement.payloadOffset)
            #expect(offsets[1].uint64Value
                        == placement.payloadOffset + placement.tensor.sizeBytes)
            #expect(placement.payloadOffset % 8 == 0)
        }
    }

    @Test func rangePlanCarriesTheVisionPayloadAndChangesItsFingerprint() throws {
        let snapshotDirectory = temporaryRoot("snapshot")
        let textOutput = temporaryRoot("text-output")
        let visionOutput = temporaryRoot("vision-output")
        defer { clean(snapshotDirectory, textOutput, visionOutput) }

        let snapshot = try SyntheticSnapshot.build(
            at: snapshotDirectory,
            seed: 0x6262_2026)
        let metadata = try IndexLoader.load(snapshotDir: snapshotDirectory)
        let arch = try ArchInfo.load(
            configPath: (snapshotDirectory as NSString)
                .appendingPathComponent("config.json"))
        let header = try parseHeader(path: snapshot.shardPath)
        let textPlan = try RepackPlanner.plan(
            meta: metadata,
            arch: arch,
            shardHeaders: [header],
            outputDir: textOutput)
        let visionPlan = try RepackPlanner.plan(
            meta: metadata,
            arch: arch,
            shardHeaders: [header],
            outputDir: visionOutput)
        let visionPayload = try RemoteVisionPayloadPlan.make(
            shardHeaders: [header])

        let text = try RangeCopyPlanner.plan(
            repackPlan: textPlan,
            rangeChunkBytes: 4096)
        let withVision = try RangeCopyPlanner.plan(
            repackPlan: visionPlan,
            rangeChunkBytes: 4096,
            visionPayload: visionPayload.payload)

        #expect(text.expectedOutputs.contains {
            $0.relativePath == VisionPayloadWriter.relativePath
        } == false)
        let output = try #require(withVision.expectedOutputs.first {
            $0.relativePath == VisionPayloadWriter.relativePath
        })
        #expect(output.size == visionPayload.fileBytes)
        #expect(text.canonicalFingerprint != withVision.canonicalFingerprint)

        let visionPath = (visionOutput as NSString)
            .appendingPathComponent(VisionPayloadWriter.relativePath)
        let payloadBase = UInt64(8 + visionPayload.payload.header.count)
        for placement in visionPayload.payload.placements {
            let copy = try #require(withVision.scalarCopies.first {
                $0.destinationPath == visionPath
                    && $0.destinationOffset
                        == payloadBase + placement.payloadOffset
            })
            #expect(copy.sourceOffset == placement.tensor.absoluteOffset)
            #expect(copy.size == placement.tensor.sizeBytes)
        }
    }

    /// Pins the shipped checkpoint's payload size and tensor inventory. The
    /// shard is a developer-side download from the pinned HF revision; the
    /// test skips when it is absent. This is the number the Gemma vision
    /// descriptor's `installedBytes` is derived from.
    @Test(.enabled(if: realShardExists))
    func shippedGemmaPayloadMatchesThePinnedSize() throws {
        let header = try parseHeader(path: Self.realShardPath)
        let payload = try RemoteVisionPayloadPlan.make(shardHeaders: [header])
        #expect(payload.includedTensorNames.count == 358)
        #expect(payload.fileBytes == 1_140_973_024)
        #expect(payload.includedTensorNames.contains(
            "vision_tower.patch_embedder.position_embedding_table"))
        #expect(payload.includedTensorNames.contains(
            "embed_vision.embedding_projection.weight"))
        let projection = try #require(payload.payload.placements.first {
            $0.tensor.name == "embed_vision.embedding_projection.weight"
        })
        #expect(projection.tensor.dtype == SourceTensor.Dtype.u32)
        #expect(projection.tensor.shape == [2_816, 144])
    }

    private static var realShardPath: String {
        "/tmp/gemma4-ref/model/model-00003-of-00003.safetensors"
    }

    private static var realShardExists: Bool {
        FileManager.default.fileExists(atPath: realShardPath)
    }

    // MARK: - Helpers

    private func payloadOccupancy(_ payload: VisionPayloadWriter.Payload) -> UInt64 {
        guard let last = payload.placements.last else { return 0 }
        return last.payloadOffset + last.tensor.sizeBytes
    }

    private func temporaryRoot(_ tag: String) -> String {
        let path = (NSTemporaryDirectory() as NSString)
            .appendingPathComponent("finchmoe-vision-payload-\(tag)-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(
            atPath: path,
            withIntermediateDirectories: true)
        return path
    }

    private func clean(_ paths: String...) {
        for path in paths {
            try? FileManager.default.removeItem(atPath: path)
        }
    }

    private func parseHeader(path: String) throws -> Safetensors.Header {
        let fd = try Posix.openRead(path)
        defer { close(fd) }
        var headerSize: UInt64 = 0
        try withUnsafeMutableBytes(of: &headerSize) {
            try Posix.preadAll(
                fd: fd,
                path: path,
                buf: $0.baseAddress!,
                count: 8,
                offset: 0)
        }
        headerSize = UInt64(littleEndian: headerSize)
        var headerData = Data(count: Int(headerSize))
        try headerData.withUnsafeMutableBytes {
            try Posix.preadAll(
                fd: fd,
                path: path,
                buf: $0.baseAddress!,
                count: $0.count,
                offset: 8)
        }
        return try Safetensors.parseHeaderBytes(
            path: path,
            fileSize: try Posix.fileSize(fd: fd, path: path),
            headerBytes: headerData)
    }
}
