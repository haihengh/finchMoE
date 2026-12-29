import Foundation
import Synchronization
import Testing

@testable import FinchMoERepackCore

extension RemotePayloadCopyTests {
  @Test func remotePayloadCopyCompletes() async throws {
    let snapshotDir = tmpDirForRemote("snap")
    let remoteOutput = tmpPathForRemote("remote")
    defer { cleanUpRemote([snapshotDir, remoteOutput]) }
    let snapshot = try SyntheticSnapshot.build(
      at: snapshotDir,
      seed: 0x1020_3040_5060_7080)

    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snapshot,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: true)
    let recorder = InstallProgressRecorder()

    let result = try await RemoteStreamingRepacker(
      options: remoteOptions(
        outputDir: remoteOutput,
        session: fakeHFSession())
    ).run { recorder.append($0) }

    #expect(result.reusedBytes == 0)
    #expect(result.downloadedThisRunBytes == result.remoteBytesToDownload)
    for relativePath in [
      "model_weights.bin",
      "packed_experts/layout.json",
      "packed_experts/layer_00.bin",
      "packed_experts/layer_01.bin",
      "manifest.json",
    ] {
      let remote = (remoteOutput as NSString).appendingPathComponent(relativePath)
      #expect(FileManager.default.fileExists(atPath: remote))
    }
    #expect(recorder.values.contains(.finalizing))
    try assertRemoteTokenizerFilesRecorded(
      outputDir: remoteOutput,
      expectsOptionalSpecialTokens: true)
  }

  /// The remote Gemma route with `includeVision`: the payload file is created
  /// from the source header, the vision ranges are streamed into it, and the
  /// two config sidecars land under the generic names the app probe expects.
  @Test func remoteGemmaVisionInstallWritesPayloadAndSidecars() async throws {
    let snapshotDir = tmpDirForRemote("snap-vision")
    let output = tmpPathForRemote("remote-vision")
    defer { cleanUpRemote([snapshotDir, output]) }
    let snapshot = try SyntheticSnapshot.build(
      at: snapshotDir,
      seed: 0x73_2026_1117)

    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snapshot,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: false,
      includeVisionSidecars: true)

    _ = try await RemoteStreamingRepacker(
      options: remoteOptions(
        outputDir: output,
        session: fakeHFSession(),
        includeVision: true)
    ).run()

    let visionDir = (output as NSString).appendingPathComponent("vision")
    for name in ["vision.safetensors",
                 "model_config.json",
                 "preprocessor_config.json"] {
      #expect(FileManager.default.fileExists(
        atPath: (visionDir as NSString).appendingPathComponent(name)))
    }
    #expect(try Data(contentsOf: URL(fileURLWithPath:
      (visionDir as NSString).appendingPathComponent("preprocessor_config.json")))
      == remoteProcessorConfigJSON)

    let manifestData = try Data(contentsOf: URL(fileURLWithPath:
      (output as NSString).appendingPathComponent("manifest.json")))
    let manifest = try #require(try JSONSerialization.jsonObject(
      with: manifestData) as? [String: Any])
    let files = try #require(manifest["files"] as? [String: Any])
    for name in ["vision/vision.safetensors",
                 "vision/model_config.json",
                 "vision/preprocessor_config.json"] {
      #expect(files[name] != nil, "manifest is missing \(name)")
    }

    // The payload is a real safetensors container carrying the synthetic
    // Gemma vision tensors, not an empty placeholder.
    let payloadPath = (visionDir as NSString)
      .appendingPathComponent("vision.safetensors")
    let header = try readSafetensorsHeader(path: payloadPath)
    let names = Set(header.keys.filter { $0 != "__metadata__" })
    #expect(names.contains("vision_tower.encoder.layers.0.input_layernorm.weight"))
    #expect(names.contains("embed_vision.embedding_projection.weight"))
    #expect(names.contains("embed_vision.embedding_projection.scales"))
    #expect(names.contains("embed_vision.embedding_projection.biases"))
  }

  private func readSafetensorsHeader(path: String) throws -> [String: Any] {
    let fd = try Posix.openRead(path)
    defer { close(fd) }
    var headerSize: UInt64 = 0
    try withUnsafeMutableBytes(of: &headerSize) {
      try Posix.preadAll(fd: fd, path: path,
                         buf: $0.baseAddress!, count: 8, offset: 0)
    }
    headerSize = UInt64(littleEndian: headerSize)
    var data = Data(count: Int(headerSize))
    try data.withUnsafeMutableBytes {
      try Posix.preadAll(fd: fd, path: path,
                         buf: $0.baseAddress!, count: $0.count, offset: 8)
    }
    return try #require(try JSONSerialization.jsonObject(with: data)
                          as? [String: Any])
  }

  @Test func cancellationPreservesCommittedRangesForResume() async throws {
    let snapshotDir = tmpDirForRemote("snap-resume")
    let output = tmpPathForRemote("remote-resume")
    defer { cleanUpRemote([snapshotDir, output]) }
    let snapshot = try SyntheticSnapshot.build(
      at: snapshotDir,
      seed: 0x56_4738_2910)

    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snapshot,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: false)
    let seen = Mutex<[UInt64: Int]>([:])
    let task = Task {
      try await RemoteStreamingRepacker(
        options: remoteOptions(outputDir: output, session: fakeHFSession())
      ).run { progress in
        guard case .copyingPayload(_, let downloaded, _) = progress,
              downloaded > 0 else { return }
        let count = seen.withLock {
          $0[downloaded, default: 0] += 1
          return $0[downloaded] ?? 0
        }
        if count == 3 {
          withUnsafeCurrentTask { $0?.cancel() }
        }
      }
    }
    await #expect(throws: CancellationError.self) {
      _ = try await task.value
    }

    let checkpoint = try RemoteInstallCheckpoint.load(from: output + ".resume.json")
    #expect(!checkpoint.completedRanges.isEmpty)

    let result = try await RemoteStreamingRepacker(
      options: remoteOptions(
        outputDir: output,
        session: fakeHFSession(),
        resume: true)
    ).run()
    #expect(result.reusedBytes > 0)
    #expect(result.downloadedThisRunBytes < result.remoteBytesToDownload)
    #expect(FileManager.default.fileExists(
      atPath: (output as NSString).appendingPathComponent("manifest.json")))
  }
}
