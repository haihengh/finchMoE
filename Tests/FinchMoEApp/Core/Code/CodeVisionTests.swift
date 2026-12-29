import Foundation
import Testing
@testable import FinchMoEAppCore

@MainActor
@Suite struct CodeVisionTests {
    @Test func runCodeTurnForwardsImagesToTheClient() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("CodeVisionTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)

        let client = ImageCapturingClient()
        let model = AppModel(client: client)
        model.modelPathText = directory.path
        model.loadState = .ready(modelDirectory: directory, loadSeconds: 1)

        let image = AppImageAttachment(
            mediaType: "image/png",
            data: Data([1, 2, 3]),
            pixelWidth: 1,
            pixelHeight: 1)
        try await model.runCodeTurn(
            prompt: "Describe the screenshot.",
            history: [],
            images: [image]) { _ in }

        #expect(client.prompt == "Describe the screenshot.")
        #expect(client.images == [image])
    }
}

private final class ImageCapturingClient: AppInferenceClient,
    @unchecked Sendable {
    var prompt: String?
    var images: [AppImageAttachment] = []

    func generate(_ request: AppGenerationRequest)
        -> AsyncThrowingStream<AppInferenceEvent, Error> {
        prompt = request.prompt
        images = request.images
        return AsyncThrowingStream { continuation in
            continuation.yield(.finished(AppDiagnostics(
                generatedTokens: 0,
                stopReason: .endOfTurn,
                promptTokenCount: 10,
                cachedPromptTokens: 0,
                prefillSeconds: 0.1,
                timeToFirstTokenSeconds: 0.1,
                decodeSeconds: 0,
                tokensPerSecond: 0,
                peakMemoryBytes: nil,
                runtimeOptions: AppRuntimeOptions())))
            continuation.finish()
        }
    }

    func cancel() {}
}
