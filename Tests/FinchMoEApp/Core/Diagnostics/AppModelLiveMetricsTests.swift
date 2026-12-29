import Foundation
import Testing
import FinchMoE
@testable import FinchMoEAppCore

@Suite struct AppModelLiveMetricsTests {
    @MainActor
    @Test func prefillProgressUpdatesPhaseAndCounts() {
        let model = AppModel()
        model.apply(.prefillProgress(done: 12, total: 50, cached: 0,
                                     elapsedSeconds: 1.0))
        #expect(model.phase == .prefill)
        #expect(model.livePrefillDone == 12)
        #expect(model.livePrefillTotal == 50)
        #expect(model.livePrefillCached == 0)
        #expect(model.livePrefillElapsedSeconds == 1.0)
        #expect(model.livePrefillTokensPerSecond == 12.0)
    }

    @MainActor
    @Test func prefillProgressCarriesTheReusedPrefixCount() {
        let model = AppModel()
        model.apply(.prefillProgress(done: 12, total: 50, cached: 7,
                                     elapsedSeconds: 1.0))
        #expect(model.livePrefillCached == 7)
        #expect(model.livePrefillTokensPerSecond == 5.0)
    }

    @MainActor
    @Test func tokenEventSwitchesToDecodeAndComputesRate() {
        let model = AppModel()
        model.apply(.token(AppTokenEvent(
            index: 4, textDelta: " x", elapsedDecodeSeconds: 2.0)))
        #expect(model.phase == .decode)
        #expect(model.liveTokenCount == 5)
        #expect(model.liveElapsedDecodeSeconds == 2.0)
        #expect(model.liveTokensPerSecond == 2.5)
        #expect(model.liveMemoryBytes != nil)
    }

    @MainActor
    @Test func liveRateIsZeroBeforeAnyToken() {
        let model = AppModel()
        #expect(model.liveTokensPerSecond == 0)
    }

    @MainActor
    @Test func terminalEventsReturnPhaseToIdleKeepingLastValues() {
        let model = AppModel()
        model.apply(.token(AppTokenEvent(
            index: 2, textDelta: "a", elapsedDecodeSeconds: 1.0)))
        model.apply(.finished(AppDiagnostics(
            generatedTokens: 3, stopReason: .eos,
            timeToFirstTokenSeconds: 0.1, decodeSeconds: 1.0, tokensPerSecond: 3,
            peakMemoryBytes: nil,
            runtimeOptions: AppRuntimeOptions())))
        #expect(model.phase == .idle)
        #expect(model.liveTokenCount == 3)
    }

    @MainActor
    @Test func imageTurnStartsInImageProcessingNotPrefill() async throws {
        let directory = try makeCompleteModelInstall(
            "vision-processing-phase",
            arch: .qwen3_6_35B_A3B,
            descriptor: .qwen3_6_3bit_vision)
        defer { try? FileManager.default.removeItem(at: directory) }
        let client = MockInferenceClient(tokenDelayNanos: 1_000_000_000)
        let model = AppModel(modelDirectory: directory, client: client)
        model.loadState = .ready(modelDirectory: directory, loadSeconds: 1)
        model.promptText = "what is in this photo?"
        model.addPendingImages([AppPendingImage(
            data: Data([0xFF, 0xD8, 0xFF]),
            mediaType: "image/jpeg")])
        #expect(model.supportsVision)
        #expect(model.pendingImages.count == 1)

        model.run()

        #expect(model.phase == .processingImage)
        #expect(model.presentation.label == "Processing image")
        #expect(model.presentation.showsActivity)
        #expect(model.livePrefillTotal == 0)

        model.cancel()
        for _ in 0..<200 where model.isRunning {
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
    }

    /// The Gemma vision row enables the same attachment gate and image phase
    /// as the Qwen vision rows.
    @MainActor
    @Test func gemmaImageTurnStartsInImageProcessing() async throws {
        let directory = try makeCompleteModelInstall(
            "gemma-vision-processing-phase",
            arch: .gemma4_26B_A4B,
            descriptor: .gemma4_vision)
        defer { try? FileManager.default.removeItem(at: directory) }
        let client = MockInferenceClient(tokenDelayNanos: 1_000_000_000)
        let model = AppModel(modelDirectory: directory, client: client)
        model.loadState = .ready(modelDirectory: directory, loadSeconds: 1)
        model.promptText = "what is in this page?"
        model.addPendingImages([AppPendingImage(
            data: Data([0xFF, 0xD8, 0xFF]),
            mediaType: "image/jpeg")])
        #expect(model.installDescriptor == .gemma4_vision)
        #expect(model.supportsVision)
        #expect(model.pendingImages.count == 1)

        model.run()

        #expect(model.phase == .processingImage)
        #expect(model.presentation.label == "Processing image")

        model.cancel()
        for _ in 0..<200 where model.isRunning {
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
    }

    @MainActor
    @Test func runResetsLiveMetricsAndEntersPrefill() async {
        let client = MockInferenceClient(response: "one two", tokenDelayNanos: 1_000_000_000)
        let model = AppModel(client: client)
        model.modelPathText = FileManager.default.temporaryDirectory.path
        model.loadState = .ready(modelDirectory: FileManager.default.temporaryDirectory, loadSeconds: 1)
        model.apply(.token(AppTokenEvent(
            index: 9, textDelta: "z", elapsedDecodeSeconds: 5)))
        model.promptText = "go"
        model.run()
        #expect(model.phase == .prefill)
        #expect(model.liveTokenCount == 0)
        #expect(model.liveElapsedDecodeSeconds == 0)
        #expect(model.livePrefillDone == 0)
        model.cancel()
        for _ in 0..<200 where model.isRunning {
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
    }

    @MainActor
    @Test func cancelKeepsPartialLiveMetrics() {
        let model = AppModel()
        model.apply(.token(AppTokenEvent(
            index: 1, textDelta: "p", elapsedDecodeSeconds: 0.5)))
        model.apply(.cancelled(AppDiagnostics(
            generatedTokens: 2, stopReason: .cancelled,
            timeToFirstTokenSeconds: nil, decodeSeconds: 0.5, tokensPerSecond: 4,
            peakMemoryBytes: nil,
            runtimeOptions: AppRuntimeOptions())))
        #expect(model.phase == .idle)
        #expect(model.liveTokenCount == 2)
        #expect(model.error == .cancelled)
    }
}
