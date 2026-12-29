import Foundation
import FoundationModels

/// Inference through Apple's own Foundation Models engine — the "AFM" picker
/// row. This is not FinchMoE: the OS owns the model (on-device, with private
/// cloud compute where the system routes it), and this client only bridges
/// the app's chat protocol onto `LanguageModelSession`.
///
/// The transcript is completion-style: the conversation history renders as
/// one prompt, and the stream's snapshots become token deltas. Image and
/// document attachments are not supported, which the UI already gates off
/// for this choice.
public final class AFMInferenceClient: AppInferenceClient, @unchecked Sendable {
    private let lock = NSLock()
    private var generationTask: Task<Void, Never>?

    public init() {}

    public func generate(
        _ request: AppGenerationRequest
    ) -> AsyncThrowingStream<AppInferenceEvent, Error> {
        let startDate = Date()
        let prompt = Self.renderedPrompt(request: request)
        let history = Self.historyEntries(request: request)
        let options = GenerationOptions(
            sampling: nil,
            temperature: Double(request.temperature),
            maximumResponseTokens: request.maxNewTokens)

        return AsyncThrowingStream(
            AppInferenceEvent.self,
            bufferingPolicy: .unbounded
        ) { continuation in
            let task = Task {
                var emitted = 0
                var text = ""
                var tokenCount = 0
                do {
                    let session = LanguageModelSession(
                        model: SystemLanguageModel.default,
                        transcript: Transcript(entries: history))
                    // AFM has no engine-side prefill phase to observe; the
                    // prompt is one synthetic progress event so the HUD's
                    // phase line reads correctly before the first token.
                    continuation.yield(.prefillProgress(
                        done: prompt.count,
                        total: prompt.count,
                        cached: 0,
                        elapsedSeconds: 0))

                    let stream = session.streamResponse(to: prompt,
                                                        options: options)
                    for try await snapshot in stream {
                        if Task.isCancelled { break }
                        let content = snapshot.content as String
                        if content.count > emitted {
                            let delta = String(content.dropFirst(emitted))
                            emitted = content.count
                            text += delta
                            tokenCount += 1
                            continuation.yield(.token(AppTokenEvent(
                                index: tokenCount - 1,
                                textDelta: delta,
                                elapsedDecodeSeconds:
                                    Date().timeIntervalSince(startDate))))
                        }
                    }
                    let duration = Date().timeIntervalSince(startDate)
                    continuation.yield(.finished(AppDiagnostics(
                        generatedTokens: tokenCount,
                        stopReason: .eos,
                        promptTokenCount: prompt.count,
                        cachedPromptTokens: nil,
                        prefillSeconds: 0,
                        timeToFirstTokenSeconds: 0,
                        decodeSeconds: duration,
                        tokensPerSecond: duration > 0
                            ? Double(tokenCount) / duration : 0,
                        peakMemoryBytes: nil,
                        runtimeOptions: request.runtimeOptions,
                        integrityOutcome: "Apple Foundation Models")))
                    continuation.finish()
                } catch is CancellationError {
                    continuation.finish(throwing: CancellationError())
                } catch {
                    continuation.yield(.failed(
                        .unknown("AFM: \(error.localizedDescription)"),
                        partial: nil))
                    continuation.finish()
                }
            }
            self.setTask(task)
            continuation.onTermination = { _ in
                task.cancel()
                self.clearTask(task)
            }
        }
    }

    public func cancel() {
        lock.lock()
        let task = generationTask
        lock.unlock()
        task?.cancel()
    }

    private func setTask(_ task: Task<Void, Never>) {
        lock.lock()
        generationTask = task
        lock.unlock()
    }

    private func clearTask(_ task: Task<Void, Never>) {
        lock.lock()
        if generationTask == task { generationTask = nil }
        lock.unlock()
    }

    /// The conversation flattened into one completion prompt. AFM is not a
    /// chat-templated model; roles become plain markers. Older turns drop
    /// first under the request's context budget (two characters per token,
    /// the app's own conservative ratio) so the 256K picker setting bounds
    /// what the engine is sent.
    private static func renderedPrompt(request: AppGenerationRequest) -> String {
        let budget = request.maxContextTokens * 2
        var parts: [String] = []
        var used = 0
        // Newest first, so the trim keeps the most recent turns.
        var newestFirst: [String] = []
        for turn in request.history.reversed() {
            let role = turn.role == .user ? "User" : "Assistant"
            let line = "\(role): \(turn.text)"
            let cost = line.count + 2
            if used + cost > budget { break }
            used += cost
            newestFirst.append(line)
        }
        parts = newestFirst.reversed()
        parts.append("User: \(request.prompt)")
        parts.append("Assistant:")
        return parts.joined(separator: "\n\n")
    }

    /// Replayed turns for the session transcript, newest last. Only text
    /// turns survive; images have no AFM counterpart.
    private static func historyEntries(
        request: AppGenerationRequest
    ) -> [Transcript.Entry] {
        request.history.map { turn in
            Transcript.Entry.prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(
                        content: turn.text))],
                    options: GenerationOptions(),
                    responseFormat: nil))
        }
    }
}
