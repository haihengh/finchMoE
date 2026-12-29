import Foundation
import Testing
import FinchMoE
@testable import FinchMoEAppCore

/// Heavy, install-gated: drives a real conversation through the resident
/// session and checks the second turn resumed from the first turn's KV, and
/// that resuming cost less and read the same as a full re-prefill of the
/// same conversation. Skipped unless the Qwen 3.6 install is on this machine
/// (shared runners never have it), like the engine's other install-gated
/// suites.
@Suite struct PrefixReuseInstallTests {
    static let installPath =
        "/Volumes/samsung 2t/code/finchMoE/models/Qwen3.6-35B-A3B-4bit.finch"

    static var installExists: Bool {
        FileManager.default.fileExists(atPath: installPath + "/manifest.json")
    }

    static let filler = ("The following is a reference document about storage "
        + ("A write-ahead log records every mutation before it reaches the "
           + "main data structure, so recovery can replay an incomplete tail. ")
            .repeated(times: 20)
        + "End of reference document.")

    struct Turn {
        var text = ""
        var diagnostics: AppDiagnostics?
    }

    static func runTurn(_ client: RealInferenceClient,
                        request: AppGenerationRequest) async throws -> Turn {
        var turn = Turn()
        for try await event in client.generate(request) {
            switch event {
            case .token(let token):
                turn.text += token.textDelta
            case .finished(let diagnostics), .cancelled(let diagnostics):
                turn.diagnostics = diagnostics
            case .failed(let error, let partial):
                turn.diagnostics = partial
                throw error
            case .prefillProgress:
                break
            }
        }
        return turn
    }

    static func request(prompt: String,
                        history: [AppChatTurn],
                        maxNewTokens: Int = 32,
                        maxContext: Int = 4_096,
                        promptReuseEnabled: Bool = true,
                        temperature: Float = 0,
                        topK: Int? = nil,
                        replyPagePosition: Int? = nil) -> AppGenerationRequest {
        AppGenerationRequest(modelDirectory: URL(fileURLWithPath: installPath),
                             prompt: prompt,
                             history: history,
                             maxNewTokens: maxNewTokens,
                             maxContextTokens: maxContext,
                             temperature: temperature,
                             topK: topK,
                             topP: temperature > 0 ? 0.95 : nil,
                             repetitionPenalty: 1,
                             promptReuseEnabled: promptReuseEnabled,
                             replyPagePosition: replyPagePosition)
    }

    static func load(_ client: RealInferenceClient,
                     maxContext: Int = 4_096,
                     forceLogitsHead: Bool = false) async throws {
        try await client.ensureLoaded(
            modelDirectory: URL(fileURLWithPath: installPath),
            maxContextTokens: maxContext,
            options: AppRuntimeOptions(),
            forceLogitsHead: forceLogitsHead) { _ in }
    }

    @Test(.enabled(if: installExists), .timeLimit(.minutes(30)))
    func aFollowUpTurnReusesAndMatchesAFullPrefill() async throws {
        let firstPrompt = Self.filler + "\n\nReply with the single word: ready"
        let secondPrompt = "Reply with the single word: ok"

        // Arm A — reuse on: cold first turn, then a resumed follow-up.
        let reused = RealInferenceClient(promptReuseEnabled: true)
        try await Self.load(reused)
        let a1 = try await Self.runTurn(
            reused, request: Self.request(prompt: firstPrompt, history: []))
        let a1Diagnostics = try #require(a1.diagnostics)
        let aHistory = [
            AppChatTurn(role: .user, text: firstPrompt),
            AppChatTurn(role: .assistant, text: a1.text),
        ]
        let a2 = try await Self.runTurn(
            reused, request: Self.request(prompt: secondPrompt, history: aHistory))
        let a2Diagnostics = try #require(a2.diagnostics)
        print("reuse on : turn1 prefill=\(a1Diagnostics.prefillSeconds ?? -1)s "
              + "| turn2 prompt=\(a2Diagnostics.promptTokenCount ?? -1) "
              + "cached=\(a2Diagnostics.cachedPromptTokens ?? -1) "
              + "prefill=\(a2Diagnostics.prefillSeconds ?? -1)s "
              + "text=\(a2.text.prefix(40).debugDescription)")

        // The live toggle: the request-level setting must turn reuse off for
        // one turn (a full prefill, nothing cached) and back on for the next,
        // without a reload in between.
        let offPrompt = "Reply with the single word: off"
        let offTurn = try await Self.runTurn(
            reused,
            request: Self.request(prompt: offPrompt, history: aHistory,
                                  promptReuseEnabled: false))
        let offDiagnostics = try #require(offTurn.diagnostics)
        let backOn = try await Self.runTurn(
            reused,
            request: Self.request(
                prompt: "Reply with the single word: back",
                history: aHistory + [
                    AppChatTurn(role: .user, text: offPrompt),
                    AppChatTurn(role: .assistant, text: offTurn.text),
                ]))
        let backOnDiagnostics = try #require(backOn.diagnostics)
        print("reuse on : toggle off cached=\(offDiagnostics.cachedPromptTokens ?? -1) "
              + "| back on cached=\(backOnDiagnostics.cachedPromptTokens ?? -1)")
        #expect(offDiagnostics.cachedPromptTokens == 0)
        #expect((backOnDiagnostics.cachedPromptTokens ?? 0) > 0)

        // The maxTokens bridge: a turn cut by the cap continues by prepending
        // the sampled boundary token before the new user turn.
        let cutPrompt = "Count: one two three"
        let cut = try await Self.runTurn(
            reused,
            request: Self.request(prompt: cutPrompt, history: [], maxNewTokens: 2))
        let cutDiagnostics = try #require(cut.diagnostics)
        #expect(cutDiagnostics.stopReason == .maxTokens)
        let cutFollowUp = try await Self.runTurn(
            reused,
            request: Self.request(
                prompt: "Reply with the single word: done",
                history: [
                    AppChatTurn(role: .user, text: cutPrompt),
                    AppChatTurn(role: .assistant, text: cut.text),
                ]))
        let cutFollowUpDiagnostics = try #require(cutFollowUp.diagnostics)
        print("reuse on : maxTokens-cut follow-up "
              + "cached=\(cutFollowUpDiagnostics.cachedPromptTokens ?? -1) "
              + "text=\(cutFollowUp.text.prefix(40).debugDescription)")
        #expect((cutFollowUpDiagnostics.cachedPromptTokens ?? 0) > 0)

        // The edited-history arm: an edit to the first turn must fall back to
        // a full prefill rather than resume from a prefix that no longer
        // exists.
        let editedFirst = Self.filler.replacingOccurrences(
            of: "storage", with: "storage-engine")
            + "\n\nReply with the single word: ready"
        let a3 = try await Self.runTurn(
            reused,
            request: Self.request(prompt: secondPrompt, history: [
                AppChatTurn(role: .user, text: editedFirst),
                AppChatTurn(role: .assistant, text: a1.text),
            ]))
        let a3Diagnostics = try #require(a3.diagnostics)
        print("reuse on : turn3 (edited history) "
              + "cached=\(a3Diagnostics.cachedPromptTokens ?? -1)")
        await reused.unload()

        // Arm B — reuse off: the same conversation, fully re-prefilled.
        let control = RealInferenceClient(promptReuseEnabled: false)
        try await Self.load(control)
        let b1 = try await Self.runTurn(
            control, request: Self.request(prompt: firstPrompt, history: []))
        let bHistory = [
            AppChatTurn(role: .user, text: firstPrompt),
            AppChatTurn(role: .assistant, text: b1.text),
        ]
        let b2 = try await Self.runTurn(
            control, request: Self.request(prompt: secondPrompt, history: bHistory))
        let b2Diagnostics = try #require(b2.diagnostics)
        print("reuse off: turn1 prefill=\(b1.diagnostics?.prefillSeconds ?? -1)s "
              + "| turn2 prompt=\(b2Diagnostics.promptTokenCount ?? -1) "
              + "cached=\(b2Diagnostics.cachedPromptTokens ?? -1) "
              + "prefill=\(b2Diagnostics.prefillSeconds ?? -1)s "
              + "text=\(b2.text.prefix(40).debugDescription)")
        await control.unload()

        #expect(a1Diagnostics.cachedPromptTokens == 0)
        #expect(!a1.text.isEmpty)

        // The reuse itself: most of the second prompt came back from the KV.
        let cached = try #require(a2Diagnostics.cachedPromptTokens)
        #expect(cached > 0)
        #expect(cached < (a2Diagnostics.promptTokenCount ?? 0))
        #expect(!a2.text.isEmpty)

        // Quality: the resumed turn reads exactly like the fully re-prefilled
        // one, and cost strictly less prefill.
        #expect(a2.text == b2.text)
        let reusedPrefill = try #require(a2Diagnostics.prefillSeconds)
        let controlPrefill = try #require(b2Diagnostics.prefillSeconds)
        #expect(reusedPrefill * 2 < controlPrefill)

        // Safety: the edited history did not resume from the stale prefix.
        #expect(a3Diagnostics.cachedPromptTokens == 0)
    }

    /// The rollout gate's soak, run in the zone where this engine's known
    /// long-context non-reproducibility lives (past ~2,051 tokens): the
    /// resumed follow-up must still answer from the cached prefix — quoting a
    /// sentence planted early in the document — and read the same as a full
    /// re-prefill of the identical conversation.
    @Test(.enabled(if: installExists), .timeLimit(.minutes(45)))
    func aLongConversationResumesWithoutDamagingRecall() async throws {
        let marker = "The vault door combination is 73-19-4."
        let document = Self.filler.repeated(times: 4) + " " + marker + " "
            + Self.filler.repeated(times: 4)
        let firstPrompt = document + "\n\nReply with the single word: noted"
        let question = "What is the vault door combination? Quote the exact sentence."
        let context = 8_192

        let reused = RealInferenceClient(promptReuseEnabled: true)
        try await Self.load(reused, maxContext: context)
        let a1 = try await Self.runTurn(
            reused, request: Self.request(prompt: firstPrompt, history: [],
                                          maxContext: context))
        let a2 = try await Self.runTurn(
            reused,
            request: Self.request(
                prompt: question,
                history: [
                    AppChatTurn(role: .user, text: firstPrompt),
                    AppChatTurn(role: .assistant, text: a1.text),
                ],
                maxContext: context))
        let a2Diagnostics = try #require(a2.diagnostics)
        print("soak reuse on : turn2 prompt=\(a2Diagnostics.promptTokenCount ?? -1) "
              + "cached=\(a2Diagnostics.cachedPromptTokens ?? -1) "
              + "prefill=\(a2Diagnostics.prefillSeconds ?? -1)s "
              + "text=\(a2.text.debugDescription)")
        await reused.unload()

        let control = RealInferenceClient(promptReuseEnabled: false)
        try await Self.load(control, maxContext: context)
        let b1 = try await Self.runTurn(
            control, request: Self.request(prompt: firstPrompt, history: [],
                                           maxContext: context))
        let b2 = try await Self.runTurn(
            control,
            request: Self.request(
                prompt: question,
                history: [
                    AppChatTurn(role: .user, text: firstPrompt),
                    AppChatTurn(role: .assistant, text: b1.text),
                ],
                maxContext: context))
        let b2Diagnostics = try #require(b2.diagnostics)
        print("soak reuse off: turn2 prompt=\(b2Diagnostics.promptTokenCount ?? -1) "
              + "prefill=\(b2Diagnostics.prefillSeconds ?? -1)s "
              + "text=\(b2.text.debugDescription)")

        // Determinism probe, reported not asserted: repeat the exact request
        // once more, cache off. If this matches, any resumed-vs-render
        // divergence comes from the prompts genuinely differing (the true
        // stream carries the template's empty think block; a re-rendered
        // history does not), not from the engine varying run to run.
        let b2Repeat = try await Self.runTurn(
            control,
            request: Self.request(
                prompt: question,
                history: [
                    AppChatTurn(role: .user, text: firstPrompt),
                    AppChatTurn(role: .assistant, text: b1.text),
                ],
                maxContext: context))
        print("soak probe: full-prefill repeat "
              + (b2Repeat.text == b2.text ? "identical" : "different")
              + " text=\(b2Repeat.text.debugDescription)")
        await control.unload()

        // The plant must survive the reuse: a wrong or misaligned prefix
        // cannot quote a sentence it no longer sees.
        #expect((a2Diagnostics.cachedPromptTokens ?? 0) > 0)
        #expect(a2.text.contains("73-19-4"))
        #expect(b2.text.contains("73-19-4"))

        // The reuse must pay: ~36x observed here; assert a wide margin only.
        let reusedPrefill = try #require(a2Diagnostics.prefillSeconds)
        let controlPrefill = try #require(b2Diagnostics.prefillSeconds)
        #expect(reusedPrefill * 10 < controlPrefill)

        // Byte-identity is not asserted at this length. Past ~2,051 tokens the
        // engine's long-context non-reproducibility is documented, and the two
        // prompts are not the same token stream to begin with — the resumed
        // continuation follows what decode wrote, the control follows the
        // re-rendered history. The short-conversation test asserts equality;
        // here the plant and the cost carry the gate, and the probe above
        // separates engine variance from the prompt difference.
        if a2.text != b2.text {
            print("soak note: resumed and re-rendered answers differ in wording "
                  + "(expected at this length)")
        }
    }

    /// Regenerate re-sends the identical prompt after dropping the answer the
    /// user is replacing. The ladder point taken during the first prefill must
    /// let the second run restore the state, skip all but the last page of
    /// prompt, and still answer. The point's state is int8-coded, so this is
    /// also the codec's end-to-end gate on a real install.
    @Test(.enabled(if: installExists), .timeLimit(.minutes(30)))
    func aRegeneratedReplyResumesFromTheLadderPoint() async throws {
        let prompt = Self.filler.repeated(times: 3)
            + "\n\nReply with the single word: ready"
        let client = RealInferenceClient(promptReuseEnabled: true)
        try await Self.load(client)
        defer { Task { await client.unload() } }

        let first = try await Self.runTurn(
            client, request: Self.request(prompt: prompt, history: [],
                                          maxNewTokens: 16))
        let firstDiagnostics = try #require(first.diagnostics)
        #expect(first.text.lowercased().contains("ready"),
                "the cold answer must be sane before the resume can be judged: \(first.text.debugDescription)")

        // The app's Regenerate re-asks the last question with the answer
        // dropped, which renders the identical prompt again.
        let again = try await Self.runTurn(
            client, request: Self.request(prompt: prompt, history: [],
                                          maxNewTokens: 16))
        let diagnostics = try #require(again.diagnostics)
        print("regenerate: prompt=\(diagnostics.promptTokenCount ?? -1) "
              + "cached=\(diagnostics.cachedPromptTokens ?? -1) "
              + "prefill=\(firstDiagnostics.prefillSeconds ?? -1)"
              + "→\(diagnostics.prefillSeconds ?? -1)s "
              + "text=\(again.text.debugDescription)")

        // The point sits at the last whole page, so at most one page runs.
        let promptTokens = try #require(diagnostics.promptTokenCount)
        #expect((diagnostics.cachedPromptTokens ?? 0) > 0)
        #expect((diagnostics.cachedPromptTokens ?? 0) >= promptTokens - 32)
        #expect(again.text.lowercased().contains("ready"),
                "the restored state must still answer: \(again.text.debugDescription)")

        // The point exists to skip the history; assert a wide margin only —
        // the observed ratio is printed above.
        let reused = try #require(diagnostics.prefillSeconds)
        let cold = try #require(firstDiagnostics.prefillSeconds)
        #expect(reused * 2 < cold)
    }

    /// Phase 7's edit surfaces: an edited question and an edited reply both
    /// leave the text before the edit untouched, so the ladder's earlier turn
    /// point resumes behind the change instead of re-prefilling the history.
    @Test(.enabled(if: installExists), .timeLimit(.minutes(30)))
    func editedTurnsResumeFromAnEarlierPoint() async throws {
        // Long enough for the turn-boundary point to exist (the 1,024-token
        // floor): the feature targets exactly this regime.
        let firstPrompt = Self.filler.repeated(times: 3)
            + "\n\nReply with the single word: ready"
        let client = RealInferenceClient(promptReuseEnabled: true)
        try await Self.load(client)

        // Two turns first, so the ladder holds an earlier point to fork from.
        let first = try await Self.runTurn(
            client, request: Self.request(prompt: firstPrompt, history: []))
        _ = try await Self.runTurn(
            client,
            request: Self.request(prompt: "Reply with the single word: ok",
                                  history: [
                                      AppChatTurn(role: .user, text: firstPrompt),
                                      AppChatTurn(role: .assistant, text: first.text),
                                  ]))

        // Edit the second question: the first prompt is untouched, so the
        // point captured while prefilling it is a valid prefix.
        let editedQuestion = try await Self.runTurn(
            client,
            request: Self.request(
                prompt: "Reply with the single word: edited",
                history: [
                    AppChatTurn(role: .user, text: firstPrompt),
                    AppChatTurn(role: .assistant, text: first.text),
                ]))
        let questionDiagnostics = try #require(editedQuestion.diagnostics)
        print("edited question: prompt=\(questionDiagnostics.promptTokenCount ?? -1) "
              + "cached=\(questionDiagnostics.cachedPromptTokens ?? -1) "
              + "prefill=\(questionDiagnostics.prefillSeconds ?? -1)s "
              + "text=\(editedQuestion.text.debugDescription)")
        #expect((questionDiagnostics.cachedPromptTokens ?? 0) > 0,
                "an edit after the unchanged history must resume from a point")

        // Edit the reply and continue: the edited reply replaces the tail of
        // the previous turn, and the points behind it still match.
        let editedReply = try await Self.runTurn(
            client,
            request: Self.request(
                prompt: AppModel.continueDirective,
                history: [
                    AppChatTurn(role: .user, text: firstPrompt),
                    AppChatTurn(role: .assistant, text: first.text),
                    AppChatTurn(role: .user,
                                text: "Reply with the single word: ok"),
                    AppChatTurn(role: .assistant, text: "The answer so far"),
                ]))
        let replyDiagnostics = try #require(editedReply.diagnostics)
        print("edited reply: prompt=\(replyDiagnostics.promptTokenCount ?? -1) "
              + "cached=\(replyDiagnostics.cachedPromptTokens ?? -1) "
              + "prefill=\(replyDiagnostics.prefillSeconds ?? -1)s "
              + "text=\(editedReply.text.debugDescription)")
        #expect((replyDiagnostics.cachedPromptTokens ?? 0) > 0,
                "continuing from an edited reply must resume from a point")
        #expect(!editedReply.text.isEmpty)
    }

    /// Continue after a reply: the directive is a normal follow-up as far as
    /// the session cache is concerned, so it must resume from the KV the reply
    /// wrote and prefill only the directive's bridge tokens.
    @Test(.enabled(if: installExists), .timeLimit(.minutes(30)))
    func aContinuedReplyReusesTheReplysKV() async throws {
        let prompt = Self.filler + "\n\nReply with the single word: ready"
        let client = RealInferenceClient(promptReuseEnabled: true)
        try await Self.load(client)
        let first = try await Self.runTurn(
            client, request: Self.request(prompt: prompt, history: [],
                                          maxNewTokens: 8))
        let firstDiagnostics = try #require(first.diagnostics)

        // The exact history a Continue turn sends: the partial reply and the
        // directive as the next user turn.
        let continued = try await Self.runTurn(
            client,
            request: Self.request(
                prompt: AppModel.continueDirective,
                history: [
                    AppChatTurn(role: .user, text: prompt),
                    AppChatTurn(role: .assistant, text: first.text),
                ]))
        let diagnostics = try #require(continued.diagnostics)
        print("continue: prompt=\(diagnostics.promptTokenCount ?? -1) "
              + "cached=\(diagnostics.cachedPromptTokens ?? -1) "
              + "prefill=\(diagnostics.prefillSeconds ?? -1)s "
              + "text=\(continued.text.debugDescription)")
        #expect((diagnostics.cachedPromptTokens ?? 0) > 0,
                "Continue must resume from the reply's KV")
        #expect((diagnostics.cachedPromptTokens ?? 0)
                    >= (firstDiagnostics.promptTokenCount ?? 0),
                "the whole prompt should be cached")
        #expect(!continued.text.isEmpty)
    }

    /// Stop during a long prefill must leave the last checkpoint usable: the
    /// retry of the same prompt resumes there instead of re-prefilling the
    /// history. The chunked prefill checks cancellation between chunks, and a
    /// cancelled generation keeps its captured points and the KV.
    @Test(.enabled(if: installExists), .timeLimit(.minutes(30)))
    func aCancelledPrefillLeavesAUsableCheckpoint() async throws {
        let prompt = Self.filler.repeated(times: 9)
            + "\n\nReply with the single word: ready"
        let client = RealInferenceClient(promptReuseEnabled: true)
        try await Self.load(client, maxContext: 8_192)
        defer { Task { await client.unload() } }

        var cancelled = false
        do {
            for try await event in client.generate(
                Self.request(prompt: prompt, history: [], maxContext: 8_192)) {
                if case .prefillProgress(let done, _, _, _) = event,
                   done >= 4_096 {
                    cancelled = true
                    client.cancel()
                }
            }
            Issue.record("the generation finished instead of being cancelled")
        } catch {
            // `AppInferenceError.cancelled` — the expected end of a Stop.
        }
        #expect(cancelled, "prefill never reported the 4,096-token mark")

        let retry = try await Self.runTurn(
            client, request: Self.request(prompt: prompt, history: [],
                                          maxContext: 8_192))
        let diagnostics = try #require(retry.diagnostics)
        print("cancelled prefill retry: prompt=\(diagnostics.promptTokenCount ?? -1) "
              + "cached=\(diagnostics.cachedPromptTokens ?? -1) "
              + "prefill=\(diagnostics.prefillSeconds ?? -1)s "
              + "text=\(retry.text.debugDescription)")
        #expect((diagnostics.cachedPromptTokens ?? 0) >= 4_096,
                "the retry must resume from a checkpoint, not start over")
        #expect(retry.text.lowercased().contains("ready"),
                "the resumed retry must still answer: \(retry.text.debugDescription)")
    }

    /// The app half of the mid-reply regenerate: a sampling turn captures
    /// reply pages during decode, and a fork from one of them reports the
    /// whole prefix as cached and spends no time in prefill. The saved logits
    /// row is what makes that possible: the engine samples it instead of
    /// running a forward for the page's next token.
    @Test(.enabled(if: installExists), .timeLimit(.minutes(30)))
    func aMidReplyForkResumesFromAReplayPageWithoutPrefill() async throws {
        let client = RealInferenceClient(promptReuseEnabled: true)
        try await Self.load(client, maxContext: 4_096, forceLogitsHead: true)
        defer { Task { await client.unload() } }

        let turn = try await Self.runTurn(
            client,
            request: Self.request(
                prompt: "Count from 1 to 100, separated by commas.",
                history: [], maxNewTokens: 80,
                temperature: 0.2, topK: 64))
        let pages = client.replyPages
        let page = try #require(pages.pages.last,
                                "an 80-token reply must capture a page")
        let prefix = String(turn.text.prefix(page.textLength))
        try #require(!prefix.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                     "the page must sit after visible reply text")

        let fork = try await Self.runTurn(
            client,
            request: Self.request(
                prompt: prefix, history: [], maxNewTokens: 16,
                temperature: 0.2, topK: 64,
                replyPagePosition: page.position))
        let diagnostics = try #require(fork.diagnostics)
        print("reply fork: position=\(page.position) "
              + "replyTokens=\(page.replyTokenOffset) "
              + "prefixChars=\(prefix.count) "
              + "| prompt=\(diagnostics.promptTokenCount ?? -1) "
              + "cached=\(diagnostics.cachedPromptTokens ?? -1) "
              + "prefill=\(diagnostics.prefillSeconds ?? -1)s "
              + "text=\(fork.text.prefix(40).debugDescription)")
        #expect(diagnostics.promptTokenCount == page.position,
                "the fork's prompt is the exact stream the page was captured on")
        #expect(diagnostics.cachedPromptTokens == page.position,
                "the fork's whole prompt is cached")
        #expect((diagnostics.prefillSeconds ?? 1) < 0.5,
                "a reply-page fork must not prefill")
        #expect(!fork.text.isEmpty)
    }
}

private extension String {
    func repeated(times: Int) -> String {
        String(repeating: self, count: times)
    }
}
