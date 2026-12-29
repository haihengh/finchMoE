import FinchMoEAppCore
import FinchMoEMacPresentation
import SwiftUI

/// The original chat window, now scoped to its own tab. Engine telemetry lives
/// at the bottom of the conversation sidebar instead of in a top HUD, matching
/// the Code tab's lower-left status panel.
struct ChatTabView: View {
    let model: AppModel
    @Binding var showsSidebar: Bool
    let harness: HarnessWorkspaceModel
    @Binding var selectedTab: AppTab
    @State private var showsHarnessImport = false

    var body: some View {
        HStack(spacing: 0) {
            if showsSidebar {
                VStack(spacing: 0) {
                    ChatSessionSidebar(model: model,
                                       showsTitleBarDragArea: false)
                    Divider()
                    EngineStatusPanel(model: model,
                                      snapshot: engineSnapshot)
                }
                .frame(width: 236)
                .frame(maxHeight: .infinity)
                .transition(.move(edge: .leading))
            }

            Divider()

            primaryContent
                .frame(minWidth: 420, maxWidth: .infinity, maxHeight: .infinity)
        }
        .animation(.smooth(duration: 0.25), value: showsSidebar)
        .animation(.smooth(duration: 0.3), value: model.requiresModelInstallation)
        .animation(.smooth(duration: 0.25), value: model.error)
        .animation(.smooth(duration: 0.2), value: model.presentation.conversationAction)
        .transaction { transaction in
            if model.isRunning {
                transaction.animation = nil
            }
        }
    }

    private var primaryContent: some View {
        Group {
            if model.requiresModelInstallation {
                ModelInstallView(model: model)
            } else {
                conversationView
            }
        }
    }

    /// Chat transcript above, composer pinned below: the ordinary shape of a
    /// chat window, and the reason the old floating-chrome measurement could
    /// go away.
    private var conversationView: some View {
        VStack(spacing: 0) {
            chatHeader
            Divider()
            ChatTranscriptView(model: model)
                .frame(maxWidth: .infinity, maxHeight: .infinity)

            conversationChrome
        }
        .sheet(isPresented: $showsHarnessImport) {
            HarnessImportSheet(chatModel: model,
                               harness: harness,
                               session: model.activeSession) {
                selectedTab = .harness
            }
        }
    }

    private var chatHeader: some View {
        HStack(spacing: 10) {
            Text(model.activeSession.title.isEmpty
                 ? "Chat" : model.activeSession.title)
                .font(.headline)
                .lineLimit(1)
                .truncationMode(.tail)
            Spacer(minLength: 8)
            Button {
                showsHarnessImport = true
            } label: {
                Label("Send to Harness…", systemImage: "hammer")
            }
            .controlSize(.small)
            .disabled(!canSendToHarness)
            .help("Summarize this conversation into a harness project brief with verifiable steps.")
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 9)
    }

    private var canSendToHarness: Bool {
        !model.activeSession.messages.isEmpty
            && model.isModelAvailable
            && !model.isAnyRunActive
            && !model.requiresModelInstallation
    }

    private var conversationChrome: some View {
        VStack(spacing: 10) {
            ErrorBanner(model: model)
            PromptComposerView(model: model)
        }
        .padding(.horizontal, 20)
        .padding(.bottom, 16)
    }

    private var engineSnapshot: EngineStatusSnapshot {
        let diagnostics = model.diagnostics
        let phase: String
        if model.isRunning {
            switch model.phase {
            case .prefill: phase = "prefilling"
            case .decode: phase = "decoding"
            case .processingImage: phase = "encoding image"
            case .idle: phase = "idle"
            }
        } else {
            phase = "idle"
        }
        let used = model.isRunning
            ? model.livePrefillDone + model.liveTokenCount
            : (diagnostics?.promptTokenCount ?? 0)
                + (diagnostics?.generatedTokens ?? 0)
        let cachedPromptTokens: Int? = model.isRunning
            ? (model.livePrefillTotal > 0 ? model.livePrefillCached : nil)
            : diagnostics?.cachedPromptTokens
        let promptTokenCount: Int? = model.isRunning
            ? (model.livePrefillTotal > 0 ? model.livePrefillTotal : nil)
            : diagnostics?.promptTokenCount
        let cacheHitRate: Double? = {
            guard let cachedPromptTokens, let promptTokenCount,
                  promptTokenCount > 0 else { return nil }
            return min(max(Double(cachedPromptTokens)
                           / Double(promptTokenCount), 0), 1)
        }()
        let newCacheTokens = promptTokenCount.map {
            max($0 - (cachedPromptTokens ?? 0), 0)
        }
        return EngineStatusSnapshot(
            phase: phase,
            prefillTokensPerSecond: model.isRunning
                ? model.livePrefillTokensPerSecond
                : (diagnostics?.prefillTokensPerSecond ?? 0),
            decodeTokensPerSecond: model.isRunning
                ? model.liveTokensPerSecond
                : (diagnostics?.tokensPerSecond ?? 0),
            tokenCount: model.isRunning
                ? model.liveTokenCount
                : (diagnostics?.generatedTokens ?? 0),
            kvUsed: used,
            kvCapacity: model.effectiveMaxContextTokens,
            memoryBytes: model.currentProcessMemoryBytes,
            isRunning: model.isRunning,
            cacheHitRate: cacheHitRate,
            newCacheTokens: newCacheTokens)
    }
}
