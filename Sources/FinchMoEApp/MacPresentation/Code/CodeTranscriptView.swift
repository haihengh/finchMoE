import FinchMoEAppCore
import SwiftUI

/// The Code conversation. Prose uses the same bubble and markdown rendering as
/// Chat; tool-call rows will join this stack in the agent follow-up.
public struct CodeTranscriptView: View {
    let workspace: CodeWorkspaceModel
    @State private var isPinnedToBottom = true

    public init(workspace: CodeWorkspaceModel) {
        self.workspace = workspace
    }

    public var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    if workspace.messages.isEmpty {
                        emptyState
                            .frame(maxWidth: .infinity)
                            .padding(.top, 40)
                    } else {
                        ForEach(workspace.messages) { message in
                            Group {
                                if let results = message.commandResults {
                                    CodeCommandResultView(results: results)
                                } else {
                                    VStack(alignment: .leading, spacing: 6) {
                                        ChatMessageBubble(
                                            message: message.chatMessage,
                                            streamingText: message.id == workspace.streamingMessageID
                                                ? workspace.streamText : nil,
                                            attachmentImages: workspace.attachmentImages(
                                                for: message),
                                            maxUserWidth: 700,
                                            maxAssistantWidth: 1_100)
                                        if message.role == .assistant,
                                           message.hitOutputLimit == true,
                                           message.id == workspace.messages.last?.id,
                                           !workspace.isRunning {
                                            truncatedReplyNotice
                                        }
                                    }
                                }
                            }
                            .id(message.id)
                        }
                    }
                    Color.clear
                        .frame(height: 1)
                        .id("code-bottom")
                }
                .padding(.horizontal, 28)
                .padding(.vertical, 24)
                .frame(maxWidth: 820, alignment: .leading)
                .frame(maxWidth: .infinity)
            }
            .textSelection(.enabled)
            #if canImport(UIKit)
            .scrollDismissesKeyboard(.interactively)
            #endif
            .onScrollGeometryChange(for: Bool.self) { geometry in
                geometry.contentSize.height
                    - geometry.contentOffset.y
                    - geometry.containerSize.height < 120
            } action: { _, pinned in
                isPinnedToBottom = pinned
            }
            .onChange(of: workspace.messages.count) { _, _ in
                scrollToBottom(proxy, animated: true)
            }
            .onChange(of: workspace.streamText) { _, _ in
                guard isPinnedToBottom else { return }
                scrollToBottom(proxy, animated: false)
            }
            .onChange(of: workspace.activeSessionID) { _, _ in
                isPinnedToBottom = true
                scrollToBottom(proxy, animated: false)
            }
            .onAppear {
                isPinnedToBottom = true
                scrollToBottom(proxy, animated: false)
            }
        }
    }

    /// Tells the user why a reply ended mid-code and offers to finish the
    /// same reply instead of silently treating the half file as complete.
    private var truncatedReplyNotice: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Label(
                "Reply stopped at the "
                    + "\(CodeWorkspaceModel.replyTokenLimit.formatted())-token "
                    + "output limit — the reply is incomplete.",
                systemImage: "exclamationmark.triangle.fill")
                .font(.caption)
                .foregroundStyle(.orange)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 8)
            Button("Continue") {
                workspace.continueLastReply()
            }
            .controlSize(.small)
            .disabled(!workspace.canContinueLastReply)
            .help("Ask the model to continue the same reply from where it stopped.")
        }
        .padding(8)
        .frame(maxWidth: 1_100, alignment: .leading)
        .background(Color.orange.opacity(0.08),
                    in: RoundedRectangle(cornerRadius: 8))
    }

    private var emptyState: some View {
        VStack(spacing: 10) {
            Image(systemName: "chevron.left.forwardslash.chevron.right")
                .font(.system(size: 28, weight: .light))
                .foregroundStyle(.secondary)
            Text(workspace.workspaceRoot == nil
                 ? "Open a folder to start"
                 : "Ask about \(workspace.workspaceName)")
                .font(.title3.weight(.semibold))
            Text(workspace.workspaceRoot == nil
                 ? "Choose a workspace on the left to browse it here."
                 : "The workspace tree, key project files, and git status are "
                   + "attached automatically. Select a file to include its "
                   + "contents, attach an image or document, or ask for a "
                   + "prototype and review the proposed files before applying "
                   + "them.")
                .font(.callout)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 440)
        }
    }

    private func scrollToBottom(_ proxy: ScrollViewProxy, animated: Bool) {
        guard isPinnedToBottom else { return }
        if animated {
            withAnimation(.smooth(duration: 0.2)) {
                proxy.scrollTo("code-bottom", anchor: .bottom)
            }
        } else {
            proxy.scrollTo("code-bottom", anchor: .bottom)
        }
    }
}

/// One or more command results returned to the transcript after the user
/// approved them. Rendered as a compact tool card rather than a user bubble.
private struct CodeCommandResultView: View {
    let results: [CodeCommandResult]

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(results.enumerated()), id: \.offset) { _, result in
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 6) {
                        Image(systemName: result.skipped
                              ? "minus.circle"
                              : (result.passed
                                 ? "checkmark.circle.fill"
                                 : "xmark.octagon.fill"))
                            .foregroundStyle(result.skipped
                                             ? Color.secondary
                                             : (result.passed ? Color.green : Color.red))
                        Text(result.skipped
                             ? "Command skipped"
                             : (result.timedOut
                                ? "Command timed out"
                                : "Exit \(result.exitCode)"))
                            .font(.caption2.weight(.semibold))
                        if result.seconds > 0, !result.skipped {
                            Text(String(format: "%.1fs", result.seconds))
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                    Text("$ \(result.command)")
                        .font(.system(size: 11, design: .monospaced))
                        .textSelection(.enabled)
                    if !result.skipped, !result.output.isEmpty {
                        ScrollView(.vertical, showsIndicators: true) {
                            Text(result.output)
                                .font(.system(size: 11, design: .monospaced))
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .frame(maxHeight: 180)
                    }
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.secondary.opacity(0.07),
                            in: RoundedRectangle(cornerRadius: 8))
                .overlay {
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(.separator.opacity(0.4), lineWidth: 0.5)
                }
            }
        }
        .frame(maxWidth: 1_100, alignment: .leading)
    }
}
