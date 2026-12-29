import AppKit
import SwiftUI
import FinchMoEAppCore
import FinchCodeHarness

/// Turns the active conversation into a harness project: the loaded model
/// writes a detailed brief with verifiable success criteria, the user picks a
/// project folder (and may edit the brief), and the harness opens with the
/// brief filled in.
struct HarnessImportSheet: View {
    let chatModel: AppModel
    let harness: HarnessWorkspaceModel
    let session: ChatSession
    let onCreated: () -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var projectFolder: URL?
    @State private var requirements = ""
    @State private var isGenerating = false
    @State private var errorMessage: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                Image(systemName: "hammer.circle.fill")
                    .font(.system(size: 28))
                    .foregroundStyle(.tint)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Send to Harness")
                        .font(.title3.weight(.semibold))
                    Text(session.title.isEmpty ? "This conversation" : session.title)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer()
            }

            Text("The conversation is summarized into a project brief with verifiable success criteria. Review or edit it, then choose the project folder the harness will work in.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            if isGenerating {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("Summarizing the conversation…")
                        .font(.callout)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
                .background(Color.secondary.opacity(0.06),
                            in: RoundedRectangle(cornerRadius: 8))
            }

            TextEditor(text: $requirements)
                .font(.callout)
                .scrollContentBackground(.hidden)
                .padding(8)
                .frame(minHeight: 260)
                .background(Color.secondary.opacity(0.06),
                            in: RoundedRectangle(cornerRadius: 8))
                .overlay {
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(.separator.opacity(0.4), lineWidth: 0.5)
                }
                .disabled(isGenerating)

            HStack(spacing: 10) {
                Image(systemName: "folder")
                    .foregroundStyle(.secondary)
                Text(projectFolder?.path ?? "No project folder chosen")
                    .font(.caption)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .foregroundStyle(projectFolder == nil ? .secondary : .primary)
                Spacer(minLength: 8)
                Button("Choose Folder…") { chooseFolder() }
                    .disabled(isGenerating)
            }

            if let folder = projectFolder, folderHasHarness(folder) {
                Text("This folder already has a harness project; its brief will be updated.")
                    .font(.caption)
                    .foregroundStyle(.orange)
            }

            if let errorMessage {
                Text(errorMessage)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HStack {
                Button("Cancel") {
                    if isGenerating { chatModel.cancelCodeTurn() }
                    dismiss()
                }
                .keyboardShortcut(.cancelAction)
                Button("Regenerate") {
                    Task { await generate() }
                }
                .disabled(isGenerating || session.messages.isEmpty)
                Spacer()
                Button("Create Harness Project") { createProject() }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.defaultAction)
                    .disabled(isGenerating
                              || projectFolder == nil
                              || requirements.trimmingCharacters(
                                in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 700)
        .task { await generate() }
        .onDisappear {
            if isGenerating { chatModel.cancelCodeTurn() }
        }
    }

    // MARK: - Summary

    private func generate() async {
        guard !isGenerating else { return }
        guard !session.messages.isEmpty else {
            errorMessage = "This conversation is empty."
            return
        }
        guard chatModel.isModelAvailable else {
            errorMessage = "Load a model in FinchMoE first."
            return
        }
        isGenerating = true
        errorMessage = nil
        var streamed = ""
        do {
            try await chatModel.runCodeTurn(
                prompt: summaryPrompt,
                history: [],
                maxNewTokens: 2_048
            ) { event in
                if case .token(let token) = event {
                    streamed += token.textDelta
                }
            }
            let complete = chatModel.generationTranscriptMailbox?
                .completeText ?? ""
            let text = complete.trimmingCharacters(
                in: .whitespacesAndNewlines)
            requirements = text.isEmpty
                ? streamed.trimmingCharacters(in: .whitespacesAndNewlines)
                : text
            if requirements.isEmpty {
                errorMessage = "The model returned an empty summary. "
                    + "You can write the requirements yourself."
            }
        } catch {
            errorMessage = "\(error)"
        }
        isGenerating = false
    }

    private var summaryPrompt: String {
        let contextTokens = max(2_048, chatModel.effectiveMaxContextTokens)
        let budget = max(3_000, min(24_000, contextTokens * 7 / 4 - 2_400))
        let transcript = Self.transcript(for: session, budget: budget)
        return """
        You turn a product conversation into an implementation brief for an \
        autonomous coding harness.

        Reply in Markdown only, with exactly these sections:
        # <project name>
        ## Overview
        ## Requirements
        ## Success criteria (each verifiable)
        ## Out of scope

        Base every point on the conversation; do not invent features. Each \
        success criterion must be checkable by inspecting files or by running \
        a build or test command. Keep it under 700 words.

        Conversation:
        \(transcript)
        """
    }

    private static func transcript(for session: ChatSession,
                                   budget: Int) -> String {
        var lines: [String] = []
        for message in session.messages {
            let text = message.text.trimmingCharacters(
                in: .whitespacesAndNewlines)
            guard !text.isEmpty else { continue }
            lines.append((message.role == .user ? "User: " : "Assistant: ")
                         + text)
        }
        var transcript = lines.joined(separator: "\n\n")
        if transcript.count > budget {
            transcript = "[earlier conversation omitted]\n\n"
                + String(transcript.suffix(budget))
        }
        return transcript
    }

    // MARK: - Project

    private func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = true
        panel.prompt = "Use Folder"
        panel.message = "Choose or create the project folder for the harness."
        panel.directoryURL = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Desktop", isDirectory: true)
        guard panel.runModal() == .OK, let url = panel.url else { return }
        projectFolder = url.standardizedFileURL
    }

    private func folderHasHarness(_ url: URL) -> Bool {
        FileManager.default.fileExists(
            atPath: url.appendingPathComponent("harness/config.json").path)
    }

    private func createProject() {
        guard let folder = projectFolder else { return }
        let brief = requirements.trimmingCharacters(
            in: .whitespacesAndNewlines)
        guard !brief.isEmpty else { return }
        if harness.isRunning {
            errorMessage = "Stop the current harness run before opening a new project."
            return
        }
        harness.openProject(folder)
        guard harness.projectRoot == folder.standardizedFileURL,
              harness.configLoaded else {
            errorMessage = harness.configError
                ?? "Could not open that folder as a harness project."
            return
        }
        harness.briefText = brief
        harness.save()
        // A brand-new project has no model assignments; using the model that
        // wrote the summary makes the first Run possible in one click.
        if harness.missingModelRoles.count
            == HarnessModelRegistry.requiredRoles.count,
           harness.canUseCurrentModel {
            harness.useCurrentModelForAllRoles()
            harness.save()
        }
        dismiss()
        onCreated()
    }
}
