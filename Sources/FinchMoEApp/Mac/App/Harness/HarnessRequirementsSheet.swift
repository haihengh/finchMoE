import SwiftUI
import FinchCodeHarness

/// Edits the linked harness project's brief and optionally asks the harness
/// to plan the new work. "Rework" keeps existing approved tasks and adds
/// tasks for the new or expanded requirements.
struct HarnessRequirementsSheet: View {
    let harness: HarnessWorkspaceModel
    let projectRoot: URL
    /// Called after a rework request; `started` is true when the harness has
    /// everything it needs (models, brief) and should start the run now.
    let onRework: (_ started: Bool) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var draftBrief = ""
    @State private var errorMessage: String?
    @State private var didLoad = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                Image(systemName: "hammer.circle.fill")
                    .font(.system(size: 28))
                    .foregroundStyle(.tint)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Harness Requirements")
                        .font(.title3.weight(.semibold))
                    Text(projectRoot.path)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                Spacer()
            }

            Text("These requirements drive the harness plan. \"Save & Rework\" keeps the approved work and plans only the new or expanded requirements, then asks you to approve the revised plan.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            TextEditor(text: $draftBrief)
                .font(.callout)
                .scrollContentBackground(.hidden)
                .padding(8)
                .frame(minHeight: 280)
                .background(Color.secondary.opacity(0.06),
                            in: RoundedRectangle(cornerRadius: 8))
                .overlay {
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(.separator.opacity(0.4), lineWidth: 0.5)
                }

            if let errorMessage {
                Text(errorMessage)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HStack {
                Button("Cancel") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Spacer()
                Button("Save") { save(andRework: false) }
                    .disabled(harness.isRunning
                              || draftBrief.trimmingCharacters(
                                in: .whitespacesAndNewlines).isEmpty)
                Button("Save & Rework") { save(andRework: true) }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.defaultAction)
                    .disabled(harness.isRunning
                              || draftBrief.trimmingCharacters(
                                in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 720)
        .task { load() }
    }

    private func load() {
        guard !didLoad else { return }
        didLoad = true
        if harness.isRunning {
            errorMessage = "Stop the current harness run before editing its requirements."
            if harness.projectRoot == projectRoot {
                draftBrief = harness.briefText
            }
            return
        }
        if harness.projectRoot != projectRoot {
            harness.openProject(projectRoot)
        }
        draftBrief = harness.briefText
        if harness.projectRoot == nil, let configError = harness.configError {
            errorMessage = configError
        }
    }

    private func save(andRework: Bool) {
        guard !harness.isRunning else {
            errorMessage = "Stop the current harness run first."
            return
        }
        let brief = draftBrief.trimmingCharacters(
            in: .whitespacesAndNewlines)
        guard !brief.isEmpty else {
            errorMessage = "The requirements are empty."
            return
        }
        if harness.projectRoot != projectRoot {
            harness.openProject(projectRoot)
        }
        guard harness.projectRoot == projectRoot, harness.configLoaded else {
            errorMessage = harness.configError
                ?? "Could not open the harness project."
            return
        }
        harness.briefText = draftBrief
        harness.save()
        if harness.configError != nil {
            errorMessage = harness.configError
            return
        }
        guard andRework else {
            dismiss()
            return
        }
        _ = harness.requestRevision()
        dismiss()
        onRework(harness.canStart)
    }
}
