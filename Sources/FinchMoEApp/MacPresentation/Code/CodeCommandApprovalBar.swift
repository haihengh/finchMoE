import FinchMoEAppCore
import SwiftUI

/// Approval card for a model-proposed shell command. Nothing runs until the
/// user chooses Run Once, Approve In Workspace, or Skip.
struct CodeCommandApprovalBar: View {
    let workspace: CodeWorkspaceModel
    @Environment(\.finchAccentColor) private var accentColor

    var body: some View {
        if let pending = workspace.pendingCommand {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Label("Run this command?", systemImage: "terminal")
                        .font(.caption.weight(.semibold))
                    Spacer(minLength: 8)
                    if workspace.isApplyingFileEdits {
                        ProgressView().controlSize(.mini)
                    }
                    Button("Skip") {
                        workspace.resolveCommand(.skip)
                    }
                    .buttonStyle(.borderless)
                    .font(.caption)
                    .disabled(workspace.isApplyingFileEdits)
                    if pending.isWorkspaceContained {
                        Button("Approve In Workspace") {
                            workspace.resolveCommand(.runAndApproveWorkspace)
                        }
                        .controlSize(.small)
                        .disabled(workspace.isApplyingFileEdits)
                        .help("Run this command and auto-approve later commands that appear to stay inside this workspace for the rest of this run.")
                    }
                    Button("Run Once") {
                        workspace.resolveCommand(.runOnce)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .tint(accentColor)
                    .disabled(workspace.isApplyingFileEdits)
                }
                Text(pending.command)
                    .font(.system(size: 12, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(8)
                    .background(Color.secondary.opacity(0.08),
                                in: RoundedRectangle(cornerRadius: 8))
                    .overlay {
                        RoundedRectangle(cornerRadius: 8)
                            .stroke(.separator.opacity(0.4), lineWidth: 0.5)
                    }
                HStack(spacing: 6) {
                    Image(systemName: pending.isWorkspaceContained
                          ? "checkmark.shield" : "exclamationmark.triangle")
                    Text(pending.isWorkspaceContained
                         ? "appears to stay inside the workspace"
                         : "may touch paths or tools outside the workspace")
                }
                .font(.caption2.weight(.medium))
                .foregroundStyle(pending.isWorkspaceContained
                                 ? Color.secondary : Color.orange)
                Text("Runs in \(workspace.workspaceRoot?.path ?? "the workspace"). Commands are not sandboxed: build scripts run the project's own code, and git push sends commits to the configured remote. Approve In Workspace only auto-approves later commands the heuristic considers inside the workspace for this run.")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
                if !workspace.pendingFileEdits.isEmpty
                    || !workspace.pendingFileCopies.isEmpty {
                    Label("This turn also proposes file changes — click Apply All above first if the command depends on them.",
                          systemImage: "exclamationmark.triangle.fill")
                        .font(.caption2)
                        .foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
            .background(FinchPlatformColors.controlBackground)
        }
    }
}
