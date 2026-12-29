import FinchMoEAppCore
import SwiftUI

/// Full-width changes pane. The old inspector squeezed the diff into 360 pt;
/// the vertical mode rail lets it use the whole content area.
public struct CodeChangesPane: View {
    let workspace: CodeWorkspaceModel

    public init(workspace: CodeWorkspaceModel) {
        self.workspace = workspace
    }

    public var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Changes")
                    .font(.caption.weight(.semibold))
                    .textCase(.uppercase)
                    .foregroundStyle(.secondary)
                Spacer()
                if workspace.diffLoading {
                    ProgressView().controlSize(.small)
                }
                Button {
                    workspace.showDiff()
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .help("Refresh diff")
                .accessibilityLabel("Refresh diff")
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 9)

            Divider()

            content
        }
        .background(FinchPlatformColors.windowBackground)
        .onAppear {
            if workspace.diff == nil, !workspace.diffLoading {
                workspace.showDiff()
            }
        }
    }

    @ViewBuilder
    private var content: some View {
        if workspace.diffLoading {
            ProgressView("Running git diff…")
                .controlSize(.small)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else if let diff = workspace.diff {
            if let error = diff.error {
                empty(icon: "exclamationmark.triangle",
                      title: "Diff unavailable", detail: error)
            } else if !diff.isRepository {
                empty(icon: "arrow.triangle.branch",
                      title: "Not a git repository",
                      detail: "Changes are available when the workspace is inside a git repository.")
            } else if diff.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                empty(icon: "checkmark.circle",
                      title: "No changes",
                      detail: "The working tree matches HEAD.")
            } else {
                CodeDiffTextView(text: diff.text)
            }
        } else {
            empty(icon: "arrow.triangle.branch",
                  title: "Changes",
                  detail: "Reload the diff to see the working tree.")
        }
    }

    private func empty(icon: String, title: String, detail: String) -> some View {
        VStack(spacing: 8) {
            Image(systemName: icon)
                .font(.system(size: 24, weight: .light))
                .foregroundStyle(.secondary)
            Text(title)
                .font(.callout.weight(.medium))
            Text(detail)
                .font(.caption)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 360)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(20)
    }
}
