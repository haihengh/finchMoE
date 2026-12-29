import FinchMoEAppCore
import SwiftUI

/// Review bar for files the model proposed. Nothing is written until Apply.
struct CodeFileEditBar: View {
    let workspace: CodeWorkspaceModel
    @Environment(\.finchAccentColor) private var accentColor

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: "doc.badge.plus")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(.orange)
                Text(changeSummary)
                    .font(.caption.weight(.medium))
                Spacer()
                if workspace.isApplyingFileEdits {
                    ProgressView().controlSize(.mini)
                }
                Button("Discard") {
                    workspace.discardPendingFileEdits()
                }
                .buttonStyle(.borderless)
                .font(.caption)
                .disabled(workspace.isApplyingFileEdits)

                Button("Apply All") {
                    workspace.applyPendingFileEdits()
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .tint(accentColor)
                .disabled(!workspace.canApplyFileEdits)
            }

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(workspace.pendingFileEdits) { pending in
                        fileChip(pending)
                    }
                    ForEach(workspace.pendingFileCopies) { pending in
                        copyChip(pending)
                    }
                }
            }

            if let error = workspace.fileEditError {
                Text(error)
                    .font(.caption2)
                    .foregroundStyle(.red)
                    .lineLimit(3)
                    .textSelection(.enabled)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .background(FinchPlatformColors.controlBackground)
    }

    private var changeSummary: String {
        let edits = workspace.pendingFileEdits.count
        let copies = workspace.pendingFileCopies.count
        let total = edits + copies
        if total == 1 {
            return copies == 1
                ? "The model proposed 1 file copy."
                : "The model proposed 1 file."
        }
        if edits > 0 && copies > 0 {
            return "The model proposed \(edits) file\(edits == 1 ? "" : "s") and \(copies) cop\(copies == 1 ? "y" : "ies")."
        }
        return copies > 0
            ? "The model proposed \(copies) file copies."
            : "The model proposed \(edits) files."
    }

    private func copyChip(_ pending: PendingFileCopy) -> some View {
        let invalid = pending.validationError != nil
        return HStack(spacing: 4) {
            Image(systemName: invalid
                  ? "exclamationmark.triangle.fill"
                  : "doc.on.doc")
                .font(.system(size: 8, weight: .bold))
            Text("\(pending.copy.source) → \(pending.copy.destination)")
                .lineLimit(1)
                .truncationMode(.middle)
        }
        .font(.caption2)
        .foregroundStyle(invalid ? Color.red : Color.secondary)
        .padding(.horizontal, 7)
        .padding(.vertical, 3)
        .background {
            Capsule().fill(invalid
                           ? Color.red.opacity(0.1)
                           : accentColor.opacity(0.1))
        }
        .help(pending.validationError
              ?? "Copy \(pending.copy.source) to \(pending.copy.destination)")
    }

    private func fileChip(_ pending: PendingFileEdit) -> some View {
        let invalid = pending.validationError != nil
        return HStack(spacing: 4) {
            Image(systemName: invalid
                  ? "exclamationmark.triangle.fill"
                  : (pending.isNewFile ? "plus" : "pencil"))
                .font(.system(size: 8, weight: .bold))
            Text(pending.edit.path)
                .lineLimit(1)
                .truncationMode(.middle)
            Text("\(pending.edit.lineCount)")
                .foregroundStyle(.tertiary)
        }
        .font(.caption2)
        .foregroundStyle(invalid ? Color.red : Color.secondary)
        .padding(.horizontal, 7)
        .padding(.vertical, 3)
        .background {
            Capsule().fill(invalid
                           ? Color.red.opacity(0.1)
                           : accentColor.opacity(0.1))
        }
        .help(pending.validationError
              ?? "\(pending.edit.lineCount) lines · "
              + (pending.isNewFile ? "new file" : "update"))
    }
}
