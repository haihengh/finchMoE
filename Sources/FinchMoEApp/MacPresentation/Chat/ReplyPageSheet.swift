import FinchMoEAppCore
import SwiftUI

/// Pick a captured point inside the last reply and regenerate from it.
///
/// The points were captured while the reply streamed (one every
/// `replyPageTokens`), each with the state and logits row its position needs.
/// Regenerating keeps the reply's text up to the chosen point and writes a
/// new tail without prefilling anything, so the sheet is a token-position
/// picker: the rows are reply token offsets, and each shows the text the
/// reply keeps.
public struct ReplyPageSheet: View {
    let message: ChatMessage
    let pages: AppReplyPages
    let onRegenerate: (AppReplyPage) -> Void

    @Environment(\.dismiss) private var dismiss

    public init(message: ChatMessage,
                pages: AppReplyPages,
                onRegenerate: @escaping (AppReplyPage) -> Void) {
        self.message = message
        self.pages = pages
        self.onRegenerate = onRegenerate
    }

    public var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: 12) {
                Text("The reply keeps its text up to the chosen point and the model writes a new tail from there. The point was captured as the reply streamed, so this costs no prefill.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)

                ScrollView {
                    VStack(alignment: .leading, spacing: 8) {
                        // Newest first: regenerating near the end of a reply
                        // is the common case.
                        ForEach(pages.pages.reversed()) { page in
                            Button {
                                onRegenerate(page)
                                dismiss()
                            } label: {
                                pageRow(page)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }
            .padding(20)
            .navigationTitle("Regenerate from Here")
            #if canImport(UIKit)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
            }
        }
        .frame(minWidth: 480, minHeight: 360)
    }

    private func pageRow(_ page: AppReplyPage) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Token \(page.replyTokenOffset)")
                    .font(.callout.weight(.medium))
                Spacer()
                Text("\(page.textLength) characters kept")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Text(preview(page))
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .multilineTextAlignment(.leading)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.secondary.opacity(0.06),
                    in: RoundedRectangle(cornerRadius: 8))
        .overlay {
            RoundedRectangle(cornerRadius: 8)
                .stroke(.separator.opacity(0.6), lineWidth: 0.5)
        }
        .contentShape(RoundedRectangle(cornerRadius: 8))
    }

    /// The end of the text the reply keeps, which is the point the new tail
    /// will continue from.
    private func preview(_ page: AppReplyPage) -> String {
        let cut = min(max(page.textLength, 0), message.text.count)
        let kept = message.text.prefix(cut)
        let tail = String(kept.suffix(80))
        return cut > 80 ? "…" + tail : tail
    }
}
