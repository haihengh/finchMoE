import SwiftUI

/// One extracted document on the draft or on a sent user turn. The chip
/// carries the name and how much text the model actually received; a
/// truncated import says so rather than silently sending less than the file.
struct DocumentAttachmentChip: View {
    let name: String
    let characterCount: Int
    let isTruncated: Bool
    var tint: Color = .secondary
    var onRemove: (() -> Void)? = nil

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "doc.text")
                .font(.caption)
            VStack(alignment: .leading, spacing: 1) {
                Text(name)
                    .font(.caption)
                    .lineLimit(1)
                Text(detail)
                    .font(.caption2)
                    .foregroundStyle(tint.opacity(0.75))
                    .lineLimit(1)
            }
            if let onRemove {
                Button(action: onRemove) {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 14, weight: .semibold))
                        .symbolRenderingMode(.palette)
                        .foregroundStyle(tint, tint.opacity(0.22))
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Remove \(name)")
            }
        }
        .foregroundStyle(tint)
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(tint.opacity(0.12), in: .rect(cornerRadius: 10))
        .frame(maxWidth: 280, alignment: .leading)
    }

    private var detail: String {
        let count = characterCount.formatted()
        return isTruncated ? "\(count) chars, truncated" : "\(count) chars"
    }
}
