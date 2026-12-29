import SwiftUI

public enum CodePane: String, CaseIterable, Identifiable, Sendable {
    case chat
    case file
    case changes

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .chat: return "Chat"
        case .file: return "File"
        case .changes: return "Changes"
        }
    }

    public var systemImage: String {
        switch self {
        case .chat: return "bubble.left.and.text.bubble.right"
        case .file: return "doc.text"
        case .changes: return "arrow.triangle.branch"
        }
    }
}

/// The vertical mode rail between the workspace sidebar and the main pane.
/// Letting one pane take the full width is what gives the file viewer room to
/// breathe instead of squeezing it into a fixed inspector column.
public struct CodePaneRail: View {
    @Binding var selection: CodePane
    @Environment(\.finchAccentColor) private var accentColor

    public init(selection: Binding<CodePane>) {
        self._selection = selection
    }

    public var body: some View {
        VStack(spacing: 4) {
            ForEach(CodePane.allCases) { pane in
                paneButton(pane)
            }
            Spacer(minLength: 0)
        }
        .padding(6)
        .background(FinchPlatformColors.underPageBackground)
    }

    private func paneButton(_ pane: CodePane) -> some View {
        let selected = selection == pane
        return Button {
            selection = pane
        } label: {
            VStack(spacing: 4) {
                Image(systemName: pane.systemImage)
                    .font(.system(size: 13, weight: .semibold))
                Text(pane.title)
                    .font(.caption2.weight(selected ? .semibold : .regular))
                    .lineLimit(1)
            }
            .foregroundStyle(selected ? accentColor : Color.secondary)
            .frame(maxWidth: .infinity)
            .padding(.vertical, 9)
            .background {
                if selected {
                    RoundedRectangle(cornerRadius: 7)
                        .fill(accentColor.opacity(0.14))
                }
            }
            .contentShape(RoundedRectangle(cornerRadius: 7))
        }
        .buttonStyle(.plain)
        .help(pane.title)
        .accessibilityLabel("\(pane.title) pane")
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}
