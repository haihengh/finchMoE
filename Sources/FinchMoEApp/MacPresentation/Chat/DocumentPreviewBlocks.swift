import FinchMoEAppCore
import SwiftUI
#if canImport(AppKit)
import AppKit
#endif

/// An HTML fence rendered in the chat window, with a source toggle.
///
/// Inside the packaged app the page runs live in a locked-down WebKit view —
/// JavaScript included, so a three.js scene draws itself — and falls back to
/// the static importer where WebKit's content process is unreliable (the
/// bare SwiftPM executable used for snapshots and development) or when the
/// message already carries enough live pages (`prefersLive` false).
struct HTMLBlockView: View {
    let html: String
    var prefersLive: Bool = true
    var sourceText: String? = nil
    var label: String = "HTML"
    @Environment(\.finchAccentColor) private var accentColor
    @State private var mode: Mode = .rendered

    enum Mode: String, CaseIterable, Identifiable {
        case rendered
        case source

        var id: String { rawValue }
        var title: String { self == .rendered ? "Rendered" : "Source" }
    }

    private var isLive: Bool {
        prefersLive && WebContentPreviewView.isAvailable
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
            Divider()
            content
        }
        .background {
            RoundedRectangle(cornerRadius: 10)
                .fill(FinchPlatformColors.textBackground)
                .overlay {
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(.separator.opacity(0.5), lineWidth: 0.5)
                }
        }
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }

    private var header: some View {
        HStack(spacing: 8) {
            Image(systemName: "globe")
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(.orange)
            Text(label)
                .font(.caption.weight(.semibold))
            Text(isLive ? "live preview" : "static preview")
                .font(.caption2)
                .foregroundStyle(.tertiary)
            Spacer()
            modeSwitch
            #if canImport(AppKit)
            Button {
                openInBrowser()
            } label: {
                Image(systemName: "safari")
                    .font(.system(size: 11, weight: .medium))
            }
            .buttonStyle(.borderless)
            .help("Open in your browser for full CSS and JavaScript")
            .accessibilityLabel("Open HTML in browser")
            #endif
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }

    private var modeSwitch: some View {
        HStack(spacing: 2) {
            ForEach(Mode.allCases) { option in
                let selected = mode == option
                Button(option.title) {
                    mode = option
                }
                .buttonStyle(.plain)
                .font(.caption2.weight(selected ? .semibold : .regular))
                .foregroundStyle(selected ? accentColor : Color.secondary)
                .padding(.horizontal, 7)
                .padding(.vertical, 2)
                .background {
                    if selected {
                        Capsule().fill(accentColor.opacity(0.14))
                    }
                }
            }
        }
        .padding(2)
        .background {
            Capsule().fill(FinchPlatformColors.controlBackground)
        }
    }

    @ViewBuilder
    private var content: some View {
        switch mode {
        case .rendered:
            if isLive {
                WebContentPreviewView(html: html)
                    .frame(minHeight: 200, idealHeight: 360, maxHeight: 560)
            } else {
                HTMLPreviewView(html: html)
                    .frame(minHeight: 160, idealHeight: 300, maxHeight: 520)
            }
        case .source:
            ScrollView([.horizontal, .vertical]) {
                Text(sourceText ?? html)
                    .font(.system(size: 12, design: .monospaced))
                    .textSelection(.enabled)
                    .fixedSize(horizontal: true, vertical: false)
                    .padding(12)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxHeight: 420)
        }
    }

    #if canImport(AppKit)
    private func openInBrowser() {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("finch-preview-\(UUID().uuidString).html")
        do {
            try html.write(to: url, atomically: true, encoding: .utf8)
            NSWorkspace.shared.open(url)
        } catch {
            // Opening is a convenience; the static preview is still visible.
        }
    }
    #endif
}

/// A file the model proposed. The content stays collapsed by default: a whole
/// prototype page is long, and the Apply/Discard bar is where the user acts.
struct FileEditBlockView: View {
    let edit: FinchFileEdit
    @State private var expanded = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: "doc.badge.plus")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(.orange)
                VStack(alignment: .leading, spacing: 1) {
                    Text(edit.path)
                        .font(.callout.weight(.semibold))
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Text("\(edit.lineCount) \(edit.lineCount == 1 ? "line" : "lines") · proposed file")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button(expanded ? "Hide" : "Show") {
                    withAnimation(.easeOut(duration: 0.12)) {
                        expanded.toggle()
                    }
                }
                .buttonStyle(.borderless)
                .font(.caption)
            }

            if expanded {
                ScrollView([.horizontal, .vertical]) {
                    Text(edit.content)
                        .font(.system(size: 12, design: .monospaced))
                        .textSelection(.enabled)
                        .fixedSize(horizontal: true, vertical: false)
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(maxHeight: 320)
                .background {
                    RoundedRectangle(cornerRadius: 7)
                        .fill(FinchPlatformColors.controlBackground)
                }
            }
        }
        .padding(12)
        .background {
            RoundedRectangle(cornerRadius: 10)
                .fill(FinchPlatformColors.textBackground)
                .overlay {
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(.orange.opacity(0.35), lineWidth: 0.7)
                }
        }
    }
}
