import SwiftUI
#if canImport(AppKit)
import AppKit
#elseif canImport(UIKit)
import UIKit
#endif

/// Static HTML preview for chat answers and the Code file pane.
///
/// This uses Foundation's HTML importer rather than WebKit: the app also runs
/// as a bare SwiftPM executable (snapshots and development), where WebKit's
/// content process is unreliable. Scripts do not run, which is the safer
/// default for model-authored HTML; the caller can offer "Open in Browser" for
/// full CSS and JavaScript.
public struct HTMLPreviewView: View {
    public let html: String
    public let baseURL: URL?

    public init(html: String, baseURL: URL? = nil) {
        self.html = html
        self.baseURL = baseURL
    }

    public var body: some View {
        HTMLTextView(html: html, baseURL: baseURL)
    }
}

#if canImport(AppKit)
private struct HTMLTextView: NSViewRepresentable {
    let html: String
    let baseURL: URL?

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSScrollView()
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = false
        scroll.autohidesScrollers = true
        scroll.borderType = .noBorder
        // HTML imported by Foundation assumes a light page. Drawing the page
        // on white keeps dark text readable in the app's dark appearance.
        scroll.drawsBackground = true
        scroll.backgroundColor = .white

        let textView = NSTextView()
        textView.isEditable = false
        textView.isSelectable = true
        textView.isRichText = true
        textView.drawsBackground = true
        textView.backgroundColor = .white
        textView.textContainerInset = NSSize(width: 18, height: 18)
        textView.isVerticallyResizable = true
        textView.isHorizontallyResizable = false
        textView.autoresizingMask = [.width]
        textView.minSize = NSSize(width: 0, height: 0)
        textView.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude,
                                  height: CGFloat.greatestFiniteMagnitude)
        textView.textContainer?.widthTracksTextView = true
        textView.textContainer?.containerSize = NSSize(
            width: 0,
            height: CGFloat.greatestFiniteMagnitude)
        scroll.documentView = textView
        load(into: textView, coordinator: context.coordinator)
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let textView = scroll.documentView as? NSTextView else { return }
        if context.coordinator.html != html
            || context.coordinator.baseURL != baseURL {
            load(into: textView, coordinator: context.coordinator)
        }
    }

    private func load(into view: NSTextView, coordinator: Coordinator) {
        coordinator.html = html
        coordinator.baseURL = baseURL
        guard let data = html.data(using: .utf8) else {
            view.string = html
            return
        }
        var options: [NSAttributedString.DocumentReadingOptionKey: Any] = [
            .documentType: NSAttributedString.DocumentType.html,
            .characterEncoding: String.Encoding.utf8.rawValue,
        ]
        if let baseURL { options[.baseURL] = baseURL }
        if let attributed = try? NSAttributedString(
            data: data, options: options, documentAttributes: nil) {
            view.textStorage?.setAttributedString(attributed)
        } else {
            view.string = html
        }
        // The offscreen snapshot and a freshly created text view otherwise
        // paint the whole document as a selection.
        view.setSelectedRange(NSRange(location: 0, length: 0))
    }

    final class Coordinator {
        var html: String?
        var baseURL: URL?
    }
}
#elseif canImport(UIKit)
private struct HTMLTextView: UIViewRepresentable {
    let html: String
    let baseURL: URL?

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> UITextView {
        let view = UITextView()
        view.isEditable = false
        view.isSelectable = true
        view.isScrollEnabled = true
        view.backgroundColor = .white
        view.isOpaque = true
        view.textContainerInset = UIEdgeInsets(top: 16, left: 16,
                                               bottom: 16, right: 16)
        load(into: view, coordinator: context.coordinator)
        return view
    }

    func updateUIView(_ view: UITextView, context: Context) {
        if context.coordinator.html != html
            || context.coordinator.baseURL != baseURL {
            load(into: view, coordinator: context.coordinator)
        }
    }

    private func load(into view: UITextView, coordinator: Coordinator) {
        coordinator.html = html
        coordinator.baseURL = baseURL
        guard let data = html.data(using: .utf8) else {
            view.text = html
            return
        }
        var options: [NSAttributedString.DocumentReadingOptionKey: Any] = [
            .documentType: NSAttributedString.DocumentType.html,
            .characterEncoding: String.Encoding.utf8.rawValue,
        ]
        // UIKit's option set has no `.baseURL`; the importer resolves
        // nothing from it there anyway.
        if let attributed = try? NSAttributedString(
            data: data, options: options, documentAttributes: nil) {
            view.attributedText = attributed
            view.selectedRange = NSRange(location: 0, length: 0)
        } else {
            view.text = html
        }
    }

    final class Coordinator {
        var html: String?
        var baseURL: URL?
    }
}
#endif
