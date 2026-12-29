import SwiftUI
#if canImport(AppKit)
import AppKit
#endif

/// Read-only code viewer. A text view, not a stack of SwiftUI `Text` rows:
/// source files routinely run to thousands of lines, and the snapshot harness
/// needs the content to lay out offscreen.
public struct CodeTextView: View {
    public let text: String
    public let language: String?

    public init(text: String, language: String? = nil) {
        self.text = text
        self.language = language
    }

    public var body: some View {
        #if canImport(AppKit)
        CodeNSTextView(text: text, language: language)
        #else
        ScrollView([.horizontal, .vertical]) {
            Text(text)
                .font(.system(.body, design: .monospaced))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
        }
        #endif
    }
}

/// Unified diff with plus/minus coloring. The diff itself is plain text; the
/// coloring is applied as attributes so selection and copying still return the
/// original patch.
public struct CodeDiffTextView: View {
    public let text: String

    public init(text: String) {
        self.text = text
    }

    public var body: some View {
        #if canImport(AppKit)
        CodeDiffNSTextView(text: text)
        #else
        ScrollView([.horizontal, .vertical]) {
            Text(text)
                .font(.system(.caption, design: .monospaced))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
        }
        #endif
    }
}

#if canImport(AppKit)
private struct CodeNSTextView: NSViewRepresentable {
    let text: String
    let language: String?

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSScrollView()
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = true
        scroll.autohidesScrollers = true
        scroll.borderType = .noBorder
        scroll.drawsBackground = false

        let textView = NSTextView()
        textView.isEditable = false
        textView.isSelectable = true
        textView.isRichText = true
        textView.drawsBackground = false
        textView.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        textView.textColor = .labelColor
        textView.textContainerInset = NSSize(width: 10, height: 10)
        textView.isVerticallyResizable = true
        textView.isHorizontallyResizable = true
        textView.autoresizingMask = [.height]
        textView.minSize = NSSize(width: 0, height: 0)
        textView.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude,
                                  height: CGFloat.greatestFiniteMagnitude)
        textView.textContainer?.widthTracksTextView = false
        textView.textContainer?.containerSize = NSSize(
            width: CGFloat.greatestFiniteMagnitude,
            height: CGFloat.greatestFiniteMagnitude)
        textView.string = text
        CodeSyntaxHighlighter.apply(to: textView, text: text,
                                    language: language)
        scroll.documentView = textView
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let textView = scroll.documentView as? NSTextView else { return }
        if textView.string != text {
            textView.string = text
            CodeSyntaxHighlighter.apply(to: textView, text: text,
                                        language: language)
        }
    }
}

private enum CodeSyntaxHighlighter {
    private static let stringPatterns = [
        #""(?:\\.|[^"\\])*""#,
        #"'(?:\\.|[^'\\])*'"#,
        #"`(?:\\.|[^`\\])*`"#,
    ]

    static func apply(to textView: NSTextView, text: String,
                      language: String?) {
        guard let storage = textView.textStorage else { return }
        let nsText = text as NSString
        let full = NSRange(location: 0, length: nsText.length)
        let font = NSFont.monospacedSystemFont(ofSize: 12, weight: .regular)
        storage.setAttributes([
            .font: font,
            .foregroundColor: NSColor.labelColor,
        ], range: full)
        guard let rawLanguage = language?.lowercased(),
              !rawLanguage.isEmpty, nsText.length <= 300_000 else { return }
        let language = normalized(rawLanguage)

        let stringRanges = ranges(stringPatterns, in: nsText)
        let commentRanges = commentPatterns(for: language)
            .flatMap { ranges([$0], in: nsText) }
            .filter { !intersects($0, stringRanges) }
        let protected = stringRanges + commentRanges
        apply(NSColor.systemGreen, stringRanges, to: storage)
        apply(NSColor.secondaryLabelColor, commentRanges, to: storage)

        let keywordWords = keywords(for: language)
        if !keywordWords.isEmpty {
            let pattern = "\\b(?:" + keywordWords.joined(separator: "|") + ")\\b"
            let keywordRanges = ranges([pattern], in: nsText)
                .filter { !intersects($0, protected) }
            apply(NSColor.systemPurple, keywordRanges, to: storage)
        }

        if language != "markdown" {
            let numberRanges = ranges([
                #"\b(?:0x[0-9A-Fa-f]+|\d+(?:\.\d+)?)\b"#,
            ], in: nsText).filter { !intersects($0, protected) }
            apply(NSColor.systemOrange, numberRanges, to: storage)
        }

        if ["swift", "java", "kotlin", "rust", "go", "c", "cpp"].contains(language) {
            let typeRanges = ranges([#"\b[A-Z][A-Za-z0-9_]*\b"#],
                                    in: nsText)
                .filter { !intersects($0, protected) }
            apply(NSColor.systemTeal, typeRanges, to: storage)
        }

        if ["html", "svg", "xml"].contains(language) {
            let tagRanges = ranges([#"</?[A-Za-z][^>]*>"#], in: nsText)
                .filter { !intersects($0, protected) }
            apply(NSColor.systemPink, tagRanges, to: storage)
        }

        if language == "markdown" {
            let headingRanges = ranges([#"^#{1,6} .*$"#], in: nsText)
            apply(NSColor.systemBlue, headingRanges, to: storage)
            let codeRanges = ranges([#"`[^`]+`"#], in: nsText)
            apply(NSColor.systemGreen, codeRanges, to: storage)
            let linkRanges = ranges([#"\[[^\]]+\]\([^)]+\)"#], in: nsText)
            apply(NSColor.systemBlue, linkRanges, to: storage)
        }
    }

    private static func normalized(_ language: String) -> String {
        switch language {
        case "py", "python": return "python"
        case "js", "javascript", "jsx": return "javascript"
        case "ts", "typescript", "tsx": return "typescript"
        case "sh", "zsh", "bash": return "bash"
        case "html", "htm": return "html"
        case "xml": return "xml"
        case "c++", "cc", "cpp", "cxx", "hpp": return "cpp"
        default: return language
        }
    }

    private static func commentPatterns(for language: String) -> [String] {
        switch language {
        case "python", "bash", "ruby", "yaml", "ini":
            return [#"#.*"#]
        case "sql":
            return [#"--.*"#, #"/\*[\s\S]*?\*/"#]
        case "html", "xml", "svg":
            return [#"<!--[\s\S]*?-->"#]
        case "markdown":
            return []
        case "json":
            return []
        default:
            return [#"//.*"#, #"/\*[\s\S]*?\*/"#]
        }
    }

    private static func keywords(for language: String) -> [String] {
        switch language {
        case "swift":
            return words("func let var if else for while return class struct enum protocol extension import guard switch case default break continue public private internal static init deinit try catch throw throws async await some any nil true false")
        case "python":
            return words("def class if elif else for while return import from as with try except finally raise lambda in is not and or None True False pass break continue yield async await global nonlocal")
        case "javascript", "typescript":
            return words("function const let var if else for while return class extends new import export from async await try catch throw typeof instanceof interface type enum public private readonly null undefined true false")
        case "bash":
            return words("if then else fi for do done case esac function in echo export local return exit")
        case "c", "cpp":
            return words("int char void float double struct class if else for while return switch case break continue const static public private namespace using include define true false nullptr")
        case "rust":
            return words("fn let mut if else match for while loop return struct enum impl trait use pub mod const static async await move ref self Self true false")
        case "go":
            return words("func var const type struct interface if else for range return package import defer go select case switch map chan true false nil")
        case "java", "kotlin":
            return words("public private protected class interface extends implements static final void int String if else for while return new true false null import package try catch throw")
        case "ruby":
            return words("def end class module if elsif else unless while do return require attr_accessor true false nil")
        case "sql":
            return words("select from where join on group by order insert into values update set delete create table and or not null")
        case "json":
            return words("true false null")
        default:
            return []
        }
    }

    private static func words(_ source: String) -> [String] {
        source.split(separator: " ").map(String.init)
    }

    private static func ranges(_ patterns: [String],
                               in text: NSString) -> [NSRange] {
        let full = NSRange(location: 0, length: text.length)
        var result: [NSRange] = []
        for pattern in patterns {
            guard let regex = try? NSRegularExpression(
                pattern: pattern, options: [.anchorsMatchLines]) else {
                continue
            }
            for match in regex.matches(in: text as String, range: full) {
                if match.range.length > 0 { result.append(match.range) }
            }
        }
        return result
    }

    private static func intersects(_ range: NSRange,
                                   _ ranges: [NSRange]) -> Bool {
        ranges.contains { NSIntersectionRange(range, $0).length > 0 }
    }

    private static func apply(_ color: NSColor, _ ranges: [NSRange],
                              to storage: NSTextStorage) {
        for range in ranges {
            storage.addAttribute(.foregroundColor, value: color, range: range)
        }
    }
}

private struct CodeDiffNSTextView: NSViewRepresentable {
    let text: String

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSScrollView()
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = true
        scroll.autohidesScrollers = true
        scroll.borderType = .noBorder
        scroll.drawsBackground = false

        let textView = NSTextView()
        textView.isEditable = false
        textView.isSelectable = true
        textView.isRichText = true
        textView.drawsBackground = false
        textView.textContainerInset = NSSize(width: 10, height: 10)
        textView.isVerticallyResizable = true
        textView.isHorizontallyResizable = true
        textView.autoresizingMask = [.height]
        textView.minSize = NSSize(width: 0, height: 0)
        textView.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude,
                                  height: CGFloat.greatestFiniteMagnitude)
        textView.textContainer?.widthTracksTextView = false
        textView.textContainer?.containerSize = NSSize(
            width: CGFloat.greatestFiniteMagnitude,
            height: CGFloat.greatestFiniteMagnitude)
        scroll.documentView = textView
        apply(to: textView)
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let textView = scroll.documentView as? NSTextView else { return }
        if textView.string != text {
            apply(to: textView)
        }
    }

    private func apply(to textView: NSTextView) {
        let font = NSFont.monospacedSystemFont(ofSize: 12, weight: .regular)
        let result = NSMutableAttributedString(string: text)
        let full = NSRange(location: 0, length: result.length)
        result.addAttributes([
            .font: font,
            .foregroundColor: NSColor.labelColor,
        ], range: full)

        (text as NSString).enumerateSubstrings(
            in: NSRange(location: 0, length: (text as NSString).length),
            options: [.byLines, .substringNotRequired]
        ) { _, lineRange, _, _ in
            let line = (text as NSString).substring(with: lineRange)
            let color: NSColor?
            let background: NSColor?
            if line.hasPrefix("+++") || line.hasPrefix("---") {
                color = .secondaryLabelColor
                background = nil
            } else if line.hasPrefix("@@") {
                color = .systemBlue
                background = nil
            } else if line.hasPrefix("+") {
                color = .systemGreen
                background = NSColor.systemGreen.withAlphaComponent(0.08)
            } else if line.hasPrefix("-") {
                color = .systemRed
                background = NSColor.systemRed.withAlphaComponent(0.08)
            } else if line.hasPrefix("diff --git") {
                color = .secondaryLabelColor
                background = nil
            } else {
                color = nil
                background = nil
            }
            if let color {
                result.addAttribute(.foregroundColor, value: color,
                                    range: lineRange)
            }
            if let background {
                result.addAttribute(.backgroundColor, value: background,
                                    range: lineRange)
            }
        }
        textView.textStorage?.setAttributedString(result)
    }
}
#endif
