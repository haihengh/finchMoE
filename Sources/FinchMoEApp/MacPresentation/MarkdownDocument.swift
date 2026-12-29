import FinchMoEAppCore
import Foundation

/// The pass an answer makes before the markdown parser sees it, and the one
/// thing the parser must not be given at all.
///
/// Two properties of model answers shape this. They are line-oriented — a
/// title, a table row, one bar of a chart per line — while CommonMark joins
/// consecutive lines into a single paragraph, so the line structure has to be
/// restored first. And an answer is mostly prose even when part of it is
/// something SwiftUI has no layout for, so nothing here rejects a whole
/// answer: an image becomes its alt text, a fence the model never closed is
/// closed, and a hand-drawn table is lifted out verbatim.
enum MarkdownSourcePolicy {
    /// One run of lines that should be handed to the markdown parser, or kept
    /// away from it.
    enum Segment: Equatable {
        case markdown(String)
        case verbatim(String)
    }

    static func normalized(_ source: String) -> String {
        var lines = source.components(separatedBy: "\n")
        if let fence = unterminatedFence(in: lines) {
            lines.append(fence)
        }

        var output: [String] = []
        output.reserveCapacity(lines.count)
        var openFence: String?
        for (index, line) in lines.enumerated() {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            let isCodeLine: Bool
            if let fence = openFence {
                isCodeLine = true
                if trimmed.hasPrefix(fence) { openFence = nil }
            } else if let fence = fenceMarker(of: trimmed) {
                isCodeLine = true
                openFence = fence
            } else {
                isCodeLine = false
            }

            // A source line break is a line break to the reader: the model
            // writes one line per paragraph, and a chart, a column of numbers
            // or a list written by hand only reads correctly if the breaks
            // survive. CommonMark would fold them into one paragraph, so they
            // are promoted to hard breaks.
            let next = index + 1 < lines.count ? lines[index + 1] : ""
            let keepsBreak = !isCodeLine
                && !trimmed.isEmpty
                && !next.trimmingCharacters(in: .whitespaces).isEmpty
            output.append(keepsBreak ? line + "  " : line)
        }

        return replacingImages(in: output.joined(separator: "\n"))
    }

    /// Splits an answer into what the markdown parser can lay out well and
    /// what it would flatten.
    ///
    /// A hand-drawn table or chart is the second kind. It is drawn with box
    /// characters and aligned spaces, and the parser strips the indentation
    /// that holds it together and reflows its lines like prose, so it is
    /// lifted out line for line and shown in a monospace panel instead. The
    /// lines are classified as the model wrote them; only the markdown
    /// segments are normalized afterwards.
    static func segments(of source: String) -> [Segment] {
        let lines = source.components(separatedBy: "\n")
        var kinds = Array(repeating: SegmentKind.markdown, count: lines.count)
        let fenced = fencedLines(in: lines)

        var index = 0
        while index < lines.count {
            guard !fenced[index], !isBlank(lines[index]) else {
                index += 1
                continue
            }
            var end = index
            while end < lines.count, !fenced[end], !isBlank(lines[end]) {
                end += 1
            }
            markDrawing(in: index..<end, lines: lines, kinds: &kinds)
            index = end
        }

        var segments: [Segment] = []
        var start = 0
        for index in 1...lines.count where index == lines.count
            || kinds[index] != kinds[start] {
            let text = lines[start..<index].joined(separator: "\n")
            segments.append(kinds[start] == .verbatim ? .verbatim(text) : .markdown(text))
            start = index
        }
        return segments
    }

    /// The model writes `**Label**` lines that mean "heading" to a reader but
    /// are one paragraph to the parser; a blank line after them restores the
    /// intended break. The two trailing spaces `normalized` adds are absorbed
    /// by the `[ \t]*` before the newline.
    static func separatingBoldOnlyLines(_ source: String) -> String {
        source.replacingOccurrences(
            of: #"(?m)^([ \t]*\*\*[^*\n]+\*\*[ \t]*)\n(?=\S)"#,
            with: "$1\n\n",
            options: .regularExpression)
    }

    static func parsed(_ source: String) throws -> AttributedString {
        try AttributedString(
            markdown: separatingBoldOnlyLines(source),
            options: .init(
                interpretedSyntax: .full,
                failurePolicy: .returnPartiallyParsedIfPossible))
    }

    static func containsTable(_ parsed: AttributedString) -> Bool {
        parsed.runs.contains { run in
            run.presentationIntent?.components.contains { component in
                switch component.kind {
                case .table, .tableHeaderRow, .tableRow, .tableCell:
                    return true
                default:
                    return false
                }
            } == true
        }
    }

    // MARK: - Fences

    /// Returns the marker of a fence the answer opens and never closes, which
    /// is how an answer that ran out of tokens usually ends. CommonMark runs
    /// such a fence to the end of the document anyway; saying so keeps the
    /// code after it in a code panel instead of leaving the parser to treat
    /// the rest of the answer as prose.
    private static func unterminatedFence(in lines: [String]) -> String? {
        var openFence: String?
        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if let fence = openFence {
                if trimmed.hasPrefix(fence) { openFence = nil }
            } else if let fence = fenceMarker(of: trimmed) {
                openFence = fence
            }
        }
        return openFence
    }

    private static func fencedLines(in lines: [String]) -> [Bool] {
        var fenced = Array(repeating: false, count: lines.count)
        var openFence: String?
        for (index, line) in lines.enumerated() {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if let fence = openFence {
                fenced[index] = true
                if trimmed.hasPrefix(fence) { openFence = nil }
            } else if let fence = fenceMarker(of: trimmed) {
                fenced[index] = true
                openFence = fence
            }
        }
        return fenced
    }

    private static func fenceMarker(of trimmedLine: String) -> String? {
        if trimmedLine.hasPrefix("```") { return "```" }
        if trimmedLine.hasPrefix("~~~") { return "~~~" }
        return nil
    }

    // MARK: - Drawings

    private enum SegmentKind {
        case markdown
        case verbatim
    }

    /// Marks the lines of a run that the parser would destroy.
    ///
    /// A drawing is two or more lines carrying box-drawing or block
    /// characters, or an ASCII frame drawn with `+--`. The run is the whole
    /// group of lines those sit in — a chart's axis labels and title are part
    /// of it even though they carry no box characters — minus any leading or
    /// trailing line that starts a markdown block, so a `## Latency` sitting
    /// directly above a drawn table still renders as a heading.
    private static func markDrawing(
        in range: Range<Int>,
        lines: [String],
        kinds: inout [SegmentKind]
    ) {
        // A markdown table is a table; only what the parser cannot see is a
        // drawing.
        guard !range.contains(where: { isTableDelimiter(lines[$0]) }) else { return }

        let drawn = drawnLines(in: range, lines: lines)
        guard drawn.count >= 2, let first = drawn.first, let last = drawn.last else {
            return
        }

        var start = range.lowerBound
        while start < first, isBlockStart(lines[start]) || isAdjacentProse(lines[start]) {
            start += 1
        }
        var end = range.upperBound - 1
        while end > last, isBlockStart(lines[end]) || isAdjacentProse(lines[end]) {
            end -= 1
        }
        for index in start...end { kinds[index] = .verbatim }
    }

    /// A sentence that happens to sit against a drawing belongs to the prose
    /// around it. A sentence that is *indented* — an axis label, a legend —
    /// belongs to the drawing, and a fragment like `tok/s` is a label too.
    private static func isAdjacentProse(_ line: String) -> Bool {
        guard let first = line.first, first != " ", first != "\t" else { return false }
        guard let last = line.last, last == "." || last == "!" || last == "?" else {
            return false
        }
        return line.contains(" ")
    }

    /// The lines of a run that are actually drawn, not just decorated.
    ///
    /// A sentence can carry a couple of `─` characters where a writer would
    /// use a dash, so carrying drawing characters is not enough on its own: a
    /// drawn line also has to *line up* with another one — two bars of a chart
    /// start at the same column, a table's rows share their edges. Prose does
    /// not, and is left to the markdown parser.
    private static func drawnLines(in range: Range<Int>, lines: [String]) -> [Int] {
        let candidates = range
            .filter { isDrawingLine(lines[$0]) }
            .map { ($0, drawingColumns(lines[$0])) }
        guard candidates.count >= 2 else { return [] }

        return candidates.filter { candidate in
            candidates.filter {
                !$0.1.isDisjoint(with: candidate.1)
            }.count >= 2
        }.map(\.0)
    }

    /// Where a line's drawing characters sit, by character offset.
    private static func drawingColumns(_ line: String) -> Set<Int> {
        var columns: Set<Int> = []
        for (offset, character) in line.enumerated() {
            if character.unicodeScalars.count == 1,
               let scalar = character.unicodeScalars.first?.value,
               (0x2500...0x257F).contains(scalar)
                || (0x2580...0x259F).contains(scalar) {
                columns.insert(offset)
            } else if character == "+" || character == "-" || character == "|" {
                columns.insert(offset)
            }
        }
        return columns
    }

    private static func isDrawingLine(_ line: String) -> Bool {
        // A list bulleted with a glyph is a list, not a drawing, and it would
        // otherwise line up well enough to pass for one.
        guard !isBlockStart(line) else { return false }

        var glyphs = 0
        for scalar in line.unicodeScalars {
            switch scalar.value {
            case 0x2500...0x257F, 0x2580...0x259F: glyphs += 1
            default: break
            }
        }
        if glyphs >= 2 || line.contains("+--") || line.contains("--+") {
            return true
        }

        // A row of a pipe table the model drew without a delimiter row. Both
        // ends are piped, which is what separates a table from a shell
        // pipeline written into a sentence.
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        return trimmed.hasPrefix("|") && trimmed.hasSuffix("|")
            && trimmed.filter { $0 == "|" }.count >= 2
    }

    /// True for the `|---|---|` row that makes a pipe table a table. It has to
    /// contain a pipe: `---` on its own is a thematic break.
    private static func isTableDelimiter(_ line: String) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard trimmed.contains("|") else { return false }

        var cells = 0
        for cell in trimmed.split(separator: "|", omittingEmptySubsequences: false) {
            var body = Substring(cell.trimmingCharacters(in: .whitespaces))
            guard !body.isEmpty else { continue }
            if body.hasPrefix(":") { body = body.dropFirst() }
            if body.hasSuffix(":") { body = body.dropLast() }
            guard body.count >= 2, body.allSatisfy({ $0 == "-" }) else { return false }
            cells += 1
        }
        return cells > 0
    }

    private static func isBlockStart(_ line: String) -> Bool {
        let trimmed = line.drop { $0 == " " || $0 == "\t" }
        guard let first = trimmed.first else { return false }

        if first == ">" { return true }
        if first == "-" || first == "*" || first == "+" {
            return trimmed.dropFirst().first == " " || trimmed.allSatisfy { $0 == first }
        }
        if first == "#" {
            let marks = trimmed.prefix { $0 == "#" }
            let rest = trimmed.dropFirst(marks.count)
            return marks.count <= 6 && (rest.isEmpty || rest.first == " ")
        }
        if first.isNumber {
            let digits = trimmed.prefix { $0.isNumber }
            let rest = trimmed.dropFirst(digits.count)
            return rest.hasPrefix(". ") || rest.hasPrefix(") ")
        }
        return false
    }

    private static func isBlank(_ line: String) -> Bool {
        line.allSatisfy { $0 == " " || $0 == "\t" }
    }

    /// There is nothing to load, so the alt text is what the reader gets; an
    /// image with no alt text at least says what it pointed at.
    ///
    /// Which of the two it is has to be decided per match, and replacements
    /// are applied back to front so that each match's range is still the one
    /// the expression reported.
    private static func replacingImages(in source: String) -> String {
        guard source.contains("!["),
              let expression = try? NSRegularExpression(
                pattern: #"!\[([^\]]*)\]\(([^)\s]*)[^)]*\)"#) else {
            return source
        }
        let matches = expression.matches(
            in: source,
            range: NSRange(source.startIndex..., in: source))
        guard !matches.isEmpty else { return source }

        var output = source
        for match in matches.reversed() {
            guard let whole = Range(match.range, in: output),
                  let alt = Range(match.range(at: 1), in: output),
                  let url = Range(match.range(at: 2), in: output) else {
                continue
            }
            let text = String(output[alt])
            output.replaceSubrange(
                whole,
                with: text.isEmpty ? String(output[url]) : text)
        }
        return output
    }
}

/// The block structure of one answer.
///
/// A chat bubble wants headings, list indent, code panels, tables and quotes
/// laid out as separate views, which a single `AttributedString` cannot
/// express in SwiftUI (it drops paragraph styles). Parsing into blocks keeps
/// the inline styling from Foundation's markdown parser and hands the layout
/// to SwiftUI.
public struct MarkdownDocument: Equatable, Sendable {
    /// How a table column lines up, from the `:--` / `--:` markers the model
    /// wrote in the delimiter row.
    public enum ColumnAlignment: Equatable, Sendable {
        case leading
        case center
        case trailing
    }

    public enum Block: Equatable, Sendable {
        case paragraph(AttributedString)
        case heading(level: Int, text: AttributedString)
        case code(String)
        /// A raw `finch-chart` JSON body, as supplied by the model.
        case chart(String)
        /// An HTML fence the model wrote, rendered as a preview.
        case html(String)
        /// A standalone SVG fence, rendered through the HTML preview wrapper.
        case svg(String)
        /// A complete file the model proposed in a `finch-file` fence.
        case fileEdit(FinchFileEdit)
        case quote(AttributedString)
        case listItem(marker: String, indent: Int, text: AttributedString)
        case thematicBreak
        case table(
            header: [AttributedString],
            rows: [[AttributedString]],
            alignments: [ColumnAlignment])
    }

    public let blocks: [Block]
    /// True when some of the answer could not be parsed and was kept as plain
    /// text. Parsing degrades one construct at a time, so this is rare: an
    /// unfinished fence, a table or an image no longer costs the whole answer.
    public let usedRawFallback: Bool

    public init(blocks: [Block], usedRawFallback: Bool) {
        self.blocks = blocks
        self.usedRawFallback = usedRawFallback
    }

    public static let empty = MarkdownDocument(blocks: [], usedRawFallback: false)

    public var isEmpty: Bool { blocks.isEmpty }

    public static func parse(_ source: String) -> MarkdownDocument {
        guard !source.isEmpty else { return .empty }

        var output: [Block] = []
        var usedRawFallback = false
        for piece in specialPieces(of: source) {
            switch piece {
            case .chart(let spec):
                output.append(.chart(spec))
            case .html(let html):
                output.append(.html(html))
            case .svg(let svg):
                output.append(.svg(svg))
            case .fileEdit(let edit):
                output.append(.fileEdit(edit))
            case .markdown(let text):
                appendMarkdownBlocks(text, to: &output,
                                     usedRawFallback: &usedRawFallback)
            }
        }

        guard !output.isEmpty else { return raw(source) }
        return MarkdownDocument(blocks: output, usedRawFallback: usedRawFallback)
    }

    private static func appendMarkdownBlocks(
        _ source: String,
        to output: inout [Block],
        usedRawFallback: inout Bool
    ) {
        guard !source.isEmpty else { return }
        for segment in MarkdownSourcePolicy.segments(of: source) {
            switch segment {
            case .verbatim(let text):
                // Taken from the answer as written: a drawing is only itself
                // line for line, and normalizing it would rewrite its lines.
                guard !text.isEmpty else { continue }
                output.append(.code(text))
            case .markdown(let text):
                guard !text.isEmpty else { continue }
                let text = MarkdownSourcePolicy.normalized(text)
                guard let parsed = try? MarkdownSourcePolicy.parsed(text) else {
                    output.append(.paragraph(AttributedString(text)))
                    usedRawFallback = true
                    continue
                }
                output.append(contentsOf: blocks(from: parsed))
            }
        }
    }

    private enum SpecialPiece {
        case markdown(String)
        case chart(String)
        case html(String)
        case svg(String)
        case fileEdit(FinchFileEdit)
    }

    private struct Fence {
        var character: Character
        var count: Int
        var info: String
    }

    /// Lifts chart, HTML, and proposed-file fences out before the markdown
    /// parser sees them. A closed `finch-chart` fence always reaches the chart
    /// view so invalid JSON gets a readable warning; an unclosed chart fence is
    /// recovered once its body holds enough complete JSON to draw. HTML and
    /// file proposals require a closing fence, so a half-streamed page is
    /// never rendered or written.
    private static func specialPieces(of source: String) -> [SpecialPiece] {
        let lines = source.components(separatedBy: "\n")
        var pieces: [SpecialPiece] = []
        var buffer: [String] = []
        var index = 0

        func flushMarkdown() {
            guard !buffer.isEmpty else { return }
            pieces.append(.markdown(buffer.joined(separator: "\n")))
            buffer.removeAll(keepingCapacity: true)
        }

        while index < lines.count {
            let line = lines[index]
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard let opening = fence(in: trimmed) else {
                // The model sometimes writes a whole page with no fence at
                // all. A complete document (opening `<!DOCTYPE html>` or
                // `<html>`, closing `</html>`) is lifted like a fenced one,
                // so it renders instead of reading as prose.
                if isHTMLDocumentStart(trimmed) {
                    if let documentEnd = bareHTMLDocumentEnd(from: index,
                                                             in: lines) {
                        flushMarkdown()
                        pieces.append(.html(
                            lines[(index + 1)..<documentEnd]
                                .joined(separator: "\n")))
                        index = documentEnd + 1
                        continue
                    }
                    // No closing `</html>` before the answer ends: the
                    // message ran out of tokens mid-page (these scenes are
                    // thousands of tokens long). The rest of the answer IS
                    // the document — browsers render truncated HTML
                    // tolerantly, so lift it and let the preview show what
                    // there is. The structural-tag test keeps a prose
                    // sentence that merely mentions `<html>` from becoming
                    // a page.
                    if looksLikeTruncatedHTMLDocument(after: index,
                                                      in: lines) {
                        flushMarkdown()
                        pieces.append(.html(
                            lines[(index + 1)...].joined(separator: "\n")))
                        index = lines.count
                        continue
                    }
                }
                buffer.append(line)
                index += 1
                continue
            }

            let language = opening.info.split(whereSeparator: {
                $0 == " " || $0 == "\t"
            }).first.map(String.init)?.lowercased() ?? ""

            var body: [String] = []
            var cursor = index + 1
            var closed = false
            while cursor < lines.count {
                if isClosingFence(lines[cursor], for: opening) {
                    closed = true
                    break
                }
                body.append(lines[cursor])
                cursor += 1
            }

            let bodyText = body.joined(separator: "\n")
            let chartLanguage = language == ChartPrompt.fenceLanguage
                || language == "chart"
            let looksLikeChart = (chartLanguage || language == "json")
                && FinchChartSpec.parse(bodyText) != nil
            let isJSONChart = language == "json" && looksLikeChart
            let rendersChart = chartLanguage ? (closed || looksLikeChart)
                                             : isJSONChart
            let isHTML = language == "html" || language == "htm"
            let isSVG = language == "svg"
            let fileEdit = closed
                ? FinchFileEditParser.path(fromFenceInfo: opening.info).map {
                    FinchFileEdit(
                        path: $0,
                        content: FinchFileEditParser.normalizedContent(
                            bodyText))
                }
                : nil

            if rendersChart {
                flushMarkdown()
                pieces.append(.chart(bodyText))
                index = closed ? cursor + 1 : lines.count
            } else if closed, isHTML, Self.hasVisibleHTMLContent(bodyText) {
                flushMarkdown()
                pieces.append(.html(bodyText))
                index = cursor + 1
            } else if closed, isSVG {
                flushMarkdown()
                pieces.append(.svg(bodyText))
                index = cursor + 1
            } else if closed, let fileEdit {
                flushMarkdown()
                pieces.append(.fileEdit(fileEdit))
                index = cursor + 1
            } else {
                let end = closed ? cursor : lines.count - 1
                buffer.append(contentsOf: lines[index...end])
                index = closed ? cursor + 1 : lines.count
            }
        }

        flushMarkdown()
        return pieces
    }

    private static func fence(in trimmed: String) -> Fence? {
        guard let first = trimmed.first,
              first == "`" || first == "~" else {
            return nil
        }
        let count = trimmed.prefix { $0 == first }.count
        guard count >= 3 else { return nil }
        let info = String(trimmed.dropFirst(count))
            .trimmingCharacters(in: .whitespaces)
        return Fence(character: first, count: count, info: info)
    }

    private static func isClosingFence(_ line: String,
                                       for fence: Fence) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        let run = trimmed.prefix { $0 == fence.character }.count
        guard run >= fence.count else { return false }
        return trimmed.dropFirst(run)
            .trimmingCharacters(in: .whitespaces).isEmpty
    }

    /// Wraps a standalone SVG in a complete HTML page with a readable
    /// canvas, so the live preview shows it centered with `currentColor`
    /// resolving against an explicit light background.
    public static func svgPreviewHTML(_ svg: String) -> String {
        """
        <!doctype html>
        <html><head><meta charset="utf-8"><style>
        :root { color-scheme: light; }
        html, body { height: 100%; margin: 0; }
        body {
          padding: 16px; box-sizing: border-box;
          background: #ffffff; color: #000000;
          display: flex; align-items: center; justify-content: center;
        }
        svg { max-width: 100%; max-height: 100%; width: 100%; height: 100%; }
        </style></head><body>
        \(svg)
        </body></html>
        """
    }

    /// True when an HTML fence has something visible to preview. A snippet
    /// containing only an empty styled wrapper and comments would otherwise
    /// mount a large blank live-preview card; it stays a code block instead.
    static func hasVisibleHTMLContent(_ html: String) -> Bool {
        var text = html
        if let comments = try? NSRegularExpression(
            pattern: "<!--.*?-->",
            options: [.dotMatchesLineSeparators]) {
            let range = NSRange(text.startIndex..<text.endIndex, in: text)
            text = comments.stringByReplacingMatches(
                in: text, range: range, withTemplate: "")
        }
        let lower = text.lowercased()
        let visualTags = [
            "<svg", "<canvas", "<img", "<video", "<iframe", "<picture",
            "<object", "<embed", "<hr", "<input", "<button", "<select",
            "<textarea", "<table",
        ]
        if visualTags.contains(where: { lower.contains($0) }) { return true }
        if let tags = try? NSRegularExpression(pattern: "<[^>]+>") {
            let range = NSRange(text.startIndex..<text.endIndex, in: text)
            text = tags.stringByReplacingMatches(
                in: text, range: range, withTemplate: "")
        }
        return text.contains { !$0.isWhitespace }
    }

    /// The body of the most recent renderable page in an answer — the last
    /// closed `html` fence or the last complete fence-less HTML document,
    /// whichever ends later — or nil. The same cheap line scan a streaming
    /// bubble runs per token: nothing here touches the markdown parser.
    public static func lastRenderableHTML(in source: String) -> String? {
        let lines = source.components(separatedBy: "\n")
        var bestEnd = -1
        var best: String?
        var index = 0
        while index < lines.count {
            let trimmed = lines[index].trimmingCharacters(in: .whitespaces)
            if let opening = fence(in: trimmed) {
                let language = opening.info.split(whereSeparator: {
                    $0 == " " || $0 == "\t"
                }).first.map(String.init)?.lowercased() ?? ""

                var body: [String] = []
                var cursor = index + 1
                var closed = false
                while cursor < lines.count {
                    if isClosingFence(lines[cursor], for: opening) {
                        closed = true
                        break
                    }
                    body.append(lines[cursor])
                    cursor += 1
                }
                if closed, language == "html" || language == "htm",
                   cursor > bestEnd {
                    bestEnd = cursor
                    best = body.joined(separator: "\n")
                } else if closed, language == "svg", cursor > bestEnd {
                    bestEnd = cursor
                    best = Self.svgPreviewHTML(
                        body.joined(separator: "\n"))
                }
                index = closed ? cursor + 1 : lines.count
                continue
            }
            if isHTMLDocumentStart(trimmed),
               let documentEnd = bareHTMLDocumentEnd(from: index, in: lines),
               documentEnd > bestEnd {
                bestEnd = documentEnd
                best = lines[(index + 1)..<documentEnd].joined(separator: "\n")
                index = documentEnd + 1
                continue
            }
            index += 1
        }
        return best
    }

    /// The line a fence-less HTML document opens on.
    private static func isHTMLDocumentStart(_ trimmed: String) -> Bool {
        let lower = trimmed.lowercased()
        return lower.hasPrefix("<!doctype html") || lower.hasPrefix("<html")
    }

    /// The line a fence-less HTML document closes on.
    private static func isHTMLDocumentEnd(_ trimmed: String) -> Bool {
        let lower = trimmed.lowercased()
        return lower == "</html>" || lower.hasPrefix("</html>")
    }

    /// The index of the closing `</html>` of a document that opens at
    /// `start`, or nil while the document is incomplete.
    private static func bareHTMLDocumentEnd(
        from start: Int, in lines: [String]
    ) -> Int? {
        var cursor = start + 1
        while cursor < lines.count {
            if isHTMLDocumentEnd(
                lines[cursor].trimmingCharacters(in: .whitespaces)) {
                return cursor
            }
            cursor += 1
        }
        return nil
    }

    /// Whether everything after `start` looks like an HTML document the
    /// token cap cut short: it carries structural markup — a script, style,
    /// canvas, div or svg element — not just a prose mention of a tag name.
    private static func looksLikeTruncatedHTMLDocument(
        after start: Int, in lines: [String]
    ) -> Bool {
        guard start + 1 < lines.count else { return false }
        let body = lines[(start + 1)...].joined(separator: "\n").lowercased()
        return body.contains("<script")
            || body.contains("<style")
            || body.contains("<canvas")
            || body.contains("<div")
            || body.contains("<svg")
    }

    private static func raw(_ source: String) -> MarkdownDocument {
        MarkdownDocument(
            blocks: [.paragraph(AttributedString(source))],
            usedRawFallback: true)
    }

    /// The body of the last closed `html` fence in an answer, or nil.
    ///
    /// This is the cheap line scan a streaming bubble runs per token: the
    /// full `parse` already requires an HTML fence to be closed, but the
    /// bubble needs to know *now* — while the reply still streams — that a
    /// page just became complete enough to render live. Nothing here touches
    /// the markdown parser, so calling it on every streaming update costs a
    /// line walk, not an `AttributedString`.
    public static func lastClosedHTMLFence(in source: String) -> String? {
        let lines = source.components(separatedBy: "\n")
        var result: String?
        var index = 0
        while index < lines.count {
            let trimmed = lines[index].trimmingCharacters(in: .whitespaces)
            guard let opening = fence(in: trimmed) else {
                index += 1
                continue
            }
            let language = opening.info.split(whereSeparator: {
                $0 == " " || $0 == "\t"
            }).first.map(String.init)?.lowercased() ?? ""

            var body: [String] = []
            var cursor = index + 1
            var closed = false
            while cursor < lines.count {
                if isClosingFence(lines[cursor], for: opening) {
                    closed = true
                    break
                }
                body.append(lines[cursor])
                cursor += 1
            }

            if closed, language == "html" || language == "htm" {
                result = body.joined(separator: "\n")
            }
            // An unclosed fence runs to the end of the answer, so nothing
            // after it can close another one.
            index = closed ? cursor + 1 : lines.count
        }
        return result
    }

    private static func blocks(from parsed: AttributedString) -> [Block] {
        var builder = BlockBuilder()
        var currentIdentity: Int?
        var currentKind: BlockKind?
        var buffer = AttributedString()
        var table: TableAccumulator?

        func flushText() {
            builder.append(kind: currentKind, text: buffer)
            buffer = AttributedString()
        }

        for run in parsed.runs {
            let info = BlockInfo(presentationIntent: run.presentationIntent)

            if let tableID = info.tableID {
                if currentIdentity != nil {
                    flushText()
                    currentIdentity = nil
                    currentKind = nil
                }
                if table?.tableID != tableID {
                    if let finished = table { builder.append(table: finished.build()) }
                    table = TableAccumulator(
                        tableID: tableID,
                        alignments: info.alignments)
                }
                table?.append(
                    column: info.columnIndex,
                    rowID: info.rowID,
                    isHeader: info.isHeaderRow,
                    text: AttributedString(parsed[run.range]))
                continue
            }

            if let finished = table {
                builder.append(table: finished.build())
                table = nil
            }

            if info.identity != currentIdentity {
                flushText()
                currentIdentity = info.identity
                currentKind = info.kind
            }
            guard info.kind != .thematicBreak else { continue }
            var slice = AttributedString(parsed[run.range])
            slice.presentationIntent = nil
            buffer.append(slice)
        }

        flushText()
        if let finished = table { builder.append(table: finished.build()) }
        return builder.blocks
    }
}

private enum BlockKind: Equatable {
    case paragraph
    case heading(Int)
    case code
    case quote
    case unorderedList(indent: Int)
    case orderedList(ordinal: Int, indent: Int)
    case thematicBreak
}

/// The block one run belongs to, and — for a table — where in it.
///
/// Components arrive innermost-first, so a table cell is `tableCell` followed
/// by its row and then the table itself.
private struct BlockInfo {
    let identity: Int
    let kind: BlockKind
    let tableID: Int?
    let rowID: Int
    let columnIndex: Int
    let isHeaderRow: Bool
    let alignments: [MarkdownDocument.ColumnAlignment]

    init(presentationIntent: PresentationIntent?) {
        guard let components = presentationIntent?.components,
              let leaf = components.first else {
            identity = 0
            kind = .paragraph
            tableID = nil
            rowID = 0
            columnIndex = 0
            isHeaderRow = false
            alignments = []
            return
        }

        var headingLevel: Int?
        var code = false
        var quote = false
        var thematicBreak = false
        var ordinal: Int?
        var ordered = false
        var unordered = false
        var listDepth = 0
        var innermostIsOrdered: Bool?
        var table: Int?
        var row: Int?
        var column: Int?
        var header = false
        var alignments: [MarkdownDocument.ColumnAlignment] = []

        for component in components {
            switch component.kind {
            case .header(let level): headingLevel = level
            case .codeBlock: code = true
            case .blockQuote: quote = true
            case .thematicBreak: thematicBreak = true
            case .listItem(let itemOrdinal):
                if ordinal == nil { ordinal = itemOrdinal }
            case .orderedList:
                ordered = true
                listDepth += 1
                // Components come innermost-first, so the first list that
                // turns up is the one this item actually belongs to: a bullet
                // nested under a numbered list is a bullet, not item 1 again.
                if innermostIsOrdered == nil { innermostIsOrdered = true }
            case .unorderedList:
                unordered = true
                listDepth += 1
                if innermostIsOrdered == nil { innermostIsOrdered = false }
            case .table(let columns):
                table = component.identity
                alignments = columns.map { column in
                    switch column.alignment {
                    case .left: return .leading
                    case .center: return .center
                    case .right: return .trailing
                    @unknown default: return .leading
                    }
                }
            case .tableHeaderRow:
                row = component.identity
                header = true
            case .tableRow:
                row = component.identity
            case .tableCell(let columnIndex):
                column = columnIndex
            default: break
            }
        }

        identity = leaf.identity
        tableID = table
        rowID = row ?? 0
        columnIndex = column ?? 0
        isHeaderRow = header

        if thematicBreak {
            kind = .thematicBreak
        } else if let headingLevel {
            kind = .heading(headingLevel)
        } else if code {
            kind = .code
        } else if innermostIsOrdered == true, let ordinal {
            kind = .orderedList(ordinal: ordinal, indent: max(0, listDepth - 1))
        } else if unordered {
            kind = .unorderedList(indent: max(0, listDepth - 1))
        } else if ordered {
            kind = .orderedList(ordinal: ordinal ?? 1, indent: max(0, listDepth - 1))
        } else if quote {
            kind = .quote
        } else {
            kind = .paragraph
        }

        self.alignments = alignments
    }
}

/// Collects a table's runs into rows and cells.
private struct TableAccumulator {
    let tableID: Int
    let alignments: [MarkdownDocument.ColumnAlignment]
    private var rows: [Row] = []

    private struct Row {
        let id: Int
        let isHeader: Bool
        var cells: [Int: AttributedString]
    }

    init(tableID: Int, alignments: [MarkdownDocument.ColumnAlignment]) {
        self.tableID = tableID
        self.alignments = alignments
    }

    mutating func append(
        column: Int,
        rowID: Int,
        isHeader: Bool,
        text: AttributedString
    ) {
        if rows.last?.id != rowID {
            rows.append(Row(id: rowID, isHeader: isHeader, cells: [:]))
        }
        rows[rows.count - 1].cells[column, default: AttributedString()].append(text)
    }

    func build() -> MarkdownDocument.Block {
        let columnCount = max(
            alignments.count,
            rows.map { ($0.cells.keys.max() ?? -1) + 1 }.max() ?? 0)

        func cells(of row: Row) -> [AttributedString] {
            (0..<columnCount).map { row.cells[$0] ?? AttributedString() }
        }

        let header = rows.first { $0.isHeader }.map(cells)
            ?? Array(repeating: AttributedString(), count: columnCount)
        let body = rows.filter { !$0.isHeader }.map(cells)
        return .table(header: header, rows: body, alignments: alignments)
    }
}

private struct BlockBuilder {
    private(set) var blocks: [MarkdownDocument.Block] = []

    mutating func append(kind: BlockKind?, text: AttributedString) {
        guard let kind else { return }
        switch kind {
        case .thematicBreak:
            blocks.append(.thematicBreak)
        case .paragraph:
            guard !isBlank(text) else { return }
            blocks.append(.paragraph(text))
        case .heading(let level):
            guard !isBlank(text) else { return }
            blocks.append(.heading(level: level, text: text))
        case .code:
            let code = String(text.characters)
                .trimmingCharacters(in: .newlines)
            guard !code.isEmpty else { return }
            blocks.append(.code(code))
        case .quote:
            guard !isBlank(text) else { return }
            blocks.append(.quote(text))
        case .unorderedList(let indent):
            guard !isBlank(text) else { return }
            blocks.append(.listItem(marker: "\u{2022}", indent: indent, text: text))
        case .orderedList(let ordinal, let indent):
            guard !isBlank(text) else { return }
            blocks.append(.listItem(
                marker: "\(ordinal).",
                indent: indent,
                text: text))
        }
    }

    mutating func append(table: MarkdownDocument.Block) {
        guard case .table(let header, let rows, _) = table else { return }
        let isEmptyTable = header.allSatisfy(isBlank)
            && rows.allSatisfy { row in row.allSatisfy(isBlank) }
        guard !isEmptyTable else { return }
        blocks.append(table)
    }

    private func isBlank(_ text: AttributedString) -> Bool {
        text.characters.allSatisfy { $0.isWhitespace || $0.isNewline }
    }
}
