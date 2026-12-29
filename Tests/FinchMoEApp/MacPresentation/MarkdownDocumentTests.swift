import FinchMoEAppCore
import Foundation
import Testing
@testable import FinchMoEMacPresentation

@Suite struct MarkdownDocumentTests {
    @Test func parsesAWholeAnswerIntoBlocks() throws {
        let source = """
        # Heading

        A paragraph.

        - first
        - second

        1. one
        2. two

        ```swift
        let answer = 42
        ```

        > quoted text

        ---
        """

        let document = MarkdownDocument.parse(source)

        #expect(!document.usedRawFallback)
        #expect(document.blocks.map(describe) == [
            "heading1:Heading",
            "paragraph:A paragraph.",
            "item\u{2022}0:first",
            "item\u{2022}0:second",
            "item1.0:one",
            "item2.0:two",
            "code:let answer = 42",
            "quote:quoted text",
            "break",
        ])
    }

    @Test func nestedListItemsCarryTheirIndent() throws {
        let document = MarkdownDocument.parse("""
        - outer
          - inner
        """)

        #expect(document.blocks.map(describe) == [
            "item\u{2022}0:outer",
            "item\u{2022}1:inner",
        ])
    }

    /// A bullet under a numbered list is a bullet: components arrive
    /// innermost-first, and the outer list's ordinal used to win.
    @Test func aBulletUnderANumberedListStaysABullet() throws {
        let document = MarkdownDocument.parse("""
        1. outer
           - inner
        """)

        #expect(document.blocks.map(describe) == [
            "item1.0:outer",
            "item\u{2022}1:inner",
        ])
    }

    @Test func inlineEmphasisAndCodeStayAsInlineIntents() throws {
        let document = MarkdownDocument.parse("A **bold**, *italic* and `code` line.")

        let paragraph = try #require(document.blocks.first)
        guard case .paragraph(let text) = paragraph else {
            Issue.record("expected one paragraph, got \(paragraph)")
            return
        }
        let rendered = String(text.characters)
        #expect(!rendered.contains("**"))
        #expect(!rendered.contains("`"))
        let intents = text.runs.compactMap(\.inlinePresentationIntent)
        #expect(intents.contains { $0.contains(.stronglyEmphasized) })
        #expect(intents.contains { $0.contains(.emphasized) })
        #expect(intents.contains { $0.contains(.code) })
    }

    @Test func boldOnlyHeadingLinesKeepTheirBreak() {
        let document = MarkdownDocument.parse(
            "**Origins**\nFieldfares arrive from northern Europe.")

        #expect(document.blocks.map(describe) == [
            "paragraph:Origins",
            "paragraph:Fieldfares arrive from northern Europe.",
        ])
    }

    // MARK: - What used to take the whole answer down with it

    /// An answer that ran out of tokens still renders: the fence runs to the
    /// end of the answer, as CommonMark says it does, instead of turning
    /// everything before it into plain text.
    @Test func anUnfinishedFenceRunsToTheEndOfTheAnswer() {
        let document = MarkdownDocument.parse(
            "Before\n\n```python\nprint('unfinished')")

        #expect(!document.usedRawFallback)
        #expect(document.blocks.map(describe) == [
            "paragraph:Before",
            "code:print('unfinished')",
        ])
    }

    /// Inline and block HTML come through the parser as the literal text they
    /// are, so there is nothing to protect the rest of the answer from.
    @Test func htmlIsKeptAsTextWithoutFallingBack() {
        let samples = [
            "<div>Never interpret this</div>",
            "Set the flag to <true> before running.",
            "Use Array<Int> and Optional<String> in Swift.",
        ]

        for source in samples {
            let document = MarkdownDocument.parse(source)
            #expect(!document.usedRawFallback, "unexpected fallback for \(source)")
            let rendered = document.blocks.map(describe).joined(separator: "\n")
            #expect(rendered.contains(source), "lost text for \(source)")
        }
    }

    @Test func anImageBecomesItsAltText() {
        let document = MarkdownDocument.parse(
            "![remote](https://example.com/image.png)")

        #expect(!document.usedRawFallback)
        #expect(document.blocks.map(describe) == ["paragraph:remote"])
    }

    @Test func anImageWithNoAltTextFallsBackToItsURL() {
        let document = MarkdownDocument.parse(
            "![](https://example.com/image.png)")

        #expect(document.blocks.map(describe) == [
            "paragraph:https://example.com/image.png",
        ])
    }

    // MARK: - Tables

    @Test func aPipeTableParsesAsATable() throws {
        let document = MarkdownDocument.parse("""
        | Model | Params | Speed |
        |:------|-------:|------:|
        | A3B   | 35B    | 11.4  |
        | Dense | 7B     | 30.0  |
        """)

        #expect(!document.usedRawFallback)
        #expect(document.blocks.map(describe) == [
            "table(LTT) <Model|Params|Speed> [A3B|35B|11.4] [Dense|7B|30.0]",
        ])
    }

    /// A table used to cost the answer its headings, its lists and its code.
    @Test func anAnswerWithATableKeepsEverythingAroundIt() {
        let document = MarkdownDocument.parse("""
        ## Comparison

        | Model | Speed |
        |-------|------:|
        | A3B   | 11.4  |

        ### Notes

        - fast
        """)

        #expect(!document.usedRawFallback)
        #expect(document.blocks.map(describe) == [
            "heading2:Comparison",
            "table(LT) <Model|Speed> [A3B|11.4]",
            "heading3:Notes",
            "item\u{2022}0:fast",
        ])
    }

    /// A row shorter than the header still fills its columns, because the view
    /// draws the gridlines on the cells.
    @Test func aRaggedTableIsPaddedToTheHeaderWidth() {
        let document = MarkdownDocument.parse("""
        | A | B | C |
        |---|---|---|
        | 1 | 2 |
        """)

        #expect(document.blocks.map(describe) == [
            "table(LLL) <A|B|C> [1|2|]",
        ])
    }

    // MARK: - Drawings

    /// The model draws tables and charts by hand, and the parser would strip
    /// the indentation that holds them together and reflow the lines.
    @Test func aBoxDrawingIsKeptLineForLine() {
        let drawing = """
        ┌──────────┬────────┐
        │ Stage    │ ms     │
        ├──────────┼────────┤
        │ prefill  │ 1200   │
        └──────────┴────────┘
        """
        let document = MarkdownDocument.parse("## Latency\n\n\(drawing)")

        #expect(!document.usedRawFallback)
        #expect(document.blocks == [
            .heading(level: 2, text: AttributedString("Latency")),
            .code(drawing),
        ])
    }

    @Test func aChartKeepsItsColumnsAndLabels() {
        let chart = """
        tok/s
         40 |          ███
         20 |  ███     ███
          0 +--------------
              Q4_K    Q5_K
        """
        let document = MarkdownDocument.parse("Throughput:\n\n\(chart)")

        #expect(document.blocks == [
            .paragraph(AttributedString("Throughput:")),
            .code(chart),
        ])
    }

    /// A sentence can carry a couple of `─` characters where a writer would
    /// use a dash; it is still a sentence.
    @Test func aSentenceWithDashesIsNotADrawing() {
        let document = MarkdownDocument.parse("""
        ┌──────────┐
        │ Latency  │
        └──────────┘
        The p99 stays under 200ms ─ under load ─ it is fine.
        """)

        #expect(document.blocks.map(describe) == [
            "code:┌──────────┐\n│ Latency  │\n└──────────┘",
            "paragraph:The p99 stays under 200ms ─ under load ─ it is fine.",
        ])
    }

    @Test func aListBulletedWithGlyphsIsStillAList() {
        let document = MarkdownDocument.parse("""
        - ── note one
        - ── note two
        """)

        #expect(document.blocks.map(describe) == [
            "item\u{2022}0:── note one",
            "item\u{2022}0:── note two",
        ])
    }

    @Test func aPipeTableWithNoDelimiterRowIsKeptAsDrawn() {
        let document = MarkdownDocument.parse("""
        | Model | Speed |
        | A3B   | 11.4  |
        """)

        #expect(document.blocks.map(describe) == [
            "code:| Model | Speed |\n| A3B   | 11.4  |",
        ])
    }

    // MARK: - Line structure

    /// CommonMark folds consecutive lines into one paragraph, which is what
    /// used to turn a column of numbers into a sentence.
    @Test func linesKeepTheirBreaks() throws {
        let document = MarkdownDocument.parse("""
        Name      Qty    Price
        apple     3      1.20
        banana    12     0.35
        """)

        let block = try #require(document.blocks.first)
        guard case .paragraph(let text) = block else {
            Issue.record("expected one paragraph, got \(block)")
            return
        }
        #expect(String(text.characters) == """
        Name      Qty    Price
        apple     3      1.20
        banana    12     0.35
        """)
    }

    @Test func fencedCodeIsNeverReflowed() {
        let document = MarkdownDocument.parse("""
        ```text
        a       b
          c   d
        ```
        """)

        #expect(document.blocks == [.code("a       b\n  c   d")])
    }

    @Test func anEmptyAnswerHasNoBlocks() {
        #expect(MarkdownDocument.parse("").isEmpty)
        #expect(!MarkdownDocument.parse("").usedRawFallback)
    }

    @Test func chartFencesBecomeChartBlocks() {
        let source = """
        Here is the trend.

        ```finch-chart
        {"type":"bar","title":"Sales","series":[{"name":"Sales","points":[{"x":"2023","y":10}]}]}
        ```

        Sales rose.
        """
        let document = MarkdownDocument.parse(source)
        let charts = document.blocks.compactMap { block -> String? in
            if case .chart(let raw) = block { return raw }
            return nil
        }
        #expect(charts.count == 1)
        #expect(charts[0].contains("\"type\":\"bar\""))
        #expect(document.blocks.contains { block in
            if case .paragraph(let text) = block {
                return String(text.characters).contains("Here is the trend")
            }
            return false
        })
    }

    @Test func anUnclosedChartFenceWithTrailingProseStaysACodeBlock() {
        let source = """
        Before.

        ```finch-chart
        {"type":"bar","series":[{"points":[{"x":"2023","y":10}]}]}

        After.
        """
        let document = MarkdownDocument.parse(source)
        let hasChart = document.blocks.contains { block in
            if case .chart = block { return true }
            return false
        }
        let hasCode = document.blocks.contains { block in
            if case .code(let code) = block { return code.contains("\"type\"") }
            return false
        }
        #expect(!hasChart)
        #expect(hasCode)
    }

    /// A reply that stops right after its chart JSON (no closing fence) can
    /// still draw the chart once the object is complete.
    @Test func anUnclosedChartFenceWithCompleteJSONRenders() {
        let source = """
        ```finch-chart
        {"type":"bar","series":[{"points":[{"x":"2023","y":10}]}]}
        """
        let document = MarkdownDocument.parse(source)
        #expect(document.blocks.count == 1)
        if document.blocks.count == 1, case .chart = document.blocks[0] {
        } else {
            Issue.record("Expected a chart block")
        }
    }

    /// JSON fences are what the model often writes instead of the requested
    /// tag. Recover one that was cut off after its last complete point.
    @Test func aTruncatedJSONFenceRecoversAChart() {
        let source = """
        ```json
        {"type":"line","title":"Birth Rate","series":[{"name":"US","points":[{"x":1940,"y":18},{"x":1950,"y":25}]},{"name":"DE","points":[{"x":1940,"y":18},{"x":1950,"y":16}]}]
        """
        let document = MarkdownDocument.parse(source)
        let hasChart = document.blocks.contains { block in
            if case .chart = block { return true }
            return false
        }
        #expect(hasChart)
    }

    @Test func aJSONFenceMatchingTheChartSchemaIsRecognized() {
        let source = """
        ```json
        {"type":"line","series":[{"points":[{"x":"2023","y":10},{"x":"2024","y":12}]}]}
        ```
        """
        let document = MarkdownDocument.parse(source)
        #expect(document.blocks.count == 1)
        if case .chart(let raw) = document.blocks[0] {
            #expect(raw.contains("\"type\":\"line\""))
        } else {
            Issue.record("Expected a chart block")
        }
    }

    @Test func htmlFencesBecomeHTMLBlocks() {
        let source = """
        Here is a page.

        ```html
        <!doctype html>
        <h1>Hello</h1>
        ```

        Open it.
        """
        let document = MarkdownDocument.parse(source)
        let html = document.blocks.compactMap { block -> String? in
            if case .html(let value) = block { return value }
            return nil
        }
        #expect(html.count == 1)
        #expect(html[0].contains("<h1>Hello</h1>"))
    }

    @Test func svgFencesBecomeSVGBlocksAndGetAPreviewDocument() throws {
        let source = """
        Here is the logo.

        ```svg
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 160">
          <text x="10" y="100">PHECDA</text>
        </svg>
        ```
        """
        let document = MarkdownDocument.parse(source)
        let svg = document.blocks.compactMap { block -> String? in
            if case .svg(let value) = block { return value }
            return nil
        }
        #expect(svg.count == 1)
        #expect(svg[0].contains("PHECDA"))
        let preview = try #require(svg.first)
        let html = MarkdownDocument.svgPreviewHTML(preview)
        #expect(html.contains("<svg"))
        #expect(html.contains("PHECDA"))
        #expect(html.contains("background: #ffffff"))
        #expect(MarkdownDocument.lastRenderableHTML(in: source)?.contains("<svg") == true)
    }

    @Test func emptyHTMLSnippetExamplesDoNotBecomeBlankPreviews() {
        let source = """
        ```html
        <div style="background: white; color: black;">
          <!-- Logo appears BLACK -->
        </div>
        ```
        """
        let document = MarkdownDocument.parse(source)
        #expect(!document.blocks.contains { block in
            if case .html = block { return true }
            return false
        })
    }

    @Test func anUnclosedHTMLFenceStaysCode() {
        let source = """
        ```html
        <!doctype html>
        <h1>Hello</h1>
        """
        let document = MarkdownDocument.parse(source)
        let hasHTML = document.blocks.contains { block in
            if case .html = block { return true }
            return false
        }
        #expect(!hasHTML)
    }

    @Test func lastClosedHTMLFenceFindsTheStreamingPage() {
        let source = """
        Let me build that.

        ```html
        <!doctype html>
        <h1>Hello</h1>
        ```

        And one more thing…
        """
        #expect(MarkdownDocument.lastClosedHTMLFence(in: source)
               == "<!doctype html>\n<h1>Hello</h1>")
    }

    @Test func lastClosedHTMLFencePrefersTheMostRecentPage() {
        let source = """
        ```html
        first
        ```

        ```htm
        second
        ```
        """
        #expect(MarkdownDocument.lastClosedHTMLFence(in: source) == "second")
    }

    @Test func lastClosedHTMLFenceIgnoresUnclosedFences() {
        let source = """
        ```html
        <h1>still streaming
        """
        #expect(MarkdownDocument.lastClosedHTMLFence(in: source) == nil)
    }

    @Test func lastClosedHTMLFenceIgnoresOtherLanguages() {
        let source = """
        ```swift
        let page = "<html>"
        ```
        """
        #expect(MarkdownDocument.lastClosedHTMLFence(in: source) == nil)
    }

    @Test func lastClosedHTMLFenceTreatsTildeFencesTheSame() {
        let source = """
        ~~~html
        <h1>Tilde page</h1>
        ~~~
        """
        #expect(MarkdownDocument.lastClosedHTMLFence(in: source)
               == "<h1>Tilde page</h1>")
    }

    @Test func aFencelessHTMLDocumentBecomesAnHTMLBlock() {
        let source = """
        Here is the page.

        <!DOCTYPE html>
        <html><head><title>Page</title></head>
        <body><h1>Hello</h1></body>
        </html>

        Enjoy it.
        """
        let document = MarkdownDocument.parse(source)
        let html = document.blocks.compactMap { block -> String? in
            if case .html(let value) = block { return value }
            return nil
        }
        #expect(html.count == 1)
        #expect(html[0].contains("<h1>Hello</h1>"))
        // The surrounding prose survives as paragraphs, not part of the page.
        let paragraphs = document.blocks.compactMap { block -> String? in
            if case .paragraph(let text) = block {
                return String(text.characters)
            }
            return nil
        }
        #expect(paragraphs.contains { $0.contains("Here is the page") })
        #expect(paragraphs.contains { $0.contains("Enjoy it") })
    }

    @Test func anIncompleteFencelessDocumentStaysProse() {
        let source = """
        <!DOCTYPE html>
        <html><body><h1>still writing
        """
        let document = MarkdownDocument.parse(source)
        let hasHTML = document.blocks.contains { block in
            if case .html = block { return true }
            return false
        }
        #expect(!hasHTML)
    }

    /// The long-scene case: the token cap cuts the answer mid-document, no
    /// `</html>` ever arrives. The rest of the message is the page, and
    /// browsers render truncated HTML, so it lifts — the alternative is a
    /// wall of unrendered code.
    @Test func aTruncatedFencelessDocumentAtTheEndStillRenders() {
        let source = """
        Here is the scene:

        <!DOCTYPE html>
        <html><head>
        <script>
        const scene = new THREE.S
        """
        let document = MarkdownDocument.parse(source)
        let html = document.blocks.compactMap { block -> String? in
            if case .html(let value) = block { return value }
            return nil
        }
        #expect(html.count == 1)
        #expect(html[0].contains("const scene = new THREE.S"))
        // The intro line stays prose.
        let paragraphs = document.blocks.compactMap { block -> String? in
            if case .paragraph(let text) = block {
                return String(text.characters)
            }
            return nil
        }
        #expect(paragraphs.contains { $0.contains("Here is the scene") })
    }

    /// A prose sentence that merely names the tags carries no structural
    /// markup and must not become a page.
    @Test func aProseMentionOfHTMLTagsStaysProse() {
        let source = """
        Remember that <html> and <body> wrap every page.
        """
        let document = MarkdownDocument.parse(source)
        let hasHTML = document.blocks.contains { block in
            if case .html = block { return true }
            return false
        }
        #expect(!hasHTML)
    }

    /// The streaming scanner requires a closed document: an incomplete one
    /// changes with every token, and a live preview would reload endlessly.
    @Test func lastRenderableHTMLDoesNotReportAnIncompleteDocument() {
        let source = """
        <!DOCTYPE html>
        <html><head><script>
        const scene = new THREE.S
        """
        #expect(MarkdownDocument.lastRenderableHTML(in: source) == nil)
    }

    @Test func aLowercaseDoctypeStartsAFencelessDocument() {
        let source = """
        <!doctype html>
        <html><body>ok</body>
        </html>
        """
        let document = MarkdownDocument.parse(source)
        let hasHTML = document.blocks.contains { block in
            if case .html = block { return true }
            return false
        }
        #expect(hasHTML)
    }

    /// The model's recurring shape: an intro, a `File: name.html` line, the
    /// complete document, then a prose rundown. The doc must lift and both
    /// prose parts must survive.
    @Test func aFileHeadedFencelessDocumentLiftsAndKeepsTheRundown() {
        let source = """
        I'll create a standalone Three.js beach scene.

        File: beach-scene.html

        <!DOCTYPE html>
        <html lang="en">
        <head><script>
        const scene = new THREE.Scene();
        </script></head>
        <body><canvas id="c"></canvas></body>
        </html>

        What's in the scene:

        Element    Details
        Sky    gradient shader
        Ocean    256x256 waves
        """
        let document = MarkdownDocument.parse(source)
        let html = document.blocks.compactMap { block -> String? in
            if case .html(let value) = block { return value }
            return nil
        }
        #expect(html.count == 1)
        #expect(html[0].contains("new THREE.Scene()"))
        #expect(!html[0].contains("What's in the scene"))
        let paragraphs = document.blocks.compactMap { block -> String? in
            if case .paragraph(let text) = block {
                return String(text.characters)
            }
            return nil
        }
        #expect(paragraphs.contains { $0.contains("File: beach-scene.html") })
        #expect(paragraphs.contains { $0.contains("What's in the scene") })
    }

    @Test func lastRenderableHTMLFindsTheStreamingBareDocument() {
        let source = """
        Sure, here it is:

        <!DOCTYPE html>
        <html><body><h1>Live</h1></body>
        </html>
        """
        #expect(MarkdownDocument.lastRenderableHTML(in: source)
               == "<html><body><h1>Live</h1></body>")
    }

    @Test func lastRenderableHTMLPrefersWhicheverPageEndsLast() {
        let fenced = """
        ```html
        <p>first</p>
        ```

        <!DOCTYPE html>
        <html><body>second</body>
        </html>
        """
        #expect(MarkdownDocument.lastRenderableHTML(in: fenced)
               == "<html><body>second</body>")

        let bareThenFenced = """
        <!DOCTYPE html>
        <html><body>first</body>
        </html>

        ```html
        <p>second</p>
        ```
        """
        #expect(MarkdownDocument.lastRenderableHTML(in: bareThenFenced)
               == "<p>second</p>")
    }

    @Test func finchFileFencesBecomeFileEdits() {
        let source = """
        I can build that.

        ```finch-file path=index.html
        <!doctype html>
        <h1>Hi</h1>
        ```
        """
        let document = MarkdownDocument.parse(source)
        let edits = document.blocks.compactMap { block -> FinchFileEdit? in
            if case .fileEdit(let edit) = block { return edit }
            return nil
        }
        #expect(edits.count == 1)
        #expect(edits[0].path == "index.html")
        #expect(edits[0].content.contains("<h1>Hi</h1>"))
    }

    @Test func aFileEditCanUseAFourBacktickFence() {
        let source = """
        ````finch-file path=README.md
        # Demo

        ```swift
        print("hi")
        ```
        ````
        """
        let document = MarkdownDocument.parse(source)
        let edits = document.blocks.compactMap { block -> FinchFileEdit? in
            if case .fileEdit(let edit) = block { return edit }
            return nil
        }
        #expect(edits.count == 1)
        #expect(edits[0].content.contains("```swift"))
    }

    private func describe(_ block: MarkdownDocument.Block) -> String {
        switch block {
        case .paragraph(let text):
            return "paragraph:\(String(text.characters))"
        case .heading(let level, let text):
            return "heading\(level):\(String(text.characters))"
        case .code(let code):
            return "code:\(code)"
        case .chart(let spec):
            return "chart:\(spec)"
        case .html(let html):
            return "html:\(html)"
        case .svg(let svg):
            return "svg:\(svg)"
        case .fileEdit(let edit):
            return "file:\(edit.path)"
        case .quote(let text):
            return "quote:\(String(text.characters))"
        case .listItem(let marker, let indent, let text):
            return "item\(marker)\(indent):\(String(text.characters))"
        case .thematicBreak:
            return "break"
        case .table(let header, let rows, let alignments):
            let columns = alignments.map { alignment in
                switch alignment {
                case .leading: "L"
                case .center: "C"
                case .trailing: "T"
                }
            }.joined()
            let header = header.map { String($0.characters) }.joined(separator: "|")
            let body = rows.map { row in
                "[" + row.map { String($0.characters) }.joined(separator: "|") + "]"
            }.joined(separator: " ")
            return "table(\(columns)) <\(header)> \(body)"
        }
    }
}
