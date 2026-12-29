import CoreGraphics
import CoreText
import FinchMoEAppCore
import Foundation
import SwiftUI
import UniformTypeIdentifiers

#if canImport(UIKit)
import UIKit
#elseif canImport(AppKit)
import AppKit
#endif

public enum AppDocumentExportFormat: Sendable {
    case pdf
    case docx

    public var fileExtension: String {
        switch self {
        case .pdf: "pdf"
        case .docx: "docx"
        }
    }
}

public enum AppDocumentExportError: Swift.Error, LocalizedError {
    case emptyDocument
    case pdfContextUnavailable
    case encodingFailed

    public var errorDescription: String? {
        switch self {
        case .emptyDocument:
            "There is no text to export."
        case .pdfContextUnavailable:
            "The PDF could not be created."
        case .encodingFailed:
            "The document could not be encoded."
        }
    }
}

/// Renders an answer to PDF or Word (.docx) without a server or a third-party
/// document library.
///
/// PDF is paginated with CoreText and written straight into a PDF context, so
/// long answers flow across pages with the same inline emphasis, headings,
/// lists and code panels the chat shows. DOCX is a small OOXML package zipped
/// with `FinchZipArchive`; Word, Pages and LibreOffice all read it.
public enum AppDocumentExport {
    public static let docxType = UTType(
        "org.openxmlformats.wordprocessingml.document")
        ?? UTType(filenameExtension: "docx")
        ?? UTType.data

    public static func contentType(for format: AppDocumentExportFormat) -> UTType {
        switch format {
        case .pdf: .pdf
        case .docx: docxType
        }
    }

    public static func suggestedFileName(
        for document: MarkdownDocument,
        format: AppDocumentExportFormat
    ) -> String {
        "\(suggestedBaseName(for: document)).\(format.fileExtension)"
    }

    public static func suggestedBaseName(for document: MarkdownDocument) -> String {
        var candidate = ""
        for block in document.blocks {
            switch block {
            case .heading(_, let text), .paragraph(let text), .quote(let text):
                let firstLine = String(text.characters)
                    .components(separatedBy: .newlines)
                    .first ?? ""
                if !firstLine.trimmingCharacters(in: .whitespaces).isEmpty {
                    candidate = firstLine
                }
            case .listItem(_, _, let text):
                let firstLine = String(text.characters)
                    .components(separatedBy: .newlines)
                    .first ?? ""
                if !firstLine.trimmingCharacters(in: .whitespaces).isEmpty {
                    candidate = firstLine
                }
            default:
                continue
            }
            if !candidate.isEmpty { break }
        }

        var cleaned = ""
        for scalar in candidate.unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar)
                || scalar == " " || scalar == "-" || scalar == "_" {
                cleaned.unicodeScalars.append(scalar)
            } else {
                cleaned.append(" ")
            }
        }
        cleaned = cleaned
            .split(separator: " ", omittingEmptySubsequences: true)
            .joined(separator: " ")
        if cleaned.isEmpty { cleaned = "Finch Answer" }
        return String(cleaned.prefix(60))
    }

    // MARK: - PDF

    public static func pdfData(for document: MarkdownDocument) throws -> Data {
        let attributed = attributedString(for: document)
        guard attributed.length > 0 else { throw AppDocumentExportError.emptyDocument }

        let pageSize = CGSize(width: 595.28, height: 841.89) // A4
        let margin: CGFloat = 56
        let footerHeight: CGFloat = 28
        let textRect = CGRect(
            x: margin,
            y: margin + footerHeight,
            width: pageSize.width - margin * 2,
            height: pageSize.height - margin * 2 - footerHeight)

        let output = NSMutableData()
        var mediaBox = CGRect(origin: .zero, size: pageSize)
        guard let consumer = CGDataConsumer(data: output as CFMutableData),
              let context = CGContext(
                consumer: consumer,
                mediaBox: &mediaBox,
                nil) else {
            throw AppDocumentExportError.pdfContextUnavailable
        }
        context.beginPDFPage(nil)

        let framesetter = CTFramesetterCreateWithAttributedString(
            attributed as CFAttributedString)
        var location = 0
        var pageNumber = 1
        while location < attributed.length {
            if pageNumber > 1 {
                context.beginPDFPage(nil)
            }
            context.textMatrix = .identity
            let path = CGPath(rect: textRect, transform: nil)
            let frame = CTFramesetterCreateFrame(
                framesetter,
                CFRange(location: location, length: 0),
                path,
                nil)
            let visible = CTFrameGetVisibleStringRange(frame)
            CTFrameDraw(frame, context)
            drawFooter(pageNumber, pageSize: pageSize, margin: margin,
                       context: context)
            context.endPDFPage()

            guard visible.length > 0 else { break }
            location += visible.length
            pageNumber += 1
        }
        context.closePDF()
        return output as Data
    }

    private static func drawFooter(_ page: Int,
                                   pageSize: CGSize,
                                   margin: CGFloat,
                                   context: CGContext) {
        let footer = NSAttributedString(
            string: "\(page)",
            attributes: [
                .font: font(size: 9),
                .foregroundColor: secondaryColor(),
            ])
        let line = CTLineCreateWithAttributedString(footer as CFAttributedString)
        let width = CTLineGetTypographicBounds(line, nil, nil, nil)
        context.textMatrix = .identity
        context.textPosition = CGPoint(
            x: (pageSize.width - CGFloat(width)) / 2,
            y: margin / 2)
        CTLineDraw(line, context)
    }

    // MARK: - DOCX

    public static func docxData(for document: MarkdownDocument) throws -> Data {
        let body = wordBody(for: document)
        guard !body.isEmpty else { throw AppDocumentExportError.emptyDocument }

        let entries: [(name: String, data: Data)] = [
            ("[Content_Types].xml", Data(contentTypesXML.utf8)),
            ("_rels/.rels", Data(packageRelationshipsXML.utf8)),
            ("word/document.xml", Data(documentXML(body: body).utf8)),
            ("word/_rels/document.xml.rels", Data(documentRelationshipsXML.utf8)),
            ("word/styles.xml", Data(stylesXML.utf8)),
        ]
        return FinchZipArchive.write(entries)
    }

    private static func documentXML(body: String) -> String {
        """
        <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
        <w:body>\(body)<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr></w:body>
        </w:document>
        """
    }

    private static func wordBody(for document: MarkdownDocument) -> String {
        var body = ""
        for block in document.blocks {
            switch block {
            case .paragraph(let text):
                body += paragraphXML(style: nil, runs: runsXML(text))
            case .heading(let level, let text):
                let style = "Heading\(min(max(level, 1), 6))"
                body += paragraphXML(style: style, runs: runsXML(text))
            case .code(let code):
                body += paragraphXML(
                    style: "CodeBlock",
                    runs: codeRunsXML(code, bold: false, italic: false))
            case .chart(let spec):
                body += paragraphXML(
                    style: "CodeBlock",
                    runs: codeRunsXML(spec, bold: false, italic: false))
            case .html(let html):
                body += paragraphXML(
                    style: "CodeBlock",
                    runs: codeRunsXML(html, bold: false, italic: false))
            case .svg(let svg):
                body += paragraphXML(
                    style: "CodeBlock",
                    runs: codeRunsXML(svg, bold: false, italic: false))
            case .fileEdit(let edit):
                body += paragraphXML(
                    style: "CodeBlock",
                    runs: codeRunsXML("File: \(edit.path)\n\n\(edit.content)",
                                      bold: false, italic: false))
            case .quote(let text):
                body += paragraphXML(
                    style: "Quote",
                    runs: runsXML(text, italicAll: true))
            case .listItem(let marker, let indent, let text):
                let runs = runsXML(AttributedString(marker + " ")) + runsXML(text)
                body += paragraphXML(
                    style: "ListParagraph",
                    runs: runs,
                    indent: 360 + max(0, indent) * 360)
            case .thematicBreak:
                body += paragraphXML(
                    style: "Quote",
                    runs: runsXML(AttributedString("────────")))
            case .table(let header, let rows, let alignments):
                body += tableXML(header: header, rows: rows, alignments: alignments)
            }
        }
        return body
    }

    private static func paragraphXML(style: String?,
                                     runs: String,
                                     indent: Int? = nil) -> String {
        var properties = ""
        if let style {
            properties += "<w:pStyle w:val=\"\(style)\"/>"
        }
        if let indent {
            properties += "<w:ind w:left=\"\(indent)\"/>"
        }
        let pPr = properties.isEmpty ? "" : "<w:pPr>\(properties)</w:pPr>"
        return "<w:p>\(pPr)\(runs)</w:p>"
    }

    private static func tableXML(header: [AttributedString],
                                 rows: [[AttributedString]],
                                 alignments: [MarkdownDocument.ColumnAlignment]) -> String {
        let columnCount = max(header.count, rows.map(\.count).max() ?? 0)
        guard columnCount > 0 else { return "" }

        func cellXML(_ text: AttributedString,
                     column: Int,
                     isHeader: Bool) -> String {
            let columnAlignment: MarkdownDocument.ColumnAlignment =
                alignments.indices.contains(column) ? alignments[column] : .leading
            let alignment: String
            switch columnAlignment {
            case .leading: alignment = "left"
            case .center: alignment = "center"
            case .trailing: alignment = "right"
            }
            let jc = "<w:jc w:val=\"\(alignment)\"/>"
            let runs = runsXML(text, boldAll: isHeader)
            return "<w:tc><w:tcPr><w:tcW w:w=\"0\" w:type=\"auto\"/></w:tcPr>"
                + "<w:p><w:pPr>\(jc)</w:pPr>\(runs)</w:p></w:tc>"
        }

        var table = "<w:tbl><w:tblPr><w:tblStyle w:val=\"TableGrid\"/>"
            + "<w:tblW w:w=\"0\" w:type=\"auto\"/></w:tblPr><w:tblGrid>"
        table += String(repeating: "<w:gridCol/>", count: columnCount)
        table += "</w:tblGrid>"

        if !header.isEmpty {
            table += "<w:tr>"
            for column in 0..<columnCount {
                let text = column < header.count ? header[column] : AttributedString()
                table += cellXML(text, column: column, isHeader: true)
            }
            table += "</w:tr>"
        }
        for row in rows {
            table += "<w:tr>"
            for column in 0..<columnCount {
                let text = column < row.count ? row[column] : AttributedString()
                table += cellXML(text, column: column, isHeader: false)
            }
            table += "</w:tr>"
        }
        table += "</w:tbl><w:p/>"
        return table
    }

    private static func runsXML(_ text: AttributedString,
                                boldAll: Bool = false,
                                italicAll: Bool = false) -> String {
        var xml = ""
        for run in text.runs {
            let intent = run.inlinePresentationIntent
            let bold = boldAll || (intent?.contains(.stronglyEmphasized) ?? false)
            let italic = italicAll || (intent?.contains(.emphasized) ?? false)
            let code = intent?.contains(.code) ?? false
            var properties = ""
            if bold { properties += "<w:b/>" }
            if italic { properties += "<w:i/>" }
            if code { properties += "<w:rStyle w:val=\"CodeChar\"/>" }
            if intent?.contains(.strikethrough) == true {
                properties += "<w:strike/>"
            }
            let rPr = properties.isEmpty ? "" : "<w:rPr>\(properties)</w:rPr>"
            xml += "<w:r>\(rPr)\(textXML(String(text[run.range].characters)))</w:r>"
        }
        return xml
    }

    private static func codeRunsXML(_ code: String,
                                    bold: Bool,
                                    italic: Bool) -> String {
        var properties = "<w:rStyle w:val=\"CodeChar\"/>"
        if bold { properties += "<w:b/>" }
        if italic { properties += "<w:i/>" }
        return "<w:r><w:rPr>\(properties)</w:rPr>\(textXML(code))</w:r>"
    }

    private static func textXML(_ text: String) -> String {
        let lines = text.components(separatedBy: "\n")
        return lines.enumerated().map { index, line in
            (index > 0 ? "<w:br/>" : "")
                + "<w:t xml:space=\"preserve\">\(xmlEscape(line))</w:t>"
        }.joined()
    }

    private static func xmlEscape(_ text: String) -> String {
        text
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "\"", with: "&quot;")
    }

    // MARK: - Attributed layout

    private static func attributedString(for document: MarkdownDocument) -> NSAttributedString {
        let output = NSMutableAttributedString()
        for block in document.blocks {
            switch block {
            case .paragraph(let text):
                appendInline(text, to: output, size: 11.5,
                             paragraph: bodyStyle())
                output.append(NSAttributedString(
                    string: "\n\n", attributes: [.paragraphStyle: bodyStyle()]))
            case .heading(let level, let text):
                let sizes: [CGFloat] = [22, 19, 16, 14, 13, 12]
                let size = sizes[min(max(level - 1, 0), sizes.count - 1)]
                appendInline(text, to: output, size: size, boldAll: true,
                             paragraph: headingStyle(size: size))
                output.append(NSAttributedString(
                    string: "\n\n", attributes: [.paragraphStyle: headingStyle(size: size)]))
            case .code(let code):
                let style = codeStyle()
                output.append(NSAttributedString(
                    string: code + "\n\n",
                    attributes: [
                        .font: font(size: 9.5, monospaced: true),
                        .foregroundColor: textColor(),
                        .backgroundColor: codeBackgroundColor(),
                        .paragraphStyle: style,
                    ]))
            case .chart(let spec):
                let style = codeStyle()
                output.append(NSAttributedString(
                    string: spec + "\n\n",
                    attributes: [
                        .font: font(size: 9.5, monospaced: true),
                        .foregroundColor: textColor(),
                        .backgroundColor: codeBackgroundColor(),
                        .paragraphStyle: style,
                    ]))
            case .html(let html):
                let style = codeStyle()
                output.append(NSAttributedString(
                    string: html + "\n\n",
                    attributes: [
                        .font: font(size: 9.5, monospaced: true),
                        .foregroundColor: textColor(),
                        .backgroundColor: codeBackgroundColor(),
                        .paragraphStyle: style,
                    ]))
            case .svg(let svg):
                let style = codeStyle()
                output.append(NSAttributedString(
                    string: svg + "\n\n",
                    attributes: [
                        .font: font(size: 9.5, monospaced: true),
                        .foregroundColor: textColor(),
                        .backgroundColor: codeBackgroundColor(),
                        .paragraphStyle: style,
                    ]))
            case .fileEdit(let edit):
                let style = codeStyle()
                output.append(NSAttributedString(
                    string: "File: \(edit.path)\n\n\(edit.content)\n\n",
                    attributes: [
                        .font: font(size: 9.5, monospaced: true),
                        .foregroundColor: textColor(),
                        .backgroundColor: codeBackgroundColor(),
                        .paragraphStyle: style,
                    ]))
            case .quote(let text):
                appendInline(text, to: output, size: 11, italicAll: true,
                             color: secondaryColor(),
                             paragraph: quoteStyle())
                output.append(NSAttributedString(
                    string: "\n\n", attributes: [.paragraphStyle: quoteStyle()]))
            case .listItem(let marker, let indent, let text):
                let style = listStyle(indent: indent)
                output.append(NSAttributedString(
                    string: marker + " ",
                    attributes: [
                        .font: font(size: 11.5),
                        .foregroundColor: textColor(),
                        .paragraphStyle: style,
                    ]))
                appendInline(text, to: output, size: 11.5, paragraph: style)
                output.append(NSAttributedString(
                    string: "\n", attributes: [.paragraphStyle: style]))
            case .thematicBreak:
                output.append(NSAttributedString(
                    string: "────────────────────────────────\n\n",
                    attributes: [
                        .font: font(size: 10),
                        .foregroundColor: secondaryColor(),
                        .paragraphStyle: bodyStyle(),
                    ]))
            case .table:
                let plain = MessageCopyFormatter.plainText(
                    of: MarkdownDocument(blocks: [block], usedRawFallback: false))
                output.append(NSAttributedString(
                    string: plain + "\n\n",
                    attributes: [
                        .font: font(size: 9.5, monospaced: true),
                        .foregroundColor: textColor(),
                        .paragraphStyle: codeStyle(),
                    ]))
            }
        }
        return output
    }

    private static func appendInline(_ text: AttributedString,
                                     to output: NSMutableAttributedString,
                                     size: CGFloat,
                                     boldAll: Bool = false,
                                     italicAll: Bool = false,
                                     color: Any? = nil,
                                     paragraph: NSParagraphStyle) {
        let baseColor = color ?? textColor()
        for run in text.runs {
            let intent = run.inlinePresentationIntent
            let bold = boldAll || (intent?.contains(.stronglyEmphasized) ?? false)
            let italic = italicAll || (intent?.contains(.emphasized) ?? false)
            let code = intent?.contains(.code) ?? false
            var attributes: [NSAttributedString.Key: Any] = [
                .font: font(size: code ? size - 1 : size,
                            bold: bold, italic: italic, monospaced: code),
                .foregroundColor: run.link == nil ? baseColor : linkColor(),
                .paragraphStyle: paragraph,
            ]
            if code { attributes[.backgroundColor] = codeBackgroundColor() }
            if intent?.contains(.strikethrough) == true {
                attributes[.strikethroughStyle] = NSUnderlineStyle.single.rawValue
            }
            if let link = run.link { attributes[.link] = link }
            output.append(NSAttributedString(
                string: String(text[run.range].characters),
                attributes: attributes))
        }
    }

    // MARK: - Platform styling

    private static func bodyStyle() -> NSParagraphStyle {
        paragraphStyle(lineSpacing: 2.5, spacing: 6)
    }

    private static func headingStyle(size: CGFloat) -> NSParagraphStyle {
        paragraphStyle(lineSpacing: 2, spacing: 8, before: size * 0.55)
    }

    private static func codeStyle() -> NSParagraphStyle {
        let style = NSMutableParagraphStyle()
        style.lineSpacing = 1
        style.paragraphSpacing = 8
        style.lineBreakMode = .byCharWrapping
        return style
    }

    private static func quoteStyle() -> NSParagraphStyle {
        let style = NSMutableParagraphStyle()
        style.firstLineHeadIndent = 18
        style.headIndent = 18
        style.lineSpacing = 2
        style.paragraphSpacing = 6
        return style
    }

    private static func listStyle(indent: Int) -> NSParagraphStyle {
        let style = NSMutableParagraphStyle()
        let base = CGFloat(max(0, indent)) * 18
        style.firstLineHeadIndent = base
        style.headIndent = base + 16
        style.lineSpacing = 2
        style.paragraphSpacing = 3
        return style
    }

    private static func paragraphStyle(lineSpacing: CGFloat,
                                       spacing: CGFloat,
                                       before: CGFloat = 0) -> NSParagraphStyle {
        let style = NSMutableParagraphStyle()
        style.lineSpacing = lineSpacing
        style.paragraphSpacing = spacing
        style.paragraphSpacingBefore = before
        style.lineBreakMode = .byWordWrapping
        return style
    }

    #if canImport(UIKit)
    private static func font(size: CGFloat,
                             bold: Bool = false,
                             italic: Bool = false,
                             monospaced: Bool = false) -> UIFont {
        let base = monospaced
            ? UIFont.monospacedSystemFont(ofSize: size, weight: .regular)
            : UIFont.systemFont(ofSize: size)
        var traits: UIFontDescriptor.SymbolicTraits = []
        if bold { traits.insert(.traitBold) }
        if italic { traits.insert(.traitItalic) }
        guard !traits.isEmpty,
              let descriptor = base.fontDescriptor.withSymbolicTraits(traits)
        else { return base }
        return UIFont(descriptor: descriptor, size: size)
    }

    private static func textColor() -> UIColor { .black }
    private static func secondaryColor() -> UIColor { UIColor(white: 0.42, alpha: 1) }
    private static func codeBackgroundColor() -> UIColor { UIColor(white: 0.95, alpha: 1) }
    private static func linkColor() -> UIColor { .systemBlue }
    #elseif canImport(AppKit)
    private static func font(size: CGFloat,
                             bold: Bool = false,
                             italic: Bool = false,
                             monospaced: Bool = false) -> NSFont {
        var result = monospaced
            ? NSFont.monospacedSystemFont(ofSize: size, weight: .regular)
            : NSFont.systemFont(ofSize: size)
        if bold {
            result = NSFontManager.shared.convert(result, toHaveTrait: .boldFontMask)
        }
        if italic {
            result = NSFontManager.shared.convert(result, toHaveTrait: .italicFontMask)
        }
        return result
    }

    private static func textColor() -> NSColor { .black }
    private static func secondaryColor() -> NSColor { NSColor(white: 0.42, alpha: 1) }
    private static func codeBackgroundColor() -> NSColor { NSColor(white: 0.95, alpha: 1) }
    private static func linkColor() -> NSColor { .linkColor }
    #endif

    // MARK: - Package XML

    private static let contentTypesXML = """
        <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
        <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
        <Default Extension="xml" ContentType="application/xml"/>
        <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
        <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
        </Types>
        """

    private static let packageRelationshipsXML = """
        <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
        <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
        </Relationships>
        """

    private static let documentRelationshipsXML = """
        <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
        <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
        </Relationships>
        """

    private static let stylesXML = """
        <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
        <w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="23"/><w:szCs w:val="23"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
        <w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>
        <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="240" w:after="120"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:b/><w:sz w:val="40"/></w:rPr></w:style>
        <w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="220" w:after="100"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/><w:sz w:val="34"/></w:rPr></w:style>
        <w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="200" w:after="90"/><w:outlineLvl w:val="2"/></w:pPr><w:rPr><w:b/><w:sz w:val="29"/></w:rPr></w:style>
        <w:style w:type="paragraph" w:styleId="Heading4"><w:name w:val="heading 4"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="180" w:after="80"/><w:outlineLvl w:val="3"/></w:pPr><w:rPr><w:b/><w:sz w:val="26"/></w:rPr></w:style>
        <w:style w:type="paragraph" w:styleId="Heading5"><w:name w:val="heading 5"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="160" w:after="70"/><w:outlineLvl w:val="4"/></w:pPr><w:rPr><w:b/><w:sz w:val="24"/></w:rPr></w:style>
        <w:style w:type="paragraph" w:styleId="Heading6"><w:name w:val="heading 6"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="140" w:after="60"/><w:outlineLvl w:val="5"/></w:pPr><w:rPr><w:b/><w:sz w:val="23"/></w:rPr></w:style>
        <w:style w:type="paragraph" w:styleId="Quote"><w:name w:val="Quote"/><w:basedOn w:val="Normal"/><w:pPr><w:ind w:left="360"/><w:spacing w:after="120"/></w:pPr><w:rPr><w:i/><w:color w:val="666666"/></w:rPr></w:style>
        <w:style w:type="paragraph" w:styleId="CodeBlock"><w:name w:val="Code Block"/><w:basedOn w:val="Normal"/><w:pPr><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/><w:spacing w:after="120"/></w:pPr><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="19"/></w:rPr></w:style>
        <w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="40"/></w:pPr></w:style>
        <w:style w:type="character" w:styleId="CodeChar"><w:name w:val="Code Char"/><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="19"/></w:rPr></w:style>
        <w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/><w:tblPr><w:tblBorders><w:top w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/><w:left w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/><w:bottom w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/><w:right w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/><w:insideH w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/><w:insideV w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/></w:tblBorders></w:tblPr></w:style>
        </w:styles>
        """
}

/// Wraps generated bytes for SwiftUI's `fileExporter`, which gives the user
/// the system Save sheet (Files on iOS, a save panel on the Mac).
public struct AppExportFileDocument: FileDocument {
    public static var readableContentTypes: [UTType] {
        [.pdf, AppDocumentExport.docxType]
    }

    public var data: Data

    public init(data: Data) {
        self.data = data
    }

    public init(configuration: ReadConfiguration) throws {
        guard let data = configuration.file.regularFileContents else {
            throw CocoaError(.fileReadCorruptFile)
        }
        self.data = data
    }

    public func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        FileWrapper(regularFileWithContents: data)
    }
}
