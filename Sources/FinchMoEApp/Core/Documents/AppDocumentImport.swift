import CoreGraphics
import Foundation
import ImageIO
import PDFKit
import UniformTypeIdentifiers

/// A text-bearing document the user picked for the current turn.
public struct AppImportedTextDocument: Sendable, Equatable {
    public var name: String
    public var text: String
    /// Characters before the context budget cut the text.
    public var originalCharacterCount: Int
    public var isTruncated: Bool

    public init(name: String,
                text: String,
                originalCharacterCount: Int,
                isTruncated: Bool) {
        self.name = name
        self.text = text
        self.originalCharacterCount = originalCharacterCount
        self.isTruncated = isTruncated
    }
}

/// Turns a picked file into either prompt text or scanned page images.
///
/// PDFs with selectable text are read as text. A PDF with no text layer is a
/// scan: its first pages are rendered to JPEG and attached as images, which
/// the vision model can read. DOCX is read from `word/document.xml`; plain
/// text is decoded with BOM-aware UTF-8/UTF-16 fallbacks.
public enum AppDocumentImport {
    public enum ImportError: Swift.Error, LocalizedError, Equatable {
        case unsupportedType(String)
        case tooLarge(String)
        case unreadable(String)
        case lockedPDF(String)
        case emptyDocument(String)
        case noExtractableText(String)
        case noContextBudget

        public var errorDescription: String? {
            switch self {
            case .unsupportedType(let name):
                "\(name) is not a supported document. Choose a text file, PDF, or Word (.docx) file."
            case .tooLarge(let name):
                "\(name) is too large to attach."
            case .unreadable(let name):
                "\(name) could not be read."
            case .lockedPDF(let name):
                "\(name) is password-protected."
            case .emptyDocument(let name):
                "\(name) contains no text."
            case .noExtractableText(let name):
                "\(name) has no selectable text. Scanned pages need a Vision model."
            case .noContextBudget:
                "The prompt is full. Increase the context length or shorten the message to attach more document text."
            }
        }
    }

    public enum Result: Sendable {
        case text(AppImportedTextDocument)
        case scannedImages([AppPendingImage])
    }

    /// Picked files above this are refused before they are parsed.
    public static let maximumFileBytes = 64 * 1024 * 1024

    public static let docxTypeIdentifier =
        "org.openxmlformats.wordprocessingml.document"

    /// Content types the composer's file importer accepts. Images stay in
    /// the same picker so one paperclip covers both attachment kinds.
    public static var importableContentTypes: [UTType] {
        var types: [UTType] = [.image, .pdf, .plainText, .text]
        if let docx = UTType(filenameExtension: "docx"),
           !types.contains(docx) {
            types.append(docx)
        }
        if let markdown = UTType(filenameExtension: "md"),
           !types.contains(markdown) {
            types.append(markdown)
        }
        return types
    }

    public static func importDocument(
        name: String,
        data: Data,
        contentType: UTType?,
        characterBudget: Int,
        maxPixelDimension: Int
    ) throws -> Result {
        guard data.count <= maximumFileBytes else {
            throw ImportError.tooLarge(name)
        }
        guard characterBudget > 0 else {
            throw ImportError.noContextBudget
        }

        let ext = (name as NSString).pathExtension.lowercased()
        if contentType?.conforms(to: .pdf) == true || ext == "pdf" {
            return try importPDF(name: name, data: data,
                                 characterBudget: characterBudget,
                                 maxPixelDimension: maxPixelDimension)
        }
        if contentType?.identifier == docxTypeIdentifier || ext == "docx" {
            return try importDOCX(name: name, data: data,
                                  characterBudget: characterBudget)
        }
        if isTextDocument(name: name, contentType: contentType) {
            return try importPlainText(name: name, data: data,
                                       characterBudget: characterBudget)
        }
        throw ImportError.unsupportedType(name)
    }

    /// True when the file should go down the document path rather than the
    /// existing image path. Used by the composer after the picker returns.
    public static func isDocument(name: String, contentType: UTType?) -> Bool {
        let ext = (name as NSString).pathExtension.lowercased()
        if contentType?.conforms(to: .image) == true {
            switch ext {
            case "pdf", "docx", "txt", "md", "markdown", "text", "svg":
                return true
            default:
                return false
            }
        }
        return ext == "pdf" || ext == "docx"
            || isTextDocument(name: name, contentType: contentType)
    }

    // MARK: - Plain text

    private static func isTextDocument(name: String, contentType: UTType?) -> Bool {
        let ext = (name as NSString).pathExtension.lowercased()
        if ["txt", "md", "markdown", "text", "csv", "svg",
            "swift", "py", "js", "mjs", "ts", "tsx", "jsx",
            "json", "yaml", "yml", "html", "htm", "css",
            "c", "h", "cpp", "hpp", "rs", "go", "java", "kt",
            "rb", "sh", "zsh", "sql"].contains(ext) {
            return true
        }
        guard let contentType else { return false }
        return contentType.conforms(to: .text)
            && !contentType.conforms(to: .image)
    }

    private static func importPlainText(name: String,
                                        data: Data,
                                        characterBudget: Int) throws -> Result {
        guard var text = decodeText(data) else {
            throw ImportError.unreadable(name)
        }
        text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { throw ImportError.emptyDocument(name) }
        return .text(limited(name: name, text: text, budget: characterBudget))
    }

    static func decodeText(_ data: Data) -> String? {
        let bytes = [UInt8](data.prefix(2))
        if bytes == [0xFF, 0xFE] || bytes == [0xFE, 0xFF] {
            return String(data: data, encoding: .utf16)
        }
        if let text = String(data: data, encoding: .utf8) {
            return text.hasPrefix("\u{FEFF}")
                ? String(text.dropFirst())
                : text
        }
        return String(data: data, encoding: .isoLatin1)
    }

    // MARK: - DOCX

    private static func importDOCX(name: String,
                                   data: Data,
                                   characterBudget: Int) throws -> Result {
        let parts: [String: Data]
        do {
            parts = try FinchZipArchive.read(data)
        } catch {
            throw ImportError.unreadable(name)
        }
        guard let documentXML = parts["word/document.xml"] else {
            throw ImportError.unreadable(name)
        }
        let text = extractWordText(documentXML)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { throw ImportError.emptyDocument(name) }
        return .text(limited(name: name, text: text, budget: characterBudget))
    }

    /// Exposed to the presentation tests so an exported `.docx` can be read
    /// back with the same parser the importer uses.
    public static func extractWordText(_ xml: Data) -> String {
        let delegate = WordTextDelegate()
        let parser = XMLParser(data: xml)
        parser.delegate = delegate
        parser.parse()
        return delegate.finish()
    }

    // MARK: - PDF

    private static func importPDF(name: String,
                                  data: Data,
                                  characterBudget: Int,
                                  maxPixelDimension: Int) throws -> Result {
        guard let document = PDFDocument(data: data) else {
            throw ImportError.unreadable(name)
        }
        guard !document.isLocked else { throw ImportError.lockedPDF(name) }

        var pages: [String] = []
        pages.reserveCapacity(document.pageCount)
        for index in 0..<document.pageCount {
            if let text = document.page(at: index)?.string,
               !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                pages.append(text)
            }
        }
        let joined = pages.joined(separator: "\n\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if !joined.isEmpty {
            return .text(limited(name: name, text: joined,
                                 budget: characterBudget))
        }

        // No text layer: this is a scan. Render the leading pages for the
        // vision tower; the image cap is the same one the composer enforces.
        guard document.pageCount > 0 else { throw ImportError.emptyDocument(name) }
        var images: [AppPendingImage] = []
        let pageLimit = min(document.pageCount,
                            AppImageAttachment.maximumImagesPerTurn)
        for index in 0..<pageLimit {
            guard let page = document.page(at: index),
                  let image = try? renderPage(page,
                                              maxPixelDimension: maxPixelDimension)
            else { continue }
            images.append(image)
        }
        guard !images.isEmpty else {
            throw ImportError.noExtractableText(name)
        }
        return .scannedImages(images)
    }

    private static func renderPage(_ page: PDFPage,
                                   maxPixelDimension: Int) throws -> AppPendingImage {
        let bounds = page.bounds(for: .mediaBox)
        let longest = max(bounds.width, bounds.height)
        guard longest > 0, maxPixelDimension > 0 else {
            throw ImportError.unreadable("PDF page")
        }
        let scale = min(1, CGFloat(maxPixelDimension) / longest)
        let width = max(1, Int((bounds.width * scale).rounded(.up)))
        let height = max(1, Int((bounds.height * scale).rounded(.up)))
        guard width <= 8_192, height <= 8_192,
              let context = CGContext(
                data: nil,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: 0,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else {
            throw ImportError.unreadable("PDF page")
        }

        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.saveGState()
        // PDF and Core Graphics are both y-up, so drawing the page into a
        // bitmap context without a flip preserves the page's orientation.
        // (Flipping here renders the scan upside down for the vision tower.)
        context.scaleBy(x: scale, y: scale)
        context.translateBy(x: -bounds.minX, y: -bounds.minY)
        page.draw(with: .mediaBox, to: context)
        context.restoreGState()

        guard let image = context.makeImage() else {
            throw ImportError.unreadable("PDF page")
        }
        let output = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
            output,
            UTType.jpeg.identifier as CFString,
            1,
            nil)
        else {
            throw ImportError.unreadable("PDF page")
        }
        CGImageDestinationAddImage(
            destination,
            image,
            [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
        guard CGImageDestinationFinalize(destination) else {
            throw ImportError.unreadable("PDF page")
        }
        return AppPendingImage(data: output as Data,
                               mediaType: "image/jpeg",
                               pixelWidth: width,
                               pixelHeight: height)
    }

    // MARK: - Budget

    private static func limited(name: String,
                                text: String,
                                budget: Int) -> AppImportedTextDocument {
        let (limited, truncated) = truncate(text, to: budget)
        return AppImportedTextDocument(
            name: name,
            text: limited,
            originalCharacterCount: text.count,
            isTruncated: truncated)
    }

    static func truncate(_ text: String, to budget: Int) -> (String, Bool) {
        guard budget > 0 else { return ("", !text.isEmpty) }
        guard text.count > budget else { return (text, false) }
        let marker = "\n\n[… document truncated to fit the context …]"
        let allowance = max(0, budget - marker.count)
        var prefix = String(text.prefix(allowance))
        if let lastNewline = prefix.lastIndex(of: "\n"),
           prefix.distance(from: prefix.startIndex, to: lastNewline) > allowance / 2 {
            prefix = String(prefix[..<lastNewline])
        }
        return (prefix + marker, true)
    }
}

/// Collects WordprocessingML's visible text. Paragraphs become line breaks,
/// table cells are separated by ` | `, and text inside `w:del` is ignored
/// because it is not part of the document the reader sees.
private final class WordTextDelegate: NSObject, XMLParserDelegate {
    private var output = ""
    private var textDepth = 0
    private var paragraphDepth = 0
    private var cellDepth = 0
    private var deletionDepth = 0

    func finish() -> String {
        output
            .replacingOccurrences(of: " | \n", with: "\n")
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .replacingOccurrences(of: "\u{0000}", with: "")
    }

    func parser(_ parser: XMLParser,
                didStartElement elementName: String,
                namespaceURI: String?,
                qualifiedName qName: String?,
                attributes attributeDict: [String: String] = [:]) {
        switch local(elementName) {
        case "t":
            textDepth += 1
        case "tab":
            if paragraphDepth > 0, deletionDepth == 0 { output += "\t" }
        case "br", "cr":
            if paragraphDepth > 0, deletionDepth == 0 { output += "\n" }
        case "p":
            paragraphDepth += 1
        case "tc":
            cellDepth += 1
        case "del":
            deletionDepth += 1
        default:
            break
        }
    }

    func parser(_ parser: XMLParser, foundCharacters string: String) {
        if textDepth > 0, deletionDepth == 0 {
            output += string
        }
    }

    func parser(_ parser: XMLParser,
                didEndElement elementName: String,
                namespaceURI: String?,
                qualifiedName qName: String?) {
        switch local(elementName) {
        case "t":
            textDepth = max(0, textDepth - 1)
        case "p":
            paragraphDepth = max(0, paragraphDepth - 1)
            if deletionDepth == 0 {
                output += cellDepth > 0 ? " " : "\n"
            }
        case "tc":
            cellDepth = max(0, cellDepth - 1)
            if deletionDepth == 0 { output += " | " }
        case "tr":
            if deletionDepth == 0 { output += "\n" }
        case "del":
            deletionDepth = max(0, deletionDepth - 1)
        default:
            break
        }
    }

    private func local(_ name: String) -> String {
        String(name.split(separator: ":").last ?? Substring(name))
    }
}
