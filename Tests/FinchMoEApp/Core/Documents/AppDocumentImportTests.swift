import CoreGraphics
import CoreText
import Foundation
import ImageIO
import PDFKit
import Testing
import UniformTypeIdentifiers
@testable import FinchMoEAppCore

@Suite struct AppDocumentImportTests {
    /// A real DEFLATE-compressed DOCX (built with Python's zipfile) so the
    /// reader is exercised against method 8 and a data descriptor, not just
    /// the stored entries the exporter writes.
    private static let docxBase64 =
        "UEsDBBQAAAAIAEl2cV0G8pnQggAAAKEAAAATAAAAW0NvbnRlbnRfVHlwZXNdLnhtbCWOSQ7CMAxFrxJlTx1YsEBJuqDcgAtYkTuITEoMKrcnoUv7/e9nPe7Biw+VuqVo5HlQcrT6+c1URSOxGrky5xtAdSsFrEPKFBuZUwnIbSwLZHQvXAguSl3BpcgU+cT9hrR6ohnfnsVjb+vD0upS3I9cVxmJOfvNITcMnYLV8H/C/gBQSwMEFAAAAAgASXZxXShR+dlcAAAAagAAAAsAAABfcmVscy8ucmVsc02Myw2AIBAFWyEU4KIHD4ZPD3awIasY+YUlxvLl6PHNTJ52b4riocZXyUbOk5LO6p0i9gE4XJXFKDIbGXqvGwD7QAl5KpXyMEdpCfuY7YSK/saTYFFqhfb/kGA/UEsDBBQAAAAIAEl2cV3GsfeOLwEAALgCAAARAAAAd29yZC9kb2N1bWVudC54bWyVUsFOwzAMve8rokgcWdYKIVSt2Q1xQrDBB2SpaSelSeR4Lf170nQDDTYQlzhOnt97cbxcvbeGdYBh52zJs/mCM7DaVTtbl/z15f76jrNAylbKOAslHyDwlZwt+6Jyet+CJRYZbCj6kjdEvhAi6AZaFebOg413bw5bRTHFWvQOK49OQwhRoDUiXyxuRat2lstIuXXVkLj9mPknTGFDgwHWF50yJX8ANXrLuJBL8YlJC8nnvUICNANbg3dII4ISDif0F/lUMXovglc6vswjBMAOuFxDB3YPrEbo2QnHcZlUt5OHQ0Yyy6/OoUnOzxuhrUn3E0rLU2/RRh0/5WdpOtGXapL1y0Ui6c1+kX2MjWv+p3qT/yWYQnzut/7LTRPVmHUELI7X2T6Jw1yMm+PMyQ9QSwECFAMUAAAACABJdnFdBvKZ0IIAAAChAAAAEwAAAAAAAAAAAAAAgAEAAAAAW0NvbnRlbnRfVHlwZXNdLnhtbFBLAQIUAxQAAAAIAEl2cV0oUfnZXAAAAGoAAAALAAAAAAAAAAAAAACAAbMAAABfcmVscy8ucmVsc1BLAQIUAxQAAAAIAEl2cV3GsfeOLwEAALgCAAARAAAAAAAAAAAAAACAATgBAAB3b3JkL2RvY3VtZW50LnhtbFBLBQYAAAAAAwADALkAAACWAgAAAAA="

    @Test func readsDeflateCompressedDocx() throws {
        let data = try #require(Data(base64Encoded: Self.docxBase64))
        let result = try AppDocumentImport.importDocument(
            name: "sample.docx",
            data: data,
            contentType: UTType(filenameExtension: "docx"),
            characterBudget: 10_000,
            maxPixelDimension: 1024)
        guard case .text(let document) = result else {
            Issue.record("expected extracted text")
            return
        }
        #expect(document.name == "sample.docx")
        #expect(document.text.contains("Quarterly Report"))
        #expect(document.text.contains("Revenue grew 12%."))
        #expect(document.text.contains("Region"))
        #expect(document.text.contains("North"))
        #expect(document.text.contains("Short note one."))
        #expect(document.text.contains("|"))
        #expect(!document.isTruncated)
    }

    @Test func truncatesDocumentTextToTheBudget() {
        let source = String(repeating: "abcdefghij\n", count: 100)
        let (text, truncated) = AppDocumentImport.truncate(source, to: 120)
        #expect(truncated)
        #expect(text.count <= 120)
        #expect(text.contains("document truncated"))
    }

    @Test func decodesUTF16WithABOM() throws {
        var data = Data([0xFF, 0xFE])
        data.append(try #require("hello".data(using: .utf16LittleEndian)))
        #expect(AppDocumentImport.decodeText(data) == "hello")
    }

    @Test func extractsSelectablePDFText() throws {
        let pdf = makeTextPDF("Hello PDF")
        let result = try AppDocumentImport.importDocument(
            name: "text.pdf",
            data: pdf,
            contentType: .pdf,
            characterBudget: 10_000,
            maxPixelDimension: 1024)
        guard case .text(let document) = result else {
            Issue.record("expected PDF text")
            return
        }
        #expect(document.text.contains("Hello PDF"))
    }

    /// A PDF with no text layer is rendered for the vision tower. The test
    /// also pins the vertical orientation: the dark rectangle was drawn in
    /// the top half of the PDF page, so the top of the rendered JPEG must be
    /// darker than the bottom.
    @Test func rendersScannedPDFPagesUpright() throws {
        let pdf = makeRectanglePDF()
        let result = try AppDocumentImport.importDocument(
            name: "scan.pdf",
            data: pdf,
            contentType: .pdf,
            characterBudget: 10_000,
            maxPixelDimension: 800)
        guard case .scannedImages(let images) = result else {
            Issue.record("expected scanned images")
            return
        }
        #expect(images.count == 1)
        let imageData = try #require(images.first?.data)
        #expect(!imageData.isEmpty)

        let source = try #require(
            CGImageSourceCreateWithData(imageData as CFData, nil))
        let image = try #require(
            CGImageSourceCreateImageAtIndex(source, 0, nil))
        let top = meanLuminance(image, in: 0.12..<0.38)
        let bottom = meanLuminance(image, in: 0.62..<0.88)
        #expect(top + 20 < bottom,
                "rendered page is vertically flipped (top \(top), bottom \(bottom))")
    }

    @Test func zipRoundTripsStoredEntries() throws {
        let entries = [
            (name: "a.txt", data: Data("hello".utf8)),
            (name: "dir/b.xml", data: Data("<x/>".utf8)),
        ]
        let archive = FinchZipArchive.write(entries)
        let read = try FinchZipArchive.read(archive)
        #expect(read["a.txt"] == Data("hello".utf8))
        #expect(read["dir/b.xml"] == Data("<x/>".utf8))
    }

    // MARK: - Fixtures

    private func makeTextPDF(_ text: String) -> Data {
        let output = NSMutableData()
        var box = CGRect(x: 0, y: 0, width: 400, height: 400)
        guard let consumer = CGDataConsumer(data: output as CFMutableData),
              let context = CGContext(consumer: consumer, mediaBox: &box, nil)
        else {
            Issue.record("could not create a PDF context")
            return Data()
        }
        context.beginPDFPage(nil)
        let font = CTFontCreateWithName("Helvetica" as CFString, 18, nil)
        let attributed = NSAttributedString(
            string: text,
            attributes: [
                NSAttributedString.Key(kCTFontAttributeName as String): font,
                NSAttributedString.Key(kCTForegroundColorAttributeName as String):
                    CGColor(gray: 0, alpha: 1),
            ])
        let line = CTLineCreateWithAttributedString(attributed)
        context.textPosition = CGPoint(x: 40, y: 300)
        CTLineDraw(line, context)
        context.endPDFPage()
        context.closePDF()
        return output as Data
    }

    private func makeRectanglePDF() -> Data {
        let output = NSMutableData()
        var box = CGRect(x: 0, y: 0, width: 400, height: 400)
        guard let consumer = CGDataConsumer(data: output as CFMutableData),
              let context = CGContext(consumer: consumer, mediaBox: &box, nil)
        else {
            Issue.record("could not create a PDF context")
            return Data()
        }
        context.beginPDFPage(nil)
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(box)
        context.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
        // PDF y grows upward, so this rectangle is in the top half.
        context.fill(CGRect(x: 40, y: 250, width: 320, height: 100))
        context.endPDFPage()
        context.closePDF()
        return output as Data
    }

    /// Mean of the darkest channel across a horizontal band of the decoded
    /// image. CGImage rows run from the top, which is what the orientation
    /// assertion depends on.
    private func meanLuminance(_ image: CGImage,
                               in fraction: Range<Double>) -> Double {
        guard let data = image.dataProvider?.data,
              let bytes = CFDataGetBytePtr(data) else { return 255 }
        let width = image.width
        let height = image.height
        let bytesPerRow = image.bytesPerRow
        let bytesPerPixel = max(1, image.bitsPerPixel / 8)
        let start = max(0, Int(Double(height) * fraction.lowerBound))
        let end = min(height, Int(Double(height) * fraction.upperBound))
        var total = 0.0
        var count = 0
        for y in stride(from: start, to: end, by: 3) {
            for x in stride(from: 0, to: width, by: 3) {
                let offset = y * bytesPerRow + x * bytesPerPixel
                total += Double(bytes[offset])
                count += 1
            }
        }
        return count > 0 ? total / Double(count) : 255
    }
}
