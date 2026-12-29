import FinchMoEAppCore
import PDFKit
import Testing
import UniformTypeIdentifiers
@testable import FinchMoEMacPresentation

@Suite struct AppDocumentExportTests {
    private var sample: MarkdownDocument {
        MarkdownDocument.parse("""
        # Quarterly Report

        Revenue grew **12%** this quarter.

        - North
        - South

        ```swift
        let x = 1
        ```

        > Note the margin.

        | Region | Revenue |
        | --- | ---: |
        | North | 42 |
        """)
    }

    @Test func writesAPaginatedPDF() throws {
        let data = try AppDocumentExport.pdfData(for: sample)
        #expect(data.prefix(4) == Data("%PDF".utf8))

        let pdf = try #require(PDFDocument(data: data))
        #expect(pdf.pageCount >= 1)
        let text = (0..<pdf.pageCount)
            .compactMap { pdf.page(at: $0)?.string }
            .joined(separator: "\n")
        #expect(text.contains("Quarterly Report"))
        #expect(text.contains("Revenue grew"))
        #expect(text.contains("12%"))
        #expect(text.contains("North"))
    }

    @Test func longAnswersFlowAcrossPages() throws {
        let paragraphs = (1...260)
            .map { "Paragraph \($0): the quick brown fox jumps over the lazy dog." }
            .joined(separator: "\n\n")
        let document = MarkdownDocument.parse("# Long Answer\n\n" + paragraphs)
        let data = try AppDocumentExport.pdfData(for: document)
        let pdf = try #require(PDFDocument(data: data))
        #expect(pdf.pageCount > 1)
    }

    @Test func writesAReadableDocxPackage() throws {
        let data = try AppDocumentExport.docxData(for: sample)
        let parts = try FinchZipArchive.read(data)
        #expect(parts["[Content_Types].xml"] != nil)
        #expect(parts["_rels/.rels"] != nil)
        #expect(parts["word/styles.xml"] != nil)
        let documentXML = try #require(parts["word/document.xml"])

        let text = AppDocumentImport.extractWordText(documentXML)
        #expect(text.contains("Quarterly Report"))
        #expect(text.contains("Revenue grew"))
        #expect(text.contains("12%"))
        #expect(text.contains("North"))
        #expect(text.contains("let x = 1"))
        #expect(text.contains("Region"))

        // The same parser the importer uses reads the exported package back.
        let imported = try AppDocumentImport.importDocument(
            name: "answer.docx",
            data: data,
            contentType: AppDocumentExport.docxType,
            characterBudget: 10_000,
            maxPixelDimension: 1024)
        guard case .text(let extracted) = imported else {
            Issue.record("expected exported DOCX to import as text")
            return
        }
        #expect(extracted.text.contains("Quarterly Report"))
        #expect(extracted.text.contains("Revenue grew"))
    }

    @Test func conversationTranscriptKeepsTurnsAndDocumentNames() {
        let session = ChatSession(title: "Quarterly Report", messages: [
            ChatMessage(
                role: .user,
                text: "Summarize this.",
                documents: [ChatDocumentAttachment(name: "notes.txt", text: "Alpha")]),
            ChatMessage(role: .assistant, text: "The report says alpha."),
        ])
        let markdown = ChatSessionSidebar.markdownTranscript(session)
        #expect(markdown.contains("# Quarterly Report"))
        #expect(markdown.contains("## You"))
        #expect(markdown.contains("Attached documents: notes.txt"))
        #expect(markdown.contains("## FinchMoE"))
        #expect(markdown.contains("The report says alpha."))
        let document = MarkdownDocument.parse(markdown)
        #expect(!document.isEmpty)
    }

    @Test func exportsHTMLAndProposedFilesAsCode() throws {
        let document = MarkdownDocument.parse("""
        ```html
        <h1>Hello</h1>
        ```
        ```finch-file path=index.html
        <h1>Hi</h1>
        ```
        """)

        let data = try AppDocumentExport.docxData(for: document)
        let parts = try FinchZipArchive.read(data)
        let documentXML = try #require(parts["word/document.xml"])
        let text = AppDocumentImport.extractWordText(documentXML)
        #expect(text.contains("<h1>Hello</h1>"))
        #expect(text.contains("File: index.html"))
        #expect(text.contains("<h1>Hi</h1>"))
    }

    @Test func suggestsAFileNameFromTheFirstLine() {
        let name = AppDocumentExport.suggestedFileName(for: sample, format: .pdf)
        #expect(name == "Quarterly Report.pdf")
        let docx = AppDocumentExport.suggestedFileName(for: sample, format: .docx)
        #expect(docx == "Quarterly Report.docx")
    }

    @Test func emptyDocumentsCannotBeExported() {
        #expect(throws: AppDocumentExportError.self) {
            _ = try AppDocumentExport.pdfData(for: .empty)
        }
        #expect(throws: AppDocumentExportError.self) {
            _ = try AppDocumentExport.docxData(for: .empty)
        }
    }
}
