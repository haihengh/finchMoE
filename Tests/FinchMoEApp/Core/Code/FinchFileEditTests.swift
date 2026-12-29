import Foundation
import Testing
@testable import FinchMoEAppCore

@Suite struct FinchFileEditTests {
    @Test func parsesOneCompleteFileBlock() throws {
        let source = """
        Here is the page.

        ```finch-file path=index.html
        <!doctype html>
        <h1>Hello</h1>
        ```

        Open it in the preview.
        """
        let edits = FinchFileEditParser.edits(in: source)
        let edit = try #require(edits.first)
        #expect(edits.count == 1)
        #expect(edit.path == "index.html")
        #expect(edit.content == "<!doctype html>\n<h1>Hello</h1>\n")
        #expect(edit.lineCount == 2)
    }

    @Test func parsesMultipleFilesAndQuotedNames() {
        let source = """
        ```finch-file path="styles/main.css"
        body { color: red; }
        ```
        ```finch-file:app.js
        console.log("hi");
        ```
        """
        let edits = FinchFileEditParser.edits(in: source)
        #expect(edits.count == 2)
        #expect(edits[0].path == "styles/main.css")
        #expect(edits[0].content == "body { color: red; }\n")
        #expect(edits[1].path == "app.js")
    }

    @Test func anUnclosedBlockIsNeverProposed() {
        let source = """
        ```finch-file path=index.html
        <!doctype html>
        """
        #expect(FinchFileEditParser.edits(in: source).isEmpty)
    }

    @Test func aFourBacktickFenceCanContainThreeBackticks() throws {
        let source = """
        ````finch-file path=README.md
        # Demo

        ```swift
        print("hi")
        ```
        ````
        """
        let edit = try #require(FinchFileEditParser.edits(in: source).first)
        #expect(edit.path == "README.md")
        #expect(edit.content.contains("```swift"))
        #expect(edit.content.contains("print(\"hi\")"))
    }

    @Test func theLastBlockForAPathWins() throws {
        let source = """
        ```finch-file path=index.html
        first
        ```
        ```finch-file path=index.html
        second
        ```
        """
        let edit = try #require(FinchFileEditParser.edits(in: source).first)
        #expect(FinchFileEditParser.edits(in: source).count == 1)
        #expect(edit.content == "second\n")
    }

    @Test func parsesFinchCopyBlocks() throws {
        let source = """
        Moving the binary asset into public.

        ```finch-copy
        from: asset/ziwei icon.jpg
        to: public/asset/ziwei-icon.jpg
        ```

        ```finch-copy
        from: "asset/finchmoe-app-icon.png"
        to: "public/asset/finchmoe-app-icon.png"
        ```
        """
        let copies = FinchCopyParser.copies(in: source)
        #expect(copies.count == 2)
        #expect(copies[0].source == "asset/ziwei icon.jpg")
        #expect(copies[0].destination == "public/asset/ziwei-icon.jpg")
        #expect(copies[1].source == "asset/finchmoe-app-icon.png")
        #expect(copies[1].destination == "public/asset/finchmoe-app-icon.png")
    }

    @Test func anUnclosedCopyBlockIsNeverProposed() {
        let source = """
        ```finch-copy
        from: asset/a.png
        to: public/a.png
        """
        #expect(FinchCopyParser.copies(in: source).isEmpty)
    }

    @Test func thePromptExplainsFinchCopyAndBinaryGuard() {
        let instruction = FileEditPrompt.instruction
        #expect(instruction.contains("finch-copy"))
        #expect(instruction.contains("Never write a text placeholder"))
    }

    @Test func fileEditIntentMatchesCreationRequestsOnly() {
        #expect(FileEditPrompt.isFileEditRequest(
            "Create a prototype HTML site with three pages."))
        #expect(FileEditPrompt.isFileEditRequest(
            "Write index.html and styles.css."))
        #expect(!FileEditPrompt.isFileEditRequest(
            "Explain what this function does."))
        #expect(!FileEditPrompt.isFileEditRequest(
            "Summarize the README."))
    }

    @Test func thePromptAddsTheFileBlockFormat() {
        let augmented = FileEditPrompt.augment(
            "User request: build a site",
            userText: "build a site")
        #expect(augmented.contains("finch-file"))
        #expect(augmented.contains("User request: build a site"))
        #expect(FileEditPrompt.augment("plain",
                                       userText: "explain this")
                == "plain")
    }
}
