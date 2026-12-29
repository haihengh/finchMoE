import Foundation
import Testing
@testable import FinchMoEAppCore

@Suite struct CodeReferenceLocatorTests {
    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(
                "CodeReferenceLocatorTests-\(UUID().uuidString)",
                isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        return directory
    }

    @Test func termsPickPathsAndSymbolsOnly() {
        let terms = CodeReferenceLocator.terms(
            in: "Please look at Sources/App.swift and runCodeTurn; "
                + "the plain words stay out.")
        #expect(terms.contains("Sources/App.swift"))
        #expect(terms.contains("runCodeTurn"))
        #expect(!terms.contains("plain"))
        #expect(!terms.contains("look"))
    }

    @Test func findsFilesByPathAndSymbol() throws {
        let root = try temporaryDirectory()
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("Sources"),
            withIntermediateDirectories: true)
        try "struct HarnessRunner { func runCodeTurn() {} }\n".write(
            to: root.appendingPathComponent("Sources/HarnessRunner.swift"),
            atomically: true, encoding: .utf8)
        try "struct Other {}\n".write(
            to: root.appendingPathComponent("Sources/Other.swift"),
            atomically: true, encoding: .utf8)

        let references = CodeReferenceLocator().locate(
            workspace: root,
            request: "How does runCodeTurn work in HarnessRunner.swift?")
        #expect(references.first?.path == "Sources/HarnessRunner.swift")
        #expect(!references.contains { $0.path == "Sources/Other.swift" })
    }

    @Test func findsFilesByNaturalLanguageName() throws {
        let root = try temporaryDirectory()
        try "export default 1\n".write(
            to: root.appendingPathComponent("ThemeToggle.astro"),
            atomically: true, encoding: .utf8)
        let references = CodeReferenceLocator().locate(
            workspace: root,
            request: "Where is the theme toggle implemented?")
        #expect(references.contains { $0.path == "ThemeToggle.astro" })
    }

    @Test func keywordsMatchWholeWordsNotSubstrings() throws {
        let root = try temporaryDirectory()
        let components = root.appendingPathComponent("components")
        try FileManager.default.createDirectory(
            at: components, withIntermediateDirectories: true)
        try "Run 125B parameter models locally on Apple Silicon.\n".write(
            to: components.appendingPathComponent("Hero.tsx"),
            atomically: true, encoding: .utf8)
        try "const blur = WebkitBackdropFilter.\n".write(
            to: components.appendingPathComponent("Header.tsx"),
            atomically: true, encoding: .utf8)
        try String(repeating: "{ icon: \"/asset/a.png\", }\n", count: 8)
            .write(to: components.appendingPathComponent("ProductGrid.tsx"),
                   atomically: true, encoding: .utf8)

        let references = CodeReferenceLocator().locate(
            workspace: root,
            request: "app icons are still not showing up in web page")
        #expect(references.contains { $0.path == "components/ProductGrid.tsx" })
        #expect(!references.contains { $0.path == "components/Hero.tsx" },
                "icon must not match Silicon")
        #expect(!references.contains { $0.path == "components/Header.tsx" },
                "web must not match Webkit")
    }

    @Test func generatedFoldersAreNeverRead() throws {
        let root = try temporaryDirectory()
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("node_modules"),
            withIntermediateDirectories: true)
        try "const HarnessRunner = 1\n".write(
            to: root.appendingPathComponent("node_modules/bundle.js"),
            atomically: true, encoding: .utf8)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("out"),
            withIntermediateDirectories: true)
        try "const HarnessRunner = 1; tsx\n".write(
            to: root.appendingPathComponent("out/bundle.js"),
            atomically: true, encoding: .utf8)

        let references = CodeReferenceLocator().locate(
            workspace: root, request: "HarnessRunner")
        #expect(references.isEmpty)
    }

    @Test func textIsBoundedByTheBudget() throws {
        let root = try temporaryDirectory()
        let content = String(repeating: "HarnessRunner line\n", count: 500)
        try content.write(
            to: root.appendingPathComponent("Runner.swift"),
            atomically: true, encoding: .utf8)

        let references = CodeReferenceLocator().locate(
            workspace: root,
            request: "HarnessRunner",
            limits: .init(maximumFileCharacters: 400,
                          maximumTotalCharacters: 400))
        let reference = try #require(references.first)
        #expect(reference.truncated)
        #expect(reference.text.count <= 410)
    }

    @Test func naturalLanguageRequestFindsSourceFiles() throws {
        let root = try temporaryDirectory()
        let components = root.appendingPathComponent("src/components")
        try FileManager.default.createDirectory(at: components,
                                                withIntermediateDirectories: true)
        try "<a class=\"btn\">Download App</a>\n<div class=\"icon\"></div>\n"
            .write(to: components.appendingPathComponent("Hero.astro"),
                   atomically: true, encoding: .utf8)
        try "<article><a class=\"cta-button\">Download on App Store</a></article>\n"
            .write(to: components.appendingPathComponent("ProductCard.astro"),
                   atomically: true, encoding: .utf8)
        try "export default 1\n".write(
            to: root.appendingPathComponent("src/other.ts"),
            atomically: true, encoding: .utf8)

        let references = CodeReferenceLocator().locate(
            workspace: root,
            request: "remove the download button and make the icons smaller")
        #expect(references.contains { $0.path == "src/components/Hero.astro" })
        #expect(references.contains { $0.path == "src/components/ProductCard.astro" })
        #expect(!references.contains { $0.path == "src/other.ts" })
    }

    @Test func explicitGeneratedPathIsRead() throws {
        let root = try temporaryDirectory()
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("dist"),
            withIntermediateDirectories: true)
        try "<!doctype html><a class=\"btn\">Download App</a>\n".write(
            to: root.appendingPathComponent("dist/index.html"),
            atomically: true, encoding: .utf8)
        try "<h1>New Hero</h1>\n".write(
            to: root.appendingPathComponent("Hero.astro"),
            atomically: true, encoding: .utf8)

        let references = CodeReferenceLocator().locate(
            workspace: root,
            request: "keep it like \(root.path)/dist/index.html and remove the download button")
        #expect(references.contains { $0.path == "dist/index.html" })
    }

    @Test func componentEditPullsInItsImporter() throws {
        let root = try temporaryDirectory()
        let components = root.appendingPathComponent("src/components")
        let pages = root.appendingPathComponent("src/pages")
        try FileManager.default.createDirectory(at: components,
                                                withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: pages,
                                                withIntermediateDirectories: true)
        try "<a class=\"btn\">Download App</a>\n".write(
            to: components.appendingPathComponent("Hero.astro"),
            atomically: true, encoding: .utf8)
        try "---\nimport Hero from '../components/Hero.astro';\n---\n<Hero />\n"
            .write(to: pages.appendingPathComponent("index.astro"),
                   atomically: true, encoding: .utf8)

        let references = CodeReferenceLocator().locate(
            workspace: root,
            request: "remove the download button")
        #expect(references.contains { $0.path == "src/components/Hero.astro" })
        #expect(references.contains { $0.path == "src/pages/index.astro" })
    }

    @Test func vagueFollowUpFallsBackToEntryFiles() throws {
        let root = try temporaryDirectory()
        let pages = root.appendingPathComponent("src/pages")
        try FileManager.default.createDirectory(at: pages,
                                                withIntermediateDirectories: true)
        try "<h1>Home</h1>\n".write(
            to: pages.appendingPathComponent("index.astro"),
            atomically: true, encoding: .utf8)

        let references = CodeReferenceLocator().locate(
            workspace: root, request: "still not right")
        #expect(references.contains { $0.path == "src/pages/index.astro" })
    }
}
