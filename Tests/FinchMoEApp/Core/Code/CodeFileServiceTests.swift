import Foundation
import Testing
@testable import FinchMoEAppCore

@Suite struct CodeFileServiceTests {
    @Test func listingSkipsHiddenAndGeneratedFoldersAndSortsDirectoriesFirst() throws {
        let workspace = try makeWorkspace()
        try FileManager.default.createDirectory(
            at: workspace.appendingPathComponent("Sources"),
            withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: workspace.appendingPathComponent(".build"),
            withIntermediateDirectories: true)
        try "let x = 1\n".write(
            to: workspace.appendingPathComponent("main.swift"),
            atomically: true, encoding: .utf8)
        try "secret\n".write(
            to: workspace.appendingPathComponent(".env"),
            atomically: true, encoding: .utf8)
        try "generated\n".write(
            to: workspace.appendingPathComponent(".build/output.txt"),
            atomically: true, encoding: .utf8)

        let listing = try CodeFileService().directoryListing(
            workspace: workspace, relativePath: "", showHidden: false)
        #expect(listing.entries.map(\.name) == ["Sources", "main.swift"])
        #expect(listing.entries.first?.isDirectory == true)
    }

    @Test func listingCanIncludeOrdinaryHiddenFiles() throws {
        let workspace = try makeWorkspace()
        try "secret\n".write(
            to: workspace.appendingPathComponent(".env"),
            atomically: true, encoding: .utf8)

        let listing = try CodeFileService().directoryListing(
            workspace: workspace, relativePath: "", showHidden: true)
        #expect(listing.entries.map(\.name) == [".env"])
    }

    @Test func readsUTF8TextAndReportsLanguage() throws {
        let workspace = try makeWorkspace()
        try "print(\"hi\")\n".write(
            to: workspace.appendingPathComponent("hello.py"),
            atomically: true, encoding: .utf8)

        let contents = try CodeFileService().readFile(
            workspace: workspace, relativePath: "hello.py")
        #expect(contents.text == "print(\"hi\")\n")
        #expect(contents.language == "python")
        #expect(!contents.truncated)
    }

    @Test func rejectsTraversalAndAbsolutePaths() throws {
        let workspace = try makeWorkspace()
        let service = CodeFileService()

        #expect(throws: CodeFileError.self) {
            try service.readFile(workspace: workspace,
                                 relativePath: "../outside.txt")
        }
        #expect(throws: CodeFileError.self) {
            try service.readFile(workspace: workspace,
                                 relativePath: "/etc/passwd")
        }
    }

    @Test func rejectsSymlinkEscapes() throws {
        let workspace = try makeWorkspace()
        let outside = try makeWorkspace()
        try "outside\n".write(
            to: outside.appendingPathComponent("secret.txt"),
            atomically: true, encoding: .utf8)
        try FileManager.default.createSymbolicLink(
            at: workspace.appendingPathComponent("link.txt"),
            withDestinationURL: outside.appendingPathComponent("secret.txt"))

        #expect(throws: CodeFileError.self) {
            try CodeFileService().readFile(workspace: workspace,
                                           relativePath: "link.txt")
        }
    }

    @Test func createsRenamesAndMovesFiles() throws {
        let workspace = try makeWorkspace()
        let service = CodeFileService()

        let path = try service.createFile(
            workspace: workspace, directory: "", name: "notes.txt",
            contents: "hello\n")
        #expect(path == "notes.txt")
        #expect(try String(contentsOf: workspace.appendingPathComponent(path),
                           encoding: .utf8) == "hello\n")

        let folder = try service.createDirectory(
            workspace: workspace, directory: "", name: "docs")
        #expect(folder == "docs")
        #expect(service.isDirectory(workspace: workspace,
                                    relativePath: "docs"))

        let moved = try service.move(
            workspace: workspace, relativePath: "notes.txt",
            toDirectory: "docs")
        #expect(moved == "docs/notes.txt")

        let renamed = try service.rename(
            workspace: workspace, relativePath: moved, to: "readme.txt")
        #expect(renamed == "docs/readme.txt")
        #expect(!service.isDirectory(workspace: workspace,
                                     relativePath: renamed))
        #expect(try String(contentsOf:
                            workspace.appendingPathComponent(renamed),
                          encoding: .utf8) == "hello\n")
    }

    @Test func refusesToOverwriteOrMoveAFolderIntoItself() throws {
        let workspace = try makeWorkspace()
        let service = CodeFileService()
        _ = try service.createFile(workspace: workspace, directory: "",
                                   name: "one.txt", contents: "1")
        #expect(throws: CodeFileError.alreadyExists) {
            try service.createFile(workspace: workspace, directory: "",
                                   name: "one.txt", contents: "2")
        }

        _ = try service.createDirectory(workspace: workspace, directory: "",
                                        name: "outer")
        _ = try service.createDirectory(workspace: workspace,
                                        directory: "outer", name: "inner")
        #expect(throws: CodeFileError.cannotMove) {
            try service.move(workspace: workspace,
                             relativePath: "outer",
                             toDirectory: "outer/inner")
        }
    }

    @Test func writesResolveInsideTheWorkspaceOnly() throws {
        let workspace = try makeWorkspace()
        let outside = try makeWorkspace()
        let service = CodeFileService()

        #expect(throws: CodeFileError.self) {
            try service.writeFile(workspace: workspace,
                                  relativePath: "../outside.txt",
                                  contents: "bad")
        }
        #expect(throws: CodeFileError.self) {
            try service.writeFile(workspace: workspace,
                                  relativePath: ".git/config",
                                  contents: "bad")
        }

        try FileManager.default.createSymbolicLink(
            at: workspace.appendingPathComponent("link"),
            withDestinationURL: outside)
        #expect(throws: CodeFileError.self) {
            try service.writeFile(workspace: workspace,
                                  relativePath: "link/escape.txt",
                                  contents: "bad")
        }
    }

    @Test func importsExternalItemsWithoutOverwriting() throws {
        let workspace = try makeWorkspace()
        let sourceDirectory = try makeWorkspace()
        let source = sourceDirectory.appendingPathComponent("photo.jpg")
        try Data([1, 2, 3]).write(to: source)
        let service = CodeFileService()

        let first = try service.importItem(
            from: source, into: "", workspace: workspace, move: false)
        let second = try service.importItem(
            from: source, into: "", workspace: workspace, move: false)
        #expect(first == "photo.jpg")
        #expect(second == "photo 2.jpg")
        #expect(FileManager.default.fileExists(atPath: source.path))

        let moved = try service.importItem(
            from: source, into: "", workspace: workspace, move: true)
        #expect(moved == "photo 3.jpg")
        #expect(!FileManager.default.fileExists(atPath: source.path))
    }

    @Test func classifiesPreviewKindsByExtension() {
        #expect(CodeFileService.kind(for: "README.md") == .markdown)
        #expect(CodeFileService.kind(for: "index.HTML") == .html)
        #expect(CodeFileService.kind(for: "icon.svg") == .svg)
        #expect(CodeFileService.kind(for: "report.pdf") == .pdf)
        #expect(CodeFileService.kind(for: "photo.PNG") == .image)
        #expect(CodeFileService.kind(for: "clip.mp4") == .video)
        #expect(CodeFileService.kind(for: "main.swift") == .text(language: "swift"))
        #expect(CodeFileService.kind(for: "LICENSE") == .text(language: nil))
    }

    @Test func rejectsBinaryAndTruncatesLargeFiles() throws {
        let workspace = try makeWorkspace()
        try Data([0x00, 0x01, 0x02]).write(
            to: workspace.appendingPathComponent("binary.dat"))

        #expect(throws: CodeFileError.self) {
            try CodeFileService().readFile(workspace: workspace,
                                           relativePath: "binary.dat")
        }

        try String(repeating: "a", count: 64).write(
            to: workspace.appendingPathComponent("large.txt"),
            atomically: true, encoding: .utf8)
        let contents = try CodeFileService().readFile(
            workspace: workspace, relativePath: "large.txt",
            maximumBytes: 16)
        #expect(contents.truncated)
        #expect(contents.byteCount == 16)
    }

    private func makeWorkspace() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("CodeFileServiceTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        return directory
    }
}
