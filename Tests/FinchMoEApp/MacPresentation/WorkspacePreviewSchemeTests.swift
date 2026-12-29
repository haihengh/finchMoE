import Foundation
import Testing
@testable import FinchMoEMacPresentation

@MainActor
@Suite struct WorkspacePreviewSchemeTests {
    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(
                "WorkspacePreviewSchemeTests-\(UUID().uuidString)",
                isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        return directory
    }

    @Test func pathsResolveUnderTheWebRoot() throws {
        let root = try temporaryDirectory()
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("_astro"),
            withIntermediateDirectories: true)
        try "body{}".write(
            to: root.appendingPathComponent("_astro/app.css"),
            atomically: true, encoding: .utf8)
        try "<html></html>".write(
            to: root.appendingPathComponent("index.html"),
            atomically: true, encoding: .utf8)

        #expect(WorkspacePreviewSchemeHandler.resolve(
            relativePath: "/", root: root)?.lastPathComponent == "index.html")
        #expect(WorkspacePreviewSchemeHandler.resolve(
            relativePath: "/_astro/app.css", root: root)?.lastPathComponent
            == "app.css")
        // Traversal, a directory and a missing file are all refused.
        #expect(WorkspacePreviewSchemeHandler.resolve(
            relativePath: "/../secret.txt", root: root) == nil)
        #expect(WorkspacePreviewSchemeHandler.resolve(
            relativePath: "/_astro", root: root) == nil)
        #expect(WorkspacePreviewSchemeHandler.resolve(
            relativePath: "/missing.css", root: root) == nil)
    }

    @Test func documentURLsAndMimeTypes() {
        let file = URL(fileURLWithPath: "/tmp/site/dist/index.html")
        let url = WorkspacePreviewSchemeHandler.documentURL(for: file)
        #expect(url?.scheme == WorkspacePreviewSchemeHandler.scheme)
        #expect(url?.host == WorkspacePreviewSchemeHandler.host)
        #expect(url?.path == "/index.html")

        #expect(WorkspacePreviewSchemeHandler.mimeType(for: file)
            == "text/html")
        #expect(WorkspacePreviewSchemeHandler.mimeType(
            for: URL(fileURLWithPath: "/tmp/app.css")) == "text/css")
        #expect(WorkspacePreviewSchemeHandler.mimeType(
            for: URL(fileURLWithPath: "/tmp/app.mjs")) == "text/javascript")
        #expect(WorkspacePreviewSchemeHandler.mimeType(
            for: URL(fileURLWithPath: "/tmp/logo.svg")) == "image/svg+xml")
    }
}
