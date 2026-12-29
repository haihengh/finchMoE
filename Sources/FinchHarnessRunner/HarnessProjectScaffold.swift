import Foundation
import FinchCodeHarness

/// Creates the harness files for a project directory. Shared by the CLI's
/// `init` and the app's Harness tab so a new project is identical in both.
public enum HarnessProjectScaffold {
    /// Creates `harness/` (config, brief, conventions, artifacts) and returns
    /// the config that is now on disk. Existing files are never overwritten.
    @discardableResult
    public static func create(projectRoot: URL) throws -> HarnessRunConfig {
        let harness = projectRoot.appendingPathComponent("harness")
        try FileManager.default.createDirectory(
            at: harness.appendingPathComponent("artifacts"),
            withIntermediateDirectories: true)

        let configURL = HarnessRunConfig.configURL(projectRoot: projectRoot)
        let config: HarnessRunConfig
        if FileManager.default.fileExists(atPath: configURL.path) {
            config = try HarnessRunConfig.load(projectRoot: projectRoot)
        } else {
            let template = HarnessRunConfig(
                projectName: projectRoot.lastPathComponent,
                models: .twoTier(
                    large: .local(
                        id: "large",
                        directory: URL(fileURLWithPath: "/path/to/large-model.finch"),
                        maxContextTokens: 32_768,
                        defaultMaxOutputTokens: 4_096),
                    small: .local(
                        id: "small",
                        directory: URL(fileURLWithPath: "/path/to/small-model.finch"),
                        maxContextTokens: 8_192,
                        defaultMaxOutputTokens: 2_048)),
                serverBinary: defaultServerBinaryPath()
                    ?? "/path/to/.build/release/FinchMoEServer")
            try template.save(projectRoot: projectRoot)
            config = template
        }

        try writeIfMissing(
            at: config.briefURL(projectRoot: projectRoot),
            contents: """
            # Project brief

            Describe what this project is for, who it serves, and what success
            looks like. Keep it short: the harness reads this at every step.

            ## Success criteria

            - ...
            """)
        try writeIfMissing(
            at: config.conventionsURL(projectRoot: projectRoot),
            contents: """
            # Conventions

            Language, style, build/test commands, and anything the coder must
            not change. The planner budgets tasks against this.
            """)
        return config
    }

    /// The FinchMoEServer executable beside the running binary, when present.
    /// Works for SwiftPM builds (`FinchMoEMac`/`FinchHarness` next to
    /// `FinchMoEServer`) and for the packaged app, whose bundle keeps the
    /// Release `FinchMoEServer` in `Contents/MacOS` beside the UI binary.
    public static func defaultServerBinaryPath() -> String? {
        guard let executable = Bundle.main.executableURL else { return nil }
        let sibling = executable.deletingLastPathComponent()
            .appendingPathComponent("FinchMoEServer")
        return FileManager.default.fileExists(atPath: sibling.path)
            ? sibling.path : nil
    }

    /// True when a configured server path points at a SwiftPM debug build
    /// (`-Onone`), which decodes several times slower than a Release build.
    /// Projects scaffolded from a debug `swift run` used to persist that path;
    /// the packaged app should migrate them to its bundled Release server.
    public static func isDebugServerPath(_ path: String) -> Bool {
        path.contains("/.build/debug/")
            || path.contains("/.build/out/Products/Debug/")
    }

    private static func writeIfMissing(at url: URL, contents: String) throws {
        guard !FileManager.default.fileExists(atPath: url.path) else { return }
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        try Data(contents.utf8).write(to: url, options: .atomic)
    }
}
