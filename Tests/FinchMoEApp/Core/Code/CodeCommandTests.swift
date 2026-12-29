import Foundation
import Testing
@testable import FinchMoEAppCore

@Suite struct CodeCommandTests {
    @Test func parsesFencesDeduplicatesAndIgnoresUnclosed() throws {
        let text = """
        First I will inspect.

        ```finch-run
        git status --short
        ```

        ```finch-run
        git status --short
        ```

        ```finch-run
        git add .
        git commit -m "Update"
        ```

        ```finch-run
        echo unclosed
        """
        let commands = CodeCommandParser.commands(in: text)
        #expect(commands.count == 2)
        #expect(commands[0] == "git status --short")
        #expect(commands[1] == "git add .\ngit commit -m \"Update\"")
    }

    @Test func safetyHeuristicMarksInsideAndOutsideCommands() {
        let workspace = URL(fileURLWithPath: "/Users/test/site2")
        #expect(CodeCommandSafety.isWorkspaceContained(
            "git status --short", workspace: workspace))
        #expect(CodeCommandSafety.isWorkspaceContained(
            "git push -u origin main", workspace: workspace))
        #expect(CodeCommandSafety.isWorkspaceContained(
            "printf hello", workspace: workspace))
        #expect(!CodeCommandSafety.isWorkspaceContained(
            "cat ../outside.txt", workspace: workspace))
        #expect(!CodeCommandSafety.isWorkspaceContained(
            "sudo rm -rf /tmp/x", workspace: workspace))
        #expect(!CodeCommandSafety.isWorkspaceContained(
            "cp /etc/hosts ./hosts", workspace: workspace))
    }

    @Test func runnerCapturesOutputAndExitCode() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent(
                "CodeCommandTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let runner = CodeCommandRunner(workspace: root, timeout: 5)

        let ok = try runner.run("printf 'hello-tool'")
        #expect(ok.passed)
        #expect(ok.exitCode == 0)
        #expect(ok.output == "hello-tool")

        let failed = try runner.run("printf 'bad' >&2; exit 7")
        #expect(!failed.passed)
        #expect(failed.exitCode == 7)
        #expect(failed.output.contains("bad"))
    }

    @Test func promptTextIncludesOutputAndSkippedState() {
        let run = CodeCommandResult(command: "echo hi", output: "hi\n",
                                    exitCode: 0)
        let skipped = CodeCommandResult.skipped("git push")
        let text = CodeCommandPrompts.resultsText([run, skipped])
        #expect(text.contains("Command: echo hi"))
        #expect(text.contains("exit 0"))
        #expect(text.contains("hi"))
        #expect(text.contains("skipped by user"))
        #expect(CodeCommandPrompts.continuation([run])
            .contains("finch-run block"))
    }
}
