import Testing
import Foundation
@testable import FinchCodeHarness

@Suite struct HarnessResponseTests {
    @Test func jsonIsExtractedFromProseAndFences() throws {
        let wrapped = """
        Here is the plan.
        ```json
        {"plan": "Do it", "tasks": [{"id": "0001", "title": "T",
         "goal": "G", "acceptance": ["A"]}]}
        ```
        Done.
        """
        let json = try HarnessJSON.extract(from: wrapped)
        #expect(json.hasPrefix("{"))
        #expect(json.hasSuffix("}"))
        #expect(json.contains("\"tasks\""))

        let braced = #"{"note": "a } inside a string"}"#
        #expect(try HarnessJSON.extract(from: braced) == braced)
    }

    @Test func aResponseWithoutJSONFails() {
        #expect(throws: HarnessJSONError.noJSONObject) {
            _ = try HarnessJSON.extract(from: "no json here")
        }
        #expect(throws: HarnessJSONError.incompleteJSON) {
            _ = try HarnessJSON.extract(from: #"{"tasks": [{"id": "0001", "ti"#)
        }
    }

    @Test func aPlanDecodesAndValidates() throws {
        let text = """
        {"plan": "Ship it", "tasks": [
          {"id": "0001", "title": "First", "goal": "Do first",
           "acceptance": ["first works"], "verifyCommand": "swift build"},
          {"id": "0002", "title": "Second", "goal": "Do second",
           "acceptance": ["second works"], "dependsOn": ["0001"]}
        ]}
        """
        let plan = try HarnessJSON.decode(HarnessPlanResponse.self, from: text)
        #expect(plan.tasks.count == 2)
        let cards = try plan.validatedCards()
        #expect(cards.map(\.id) == ["0001", "0002"])
        #expect(cards[1].dependsOn == ["0001"])
        #expect(cards[0].verifyCommand == "swift build")
    }

    @Test func aPlanWithABadDependencyIsRejected() throws {
        let plan = HarnessPlanResponse(tasks: [
            HarnessTaskCardSeed(id: "0001", title: "A", goal: "A",
                                acceptance: ["a"], dependsOn: ["9999"]),
        ])
        #expect(throws: HarnessTaskCardError.unknownDependency(
            id: "0001", dependency: "9999")) {
            _ = try plan.validatedCards()
        }
    }

    @Test func aReviewMustCoverEveryTaskExactlyOnce() throws {
        let taskIDs = ["0001", "0002"]
        let complete = HarnessReviewResponse(verdicts: [
            HarnessReviewVerdict(taskID: "0001", verdict: .approve, notes: "ok"),
            HarnessReviewVerdict(taskID: "0002", verdict: .revise, notes: "fix"),
        ])
        try complete.validate(taskIDs: taskIDs)

        let missing = HarnessReviewResponse(verdicts: [
            HarnessReviewVerdict(taskID: "0001", verdict: .approve, notes: "ok"),
        ])
        #expect(throws: HarnessReviewResponse.ValidationError.missingVerdicts(["0002"])) {
            try missing.validate(taskIDs: taskIDs)
        }

        let duplicate = HarnessReviewResponse(verdicts: [
            HarnessReviewVerdict(taskID: "0001", verdict: .approve, notes: "ok"),
            HarnessReviewVerdict(taskID: "0001", verdict: .revise, notes: "no"),
            HarnessReviewVerdict(taskID: "0002", verdict: .approve, notes: "ok"),
        ])
        #expect(throws: HarnessReviewResponse.ValidationError.duplicateTask("0001")) {
            try duplicate.validate(taskIDs: taskIDs)
        }

        let unknown = HarnessReviewResponse(verdicts: [
            HarnessReviewVerdict(taskID: "0003", verdict: .approve, notes: "?"),
        ])
        #expect(throws: HarnessReviewResponse.ValidationError.unknownTask("0003")) {
            try unknown.validate(taskIDs: taskIDs)
        }
    }

    @Test func theOrchestratorContractIsChecked() throws {
        try HarnessOrchestratorResponse(action: .continueWork,
                                        reason: "on track").validate()
        try HarnessOrchestratorResponse(action: .requeue,
                                        taskID: "0001",
                                        reason: "narrow it").validate()
        try HarnessOrchestratorResponse(
            action: .splitTask,
            reason: "too large",
            task: HarnessTaskCardSeed(id: "0002", title: "Half",
                                      goal: "Half", acceptance: ["half"])).validate()

        #expect(throws: HarnessOrchestratorResponse.ValidationError.missingTaskID(.requeue)) {
            try HarnessOrchestratorResponse(action: .requeue,
                                            reason: "no id").validate()
        }
        #expect(throws: HarnessOrchestratorResponse.ValidationError.missingTask) {
            try HarnessOrchestratorResponse(action: .addTask,
                                            reason: "no card").validate()
        }

        let json = #"{"action":"requeue","taskID":"0001","reason":"retry"}"#
        let decoded = try HarnessJSON.decode(HarnessOrchestratorResponse.self, from: json)
        #expect(decoded.action == .requeue)
    }

    @Test func coderFileBlocksAreParsed() {
        let text = """
        Preamble
        ```finch-file path=Sources/App/A.swift
        struct A {}
        ```
        ```finch-file Sources/App/B.swift
        struct B {}
        ```
        """
        let edits = HarnessFileEditParser.edits(in: text)
        #expect(edits.map(\.path) == ["Sources/App/A.swift", "Sources/App/B.swift"])
        #expect(edits[0].content == "struct A {}\n")
        #expect(edits[1].content == "struct B {}\n")
    }

    @Test func theLastBlockForAPathWins() {
        let text = """
        ```finch-file A.swift
        first
        ```
        ```finch-file A.swift
        second
        ```
        """
        let edits = HarnessFileEditParser.edits(in: text)
        #expect(edits.count == 1)
        #expect(edits[0].content == "second\n")
    }

    @Test func anUnclosedBlockIsDropped() {
        let text = """
        ```finch-file A.swift
        struct A {}
        """
        #expect(HarnessFileEditParser.edits(in: text).isEmpty)
    }

    @Test func quotedPathsAndLongerFencesWork() {
        let text = """
        ````finch-file "Sources/My File.swift"
        struct C {}
        ````
        """
        let edits = HarnessFileEditParser.edits(in: text)
        #expect(edits.count == 1)
        #expect(edits[0].path == "Sources/My File.swift")
        #expect(edits[0].content == "struct C {}\n")
    }

    @Test func proseFencesAreNotEdits() {
        let text = """
        ```swift
        struct D {}
        ```
        """
        #expect(HarnessFileEditParser.edits(in: text).isEmpty)
    }

    @Test func runBlocksAreParsed() {
        let text = """
        ```finch-file package.json
        {}
        ```
        ```finch-run
        npm install
        ```
        ```finch-run setup
        npm install next@15 react@19
        ```
        """
        #expect(HarnessFileEditParser.edits(in: text).count == 1)
        let commands = HarnessShellCommandParser.commands(in: text)
        #expect(commands.map(\.command)
            == ["npm install", "npm install next@15 react@19"])
    }

    @Test func anUnclosedRunBlockIsDropped() {
        let text = """
        ```finch-run
        npm install
        """
        #expect(HarnessShellCommandParser.commands(in: text).isEmpty)
    }

    @Test func proseFencesAreNotRunCommands() {
        let text = """
        ```sh
        npm install
        ```
        """
        #expect(HarnessShellCommandParser.commands(in: text).isEmpty)
    }
}
