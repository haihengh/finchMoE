import Foundation
import Testing
@testable import FinchMoEAppCore

@Suite struct ChartPromptTests {
    @Test func specDecodesStringAndNumericX() throws {
        let raw = """
        {"type":"bar","title":"Sales by year","xLabel":"Year","yLabel":"Sales","series":[{"name":"Sales","points":[{"x":"2023","y":120},{"x":2024,"y":150}]}]}
        """
        let spec = try #require(FinchChartSpec.parse(raw))
        #expect(spec.type == .bar)
        #expect(spec.title == "Sales by year")
        #expect(spec.xLabel == "Year")
        #expect(spec.yLabel == "Sales")
        #expect(spec.series.count == 1)
        #expect(spec.series[0].points.count == 2)
        #expect(spec.series[0].points[0].x == .text("2023"))
        #expect(spec.series[0].points[1].x == .number(2024))
    }

    @Test func missingTypeDefaultsToBar() throws {
        let raw = """
        {"series":[{"points":[{"x":"A","y":1}]}]}
        """
        let spec = try #require(FinchChartSpec.parse(raw))
        #expect(spec.type == .bar)
    }

    @Test func uppercaseTypesAndFormattedNumbersAreAccepted() throws {
        let raw = """
        {"type":"Line","series":[{"points":[{"x":1,"y":"$1,200"}]}]}
        """
        let spec = try #require(FinchChartSpec.parse(raw))
        #expect(spec.type == .line)
        #expect(spec.series[0].points[0].y == 1_200)
    }

    @Test func invalidOrEmptySpecsAreRejected() {
        #expect(FinchChartSpec.parse("not json") == nil)
        #expect(FinchChartSpec.parse("{\"type\":\"bar\",\"series\":[]}") == nil)
        #expect(FinchChartSpec.parse(
            "{\"type\":\"bar\",\"series\":[{\"points\":[]}]}") == nil)
    }

    /// A stopped or token-limited reply often has every series written and
    /// only the root object's closing brace missing.
    @Test func truncatedChartJSONKeepsTheCompletedPoints() throws {
        let raw = """
        {"type":"line","title":"Birth Rate","xLabel":"Year","series":[
        {"name":"United States","points":[{"x":1940,"y":18.0},{"x":1950,"y":25.0}]},
        {"name":"Germany","points":[{"x":1940,"y":18.0},{"x":1950,"y":16.0}]},
        {"name":"Japan","points":[{"x":1940,"y":34.0},{"x":1950,"y":25.0}]}
        ]
        """
        let spec = try #require(FinchChartSpec.parse(raw))
        #expect(spec.type == .line)
        #expect(spec.series.count == 3)
        #expect(spec.series[1].points[1].y == 16)
    }

    @Test func truncationInsideAPointDropsOnlyThatPoint() throws {
        let raw = #"{"type":"bar","series":[{"points":[{"x":"A","y":1},{"x":"B","y":2},{"x":"C","y":3"#
        let spec = try #require(FinchChartSpec.parse(raw))
        #expect(spec.series.count == 1)
        #expect(spec.series[0].points.count == 2)
    }

    @Test func balancedJSONWithTrailingProseIsNotTreatedAsATruncatedChart() {
        let raw = """
        {"type":"bar","series":[{"points":[{"x":"A","y":1}]}]}
        This trailing sentence was inside the fence.
        """
        #expect(FinchChartSpec.parse(raw) == nil)
    }

    @Test func chartIntentRecognizesGraphRequestsButNotParagraphs() {
        #expect(ChartPrompt.isChartRequest(
            "Generate a graph to show sales figures year over year."))
        #expect(ChartPrompt.isChartRequest("Plot the monthly totals."))
        #expect(ChartPrompt.isChartRequest("Visualize this table."))
        #expect(!ChartPrompt.isChartRequest(
            "Write a paragraph about the sales figures."))
        #expect(!ChartPrompt.isChartRequest("Summarize the report."))
    }

    @Test func augmentationIncludesTheFenceLanguageAndThePrompt() {
        let augmented = ChartPrompt.augment(
            "User request: show sales by year.",
            userText: "show sales by year as a graph")
        #expect(augmented.contains("finch-chart"))
        #expect(augmented.contains("User request: show sales by year."))
        #expect(ChartPrompt.augment("plain prompt",
                                   userText: "summarize this")
                == "plain prompt")
    }

    @MainActor
    @Test func chatRequestsOnlyGetTheChartInstructionWhenAsked() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ChartPromptTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let model = AppModel(modelDirectory: directory,
                             client: MockInferenceClient())
        model.promptText = "Generate a graph of sales by year."
        let chartRequest = try model.makeRequest()
        #expect(chartRequest.prompt.contains("finch-chart"))
        #expect(chartRequest.prompt.contains("Generate a graph of sales by year."))

        model.promptText = "Summarize the report."
        let plainRequest = try model.makeRequest()
        #expect(!plainRequest.prompt.contains("finch-chart"))
    }
}
