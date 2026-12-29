import Foundation

/// Detects chart requests and supplies the compact instruction that makes the
/// model emit a renderable `finch-chart` block. The instruction is only added
/// for chart-shaped prompts, so ordinary answers do not pay its token cost.
public enum ChartPrompt {
    public static let fenceLanguage = "finch-chart"

    private static let intentWords: Set<String> = [
        "chart", "charts", "graph", "graphs", "plot", "plots", "plotting",
        "visualize", "visualise", "visualization", "visualisation",
        "dashboard",
    ]

    public static func isChartRequest(_ text: String) -> Bool {
        let words = text.lowercased().split {
            !$0.isLetter && !$0.isNumber
        }
        return words.contains { intentWords.contains(String($0)) }
    }

    /// Deliberately small: the default context is 4K, and the model needs room
    /// for its answer. The example uses the year-over-year shape so a model
    /// asked for sales figures has an immediate template.
    public static let instruction = """
    The user asked for a chart or graph. Include a fenced code block tagged \
    finch-chart (use that tag, not json) in your reply. Put only compact JSON \
    in that block, on one line with no indentation or pretty-printing, in this \
    shape:
    {"type":"bar","title":"Sales by year","xLabel":"Year","yLabel":"Sales","series":[{"name":"Sales","points":[{"x":"2023","y":120},{"x":"2024","y":150}]}]}
    "type" is bar, line, area, point, or pie; use the type the user asked for. \
    "x" is a category or a number; "y" is a number. Include every value the \
    user supplied. If they supplied no numbers, use clearly labeled \
    illustrative data and say it is illustrative. If the range is long, sample \
    every 5 or 10 years and prefer at most 4 series so the JSON stays compact. \
    Close the fenced block after the JSON. The app renders the block as a graph.
    """

    public static func augment(_ prompt: String,
                               userText: String? = nil) -> String {
        guard isChartRequest(userText ?? prompt) else { return prompt }
        return instruction + "\n\n" + prompt
    }
}
