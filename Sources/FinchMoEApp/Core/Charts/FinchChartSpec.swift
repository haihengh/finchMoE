import Foundation

/// A compact, model-friendly chart description. The model emits this as JSON
/// inside a fenced `finch-chart` block; the app renders it natively with
/// Swift Charts, so no browser or plotting runtime is needed at run time.
public struct FinchChartSpec: Equatable, Sendable, Codable {
    public enum Kind: String, Codable, Sendable, CaseIterable {
        case bar
        case line
        case area
        case point
        case pie
    }

    public struct Series: Equatable, Sendable, Codable {
        public var name: String?
        public var points: [Point]

        public init(name: String? = nil, points: [Point]) {
            self.name = name
            self.points = points
        }
    }

    public struct Point: Equatable, Sendable, Codable {
        public var x: XValue
        public var y: Double

        public init(x: XValue, y: Double) {
            self.x = x
            self.y = y
        }

        private enum CodingKeys: String, CodingKey {
            case x, y
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            x = try container.decode(XValue.self, forKey: .x)
            if let numeric = try? container.decode(Double.self, forKey: .y) {
                y = numeric
            } else if let text = try? container.decode(String.self, forKey: .y) {
                // A model occasionally writes "$1,200" even when asked for a
                // number; keep the chart rather than losing the whole answer.
                let cleaned = text
                    .replacingOccurrences(of: ",", with: "")
                    .replacingOccurrences(of: "$", with: "")
                    .trimmingCharacters(in: .whitespaces)
                guard let numeric = Double(cleaned) else {
                    throw DecodingError.dataCorruptedError(
                        forKey: .y, in: container,
                        debugDescription: "Chart y values must be numeric.")
                }
                y = numeric
            } else {
                throw DecodingError.dataCorruptedError(
                    forKey: .y, in: container,
                    debugDescription: "Chart y values must be numeric.")
            }
        }
    }

    /// x values are usually years, categories, or labels. Accept either a JSON
    /// string or number so a model that writes `2024` instead of `"2024"`
    /// still produces a chart.
    public enum XValue: Equatable, Sendable, Codable {
        case text(String)
        case number(Double)

        public var label: String {
            switch self {
            case .text(let value):
                return value
            case .number(let value):
                if value.rounded() == value {
                    return String(format: "%.0f", value)
                }
                return String(format: "%.2f", value)
            }
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            if let text = try? container.decode(String.self) {
                self = .text(text)
            } else if let number = try? container.decode(Double.self) {
                self = .number(number)
            } else {
                throw DecodingError.dataCorruptedError(
                    in: container,
                    debugDescription: "Chart x values must be strings or numbers.")
            }
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.singleValueContainer()
            switch self {
            case .text(let value):
                try container.encode(value)
            case .number(let value):
                try container.encode(value)
            }
        }
    }

    public var type: Kind
    public var title: String?
    public var xLabel: String?
    public var yLabel: String?
    public var series: [Series]

    public init(type: Kind = .bar,
                title: String? = nil,
                xLabel: String? = nil,
                yLabel: String? = nil,
                series: [Series]) {
        self.type = type
        self.title = title
        self.xLabel = xLabel
        self.yLabel = yLabel
        self.series = series
    }

    private enum CodingKeys: String, CodingKey {
        case type, title, xLabel, yLabel, series
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let rawType = (try? container.decode(String.self, forKey: .type))?
            .lowercased()
        type = rawType.flatMap(Kind.init(rawValue:)) ?? .bar
        title = try? container.decode(String.self, forKey: .title)
        xLabel = try? container.decode(String.self, forKey: .xLabel)
        yLabel = try? container.decode(String.self, forKey: .yLabel)
        series = (try? container.decode([Series].self, forKey: .series)) ?? []
    }

    public var isRenderable: Bool {
        series.contains { series in
            series.points.contains { $0.y.isFinite }
        }
    }

    /// Strict enough to avoid treating ordinary JSON in an answer as a chart,
    /// tolerant enough to accept the formats a model naturally writes, and
    /// able to keep the completed part of a reply that was stopped or ran out
    /// of tokens midway through its JSON.
    public static func parse(_ raw: String) -> FinchChartSpec? {
        if let spec = decode(raw), spec.isRenderable {
            return spec
        }
        for candidate in repairedCandidates(raw) {
            if let spec = decode(candidate), spec.isRenderable {
                return spec
            }
        }
        return nil
    }

    private static func decode(_ raw: String) -> FinchChartSpec? {
        let data = Data(raw.utf8)
        return try? JSONDecoder().decode(FinchChartSpec.self, from: data)
    }

    /// A model that runs out of tokens (or is stopped) can leave a reply with
    /// every chart value written but the final brace missing. Closing only the
    /// containers that are open at an already-complete value recovers the
    /// chart without inventing a half-written number or label.
    ///
    /// A structurally balanced but otherwise invalid body is left alone: that
    /// is more likely ordinary text inside a fence than a truncated chart.
    private static func repairedCandidates(_ raw: String) -> [String] {
        let characters = Array(raw)
        var open: [Character] = []
        var inString = false
        var escaped = false
        var checkpoints: [(index: Int, open: [Character])] = []

        for (index, character) in characters.enumerated() {
            if inString {
                if escaped {
                    escaped = false
                } else if character == "\\" {
                    escaped = true
                } else if character == "\"" {
                    inString = false
                }
                continue
            }
            switch character {
            case "\"":
                inString = true
            case "{":
                open.append("}")
            case "[":
                open.append("]")
            case "}", "]":
                guard open.popLast() == character else { return [] }
                checkpoints.append((index, open))
            default:
                break
            }
        }

        // A complete chart object that fails to decode is not something to
        // repair; only a body that actually stopped inside a value is.
        guard inString || !open.isEmpty else { return [] }

        // The newest checkpoint is almost always the right one; a few earlier
        // ones cover a malformed fragment just before the stop.
        return checkpoints.suffix(24).reversed().map { checkpoint in
            String(characters[...checkpoint.index])
                + String(checkpoint.open.reversed())
        }
    }
}
