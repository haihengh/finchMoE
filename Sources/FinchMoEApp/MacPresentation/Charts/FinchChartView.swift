import Charts
import FinchMoEAppCore
import SwiftUI

/// Renders a model-authored `finch-chart` block with Swift Charts.
///
/// The chart is deliberately native: the app package needs no JavaScript,
/// Vega-Lite, Python, or downloaded plotting runtime. A malformed spec falls
/// back to the raw JSON so the answer is never lost.
public struct FinchChartView: View {
    let rawSpec: String
    @Environment(\.finchAccentColor) private var accentColor

    public init(rawSpec: String) {
        self.rawSpec = rawSpec
    }

    public var body: some View {
        if let spec = FinchChartSpec.parse(rawSpec) {
            chart(spec)
        } else {
            unavailable
        }
    }

    private func chart(_ spec: FinchChartSpec) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            if let title = spec.title?
                .trimmingCharacters(in: .whitespacesAndNewlines),
               !title.isEmpty {
                Text(title)
                    .font(.headline)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Chart {
                switch spec.type {
                case .bar:
                    barMarks(spec)
                case .line:
                    lineMarks(spec)
                case .area:
                    areaMarks(spec)
                case .point:
                    pointMarks(spec)
                case .pie:
                    pieMarks(spec)
                }
            }
            .chartXAxis(spec.type == .pie ? .hidden : .automatic)
            .chartYAxis {
                if spec.type != .pie {
                    AxisMarks(position: .leading) { _ in
                        AxisGridLine()
                        AxisTick()
                        AxisValueLabel()
                    }
                }
            }
            .chartXAxisLabel(spec.type == .pie
                             ? "" : (spec.xLabel ?? "Category"))
            .chartYAxisLabel(spec.type == .pie
                             ? "" : (spec.yLabel ?? "Value"))
            .frame(height: 230)

            legend(spec)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background {
            RoundedRectangle(cornerRadius: 10)
                .fill(FinchPlatformColors.textBackground)
                .overlay {
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(.separator.opacity(0.5), lineWidth: 0.5)
                }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(spec.title ?? "Chart")
    }

    @ChartContentBuilder
    private func barMarks(_ spec: FinchChartSpec) -> some ChartContent {
        ForEach(Array(spec.series.enumerated()), id: \.offset) { seriesIndex, series in
            ForEach(Array(series.points.enumerated()), id: \.offset) { _, point in
                if spec.series.count > 1 {
                    BarMark(
                        x: .value(spec.xLabel ?? "Category", point.x.label),
                        y: .value(spec.yLabel ?? "Value", point.y))
                        .foregroundStyle(color(at: seriesIndex))
                        .position(by: .value(
                            "Series",
                            seriesName(series, index: seriesIndex)))
                } else {
                    BarMark(
                        x: .value(spec.xLabel ?? "Category", point.x.label),
                        y: .value(spec.yLabel ?? "Value", point.y))
                        .foregroundStyle(color(at: seriesIndex))
                }
            }
        }
    }

    @ChartContentBuilder
    private func lineMarks(_ spec: FinchChartSpec) -> some ChartContent {
        ForEach(Array(spec.series.enumerated()), id: \.offset) { seriesIndex, series in
            ForEach(Array(series.points.enumerated()), id: \.offset) { _, point in
                LineMark(
                    x: .value(spec.xLabel ?? "Category", point.x.label),
                    y: .value(spec.yLabel ?? "Value", point.y),
                    series: .value("Series", seriesIndex))
                    .foregroundStyle(color(at: seriesIndex))
                    .interpolationMethod(.monotone)
                PointMark(
                    x: .value(spec.xLabel ?? "Category", point.x.label),
                    y: .value(spec.yLabel ?? "Value", point.y))
                    .foregroundStyle(color(at: seriesIndex))
            }
        }
    }

    @ChartContentBuilder
    private func areaMarks(_ spec: FinchChartSpec) -> some ChartContent {
        ForEach(Array(spec.series.enumerated()), id: \.offset) { seriesIndex, series in
            ForEach(Array(series.points.enumerated()), id: \.offset) { _, point in
                AreaMark(
                    x: .value(spec.xLabel ?? "Category", point.x.label),
                    y: .value(spec.yLabel ?? "Value", point.y),
                    series: .value("Series", seriesIndex))
                    .foregroundStyle(color(at: seriesIndex).opacity(0.22))
                LineMark(
                    x: .value(spec.xLabel ?? "Category", point.x.label),
                    y: .value(spec.yLabel ?? "Value", point.y),
                    series: .value("Series", seriesIndex))
                    .foregroundStyle(color(at: seriesIndex))
                    .interpolationMethod(.monotone)
            }
        }
    }

    @ChartContentBuilder
    private func pointMarks(_ spec: FinchChartSpec) -> some ChartContent {
        ForEach(Array(spec.series.enumerated()), id: \.offset) { seriesIndex, series in
            ForEach(Array(series.points.enumerated()), id: \.offset) { _, point in
                PointMark(
                    x: .value(spec.xLabel ?? "Category", point.x.label),
                    y: .value(spec.yLabel ?? "Value", point.y))
                    .foregroundStyle(color(at: seriesIndex))
                    .symbolSize(46)
            }
        }
    }

    @ChartContentBuilder
    private func pieMarks(_ spec: FinchChartSpec) -> some ChartContent {
        let points = spec.series.first?.points ?? []
        ForEach(Array(points.enumerated()), id: \.offset) { index, point in
            SectorMark(
                angle: .value("Value", point.y),
                innerRadius: .ratio(0.45),
                angularInset: 1.5)
                .foregroundStyle(color(at: index))
        }
    }

    @ViewBuilder
    private func legend(_ spec: FinchChartSpec) -> some View {
        let names = spec.type == .pie
            ? (spec.series.first?.points ?? []).map(\.x.label)
            : spec.series.enumerated().map {
                seriesName($0.element, index: $0.offset)
            }
        if names.count > 1 {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 12) {
                    ForEach(Array(names.enumerated()), id: \.offset) { index, name in
                        HStack(spacing: 4) {
                            Circle()
                                .fill(color(at: index))
                                .frame(width: 6, height: 6)
                            Text(name)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                    }
                }
            }
        }
    }

    private func seriesName(_ series: FinchChartSpec.Series,
                            index: Int) -> String {
        let trimmed = series.name?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return trimmed.isEmpty ? "Series \(index + 1)" : trimmed
    }

    private var palette: [Color] {
        [accentColor, .orange, .teal, .purple, .pink, .blue, .green]
    }

    private func color(at index: Int) -> Color {
        palette[index % palette.count]
    }

    private var unavailable: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label("Chart could not be rendered",
                  systemImage: "exclamationmark.triangle.fill")
                .font(.caption.weight(.medium))
                .foregroundStyle(.orange)
            ScrollView(.horizontal) {
                Text(rawSpec)
                    .font(.system(size: 11, design: .monospaced))
                    .textSelection(.enabled)
                    .fixedSize(horizontal: true, vertical: false)
                    .padding(8)
            }
            .background {
                RoundedRectangle(cornerRadius: 8)
                    .fill(FinchPlatformColors.textBackground)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background {
            RoundedRectangle(cornerRadius: 10)
                .fill(FinchPlatformColors.textBackground)
                .overlay {
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(.separator.opacity(0.5), lineWidth: 0.5)
                }
        }
    }
}
