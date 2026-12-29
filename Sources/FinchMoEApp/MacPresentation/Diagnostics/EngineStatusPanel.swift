import FinchMoEAppCore
import SwiftUI

/// The lower-left engine readout shared by Chat and Code. It mirrors the
/// website's Live/Usage section: phase, throughput, tokens, KV occupancy, and
/// memory, with the model identity kept visible above the numbers.
public struct EngineStatusSnapshot: Equatable, Sendable {
    public var phase: String
    public var prefillTokensPerSecond: Double
    public var decodeTokensPerSecond: Double
    public var tokenCount: Int
    public var kvUsed: Int
    public var kvCapacity: Int
    public var memoryBytes: UInt64?
    public var isRunning: Bool
    /// Fraction of this turn's prompt served from the retained KV prefix.
    public var cacheHitRate: Double?
    /// Prompt tokens prefilled from scratch this turn.
    public var newCacheTokens: Int?

    public init(phase: String,
                prefillTokensPerSecond: Double,
                decodeTokensPerSecond: Double,
                tokenCount: Int,
                kvUsed: Int,
                kvCapacity: Int,
                memoryBytes: UInt64?,
                isRunning: Bool,
                cacheHitRate: Double? = nil,
                newCacheTokens: Int? = nil) {
        self.phase = phase
        self.prefillTokensPerSecond = prefillTokensPerSecond
        self.decodeTokensPerSecond = decodeTokensPerSecond
        self.tokenCount = tokenCount
        self.kvUsed = kvUsed
        self.kvCapacity = kvCapacity
        self.memoryBytes = memoryBytes
        self.isRunning = isRunning
        self.cacheHitRate = cacheHitRate
        self.newCacheTokens = newCacheTokens
    }
}

public struct EngineStatusPanel: View {
    let model: AppModel
    let snapshot: EngineStatusSnapshot
    @Environment(\.finchAccentColor) private var accentColor

    public init(model: AppModel, snapshot: EngineStatusSnapshot) {
        self.model = model
        self.snapshot = snapshot
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 8) {
                Text("Engine")
                    .font(.caption2.weight(.semibold))
                    .textCase(.uppercase)
                    .foregroundStyle(.secondary)
                Spacer(minLength: 4)
                Text(snapshot.phase)
                    .font(.caption2.monospaced().weight(.semibold))
                    .foregroundStyle(phaseColor)
            }

            ModelStatusBadge(model: model)

            HStack(spacing: 12) {
                metric("prefill", rate(snapshot.prefillTokensPerSecond))
                metric("decode", rate(snapshot.decodeTokensPerSecond))
            }

            HStack(spacing: 12) {
                metric("cache hit", cacheHitText)
                metric("new cache", newCacheText)
            }
            .help("Cache hit: prompt tokens served from the retained KV prefix. "
                  + "New cache: prompt tokens prefilled from scratch this turn.")

            HStack(spacing: 8) {
                Text("tokens")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                Text(snapshot.tokenCount.formatted())
                    .font(.caption2.monospacedDigit())
                Spacer()
                if let memory = snapshot.memoryBytes {
                    Text("memory")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Text(MetricFormat.memory(memory))
                        .font(.caption2.monospacedDigit())
                }
            }

            HStack(spacing: 4) {
                Text("KV")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(kvText)
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(kvUsage > 0.85 ? .red : .secondary)
            }

            GeometryReader { proxy in
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(FinchPlatformColors.controlBackground)
                    Capsule()
                        .fill(kvUsage > 0.85 ? Color.red
                              : kvUsage > 0.6 ? Color.orange
                              : accentColor)
                        .frame(width: max(0, proxy.size.width * kvUsage))
                }
            }
            .frame(height: 4)

            Text(detailText)
                .font(.caption2)
                .foregroundStyle(.tertiary)
                .lineLimit(1)
                .truncationMode(.tail)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(FinchPlatformColors.underPageBackground)
    }

    private func metric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(value)
                .font(.caption.monospacedDigit().weight(.medium))
                .contentTransition(.numericText())
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
    }

    private func rate(_ value: Double) -> String {
        value > 0 ? MetricFormat.rate(value) : "\u{2014}"
    }

    private var cacheHitText: String {
        guard let rate = snapshot.cacheHitRate else { return "\u{2014}" }
        let percent = Int((min(max(rate, 0), 1) * 100).rounded())
        return "\(percent)%"
    }

    private var newCacheText: String {
        guard let tokens = snapshot.newCacheTokens else { return "\u{2014}" }
        return tokens.formatted()
    }

    private var kvUsage: Double {
        guard snapshot.kvCapacity > 0 else { return 0 }
        return min(max(Double(snapshot.kvUsed) / Double(snapshot.kvCapacity), 0), 1)
    }

    private var kvText: String {
        guard snapshot.kvCapacity > 0 else { return "\u{2014}" }
        let percent = Int((kvUsage * 100).rounded())
        return "\(snapshot.kvUsed.formatted()) / \(snapshot.kvCapacity.formatted()) \u{00B7} \(percent)%"
    }

    private var phaseColor: Color {
        switch snapshot.phase {
        case "prefilling", "encoding image": return .orange
        case "decoding": return accentColor
        default: return snapshot.isRunning ? accentColor : .secondary
        }
    }

    private var detailText: String {
        if snapshot.isRunning {
            return snapshot.phase == "prefilling"
                ? "Filling the KV cache for the prompt."
                : "Generating tokens from the retained KV prefix."
        }
        return "Model status: \(model.presentation.label)"
    }
}
