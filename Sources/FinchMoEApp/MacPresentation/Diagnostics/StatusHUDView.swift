import FinchMoEAppCore
import SwiftUI

public struct StatusHUDView<Trailing: View>: View {
    let model: AppModel
    @Binding var showsSidebar: Bool
    /// False once the session list sits at the window's left edge under the
    /// traffic lights, so the strip does not leave room for them twice.
    var clearsTrafficLights: Bool
    /// A host control pinned after the strip, inside its padded row. The iPad
    /// shell puts its inspector toggle here. Kept in the HStack rather than
    /// overlaid on the view: an overlay outside the row's padded content does
    /// not receive taps once the strip gives up that trailing space.
    let trailing: Trailing
    @Environment(\.finchAccentColor) private var accentColor

    /// The Mac HUD has no trailing control.
    public init(
        model: AppModel,
        showsSidebar: Binding<Bool>,
        clearsTrafficLights: Bool = true
    ) where Trailing == EmptyView {
        self.init(model: model,
                  showsSidebar: showsSidebar,
                  clearsTrafficLights: clearsTrafficLights) { EmptyView() }
    }

    public init(
        model: AppModel,
        showsSidebar: Binding<Bool>,
        clearsTrafficLights: Bool = true,
        @ViewBuilder trailing: () -> Trailing
    ) {
        self.model = model
        self._showsSidebar = showsSidebar
        self.clearsTrafficLights = clearsTrafficLights
        self.trailing = trailing()
    }

    public var body: some View {
        HStack(spacing: 10) {
            sidebarToggle
            strip
            trailing
        }
        .padding(.top, 10)
        .padding(.leading, clearsTrafficLights ? 84 : 12)
        .padding(.trailing, 20)
    }

    private var sidebarToggle: some View {
        Button {
            showsSidebar.toggle()
        } label: {
            Image(systemName: "sidebar.left")
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(showsSidebar ? accentColor : .secondary)
                .frame(width: 28, height: 28)
                .contentShape(Circle())
                .background(.regularMaterial, in: Circle())
                .overlay {
                    Circle().stroke(.separator.opacity(0.5), lineWidth: 0.5)
                }
        }
        .buttonStyle(.plain)
        .help(showsSidebar ? "Hide chats" : "Show chats")
        .accessibilityLabel(showsSidebar ? "Hide chat list" : "Show chat list")
    }

    private var strip: some View {
        HStack(spacing: 12) {
            ModelStatusBadge(model: model)
            Divider().frame(height: 16)
            GenerationPhaseLabel(model: model)
            Spacer(minLength: 12)
            if showsMetrics {
                HUDMetricView(value: prefillRateText, label: "prefill tok/s", animated: !model.isRunning)
                HUDMetricView(value: rateText, label: "decode tok/s", animated: !model.isRunning)
                HUDMetricView(value: tokensText, label: "tokens", animated: !model.isRunning)
                HUDMetricView(value: memoryText, label: "memory", animated: !model.isRunning)
            }
        }
        .frame(height: 30)
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background {
            Capsule()
                .fill(FinchPlatformColors.controlBackground)
                .overlay {
                    Capsule().stroke(.separator.opacity(0.5), lineWidth: 0.5)
                }
        }
        #if canImport(AppKit)
        // `WindowDragGesture` is macOS-only; the iOS shell does not use this
        // view, and there is no window frame to drag there.
        .gesture(WindowDragGesture())
        #endif
    }

    private var prefillRateText: String {
        if model.phase == .processingImage { return "\u{2014}" }
        if model.isRunning {
            return model.livePrefillTokensPerSecond > 0
                ? MetricFormat.rate(model.livePrefillTokensPerSecond)
                : "\u{2014}"
        }
        if let d = model.diagnostics, let rate = d.prefillTokensPerSecond {
            return MetricFormat.rate(rate)
        }
        return "\u{2014}"
    }

    private var rateText: String {
        if model.phase == .decode { return MetricFormat.rate(model.liveTokensPerSecond) }
        if let d = model.diagnostics { return MetricFormat.rate(d.tokensPerSecond) }
        return "\u{2014}"
    }

    private var tokensText: String {
        if model.isRunning { return "\(model.liveTokenCount)" }
        if let d = model.diagnostics { return "\(d.generatedTokens)" }
        return "\u{2014}"
    }

    private var memoryText: String {
        MetricFormat.memory(model.currentProcessMemoryBytes)
    }

    private var showsMetrics: Bool {
        model.loadState.isReady || model.isRunning || model.diagnostics != nil
    }
}
