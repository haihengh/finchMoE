import FinchMoEAppCore
import SwiftUI

/// Settings section for per-mode tool availability. Phase 1 persists the
/// choices and explains that execution arrives with the agent follow-up; the
/// registry is the single list the future agent loop will filter.
public struct ToolPreferencesSection: View {
    @Bindable var model: ToolPreferencesModel
    @State private var mode: ToolMode

    public init(model: ToolPreferencesModel) {
        self._model = Bindable(model)
        #if canImport(AppKit)
        _mode = State(initialValue: .code)
        #else
        _mode = State(initialValue: .chat)
        #endif
    }

    public var body: some View {
        Section {
            HStack(spacing: 6) {
                Image(systemName: "wrench.and.screwdriver")
                    .foregroundStyle(.secondary)
                Text("Chart rendering and reviewed file proposals are active. Charts render from finch-chart blocks; Code file proposals are written only when you press Apply. Other tool execution arrives in a later build; your choices are saved for that update.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding(.vertical, 2)

            #if canImport(AppKit)
            Picker("Mode", selection: $mode) {
                ForEach(ToolMode.allCases) { mode in
                    Text(mode.title).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            #endif

            if model.descriptors(for: mode).isEmpty {
                Text("No tools are registered for this mode yet.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(model.descriptors(for: mode)) { descriptor in
                    toolRow(descriptor)
                }
            }
        } header: {
            HStack {
                Text("Tools")
                Spacer()
                SettingInfoButton(title: "Tools", detail: """
                Tools are capabilities the model may request, such as reading \
                a file or searching the web. They are grouped by the mode that \
                can use them. Chart rendering is active now through structured \
                finch-chart blocks, and Code file proposals are applied only \
                after you review them. Other execution is wired in a later \
                build; these switches persist your selection so the tool set \
                is ready when it lands.
                """)
            }
        }
    }

    private func toolRow(_ descriptor: ToolDescriptor) -> some View {
        Toggle(isOn: Binding(
            get: { model.isEnabled(descriptor.id, mode: mode) },
            set: { model.setEnabled(descriptor.id, mode: mode, $0) })) {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: descriptor.systemImage)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(.secondary)
                    .frame(width: 18)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(descriptor.displayName)
                            .font(.callout.weight(.medium))
                        if !descriptor.availability.isAvailable {
                            Text(descriptor.availability.label)
                                .font(.caption2.weight(.semibold))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .foregroundStyle(.secondary)
                                .background(.quaternary, in: Capsule())
                        }
                    }
                    Text(descriptor.summary)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Text(riskLabel(descriptor))
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                }
            }
        }
        .toggleStyle(.switch)
        .disabled(descriptor.modes.contains(mode) == false)
    }

    private func riskLabel(_ descriptor: ToolDescriptor) -> String {
        var parts = descriptor.risks.labels
        if parts.isEmpty { parts = ["Read-only"] }
        parts.append("Approval: \(model.approval(for: descriptor).title)")
        return parts.joined(separator: " · ")
    }
}
