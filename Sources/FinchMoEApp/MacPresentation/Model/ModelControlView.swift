#if canImport(AppKit)
import AppKit
import FinchMoEAppCore
import SwiftUI

/// The upper-right model control: a status chip plus the one action the
/// current selection needs (download, load, reload, or cancel).
public struct ModelControlView: View {
    let model: AppModel
    @State private var showsPicker = false
    @Environment(\.finchAccentColor) private var accentColor

    public init(model: AppModel) {
        self.model = model
    }

    public var body: some View {
        HStack(spacing: 8) {
            chip
            action
        }
    }

    private var chip: some View {
        Button {
            showsPicker = true
        } label: {
            HStack(spacing: 7) {
                Circle()
                    .fill(statusColor)
                    .frame(width: 7, height: 7)
                VStack(alignment: .leading, spacing: 0) {
                    Text(model.installDescriptor.shortName)
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(.primary)
                        .lineLimit(1)
                    Text(statusText)
                        .font(.system(size: 9.5, weight: .medium))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Image(systemName: "chevron.down")
                    .font(.system(size: 8, weight: .bold))
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .background {
                Capsule()
                    .fill(FinchPlatformColors.controlBackground)
                    .overlay {
                        Capsule()
                            .stroke(.separator.opacity(0.5), lineWidth: 0.5)
                    }
            }
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .disabled(model.isAnyRunActive)
        .help("\(model.installDescriptor.displayName)\n\(model.modelPathText)\nClick to choose a model.")
        .popover(isPresented: $showsPicker, arrowEdge: .bottom) {
            ModelPickerPanel(model: model)
        }
    }

    @ViewBuilder
    private var action: some View {
        if model.isInstallingModel {
            progressCapsule(
                fraction: model.installProgressFraction,
                label: model.installPhaseLabel,
                canCancel: model.canCancelInstall,
                cancel: model.cancelInstall)
        } else if case .loading = model.loadState {
            progressCapsule(
                fraction: nil,
                label: model.presentation.label,
                canCancel: model.canCancelLoad,
                cancel: model.cancelLoad)
        } else if case .cancelling = model.loadState {
            progressCapsule(fraction: nil, label: "Cancelling load",
                            canCancel: false, cancel: {})
        } else if case .unloading = model.loadState {
            progressCapsule(fraction: nil, label: "Unloading model",
                            canCancel: false, cancel: {})
        } else if model.isAnyRunActive {
            EmptyView()
        } else if model.requiresModelInstallation {
            if !model.installDescriptor.supportsRemoteInstall {
                actionCapsule("Choose Folder", icon: "folder.fill",
                              enabled: model.canSelectModel) {
                    _ = ModelSelectionPanels.chooseLocalFolder(model: model)
                }
            } else if model.canInstallModel {
                actionCapsule(
                    model.hasPartialModelDownload
                        ? "Resume Download" : "Download Model",
                    icon: "arrow.down.circle.fill",
                    enabled: model.canSelectModel
                ) {
                    model.installModel()
                }
            } else {
                blockedCapsule
            }
        } else if model.isModelAvailable {
            if model.canReloadModel {
                actionCapsule("Reload Model", icon: "arrow.clockwise",
                              enabled: true) {
                    model.reloadModel()
                }
            }
        } else if model.isModelInstalled {
            actionCapsule(
                model.loadState.isFailed ? "Retry Load" : "Load Model",
                icon: "bolt.fill",
                enabled: model.canLoadModel
            ) {
                model.loadModel()
            }
        }
    }

    private func actionCapsule(
        _ title: String,
        icon: String,
        enabled: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(accentColor)
                Text(title)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.primary)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background {
                Capsule()
                    .fill(accentColor.opacity(0.16))
                    .overlay {
                        Capsule()
                            .stroke(accentColor.opacity(0.45), lineWidth: 0.8)
                    }
            }
            .opacity(enabled ? 1 : 0.5)
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
    }

    private var blockedCapsule: some View {
        actionCapsule("Download Model", icon: "arrow.down.circle.fill",
                      enabled: false, action: {})
            .help(blockedReason)
    }

    private func progressCapsule(
        fraction: Double?,
        label: String,
        canCancel: Bool,
        cancel: @escaping () -> Void
    ) -> some View {
        HStack(spacing: 7) {
            ProgressView()
                .controlSize(.small)
            Text(fraction.map { "\(Int(($0 * 100).rounded()))%" }
                 ?? "Preparing…")
                .font(.system(size: 11, weight: .semibold).monospacedDigit())
                .foregroundStyle(.secondary)
            if canCancel {
                Button(action: cancel) {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .help("Cancel")
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background {
            Capsule()
                .fill(FinchPlatformColors.controlBackground)
                .overlay {
                    Capsule().stroke(.separator.opacity(0.5), lineWidth: 0.5)
                }
        }
        .help(label)
    }

    private var statusText: String {
        if model.isInstallingModel {
            if let fraction = model.installProgressFraction {
                return "Downloading \(Int((fraction * 100).rounded()))%"
            }
            return model.installPhaseLabel
        }
        if model.isAnyRunActive { return model.presentation.label }
        if case .loading = model.loadState { return model.presentation.label }
        if case .cancelling = model.loadState { return "Cancelling load" }
        if case .unloading = model.loadState { return "Unloading" }
        if model.requiresModelInstallation {
            if model.hasPartialModelDownload { return "Download paused" }
            if !model.installDescriptor.supportsRemoteInstall {
                return "Local folder needed"
            }
            if case .checking = model.installReadiness { return "Checking space" }
            if case .insufficientSpace = model.installReadiness {
                return "Not enough space"
            }
            return "Not installed"
        }
        if model.isModelAvailable {
            return model.hasStaleLoadedRuntime ? "Reload required" : "Loaded"
        }
        if model.loadState.isFailed { return "Load failed" }
        return "Installed · not loaded"
    }

    private var statusColor: Color {
        if model.modelSelectionError != nil { return .red }
        switch model.presentation.severity {
        case .neutral:
            return model.requiresModelInstallation ? .orange : .gray
        case .active, .warning:
            return .orange
        case .success:
            return .green
        case .error:
            return .red
        }
    }

    private var blockedReason: String {
        switch model.installReadiness {
        case .checking:
            return "Checking available space…"
        case .insufficientSpace(let requirement):
            return "\(MetricFormat.storage(requirement.shortfallBytes)) more space is required."
        case .failed(let message):
            return message
        case .ready(let requirement):
            return "This model needs about \(MetricFormat.storage(requirement.requiredBytes)) free."
        }
    }
}

public struct ModelPickerPanel: View {
    let model: AppModel
    @Environment(\.dismiss) private var dismiss
    @Environment(\.finchAccentColor) private var accentColor
    @State private var installedChoices: Set<String> = []
    @State private var query = ""

    public init(model: AppModel) {
        self.model = model
    }

    public var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    actionSection
                    downloadLocationSection
                    Divider()
                    searchField
                    if modelGroups.isEmpty {
                        Text("No models match \u{201C}\(query)\u{201D}.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(modelGroups, id: \.title) { group in
                            modelGroup(group)
                        }
                    }
                    Divider()
                    localFolderSection
                    if let error = model.modelSelectionError {
                        Text(error)
                            .font(.caption)
                            .foregroundStyle(.orange)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .padding(16)
            }
            .frame(maxHeight: 470)
        }
        .frame(width: 440)
        .task { refreshInstalledChoices() }
    }

    private var header: some View {
        HStack(alignment: .top, spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                Text("Model")
                    .font(.headline)
                Text(model.installDescriptor.displayName)
                    .font(.callout.weight(.medium))
                Text(model.modelPathText)
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(model.modelPathText)
            }
            Spacer(minLength: 8)
            Text(statusText)
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(Capsule().fill(.quaternary))
        }
        .padding(16)
    }

    @ViewBuilder
    private var actionSection: some View {
        if model.isInstallingModel {
            installProgressCard
        } else if case .loading = model.loadState {
            loadingCard(label: model.presentation.label,
                        canCancel: model.canCancelLoad,
                        cancel: model.cancelLoad)
        } else if case .cancelling = model.loadState {
            loadingCard(label: "Cancelling load", canCancel: false, cancel: {})
        } else if case .unloading = model.loadState {
            loadingCard(label: "Unloading model", canCancel: false, cancel: {})
        } else if model.isAnyRunActive {
            EmptyView()
        } else if model.requiresModelInstallation {
            if !model.installDescriptor.supportsRemoteInstall {
                bigButton("Choose Local Model Folder", icon: "folder.fill") {
                    if ModelSelectionPanels.chooseLocalFolder(model: model) {
                        dismiss()
                    }
                }
                caption("This preset loads a completed local .finch directory; it has no published download.")
            } else if model.canInstallModel {
                bigButton(
                    model.hasPartialModelDownload
                        ? "Resume Download" : "Download Model",
                    icon: "arrow.down.circle.fill"
                ) {
                    model.installModel()
                }
                caption("\(MetricFormat.storage(model.installDescriptor.approximateDownloadBytes)) download · \(MetricFormat.storage(model.installDescriptor.installedBytes)) installed")
            } else {
                bigButton("Download Model", icon: "arrow.down.circle.fill",
                          enabled: false) {}
                caption(blockedReason)
            }
        } else if model.isModelAvailable {
            if model.hasStaleLoadedRuntime {
                bigButton("Reload Model", icon: "arrow.clockwise") {
                    model.reloadModel()
                }
                caption("Load-time settings changed. Reload to apply them.")
            } else {
                HStack {
                    Label("Loaded and ready", systemImage: "checkmark.circle.fill")
                        .font(.callout.weight(.medium))
                        .foregroundStyle(.green)
                    Spacer()
                    if model.canUnloadModel {
                        Button("Unload") { model.unloadModel() }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                    }
                }
            }
        } else if model.isModelInstalled {
            bigButton(
                model.loadState.isFailed
                    ? "Retry Load" : "Load \(model.installDescriptor.shortName)",
                icon: "bolt.fill"
            ) {
                model.loadModel()
            }
            if model.loadState.isFailed, let detail = model.presentation.detail {
                caption(detail)
            } else {
                caption("Installed at \(model.modelPathText)")
            }
        }
    }

    private var installProgressCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(model.installPhaseLabel)
                    .font(.callout.weight(.medium))
                Spacer()
                if let fraction = model.installProgressFraction {
                    Text("\(Int((fraction * 100).rounded()))%")
                        .font(.callout.monospacedDigit().weight(.semibold))
                }
            }
            if let fraction = model.installProgressFraction {
                ProgressView(value: fraction)
                    .tint(accentColor)
            } else {
                ProgressView()
                    .controlSize(.small)
            }
            HStack(spacing: 8) {
                if let total = model.installTotalBytes,
                   let downloaded = model.installDownloadedBytes {
                    Text("\(MetricFormat.storage(downloaded)) of \(MetricFormat.storage(total))")
                }
                Spacer()
                if let eta = model.installETAText {
                    Text(eta)
                }
                if model.canCancelInstall {
                    Button("Cancel") { model.cancelInstall() }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                }
            }
            .font(.caption2)
            .foregroundStyle(.secondary)
        }
        .padding(12)
        .background {
            RoundedRectangle(cornerRadius: 12)
                .fill(FinchPlatformColors.controlBackground)
                .overlay {
                    RoundedRectangle(cornerRadius: 12)
                        .stroke(.separator.opacity(0.5), lineWidth: 0.5)
                }
        }
    }

    private func loadingCard(
        label: String,
        canCancel: Bool,
        cancel: @escaping () -> Void
    ) -> some View {
        HStack(spacing: 8) {
            ProgressView()
                .controlSize(.small)
            Text(label)
                .font(.callout.weight(.medium))
            Spacer()
            if canCancel {
                Button("Cancel", action: cancel)
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }
        }
        .padding(12)
        .background {
            RoundedRectangle(cornerRadius: 12)
                .fill(FinchPlatformColors.controlBackground)
        }
    }

    private var downloadLocationSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Download folder")
                .font(.caption.weight(.semibold))
                .textCase(.uppercase)
                .foregroundStyle(.secondary)
            HStack(spacing: 8) {
                Image(systemName: "externaldrive.fill")
                    .foregroundStyle(accentColor)
                Text(model.modelDownloadRootText
                     ?? (model.isLocalModelSelection
                         ? "Local model folder" : "Default model folder"))
                    .font(.caption)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(model.modelDownloadRootText ?? "")
                Spacer(minLength: 8)
                if model.canChangeModelDownload {
                    Button("Change…") {
                        if ModelSelectionPanels.chooseDownloadFolder(
                            model: model) {
                            dismiss()
                        }
                    }
                    .buttonStyle(.borderless)
                    .font(.caption.weight(.medium))
                }
            }
            if model.customModelDownloadRoot != nil,
               model.canChangeModelDownload {
                Button("Use Default Folder") {
                    model.useDefaultModelDownloadFolder()
                }
                .buttonStyle(.borderless)
                .font(.caption)
            }
            if model.canChangeModelDownload {
                Text("Changing this selects the model at the new location and unloads any loaded copy.")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }
            if model.isLocalModelSelection {
                Text("This model was opened from a local folder. Select a preset below to download into a managed folder.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func modelGroup(_ group: ModelGroup) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(group.title)
                .font(.caption.weight(.semibold))
                .textCase(.uppercase)
                .foregroundStyle(.secondary)
            ForEach(group.choices) { choice in
                modelRow(choice)
            }
        }
    }

    private func sizeText(for choice: AppModelChoice) -> String {
        choice.descriptor.supportsRemoteInstall
            ? MetricFormat.storage(choice.descriptor.approximateDownloadBytes)
            : "Local only"
    }

    private func modelRow(_ choice: AppModelChoice) -> some View {
        let isCurrent = model.selectedModelChoice == choice
        let isInstalled = installedChoices.contains(choice.rawValue)
        return Button {
            model.setModelChoice(choice)
            dismiss()
        } label: {
            HStack(alignment: .center, spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(choice.descriptor.displayName)
                        .font(.callout)
                        .foregroundStyle(isCurrent ? accentColor : Color.primary)
                        .lineLimit(2)
                    HStack(spacing: 7) {
                        if isCurrent {
                            Text(model.isModelAvailable
                                 ? "Loaded"
                                 : isInstalled ? "Installed" : "Selected")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(accentColor)
                            if !isInstalled {
                                Text(sizeText(for: choice))
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                        } else if isInstalled {
                            Text("Installed")
                                .font(.caption2.weight(.medium))
                                .foregroundStyle(.green)
                        } else {
                            Text(sizeText(for: choice))
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                Spacer(minLength: 8)
                if isCurrent {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundStyle(accentColor)
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background {
                if isCurrent {
                    RoundedRectangle(cornerRadius: 8)
                        .fill(accentColor.opacity(0.12))
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!model.canSelectModel)
    }

    private var localFolderSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Button {
                if ModelSelectionPanels.chooseLocalFolder(model: model) {
                    dismiss()
                }
            } label: {
                Label("Choose Local Model Folder…", systemImage: "folder")
            }
            .buttonStyle(.borderless)
            .disabled(!model.canSelectModel)
            Text("Point at an existing .finch install instead of a downloaded preset.")
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
    }

    private var searchField: some View {
        HStack(spacing: 6) {
            Image(systemName: "magnifyingglass")
                .font(.caption)
                .foregroundStyle(.secondary)
            TextField("Search models", text: $query)
                .textFieldStyle(.plain)
                .font(.callout)
            if !query.isEmpty {
                Button {
                    query = ""
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background {
            RoundedRectangle(cornerRadius: 8)
                .fill(FinchPlatformColors.controlBackground)
        }
    }

    private func bigButton(
        _ title: String,
        icon: String,
        enabled: Bool = true,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: icon)
                    .foregroundStyle(accentColor)
                Text(title)
                    .foregroundStyle(.primary)
                Spacer(minLength: 8)
                Image(systemName: "chevron.right")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.tertiary)
            }
            .font(.system(size: 13, weight: .semibold))
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .frame(maxWidth: .infinity)
            .background {
                RoundedRectangle(cornerRadius: 10)
                    .fill(accentColor.opacity(enabled ? 0.16 : 0.08))
                    .overlay {
                        RoundedRectangle(cornerRadius: 10)
                            .stroke(accentColor.opacity(enabled ? 0.45 : 0.2),
                                    lineWidth: 0.8)
                    }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
        .opacity(enabled ? 1 : 0.65)
    }

    private func caption(_ text: String) -> some View {
        Text(text)
            .font(.caption2)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
    }

    private var statusText: String {
        if model.isInstallingModel { return model.installPhaseLabel }
        if model.isAnyRunActive { return model.presentation.label }
        if case .loading = model.loadState { return "Loading" }
        if case .cancelling = model.loadState { return "Cancelling" }
        if case .unloading = model.loadState { return "Unloading" }
        if model.requiresModelInstallation { return "Not installed" }
        if model.isModelAvailable {
            return model.hasStaleLoadedRuntime ? "Reload required" : "Loaded"
        }
        return model.loadState.isFailed ? "Load failed" : "Installed"
    }

    private var blockedReason: String {
        switch model.installReadiness {
        case .checking:
            return "Checking available space…"
        case .insufficientSpace(let requirement):
            return "\(MetricFormat.storage(requirement.shortfallBytes)) more space is required."
        case .failed(let message):
            return message
        case .ready(let requirement):
            return "This model needs about \(MetricFormat.storage(requirement.requiredBytes)) free."
        }
    }

    private var modelGroups: [ModelGroup] {
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let all = model.modelChoices.filter { choice in
            needle.isEmpty
                || choice.descriptor.displayName.localizedCaseInsensitiveContains(needle)
                || choice.descriptor.repoID.localizedCaseInsensitiveContains(needle)
        }
        // Group by the shared technology-family titles, keeping the shared
        // order (vision rows above their text siblings).
        var groups: [ModelGroup] = []
        for choice in all {
            if let index = groups.firstIndex(where: { $0.title == choice.techGroup }) {
                groups[index].choices.append(choice)
            } else {
                groups.append(ModelGroup(title: choice.techGroup, choices: [choice]))
            }
        }
        return groups
    }

    private func refreshInstalledChoices() {
        var result: Set<String> = []
        for choice in AppModelChoice.allCases {
            if model.installStatus(for: choice) == .complete {
                result.insert(choice.rawValue)
            }
        }
        installedChoices = result
    }

    private struct ModelGroup {
        var title: String
        var choices: [AppModelChoice]
    }
}

private enum ModelSelectionPanels {
    @MainActor
    static func chooseLocalFolder(model: AppModel) -> Bool {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Use Folder"
        panel.message = "Choose a folder containing manifest.json (a .finch model install)."
        guard panel.runModal() == .OK, let url = panel.url else { return false }
        model.setModelURL(url)
        return true
    }

    @MainActor
    static func chooseDownloadFolder(model: AppModel) -> Bool {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = "Choose"
        panel.message = "Each model downloads into its own subfolder here."
        panel.directoryURL = model.modelDownloadRoot
        guard panel.runModal() == .OK, let url = panel.url else { return false }
        model.setModelDownloadFolder(url)
        return true
    }
}
#endif
