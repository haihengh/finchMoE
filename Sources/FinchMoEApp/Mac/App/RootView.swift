import FinchMoEAppCore
import FinchMoEMacPresentation
import SwiftUI

struct RootView: View {
    let model: AppModel
    let codeModel: CodeWorkspaceModel
    let harness: HarnessWorkspaceModel
    let tools: ToolPreferencesModel
    @Binding var selectedTab: AppTab
    @State private var showsChatSidebar = true
    @AppStorage(FinchAccentTheme.storageKey)
    private var accentThemeRawValue = FinchAccentTheme.platformDefault.rawValue

    private var accentTheme: FinchAccentTheme {
        FinchAccentTheme(rawValue: accentThemeRawValue) ?? .platformDefault
    }

    var body: some View {
        VStack(spacing: 0) {
            AppTabBar(
                selection: $selectedTab,
                model: model,
                sidebarToggle: selectedTab == .chat
                    ? $showsChatSidebar : nil)

            if let error = model.modelSelectionError {
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                    Text(error)
                        .font(.caption)
                        .lineLimit(2)
                    Spacer(minLength: 8)
                    Button {
                        model.clearModelSelectionError()
                    } label: {
                        Image(systemName: "xmark")
                            .font(.caption.weight(.semibold))
                            .frame(width: 22, height: 22)
                            .contentShape(Circle())
                    }
                    .buttonStyle(.plain)
                    .help("Dismiss")
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 6)
                .background(Color.orange.opacity(0.10))
                .transition(.move(edge: .top).combined(with: .opacity))
            }

            Divider()

            tabContent
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .animation(.smooth(duration: 0.2), value: model.modelSelectionError)
        .containerBackground(for: .window) {
            LinearGradient(
                colors: [
                    Color(nsColor: .windowBackgroundColor),
                    Color(nsColor: .windowBackgroundColor).mix(
                        with: accentTheme.color,
                        by: 0.04),
                ],
                startPoint: .top,
                endPoint: .bottom)
        }
        .tint(accentTheme.color)
        .environment(\.finchAccentColor, accentTheme.color)
        .preferredColorScheme(appearance.colorScheme)
    }

    @AppStorage(FinchAppearance.storageKey)
    private var appearanceRawValue = FinchAppearance.default.rawValue

    private var appearance: FinchAppearance {
        FinchAppearance(rawValue: appearanceRawValue) ?? .default
    }

    @ViewBuilder
    private var tabContent: some View {
        switch selectedTab {
        case .chat:
            ChatTabView(model: model,
                        showsSidebar: $showsChatSidebar,
                        harness: harness,
                        selectedTab: $selectedTab)
        case .code:
            CodeTabView(model: model,
                        code: codeModel,
                        harness: harness,
                        selectedTab: $selectedTab)
        case .harness:
            HarnessTabView(model: harness) { workspace in
                codeModel.setWorkspace(workspace)
                codeModel.linkHarnessProject(harness.projectRoot)
                codeModel.openBestPreview()
                selectedTab = .code
            }
        case .settings:
            SettingsTabView(model: model, tools: tools)
        }
    }
}
