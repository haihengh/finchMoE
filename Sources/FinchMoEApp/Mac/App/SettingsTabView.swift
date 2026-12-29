import FinchMoEAppCore
import FinchMoEMacPresentation
import SwiftUI

/// The inspector form, promoted from the chat window's third column to a
/// first-class tab. The local-server controls are deliberately gone: Finch
/// Code does not ask the user to run a second server.
struct SettingsTabView: View {
    let model: AppModel
    let tools: ToolPreferencesModel

    init(model: AppModel, tools: ToolPreferencesModel) {
        self.model = model
        self.tools = tools
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Settings")
                    .font(.title2.weight(.semibold))
                Spacer()
            }
            .padding(.horizontal, 28)
            .padding(.top, 18)
            .padding(.bottom, 10)

            Divider()

            InspectorView(model: model, toolPreferences: tools,
                          showsModelPicker: false)
                .frame(maxWidth: 720)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .background(FinchPlatformColors.windowBackground)
        .onChange(of: model.runtimeOptions) { _, _ in model.saveSettingsNow() }
        .onChange(of: model.maxContextTokens) { _, _ in model.saveSettingsNow() }
        .onChange(of: model.temperature) { _, _ in model.saveSettingsNow() }
        .onChange(of: model.topKEnabled) { _, _ in model.saveSettingsNow() }
        .onChange(of: model.topK) { _, _ in model.saveSettingsNow() }
        .onChange(of: model.topPEnabled) { _, _ in model.saveSettingsNow() }
        .onChange(of: model.topP) { _, _ in model.saveSettingsNow() }
        .onChange(of: model.promptReuseEnabled) { _, _ in model.saveSettingsNow() }
    }
}
