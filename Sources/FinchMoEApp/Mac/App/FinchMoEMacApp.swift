import AppKit
import FinchMoE
import FinchMoEAppCore
import FinchMoEMacPresentation
import SwiftUI

// Run as a regular foreground app even when launched as a bare SwiftPM
// executable (no .app bundle): Dock icon, click-to-activate, full main menu
// with Quit (Cmd+Q).
// `@MainActor` because `NSApplicationDelegate` is main-actor isolated in the
// current SDKs, and every call below (`NSApp`, `NSImage`, the dock tile) is
// main-actor state.
@MainActor
private final class ForegroundAppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        if let iconURL = FinchResourceLocator.url(
            forResource: "finchmoe-app-icon",
            withExtension: "png",
            bundleName: "FinchApp_FinchMoEMac.bundle"
        ), let icon = NSImage(contentsOf: iconURL) {
            NSApp.applicationIconImage = icon
            NSApp.dockTile.display()
        }
        NSApp.activate()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}

@main
struct FinchMoEMacApp: App {
    @NSApplicationDelegateAdaptor private var appDelegate: ForegroundAppDelegate
    @State private var model: AppModel
    @State private var codeModel: CodeWorkspaceModel
    @State private var harnessModel: HarnessWorkspaceModel
    @State private var tools: ToolPreferencesModel
    @State private var selectedTab: AppTab = .chat

    init() {
        #if DEBUG
        SnapshotHarness.runIfRequested()
        #endif
        AppModel.prepareModelStorage()
        let appModel = AppModel(
            client: DecodeServiceInferenceClient(),
            settingsPersistenceEnabled: true,
            chatStore: ChatSessionFileStore(
                fileURL: ChatSessionFileStore.defaultFileURL()))
        _model = State(initialValue: appModel)
        _codeModel = State(initialValue: CodeWorkspaceModel(appModel: appModel))
        // Owned here, not by the tab view: a run must keep going (and keep
        // its gate decisions) when the user visits another tab.
        _harnessModel = State(initialValue: HarnessWorkspaceModel(appModel: appModel))
        _tools = State(initialValue: ToolPreferencesModel(
            store: ToolPreferencesStore(
                fileURL: ToolPreferencesStore.defaultFileURL())))
    }

    var body: some Scene {
        Window("FinchMoE", id: "main") {
            RootView(model: model,
                     codeModel: codeModel,
                     harness: harnessModel,
                     tools: tools,
                     selectedTab: $selectedTab)
                .frame(minWidth: 1120, minHeight: 640)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1360, height: 860)
        .windowResizability(.contentMinSize)
        .commands {
            CommandMenu("View") {
                Button("Chat") { selectedTab = .chat }
                    .keyboardShortcut("1", modifiers: .command)
                Button("Code") { selectedTab = .code }
                    .keyboardShortcut("2", modifiers: .command)
                Button("Harness") { selectedTab = .harness }
                    .keyboardShortcut("3", modifiers: .command)
                Button("Settings") { selectedTab = .settings }
                    .keyboardShortcut("4", modifiers: .command)
                Divider()
                Button("Settings…") { selectedTab = .settings }
                    .keyboardShortcut(",", modifiers: .command)
            }
            CommandMenu("Chat") {
                Button("New Chat", action: model.newSession)
                    .keyboardShortcut("n", modifiers: .command)
                    .disabled(!model.canStartNewSession)
                Button("Copy Last Reply", action: copyLastReply)
                    .keyboardShortcut("c", modifiers: [.command, .shift])
                    .disabled(!canCopyLastReply)
                Button("Regenerate Reply", action: model.regenerateLastReply)
                    .keyboardShortcut("r", modifiers: .command)
                    .disabled(!model.canRegenerateLastReply)
                Button("Clear Chat", action: model.clearOutput)
                    .disabled(model.isRunning || !model.activeSession.hasMessages)
            }
            CommandMenu("Generation") {
                Button("Cancel Generation") { model.cancel() }
                    .keyboardShortcut(".", modifiers: .command)
                    .disabled(!model.canCancel)
                Button("Cancel Model Installation") { model.cancelInstall() }
                    .disabled(!model.canCancelInstall)
            }
            CommandMenu("Model") {
                Button("Load Model", action: model.loadModel)
                    .disabled(!model.canLoadModel)
                Button("Reload Model", action: model.reloadModel)
                    .disabled(!model.canReloadModel)
                Button("Unload Model", action: model.unloadModel)
                    .disabled(!model.canUnloadModel)
            }
            CommandMenu("Settings") {
                Picker("Send Message With", selection: newlineShortcutBinding) {
                    ForEach(AppNewlineShortcut.sendMessageOptions) { shortcut in
                        Text(shortcut.sendMessageLabel).tag(shortcut)
                    }
                }
                Picker("After Sending", selection: sentPromptBehaviorBinding) {
                    ForEach(AppSentPromptBehavior.allCases) { behavior in
                        Text(behavior.settingsLabel).tag(behavior)
                    }
                }
            }
        }
    }

    /// The keyboard path to what a reply bubble's own "Copy" does: the answer
    /// as it reads, with the markdown syntax consumed rather than copied.
    private func copyLastReply() {
        guard let message = model.activeSession.lastAssistantMessage,
              !message.text.isEmpty else { return }
        Clipboard.copy(MessageCopyFormatter.plainText(
            of: MarkdownDocumentCache.document(for: message.text)))
    }

    private var canCopyLastReply: Bool {
        !(model.activeSession.lastAssistantMessage?.text.isEmpty ?? true)
    }

    private var newlineShortcutBinding: Binding<AppNewlineShortcut> {
        Binding {
            model.newlineShortcut
        } set: { shortcut in
            model.setNewlineShortcut(shortcut)
        }
    }

    private var sentPromptBehaviorBinding: Binding<AppSentPromptBehavior> {
        Binding {
            model.sentPromptBehavior
        } set: { behavior in
            model.setSentPromptBehavior(behavior)
        }
    }
}
