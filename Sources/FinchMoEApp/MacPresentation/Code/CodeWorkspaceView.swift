import FinchMoEAppCore
import SwiftUI

/// The Code tab: sessions and files on the left, engine status underneath, a
/// vertical Chat/File/Changes rail, and one full-width pane so the file viewer
/// is no longer constrained to an inspector column.
public struct CodeWorkspaceView: View {
    private let model: AppModel
    private let workspace: CodeWorkspaceModel
    /// Optional Mac workflow action shown in the sidebar header, used by the
    /// app to edit the linked harness project's requirements.
    private let workflowAction: (() -> Void)?
    @State private var previewMode: CodePreviewMode = .rendered
    @State private var showsWorkspaceSheet = false
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass

    #if DEBUG
    /// Snapshot-only: starts the file pane on the Source tab so the offscreen
    /// harness can render both sides of the Rendered/Source switch.
    public static var debugInitialPreviewMode: CodePreviewMode?
    #endif

    public init(model: AppModel,
                workspace: CodeWorkspaceModel,
                workflowAction: (() -> Void)? = nil) {
        self.model = model
        self.workspace = workspace
        self.workflowAction = workflowAction
        let initialPreviewMode: CodePreviewMode
        #if DEBUG
        initialPreviewMode = Self.debugInitialPreviewMode ?? .rendered
        #else
        initialPreviewMode = .rendered
        #endif
        _previewMode = State(initialValue: initialPreviewMode)
    }

    /// The rail selection lives on the workspace model so leaving the Code tab
    /// and returning keeps the pane the user was on.
    private var pane: CodePane {
        CodePane(rawValue: workspace.rightPane.rawValue) ?? .chat
    }

    private var paneBinding: Binding<CodePane> {
        Binding(
            get: { pane },
            set: { newValue in
                let rightPane = CodeWorkspaceModel.RightPane(
                    rawValue: newValue.rawValue) ?? .chat
                workspace.setRightPane(rightPane)
            })
    }

    /// iPhones (and Slide Over) cannot hold the three-column layout; the
    /// sidebar becomes a sheet and the mode rail a segmented picker. Regular
    /// widths keep the Mac's three columns.
    private var isCompact: Bool { horizontalSizeClass == .compact }

    public var body: some View {
        Group {
            if isCompact {
                compactLayout
            } else {
                regularLayout
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(FinchPlatformColors.windowBackground)
        .onChange(of: workspace.selectedFilePath) { oldPath, newPath in
            guard newPath != nil, newPath != oldPath else { return }
            previewMode = .rendered
        }
        .sheet(isPresented: $showsWorkspaceSheet) {
            NavigationStack {
                CodeSidebarView(model: model, workspace: workspace,
                                workflowAction: workflowAction)
                    .navigationTitle("Workspace")
                    #if canImport(UIKit)
                    .navigationBarTitleDisplayMode(.inline)
                    #endif
                    .toolbar {
                        ToolbarItem(placement: .confirmationAction) {
                            Button("Done") { showsWorkspaceSheet = false }
                        }
                    }
            }
        }
    }

    private var regularLayout: some View {
        HStack(spacing: 0) {
            VStack(spacing: 0) {
                CodeSidebarView(model: model, workspace: workspace,
                                workflowAction: workflowAction)
                Divider()
                EngineStatusPanel(model: model, snapshot: engineSnapshot)
            }
            .frame(width: 260)

            Divider()

            CodePaneRail(selection: paneBinding)
                .frame(width: 86)

            Divider()

            paneContent
                .frame(minWidth: 420, maxWidth: .infinity,
                       maxHeight: .infinity)
        }
    }

    /// The phone layout: a slim header with the workspace button and the
    /// pane picker, then the pane at full width.
    private var compactLayout: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Button {
                    showsWorkspaceSheet = true
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "folder")
                            .font(.system(size: 12, weight: .medium))
                        Text(workspace.workspaceName)
                            .font(.callout.weight(.medium))
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                    .foregroundStyle(accentTint)
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Choose workspace")

                Spacer(minLength: 8)

                Picker("Pane", selection: paneBinding) {
                    ForEach(CodePane.allCases) { pane in
                        Text(pane.title).tag(pane)
                    }
                }
                .pickerStyle(.segmented)
                .frame(maxWidth: 240)
                .labelsHidden()
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)

            Divider()

            paneContent
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var accentTint: Color {
        #if canImport(AppKit)
        FinchMoEMacTheme.accentColor
        #else
        Color(red: 30.0 / 255.0, green: 58.0 / 255.0, blue: 138.0 / 255.0)
        #endif
    }

    @ViewBuilder
    private var paneContent: some View {
        switch pane {
        case .chat:
            VStack(spacing: 0) {
                CodeTranscriptView(workspace: workspace)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                if !workspace.pendingFileEdits.isEmpty
                    || !workspace.pendingFileCopies.isEmpty
                    || workspace.fileEditError != nil {
                    Divider()
                    CodeFileEditBar(workspace: workspace)
                }
                if workspace.pendingCommand != nil {
                    Divider()
                    CodeCommandApprovalBar(workspace: workspace)
                }
                Divider()
                CodeComposerView(model: model, workspace: workspace)
            }
        case .file:
            CodeFilePane(workspace: workspace,
                         previewMode: $previewMode)
        case .changes:
            CodeChangesPane(workspace: workspace)
        }
    }

    private var engineSnapshot: EngineStatusSnapshot {
        let phase: String
        if workspace.isRunning {
            phase = workspace.decodeTokens > 0 ? "decoding" : "prefilling"
        } else {
            phase = "idle"
        }
        let used = workspace.isRunning
            ? workspace.prefillDone + workspace.decodeTokens
            : workspace.prefillTotal + workspace.decodeTokens
        let promptTokens: Int? = workspace.prefillTotal > 0
            ? workspace.prefillTotal : nil
        let cachedPromptTokens: Int? = promptTokens == nil
            ? nil : workspace.prefillCached
        let cacheHitRate: Double? = {
            guard let promptTokens, let cachedPromptTokens,
                  promptTokens > 0 else { return nil }
            return min(max(Double(cachedPromptTokens)
                           / Double(promptTokens), 0), 1)
        }()
        let newCacheTokens = promptTokens.map {
            max($0 - (cachedPromptTokens ?? 0), 0)
        }
        return EngineStatusSnapshot(
            phase: phase,
            prefillTokensPerSecond: workspace.prefillRate,
            decodeTokensPerSecond: workspace.decodeRate,
            tokenCount: workspace.decodeTokens,
            kvUsed: used,
            kvCapacity: model.effectiveMaxContextTokens,
            memoryBytes: model.currentProcessMemoryBytes,
            isRunning: workspace.isRunning,
            cacheHitRate: cacheHitRate,
            newCacheTokens: newCacheTokens)
    }
}
