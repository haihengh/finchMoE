import Foundation
import FinchMoEAppCore
import FinchMoEMacPresentation
import SwiftUI

/// The Code tab's entry point. The workspace browser and code conversation
/// live in `FinchMoEMacPresentation`; this wrapper handles the shared model
/// installation state and the link back to a harness project.
struct CodeTabView: View {
    let model: AppModel
    let code: CodeWorkspaceModel
    let harness: HarnessWorkspaceModel
    @Binding var selectedTab: AppTab
    @State private var showsHarnessRequirements = false

    var body: some View {
        Group {
            if model.requiresModelInstallation {
                ModelInstallView(model: model)
            } else {
                CodeWorkspaceView(
                    model: model,
                    workspace: code,
                    workflowAction: harnessProjectRoot == nil
                        ? nil
                        : { showsHarnessRequirements = true })
            }
        }
        .sheet(isPresented: $showsHarnessRequirements) {
            if let root = harnessProjectRoot {
                HarnessRequirementsSheet(
                    harness: harness,
                    projectRoot: root
                ) { started in
                    selectedTab = .harness
                    if started, !harness.isRunning {
                        harness.start()
                    }
                }
            }
        }
    }

    /// The harness project this workspace belongs to: the explicit link from
    /// "View in Code", or a harness folder in the workspace root.
    private var harnessProjectRoot: URL? {
        if let linked = code.linkedHarnessProjectRoot {
            return linked
        }
        guard let root = code.workspaceRoot else { return nil }
        let config = root.appendingPathComponent("harness/config.json")
        return FileManager.default.fileExists(atPath: config.path)
            ? root : nil
    }
}
