import AppKit
import SwiftUI
import FinchCodeHarness
import FinchHarnessRunner
import FinchMoEMacPresentation

/// The Harness tab: open a project, assign a model per role, run the staged
/// workflow, and watch the gates, tasks, artifacts, and per-call metrics.
struct HarnessTabView: View {
    @Bindable var model: HarnessWorkspaceModel
    /// Hands the project's workspace to the Code tab.
    let onViewInCode: (URL) -> Void

    var body: some View {
        Group {
            if model.projectRoot == nil {
                HarnessOnboardingView(model: model)
            } else {
                HarnessWorkspaceView(model: model, onViewInCode: onViewInCode)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(FinchPlatformColors.windowBackground)
    }
}

// MARK: - Onboarding

private struct HarnessOnboardingView: View {
    @Bindable var model: HarnessWorkspaceModel

    var body: some View {
        VStack(spacing: 16) {
            Image(systemName: "hammer.circle.fill")
                .font(.system(size: 56))
                .foregroundStyle(.tint)
            Text("Finch Code Harness")
                .font(.title2.weight(.semibold))
            Text("""
            A staged coding workflow for a local engine. Every step is small and \
            checkable: a role reads a few artifacts and writes one, the harness \
            records it, and the stage gates keep the project on track.
            """)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 520)
                .foregroundStyle(.secondary)

            VStack(alignment: .leading, spacing: 6) {
                ForEach(HarnessRole.allCases.filter { $0 != .verifier },
                        id: \.rawValue) { role in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(role.displayName)
                            .font(.callout.weight(.medium))
                            .frame(width: 90, alignment: .leading)
                        Text(HarnessWorkspaceModel.roleHint(role))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .padding(14)
            .background(Color.secondary.opacity(0.06),
                        in: RoundedRectangle(cornerRadius: 10))

            Text("Use the largest model for planning, orchestration and review; a fast 35B is enough for coding.")
                .font(.footnote)
                .foregroundStyle(.secondary)

            Button("Choose Project Folder…") {
                model.presentProjectPicker()
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)

            if let error = model.configError {
                Text(error)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .textSelection(.enabled)
            }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

// MARK: - Workspace

private struct HarnessWorkspaceView: View {
    @Bindable var model: HarnessWorkspaceModel
    let onViewInCode: (URL) -> Void

    var body: some View {
        VStack(spacing: 0) {
            toolbar
            Divider()
            HSplitView {
                ScrollView {
                    HarnessSetupPanel(model: model)
                        .padding(14)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(minWidth: 360, idealWidth: 410, maxWidth: 540)
                .background(Color(nsColor: .controlBackgroundColor).opacity(0.35))

                VSplitView {
                    HarnessActivityPanel(model: model)
                        .frame(minHeight: 280)
                    HarnessInspectorPanel(model: model)
                        .frame(minHeight: 220)
                }
            }
        }
        .onChange(of: model.config) { _, _ in
            model.validateNow()
            model.saveSoon()
        }
        .onChange(of: model.briefText) { _, _ in model.saveSoon() }
        .onChange(of: model.conventionsText) { _, _ in model.saveSoon() }
        .onAppear { model.refreshFinchModels() }
    }

    private var toolbar: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 1) {
                Text(model.config.projectName ?? model.projectRoot?.lastPathComponent ?? "Harness")
                    .font(.headline)
                Text(model.projectRoot?.path ?? "")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            Spacer(minLength: 8)
            Text(model.stageLabel)
                .font(.caption.weight(.medium))
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(.regularMaterial, in: Capsule())
            Button("Save") { model.save() }
            if model.isRunning {
                Button("Stop", role: .destructive) { model.stop() }
            } else {
                Button("Run") { model.start() }
                    .buttonStyle(.borderedProminent)
                    .disabled(!model.canStart)
                    .help(model.canStart
                          ? "Start the staged workflow."
                          : "Choose a model for every role and describe the project first.")
            }
            if let workspace = model.codeWorkspaceURL {
                Button {
                    onViewInCode(workspace)
                } label: {
                    Label("View in Code",
                          systemImage: "chevron.left.forwardslash.chevron.right")
                }
                .disabled(model.isRunning)
                .help(model.isRunning
                      ? "Stop the harness before opening its workspace in Code."
                      : "Open this project's workspace in the Code tab.")
            }
            Button("Close") { model.closeProject() }
                .disabled(model.isRunning)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }
}

// MARK: - Setup panel

private struct HarnessSetupPanel: View {
    @Bindable var model: HarnessWorkspaceModel
    @State private var showsAPIModelSheet = false
    @State private var showsTokenLimits = false

    private static let roles: [HarnessRole] = [
        .orchestrator, .drafter, .planner, .coder, .reviewer,
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 20) {
            requirementsSection
            modelsSection
            conventionsSection
            advancedSection
            // While roles are still unassigned, the models section already
            // says which ones are missing; the raw validation error is noise.
            if let error = model.configError, model.missingModelRoles.isEmpty {
                configWarning(error)
            }
        }
        .sheet(isPresented: $showsAPIModelSheet) {
            APIModelSheet(model: model)
        }
    }

    private func sectionTitle(_ title: String, icon: String) -> some View {
        Label(title, systemImage: icon)
            .font(.headline)
    }

    private func configWarning(_ error: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Label("Configuration needs attention",
                  systemImage: "exclamationmark.triangle.fill")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.orange)
            Text(error)
                .font(.caption)
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.orange.opacity(0.08),
                    in: RoundedRectangle(cornerRadius: 8))
    }

    // MARK: What to build

    private var requirementsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            sectionTitle("What should the harness build?", icon: "text.alignleft")
            Text("Describe the project, who it is for, and what done looks like. The drafter turns this into a vision and a concept, and every later step is checked against it.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            ZStack(alignment: .topLeading) {
                TextEditor(text: $model.briefText)
                    .font(.callout)
                    .scrollContentBackground(.hidden)
                    .padding(6)
                if model.briefText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    Text("e.g. A small command-line tool that renames photos by the date they were taken. It should be a Swift package with a few tests and a short README.")
                        .font(.callout)
                        .foregroundStyle(.tertiary)
                        .padding(.horizontal, 11)
                        .padding(.vertical, 14)
                        .allowsHitTesting(false)
                }
            }
            .frame(minHeight: 170)
            .background(Color.secondary.opacity(0.06),
                        in: RoundedRectangle(cornerRadius: 8))
            .overlay {
                RoundedRectangle(cornerRadius: 8)
                    .stroke(.separator.opacity(0.4), lineWidth: 0.5)
            }
            Text("Saved automatically as harness/brief.md.")
                .font(.caption2)
                .foregroundStyle(.tertiary)
        }
    }

    // MARK: Models for each role

    private var modelsSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            sectionTitle("Models for each role", icon: "cpu")
            Text("Pick a Finch model per role from the drop-down. Use the largest model for planning and review, and a fast 35B for coding. The harness loads only one local model at a time.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            ForEach(Self.roles, id: \.rawValue) { role in
                roleModelRow(role)
            }

            if !model.missingModelRoles.isEmpty {
                Text("Choose a model for: "
                     + model.missingModelRoles.map(\.displayName).joined(separator: ", ")
                     + ".")
                    .font(.caption)
                    .foregroundStyle(.orange)
            }

            Button {
                model.useCurrentModelForAllRoles()
            } label: {
                Label("Use Current Model for All Roles", systemImage: "wand.and.stars")
            }
            .controlSize(.small)
            .disabled(!model.canUseCurrentModel)
            .help("Assign the model currently selected in FinchMoE to every role, then change the coder if you want a smaller one.")

            tokenLimitsSection

            Divider()
                .padding(.vertical, 2)

            apiModelsSection
        }
    }

    private func roleModelRow(_ role: HarnessRole) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(role.displayName)
                .font(.callout.weight(.medium))
            Text(HarnessWorkspaceModel.roleHint(role))
                .font(.caption2)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            roleModelMenu(role)
        }
    }

    private func roleModelMenu(_ role: HarnessRole) -> some View {
        let finchOptions = model.finchModelOptions()
        let external = model.externalProfiles
        return Menu {
            Section("Finch models") {
                if finchOptions.isEmpty {
                    Button("No installed models found") {}
                        .disabled(true)
                }
                ForEach(finchOptions) { option in
                    Button {
                        model.assign(role, toFinch: option)
                    } label: {
                        if model.isRole(role, assignedToFinch: option) {
                            Label(option.title, systemImage: "checkmark")
                        } else {
                            Text(option.title)
                        }
                    }
                }
            }
            if !external.isEmpty {
                Section("API models") {
                    ForEach(external) { profile in
                        Button {
                            model.assign(role, toProfileID: profile.id)
                        } label: {
                            if model.isRole(role, assignedToProfileID: profile.id) {
                                Label(profile.label, systemImage: "checkmark")
                            } else {
                                Text(profile.label)
                            }
                        }
                    }
                }
            }
            Divider()
            Button("Choose Finch Model Folder…") {
                model.chooseFinchFolder(for: role)
            }
        } label: {
            HStack(spacing: 6) {
                Text(model.roleModelLabel(role))
                    .lineLimit(1)
                    .truncationMode(.middle)
                Image(systemName: "chevron.up.chevron.down")
                    .font(.system(size: 8, weight: .bold))
                    .foregroundStyle(.secondary)
            }
            .font(.callout)
            .foregroundStyle(model.isRoleBound(role) ? Color.primary : Color.secondary)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .frame(maxWidth: .infinity, alignment: .leading)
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
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .help(model.roleModelLabel(role))
    }

    private static let inputPresets = [512, 1_024, 1_536, 2_048, 3_072,
                                       3_584, 4_096, 6_144, 8_192, 12_288,
                                       16_384, 24_576, 32_768]
    private static let outputPresets = [512, 1_024, 1_536, 2_048, 3_072,
                                        4_096, 6_144, 8_192, 12_288,
                                        16_384, 24_576, 32_768]

    private func limitOptions(_ presets: [Int], including value: Int) -> [Int] {
        var values = presets
        if !values.contains(value) {
            values.append(value)
            values.sort()
        }
        return values
    }

    private var tokenLimitsSection: some View {
        DisclosureGroup(isExpanded: $showsTokenLimits) {
            VStack(alignment: .leading, spacing: 8) {
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
                    GridRow {
                        Text("Role")
                        Text("Input")
                        Text("Output")
                    }
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.secondary)
                    ForEach(Self.roles, id: \.rawValue) { role in
                        GridRow {
                            Text(role.displayName)
                                .font(.caption)
                            Picker("", selection: inputLimitBinding(role)) {
                                ForEach(limitOptions(Self.inputPresets,
                                                     including: model.inputLimit(for: role)),
                                        id: \.self) { value in
                                    Text(value.formatted()).tag(value)
                                }
                            }
                            .labelsHidden()
                            .pickerStyle(.menu)
                            .frame(width: 100)
                            Picker("", selection: outputLimitBinding(role)) {
                                ForEach(limitOptions(Self.outputPresets,
                                                     including: model.outputLimit(for: role)),
                                        id: \.self) { value in
                                    Text(value.formatted()).tag(value)
                                }
                            }
                            .labelsHidden()
                            .pickerStyle(.menu)
                            .frame(width: 100)
                        }
                    }
                }
                HStack(alignment: .top, spacing: 8) {
                    Text("Input is the prompt budget; output is the reply cap. Pick a preset; the model's context follows their sum (at least 8K), snapped up to 4K, 8K, 16K, 32K, 64K, 128K, or 256K (the sizes the local server accepts).")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 8)
                    Button("Reset to Defaults") {
                        model.resetTokenLimits()
                    }
                    .controlSize(.small)
                    .disabled(model.usesDefaultTokenLimits)
                }
                if !model.profileContextSummary.isEmpty {
                    Text(model.profileContextSummary)
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                        .lineLimit(2)
                        .textSelection(.enabled)
                }
            }
            .padding(.top, 6)
        } label: {
            HStack(spacing: 6) {
                Text("Token limits")
                    .font(.subheadline.weight(.semibold))
                Text(model.usesDefaultTokenLimits
                     ? "role defaults · 4,096 output"
                     : "customized")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func inputLimitBinding(_ role: HarnessRole) -> Binding<Int> {
        Binding(
            get: { model.inputLimit(for: role) },
            set: { model.setTokenLimits(for: role, input: $0) })
    }

    private func outputLimitBinding(_ role: HarnessRole) -> Binding<Int> {
        Binding(
            get: { model.outputLimit(for: role) },
            set: { model.setTokenLimits(for: role, output: $0) })
    }

    private var apiModelsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("API models")
                    .font(.subheadline.weight(.semibold))
                Spacer()
                Button {
                    showsAPIModelSheet = true
                } label: {
                    Label("Add API Model…", systemImage: "plus")
                }
                .controlSize(.small)
            }
            if model.externalProfiles.isEmpty {
                Text("Optional. Point a role at an OpenAI-compatible or Anthropic API instead of a local Finch model. Only the key's environment variable name is stored.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                ForEach(model.externalProfiles) { profile in
                    HStack(spacing: 8) {
                        VStack(alignment: .leading, spacing: 1) {
                            Text(profile.label)
                                .font(.caption.weight(.medium))
                            Text(profile.baseURL?.absoluteString ?? "")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }
                        Spacer(minLength: 8)
                        Button(role: .destructive) {
                            model.removeProfile(id: profile.id)
                        } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.borderless)
                        .controlSize(.small)
                        .help("Remove this API model")
                    }
                }
            }
        }
    }

    private func optionalString(_ binding: Binding<String?>) -> Binding<String> {
        Binding(
            get: { binding.wrappedValue ?? "" },
            set: { binding.wrappedValue = $0.isEmpty ? nil : $0 })
    }

    // MARK: Conventions and advanced settings

    private var conventionsSection: some View {
        DisclosureGroup {
            VStack(alignment: .leading, spacing: 4) {
                TextEditor(text: $model.conventionsText)
                    .font(.callout)
                    .frame(minHeight: 110)
                    .scrollContentBackground(.hidden)
                    .padding(6)
                    .background(Color.secondary.opacity(0.06),
                                in: RoundedRectangle(cornerRadius: 8))
                    .overlay {
                        RoundedRectangle(cornerRadius: 8)
                            .stroke(.separator.opacity(0.4), lineWidth: 0.5)
                    }
                Text("Saved automatically as harness/conventions.md.")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }
            .padding(.top, 6)
        } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text("Conventions")
                    .font(.headline)
                Text("Optional: language, style, build commands, and anything the coder must not change.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var advancedSection: some View {
        DisclosureGroup {
            VStack(alignment: .leading, spacing: 8) {
                LabeledContent("Workspace") {
                    TextField(".", text: $model.config.workspace)
                        .frame(width: 150)
                }
                LabeledContent("Verify command") {
                    TextField("Full-project check, e.g. swift test",
                              text: optionalString($model.config.projectVerifyCommand))
                }
                LabeledContent("Server binary") {
                    HStack(spacing: 6) {
                        TextField("FinchMoEServer",
                                  text: optionalString($model.config.serverBinary))
                        Button("Choose…") { model.chooseServerBinary() }
                    }
                }
                HStack(spacing: 16) {
                    LabeledContent("Port") {
                        TextField("", value: $model.config.serverPort, format: .number)
                            .frame(width: 80)
                    }
                    LabeledContent("Temperature") {
                        TextField("", value: $model.config.temperature, format: .number)
                            .frame(width: 70)
                    }
                }
                Text("The harness starts its own FinchMoEServer for each local model on the port above, or the next free port if it is in use. Logs are written to harness/logs.")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(.top, 6)
        } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text("Run settings")
                    .font(.headline)
                Text("Workspace, project check, server and sampling. The defaults are usually fine.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
    }
}

// MARK: - Add API model sheet

private struct APIModelSheet: View {
    @Bindable var model: HarnessWorkspaceModel
    @Environment(\.dismiss) private var dismiss

    @State private var name = ""
    @State private var provider = HarnessExternalProvider.openAICompatible
    @State private var baseURL = "https://api.openai.com/v1"
    @State private var modelID = ""
    @State private var keyVariable = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Add API Model")
                .font(.title3.weight(.semibold))
            Text("The harness calls this API directly. The key is read from the environment variable you name here and is never written to the project.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Form {
                TextField("Name", text: $name,
                          prompt: Text("e.g. Claude Opus"))
                Picker("Provider", selection: $provider) {
                    ForEach(HarnessExternalProvider.allCases, id: \.rawValue) { provider in
                        Text(provider.displayName).tag(provider)
                    }
                }
                .onChange(of: provider) { _, newValue in
                    baseURL = newValue == .anthropic
                        ? "https://api.anthropic.com"
                        : "https://api.openai.com/v1"
                }
                TextField("Base URL", text: $baseURL)
                TextField("Model id", text: $modelID,
                          prompt: Text("e.g. claude-opus-5-5"))
                TextField("API key env var", text: $keyVariable,
                          prompt: Text("e.g. ANTHROPIC_API_KEY"))
            }
            .formStyle(.grouped)
            .frame(minHeight: 190)
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Add") {
                    guard let url = URL(string: baseURL) else { return }
                    model.addExternalProfile(
                        displayName: name.trimmingCharacters(in: .whitespacesAndNewlines),
                        provider: provider,
                        baseURL: url,
                        modelID: modelID.trimmingCharacters(in: .whitespacesAndNewlines),
                        apiKeyVariable: keyVariable.isEmpty
                            ? nil
                            : keyVariable.trimmingCharacters(in: .whitespacesAndNewlines))
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
                .disabled(URL(string: baseURL) == nil
                          || modelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 480)
    }
}

// MARK: - Activity panel (status, gates, log)

private struct HarnessActivityPanel: View {
    @Bindable var model: HarnessWorkspaceModel
    /// The "approve everything" choice is warned about once per install.
    @AppStorage("harness.approveAllWarningShown")
    private var approveAllWarningShown = false
    @State private var showsApproveAllWarning = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            statusHeader
            if let gate = model.pendingGate {
                gateCard(gate)
            }
            if let command = model.pendingCommand {
                commandCard(command)
            }
            if let blocked = model.pendingBlocked {
                blockedCard(blocked)
            } else if !model.attentionTasks.isEmpty {
                attentionCard
            }
            if let error = model.runError {
                Label(error, systemImage: "exclamationmark.octagon.fill")
                    .font(.caption)
                    .foregroundStyle(.red)
                    .textSelection(.enabled)
            }
            Divider()
            logView
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .alert("Auto-approve every verify command?",
               isPresented: $showsApproveAllWarning) {
            Button("Cancel", role: .cancel) {}
            Button("Auto-Approve All", role: .destructive) {
                approveAllWarningShown = true
                model.resolveCommand(.runAndApproveAll)
            }
        } message: {
            Text("""
            The harness will run model-authored shell commands without asking \
            for the rest of this run, including commands that may read or \
            change files outside \(model.workspaceURL?.path ?? "the project folder"). \
            Commands such as `npm run build` also execute code from the \
            project. Only do this for a project you trust.
            """)
        }
    }

    private var statusHeader: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 10) {
                Text("Stage: \(model.stageLabel)")
                    .font(.callout.weight(.semibold))
                Text(model.taskSummary)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                if model.isRunning {
                    ProgressView().controlSize(.small)
                }
            }
            if let summary = model.lastSummary {
                Text(summary.completed
                     ? "Completed · \(summary.steps) steps · \(summary.modelCalls) model calls"
                     : "Stopped · \(summary.steps) steps · \(summary.modelCalls) model calls")
                    .font(.caption)
                    .foregroundStyle(summary.completed ? .green : .orange)
            }
            if !model.nextPhasesLabel.isEmpty {
                Text("Next: \(model.nextPhasesLabel)")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .textSelection(.enabled)
            }
        }
    }

    /// A task the agent is revising or that ran out of attempts is explained
    /// here with the reviewer/verifier feedback, its target files, and the
    /// one action that makes sense: let the agent fix it. The user should
    /// never have to guess what "needs revision" means or what to do next.
    private var attentionCard: some View {
        let tasks = model.attentionTasks
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Label(model.attentionHeadline,
                      systemImage: "arrow.triangle.2.circlepath")
                    .font(.callout.weight(.semibold))
                Spacer()
                if model.isRunning {
                    ProgressView().controlSize(.small)
                    Text("Agent working")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                } else {
                    Button("Fix with Agent") { model.start() }
                        .buttonStyle(.borderedProminent)
                        .disabled(!model.canStart)
                        .help("Resend the feedback below to the coder and continue the run. No edits from you are needed.")
                }
            }
            Text(model.isRunning
                 ? "The agent is handling this automatically: it reads the feedback below, rewrites the task files, and re-runs verify. No action is needed — Stop cancels the run."
                 : "The requirement and feedback already live on the task card, so the agent can fix this itself. Fix with Agent resends the feedback to the coder and continues the run; you do not need to rewrite anything. If a real product decision is missing, edit the brief and press Run.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            ForEach(tasks) { task in
                VStack(alignment: .leading, spacing: 3) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("\(task.id) · \(task.title)")
                            .font(.caption.weight(.semibold))
                        Spacer(minLength: 4)
                        Text("\(task.status.displayName) · \(task.attempts)/\(task.maxAttempts)")
                            .font(.caption2.weight(.medium))
                            .foregroundStyle(task.status == .blocked ? Color.red : Color.orange)
                    }
                    if !task.goal.isEmpty {
                        Text(task.goal)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                    if !task.files.isEmpty {
                        Text("Target files: " + task.files.joined(separator: ", "))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                    }
                    if !task.feedback.isEmpty {
                        VStack(alignment: .leading, spacing: 1) {
                            Text(task.status == .blocked
                                 ? "Why it stopped"
                                 : "What needs revision")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(task.status == .blocked
                                                 ? Color.red : Color.orange)
                            Text(task.feedback)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(6)
                                .textSelection(.enabled)
                        }
                    }
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.orange.opacity(0.06),
                            in: RoundedRectangle(cornerRadius: 8))
            }
        }
        .padding(10)
        .background(Color.orange.opacity(0.08),
                    in: RoundedRectangle(cornerRadius: 10))
    }

    private func gateCard(_ gate: HarnessWorkspaceModel.PendingGate) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("Gate: \(gate.gate.rawValue)", systemImage: "checkmark.shield")
                    .font(.callout.weight(.semibold))
                Spacer()
                Button("Reject", role: .destructive) { model.resolveGate(false) }
                Button("Approve") { model.resolveGate(true) }
                    .buttonStyle(.borderedProminent)
            }
            ScrollView {
                Text(gate.artifact)
                    .font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxHeight: 180)
            .padding(8)
            .background(Color.secondary.opacity(0.06),
                        in: RoundedRectangle(cornerRadius: 8))
        }
        .padding(10)
        .background(Color.accentColor.opacity(0.06),
                    in: RoundedRectangle(cornerRadius: 10))
    }

    private func commandCard(_ command: HarnessWorkspaceModel.PendingCommand) -> some View {
        let contained = model.isCommandInWorkspace(command.command)
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("Verify command", systemImage: "terminal")
                    .font(.callout.weight(.semibold))
                if let taskID = command.taskID {
                    Text("task \(taskID)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Skip") { model.resolveCommand(.skip) }
                Button("Run Once") { model.resolveCommand(.runOnce) }
                    .buttonStyle(.borderedProminent)
                Menu("Auto-Approve") {
                    Button {
                        model.resolveCommand(.runAndApproveInWorkspace)
                    } label: {
                        Label("In-Project Commands", systemImage: "folder")
                    }
                    Divider()
                    Button {
                        requestApproveAll()
                    } label: {
                        Label("All Commands…", systemImage: "exclamationmark.shield")
                    }
                }
                .controlSize(.small)
                .fixedSize()
                .help("Stop asking for later commands. In-project commands are judged by a conservative folder check; all commands includes ones that touch outside the project.")
            }
            Text(command.command)
                .font(.system(.caption, design: .monospaced))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
                .background(Color.secondary.opacity(0.06),
                            in: RoundedRectangle(cornerRadius: 8))
            HStack(spacing: 6) {
                Image(systemName: contained
                      ? "folder.badge.checkmark" : "exclamationmark.triangle")
                    .font(.caption2.weight(.semibold))
                Text(contained
                     ? "appears to stay inside the project folder"
                     : "may touch outside the project folder")
                    .font(.caption2.weight(.medium))
            }
            .foregroundStyle(contained ? Color.secondary : Color.orange)
            Text(contained
                 ? "In-project approval is a conservative heuristic, not a sandbox: commands such as npm run build still execute the project's own code."
                 : "Because this command references outside paths or system tools, in-project auto-approval will keep asking for commands like this.")
                .font(.caption2)
                .foregroundStyle(.tertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(10)
        .background(Color.orange.opacity(0.06),
                    in: RoundedRectangle(cornerRadius: 10))
    }

    private func requestApproveAll() {
        if approveAllWarningShown {
            model.resolveCommand(.runAndApproveAll)
        } else {
            showsApproveAllWarning = true
        }
    }

    private func blockedCard(_ blocked: HarnessWorkspaceModel.PendingBlocked) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("Run needs your decision",
                      systemImage: "exclamationmark.triangle.fill")
                    .font(.callout.weight(.semibold))
                Spacer()
                Button("Stop Run", role: .destructive) {
                    model.resolveBlocked(.stop)
                }
                Button("Retry with Agent") {
                    model.resolveBlocked(.retry)
                }
                .buttonStyle(.borderedProminent)
            }
            Text(blocked.reason)
                .font(.caption)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
            ForEach(blocked.tasks) { task in
                VStack(alignment: .leading, spacing: 3) {
                    Text("\(task.id) · \(task.title)")
                        .font(.caption.weight(.semibold))
                    if !task.files.isEmpty {
                        Text("Files: " + task.files.joined(separator: ", "))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                    }
                    if let feedback = task.feedback {
                        Text("Why it stopped")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.orange)
                        Text(feedback)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .lineLimit(6)
                            .textSelection(.enabled)
                    }
                }
            }
            Text("Recommended: Retry with Agent resets the blocked tasks and sends the feedback above back to the coder, then re-runs verify — the requirement is already on the task card, so you do not need to rewrite it. Stop leaves the state as-is; you can also retry individual tasks from the Tasks inspector. If a real product decision is missing, Stop, edit the brief, and Run.")
                .font(.caption2)
                .foregroundStyle(.tertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(10)
        .background(Color.orange.opacity(0.08),
                    in: RoundedRectangle(cornerRadius: 10))
    }

    private var logView: some View {
        ScrollView {
            Text(model.log.isEmpty ? "Run to start. The harness logs each step here." : model.log.joined(separator: "\n"))
                .font(.system(size: 11, design: .monospaced))
                .textSelection(.enabled)
                .foregroundStyle(model.log.isEmpty ? .secondary : .primary)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.vertical, 2)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

// MARK: - Inspector (tasks / artifacts / metrics)

private struct HarnessInspectorPanel: View {
    @Bindable var model: HarnessWorkspaceModel

    var body: some View {
        VStack(spacing: 0) {
            Picker("", selection: $model.inspectorMode) {
                ForEach(HarnessWorkspaceModel.InspectorMode.allCases) { mode in
                    Text(mode.rawValue).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .padding(8)
            Divider()
            switch model.inspectorMode {
            case .tasks: tasksView
            case .artifacts: artifactsView
            case .metrics: metricsView
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var tasksView: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                if let project = model.project {
                    HStack(spacing: 12) {
                        Label(project.stage.displayName, systemImage: "flag")
                            .font(.caption.weight(.semibold))
                        Text("gates: " + HarnessGate.allCases
                            .map { "\($0.rawValue)\(project.approvedGates.contains($0) ? " ✓" : "")" }
                            .joined(separator: " · "))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    if project.tasks.isEmpty {
                        Text("No task cards yet.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    ForEach(project.tasks) { task in
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(alignment: .firstTextBaseline, spacing: 8) {
                                Text(task.id)
                                    .font(.system(.caption, design: .monospaced))
                                Text(task.title)
                                    .font(.caption)
                                Spacer(minLength: 6)
                                if task.needsAttention, !model.isRunning {
                                    Button("Retry") {
                                        model.requeue(taskID: task.id)
                                    }
                                    .controlSize(.mini)
                                    .help("Reset this task's attempts and send its feedback to the coder on the next Run.")
                                }
                                Text(task.status.displayName)
                                    .font(.caption2.weight(.medium))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(statusColor(task.status).opacity(0.15),
                                                in: Capsule())
                                if task.attempts > 0 {
                                    Text("\(task.attempts)/\(task.maxAttempts)")
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                }
                            }
                            if !task.files.isEmpty, task.needsAttention {
                                Text("Files: " + task.files.joined(separator: ", "))
                                    .font(.caption2)
                                    .foregroundStyle(.tertiary)
                                    .textSelection(.enabled)
                            }
                            if let notes = task.notes, !notes.isEmpty {
                                Text(notes.replacingOccurrences(of: "\n", with: " "))
                                    .font(.caption2)
                                    .foregroundStyle(task.needsAttention
                                                     ? Color.orange : Color.secondary)
                                    .lineLimit(task.needsAttention ? 4 : 2)
                                    .truncationMode(.tail)
                                    .textSelection(.enabled)
                            }
                        }
                    }
                } else {
                    Text("No run yet. Press Run to start the workflow.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func statusColor(_ status: HarnessTaskStatus) -> Color {
        switch status {
        case .approved: return .green
        case .done: return .blue
        case .needsRevision: return .orange
        case .blocked: return .red
        case .running: return .accentColor
        case .pending, .ready: return .secondary
        }
    }

    private var artifactsView: some View {
        HSplitView {
            ScrollView {
                VStack(alignment: .leading, spacing: 2) {
                    if model.artifactPaths.isEmpty {
                        Text("Artifacts appear as the run writes them.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .padding(8)
                    }
                    ForEach(model.artifactPaths, id: \.self) { path in
                        Button {
                            model.loadArtifact(path)
                        } label: {
                            Text(path)
                                .font(.system(.caption, design: .monospaced))
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.vertical, 3)
                                .padding(.horizontal, 6)
                                .background(model.selectedArtifactPath == path
                                            ? Color.accentColor.opacity(0.15)
                                            : Color.clear,
                                            in: RoundedRectangle(cornerRadius: 5))
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(6)
            }
            .frame(minWidth: 220, idealWidth: 280, maxWidth: 360)
            ScrollView {
                Text(model.artifactText.isEmpty ? "Select an artifact." : model.artifactText)
                    .font(.system(size: 11, design: .monospaced))
                    .textSelection(.enabled)
                    .foregroundStyle(model.artifactText.isEmpty ? .secondary : .primary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
            }
            .frame(minWidth: 300)
        }
    }

    private var metricsView: some View {
        ScrollView {
            if model.metrics.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Statistics appear after a run.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Text("Each model call, verify run, and environment setup/repair command is appended to harness/metrics.jsonl: wall time, prefill/decoding seconds and speed, and token counts.")
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .padding(12)
            } else {
                VStack(alignment: .leading, spacing: 10) {
                    statsSummary
                    ForEach(model.metrics.reversed()) { row in
                        statsRow(row)
                    }
                    Text("Raw data: harness/metrics.jsonl — one JSON line per model call, verify run, and environment command.")
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                        .textSelection(.enabled)
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private var statsSummary: some View {
        let summary = model.metricsSummary
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 16) {
                statBlock("Model calls", "\(summary.modelCalls)")
                statBlock("Wall time", formatSeconds(summary.wallSeconds))
                if summary.verifyRuns > 0 {
                    statBlock("Commands", "\(summary.verifyRuns) · \(formatSeconds(summary.verifySeconds))")
                }
            }
            HStack(spacing: 16) {
                statBlock("Input tokens", summary.promptTokens.formatted())
                if summary.cachedPromptTokens > 0 {
                    statBlock("Cached", summary.cachedPromptTokens.formatted())
                }
                statBlock("Output tokens", summary.outputTokens.formatted())
            }
            HStack(spacing: 16) {
                statBlock("Prefill",
                          summary.prefillTokensPerSecond.map(formatRate) ?? "—")
                statBlock("Decode",
                          summary.decodeTokensPerSecond.map(formatRate) ?? "—")
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.secondary.opacity(0.06),
                    in: RoundedRectangle(cornerRadius: 8))
    }

    private func statBlock(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.caption.weight(.semibold).monospacedDigit())
        }
    }

    private func statsRow(_ row: HarnessWorkspaceModel.MetricRow) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 8) {
                if row.kind == "verify" || row.kind == "setup" || row.kind == "repair" {
                    Label(row.kind, systemImage: "terminal")
                        .font(.caption.weight(.semibold))
                } else {
                    Text(row.stage)
                        .font(.caption.weight(.semibold))
                    Text(row.role ?? "")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                if let taskID = row.taskID {
                    Text("#\(taskID)")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 6)
                Text(formatSeconds(row.seconds ?? 0))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            if row.kind == "verify" {
                HStack(spacing: 8) {
                    Text(row.command ?? "")
                        .font(.system(.caption2, design: .monospaced))
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer(minLength: 4)
                    Text(row.passed == true ? "passed" : "failed")
                        .font(.caption2.weight(.medium))
                        .foregroundStyle(row.passed == true
                                         ? Color.green : Color.orange)
                }
            } else {
                if let profile = row.profile, !profile.isEmpty {
                    Text(profile)
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                HStack(spacing: 10) {
                    Text("in \(row.promptTokens.map { $0.formatted() } ?? "—")")
                    if let cached = row.cachedPromptTokens, cached > 0 {
                        Text("cached \(cached.formatted())")
                    }
                    Text("out \(row.outputTokens.map { $0.formatted() } ?? "—")")
                }
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
                HStack(spacing: 10) {
                    if let seconds = row.prefillSeconds,
                       let tokens = row.prefillTokens {
                        Text("pp \(formatSeconds(seconds)) · \(tokens.formatted()) tok"
                             + rateSuffix(row.prefillTokensPerSecond))
                    } else {
                        Text("pp —")
                    }
                    if let seconds = row.decodeSeconds {
                        Text("tg \(formatSeconds(seconds))"
                             + rateSuffix(row.decodeTokensPerSecond))
                    } else {
                        Text("tg —")
                    }
                }
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.secondary.opacity(0.04),
                    in: RoundedRectangle(cornerRadius: 6))
    }

    private func formatSeconds(_ seconds: Double) -> String {
        seconds < 60
            ? String(format: "%.1f s", seconds)
            : String(format: "%.0f s", seconds)
    }

    private func formatRate(_ rate: Double) -> String {
        String(format: "%.1f tok/s", rate)
    }

    private func rateSuffix(_ rate: Double?) -> String {
        rate.map { String(format: " (%.1f tok/s)", $0) } ?? ""
    }
}
