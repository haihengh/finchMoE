import FinchMoEAppCore
import SwiftUI
#if canImport(AppKit)
import AppKit
#endif

/// Left rail for the Code tab: workspace, Code sessions, and the lazy file
/// tree. Sessions and files are separate lists so either can grow without
/// starving the other of space.
public struct CodeSidebarView: View {
    let model: AppModel
    let workspace: CodeWorkspaceModel
    let workflowAction: (() -> Void)?
    @Environment(\.finchAccentColor) private var accentColor

    @State private var newItemKind: CodeNewItemKind?
    @State private var newItemName = ""
    @State private var rootDropTargeted = false
    #if canImport(UIKit)
    @State private var showsFolderPicker = false
    #endif

    public init(model: AppModel,
                workspace: CodeWorkspaceModel,
                workflowAction: (() -> Void)? = nil) {
        self.model = model
        self.workspace = workspace
        self.workflowAction = workflowAction
    }

    public var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            workspaceRow
            Divider()
            sessionList
            Divider()
            fileHeader
            if let error = workspace.errorMessage {
                errorBanner(error)
                Divider()
            }
            fileTree
        }
        .background(FinchPlatformColors.underPageBackground)
        .alert(newItemKind?.title ?? "New Item",
               isPresented: Binding(
                get: { newItemKind != nil },
                set: { if !$0 { newItemKind = nil } })) {
            TextField("Name", text: $newItemName)
            Button(newItemKind?.verb ?? "Create") {
                commitNewItem()
            }
            Button("Cancel", role: .cancel) { newItemKind = nil }
        } message: {
            Text(newItemKind?.message ?? "")
        }
        #if canImport(UIKit)
        .fileImporter(isPresented: $showsFolderPicker,
                      allowedContentTypes: [.folder],
                      allowsMultipleSelection: false) { result in
            if case .success(let urls) = result, let url = urls.first {
                workspace.setWorkspace(url)
            }
        }
        #endif
    }

    private var header: some View {
        HStack(spacing: 8) {
            Text("Code")
                .font(.headline)
            Spacer()
            if let workflowAction {
                Button(action: workflowAction) {
                    Label("Update Harness Requirements", systemImage: "hammer")
                        .labelStyle(.iconOnly)
                        .frame(width: 26, height: 26)
                        .contentShape(Circle())
                }
                .buttonStyle(.borderless)
                .disabled(workspace.isRunning)
                .help("Update the harness project's requirements or add features")
                .accessibilityLabel("Update Harness Requirements")
            }
            Button {
                workspace.newSession()
            } label: {
                Label("New Code Session", systemImage: "square.and.pencil")
                    .labelStyle(.iconOnly)
                    .frame(width: 26, height: 26)
                    .contentShape(Circle())
            }
            .buttonStyle(.borderless)
            .disabled(workspace.isRunning)
            .help("New code session")
            .accessibilityLabel("New code session")
        }
        .padding(.horizontal, 14)
        .padding(.top, 12)
        .padding(.bottom, 8)
    }

    private var workspaceRow: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: "folder")
                    .foregroundStyle(accentColor)
                Text(workspace.workspaceName)
                    .font(.callout.weight(.medium))
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer()
                Button("Choose…") { chooseWorkspace() }
                    .buttonStyle(.borderless)
                    .font(.caption)
                    .disabled(workspace.isRunning)
            }
            Text(workspace.workspacePathText)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
                .help(workspace.workspacePathText)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
    }

    private var sessionList: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Sessions")
                    .font(.caption.weight(.semibold))
                    .textCase(.uppercase)
                    .foregroundStyle(.secondary)
                Spacer()
            }
            .padding(.horizontal, 14)
            .padding(.top, 8)

            ScrollView {
                LazyVStack(spacing: 2) {
                    ForEach(orderedSessions) { session in
                        sessionRow(session)
                    }
                }
                .padding(.horizontal, 6)
                .padding(.bottom, 6)
            }
            .frame(height: min(max(CGFloat(workspace.sessions.count) * 46 + 12, 56),
                               168))
        }
    }

    private var fileHeader: some View {
        HStack(spacing: 8) {
            Text("Files")
                .font(.caption.weight(.semibold))
                .textCase(.uppercase)
                .foregroundStyle(.secondary)
            Spacer()

            Menu {
                Button {
                    beginNewItem(.file(workspace.selectedDirectoryPath))
                } label: {
                    Label("New File…", systemImage: "doc.badge.plus")
                }
                Button {
                    beginNewItem(.folder(workspace.selectedDirectoryPath))
                } label: {
                    Label("New Folder…", systemImage: "folder.badge.plus")
                }
            } label: {
                Image(systemName: "plus")
                    .font(.system(size: 11, weight: .semibold))
            }
            #if canImport(AppKit)
            .menuStyle(.borderlessButton)
            #endif
            .fixedSize()
            .help("New file or folder")
            .accessibilityLabel("New file or folder")
            .disabled(workspace.workspaceRoot == nil || workspace.isRunning)

            Button {
                workspace.refreshTree()
            } label: {
                Image(systemName: "arrow.clockwise")
                    .font(.system(size: 11, weight: .medium))
            }
            .buttonStyle(.borderless)
            .help("Refresh files")
            .accessibilityLabel("Refresh files")
            .disabled(workspace.workspaceRoot == nil)

            Button {
                workspace.setShowsHiddenFiles(!workspace.showsHiddenFiles)
            } label: {
                Image(systemName: workspace.showsHiddenFiles
                      ? "eye" : "eye.slash")
                    .font(.system(size: 11, weight: .medium))
            }
            .buttonStyle(.borderless)
            .foregroundStyle(workspace.showsHiddenFiles
                             ? accentColor : Color.secondary)
            .help(workspace.showsHiddenFiles
                  ? "Hide hidden files" : "Show hidden files")
            .accessibilityLabel("Show hidden files")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 7)
    }

    private func errorBanner(_ message: String) -> some View {
        HStack(alignment: .top, spacing: 4) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 9))
            Text(message)
                .font(.caption2)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
            Button {
                workspace.clearError()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 8, weight: .bold))
            }
            .buttonStyle(.borderless)
            .accessibilityLabel("Dismiss error")
        }
        .foregroundStyle(.red)
        .padding(.horizontal, 12)
        .padding(.vertical, 5)
    }

    @ViewBuilder
    private var fileTree: some View {
        if workspace.workspaceRoot == nil {
            VStack(spacing: 8) {
                Image(systemName: "folder.badge.plus")
                    .font(.system(size: 24, weight: .light))
                    .foregroundStyle(.secondary)
                Text("Open a folder to browse code.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Button("Open Folder…") { chooseWorkspace() }
                    .buttonStyle(.borderless)
                    .font(.caption.weight(.medium))
                    .disabled(workspace.isRunning)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else if workspace.children(of: "").isEmpty
                    && workspace.isLoading("") {
            ProgressView()
                .controlSize(.small)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            ScrollView {
                LazyVStack(spacing: 1) {
                    ForEach(workspace.visibleTreeRows) { row in
                        CodeTreeRowView(workspace: workspace, row: row,
                                        accentColor: accentColor)
                    }
                }
                .padding(.horizontal, 6)
                .padding(.bottom, 8)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .dropDestination(for: URL.self) { urls, _ in
                workspace.importDroppedFiles(urls, into: "")
                return true
            } isTargeted: { targeted in
                rootDropTargeted = targeted
            }
            .overlay {
                if rootDropTargeted {
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(accentColor, style: StrokeStyle(
                            lineWidth: 1.5, dash: [5, 3]))
                        .padding(4)
                        .allowsHitTesting(false)
                }
            }
        }
    }

    private var orderedSessions: [CodeSession] {
        workspace.sessions.sorted { $0.updatedAt > $1.updatedAt }
    }

    private func sessionRow(_ session: CodeSession) -> some View {
        let active = session.id == workspace.activeSessionID
        return Button {
            workspace.selectSession(session.id)
        } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text(session.displayTitle)
                    .font(.callout)
                    .lineLimit(1)
                    .foregroundStyle(active ? accentColor : Color.primary)
                Text(session.updatedAt, style: .relative)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background {
                if active {
                    RoundedRectangle(cornerRadius: 7)
                        .fill(accentColor.opacity(0.12))
                }
            }
            .contentShape(RoundedRectangle(cornerRadius: 7))
        }
        .buttonStyle(.plain)
        .disabled(workspace.isRunning && !active)
        .contextMenu {
            Button("Delete Session", role: .destructive) {
                workspace.deleteSession(session.id)
            }
            .disabled(workspace.isRunning)
        }
    }

    private func beginNewItem(_ kind: CodeNewItemKind) {
        newItemKind = kind
        newItemName = kind.defaultName
    }

    private func commitNewItem() {
        guard let kind = newItemKind else { return }
        switch kind {
        case .file(let directory):
            workspace.createFile(in: directory, name: newItemName)
        case .folder(let directory):
            workspace.createFolder(in: directory, name: newItemName)
        }
        newItemKind = nil
    }

    private func chooseWorkspace() {
        #if canImport(AppKit)
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Open Workspace"
        panel.message = "Choose the folder Finch Code should work in."
        if panel.runModal() == .OK, let url = panel.url {
            workspace.setWorkspace(url)
        }
        #elseif canImport(UIKit)
        // iOS picks the folder through the system document browser; the
        // chosen URL stays usable for this session without a bookmark.
        showsFolderPicker = true
        #endif
    }
}

/// The two things the file tree's New menu can create.
enum CodeNewItemKind: Identifiable {
    case file(String)
    case folder(String)

    var id: String {
        switch self {
        case .file(let directory): return "file:\(directory)"
        case .folder(let directory): return "folder:\(directory)"
        }
    }

    var title: String {
        switch self {
        case .file: return "New File"
        case .folder: return "New Folder"
        }
    }

    var verb: String {
        switch self {
        case .file: return "Create File"
        case .folder: return "Create Folder"
        }
    }

    var defaultName: String {
        switch self {
        case .file: return "Untitled.txt"
        case .folder: return "New Folder"
        }
    }

    var message: String {
        switch self {
        case .file(let directory):
            return directory.isEmpty
                ? "Create a file in the workspace root."
                : "Create a file in \(directory)."
        case .folder(let directory):
            return directory.isEmpty
                ? "Create a folder in the workspace root."
                : "Create a folder in \(directory)."
        }
    }
}

private struct CodeTreeRowView: View {
    let workspace: CodeWorkspaceModel
    let row: CodeTreeRow
    let accentColor: Color

    @State private var newItemKind: CodeNewItemKind?
    @State private var newItemName = ""
    @State private var renaming = false
    @State private var renameText = ""
    @State private var confirmingDelete = false
    @State private var dropTargeted = false

    private var entry: CodeFileEntry { row.entry }
    private var fileKind: CodeFileKind {
        entry.isDirectory ? .text(language: nil)
            : CodeFileService.kind(for: entry.path)
    }

    private var containerPath: String {
        entry.isDirectory
            ? entry.path
            : (entry.path as NSString).deletingLastPathComponent
    }

    private var entryURL: URL? {
        workspace.workspaceRoot?.appendingPathComponent(entry.path)
    }

    var body: some View {
        rowContent
            .alert(newItemKind?.title ?? "New Item",
                   isPresented: Binding(
                    get: { newItemKind != nil },
                    set: { if !$0 { newItemKind = nil } })) {
                TextField("Name", text: $newItemName)
                Button(newItemKind?.verb ?? "Create") {
                    commitNewItem()
                }
                Button("Cancel", role: .cancel) { newItemKind = nil }
            } message: {
                Text(newItemKind?.message ?? "")
            }
            .alert("Rename", isPresented: $renaming) {
                TextField("Name", text: $renameText)
                Button("Rename") {
                    workspace.renameEntry(entry.path, to: renameText)
                }
                Button("Cancel", role: .cancel) { renaming = false }
            } message: {
                Text("Rename \(entry.name).")
            }
            .alert("Move to Trash?", isPresented: $confirmingDelete) {
                Button("Move to Trash", role: .destructive) {
                    workspace.moveToTrash(entry.path)
                }
                Button("Cancel", role: .cancel) { confirmingDelete = false }
            } message: {
                Text("\(entry.name) will be moved to the Trash.")
            }
    }

    @ViewBuilder
    private var rowContent: some View {
        let button = Button {
            if entry.isDirectory {
                workspace.toggleDirectory(entry.path)
            } else {
                workspace.openFile(entry.path)
            }
        } label: {
            rowLabel
        }
        .buttonStyle(.plain)
        .help(entry.path)
        .contextMenu { contextMenu }
        .background {
            if dropTargeted {
                RoundedRectangle(cornerRadius: 5)
                    .fill(accentColor.opacity(0.2))
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            workspace.importDroppedFiles(urls, into: containerPath)
            return true
        } isTargeted: { targeted in
            dropTargeted = targeted
        }

        if let entryURL {
            button.draggable(entryURL)
        } else {
            button
        }
    }

    private var rowLabel: some View {
        HStack(spacing: 5) {
            Spacer()
                .frame(width: CGFloat(row.depth) * 12)
            if entry.isDirectory {
                if workspace.isLoading(entry.path) {
                    ProgressView()
                        .controlSize(.mini)
                        .frame(width: 10, height: 10)
                } else {
                    Image(systemName: "chevron.right")
                        .font(.system(size: 8, weight: .bold))
                        .rotationEffect(.degrees(
                            workspace.isExpanded(entry.path) ? 90 : 0))
                        .foregroundStyle(.secondary)
                        .frame(width: 10)
                }
                Image(systemName: "folder")
                    .font(.system(size: 11))
                    .foregroundStyle(accentColor.opacity(0.85))
            } else {
                Spacer().frame(width: 10)
                Image(systemName: fileKind.systemImage)
                    .font(.system(size: 11))
                    .foregroundStyle(fileKind.tint)
            }
            Text(entry.name)
                .font(.system(size: 12))
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 5)
        .padding(.vertical, 3)
        .background {
            if workspace.selectedFilePath == entry.path
                || (entry.isDirectory
                    && workspace.selectedDirectoryPath == entry.path) {
                RoundedRectangle(cornerRadius: 5)
                    .fill(accentColor.opacity(0.16))
            }
        }
        .contentShape(Rectangle())
    }

    @ViewBuilder
    private var contextMenu: some View {
        if entry.isDirectory {
            Button {
                beginNewItem(.file(entry.path))
            } label: {
                Label("New File…", systemImage: "doc.badge.plus")
            }
            Button {
                beginNewItem(.folder(entry.path))
            } label: {
                Label("New Folder…", systemImage: "folder.badge.plus")
            }
            Divider()
        }
        Button {
            renameText = entry.name
            renaming = true
        } label: {
            Label("Rename…", systemImage: "pencil")
        }
        Button(role: .destructive) {
            confirmingDelete = true
        } label: {
            Label("Move to Trash", systemImage: "trash")
        }
        Divider()
        Button {
            Clipboard.copy(entry.path)
        } label: {
            Label("Copy Path", systemImage: "doc.on.doc")
        }
        #if canImport(AppKit)
        Button {
            revealInFinder()
        } label: {
            Label("Reveal in Finder", systemImage: "arrow.right.circle")
        }
        #endif
    }

    private func beginNewItem(_ kind: CodeNewItemKind) {
        newItemKind = kind
        newItemName = kind.defaultName
    }

    private func commitNewItem() {
        guard let kind = newItemKind else { return }
        switch kind {
        case .file(let directory):
            workspace.createFile(in: directory, name: newItemName)
        case .folder(let directory):
            workspace.createFolder(in: directory, name: newItemName)
        }
        newItemKind = nil
    }

    #if canImport(AppKit)
    private func revealInFinder() {
        guard let root = workspace.workspaceRoot else { return }
        NSWorkspace.shared.activateFileViewerSelecting(
            [root.appendingPathComponent(entry.path)])
    }
    #endif
}
