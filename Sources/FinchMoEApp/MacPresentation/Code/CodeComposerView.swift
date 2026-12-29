import FinchMoEAppCore
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers
#if canImport(AppKit)
import AppKit
#elseif canImport(UIKit)
import UIKit
#endif

/// Code-tab composer. The selected file can be included as context, and
/// images/documents are attached to the turn. Images go through the same
/// vision pipeline as Chat; documents are extracted to text.
public struct CodeComposerView: View {
    let model: AppModel
    @Bindable var workspace: CodeWorkspaceModel
    @Environment(\.finchAccentColor) private var accentColor

    @State private var showingFileImporter = false
    @State private var showingPhotoPicker = false
    @State private var showingCamera = false
    @State private var photoItem: PhotosPickerItem?
    @FocusState private var promptFocused: Bool

    public init(model: AppModel, workspace: CodeWorkspaceModel) {
        self.model = model
        self._workspace = Bindable(workspace)
    }

    public var body: some View {
        VStack(spacing: 8) {
            if let error = workspace.errorMessage {
                HStack(spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .font(.caption2)
                    Text(error)
                        .font(.caption)
                        .lineLimit(2)
                    Spacer()
                    Button {
                        workspace.clearError()
                    } label: {
                        Image(systemName: "xmark")
                            .font(.caption2)
                    }
                    .buttonStyle(.borderless)
                }
                .foregroundStyle(.red)
            }

            if !workspace.pendingImages.isEmpty
                || !workspace.pendingDocuments.isEmpty {
                attachmentStrip
            }

            HStack(spacing: 8) {
                if let path = workspace.selectedFilePath {
                    Toggle(isOn: $workspace.includeOpenFile) {
                        HStack(spacing: 5) {
                            Image(systemName: "doc.text")
                                .font(.caption2)
                            Text(path)
                                .font(.caption)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }
                    }
                    .toggleStyle(.switch)
                    .controlSize(.mini)
                    .help("Include the open file in the prompt")
                } else {
                    Text("Select a file to attach it as context.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }

            HStack(alignment: .bottom, spacing: 10) {
                ZStack(alignment: .topLeading) {
                    if workspace.promptText.isEmpty {
                        Text("Ask about the code…")
                            .font(.system(size: 13))
                            .foregroundStyle(.secondary)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 10)
                            .allowsHitTesting(false)
                    }
                    TextEditor(text: $workspace.promptText)
                        .font(.system(size: 13))
                        .scrollContentBackground(.hidden)
                        .focused($promptFocused)
                        #if canImport(UIKit)
                        // The same keyboard dismissal the chat composer
                        // offers: a Done key that drops the keyboard so the
                        // panes underneath are reachable again.
                        .toolbar {
                            ToolbarItemGroup(placement: .keyboard) {
                                Spacer()
                                Button("Done") { promptFocused = false }
                            }
                        }
                        #endif
                        .padding(.horizontal, 4)
                        .padding(.vertical, 3)
                        .frame(minHeight: 44, maxHeight: 130)
                }
                .background {
                    RoundedRectangle(cornerRadius: 10)
                        .fill(FinchPlatformColors.controlBackground)
                        .overlay {
                            RoundedRectangle(cornerRadius: 10)
                                .stroke(.separator.opacity(0.6), lineWidth: 0.7)
                        }
                }

                actionButton
            }

            HStack(spacing: 6) {
                attachControl
                #if canImport(UIKit)
                cameraControl
                #endif
                Text(model.isModelAvailable || model.requiresModelInstallation
                     ? "⌘↩ to send. Workspace context attached."
                     : "Load a model from the top-right menu to generate.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
            }
        }
        .padding(.horizontal, 20)
        .padding(.bottom, 14)
        .fileImporter(
            isPresented: $showingFileImporter,
            allowedContentTypes: AppDocumentImport.importableContentTypes,
            allowsMultipleSelection: true) { result in
                switch result {
                case .success(let urls):
                    importFiles(urls)
                case .failure(let error):
                    workspace.reportError(error.localizedDescription)
                }
            }
        .photosPicker(isPresented: $showingPhotoPicker,
                      selection: $photoItem,
                      matching: .images)
        .onChange(of: photoItem) { _, item in
            guard let item else { return }
            Task { @MainActor in
                defer { photoItem = nil }
                guard let data = try? await item.loadTransferable(type: Data.self)
                else {
                    workspace.reportError("That photo could not be loaded.")
                    return
                }
                addImage(data: data)
            }
        }
        #if canImport(UIKit)
        .fullScreenCover(isPresented: $showingCamera) {
            CameraPicker(
                isPresented: $showingCamera,
                maxDimension: CGFloat(AppImagePreparation.recommendedPixelDimension(
                    for: model.installDescriptor.architecture))) { data in
                addImage(data: data)
            }
            .ignoresSafeArea()
        }
        #endif
        #if canImport(AppKit)
        // `onPasteCommand` is a macOS-only modifier; iOS gets pastes through
        // the shared photos-picker and drop paths above.
        .onPasteCommand(of: [UTType.image, .png, .tiff, .fileURL]) { _ in
            importPasteboard()
        }
        #endif
        .dropDestination(for: URL.self) { urls, _ in
            importFiles(urls)
            return true
        }
    }

    private var attachmentStrip: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(workspace.pendingDocuments) { document in
                    DocumentAttachmentChip(
                        name: document.name,
                        characterCount: document.text.count,
                        isTruncated: document.isTruncated,
                        onRemove: {
                            workspace.removePendingDocument(id: document.id)
                        })
                }
                ForEach(workspace.pendingImages) { image in
                    AttachmentThumbnail(data: image.data, size: 58)
                        .overlay(alignment: .topTrailing) {
                            Button {
                                workspace.removePendingImage(id: image.id)
                            } label: {
                                Image(systemName: "xmark.circle.fill")
                                    .font(.system(size: 16, weight: .semibold))
                                    .symbolRenderingMode(.palette)
                                    .foregroundStyle(.white, .black.opacity(0.62))
                            }
                            .buttonStyle(.plain)
                            .offset(x: 5, y: -5)
                            .accessibilityLabel("Remove image")
                        }
                }
            }
            .padding(.top, 4)
            .padding(.trailing, 6)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var attachControl: some View {
        Menu {
            Button {
                showingFileImporter = true
            } label: {
                Label("Choose File…", systemImage: "folder")
            }
            .disabled(!workspace.canAttachDocuments)
            #if canImport(UIKit)
            Button {
                showingPhotoPicker = true
            } label: {
                Label("Photo Library", systemImage: "photo.on.rectangle")
            }
            .disabled(!workspace.canAttachImage)
            #endif
            Button {
                importPasteboard()
            } label: {
                Label("Paste Image or File", systemImage: "doc.on.clipboard")
            }
            #if canImport(AppKit)
            Button {
                captureScreen()
            } label: {
                Label("Capture Screen…", systemImage: "viewfinder")
            }
            .disabled(!workspace.canAttachImage)
            #endif
        } label: {
            Image(systemName: "paperclip")
                .font(.system(size: 14, weight: .medium))
                .frame(width: 26, height: 26)
                .contentShape(Circle())
        }
        #if canImport(AppKit)
        .menuStyle(.borderlessButton)
        #endif
        .fixedSize()
        .foregroundStyle(workspace.canAttachDocuments ? .secondary : .tertiary)
        .disabled(!workspace.canAttachDocuments)
        .help("Attach a file, photo, or screen capture")
        .accessibilityLabel("Attach file")
    }

    @ViewBuilder
    private var cameraControl: some View {
        #if canImport(UIKit)
        if UIImagePickerController.isSourceTypeAvailable(.camera) {
            Button {
                showingCamera = true
            } label: {
                Image(systemName: "camera")
                    .font(.system(size: 14, weight: .medium))
                    .frame(width: 26, height: 26)
                    .contentShape(Circle())
            }
            .buttonStyle(.borderless)
            .foregroundStyle(workspace.canAttachImage ? .secondary : .tertiary)
            .disabled(!workspace.canAttachImage)
            .help("Take a photo")
            .accessibilityLabel("Take photo")
        }
        #endif
    }

    @ViewBuilder
    private var actionButton: some View {
        if workspace.isRunning {
            Button {
                workspace.cancel()
            } label: {
                HStack(spacing: 7) {
                    if workspace.decodeRate > 0 {
                        Text(MetricFormat.rate(workspace.decodeRate))
                            .font(.caption.weight(.semibold))
                            .monospacedDigit()
                    }
                    Image(systemName: "stop.fill")
                        .font(.system(size: 11, weight: .bold))
                }
                .padding(.horizontal, 10)
                .frame(minWidth: 30, minHeight: 30)
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .foregroundStyle(.white)
            .background(accentColor, in: .capsule)
            .keyboardShortcut(.cancelAction)
            .help("Stop generating")
        } else {
            Button {
                workspace.send()
            } label: {
                Image(systemName: "arrow.up")
                    .font(.system(size: 14, weight: .bold))
                    .frame(width: 30, height: 30)
                    .contentShape(Circle())
            }
            .buttonStyle(.plain)
            .foregroundStyle(.white)
            .background(accentColor, in: .circle)
            .keyboardShortcut(.return, modifiers: .command)
            .disabled(!workspace.canSend)
            .opacity(workspace.canSend ? 1 : 0.45)
            .help("Send message (⌘↩)")
            .accessibilityLabel("Send message")
        }
    }

    // MARK: - Import

    private func importFiles(_ urls: [URL]) {
        guard !urls.isEmpty else { return }
        Task { @MainActor in
            for url in urls {
                await importFile(url)
            }
        }
    }

    @MainActor
    private func importFile(_ url: URL) async {
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: url.path,
                                          isDirectory: &isDirectory),
           isDirectory.boolValue {
            workspace.reportError(
                "Drop folders into the file tree, not the message.")
            return
        }
        let name = url.lastPathComponent
        let budget = workspace.remainingDocumentBudget
        let maxDimension = AppImagePreparation.recommendedPixelDimension(
            for: model.installDescriptor.architecture)
        let scoped = url.startAccessingSecurityScopedResource()
        defer {
            if scoped { url.stopAccessingSecurityScopedResource() }
        }

        do {
            let imported = try await Task.detached(priority: .userInitiated) {
                let data = try Data(contentsOf: url)
                let contentType = try? url.resourceValues(
                    forKeys: [.contentTypeKey]).contentType
                guard AppDocumentImport.isDocument(name: name,
                                                   contentType: contentType) else {
                    return ImportedFile.image(data)
                }
                return ImportedFile.document(
                    try AppDocumentImport.importDocument(
                        name: name,
                        data: data,
                        contentType: contentType,
                        characterBudget: budget,
                        maxPixelDimension: maxDimension))
            }.value

            switch imported {
            case .image(let data):
                addImage(data: data)
            case .document(.text(let document)):
                workspace.addPendingDocuments([AppPendingDocument(
                    name: document.name,
                    text: document.text,
                    originalCharacterCount: document.originalCharacterCount,
                    isTruncated: document.isTruncated)])
            case .document(.scannedImages(let images)):
                guard workspace.supportsVision else {
                    workspace.reportError(
                        "\(name) is a scanned PDF. Choose a Vision model to read its pages.")
                    return
                }
                workspace.addPendingImages(images)
            }
        } catch {
            workspace.reportError(
                (error as? LocalizedError)?.errorDescription
                    ?? error.localizedDescription)
        }
    }

    private enum ImportedFile: Sendable {
        case image(Data)
        case document(AppDocumentImport.Result)
    }

    private func addImage(data: Data) {
        guard workspace.supportsVision else {
            workspace.reportError(
                "Attached images need a Vision model. Documents can still be attached as text.")
            return
        }
        let maxDimension = AppImagePreparation.recommendedPixelDimension(
            for: model.installDescriptor.architecture)
        Task { @MainActor in
            do {
                let prepared = try await Task.detached(priority: .userInitiated) {
                    try AppImagePreparation.prepare(data: data,
                                                    maxDimension: maxDimension)
                }.value
                workspace.addPendingImages([AppPendingImage(
                    data: prepared.data,
                    mediaType: prepared.mediaType,
                    pixelWidth: prepared.pixelWidth,
                    pixelHeight: prepared.pixelHeight)])
            } catch {
                workspace.reportError("\(error)")
            }
        }
    }

    private func importPasteboard() {
        #if canImport(AppKit)
        let pasteboard = NSPasteboard.general
        if let objects = pasteboard.readObjects(
            forClasses: [NSURL.self],
            options: [.urlReadingFileURLsOnly: true]) {
            let urls = objects.compactMap { ($0 as? NSURL) as URL? }
            if !urls.isEmpty {
                importFiles(urls)
                return
            }
        }
        if let data = pasteboard.data(forType: .png)
            ?? pasteboard.data(forType: .tiff) {
            addImage(data: data)
            return
        }
        workspace.reportError(
            "The clipboard does not contain an image or file.")
        #elseif canImport(UIKit)
        if let image = UIPasteboard.general.image,
           let data = image.jpegData(compressionQuality: 0.92) {
            addImage(data: data)
            return
        }
        if let urls = UIPasteboard.general.urls, !urls.isEmpty {
            importFiles(urls)
            return
        }
        workspace.reportError(
            "The clipboard does not contain an image or file.")
        #endif
    }

    #if canImport(AppKit)
    private func captureScreen() {
        let output = FileManager.default.temporaryDirectory
            .appendingPathComponent("finch-screen-\(UUID().uuidString).png")
        Task {
            let status = await Task.detached(priority: .userInitiated) {
                () -> Int32 in
                let process = Process()
                process.executableURL = URL(
                    fileURLWithPath: "/usr/sbin/screencapture")
                process.arguments = ["-i", "-x", output.path]
                do {
                    try process.run()
                } catch {
                    return -1
                }
                process.waitUntilExit()
                return process.terminationStatus
            }.value
            defer { try? FileManager.default.removeItem(at: output) }
            guard status == 0,
                  let data = try? Data(contentsOf: output) else {
                workspace.reportError("Screen capture was cancelled.")
                return
            }
            addImage(data: data)
        }
    }
    #endif
}
