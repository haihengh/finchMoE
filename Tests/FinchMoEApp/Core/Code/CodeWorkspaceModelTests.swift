import Foundation
import Testing
@testable import FinchMoEAppCore

@MainActor
@Suite struct CodeWorkspaceModelTests {
    @Test func loadsWorkspaceTreeAndFile() async throws {
        let root = try temporaryDirectory()
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("Sources"),
            withIntermediateDirectories: true)
        try "print(\"hi\")\n".write(
            to: root.appendingPathComponent("Sources/main.swift"),
            atomically: true, encoding: .utf8)

        let model = try makeModel()
        model.setWorkspace(root)
        await waitUntil { !model.children(of: "").isEmpty }

        #expect(model.workspaceName == root.lastPathComponent)
        #expect(model.children(of: "").first?.name == "Sources")
        model.toggleDirectory("Sources")
        await waitUntil { !model.children(of: "Sources").isEmpty }
        #expect(model.children(of: "Sources").first?.name == "main.swift")

        model.openFile("Sources/main.swift")
        await waitUntil { model.selectedFile != nil }
        #expect(model.selectedFile?.text == "print(\"hi\")\n")
        #expect(model.selectedFile?.language == "swift")
    }

    @Test func noToolTurnStreamsIntoTheCodeTranscript() async throws {
        let model = try makeModel()
        model.promptText = "What is this project?"
        #expect(model.canSend)

        model.send()
        #expect(model.isRunning)
        #expect(model.messages.count == 2)
        #expect(model.messages[0].role == .user)
        #expect(model.messages[1].role == .assistant)

        await waitUntil { !model.isRunning }
        #expect(model.messages[1].isComplete)
        #expect(model.messages[1].text.contains("an answer"))
        #expect(model.errorMessage == nil)
        #expect(!model.appModel.isAnyRunActive)
    }

    @Test func theFinalTextComesFromTheTranscriptMailbox() async throws {
        let root = try temporaryDirectory()
        let client = MailboxInferenceClient()
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let store = CodeSessionStore(directory: root)
        let model = CodeWorkspaceModel(appModel: appModel, store: store)
        model.promptText = "Explain the file."

        model.send()
        await waitUntil { !model.isRunning }

        let reply = try #require(model.messages.last)
        #expect(reply.role == .assistant)
        #expect(reply.text == "Based on the code, the answer is complete.")
    }

    @Test func thePromptIncludesTheWorkspaceSnapshot() async throws {
        let root = try temporaryDirectory()
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("src"),
            withIntermediateDirectories: true)
        try "print(\"hello\")\n".write(
            to: root.appendingPathComponent("src/main.py"),
            atomically: true, encoding: .utf8)
        try "# Ceiptit\nA demo project.\n".write(
            to: root.appendingPathComponent("README.md"),
            atomically: true, encoding: .utf8)
        try "// swift-tools-version: 6.2\n".write(
            to: root.appendingPathComponent("Package.swift"),
            atomically: true, encoding: .utf8)
        try "SECRET=1\n".write(
            to: root.appendingPathComponent(".env"),
            atomically: true, encoding: .utf8)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("node_modules"),
            withIntermediateDirectories: true)
        try "generated\n".write(
            to: root.appendingPathComponent("node_modules/bundle.js"),
            atomically: true, encoding: .utf8)

        let client = PromptCapturingInferenceClient()
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root))
        model.setWorkspace(root)
        model.promptText = "What is the project status?"

        model.send()
        await waitUntil { !model.isRunning }

        let prompt = try #require(client.prompt)
        #expect(prompt.contains("Workspace snapshot"))
        #expect(prompt.contains("README.md"))
        #expect(prompt.contains("Package.swift"))
        #expect(prompt.contains("src/"))
        #expect(prompt.contains("main.py"))
        #expect(!prompt.contains(".env"))
        #expect(!prompt.contains("node_modules"))
        #expect(!prompt.contains("Tool execution and file editing"))
    }

    @Test func workspaceTreeKeepsFilesUnderTheirDirectory() throws {
        let root = try temporaryDirectory()
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("app"),
            withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("asset"),
            withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("components"),
            withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("public/animations"),
            withIntermediateDirectories: true)
        try "export default 1\n".write(
            to: root.appendingPathComponent("app/page.tsx"),
            atomically: true, encoding: .utf8)
        try Data([0x89, 0x50, 0x4e, 0x47]).write(
            to: root.appendingPathComponent("asset/finchmoe-app-icon.png"))
        try "export default 2\n".write(
            to: root.appendingPathComponent("components/ProductGrid.tsx"),
            atomically: true, encoding: .utf8)
        try "{}\n".write(
            to: root.appendingPathComponent("public/animations/ssd-streaming.json"),
            atomically: true, encoding: .utf8)

        let snapshot = CodeWorkspaceScanner().scan(workspace: root)
        let tree = snapshot.treeText
        #expect(tree.contains("app/\n  page.tsx"))
        #expect(tree.contains("asset/\n  finchmoe-app-icon.png"))
        #expect(tree.contains("components/\n  ProductGrid.tsx"))
        #expect(tree.contains("public/\n  animations/\n    ssd-streaming.json"))
        #expect(!tree.contains("public/\n  finchmoe-app-icon.png"))
    }

    @Test func relevantComponentSurvivesTheReferenceBudget() async throws {
        let root = try temporaryDirectory()
        let components = root.appendingPathComponent("components")
        try FileManager.default.createDirectory(
            at: components, withIntermediateDirectories: true)
        let filler = String(repeating: "// icon description styling\n", count: 500)
        for name in ["EngineDetail.tsx", "Footer.tsx", "TechDeepDive.tsx"] {
            try filler.write(
                to: components.appendingPathComponent(name),
                atomically: true, encoding: .utf8)
        }
        let productGridBody = String(
            repeating: "// product card icon description styling\n", count: 120)
        try """
        interface Product {
          name: string;
          icon: string;
          description: string;
        }
        export default function ProductGrid() {
          return <img src="/asset/finchmoe-app-icon.png" alt="" />;
        }
        \(productGridBody)
        // END_OF_PRODUCT_GRID
        """.write(to: components.appendingPathComponent("ProductGrid.tsx"),
                   atomically: true, encoding: .utf8)

        let client = PromptCapturingInferenceClient()
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.maxContextTokens = 131_072
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root))
        model.setWorkspace(root)
        model.promptText = "replace the website's app description with a proper app icon from the asset folder"

        model.send()
        await waitUntil { !model.isRunning }

        let prompt = try #require(client.prompt)
        #expect(prompt.contains("### components/ProductGrid.tsx"))
        #expect(prompt.contains("function ProductGrid"))
        #expect(prompt.contains("END_OF_PRODUCT_GRID"),
                "the requested component is included whole, not cut at ~2K chars")
    }

    @Test func aVagueIconRequestIncludesTheWholeProductGrid() async throws {
        let root = try temporaryDirectory()
        let components = root.appendingPathComponent("components")
        try FileManager.default.createDirectory(
            at: components, withIntermediateDirectories: true)
        let css = root.appendingPathComponent("app/globals.css")
        try FileManager.default.createDirectory(
            at: css.deletingLastPathComponent(),
            withIntermediateDirectories: true)
        try "-webkit-font-smoothing: antialiased;\n".write(
            to: css, atomically: true, encoding: .utf8)
        try "Run on Apple Silicon.\n".write(
            to: components.appendingPathComponent("Hero.tsx"),
            atomically: true, encoding: .utf8)
        try "const blur = WebkitBackdropFilter;\n".write(
            to: components.appendingPathComponent("Header.tsx"),
            atomically: true, encoding: .utf8)
        let bigFiller = String(
            repeating: "// icon description styling\n", count: 300)
        for name in ["EngineDetail.tsx", "FinchMOE.tsx", "TechDeepDive.tsx"] {
            try bigFiller.write(
                to: components.appendingPathComponent(name),
                atomically: true, encoding: .utf8)
        }
        let gridBody = String(
            repeating: "// product icon description\n", count: 160)
        try """
        const products = [
          { name: "FinchApp", icon: "/asset/finchmoe-app-icon.png" },
        ];
        \(gridBody)
        // END_OF_PRODUCT_GRID
        """.write(to: components.appendingPathComponent("ProductGrid.tsx"),
                   atomically: true, encoding: .utf8)

        let client = PromptCapturingInferenceClient()
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.maxContextTokens = 131_072
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root))
        model.setWorkspace(root)
        model.promptText = "app icons are still not showing up in web page"

        model.send()
        await waitUntil { !model.isRunning }

        let prompt = try #require(client.prompt)
        #expect(prompt.contains("### components/ProductGrid.tsx"))
        #expect(prompt.contains("END_OF_PRODUCT_GRID"))
        #expect(!prompt.contains("### app/globals.css"))
        #expect(!prompt.contains("### components/Header.tsx"))
    }

    @Test func thePromptLooksUpFilesNamedInTheRequest() async throws {
        let root = try temporaryDirectory()
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("Sources"),
            withIntermediateDirectories: true)
        try """
        struct HarnessRunner {
            func runCodeTurn() {
                print("turn")
            }
        }
        """.write(to: root.appendingPathComponent(
            "Sources/HarnessRunner.swift"), atomically: true, encoding: .utf8)
        try "struct Other {}\n".write(
            to: root.appendingPathComponent("Sources/Other.swift"),
            atomically: true, encoding: .utf8)

        let client = PromptCapturingInferenceClient()
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root))
        model.setWorkspace(root)
        model.promptText = "Where does runCodeTurn live in HarnessRunner.swift?"

        model.send()
        await waitUntil { !model.isRunning }

        let prompt = try #require(client.prompt)
        #expect(prompt.contains("Project files relevant to the request"))
        #expect(prompt.contains("Sources/HarnessRunner.swift"))
        #expect(prompt.contains("func runCodeTurn"))
        // Edits are always offered on a workspace turn, not only when the
        // request happens to contain an intent keyword.
        #expect(prompt.contains("finch-file"))
    }

    @Test func thePromptIncludesRelevantSourceFilesAndEditRules() async throws {
        let root = try temporaryDirectory()
        let components = root.appendingPathComponent("src/components")
        let pages = root.appendingPathComponent("src/pages")
        try FileManager.default.createDirectory(at: components,
                                                withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: pages,
                                                withIntermediateDirectories: true)
        try "<a class=\"btn\">Download App</a>\n<div class=\"icon\"></div>\n"
            .write(to: components.appendingPathComponent("Hero.astro"),
                   atomically: true, encoding: .utf8)
        try "---\nimport Hero from '../components/Hero.astro';\n---\n<Hero />\n"
            .write(to: pages.appendingPathComponent("index.astro"),
                   atomically: true, encoding: .utf8)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("dist"),
            withIntermediateDirectories: true)
        try "<!doctype html><a class=\"btn\">Download App</a>\n".write(
            to: root.appendingPathComponent("dist/index.html"),
            atomically: true, encoding: .utf8)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("harness"),
            withIntermediateDirectories: true)
        try "{\"finchMoE\":true}".write(
            to: root.appendingPathComponent("harness/config.json"),
            atomically: true, encoding: .utf8)

        let client = PromptCapturingInferenceClient()
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.maxContextTokens = 16_384
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root))
        model.setWorkspace(root)
        model.promptText = "remove the download button from the hero and keep it like \(root.path)/dist/index.html"

        model.send()
        await waitUntil { !model.isRunning }

        let prompt = try #require(client.prompt)
        #expect(prompt.contains("src/components/Hero.astro"))
        #expect(prompt.contains("Download App"))
        #expect(prompt.contains("src/pages/index.astro"))
        #expect(prompt.contains("dist/index.html"))
        #expect(prompt.contains("finch-run"))
        #expect(prompt.contains("preserve its existing layout"))
        #expect(!prompt.contains("harness/config.json"))
        #expect(!prompt.contains("ask the user to open that file"))
    }

    @Test func aLongPastedDocumentStillIncludesTheWorkspaceComponent() async throws {
        let root = try temporaryDirectory()
        let components = root.appendingPathComponent("components")
        try FileManager.default.createDirectory(
            at: components, withIntermediateDirectories: true)
        try """
        export default function FinchMOE() {
          return <section>Local Intelligence. Unleashed.</section>
        }
        """.write(to: components.appendingPathComponent("FinchMOE.tsx"),
                   atomically: true, encoding: .utf8)
        let out = root.appendingPathComponent("out")
        try FileManager.default.createDirectory(
            at: out, withIntermediateDirectories: true)
        try String(repeating: "<script>tsx finchmoe</script>", count: 400)
            .write(to: out.appendingPathComponent("index.html"),
                   atomically: true, encoding: .utf8)

        let client = PromptCapturingInferenceClient()
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.maxContextTokens = 131_072
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root))
        model.setWorkspace(root)
        let readme = "here is the readme from finchmoe: "
            + String(repeating: "FinchMoE streams experts from SSD. ", count: 1_600)
        model.promptText = readme

        model.send()
        await waitUntil { !model.isRunning }

        let prompt = try #require(client.prompt)
        #expect(prompt.contains("### components/FinchMOE.tsx"))
        #expect(prompt.contains("Local Intelligence. Unleashed."))
        #expect(!prompt.contains("### out/index.html"))
    }

    @Test func aVagueFollowUpUsesRecentTurnsToFindTheFile() async throws {
        let root = try temporaryDirectory()
        let components = root.appendingPathComponent("components")
        try FileManager.default.createDirectory(
            at: components, withIntermediateDirectories: true)
        try "export default function FinchMOE() { return <h1>Engine</h1> }\n"
            .write(to: components.appendingPathComponent("FinchMOE.tsx"),
                   atomically: true, encoding: .utf8)
        let out = root.appendingPathComponent("out")
        try FileManager.default.createDirectory(
            at: out, withIntermediateDirectories: true)
        try "<div>tsx</div>\n".write(
            to: out.appendingPathComponent("index.html"),
            atomically: true, encoding: .utf8)

        let client = PromptCapturingInferenceClient(
            response: "I will update components/FinchMOE.tsx next.")
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root))
        model.setWorkspace(root)

        model.promptText = "please update the website"
        model.send()
        await waitUntil { !model.isRunning }

        model.promptText = "where can i find that tsx file?"
        model.send()
        await waitUntil { !model.isRunning }

        let prompt = try #require(client.prompts.last)
        #expect(prompt.contains("### components/FinchMOE.tsx"))
        #expect(prompt.contains("function FinchMOE"))
        #expect(!prompt.contains("### out/index.html"))
    }

    @Test func codeRepliesUseTheLargerOutputBudget() async throws {
        let root = try temporaryDirectory()
        let client = PromptCapturingInferenceClient()
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root))
        model.setWorkspace(root)
        model.promptText = "Explain this project."

        model.send()
        await waitUntil { !model.isRunning }

        #expect(client.lastMaxNewTokens == CodeWorkspaceModel.replyTokenLimit)
        #expect(CodeWorkspaceModel.replyTokenLimit > 8_192)
    }

    @Test func aReplyStoppedAtTheOutputLimitIsMarkedAndCanContinue() async throws {
        let root = try temporaryDirectory()
        let client = PromptCapturingInferenceClient(
            responses: [
                "Here is the file:\n\n```finch-file path=index.html\n"
                    + "<!doctype html>\n<h1>Half",
                "</h1>\n```\nDone.",
            ],
            stopReasons: [.maxTokens, .endOfTurn])
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root),
            attachmentStore: CodeAttachmentStore(
                directory: root.appendingPathComponent("attachments")))
        model.setWorkspace(root)
        model.promptText = "Create a page."

        model.send()
        await waitUntil { !model.isRunning && !appModel.isAnyRunActive }

        #expect(model.messages.count == 2)
        #expect(model.messages[1].hitOutputLimit == true)
        #expect(model.pendingFileEdits.isEmpty,
                "an unclosed finch-file block is not a proposal")
        #expect(model.canContinueLastReply)

        model.continueLastReply()
        #expect(model.isRunning)
        await waitUntil { !model.isRunning && !appModel.isAnyRunActive }

        #expect(model.messages.count == 2,
                "Continue folds the continuation into the same reply")
        let reply = model.messages[1]
        #expect(reply.hitOutputLimit == false)
        #expect(reply.text.contains("Half"))
        #expect(reply.text.contains("</h1>"))
        #expect(model.pendingFileEdits.count == 1)
        #expect(model.pendingFileEdits.first?.edit.path == "index.html")
        #expect(model.pendingFileEdits.first?.edit.content.contains("Half") == true)
        #expect(model.pendingFileEdits.first?.edit.content.contains("</h1>") == true)
        let continuePrompt = try #require(client.prompts.last)
        #expect(continuePrompt.contains("Continue exactly where you left off."))
        let continueHistory = try #require(client.lastHistory)
        #expect(continueHistory.contains("Half"),
                "the truncated reply is replayed so the model can extend it")
    }

    @Test func binaryAssetsCannotBeWrittenAsText() async throws {
        let root = try temporaryDirectory()
        let client = FileEditInferenceClient(response: """
        ```finch-file path=public/asset/icon.png
        [binary file - moved from asset/icon.png]
        ```
        """)
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root))
        model.setWorkspace(root)
        model.promptText = "Move the icon into public."
        model.send()
        await waitUntil { !model.isRunning }

        #expect(model.pendingFileEdits.count == 1)
        #expect(model.pendingFileEdits.first?.validationError != nil)
        #expect(!model.canApplyFileEdits)
        model.applyPendingFileEdits()
        #expect(!FileManager.default.fileExists(
            atPath: root.appendingPathComponent("public/asset/icon.png").path))
    }

    @Test func finchCopyStagesAndCopiesAnExistingBinaryAsset() async throws {
        let root = try temporaryDirectory()
        let assetDir = root.appendingPathComponent("asset")
        try FileManager.default.createDirectory(at: assetDir,
                                                withIntermediateDirectories: true)
        let png: [UInt8] = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3]
        try Data(png).write(
            to: assetDir.appendingPathComponent("ziwei icon.jpg"))
        let client = FileEditInferenceClient(response: """
        Moving the icon.

        ```finch-copy
        from: asset/ziwei icon.jpg
        to: public/asset/ziwei-icon.jpg
        ```
        """)
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root))
        model.setWorkspace(root)
        model.promptText = "Move the icon into public."
        model.send()
        await waitUntil { !model.isRunning }

        #expect(model.pendingFileCopies.count == 1)
        #expect(model.pendingFileCopies.first?.validationError == nil)
        #expect(model.canApplyFileEdits)
        let destination = root.appendingPathComponent(
            "public/asset/ziwei-icon.jpg")
        #expect(!FileManager.default.fileExists(atPath: destination.path))

        model.applyPendingFileEdits()
        await waitUntil { !model.isApplyingFileEdits }
        #expect(model.pendingFileCopies.isEmpty)
        #expect(try Data(contentsOf: destination) == Data(png))
    }

    @Test func finchCopyRejectsPathsOutsideTheWorkspace() async throws {
        let root = try temporaryDirectory()
        let outside = try temporaryDirectory()
        try Data([1, 2, 3]).write(
            to: outside.appendingPathComponent("secret.bin"))
        let client = FileEditInferenceClient(response: """
        ```finch-copy
        from: ../\(outside.lastPathComponent)/secret.bin
        to: public/secret.bin
        ```
        """)
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root))
        model.setWorkspace(root)
        model.promptText = "Copy that file."
        model.send()
        await waitUntil { !model.isRunning }

        #expect(model.pendingFileCopies.count == 1)
        #expect(model.pendingFileCopies.first?.validationError != nil)
        #expect(!model.canApplyFileEdits)
    }

    @Test func approvedCommandRunsAndReturnsOutputToTheModel() async throws {
        let root = try temporaryDirectory()
        let client = PromptCapturingInferenceClient(
            responses: [
                "Let me check.\n\n```finch-run\nprintf 'hello-from-tool'\n```",
                "All done.",
            ],
            stopReasons: [.endOfTurn, .endOfTurn])
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root),
            commandDecider: { _, _ in .runOnce })
        model.setWorkspace(root)
        model.promptText = "check the repo"
        model.send()
        await waitUntil { !model.isRunning && !appModel.isAnyRunActive }

        #expect(model.messages.count == 4)
        #expect(model.messages[1].role == .assistant)
        #expect(model.messages[1].text.contains("finch-run"))
        let toolMessage = model.messages[2]
        #expect(toolMessage.role == .user)
        #expect(toolMessage.commandResults?.count == 1)
        #expect(toolMessage.commandResults?.first?.command
                == "printf 'hello-from-tool'")
        #expect(toolMessage.commandResults?.first?.passed == true)
        #expect(toolMessage.commandResults?.first?.output == "hello-from-tool")
        #expect(model.messages[3].text == "All done.")
        #expect(client.prompts.count == 2)
        let secondPrompt = client.prompts[1]
        #expect(secondPrompt.contains("Command results"))
        #expect(secondPrompt.contains("hello-from-tool"))
        #expect(secondPrompt.contains("finch-run"))
        let secondHistory = try #require(client.lastHistory)
        #expect(secondHistory.contains("check the repo"))
        #expect(secondHistory.contains("finch-run"))
    }

    @Test func approveInWorkspaceAutoApprovesLaterContainedCommands() async throws {
        let root = try temporaryDirectory()
        let client = PromptCapturingInferenceClient(
            responses: [
                """
                Running two commands.
                ```finch-run
                printf one
                ```
                ```finch-run
                printf two
                ```
                """,
                "Both finished.",
            ],
            stopReasons: [.endOfTurn, .endOfTurn])
        let recorder = CommandDeciderRecorder { _, _ in .runAndApproveWorkspace }
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root),
            commandDecider: { command, workspace in
                await recorder.decide(command, workspace)
            })
        model.setWorkspace(root)
        model.promptText = "run two commands"
        model.send()
        await waitUntil { !model.isRunning && !appModel.isAnyRunActive }

        #expect(recorder.commands.count == 1,
                "the second contained command should be auto-approved")
        #expect(model.messages.count == 4)
        let results = try #require(model.messages[2].commandResults)
        #expect(results.count == 2)
        #expect(results[0].output == "one")
        #expect(results[1].output == "two")
        #expect(results.allSatisfy { $0.passed })
        #expect(model.messages[3].text == "Both finished.")
    }

    @Test func skippedCommandsStopTheTurnWithoutCallingTheModelAgain() async throws {
        let root = try temporaryDirectory()
        let client = PromptCapturingInferenceClient(
            responses: [
                "```finch-run\nprintf nope\n```",
                "Should not be requested.",
            ])
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root),
            commandDecider: { _, _ in .skip })
        model.setWorkspace(root)
        model.promptText = "try a command"
        model.send()
        await waitUntil { !model.isRunning && !appModel.isAnyRunActive }

        #expect(client.prompts.count == 1)
        #expect(model.messages.count == 2)
        #expect(model.pendingCommand == nil)
    }

    @Test func pendingCommandWaitsForTheUserDecision() async throws {
        let root = try temporaryDirectory()
        let client = PromptCapturingInferenceClient(
            responses: [
                "```finch-run\ngit status --short\n```",
                "Finished.",
            ])
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root))
        model.setWorkspace(root)
        model.promptText = "check status"
        model.send()
        await waitUntil { model.pendingCommand != nil }

        let pending = try #require(model.pendingCommand)
        #expect(pending.command == "git status --short")
        #expect(pending.isWorkspaceContained)
        #expect(model.isRunning)
        model.resolveCommand(.skip)
        await waitUntil { !model.isRunning && !appModel.isAnyRunActive }
        #expect(model.pendingCommand == nil)
    }

    @Test func stagesAndAppliesProposedFiles() async throws {
        let root = try temporaryDirectory()
        let client = FileEditInferenceClient(response: """
        I will create the prototype page.

        ```finch-file path=index.html
        <!doctype html>
        <h1>Prototype</h1>
        ```
        """)
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root),
            attachmentStore: CodeAttachmentStore(
                directory: root.appendingPathComponent("attachments")))
        model.setWorkspace(root)
        await waitUntil { !model.children(of: "").isEmpty }

        model.promptText = "Create a prototype HTML site."
        model.send()
        await waitUntil { !model.isRunning }

        #expect(model.pendingFileEdits.count == 1)
        #expect(model.pendingFileEdits.first?.isNewFile == true)
        #expect(model.pendingFileEdits.first?.validationError == nil)
        let fileURL = root.appendingPathComponent("index.html")
        #expect(!FileManager.default.fileExists(atPath: fileURL.path))

        model.applyPendingFileEdits()
        await waitUntil {
            !model.isApplyingFileEdits
                && FileManager.default.fileExists(atPath: fileURL.path)
        }

        #expect(model.pendingFileEdits.isEmpty)
        #expect(model.selectedFilePath == "index.html")
        let text = try String(contentsOf: fileURL, encoding: .utf8)
        #expect(text.contains("<h1>Prototype</h1>"))
    }

    @Test func refusesATraversalPathProposedByTheModel() async throws {
        let root = try temporaryDirectory()
        let outside = try temporaryDirectory()
        let client = FileEditInferenceClient(response: """
        ```finch-file path=../escape.txt
        bad
        ```
        """)
        let appModel = AppModel(client: client)
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let model = CodeWorkspaceModel(
            appModel: appModel,
            store: CodeSessionStore(directory: root),
            attachmentStore: CodeAttachmentStore(
                directory: root.appendingPathComponent("attachments")))
        model.setWorkspace(root)
        await waitUntil { !model.children(of: "").isEmpty }

        model.promptText = "Create a file."
        model.send()
        await waitUntil { !model.isRunning }

        #expect(model.pendingFileEdits.count == 1)
        #expect(model.pendingFileEdits.first?.validationError != nil)
        model.applyPendingFileEdits()
        #expect(model.fileEditError != nil)
        #expect(!FileManager.default.fileExists(
            atPath: root.deletingLastPathComponent()
                .appendingPathComponent("escape.txt").path))
        #expect(!FileManager.default.fileExists(
            atPath: outside.appendingPathComponent("escape.txt").path))
    }

    @Test func aMissingModelCannotSend() throws {
        let appModel = AppModel(client: MockInferenceClient())
        let store = CodeSessionStore(directory: try temporaryDirectory())
        let model = CodeWorkspaceModel(appModel: appModel, store: store)
        model.promptText = "hello"

        #expect(!model.canSend)
    }

    private func makeModel() throws -> CodeWorkspaceModel {
        let root = try temporaryDirectory()
        let appModel = AppModel(client: MockInferenceClient(
            response: "an answer",
            tokenDelayNanos: 1))
        appModel.modelPathText = root.path
        appModel.loadState = .ready(modelDirectory: root, loadSeconds: 1)
        let store = CodeSessionStore(directory: root)
        return CodeWorkspaceModel(appModel: appModel, store: store)
    }

    private func waitUntil(
        _ condition: @MainActor () -> Bool
    ) async {
        for _ in 0..<400 where !condition() {
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
    }

    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("CodeWorkspaceModelTests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        return directory
    }
}

/// Reproduces the decode service's two text channels: throttled token deltas
/// plus a lossless transcript mailbox. The Code transcript must use the
/// mailbox for the final answer, not the last throttle window's text.
private final class MailboxInferenceClient: AppInferenceClient,
    AppInferenceTranscriptReporting, @unchecked Sendable {
    let generationTranscriptMailbox = GenerationTranscriptMailbox()

    func generate(_ request: AppGenerationRequest)
        -> AsyncThrowingStream<AppInferenceEvent, Error> {
        AsyncThrowingStream { continuation in
            Task { [self] in
                try? await Task.sleep(nanoseconds: 5_000_000)
                generationTranscriptMailbox.reset()
                generationTranscriptMailbox.append("Based on the code, ")
                continuation.yield(.token(AppTokenEvent(
                    index: 0, textDelta: "Based", elapsedDecodeSeconds: 0.1)))
                generationTranscriptMailbox.append("the answer is complete.")
                continuation.yield(.token(AppTokenEvent(
                    index: 1, textDelta: "", elapsedDecodeSeconds: 0.2)))
                continuation.yield(.finished(AppDiagnostics(
                    generatedTokens: 2,
                    stopReason: .endOfTurn,
                    promptTokenCount: 10,
                    cachedPromptTokens: 0,
                    prefillSeconds: 0.1,
                    timeToFirstTokenSeconds: 0.1,
                    decodeSeconds: 0.1,
                    tokensPerSecond: 20,
                    peakMemoryBytes: nil,
                    runtimeOptions: AppRuntimeOptions())))
                continuation.finish()
            }
        }
    }

    func cancel() {}
}

/// Returns a scripted answer containing file-edit blocks.
private final class FileEditInferenceClient: AppInferenceClient,
    @unchecked Sendable {
    let response: String

    init(response: String) {
        self.response = response
    }

    func generate(_ request: AppGenerationRequest)
        -> AsyncThrowingStream<AppInferenceEvent, Error> {
        AsyncThrowingStream { continuation in
            Task { [self] in
                try? await Task.sleep(nanoseconds: 5_000_000)
                continuation.yield(.token(AppTokenEvent(
                    index: 0, textDelta: response,
                    elapsedDecodeSeconds: 0.1)))
                continuation.yield(.finished(AppDiagnostics(
                    generatedTokens: 10,
                    stopReason: .endOfTurn,
                    promptTokenCount: 10,
                    cachedPromptTokens: 0,
                    prefillSeconds: 0.1,
                    timeToFirstTokenSeconds: 0.1,
                    decodeSeconds: 0.1,
                    tokensPerSecond: 100,
                    peakMemoryBytes: nil,
                    runtimeOptions: AppRuntimeOptions())))
                continuation.finish()
            }
        }
    }

    func cancel() {}
}

/// Records the prompt the Code model sends, so tests can assert that the
/// workspace snapshot is actually present (and that privacy-sensitive or
/// generated files stay out of it).
private final class PromptCapturingInferenceClient: AppInferenceClient,
    AppInferenceTranscriptReporting, @unchecked Sendable {
    let generationTranscriptMailbox = GenerationTranscriptMailbox()
    private let responses: [String]
    private let stopReasons: [AppStopReason]
    private let lock = NSLock()
    private var storedPrompts: [String] = []
    private var storedMaxNewTokens: [Int] = []
    private var storedHistoryTexts: [String] = []
    private var callIndex = 0

    init(response: String = "ok") {
        self.responses = [response]
        self.stopReasons = [.endOfTurn]
    }

    init(responses: [String], stopReasons: [AppStopReason] = []) {
        self.responses = responses
        self.stopReasons = stopReasons
    }

    var prompt: String? {
        lock.lock()
        defer { lock.unlock() }
        return storedPrompts.last
    }

    var prompts: [String] {
        lock.lock()
        defer { lock.unlock() }
        return storedPrompts
    }

    var lastMaxNewTokens: Int? {
        lock.lock()
        defer { lock.unlock() }
        return storedMaxNewTokens.last
    }

    var lastHistory: String? {
        lock.lock()
        defer { lock.unlock() }
        return storedHistoryTexts.last
    }

    func generate(_ request: AppGenerationRequest)
        -> AsyncThrowingStream<AppInferenceEvent, Error> {
        lock.lock()
        let index = callIndex
        callIndex += 1
        storedPrompts.append(request.prompt)
        storedMaxNewTokens.append(request.maxNewTokens)
        storedHistoryTexts.append(
            request.history.map(\.text).joined(separator: "\n"))
        lock.unlock()
        let response = responses[min(index, responses.count - 1)]
        let stop = stopReasons.indices.contains(index)
            ? stopReasons[index] : .endOfTurn
        return AsyncThrowingStream { continuation in
            Task { [self] in
                try? await Task.sleep(nanoseconds: 5_000_000)
                generationTranscriptMailbox.reset()
                generationTranscriptMailbox.append(response)
                continuation.yield(.token(AppTokenEvent(
                    index: 0, textDelta: response, elapsedDecodeSeconds: 0.1)))
                continuation.yield(.finished(AppDiagnostics(
                    generatedTokens: 1,
                    stopReason: stop,
                    promptTokenCount: 10,
                    cachedPromptTokens: 0,
                    prefillSeconds: 0.1,
                    timeToFirstTokenSeconds: 0.1,
                    decodeSeconds: 0.1,
                    tokensPerSecond: 10,
                    peakMemoryBytes: nil,
                    runtimeOptions: AppRuntimeOptions())))
                continuation.finish()
            }
        }
    }

    func cancel() {}
}

private final class CommandDeciderRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: [String] = []
    private let closure: @Sendable (String, URL) -> CodeCommandDecision

    init(decision: @escaping @Sendable (String, URL) -> CodeCommandDecision) {
        self.closure = decision
    }

    var commands: [String] {
        lock.lock()
        defer { lock.unlock() }
        return stored
    }

    private func record(_ command: String) {
        lock.lock()
        stored.append(command)
        lock.unlock()
    }

    func decide(_ command: String, _ workspace: URL) async -> CodeCommandDecision {
        record(command)
        return closure(command, workspace)
    }
}
