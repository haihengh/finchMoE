import Foundation
@testable import FinchCodeHarness

enum HarnessFixtures {
    static func task(_ id: String,
                     dependsOn: [String] = [],
                     status: HarnessTaskStatus = .pending,
                     budget: Int = 1_024,
                     attempts: Int = 0,
                     maxAttempts: Int = 2,
                     verify: String? = "swift build") -> HarnessTaskCard {
        HarnessTaskCard(
            id: id,
            title: "Task \(id)",
            goal: "Do the \(id) work",
            files: ["Sources/App/File\(id).swift"],
            acceptance: ["The \(id) check passes"],
            verifyCommand: verify,
            contextBudgetTokens: budget,
            maxAttempts: maxAttempts,
            dependsOn: dependsOn,
            status: status,
            attempts: attempts)
    }

    static func artifact(_ kind: HarnessArtifactKind,
                         path: String? = nil,
                         createdAt: Date = Date()) -> HarnessArtifactRecord {
        HarnessArtifactRecord(
            kind: kind,
            relativePath: path ?? "\(kind.directory)/artifact.md",
            createdAt: createdAt)
    }

    static func registry() -> HarnessModelRegistry {
        HarnessModelRegistry.twoTier(
            large: .local(id: "large",
                          directory: URL(fileURLWithPath: "/models/large"),
                          maxContextTokens: 32_768),
            small: .local(id: "small",
                          directory: URL(fileURLWithPath: "/models/small"),
                          maxContextTokens: 8_192))
    }

    static func project(stage: HarnessStage = .implementation,
                        tasks: [HarnessTaskCard] = [],
                        gates: Set<HarnessGate> = [.vision, .conceptChoice, .plan],
                        artifacts: [HarnessArtifactKind] = [.vision, .concept],
                        verificationPassed: Bool = false,
                        models: HarnessModelRegistry = HarnessFixtures.registry(),
                        date: Date = Date()) -> HarnessProject {
        HarnessProject(
            name: "Fixture",
            stage: stage,
            tasks: tasks,
            approvedGates: gates,
            artifacts: artifacts.map { artifact($0, createdAt: date) },
            models: models,
            verificationPassed: verificationPassed,
            createdAt: date,
            updatedAt: date)
    }
}
