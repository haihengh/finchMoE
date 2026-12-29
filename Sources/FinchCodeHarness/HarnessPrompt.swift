import Foundation

/// One file shown to a step. The caller is responsible for choosing the
/// smallest useful excerpt; the builder only measures and enforces.
public struct HarnessExcerpt: Sendable, Equatable {
    public var path: String
    public var content: String

    public init(path: String, content: String) {
        self.path = path
        self.content = content
    }
}

/// The input budget for one step. `maxPromptTokens` is the prompt only; the
/// response is reserved separately by the runner's generation settings.
public struct HarnessPromptBudget: Sendable, Equatable {
    public var maxPromptTokens: Int

    public init(maxPromptTokens: Int = 3_072) {
        self.maxPromptTokens = maxPromptTokens
    }
}

/// A step's prompt split into the part that is identical for every step of a
/// role in a project (the stable prefix: system prompt, output contract,
/// brief, conventions) and the part that changes (state, task, files,
/// instruction). The split is the engine's prefix-reuse opportunity: a phase
/// writes the prefix once, and each subsequent step only prefills the small
/// volatile suffix.
public struct HarnessPrompt: Sendable, Equatable {
    public let stablePrefix: String
    public let volatile: String
    public let estimatedTokens: Int

    public var text: String { stablePrefix + volatile }

    public init(stablePrefix: String, volatile: String, estimatedTokens: Int) {
        self.stablePrefix = stablePrefix
        self.volatile = volatile
        self.estimatedTokens = estimatedTokens
    }
}

public enum HarnessPromptError: Error, Equatable, CustomStringConvertible {
    case overBudget(estimated: Int, limit: Int)
    case excerptTooLarge(path: String, estimated: Int, limit: Int)
    case taskBudgetExceedsLimit(taskID: String, taskTokens: Int, limit: Int)
    case emptyExcerptPath

    public var description: String {
        switch self {
        case .overBudget(let estimated, let limit):
            return "prompt is ~\(estimated) tokens, over the \(limit)-token budget"
        case .excerptTooLarge(let path, let estimated, let limit):
            return "excerpt '\(path)' is ~\(estimated) tokens, over the \(limit)-token per-file limit"
        case .taskBudgetExceedsLimit(let id, let taskTokens, let limit):
            return "task \(id) asks for \(taskTokens) tokens, over the \(limit)-token budget"
        case .emptyExcerptPath:
            return "an excerpt has an empty path"
        }
    }
}

public struct HarnessPromptBuilder: Sendable {
    /// A deliberately cheap estimate (default four characters per token).
    /// The real tokenizer lives in the engine/server; the harness only needs
    /// a conservative bound to keep steps small.
    public var charactersPerToken: Double

    public init(charactersPerToken: Double = 4) {
        self.charactersPerToken = max(charactersPerToken, 1)
    }

    public func estimate(_ text: String) -> Int {
        Int((Double(text.count) / charactersPerToken).rounded(.up))
    }

    public func build(profile: HarnessRoleProfile,
                      projectBrief: String,
                      conventions: String,
                      stageContext: String,
                      task: HarnessTaskCard?,
                      excerpts: [HarnessExcerpt],
                      instruction: String,
                      budget: HarnessPromptBudget) throws -> HarnessPrompt {
        if let task, task.contextBudgetTokens > budget.maxPromptTokens {
            throw HarnessPromptError.taskBudgetExceedsLimit(
                taskID: task.id,
                taskTokens: task.contextBudgetTokens,
                limit: budget.maxPromptTokens)
        }

        // Stable: byte-identical for every step of this role in this project.
        let stablePrefix = [
            "## Role",
            profile.systemPrompt,
            "",
            "## Output contract",
            profile.outputContract,
            "",
            "## Project brief",
            projectBrief,
            "",
            "## Conventions",
            conventions,
            "",
        ].joined(separator: "\n")

        var volatile = ["## Current state", stageContext, ""]
        if let task {
            volatile.append("## Task card")
            volatile.append(task.promptText())
            volatile.append("")
        }
        if !excerpts.isEmpty {
            volatile.append("## Files")
            let perFileLimit = max(128, budget.maxPromptTokens * 3 / 5)
            for excerpt in excerpts {
                guard !excerpt.path.isEmpty else {
                    throw HarnessPromptError.emptyExcerptPath
                }
                let estimated = estimate(excerpt.content)
                guard estimated <= perFileLimit else {
                    throw HarnessPromptError.excerptTooLarge(
                        path: excerpt.path,
                        estimated: estimated,
                        limit: perFileLimit)
                }
                volatile.append("### \(excerpt.path)")
                volatile.append("```")
                volatile.append(excerpt.content)
                volatile.append("```")
                volatile.append("")
            }
        }
        volatile.append("## Instruction")
        volatile.append(instruction)

        let volatileText = volatile.joined(separator: "\n")
        let total = estimate(stablePrefix) + estimate(volatileText)
        guard total <= budget.maxPromptTokens else {
            throw HarnessPromptError.overBudget(
                estimated: total, limit: budget.maxPromptTokens)
        }
        return HarnessPrompt(stablePrefix: stablePrefix,
                             volatile: volatileText,
                             estimatedTokens: total)
    }
}
