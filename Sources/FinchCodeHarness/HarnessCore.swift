import Foundation

/// A role's default *tier* hint: where it would run in a two-model setup. It
/// is only a shortcut for provisioning (see `twoTier` in the model registry);
/// an explicit per-role assignment always wins. The scheduler routes on the
/// assigned profile, not on this class.
public enum HarnessModelClass: String, Codable, CaseIterable, Sendable {
    /// The larger model: planning, concept work, review, orchestration.
    case large
    /// The smaller model: implementation and mechanical edits.
    case small
    /// No model runs: verification commands and human gates.
    case none
}

/// The jobs the workflow separates. The names are the user-facing vocabulary;
/// `modelClass` is where each runs, and `contextBudgetTokens` is the prompt
/// budget (input, excluding the response) the role is allowed to spend.
public enum HarnessRole: String, Codable, CaseIterable, Sendable {
    /// Chooses the next action when the deterministic flow cannot: re-scoping
    /// after repeated failures, splitting a task, or intervening at a gate.
    case orchestrator
    /// Drafts the concept: options, trade-offs, and a recommendation.
    case drafter
    /// Turns the chosen concept into a plan and small task cards.
    case planner
    /// Implements one task card and reports the files it changed.
    case coder
    /// Reviews implemented work against the task's acceptance criteria.
    case reviewer
    /// Runs commands and records their outcome. No model is involved.
    case verifier

    public var modelClass: HarnessModelClass {
        switch self {
        case .verifier: return .none
        case .coder: return .small
        case .orchestrator, .drafter, .planner, .reviewer: return .large
        }
    }

    public var displayName: String {
        switch self {
        case .orchestrator: return "Orchestrator"
        case .drafter: return "Drafter"
        case .planner: return "Planner"
        case .coder: return "Coder"
        case .reviewer: return "Reviewer"
        case .verifier: return "Verifier"
        }
    }
}

/// A role's fixed instructions and constraints. The system prompt plus the
/// project brief and conventions form the *stable prefix* of every request
/// for the role, which is what makes the engine's prefix reuse profitable:
/// the prefix is written once and resumed for every step in the phase.
public struct HarnessRoleProfile: Codable, Sendable, Equatable {
    public var role: HarnessRole
    public var contextBudgetTokens: Int
    /// One-line description of the response contract. It is part of the
    /// stable prefix, so it must not mention the current task.
    public var outputContract: String
    public var systemPrompt: String

    public init(role: HarnessRole,
                contextBudgetTokens: Int,
                outputContract: String,
                systemPrompt: String) {
        self.role = role
        self.contextBudgetTokens = contextBudgetTokens
        self.outputContract = outputContract
        self.systemPrompt = systemPrompt
    }
}

public enum HarnessRoleProfiles {
    /// The shipped profiles. Budgets are input tokens, not context windows:
    /// the engine is slow at both prefill and decode, so every role is kept
    /// on a short leash and the coder gets the smallest one.
    public static let defaults: [HarnessRole: HarnessRoleProfile] = [
        .orchestrator: HarnessRoleProfile(
            role: .orchestrator,
            contextBudgetTokens: 1_536,
            outputContract: """
            Reply with a single JSON object:
            {"action": "continue" | "requeue" | "splitTask" | "addTask" | "stop",
             "taskID": string?, "reason": string, "task": TaskCardSeed?}
            No prose outside the JSON.
            """,
            systemPrompt: """
            You are the orchestrator of a staged software project that runs on
            a small local model. You do not write code. You see a compact state
            summary and choose the single next action: continue the current
            flow, requeue a failing task with a narrower scope, split a task
            that is too large for one context, add a missing task, or stop and
            ask the human. Prefer the smallest intervention that unblocks the
            flow. Tasks must be small enough for a 4K-token coder context.
            """),
        .drafter: HarnessRoleProfile(
            role: .drafter,
            contextBudgetTokens: 3_072,
            outputContract: """
            Follow the output format given in the Instruction section.
            Reply in Markdown only; no preamble, no JSON.
            """,
            systemPrompt: """
            You are the drafter of a software project. You write short,
            concrete documents: a vision, a concept with options and a
            recommendation, and a release note. The instruction for each step
            names the exact sections to use. The plan stage will turn the
            chosen option into small implementation tasks, so every option
            must be implementable in small, independently verifiable steps.
            """),
        .planner: HarnessRoleProfile(
            role: .planner,
            contextBudgetTokens: 3_584,
            outputContract: """
            Reply with a single JSON object:
            {"plan": string, "tasks": [TaskCardSeed, ...]}
            A TaskCardSeed is
            {"id":"0001","title":string,"goal":string,"files":[string],
             "acceptance":[string],"verifyCommand":string?,
             "contextBudgetTokens":int,"maxAttempts":int,"dependsOn":[string]}
            Use four-digit ids in dependency order. contextBudgetTokens must be
            an integer from 1024 to 3072 (use 2048 unless the task needs more);
            maxAttempts must be at least 1 (use 2). Every task must change at
            least one file; do not add tasks that only run checks, because each
            task's acceptance criteria and verify command already cover that.
            Each task's files list must include every file that must change
            for its verify command to pass. If the verify inspects built
            output (for example `grep dist/index.html`), list the page that
            renders the component. When grepping built output, search the
            whole output directory (`grep -rq 'needle' dist/`); do not assume
            a CSS rule or script is inlined into dist/index.html.
            No prose outside the JSON.
            """,
            systemPrompt: """
            You are the planner of a software project that will be implemented
            one small task at a time by a slower local model. Turn the chosen
            concept into a plan and a list of task cards. Every task must be
            independently reviewable: one file (or one tight change), explicit
            acceptance criteria, and a verify command where a build or test can
            check it. Keep each task's context budget at 2,048 tokens by
            default (never below 1,024 or above 3,072). Order the tasks so
            dependencies are approved before dependents run. Every task must
            change files; do not spend a task on running checks alone.
            A component task must also list the page that imports the
            component whenever its verify inspects the built page; otherwise
            no edit the coder is allowed to make can satisfy the verify.
            Verifies that inspect built output must search the whole output
            directory: a bundled stylesheet or script does not appear in
            dist/index.html.
            The harness installs Node dependencies before a task's verify, so
            do not spend a task on `npm install` alone. When a task adds a
            dependency, list package.json among its files and give it a build
            or test verify; the harness will install the new dependency before
            that verify runs.
            Acceptance criteria must be checkable by the task's verify
            command; do not demand byte-level formatting the verify command
            does not check (a written text file normally ends with a newline).
            """),
        .coder: HarnessRoleProfile(
            role: .coder,
            contextBudgetTokens: 3_072,
            outputContract: """
            Reply with one or more finch-file blocks, the complete new contents
            of each file. The opening fence's info string is `finch-file`
            followed by the workspace-relative path, for example:

            ```finch-file src/hello.txt
            hello
            ```

            Change only the task's listed files. Do not use an ordinary code
            fence: a fence that starts with neither `finch-file` nor
            `finch-run` is ignored. A
            written text file always ends with a newline. If the task cannot be
            done, or asks for content the finch-file format cannot express,
            reply with a single line starting `BLOCKED:` and the reason. If the
            task's verify cannot pass without changing a file the task does not
            list, reply `BLOCKED:` naming that file instead of editing
            unrelated files.

            If the previous attempt failed because of the environment (a
            missing command or module, or an incompatible package version),
            you may also reply with one or more `finch-run` blocks. Each block
            is one shell command run in the workspace root after your file
            edits and before the verify; the harness asks the human before
            running it. Use the fewest commands that fix the environment, for
            example:

            ```finch-run
            npm install
            ```

            Do not use finch-run to edit files the task did not list; use
            finch-file for those. finch-run is only for install/upgrade or
            other environment-changing commands: never use it for cat, ls,
            find, grep, or other inspection, because you cannot see command
            output. You must still include the finch-file blocks for the
            task's files; finch-run never replaces the implementation. No
            prose outside the fences.
            """,
            systemPrompt: """
            You are the coder. You implement exactly one task card. You see the
            task, the project conventions, and the current contents of the files
            the task lists. Produce complete file contents, not diffs, inside
            finch-file blocks. Do not invent files the task did not list, do not
            add dependencies the task does not call for, and do not change
            unrelated code. Keep the change as small as the acceptance criteria
            allow. If review feedback or a previous verify failure is shown,
            address it directly. The harness installs Node dependencies before
            verify; if a verify still fails on a missing command, missing
            module, or package version, repair the environment with a bounded
            finch-run install/upgrade command on
            the retry instead of changing unrelated source files.
            """),
        .reviewer: HarnessRoleProfile(
            role: .reviewer,
            contextBudgetTokens: 3_072,
            outputContract: """
            Reply with a single JSON object:
            {"verdicts":[{"taskID":string,"verdict":"approve"|"revise",
                          "notes":string}], "summary": string}
            No prose outside the JSON.
            """,
            systemPrompt: """
            You are the reviewer. For each task you see its acceptance criteria
            and the diff of what was implemented. Decide approve or revise.
            The task's verify command is the authoritative check: when it passed
            and the change is within the task's files, approve. Do not request
            revisions for formatting or style the verify command accepts; a
            written text file normally ends with a newline. Revise only for a
            demonstrated failure of an acceptance criterion or a change outside
            the task's scope. Never approve work outside the task's scope. Be
            terse.
            """),
        .verifier: HarnessRoleProfile(
            role: .verifier,
            contextBudgetTokens: 512,
            outputContract: "No model call. Record command, exit status, and the output tail.",
            systemPrompt: """
            The verifier runs the task's verify command, or the project's full
            check, inside the workspace and records the result. It does not ask
            a model to predict the outcome.
            """),
    ]

    public static func profile(for role: HarnessRole) -> HarnessRoleProfile {
        defaults[role] ?? HarnessRoleProfile(
            role: role,
            contextBudgetTokens: 2_048,
            outputContract: "Reply concisely.",
            systemPrompt: "You are a stage of a staged software project.")
    }
}
