import Foundation
import FinchCodeHarness

/// What the human decided about a model-authored verify command. The two
/// auto-approve cases also set the policy for the rest of the run, so the
/// prompt does not return for every command.
public enum HarnessCommandDecision: Sendable, Equatable {
    /// Run this command once; ask again next time.
    case runOnce
    /// Do not run this command; ask again next time.
    case skip
    /// Run this command, then auto-approve later commands that the
    /// classifier says stay inside the workspace.
    case runAndApproveInWorkspace
    /// Run this command, then auto-approve every later command, including
    /// ones that touch paths or system tools outside the workspace.
    case runAndApproveAll
}

/// What the human chose when the run cannot continue without help.
public enum HarnessBlockedDecision: Sendable, Equatable {
    /// Reset the blocked tasks for another attempt and keep running.
    case retry
    /// Leave the state as-is and stop the run.
    case stop
}

/// The runner's only channel to a human. Gates and verify commands go
/// through it; tests use `AutoInteraction`, the CLI uses a console prompt.
public protocol HarnessInteraction: Sendable {
    /// Show the artifact behind a gate and ask whether to approve it.
    func approveGate(_ gate: HarnessGate, artifact: String) async -> Bool
    /// Confirm a model-authored command before it runs in the workspace.
    func confirmVerifyCommand(_ command: String,
                              taskID: String?) async -> HarnessCommandDecision
    /// Called after automatic recovery rounds are exhausted. The human can
    /// ask for another attempt or stop the run.
    func resolveBlockedTasks(reason: String,
                             tasks: [HarnessTaskCard]) async -> HarnessBlockedDecision
    /// Progress and warnings for the human watching the run.
    func note(_ message: String) async
}

public extension HarnessInteraction {
    /// Unattended interactions stop instead of looping forever.
    func resolveBlockedTasks(reason: String,
                             tasks: [HarnessTaskCard]) async -> HarnessBlockedDecision {
        .stop
    }
}

/// Approves every gate and (optionally) every command. Still records the
/// approvals in the project state, so an unattended run is auditable.
public struct AutoInteraction: HarnessInteraction {
    public let approveGates: Bool
    public let confirmCommands: Bool
    public let quiet: Bool

    public init(approveGates: Bool = true,
                confirmCommands: Bool = false,
                quiet: Bool = true) {
        self.approveGates = approveGates
        self.confirmCommands = confirmCommands
        self.quiet = quiet
    }

    public func approveGate(_ gate: HarnessGate, artifact: String) async -> Bool {
        approveGates
    }

    public func confirmVerifyCommand(_ command: String,
                                     taskID: String?) async -> HarnessCommandDecision {
        confirmCommands ? .runAndApproveAll : .skip
    }

    public func note(_ message: String) async {
        guard !quiet else { return }
        FileHandle.standardError.write(Data((message + "\n").utf8))
    }
}
