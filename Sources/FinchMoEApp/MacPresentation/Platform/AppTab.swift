import Foundation

/// The app's top-level modes, shared by the Mac window and the iOS shells.
/// Chat stays the default; Code and Settings are one tap away.
public enum AppTab: String, CaseIterable, Identifiable, Equatable, Sendable {
    case chat
    case code
    case harness
    case settings

    public var id: String { rawValue }

    /// The staged coding harness is a Mac feature for now; the iOS shells
    /// filter this tab out rather than showing an empty workspace.
    public var isMacOnly: Bool { self == .harness }

    public var title: String {
        switch self {
        case .chat: return "Chat"
        case .code: return "Code"
        case .harness: return "Harness"
        case .settings: return "Settings"
        }
    }

    public var systemImage: String {
        switch self {
        case .chat: return "bubble.left.and.bubble.right"
        case .code: return "chevron.left.forwardslash.chevron.right"
        case .harness: return "hammer"
        case .settings: return "gearshape"
        }
    }
}
