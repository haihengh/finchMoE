import SwiftUI

/// The light/dark appearance both apps offer.
///
/// The views themselves draw entirely with system colors (via
/// `FinchPlatformColors`), which adapt to the active color scheme on their
/// own; this setting only decides which scheme the app runs in. The shells
/// (Mac window, iPhone and iPad roots) read the persisted choice and apply
/// it with `.preferredColorScheme`.
public enum FinchAppearance: String, CaseIterable, Identifiable, Sendable {
    case system
    case light
    case dark

    /// The `UserDefaults` key shared by the picker and the app shells.
    public static let storageKey = "finch.appearance"

    public static let `default`: FinchAppearance = .system

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .system: return "System"
        case .light: return "Light"
        case .dark: return "Dark"
        }
    }

    public var systemImage: String {
        switch self {
        case .system: return "circle.lefthalf.filled"
        case .light: return "sun.max"
        case .dark: return "moon.stars"
        }
    }

    /// The color scheme this choice imposes, or nil to follow the system.
    public var colorScheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .light: return .light
        case .dark: return .dark
        }
    }
}
