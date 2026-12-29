import Foundation

/// The model the app should reopen with, persisted independently of the
/// per-model settings file. The settings file lives beside the model, so it
/// cannot describe which model was chosen; this small store does.
public struct AppModelSelectionSnapshot: Equatable, Sendable {
    public var path: String
    public var choice: AppModelChoice?
    /// User-selected download root. nil means the app's default model folder.
    public var customDownloadRoot: String?
    /// True when the user pointed the app at an existing `.finch` directory
    /// rather than a preset's download destination.
    public var isLocal: Bool

    public init(path: String,
                choice: AppModelChoice?,
                customDownloadRoot: String?,
                isLocal: Bool) {
        self.path = path
        self.choice = choice
        self.customDownloadRoot = customDownloadRoot
        self.isLocal = isLocal
    }
}

public enum AppModelSelectionStore {
    private static let pathKey = "finch.model.path"
    private static let choiceKey = "finch.model.choice"
    private static let customRootKey = "finch.model.download-root"
    private static let isLocalKey = "finch.model.is-local"

    public static func load(
        defaults: UserDefaults = .standard
    ) -> AppModelSelectionSnapshot? {
        guard let path = defaults.string(forKey: pathKey), !path.isEmpty else {
            return nil
        }
        let choice = defaults.string(forKey: choiceKey)
            .flatMap(AppModelChoice.init(rawValue:))
        return AppModelSelectionSnapshot(
            path: path,
            choice: choice,
            customDownloadRoot: defaults.string(forKey: customRootKey),
            isLocal: defaults.bool(forKey: isLocalKey))
    }

    public static func save(
        _ selection: AppModelSelectionSnapshot?,
        defaults: UserDefaults = .standard
    ) {
        guard let selection else {
            defaults.removeObject(forKey: pathKey)
            defaults.removeObject(forKey: choiceKey)
            defaults.removeObject(forKey: customRootKey)
            defaults.removeObject(forKey: isLocalKey)
            return
        }
        defaults.set(selection.path, forKey: pathKey)
        if let choice = selection.choice {
            defaults.set(choice.rawValue, forKey: choiceKey)
        } else {
            defaults.removeObject(forKey: choiceKey)
        }
        if let root = selection.customDownloadRoot {
            defaults.set(root, forKey: customRootKey)
        } else {
            defaults.removeObject(forKey: customRootKey)
        }
        defaults.set(selection.isLocal, forKey: isLocalKey)
    }
}
