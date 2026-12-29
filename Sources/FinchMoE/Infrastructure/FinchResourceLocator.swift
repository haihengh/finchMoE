import Foundation

/// Finds resources in every layout Finch ships in:
///
/// - a packaged `.app`: `Contents/Resources/Metal/...`,
///   `Contents/Resources/finchmoe-app-icon.png`
/// - an Xcode-built app that copies SwiftPM resource bundles into
///   `Contents/Resources/<Package>_<Target>.bundle/...`
/// - a bare SwiftPM executable: `<build-dir>/<Package>_<Target>.bundle/...`
///
/// SwiftPM's older generated `Bundle.module` accessor only looks beside
/// `Bundle.main.bundleURL`, which for an `.app` is the bundle root. `codesign`
/// refuses to seal contents at the bundle root ("unsealed contents present in
/// the bundle root"), so a distributable app keeps resources under
/// `Contents/Resources` and resolves them here instead.
public enum FinchResourceLocator {
    public static func url(
        forResource name: String,
        withExtension ext: String,
        subdirectory: String? = nil,
        bundleName: String
    ) -> URL? {
        let fileName = "\(name).\(ext)"
        let relativePath = subdirectory.map { "\($0)/\(fileName)" } ?? fileName
        let fileManager = FileManager.default

        var roots: [URL] = []
        if let resources = Bundle.main.resourceURL {
            roots.append(resources)
        }
        roots.append(Bundle.main.bundleURL)
        if let executable = Bundle.main.executableURL {
            roots.append(executable.deletingLastPathComponent())
        }

        for root in roots {
            // Unbundled resources (Contents/Resources/Metal/...).
            let direct = root.appendingPathComponent(relativePath)
            if fileManager.fileExists(atPath: direct.path) {
                return direct
            }
            // SwiftPM resource bundle:
            //   older SwiftPM:    <bundle>/Metal/...
            //   Xcode/new Swift:  <bundle>/Contents/Resources/Metal/...
            let bundleRoot = root.appendingPathComponent(bundleName,
                                                         isDirectory: true)
            for bundledRoot in [
                bundleRoot,
                bundleRoot.appendingPathComponent("Contents/Resources",
                                                  isDirectory: true),
            ] {
                let bundled = bundledRoot.appendingPathComponent(relativePath)
                if fileManager.fileExists(atPath: bundled.path) {
                    return bundled
                }
            }
        }

        #if DEBUG
        // Dev/test builds still use SwiftPM's accessor as a last resort; its
        // generated fallback points at the build directory. It is deliberately
        // excluded from release: in a packaged app both of its paths are
        // absent and accessing it would trap.
        return Bundle.module.url(forResource: name, withExtension: ext,
                                 subdirectory: subdirectory)
        #else
        return nil
        #endif
    }
}
