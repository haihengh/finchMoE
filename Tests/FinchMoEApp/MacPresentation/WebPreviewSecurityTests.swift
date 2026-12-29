import Testing
@testable import FinchMoEMacPresentation

/// Shape checks on the lockdown's content rule list. The live behavior —
/// scripts run, the main document paints, navigations are refused — needs a
/// real WebKit content process, which cannot start in the bare test runner
/// (WebKit's initialization traps there, the same reason the app gates the
/// live preview on the bundle identifier). That behavior is verified from
/// the packaged app via the snapshot harness's `--snapshot-web` mode, which
/// renders a page through the production configuration and captures its
/// composited pixels.
@Suite struct WebPreviewSecurityTests {

    @Test func ruleListAllowsOnlyThePublishedCDNs() {
        let source = WebPreviewSecurity.ruleListSource
        for host in WebPreviewSecurity.allowedHosts {
            #expect(source.contains(host.replacingOccurrences(of: ".", with: "\\.")))
        }
        // Everything else is blocked by the catch-all first rule.
        #expect(source.contains("\"url-filter\": \".*\""))
        // The main document is never blocked by the resource rule: the
        // `document` resource type must stay off the trigger, or the
        // preview would paint a blank page.
        #expect(!source.contains("\"document\""))
    }

    @Test func ruleListLeavesDataURIsUntouched() {
        // Inline data: images/fonts are how a single-file page stays
        // self-contained; they must survive the block.
        #expect(WebPreviewSecurity.ruleListSource.contains("\"url-filter\": \"^data:.*\""))
    }
}
