#if canImport(UIKit)
import UIKit
#endif
import Foundation
import FinchMoE

/// Load-time caps a *device* (iPhone or iPad) applies to the largest vision
/// models, as opposed to a Mac.
///
/// Qwen 3.8 keeps ~3.9 GB of resident weights, and its vision payload adds a
/// ~0.9 GB BF16 tower. On an iPhone whose jetsam ceiling is around 6 GB, the
/// desktop defaults — 16 expert-cache slots and up to 64K context — leave no
/// room for the tower once the KV cache and prefill scratch are allocated.
/// The app therefore runs the 3.8 vision rows with a smaller budget while
/// leaving the user's persisted (shared) settings untouched.
///
/// Qwen 4-35B-A3B rows take the same cap: `ArchConfig.isQwen3_8` includes the
/// qwen4 family (the engine routes Qwen4 through the 3.8 stack), its vision
/// tower is the same class of payload, and its top-8 routing fits the ten
/// slots the cap allows.
public enum AppModelMemoryBudget {
    public struct Cap: Equatable, Sendable {
        public let expertCacheSlots: Int
        public let contextTokens: Int
        public let prefillChunkTokens: Int

        public init(expertCacheSlots: Int,
                    contextTokens: Int,
                    prefillChunkTokens: Int) {
            self.expertCacheSlots = expertCacheSlots
            self.contextTokens = contextTokens
            self.prefillChunkTokens = prefillChunkTokens
        }
    }

    /// Whether this process is running under a jetsam ceiling, which is to
    /// say on an iPhone or an iPad rather than on a Mac.
    ///
    /// This used to be `#if canImport(UIKit)`, which made the *build* decide a
    /// *runtime* fact. A name saying "phone" is what invited that proxy, and
    /// the proxy was wrong in both directions at once: it handed iPad the
    /// iPhone's numbers (an iPad imports UIKit too), and `isPhone` was the
    /// default argument to `cap(for:)`, so any non-UIKit host — a test
    /// harness, a CLI — silently skipped the cap and the OOM risk that comes
    /// with skipping it. The idiom is the fact, so read it at runtime.
    ///
    /// The cap itself stays the iPhone's, priced for a ~6 GB ceiling: the
    /// iPad's is higher but unmeasured here, and a cap that is too tight only
    /// costs prefill speed while one that is too loose gets the process killed
    /// mid-generation. `AppMemorySampler.memoryLimitBytes` reports the ceiling
    /// a given device actually grants, which is the number a pad tier would be
    /// priced from.
    public static var runsUnderAJetsamCeiling: Bool {
        #if canImport(UIKit)
        switch UIDevice.current.userInterfaceIdiom {
        case .phone, .pad: return true
        default:
            // `.tv`, `.watch`, `.vision`, `.unspecified`. None of them run
            // this app today, but every one of them is still a jetsam-managed
            // device, so returning true keeps an unexpected idiom from opting
            // into desktop-sized caches and getting killed mid-generation.
            return true
        }
        #else
        // A Mac has no jetsam ceiling. This is also what a non-GUI host sees,
        // so the name describes the risk rather than the hardware.
        return false
        #endif
    }

    /// The PLE resident row cache's per-device default, in rows (Phase 4).
    ///
    /// The cache keeps raw on-disk n-gram rows in RAM so repeated 3-grams
    /// decode without touching the drive. A row is 80 B in Qwen4's int4 PLE
    /// (128-wide, g32) and 320 B in a raw-BF16 3.8 table, so the Mac default
    /// of 65,536 rows is ~5–21 MB. That is the measured value: the whole
    /// traced working set (~35K unique rows) fits, and the 32K prefill's
    /// gather fell 32.7 → 3.0 s. Raising it to 131,072 measured no further
    /// wall gain at 32K, so the Mac value stays put.
    ///
    /// A jetsam-managed device gets a quarter of that (~1–5 MB). The cap that
    /// matters there is the process-kill ceiling, and a tighter cache only
    /// costs PLE gather time — the same trade the expert-slot and chunk caps
    /// make. Unlike those caps this is a default for *every* model with a
    /// PLE (the 3.8 text rows as well as the capped vision rows), because the
    /// cache is a fixed row count regardless of model size.
    public static func pleCacheRows(
        underJetsam: Bool = Self.runsUnderAJetsamCeiling
    ) -> Int {
        underJetsam ? 16_384 : 65_536
    }

    /// The cross-layer expert ring (Phase 5) as a device default. Its two
    /// segments cost 2× the layer file (~866 MB on a 35B, ~2.7 GB on the
    /// 125B), resident. On a Mac with room it is the measured faster prefill;
    /// under a jetsam ceiling the segments are app memory counted against the
    /// footprint, so it stays off there.
    public static func prefillRing(
        physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory,
        underJetsam: Bool = Self.runsUnderAJetsamCeiling
    ) -> Bool {
        !underJetsam && physicalMemory >= 16 << 30
    }

    /// Ten slots is the lowest the 3.8 decoder can use: it routes to ten
    /// experts per token, and a layer's cache must hold at least top-k.
    /// That still cuts the cache from ~1.2 GB at 16 to ~0.74 GB. A 4K context
    /// keeps KV near 0.1 GB, and a 128-token chunk halves the prefill scratch
    /// of the 256 setting. The remaining headroom is what lets the vision
    /// tower and its activations fit.
    public static func cap(for descriptor: AppModelInstallDescriptor,
                           underJetsam: Bool = Self.runsUnderAJetsamCeiling) -> Cap? {
        guard underJetsam,
              descriptor.requiresVision,
              descriptor.architecture.isQwen3_8 else { return nil }
        return Cap(expertCacheSlots: 10,
                   contextTokens: AppContextLengthOption.fourK.tokens,
                   prefillChunkTokens: 128)
    }
}
