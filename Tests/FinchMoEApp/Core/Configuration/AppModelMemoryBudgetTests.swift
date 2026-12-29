import Testing
@testable import FinchMoEAppCore

@Suite struct AppModelMemoryBudgetTests {
    /// The single cap covers iPhone *and* iPad — `underJetsam:` is the fact
    /// that matters, not which of the two it is, because the iPad's ceiling
    /// has not been measured from inside the app yet. Raising it for pad is a
    /// pricing decision to make from `AppMemorySampler.memoryLimitBytes`
    /// readings, not a branch to add here.
    @Test func deviceCapsTheLargestVisionModel() throws {
        let cap = try #require(AppModelMemoryBudget.cap(
            for: .qwen3_8_abliterated_2bit_vision, underJetsam: true))
        #expect(cap.expertCacheSlots == 10)
        #expect(cap.contextTokens == 4_096)
        #expect(cap.prefillChunkTokens == 128)
        // The cap is only useful if each value is one the engine accepts.
        #expect(AppRuntimeOptions.allowedSlotCounts.contains(cap.expertCacheSlots))
        #expect(AppRuntimeOptions.allowedPrefillChunkTokens.contains(
            cap.prefillChunkTokens))
        #expect(AppContextLengthOption.allCases.contains {
            $0.tokens == cap.contextTokens
        })
        let runtime = try AppRuntimeOptions(expertCacheSlots: cap.expertCacheSlots)
            .resolvedRuntimeConfiguration(forceLogitsHead: false)
        #expect(runtime.prefillTilesFitSlots(cap.expertCacheSlots))
    }

    /// The PLE row cache is the one budget value that applies to text rows
    /// too: the 3.8 text installs have a PLE and would otherwise inherit the
    /// desktop 21 MB on a jetsam-managed phone. A quarter of the measured Mac
    /// capacity costs only gather time.
    @Test func pleCacheRowsFollowTheDeviceBudget() {
        #expect(AppModelMemoryBudget.pleCacheRows(underJetsam: false) == 65_536)
        #expect(AppModelMemoryBudget.pleCacheRows(underJetsam: true) == 16_384)
        // The app's default option is the budget's value, so a non-capped
        // PLE model cannot silently keep the desktop cache.
        #expect(AppRuntimeOptions().pleCacheRows
                == AppModelMemoryBudget.pleCacheRows())
    }

    /// The ring's two segments are resident: on for a Mac with room, off under
    /// a jetsam ceiling regardless of the nominally large phone.
    @Test func theCrossLayerRingFollowsTheDeviceBudget() {
        #expect(AppModelMemoryBudget.prefillRing(
                    physicalMemory: 16 << 30, underJetsam: false))
        #expect(AppModelMemoryBudget.prefillRing(
                    physicalMemory: 36 << 30, underJetsam: false))
        #expect(!AppModelMemoryBudget.prefillRing(
                    physicalMemory: 8 << 30, underJetsam: false))
        #expect(!AppModelMemoryBudget.prefillRing(
                    physicalMemory: 64 << 30, underJetsam: true))
        #expect(AppRuntimeOptions(prefillRing: false).prefillRing == false)
        #expect(AppRuntimeOptions().prefillRing
                == AppModelMemoryBudget.prefillRing())
    }

    @Test func macAndOtherModelsKeepTheirSettings() {
        #expect(AppModelMemoryBudget.cap(
            for: .qwen3_8_abliterated_2bit_vision, underJetsam: false) == nil)
        // 3.8 text has no tower to pay for; 3.6 vision is small enough. The
        // second one matters on iPad too: 3.6 is the default model there, so
        // it keeps the desktop chunk default and gets the prefill gains.
        #expect(AppModelMemoryBudget.cap(
            for: .qwen3_8_abliterated_2bit, underJetsam: true) == nil)
        #expect(AppModelMemoryBudget.cap(
            for: .qwen3_6_3bit_vision, underJetsam: true) == nil)
    }

    /// Qwen 4 rows take the 3.8-vision cap: the engine routes the family
    /// through the 3.8 stack (`isQwen3_8` includes qwen4), the tower is the
    /// same class of payload, and top-8 routing fits ten slots. A cap that
    /// missed them would let an iPhone load desktop-sized scratch under its
    /// jetsam ceiling.
    @Test func qwen4VisionRowsTakeTheDeviceCap() throws {
        for choice in [AppModelChoice.qwen4_4bit_vision, .qwen4_3bit_vision] {
            let cap = try #require(AppModelMemoryBudget.cap(
                for: choice.descriptor, underJetsam: true))
            #expect(cap.expertCacheSlots == 10)
            #expect(cap.contextTokens == 4_096)
            #expect(cap.prefillChunkTokens == 128)
            // Ten slots must cover the family's routing width, or the
            // decoder traps on a cache smaller than top-k.
            #expect(cap.expertCacheSlots
                    >= choice.descriptor.architecture.topKExperts)
        }
        #expect(AppModelMemoryBudget.cap(
            for: .qwen4_4bit_vision, underJetsam: false) == nil)
    }
}
