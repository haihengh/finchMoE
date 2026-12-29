import Foundation
import Testing
import FinchMoE
@testable import FinchMoEAppCore

@Suite struct AppRuntimeOptionsTests {
    @Test func defaultsMatchProduction() throws {
        let options = AppRuntimeOptions()
        #expect(options.expertCacheSlots == 16)
        #expect(options.expertCachePolicy == .lfu)
        #expect(options.prefillEnabled)
        #expect(options.prefillChunkTokens == 1024)
        #expect(!options.prefillAuto)
        #expect(options.rdadvisePolicy == .off)
        #expect(options.modelVerification == .automatic)
        #expect(options.pleCacheRows == AppModelMemoryBudget.pleCacheRows())
        #expect(options.prefillRing == AppModelMemoryBudget.prefillRing())

        let runtime = try options.resolvedRuntimeConfiguration(forceLogitsHead: false)
        // `.production` carries the engine's 65,536-row default; a jetsam
        // host deliberately gets a smaller budget-derived cache, so compare
        // against production plus this device's row count rather than the
        // constant. The ring is device-derived the same way.
        #expect(runtime == RuntimeConfiguration(
            pleCacheRows: AppModelMemoryBudget.pleCacheRows(),
            prefillRing: AppModelMemoryBudget.prefillRing()))
        #expect(options.resultSummary ==
            "Cache 16 LFU, prefill 1024, FP16 KV, RDADVISE off, auto verification")
    }

    @Test func autoPrefillMapsToThePlannerConfig() throws {
        let options = AppRuntimeOptions(prefillChunkTokens: 2048, prefillAuto: true)
        #expect(options.prefillConfig.chunkTokens == 2048)
        #expect(options.prefillConfig.chunkChoice == .auto)

        let off = AppRuntimeOptions(prefillEnabled: false, prefillAuto: true)
        #expect(off.prefillConfig.mode == .off)

        let fixed = AppRuntimeOptions(prefillChunkTokens: 512)
        #expect(fixed.prefillConfig.chunkChoice == .fixed)
        #expect(fixed.prefillConfig.chunkTokens == 512)
    }

    @Test func prefillChunkDefaultIsOfferedByThePicker() {
        // The settings picker marks `defaultPrefillChunkTokens` "(default)". A
        // default outside the offered set would render no marker at all, and
        // the picker had hardcoded 512 as its default long after 1,024 became
        // the real one — this is what keeps the two from drifting apart again.
        #expect(AppRuntimeOptions.defaultPrefillChunkTokens == 1024)
        #expect(AppRuntimeOptions.allowedPrefillChunkTokens
            .contains(AppRuntimeOptions.defaultPrefillChunkTokens))
        #expect(AppRuntimeOptions().prefillChunkTokens
            == AppRuntimeOptions.defaultPrefillChunkTokens)
    }

    @Test func prefillChunkCapTracksMemoryAndJetsam() {
        let architecture = ArchConfig.qwen3_8_flashNext_125B
        #expect(AppRuntimeOptions.maximumPrefillChunkTokens(
            for: architecture,
            physicalMemory: UInt64(36) * 1_073_741_824,
            underJetsam: false) == 4096)
        #expect(AppRuntimeOptions.maximumPrefillChunkTokens(
            for: architecture,
            physicalMemory: UInt64(16) * 1_073_741_824,
            underJetsam: false) == 2048)
        #expect(AppRuntimeOptions.maximumPrefillChunkTokens(
            for: architecture,
            physicalMemory: UInt64(8) * 1_073_741_824,
            underJetsam: false) == 1024)
        // A jetsam-managed device never starts at the desktop ceiling; the
        // 3.8-vision cap may lower it further to 128.
        #expect(AppRuntimeOptions.maximumPrefillChunkTokens(
            for: architecture,
            physicalMemory: UInt64(36) * 1_073_741_824,
            underJetsam: true) == 1024)
        // Gemma's sliding-window KV cache keeps the existing 1,024 chunk.
        #expect(AppRuntimeOptions.maximumPrefillChunkTokens(
            for: .gemma4_26B_A4B,
            physicalMemory: UInt64(36) * 1_073_741_824,
            underJetsam: false) == 1024)
    }

    @Test func persistedSettingsCarryTheCacheChoices() {
        let settings = MacAppSettings(prefillChunkTokens: 1024,
                                      expertCachePolicy: .lru)
        let options = AppRuntimeOptions(persisted: settings)
        #expect(options.prefillChunkTokens == 1024)
        #expect(options.expertCachePolicy == .lru)
    }

    @Test func summaryNamesTheSelectedCacheOptions() {
        // The diagnostics pane reads this line back; the KV label and the
        // chunk size it reports must be the ones actually in use.
        let int8 = AppRuntimeOptions(prefillChunkTokens: 1024, kvCacheMode: .int8)
        #expect(int8.resultSummary.contains("int8 KV"))
        #expect(int8.resultSummary.contains("prefill 1024"))
        #expect(AppRuntimeOptions().resultSummary.contains("FP16 KV"))
    }

    /// Int8 KV has kernels only on the Qwen 3.6 body. Offering it on a 3.8
    /// install used to reach the runner's precondition and crash the app on
    /// Load; the picker and the saved-setting clamp both consult this.
    @Test func int8KVIsQwen36Only() {
        #expect(AppKVCacheMode.fp16.isAvailable(for: .gemma4_26B_A4B))
        #expect(AppKVCacheMode.fp16.isAvailable(for: .qwen3_8_flashNext_125B))
        #expect(AppKVCacheMode.int8.isAvailable(for: .qwen3_6_35B_A3B))
        #expect(!AppKVCacheMode.int8.isAvailable(for: .qwen3_8_flashNext_125B))
        #expect(!AppKVCacheMode.int8.isAvailable(for: .gemma4_26B_A4B))
        for architecture in [ArchConfig.gemma4_26B_A4B,
                             .qwen3_6_35B_A3B,
                             .qwen3_8_flashNext_125B] {
            #expect(!AppKVCacheMode.turbo4bit.isAvailable(for: architecture))
        }
    }

    @Test func verificationModesAreDistinctlyLabelled() {
        // The picker renders `label` and the diagnostics pane renders
        // `resultSummary`. Three modes that summarised alike would leave that
        // pane unable to answer the one question it exists for -- whether this
        // run took the receipt -- so distinctness is the property under test,
        // not the exact wording.
        let summaryOptions = AppModelVerification.allCases.map {
            AppRuntimeOptions(modelVerification: $0).resultSummary
        }
        #expect(Set(summaryOptions).count == AppModelVerification.allCases.count)
        #expect(Set(AppModelVerification.allCases.map(\.label)).count
            == AppModelVerification.allCases.count)
        #expect(AppModelVerification.allCases.allSatisfy { !$0.detail.isEmpty })
        // First, because the segmented picker renders `allCases` in order.
        #expect(AppModelVerification.allCases.first == .automatic)

        #expect(AppModelVerification.automatic.runtimeValue == .automatic)
        #expect(AppModelVerification.fullSha256.runtimeValue == .fullSha256)
        #expect(AppModelVerification.trustedInstall.runtimeValue
            == .sizeCheckTrustedReceipt)
    }

    @Test func everyPublicChoiceMapsToRuntime() throws {
        for slots in AppRuntimeOptions.allowedSlotCounts {
            let runtime = try AppRuntimeOptions(expertCacheSlots: slots)
                .resolvedRuntimeConfiguration(forceLogitsHead: false)
            #expect(runtime.expertCacheSlots == slots)
            // Every offered slot count must be usable with prefill: the
            // engine rejects a tile plan that needs more slots than exist,
            // so the low-memory 8-slot choice has to shrink the tile.
            #expect(runtime.prefillTilesFitSlots(slots))
        }
        #expect(AppRuntimeOptions.prefillTileExperts(forSlots: 8) == 4)
        #expect(AppRuntimeOptions.prefillTileExperts(forSlots: 10) == 5)
        #expect(AppRuntimeOptions.prefillTileExperts(forSlots: 16) == 8)
        for chunk in AppRuntimeOptions.allowedPrefillChunkTokens {
            let runtime = try AppRuntimeOptions(prefillChunkTokens: chunk)
                .resolvedRuntimeConfiguration(forceLogitsHead: false)
            #expect(runtime.prefillConfig.chunkTokens == chunk)
        }
        for policy in AppRDAdvicePolicy.allCases {
            let runtime = try AppRuntimeOptions(rdadvisePolicy: policy)
                .resolvedRuntimeConfiguration(forceLogitsHead: false)
            #expect(runtime.rdadvisePolicy == policy.runtimeValue)
        }
    }

    @Test func residentExpertCacheIsOfferedOnlyWhereItFits() throws {
        let gib = UInt64(1) << 30
        let qwen4 = ArchConfig.qwen4_35B_A3B
        // 256 slots × 40 layers × 1.69 MiB ≈ 17 GB: a ≥48 GiB Mac running a
        // 256-expert family (36 GiB swaps; the memguard soak). Not on phones,
        // not on the 125B's wider stride.
        #expect(AppRuntimeOptions.maximumExpertCacheSlots(
            for: qwen4, physicalMemory: 64 * gib, underJetsam: false) == 256)
        #expect(AppRuntimeOptions.maximumExpertCacheSlots(
            for: qwen4, physicalMemory: 36 * gib, underJetsam: false) == 32)
        #expect(AppRuntimeOptions.maximumExpertCacheSlots(
            for: qwen4, physicalMemory: 16 * gib, underJetsam: false) == 32)
        #expect(AppRuntimeOptions.maximumExpertCacheSlots(
            for: qwen4, physicalMemory: 64 * gib, underJetsam: true) == 32)
        #expect(AppRuntimeOptions.maximumExpertCacheSlots(
            for: .qwen3_8_flashNext_125B,
            physicalMemory: 64 * gib, underJetsam: false) == 32)
        let offered = AppRuntimeOptions.offeredExpertCacheSlots(
            for: qwen4, physicalMemory: 64 * gib, underJetsam: false)
        #expect(offered.contains(256))
        // 64/128 thrash below the per-layer table size; not offered.
        #expect(!offered.contains(64))
        #expect(!offered.contains(128))
        #expect(!AppRuntimeOptions.offeredExpertCacheSlots(
            for: qwen4, physicalMemory: 36 * gib, underJetsam: false)
            .contains(256))
        #expect(AppRuntimeOptions.slotsLabel(for: 256).contains("17 GB"))
    }

    @Test func runtimeAndTrustChoicesAreExplicit() throws {
        let options = AppRuntimeOptions(
            expertCacheSlots: 32,
            expertCachePolicy: .lru,
            prefillEnabled: false,
            prefillChunkTokens: 64,
            rdadvisePolicy: .adaptive,
            modelVerification: .trustedInstall)
        let runtime = try options.resolvedRuntimeConfiguration(forceLogitsHead: true)
        #expect(runtime.modelExpertCachePolicy == .lru)
        #expect(runtime.prefillConfig == .off)
        #expect(runtime.rdadvisePolicy == .adaptive)
        #expect(runtime.headPath == .logits)
        #expect(options.modelVerification.runtimeValue == .sizeCheckTrustedReceipt)
    }

    @Test func pleCacheRowsFlowIntoTheRuntimeConfiguration() throws {
        // The engine builds the row cache with its PLE host from this value,
        // so the option must reach the runtime configuration verbatim — and
        // 0 must survive as the documented "disable" rather than being
        // replaced by a default.
        for rows in [0, 16_384, 65_536] {
            let runtime = try AppRuntimeOptions(pleCacheRows: rows)
                .resolvedRuntimeConfiguration(forceLogitsHead: false)
            #expect(runtime.pleCacheRows == rows)
        }
        #expect(throws: AppInferenceError.self) {
            try AppRuntimeOptions(pleCacheRows: -1).validate()
        }
    }

    @Test func prefillRingReachesTheRuntimeConfiguration() throws {
        for enabled in [false, true] {
            let runtime = try AppRuntimeOptions(prefillRing: enabled)
                .resolvedRuntimeConfiguration(forceLogitsHead: false)
            #expect(runtime.prefillRing == enabled)
        }
    }

    @Test func validationRejectsValuesOutsideClosedSets() {
        #expect(throws: AppInferenceError.self) {
            try AppRuntimeOptions(expertCacheSlots: 12).validate()
        }
        #expect(throws: AppInferenceError.self) {
            try AppRuntimeOptions(prefillChunkTokens: 96).validate()
        }
    }

    @Test func loadedRuntimeKeyTracksOnlyLoadTimeChoices() {
        let directory = URL(fileURLWithPath: "/tmp/model.finch")
        let base = AppRuntimeOptions()
        let baseline = AppLoadedRuntimeKey(
            modelDirectory: directory, maxContextTokens: 4096, options: base)

        var variants: [AppRuntimeOptions] = []
        var value = base
        value.expertCacheSlots = 24; variants.append(value)
        value = base; value.expertCachePolicy = .lru; variants.append(value)
        value = base; value.rdadvisePolicy = .bounded; variants.append(value)
        value = base; value.modelVerification = .trustedInstall; variants.append(value)
        value = base; value.prefillEnabled = false; variants.append(value)
        value = base; value.prefillChunkTokens = 512; variants.append(value)
        value = base
        value.pleCacheRows = AppModelMemoryBudget.pleCacheRows() / 2
        variants.append(value)

        for variant in variants {
            #expect(AppLoadedRuntimeKey(
                modelDirectory: directory,
                maxContextTokens: 4096,
                options: variant) != baseline)
        }
        #expect(AppLoadedRuntimeKey(
            modelDirectory: directory,
            maxContextTokens: 4096,
            options: base,
            forceLogitsHead: true) != baseline)

        // Prefill belongs in this set: the engine sizes its chunked-prefill
        // scratch from `prefillChunkTokens` when the runner is built and
        // rejects larger chunks afterwards (`RealForwardRunner` guards
        // against `scratch.layout.chunkTokens`), so a changed chunk size or a
        // flipped prefill toggle cannot ride a loaded session. Tracking it
        // here is what makes the UI say "Reload required" instead of letting
        // the next generation fail late with `reloadRequired`.
    }
}
