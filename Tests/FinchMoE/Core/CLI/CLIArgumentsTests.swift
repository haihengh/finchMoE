import Testing
@testable import FinchMoECLICore
@testable import FinchMoE

@Suite struct CLIArgumentsTests {
    @Test func defaultsUseProductionGenerationValues() throws {
        let arguments = try Args.parse(["--model", "m.finch", "--prompt", "hi"])
        #expect(arguments.model == "m.finch")
        #expect(arguments.prompt == "hi")
        #expect(arguments.messagesFile == nil)
        #expect(arguments.maxNew == 1_024)
        #expect(arguments.maxContext == 4096)
        #expect(arguments.temperature == 0.2)
        #expect(arguments.topK == 64)
        #expect(arguments.topP == 0.95)
        #expect(arguments.repetitionPenalty == 1)
        #expect(arguments.seed == nil)
        #expect(arguments.stops.isEmpty)
        #expect(!arguments.quiet)
        #expect(!arguments.counters)
        #expect(!arguments.kvInt8)
        #expect(arguments.expertCacheSlots == nil)
        #expect(arguments.verify == .automatic)
    }

    /// The one flag whose declared effect was never reachable: `--kv-int8` was
    /// parsed into a local, and then the `return Args(...)` omitted it. The local
    /// was never read, so the struct kept its default and `Run.swift`'s
    /// `kvStorageMode: args.kvInt8 ? .int8 : .fp16` always took the `.fp16` arm —
    /// the flag ran the whole request at fp16 with no error and no notice.
    /// Pinned here because `helpListsExactlyThePublicOptions` already passed: a
    /// test on the usage text cannot see a dropped field.
    @Test func kvInt8FlagReachesTheArgsStruct() throws {
        let on = try Args.parse(["--model", "m.finch", "--prompt", "hi", "--kv-int8"])
        #expect(on.kvInt8)
        // A flag, not a value-taking option: the next token is still an option,
        // and the cursor advances past the flag rather than swallowing it.
        let followed = try Args.parse([
            "--model", "m.finch", "--prompt", "hi", "--kv-int8", "--counters",
        ])
        #expect(followed.kvInt8)
        #expect(followed.counters)
    }

    /// All three modes parse, and the two explicit ones keep their meaning.
    /// `auto` being the default is what the test above pins; this pins that it
    /// is reachable by name and that spelling an explicit mode still wins.
    ///
    /// The rejection asserts the exact `ArgsError`, not just that *something*
    /// threw: `--verify` is the one flag whose value the loader resolves into a
    /// security policy, so a typo silently landing on one of the two real modes
    /// is the failure worth pinning.
    @Test func verifyModeParses() throws {
        func parsed(_ mode: String?) throws -> ModelIntegrityPreference {
            var argv = ["--model", "m.finch", "--prompt", "hi"]
            if let mode { argv += ["--verify", mode] }
            return try Args.parse(argv).verify
        }
        #expect(try parsed(nil) == .automatic)
        #expect(try parsed("auto") == .automatic)
        #expect(try parsed("full-sha256") == .fullSha256)
        #expect(try parsed("trusted-install") == .sizeCheckTrustedReceipt)
        #expect(throws: ArgsError.invalidValue(flag: "--verify", value: "size-only")) {
            _ = try parsed("size-only")
        }
    }

    @Test func generationOptionsParseAndStopsRepeat() throws {
        let arguments = try Args.parse([
            "--model", "m.finch", "--prompt", "hi",
            "--max-new", "32", "--max-context", "512",
            "--temperature", "0", "--top-k", "40", "--top-p", "0.95",
            "--repetition-penalty", "1.1", "--seed", "42",
            "--stop", "A", "--stop", "B", "--quiet",
        ])
        #expect(arguments.maxNew == 32)
        #expect(arguments.maxContext == 512)
        #expect(arguments.temperature == 0)
        #expect(arguments.topK == 40)
        #expect(arguments.topP == 0.95)
        #expect(arguments.repetitionPenalty == 1.1)
        #expect(arguments.seed == 42)
        #expect(arguments.stops == ["A", "B"])
        #expect(arguments.quiet)
    }

    @Test func topKZeroRequiresTopPToBeDisabled() throws {
        let disabled = try Args.parse([
            "--model", "m.finch", "--prompt", "hi",
            "--top-k", "0", "--top-p", "1",
        ])
        #expect(disabled.topK == nil)
        #expect(disabled.topP == 1)

        #expect(throws: ArgsError.self) {
            _ = try Args.parse([
                "--model", "m.finch", "--prompt", "hi", "--top-k", "0",
            ])
        }
    }

    @Test func topKAboveKernelLimitRejected() {
        #expect(throws: ArgsError.invalidValue(flag: "--top-k", value: "257")) {
            _ = try Args.parse([
                "--model", "m.finch", "--prompt", "hi", "--top-k", "257",
            ])
        }
    }

    @Test func helpListsExactlyThePublicOptions() {
        let expected: Set<String> = [
            "--model", "--prompt", "--messages-file", "--max-new", "--max-context",
            "--temperature", "--top-k", "--top-p", "--repetition-penalty",
            "--seed", "--stop", "--quiet", "--counters", "--expert-cache-slots",
            "--expert-cache-direct", "--prefill-chunk-tokens", "--prefill-auto",
            "--kv-int8", "--verify", "--help",
        ]
        let words = Args.usage.split { $0.isWhitespace || $0 == "(" || $0 == ")" }
        let options = Set(words.map(String.init).filter { $0.hasPrefix("--") })
        #expect(options == expected)
    }

    @Test func unsupportedSelectorsAreRejected() {
        for flag in ["--runtime-profile", "--experiment-id", "-h"] {
            #expect(throws: ArgsError.unknownFlag(flag)) {
                _ = try Args.parse(["--model", "m.finch", "--prompt", "hi", flag])
            }
        }
    }

    @Test func modelAndPromptAreRequired() {
        #expect(throws: ArgsError.requiredMissing("--model")) {
            _ = try Args.parse(["--prompt", "hi"])
        }
        #expect(throws: ArgsError.modeMissing) {
            _ = try Args.parse(["--model", "m.finch"])
        }
    }

    @Test func messagesFileSelectsChatMode() throws {
        let arguments = try Args.parse([
            "--model", "m.finch", "--messages-file", "chat.json",
        ])
        #expect(arguments.prompt == nil)
        #expect(arguments.messagesFile == "chat.json")
    }

    @Test func expertCacheSlotsAcceptTheRuntimesOwnList() throws {
        for slots in RuntimeConfiguration.allowedExpertCacheSlots {
            let arguments = try Args.parse([
                "--model", "m.finch", "--prompt", "hi",
                "--expert-cache-slots", String(slots),
            ])
            #expect(arguments.expertCacheSlots == slots)
        }
    }

    /// The rejections matter more than the acceptances: `RuntimeConfiguration.init`
    /// `precondition`s on the same list, so anything `parse` lets through that is
    /// not on it would trap the process rather than print an error.
    @Test func expertCacheSlotsRejectAnythingOffTheList() {
        // 64/128/256 joined the allowed list with the Phase 0 ceiling commit
        // (8d76d2f); 63 and 300 stay off every list.
        for value in ["7", "12", "0", "-16", "63", "300", "sixteen"] {
            #expect(throws: ArgsError.invalidValue(flag: "--expert-cache-slots",
                                                   value: value)) {
                _ = try Args.parse([
                    "--model", "m.finch", "--prompt", "hi",
                    "--expert-cache-slots", value,
                ])
            }
        }
    }

    @Test func countersIsAFlagWithNoValue() throws {
        let arguments = try Args.parse([
            "--model", "m.finch", "--prompt", "hi", "--counters",
        ])
        #expect(arguments.counters)
        // A flag, so the next argument is not consumed as its value.
        #expect(arguments.prompt == "hi")
        #expect(arguments.model == "m.finch")
    }

    @Test func promptAndMessagesFileAreMutuallyExclusive() {
        #expect(throws: ArgsError.mutuallyExclusive("--prompt", "--messages-file")) {
            _ = try Args.parse([
                "--model", "m.finch", "--prompt", "hi",
                "--messages-file", "chat.json",
            ])
        }
    }
}
