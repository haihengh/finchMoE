import FinchMoE

public struct Args: Equatable, Sendable {
    public var model: String
    public var prompt: String?
    public var messagesFile: String?
    public var maxNew: Int
    public var maxContext: Int
    public var temperature: Float
    public var topK: Int?
    public var topP: Float?
    public var repetitionPenalty: Float
    public var seed: UInt64?
    public var stops: [String]
    public var quiet: Bool
    public var counters: Bool
    public var expertCacheSlots: Int?
    public var directExpertCache: Bool
    public var prefillChunkTokens: Int
    /// `--prefill-auto`: the Phase 1 planner picks the chunk per request.
    public var prefillAuto: Bool
    /// `--kv-int8`: store full-attention K/V as int8 plus per-64-block fp16 scales.
    public var kvInt8: Bool
    /// Prefill routed-expert tile pipeline: how many tiles may be in flight,
    /// and how many experts a tile holds. Together they set how much of the
    /// prefill's I/O overlaps its compute; the pair must satisfy
    /// `(depth + 1) * tileExperts <= --expert-cache-slots`.
    public var prefillTileDepth: Int
    public var prefillTileExperts: Int
    public var verify: ModelIntegrityPreference

    public init(model: String,
                prompt: String? = nil,
                messagesFile: String? = nil,
                maxNew: Int = 1_024,
                maxContext: Int = 4096,
                temperature: Float = 0.2,
                topK: Int? = 64,
                topP: Float? = 0.95,
                repetitionPenalty: Float = 1.0,
                seed: UInt64? = nil,
                stops: [String] = [],
                quiet: Bool = false,
                counters: Bool = false,
                expertCacheSlots: Int? = nil,
                directExpertCache: Bool = false,
                prefillChunkTokens: Int = RuntimeConfiguration.defaultPrefillChunkTokens,
                prefillAuto: Bool = false,
                kvInt8: Bool = false,
                prefillTileDepth: Int = 1,
                prefillTileExperts: Int = 8,
                verify: ModelIntegrityPreference = .automatic) {
        self.model = model
        self.prompt = prompt
        self.messagesFile = messagesFile
        self.maxNew = maxNew
        self.maxContext = maxContext
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.repetitionPenalty = repetitionPenalty
        self.seed = seed
        self.stops = stops
        self.quiet = quiet
        self.counters = counters
        self.expertCacheSlots = expertCacheSlots
        self.directExpertCache = directExpertCache
        self.prefillChunkTokens = prefillChunkTokens
        self.prefillAuto = prefillAuto
        self.kvInt8 = kvInt8
        self.prefillTileDepth = prefillTileDepth
        self.prefillTileExperts = prefillTileExperts
        self.verify = verify
    }
}

public enum ArgsError: Error, Equatable, CustomStringConvertible {
    case helpRequested
    case unknownFlag(String)
    case missingValue(flag: String)
    case invalidValue(flag: String, value: String)
    case requiredMissing(String)
    case mutuallyExclusive(String, String)
    case modeMissing

    public var description: String {
        switch self {
        case .helpRequested: return "help requested"
        case .unknownFlag(let flag): return "unknown flag: \(flag)"
        case .missingValue(let flag): return "missing value for \(flag)"
        case .invalidValue(let flag, let value): return "invalid value for \(flag): \(value)"
        case .requiredMissing(let flag): return "required flag missing: \(flag)"
        case .mutuallyExclusive(let a, let b): return "\(a) and \(b) are mutually exclusive"
        case .modeMissing: return "one of --prompt or --messages-file is required"
        }
    }
}

extension Args {
    /// Rendered from the runtime's own list so the help text cannot drift from
    /// what `parse` accepts.
    private static var slotsList: String {
        RuntimeConfiguration.allowedExpertCacheSlots
            .map(String.init)
            .joined(separator: ", ")
    }

    private static var prefillChunkList: String {
        RuntimeConfiguration.allowedPrefillChunkTokens
            .map(String.init)
            .joined(separator: ", ")
    }

    public static let usage = """
    FinchMoECLI — local text generation (instruction chat and raw completion)

    usage: FinchMoECLI --model <dir> (--prompt <string> | --messages-file <path>) [options]

    required:
      --model <dir>             Path to a .finch model directory.
      --prompt <string>         Raw-completion prompt.
      --messages-file <path>    JSON chat messages with role and content fields.

    options:
      --max-new <int>           Generated-token limit (default 1024).
      --max-context <int>       Context limit in tokens (default 4096).
      --temperature <float>     Sampling temperature (default 0.2; 0 = greedy).
      --top-k <int>             Top-k truncation, 1...256 (default 64; 0 = off).
      --top-p <float>           Nucleus truncation (default 0.95).
      --repetition-penalty <f>  Repetition penalty (default 1.0).
      --seed <uint64>           Deterministic sampling seed (default off).
      --stop <string>           Stop substring (repeatable).
      --quiet                   Suppress the timing footer.
      --counters                Print the decode counter breakdown to stderr,
                                as a second line after the timing footer. Not
                                suppressed by --quiet (which covers the footer
                                only). The buckets are CPU encode-and-commit
                                clocks that exclude the pipeline wait; the io
                                and head figures are wall clocks that include
                                theirs, so the two are not one timeline.
      --expert-cache-slots <n>  Expert cache slots, one of \(slotsList)
                                (default 16). Same knob the app and the server
                                expose. A count below the model's top-k is
                                rejected rather than left to trap.
      --expert-cache-direct     Decode-only: read every routed expert on every
                                token and keep no expert contents between
                                tokens; let the OS page cache decide what is
                                hot. Prefill keeps the cached 16-slot path.
                                Experimental A/B knob.
      --kv-int8
            Store full-attention K/V as int8 with one fp16 scale per
            64-element block. Experimental; Qwen 3.6 only.
      --prefill-chunk-tokens <n>
                                Prompt-prefill chunk size, one of
                                \(prefillChunkList) (default \(RuntimeConfiguration.defaultPrefillChunkTokens)). Chunked
                                prefill re-reads a layer's routed-expert pool
                                once per chunk, so this is the prefill I/O
                                divisor: a larger chunk cuts expert bytes read
                                roughly in proportion. Prefill scratch grows
                                ~154 KiB per token on Qwen 3.6.
      --prefill-auto
            The Phase 1 planner picks the chunk per request against the
            probed host tier (install volume + FINCHMOE_IO_NOCACHE) and
            shapes balanced spans; --prefill-chunk-tokens is the baseline
            the pick must beat by >=5 % and >=2 s.
      --verify <mode>           Integrity policy. auto (default) uses
                                verified-install.json when one is present and
                                valid and falls back to hashing otherwise;
                                full-sha256 hashes model_weights.bin at load and
                                every layer and PLE part file on first use;
                                trusted-install requires the receipt and
                                size-checks those files against it instead.
                                On the 125B install the receipt path cuts
                                prefill from ~63 s to ~5 s cold, ~2 s warm (a
                                19-token prompt; the spread is the page cache,
                                not the policy). model_weights.bin and the
                                expert layout are hashed in every mode, so none
                                of that saving is theirs.
      --help                    Show this message.
    """

    public static func parse(_ argv: [String]) throws -> Args {
        var model: String?
        var prompt: String?
        var messagesFile: String?
        var maxNew = 1_024
        var maxContext = 4096
        var temperature: Float = 0.2
        var topK: Int? = 64
        var topP: Float? = 0.95
        var repetitionPenalty: Float = 1.0
        var seed: UInt64?
        var stops: [String] = []
        var quiet = false
        var counters = false
        var expertCacheSlots: Int?
        var directExpertCache = false
        var prefillChunkTokens = RuntimeConfiguration.defaultPrefillChunkTokens
        var prefillAuto = false
        var kvInt8 = false
        var prefillTileDepth = 1
        var prefillTileExperts = 8
        var verify = ModelIntegrityPreference.automatic

        var index = 0
        while index < argv.count {
            let flag = argv[index]
            switch flag {
            case "--help":
                throw ArgsError.helpRequested
            case "--quiet":
                quiet = true
                index += 1
            case "--counters":
                counters = true
                index += 1
            case "--expert-cache-slots":
                let value = try takeValue(argv, &index, flag: flag)
                // Validated against the runtime's own list rather than a
                // restated literal: `RuntimeConfiguration.init` preconditions on
                // that array, so a second copy here could accept a count the
                // constructor would then trap on.
                guard let parsed = Int(value),
                      RuntimeConfiguration.allowedExpertCacheSlots.contains(parsed)
                else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                expertCacheSlots = parsed
            case "--expert-cache-direct":
                directExpertCache = true
                index += 1
            case "--prefill-chunk-tokens":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Int(value),
                      RuntimeConfiguration.allowedPrefillChunkTokens.contains(parsed)
                else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                prefillChunkTokens = parsed
            case "--prefill-auto":
                // A bare flag, like --quiet: the value-taking cases advance the
                // cursor inside takeValue, this one has to advance it itself.
                prefillAuto = true
                index += 1
            case "--kv-int8":
                // A bare flag, like --quiet: the value-taking cases advance the
                // cursor inside takeValue, this one has to advance it itself or
                // the loop re-reads the same argument forever.
                kvInt8 = true
                index += 1
            case "--prefill-tile-depth":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Int(value), parsed >= 1, parsed <= 64 else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                prefillTileDepth = parsed
            case "--prefill-tile-experts":
                let value = try takeValue(argv, &index, flag: flag)
                // The scheduler caps tiles at 16; the slot budget is checked
                // where the slots are known, so this only bounds the shape.
                guard let parsed = Int(value), (1...16).contains(parsed) else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                prefillTileExperts = parsed
            case "--model":
                model = try takeValue(argv, &index, flag: flag)
            case "--prompt":
                prompt = try takeValue(argv, &index, flag: flag)
            case "--messages-file":
                messagesFile = try takeValue(argv, &index, flag: flag)
            case "--max-new":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Int(value), parsed > 0 else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                maxNew = parsed
            case "--max-context":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Int(value), parsed > 0 else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                maxContext = parsed
            case "--temperature":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Float(value), parsed >= 0 else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                temperature = parsed
            case "--top-k":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Int(value), (0...256).contains(parsed) else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                topK = parsed == 0 ? nil : parsed
            case "--top-p":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Float(value), parsed > 0, parsed <= 1 else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                topP = parsed
            case "--repetition-penalty":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = Float(value), parsed > 0 else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                repetitionPenalty = parsed
            case "--seed":
                let value = try takeValue(argv, &index, flag: flag)
                guard let parsed = UInt64(value) else {
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
                seed = parsed
            case "--stop":
                stops.append(try takeValue(argv, &index, flag: flag))
            case "--verify":
                let value = try takeValue(argv, &index, flag: flag)
                switch value {
                case "auto":
                    verify = .automatic
                case "full-sha256":
                    verify = .fullSha256
                case "trusted-install":
                    verify = .sizeCheckTrustedReceipt
                default:
                    throw ArgsError.invalidValue(flag: flag, value: value)
                }
            default:
                throw ArgsError.unknownFlag(flag)
            }
        }

        guard let model else { throw ArgsError.requiredMissing("--model") }
        if prompt != nil && messagesFile != nil {
            throw ArgsError.mutuallyExclusive("--prompt", "--messages-file")
        }
        if prompt == nil && messagesFile == nil { throw ArgsError.modeMissing }
        if temperature > 0, topK == nil, let topP, topP < 1 {
            throw ArgsError.invalidValue(
                flag: "--top-p",
                value: "\(topP) requires --top-k between 1 and 256")
        }
        return Args(model: model,
                    prompt: prompt,
                    messagesFile: messagesFile,
                    maxNew: maxNew,
                    maxContext: maxContext,
                    temperature: temperature,
                    topK: topK,
                    topP: topP,
                    repetitionPenalty: repetitionPenalty,
                    seed: seed,
                    stops: stops,
                    quiet: quiet,
                    counters: counters,
                    expertCacheSlots: expertCacheSlots,
                    directExpertCache: directExpertCache,
                    prefillChunkTokens: prefillChunkTokens,
                    prefillAuto: prefillAuto,
                    kvInt8: kvInt8,
                    prefillTileDepth: prefillTileDepth,
                    prefillTileExperts: prefillTileExperts,
                    verify: verify)
    }

    private static func takeValue(_ argv: [String],
                                  _ index: inout Int,
                                  flag: String) throws -> String {
        guard index + 1 < argv.count else { throw ArgsError.missingValue(flag: flag) }
        let value = argv[index + 1]
        index += 2
        return value
    }
}
