import Foundation
import FinchMoE

public struct ServerArguments: Equatable, Sendable {
    public let model: String
    public let port: Int
    public let modelID: String
    public let maxContext: Int
    public let queueLimit: Int
    public let promptCacheMode: ServerPromptCacheMode
    public let kvCacheMode: KVStorageMode
    public let verify: ModelIntegrityPreference
    /// Phase 5's cross-layer expert ring. `auto` (the default) turns it on
    /// when the host has room for its two segments (2× the layer file).
    public let prefillRing: Bool

    public static let usage = """
    usage: FinchMoEServer --model <completed .finch directory> [options]

      --model <dir>          Required model directory.
      --port <1...65535>     Loopback port (default 8080).
      --model-id <id>        API model identifier (default gemma-4-26b-a4b-it).
    --max-context <tokens> 4096, 8192, 16384, 32768, 65536, 131072, or 262144
                     (default 16384).
      --queue-limit <count>  Maximum queued requests (default 4).
      --prompt-cache-mode <off|single-prefix>
                             Prompt KV reuse mode (default single-prefix).
      --kv-cache <fp16|int8> KV storage for full-attention layers (default
                             fp16). Int8 halves KV memory and is wired for the
                             Qwen 3.6 body only.
      --verify <mode>        Model integrity policy: auto (default) uses
                             verified-install.json when it is present and valid
                             and hashes otherwise; full-sha256 always hashes;
                             trusted-install requires the receipt.
      --prefill-ring <auto|on|off>
                             Cross-layer expert ring (default auto: on when
                             the host has at least 16 GiB. Costs 2× the layer
                             file; speeds long prefill on external drives).
      --help                 Show this help.
    """

    public static func parse(_ input: [String]) throws -> ServerArguments {
        var model: String?
        var port = 8080
        var modelID = "gemma-4-26b-a4b-it"
        var maxContext = 16_384
        var queueLimit = 4
        var promptCacheMode: ServerPromptCacheMode = .singlePrefix
        var kvCacheMode: KVStorageMode = .fp16
        var verify: ModelIntegrityPreference = .automatic
        var prefillRing: Bool?
        var index = 0
        while index < input.count {
            let flag = input[index]
            if flag == "--help" || flag == "-h" { throw ServerArgumentError.help }
            guard index + 1 < input.count else {
                throw ServerArgumentError.invalid("\(flag) requires a value")
            }
            let value = input[index + 1]
            index += 2
            switch flag {
            case "--model":
                model = value
            case "--port":
                guard let parsed = Int(value), (1...65_535).contains(parsed) else {
                    throw ServerArgumentError.invalid("--port must be between 1 and 65535")
                }
                port = parsed
            case "--model-id":
                guard !value.isEmpty else {
                    throw ServerArgumentError.invalid("--model-id must not be empty")
                }
                modelID = value
            case "--max-context":
                guard let parsed = Int(value),
                                            [4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 262_144].contains(parsed) else {
                    throw ServerArgumentError.invalid("--max-context is not supported")
                }
                maxContext = parsed
            case "--queue-limit":
                guard let parsed = Int(value), parsed > 0 else {
                    throw ServerArgumentError.invalid("--queue-limit must be positive")
                }
                queueLimit = parsed
            case "--prompt-cache-mode":
                guard let parsed = ServerPromptCacheMode(rawValue: value) else {
                    throw ServerArgumentError.invalid(
                        "--prompt-cache-mode must be off or single-prefix")
                }
                promptCacheMode = parsed
            case "--kv-cache":
                guard let parsed = KVStorageMode(rawValue: value) else {
                    throw ServerArgumentError.invalid(
                        "--kv-cache must be fp16 or int8")
                }
                kvCacheMode = parsed
            case "--verify":
                switch value {
                case "auto": verify = .automatic
                case "full-sha256": verify = .fullSha256
                case "trusted-install": verify = .sizeCheckTrustedReceipt
                default:
                    throw ServerArgumentError.invalid(
                        "--verify must be auto, full-sha256 or trusted-install")
                }
            case "--prefill-ring":
                switch value {
                case "auto": prefillRing = nil
                case "on": prefillRing = true
                case "off": prefillRing = false
                default:
                    throw ServerArgumentError.invalid(
                        "--prefill-ring must be auto, on or off")
                }
            default:
                throw ServerArgumentError.invalid("unknown flag: \(flag)")
            }
        }
        guard let model else { throw ServerArgumentError.invalid("--model is required") }
        // `auto` is the device default the app uses: two ring segments cost
        // 2× the layer file, which is only worth it where the host has room.
        let resolvedRing = prefillRing
            ?? (ProcessInfo.processInfo.physicalMemory >= 16 << 30)
        return ServerArguments(model: model,
                               port: port,
                               modelID: modelID,
                               maxContext: maxContext,
                               queueLimit: queueLimit,
                               promptCacheMode: promptCacheMode,
                               kvCacheMode: kvCacheMode,
                               verify: verify,
                               prefillRing: resolvedRing)
    }
}

public enum ServerArgumentError: Error, Equatable, CustomStringConvertible {
    case help
    case invalid(String)

    public var description: String {
        switch self {
        case .help: "help"
        case .invalid(let message): message
        }
    }
}
