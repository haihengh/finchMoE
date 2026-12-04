import Foundation

/// The entries the app's Preset picker offers.
///
/// Declaration order is picker order (`AppModel.swift`'s `modelChoices` is
/// `allCases`), so each abliterated case sits directly after the base case it is
/// a variant of, each narrower expert width sits after the wider one, and each
/// vision row sits directly after the text row it extends.
///
/// One case per install. The widths of a checkpoint share its resident weights
/// and its source index, so the probe tells them apart by the manifest's
/// routed-expert width (`AppModelInstallationProbe`) — which only works because
/// each row here also has its own `defaultURL`: the path that row downloads to
/// and starts from. A row whose distribution were a different width would write
/// misnamed bytes and then flip rows once the install completed.
public enum AppModelChoice: String, CaseIterable, Identifiable, Sendable {
    case gemma4
    case qwen3_6, qwen3_6_3bit, qwen3_6_3bit_vision
    case qwen4_4bit_vision, qwen4_3bit_vision
    case qwen3_6_abliterated, qwen3_6_abliterated_vision,
         qwen3_6_abliterated_3bit, qwen3_6_abliterated_3bit_vision
    case qwen3_8, qwen3_8_vision, qwen3_8_3bit, qwen3_8_3bit_vision,
         qwen3_8_2bit, qwen3_8_2bit_vision
    case qwen3_8_abliterated, qwen3_8_abliterated_vision,
         qwen3_8_abliterated_3bit, qwen3_8_abliterated_3bit_vision,
         qwen3_8_abliterated_2bit, qwen3_8_abliterated_2bit_vision

    public var id: String { rawValue }

    /// The picker text is the descriptor's own name so the preset list and the
    /// install screen cannot disagree about what a row is.
    public var label: String { descriptor.displayName }

    public var descriptor: AppModelInstallDescriptor {
        switch self {
        case .gemma4: return .default
        case .qwen3_6: return .qwen3_6
        case .qwen3_6_3bit: return .qwen3_6_3bit
        case .qwen3_6_3bit_vision: return .qwen3_6_3bit_vision
        case .qwen4_4bit_vision: return .qwen4_4bit_vision
        case .qwen4_3bit_vision: return .qwen4_3bit_vision
        case .qwen3_6_abliterated: return .qwen3_6_abliterated
        case .qwen3_6_abliterated_vision: return .qwen3_6_abliterated_vision
        case .qwen3_6_abliterated_3bit: return .qwen3_6_abliterated_3bit
        case .qwen3_6_abliterated_3bit_vision: return .qwen3_6_abliterated_3bit_vision
        case .qwen3_8: return .qwen3_8
        case .qwen3_8_vision: return .qwen3_8_vision
        case .qwen3_8_3bit: return .qwen3_8_3bit
        case .qwen3_8_3bit_vision: return .qwen3_8_3bit_vision
        case .qwen3_8_2bit: return .qwen3_8_2bit
        case .qwen3_8_2bit_vision: return .qwen3_8_2bit_vision
        case .qwen3_8_abliterated: return .qwen3_8_abliterated
        case .qwen3_8_abliterated_vision: return .qwen3_8_abliterated_vision
        case .qwen3_8_abliterated_3bit: return .qwen3_8_abliterated_3bit
        case .qwen3_8_abliterated_3bit_vision: return .qwen3_8_abliterated_3bit_vision
        case .qwen3_8_abliterated_2bit: return .qwen3_8_abliterated_2bit
        case .qwen3_8_abliterated_2bit_vision: return .qwen3_8_abliterated_2bit_vision
        }
    }

    /// Basename of the row's install directory. The single source of truth for
    /// `defaultURL(packageRoot:)` in a checkout and for the app-owned
    /// destination the picker uses outside one, so the two cannot drift.
    var installName: String {
        switch self {
        case .gemma4: return "gemma4.finch"
        case .qwen3_6: return "Qwen3.6-35B-A3B-4bit.finch"
        case .qwen3_6_3bit: return "Qwen3.6-35B-A3B-3bit.finch"
        case .qwen3_6_3bit_vision: return "Qwen3.6-35B-A3B-3bit-vision.finch"
        case .qwen4_4bit_vision: return "Qwen4-35B-A3B-4bit-vision.finch"
        case .qwen4_3bit_vision: return "Qwen4-35B-A3B-3bit-vision.finch"
        case .qwen3_6_abliterated: return "Qwen3.6-35B-A3B-abliterated-4bit.finch"
        case .qwen3_6_abliterated_vision:
            return "Qwen3.6-35B-A3B-abliterated-4bit-vision.finch"
        case .qwen3_6_abliterated_3bit: return "Qwen3.6-35B-A3B-abliterated-3bit.finch"
        case .qwen3_6_abliterated_3bit_vision:
            return "Qwen3.6-35B-A3B-abliterated-3bit-vision.finch"
        case .qwen3_8: return "Qwen3.8-Flash-Next-125B-ple4bit.finch"
        case .qwen3_8_vision: return "Qwen3.8-Flash-Next-125B-ple4bit-vision.finch"
        case .qwen3_8_3bit: return "Qwen3.8-Flash-Next-125B-ple3bit.finch"
        case .qwen3_8_3bit_vision:
            return "Qwen3.8-Flash-Next-125B-ple3bit-vision.finch"
        case .qwen3_8_2bit: return "Qwen3.8-Flash-Next-125B-ple2bit.finch"
        case .qwen3_8_2bit_vision:
            return "Qwen3.8-Flash-Next-125B-ple2bit-vision.finch"
        case .qwen3_8_abliterated: return "Qwen3.8-Flash-Next-abliterated-ple4bit.finch"
        case .qwen3_8_abliterated_vision:
            return "Qwen3.8-Flash-Next-abliterated-ple4bit-vision.finch"
        case .qwen3_8_abliterated_3bit: return "Qwen3.8-Flash-Next-abliterated-ple3bit.finch"
        case .qwen3_8_abliterated_3bit_vision:
            return "Qwen3.8-Flash-Next-abliterated-ple3bit-vision.finch"
        case .qwen3_8_abliterated_2bit: return "Qwen3.8-Flash-Next-abliterated-ple2bit.finch"
        case .qwen3_8_abliterated_2bit_vision:
            return "Qwen3.8-Flash-Next-abliterated-ple2bit-vision.finch"
        }
    }

    public func defaultURL(packageRoot: URL) -> URL {
        let folder = self == .gemma4 ? "scratch" : "models"
        return packageRoot
            .appendingPathComponent(folder, isDirectory: true)
            .appendingPathComponent(installName, isDirectory: true)
    }
}
