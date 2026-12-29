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
    case afm
    case gemma4, gemma4_vision
    case qwen3_6, qwen3_6_4bit_vision, qwen3_6_3bit, qwen3_6_3bit_vision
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

    /// The technology family a row belongs to, for the picker's grouping.
    public var techGroup: String {
        if self == .afm { return "Apple" }
        if rawValue.hasPrefix("qwen4") { return "Qwen 4" }
        if rawValue.hasPrefix("qwen3_8") { return "Qwen 3.8" }
        if rawValue.hasPrefix("qwen3_6") { return "Qwen 3.6" }
        if rawValue.hasPrefix("gemma4") { return "Gemma 4" }
        return "Other"
    }

    /// The picker order both apps share: grouped by technology family,
    /// vision rows above their text siblings inside each group (the
    /// non-vision installs sink to the bottom of their group). Unknown
    /// future families keep declaration order at the end.
    public static var pickerOrdered: [AppModelChoice] {
        let groupOrder = ["qwen4", "qwen3_8", "qwen3_6", "gemma4"]
        var result: [AppModelChoice] = [.afm]
        for prefix in groupOrder {
            let family = allCases.filter { $0.rawValue.hasPrefix(prefix) }
            result += family.filter { $0.descriptor.requiresVision }
            result += family.filter { !$0.descriptor.requiresVision }
        }
        let covered = Set(result)
        result += allCases.filter { !covered.contains($0) }
        return result
    }

    public var descriptor: AppModelInstallDescriptor {
        switch self {
        case .afm: return .afm
        case .gemma4: return .default
        case .gemma4_vision: return .gemma4_vision
        case .qwen3_6: return .qwen3_6
        case .qwen3_6_4bit_vision: return .qwen3_6_4bit_vision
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
        case .afm: return "afm.apple-engine"
        case .gemma4: return "gemma4.finch"
        case .gemma4_vision: return "gemma4-vision.finch"
        case .qwen3_6: return "Qwen3.6-35B-A3B-4bit.finch"
        case .qwen3_6_4bit_vision:
            return "Qwen3.6-35B-A3B-4bit-vision.finch"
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

    /// Gemma rows keep the historical `scratch/` destination in a checkout;
    /// every Qwen row lives under `models/`.
    var isGemma: Bool { self == .gemma4 || self == .gemma4_vision }

    public func defaultURL(packageRoot: URL) -> URL {
        let folder = isGemma ? "scratch" : "models"
        return packageRoot
            .appendingPathComponent(folder, isDirectory: true)
            .appendingPathComponent(installName, isDirectory: true)
    }
}
