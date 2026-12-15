import Foundation

/// The compact form of a GDN recurrent layer (Phase 7): Splash's cached-state
/// codec (`runtime/metal/abi/StateCodec.h` and `runtime/ops/StateCodec.hpp`).
///
/// Each block of `blockValues` fp32 values shares one bf16 scale — the
/// block's largest magnitude over 127, rounded to bf16 as stored — and every
/// value's code is the value over that stored scale, rounded to nearest even
/// and clamped to ±127. A block of zeros codes to a zero scale and zero
/// codes (it restores exactly); a block holding NaN or an infinity codes to
/// a NaN scale, so every value of it restores as NaN rather than as a finite
/// value the state never held.
///
/// The layout is one int8 code per value in order, then one bf16 scale per
/// block (`Coded.codes`, `Coded.scales`). On Qwen 3.8's 108 MB of fp32
/// recurrent state that is ~27 MB, a quarter plus the scales' 1/16.
enum StateCodec {
    /// Values per scale block. Splash measured 32 against a per-row scale
    /// of 128: the 35B's heavier tails put a row-scaled state at KL 0.15
    /// nats against 0.07 (1.1e-4 mean KL at 32 blocks).
    static let blockValues = 32

    /// One layer, coded.
    struct Coded: Sendable {
        /// The running state's fp32 element count; also the code count.
        let valueCount: Int
        /// One int8 code per value, in the state's order.
        let codes: Data
        /// One bf16 scale per block, in block order.
        let scales: Data

        var byteCount: Int { codes.count + scales.count }
    }

    /// Code `valueCount` fp32 values at `source`. Returns nil when the count
    /// is zero or not a whole number of blocks — the caller keeps the exact
    /// bytes instead of padding.
    static func encode(fp32 source: UnsafeRawPointer, valueCount: Int) -> Coded? {
        encode(source, valueCount: valueCount, as: Float.self)
    }

    /// Code `valueCount` fp16 values — the QSA key timelines. The restored
    /// value is written back as fp16, so the buffer's own rounding is the
    /// only extra step.
    static func encode(fp16 source: UnsafeRawPointer, valueCount: Int) -> Coded? {
        encode(source, valueCount: valueCount, as: Float16.self)
    }

    private static func encode<Element: BinaryFloatingPoint>(
        _ source: UnsafeRawPointer, valueCount: Int, as: Element.Type
    ) -> Coded? {
        guard valueCount > 0, valueCount % blockValues == 0 else { return nil }
        let values = source.assumingMemoryBound(to: Element.self)
        let blocks = valueCount / blockValues
        var codes = Data(count: valueCount)
        var scales = Data(count: blocks * MemoryLayout<UInt16>.size)
        codes.withUnsafeMutableBytes { codeBuffer in
            scales.withUnsafeMutableBytes { scaleBuffer in
                let code = codeBuffer.bindMemory(to: Int8.self)
                let scale = scaleBuffer.bindMemory(to: UInt16.self)
                for b in 0..<blocks {
                    let base = b * blockValues
                    // The largest magnitude as its bits: magnitudes order as
                    // their bit patterns do, and infinity and NaN sort above
                    // every finite value, so this one scan also says whether
                    // the block is finite (Splash's `state_codec_magnitude`).
                    var amax: UInt32 = 0
                    for i in 0..<blockValues {
                        amax = max(amax, Float(values[base + i]).bitPattern & 0x7fff_ffff)
                    }
                    if amax >= 0x7f80_0000 {
                        scale[b] = Quantization.bf16Bits(.nan)
                        for i in 0..<blockValues { code[base + i] = 0 }
                        continue
                    }
                    // The stored scale is the one the codes divide by, not
                    // the pre-rounding quotient: encode and decode must use
                    // the same bf16 value.
                    let rounded = Quantization.bf16Bits(Float(bitPattern: amax) / 127)
                    scale[b] = rounded
                    let wide = Quantization.bf16ToFloat(rounded)
                    guard wide > 0 else {
                        for i in 0..<blockValues { code[base + i] = 0 }
                        continue
                    }
                    for i in 0..<blockValues {
                        let q = (Float(values[base + i]) / wide)
                            .rounded(.toNearestOrEven)
                        code[base + i] = Int8(max(-127, min(127, q)))
                    }
                }
            }
        }
        return Coded(valueCount: valueCount, codes: codes, scales: scales)
    }

    /// Write `coded` back into `destination` as fp32. A NaN scale restores
    /// every value of its block as NaN, which is what the encoder meant.
    static func decode(_ coded: Coded, into destination: UnsafeMutableRawPointer) {
        decode(coded, into: destination, as: Float.self)
    }

    /// Write `coded` back into `destination` as fp16 (the QSA timelines).
    static func decode(_ coded: Coded, intoFP16 destination: UnsafeMutableRawPointer) {
        decode(coded, into: destination, as: Float16.self)
    }

    private static func decode<Element: BinaryFloatingPoint>(
        _ coded: Coded, into destination: UnsafeMutableRawPointer, as: Element.Type
    ) {
        precondition(coded.codes.count == coded.valueCount,
                     "state codec: one code per value")
        precondition(coded.scales.count
                        == coded.valueCount / blockValues * MemoryLayout<UInt16>.size,
                     "state codec: one bf16 scale per block")
        let values = destination.assumingMemoryBound(to: Element.self)
        coded.codes.withUnsafeBytes { codeBuffer in
            coded.scales.withUnsafeBytes { scaleBuffer in
                let code = codeBuffer.bindMemory(to: Int8.self)
                let scale = scaleBuffer.bindMemory(to: UInt16.self)
                for b in 0..<(coded.valueCount / blockValues) {
                    let wide = Quantization.bf16ToFloat(scale[b])
                    let base = b * blockValues
                    for i in 0..<blockValues {
                        values[base + i] = Element(Float(code[base + i]) * wide)
                    }
                }
            }
        }
    }
}

/// One GDN layer's recurrent state in a checkpoint: the running fp32 bytes,
/// or the codec's codes and scales.
enum RecurrentStateSlice: Sendable {
    case exact(Data)
    case int8(StateCodec.Coded)

    var byteCount: Int {
        switch self {
        case .exact(let data): return data.count
        case .int8(let coded): return coded.byteCount
        }
    }
}

/// One QSA timeline in a checkpoint (raw keys or pooled keys): the running
/// fp16 bytes, or the codec's codes and scales.
enum QSAStateSlice: Sendable {
    case exact(Data)
    case int8(StateCodec.Coded)

    var byteCount: Int {
        switch self {
        case .exact(let data): return data.count
        case .int8(let coded): return coded.byteCount
        }
    }
}
