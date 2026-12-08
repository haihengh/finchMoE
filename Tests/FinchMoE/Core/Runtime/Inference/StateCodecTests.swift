import Testing
import Foundation
@testable import FinchMoE

/// The Phase 7 int8 state codec (Splash's cached-state format): a block of 32
/// fp32 values shares a bf16 scale, and each code restores within half that
/// scale. The corner cases are the ones the running state can actually hold:
/// zero blocks (a fresh layer) and non-finite blocks (a diverged one).
@Suite struct StateCodecTests {

    @Test func roundTripStaysInsideHalfAScale() throws {
        let count = 1024
        var x = [Float](repeating: 0, count: count)
        for i in 0..<count {
            // Deterministic, spanning signs and magnitudes, with a small
            // offset so no block is accidentally all zeros.
            x[i] = Float(sin(Double(i) * 0.37)) * 3 + Float(i % 7) * 0.01
        }
        let coded = try #require(x.withUnsafeBytes {
            StateCodec.encode(fp32: $0.baseAddress!, valueCount: count)
        })
        #expect(coded.valueCount == count)
        #expect(coded.codes.count == count)
        #expect(coded.scales.count == count / StateCodec.blockValues * 2)

        var y = [Float](repeating: .nan, count: count)
        y.withUnsafeMutableBytes { StateCodec.decode(coded, into: $0.baseAddress!) }

        coded.scales.withUnsafeBytes { raw in
            let scale = raw.bindMemory(to: UInt16.self)
            for b in 0..<(count / StateCodec.blockValues) {
                let wide = Quantization.bf16ToFloat(scale[b])
                let base = b * StateCodec.blockValues
                for i in 0..<StateCodec.blockValues {
                    let error = abs(x[base + i] - y[base + i])
                    #expect(error <= 0.5 * wide + 1e-6,
                            "block \(b) value \(i): \(x[base + i]) coded to \(y[base + i]) (scale \(wide))")
                }
            }
        }
    }

    /// The QSA key timelines are fp16; the same block codec must hold there
    /// too, with the buffer's fp16 rounding as the only extra step.
    @Test func fp16RoundTripStaysInsideHalfAScale() throws {
        let count = 512
        var x = [Float16](repeating: 0, count: count)
        for i in 0..<count {
            x[i] = Float16(Float(sin(Double(i) * 0.29)) * 2)
        }
        let coded = try #require(x.withUnsafeBytes {
            StateCodec.encode(fp16: $0.baseAddress!, valueCount: count)
        })
        #expect(coded.byteCount < count * MemoryLayout<Float16>.size,
                "coding fp16 must shrink it")

        var y = [Float16](repeating: .nan, count: count)
        y.withUnsafeMutableBytes { StateCodec.decode(coded, intoFP16: $0.baseAddress!) }
        coded.scales.withUnsafeBytes { raw in
            let scale = raw.bindMemory(to: UInt16.self)
            for b in 0..<(count / StateCodec.blockValues) {
                let wide = Quantization.bf16ToFloat(scale[b])
                let base = b * StateCodec.blockValues
                for i in 0..<StateCodec.blockValues {
                    // Half a scale, plus the fp16 store rounding (≤ 1e-3 at
                    // these magnitudes).
                    let error = abs(Float(x[base + i]) - Float(y[base + i]))
                    #expect(error <= 0.5 * wide + 0.002,
                            "block \(b) value \(i): \(x[base + i]) coded to \(y[base + i])")
                }
            }
        }
    }

    @Test func zeroBlockRestoresExactly() throws {
        let count = 64
        let x = [Float](repeating: 0, count: count)
        let coded = try #require(x.withUnsafeBytes {
            StateCodec.encode(fp32: $0.baseAddress!, valueCount: count)
        })
        var y = [Float](repeating: .nan, count: count)
        y.withUnsafeMutableBytes { StateCodec.decode(coded, into: $0.baseAddress!) }
        #expect(y == x, "a zero block must restore as zeros, not NaN")
    }

    @Test func nonFiniteBlockRestoresAsNaN() throws {
        let count = 96
        var x = (0..<count).map { Float($0) + 1 }
        x[40] = .nan          // the middle block (values 32..63)
        let coded = try #require(x.withUnsafeBytes {
            StateCodec.encode(fp32: $0.baseAddress!, valueCount: count)
        })
        var y = [Float](repeating: 0, count: count)
        y.withUnsafeMutableBytes { StateCodec.decode(coded, into: $0.baseAddress!) }
        for i in 32..<64 {
            #expect(y[i].isNaN, "value \(i) of the NaN block restored as \(y[i])")
        }
        #expect(y[0].isFinite && y[95].isFinite,
                "a non-finite block must not poison its neighbours")
    }

    @Test func nonBlockCountsAreRefused() {
        let x = [Float](repeating: 1, count: 10)
        #expect(x.withUnsafeBytes {
            StateCodec.encode(fp32: $0.baseAddress!, valueCount: x.count)
        } == nil, "10 values cannot be coded in 32-value blocks")
        #expect(x.withUnsafeBytes {
            StateCodec.encode(fp32: $0.baseAddress!, valueCount: 0)
        } == nil)
    }
}
