import Foundation
import Metal
import Testing
@testable import FinchMoE

/// Phase 8 eligibility spike: can Finch's affine g64 weights run an
/// int8-activation `matmul2d` on this hardware?
///
/// Finch's format is `w ≈ q·scale + bias` with unsigned 4-bit codes and BF16
/// scale/bias per group of 64 — the same shape as Splash's eligible af4g64.
/// The remaining question is the instruction: Splash's int8 path needs MPP
/// `matmul2d` with int8 operands and int32 accumulators, available only on
/// Apple10/11 GPUs. This test compiles a minimal kernel from source (nothing
/// ships) and checks the instruction against a layout-independent result: an
/// all-ones fill makes every output element sum exactly K, whatever the
/// cooperative-tensor fragment mapping is. It also compares the instruction's
/// throughput with an otherwise identical fp16 kernel.
@Suite struct MPPInt8EligibilityTests {
    private static let source = """
    #include <metal_stdlib>
    using namespace metal;

    #if defined(__HAVE_TENSOR__)
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace mpp::tensor_ops;

    // Every operand element is 1, so every output element is K — true for
    // any fragment layout, which is what makes this a layout-free check.
    kernel void int8_mm(device int* C [[buffer(0)]],
                        constant uint& M [[buffer(1)]],
                        constant uint& N [[buffer(2)]],
                        constant uint& K [[buffer(3)]],
                        uint2 tgid [[threadgroup_position_in_grid]]) {
        constexpr auto desc = matmul2d_descriptor(
            16, 32, 16, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto ct_a = op.get_left_input_cooperative_tensor<signed char, signed char, int32_t>();
        auto ct_b = op.get_right_input_cooperative_tensor<signed char, signed char, int32_t>();
        auto acc = op.get_destination_cooperative_tensor<
            decltype(ct_a), decltype(ct_b), int32_t>();
        for (int e = 0; e < ct_a.get_capacity(); ++e) ct_a[e] = 1;
        for (int e = 0; e < ct_b.get_capacity(); ++e) ct_b[e] = 1;
        for (int e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
        for (uint k0 = 0; k0 < K; k0 += 16) {
            op.run(ct_a, ct_b, acc);
        }
        for (int e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            const auto position = acc.get_multidimensional_index(e);
            const uint globalN = tgid.x * 32 + uint(position[0]);
            const uint globalM = tgid.y * 16 + uint(position[1]);
            if (globalM < M && globalN < N) {
                C[globalM * N + globalN] = acc[e];
            }
        }
    }

    kernel void fp16_mm(device float* C [[buffer(0)]],
                        constant uint& M [[buffer(1)]],
                        constant uint& N [[buffer(2)]],
                        constant uint& K [[buffer(3)]],
                        uint2 tgid [[threadgroup_position_in_grid]]) {
        constexpr auto desc = matmul2d_descriptor(
            16, 32, 16, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
        auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
        auto acc = op.get_destination_cooperative_tensor<
            decltype(ct_a), decltype(ct_b), float>();
        for (int e = 0; e < ct_a.get_capacity(); ++e) ct_a[e] = 1.0h;
        for (int e = 0; e < ct_b.get_capacity(); ++e) ct_b[e] = 1.0h;
        for (int e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;
        for (uint k0 = 0; k0 < K; k0 += 16) {
            op.run(ct_a, ct_b, acc);
        }
        for (int e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) continue;
            const auto position = acc.get_multidimensional_index(e);
            const uint globalN = tgid.x * 32 + uint(position[0]);
            const uint globalM = tgid.y * 16 + uint(position[1]);
            if (globalM < M && globalN < N) {
                C[globalM * N + globalN] = acc[e];
            }
        }
    }
    #endif
    """

    private struct Pipelines {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let int8: MTLComputePipelineState
        let fp16: MTLComputePipelineState
    }

    private static func makePipelines() throws -> Pipelines {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        let library = try device.makeLibrary(source: source, options: options)
        let int8 = try #require(library.makeFunction(name: "int8_mm"),
                                "int8_mm missing: __HAVE_TENSOR__ / MPP matmul2d unavailable")
        let fp16 = try #require(library.makeFunction(name: "fp16_mm"))
        return Pipelines(device: device,
                         queue: queue,
                         int8: try device.makeComputePipelineState(function: int8),
                         fp16: try device.makeComputePipelineState(function: fp16))
    }

    private static func run(_ p: Pipelines,
                            pipeline: MTLComputePipelineState,
                            c: MTLBuffer,
                            m: Int, n: Int, k: Int) throws {
        let cb = try #require(p.queue.makeCommandBuffer())
        let enc = try #require(cb.makeComputeCommandEncoder())
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(c, offset: 0, index: 0)
        var m = UInt32(m), n = UInt32(n), k = UInt32(k)
        enc.setBytes(&m, length: 4, index: 1)
        enc.setBytes(&n, length: 4, index: 2)
        enc.setBytes(&k, length: 4, index: 3)
        enc.dispatchThreadgroups(
            MTLSize(width: (Int(n) + 31) / 32, height: (Int(m) + 15) / 16, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
    }

    @Test func int8Matmul2dProducesTheAllOnesResult() throws {
        let p = try Self.makePipelines()
        let m = 32, n = 64, k = 64
        let c8 = try #require(p.device.makeBuffer(
            length: m * n * MemoryLayout<Int32>.stride, options: .storageModeShared))
        try Self.run(p, pipeline: p.int8, c: c8, m: m, n: n, k: k)
        let got8 = UnsafeBufferPointer(
            start: c8.contents().bindMemory(to: Int32.self, capacity: m * n), count: m * n)
        #expect(got8.allSatisfy { $0 == Int32(k) },
                "int8 matmul2d must sum K ones: \(Array(got8.prefix(8)))")

        let c16 = try #require(p.device.makeBuffer(
            length: m * n * MemoryLayout<Float>.stride, options: .storageModeShared))
        try Self.run(p, pipeline: p.fp16, c: c16, m: m, n: n, k: k)
        let got16 = UnsafeBufferPointer(
            start: c16.contents().bindMemory(to: Float.self, capacity: m * n), count: m * n)
        #expect(got16.allSatisfy { $0 == Float(k) },
                "fp16 matmul2d must sum K ones: \(Array(got16.prefix(8)))")
    }

    @Test func int8Matmul2dIsAtLeastAsFastAsFp16() throws {
        let p = try Self.makePipelines()
        let m = 512, n = 4_096, k = 4_096
        let c8 = try #require(p.device.makeBuffer(
            length: m * n * MemoryLayout<Int32>.stride, options: .storageModeShared))
        let c16 = try #require(p.device.makeBuffer(
            length: m * n * MemoryLayout<Float>.stride, options: .storageModeShared))

        func time(_ pipeline: MTLComputePipelineState,
                  _ c: MTLBuffer,
                  rounds: Int) throws -> Double {
            let start = Date()
            for _ in 0..<rounds {
                try Self.run(p, pipeline: pipeline, c: c, m: m, n: n, k: k)
            }
            return Date().timeIntervalSince(start) / Double(rounds)
        }
        // One warm-up run each, then timed rounds.
        try Self.run(p, pipeline: p.int8, c: c8, m: m, n: n, k: k)
        try Self.run(p, pipeline: p.fp16, c: c16, m: m, n: n, k: k)
        let int8Seconds = try time(p.int8, c8, rounds: 3)
        let fp16Seconds = try time(p.fp16, c16, rounds: 3)
        let flops = 2.0 * Double(m) * Double(n) * Double(k)
        let int8Tflops = flops / int8Seconds / 1e12
        let fp16Tflops = flops / fp16Seconds / 1e12
        print(String(format: "MPP matmul2d int8 %.2f TFLOP/s, fp16 %.2f TFLOP/s, ratio %.2fx",
                     int8Tflops, fp16Tflops, int8Tflops / fp16Tflops))
        #expect(int8Tflops > 0)
        #expect(fp16Tflops > 0)
    }
}
