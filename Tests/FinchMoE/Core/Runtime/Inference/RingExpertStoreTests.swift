import Testing
import Foundation
import Metal
@testable import FinchMoE

/// The Phase 5 ring store: a whole layer file copied into alternating
/// segments, one fill in flight, and the descriptor kept independent of the
/// caller's. The views built on top are buffer + expert offset, so the store
/// itself only has to get the bytes and the lifetime right.
@Suite struct RingExpertStoreTests {
    private func temporaryFile(bytes: Int,
                               seed: UInt8 = 0x5A) throws
        -> (url: URL, fd: Int32, data: Data) {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("ring-store-\(UUID().uuidString).bin")
        var data = Data(count: bytes)
        for i in 0..<bytes {
            data[i] = seed &+ UInt8(truncatingIfNeeded: i / 7)
        }
        try data.write(to: url)
        let fd = open(url.path, O_RDONLY)
        try #require(fd >= 0)
        return (url, fd, data)
    }

    private func makeStore(bytes: Int) throws -> RingExpertStore {
        let device = try #require(MTLCreateSystemDefaultDevice())
        return try RingExpertStore(device: device, segmentBytes: bytes)
    }

    @Test func aFillCopiesTheLayerFileAndAlternatesSegments() throws {
        let file = try temporaryFile(bytes: 192 * 1024)
        defer { close(file.fd); try? FileManager.default.removeItem(at: file.url) }
        let store = try makeStore(bytes: file.data.count)

        try store.beginFill(layer: 0, fd: file.fd, length: file.data.count)
        try store.waitForFill(layer: 0)

        let buffer = try #require(store.buffer(for: 0))
        let read = Data(bytes: buffer.contents(), count: file.data.count)
        #expect(read == file.data)
        #expect(store.buffer(for: 1) == nil, "layer 1 has no fill yet")

        // layer 2 reuses layer 0's segment; the file's bytes are rewritten.
        let first = try #require(store.buffer(for: 0))
        try store.beginFill(layer: 2, fd: file.fd, length: file.data.count)
        try store.waitForFill(layer: 2)
        #expect(store.buffer(for: 2) === first)
        #expect(store.buffer(for: 0) == nil,
                "segment 0 now holds layer 2, not layer 0")
    }

    @Test func onlyOneFillMayBeInFlight() throws {
        let file = try temporaryFile(bytes: 64 * 1024)
        defer { close(file.fd); try? FileManager.default.removeItem(at: file.url) }
        let store = try makeStore(bytes: file.data.count)

        try store.beginFill(layer: 0, fd: file.fd, length: file.data.count)
        #expect(throws: RingExpertStore.StoreError.self) {
            try store.beginFill(layer: 1, fd: file.fd, length: file.data.count)
        }
        try store.waitForFill(layer: 0)
    }

    @Test func anOversizedFileIsRefusedBeforeAnyRead() throws {
        let file = try temporaryFile(bytes: 128 * 1024)
        defer { close(file.fd); try? FileManager.default.removeItem(at: file.url) }
        let store = try makeStore(bytes: 64 * 1024)

        #expect(throws: RingExpertStore.StoreError.self) {
            try store.beginFill(layer: 0, fd: file.fd, length: file.data.count)
        }
        #expect(store.buffer(for: 0) == nil)
    }

    @Test func theCallerMayCloseItsDescriptorImmediately() throws {
        let file = try temporaryFile(bytes: 32 * 1024)
        let store = try makeStore(bytes: file.data.count)
        try store.beginFill(layer: 1, fd: file.fd, length: file.data.count)
        close(file.fd)
        defer { try? FileManager.default.removeItem(at: file.url) }
        try store.waitForFill(layer: 1)

        let buffer = try #require(store.buffer(for: 1))
        let read = Data(bytes: buffer.contents(), count: file.data.count)
        #expect(read == file.data)
    }

    @Test func invalidateDropsEveryClaim() throws {
        let file = try temporaryFile(bytes: 16 * 1024)
        defer { close(file.fd); try? FileManager.default.removeItem(at: file.url) }
        let store = try makeStore(bytes: file.data.count)
        try store.beginFill(layer: 0, fd: file.fd, length: file.data.count)
        try store.waitForFill(layer: 0)

        store.invalidate()
        #expect(store.buffer(for: 0) == nil)
    }

    @Test func segmentsAlternateByLayer() {
        #expect(RingExpertStore.segmentIndex(for: 0) == 0)
        #expect(RingExpertStore.segmentIndex(for: 1) == 1)
        #expect(RingExpertStore.segmentIndex(for: 2) == 0)
        #expect(RingExpertStore.segmentIndex(for: 3) == 1)
    }
}
