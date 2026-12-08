import Foundation
@preconcurrency import Metal

/// A double-buffered expert file store for cross-layer prefill streaming
/// (Phase 5's ring).
///
/// A layer's routed experts live in one file, so a segment can be the whole
/// file copied verbatim: while layer L's GPU work reads segment A, a
/// background pread fills segment B with layer L+1's file, and the drive runs
/// under the compute instead of gating it. The consumer builds expert views
/// as segment buffer + the expert's own file offset, so nothing downstream
/// changes shape.
///
/// Exactly one fill is in flight at a time and segment `layer % 2` belongs to
/// `layer`: the fill for L+1 starts while L is consumed, and by the time
/// L+2's fill starts, L's GPU work has completed (the prefill layer chain
/// awaits each layer's routed command buffer before the next router runs).
/// A fill reads through a duplicated descriptor with `F_NOCACHE`, so the
/// bytes never enter the page cache and cannot evict decode's working set.
final class RingExpertStore: @unchecked Sendable {
    /// How many layers share the store. Two is the minimum that lets the
    /// next layer fill while the current one is read.
    static let segmentCount = 2

    enum StoreError: Error, CustomStringConvertible {
        case allocationFailed(bytes: Int)
        case fileTooLarge(bytes: Int, segmentBytes: Int)
        case duplicateDescriptorFailed(errno: Int32)
        case readFailed(errno: Int32, offset: Int, requested: Int)
        case unexpectedFillState(layer: Int, segment: Int)

        var description: String {
            switch self {
            case .allocationFailed(let bytes):
                return "ring expert store: \(bytes) B allocation failed"
            case .fileTooLarge(let bytes, let segmentBytes):
                return "ring expert store: layer file is \(bytes) B, segment holds \(segmentBytes) B"
            case .duplicateDescriptorFailed(let code):
                return "ring expert store: dup failed (errno \(code))"
            case .readFailed(let code, let offset, let requested):
                return "ring expert store: pread failed at \(offset) for \(requested) B (errno \(code))"
            case .unexpectedFillState(let layer, let segment):
                return "ring expert store: layer \(layer) fill state is not usable (segment \(segment))"
            }
        }
    }

    struct Segment: @unchecked Sendable {
        let buffer: MTLBuffer
        let bytes: Int
    }

    let segmentBytes: Int
    private let segments: [Segment]
    private let queue = DispatchQueue(label: "finch.moe.expert-ring",
                                      qos: .userInitiated)
    /// Guards `fillState`.
    private let lock = NSLock()
    /// One entry per segment: the layer whose bytes it holds or is filling
    /// (`-1` when empty). A segment's group completes when its fill ends.
    private var filledLayer: [Int]
    private var fillGroup: [DispatchGroup?]
    /// A failed fill's error, rethrown by `waitForFill`.
    private var fillError: [Error?]
    /// Whether a fill is queued or running. Fills are serialized: one layer
    /// ahead is exactly what the pipeline needs, and a second in flight would
    /// only contend with the first for the drive.
    private var fillInFlight = false

    init(device: MTLDevice, segmentBytes: Int) throws {
        precondition(segmentBytes > 0, "a ring segment must hold bytes")
        self.segmentBytes = segmentBytes
        var built: [Segment] = []
        built.reserveCapacity(Self.segmentCount)
        for _ in 0..<Self.segmentCount {
            guard let buffer = device.makeBuffer(length: segmentBytes,
                                                 options: .storageModeShared) else {
                throw StoreError.allocationFailed(bytes: segmentBytes)
            }
            buffer.label = "ring_expert_segment"
            built.append(Segment(buffer: buffer, bytes: segmentBytes))
        }
        self.segments = built
        self.filledLayer = [Int](repeating: -1, count: Self.segmentCount)
        self.fillGroup = [DispatchGroup?](repeating: nil, count: Self.segmentCount)
        self.fillError = [Error?](repeating: nil, count: Self.segmentCount)
    }

    /// The segment buffer for `layer`, or nil when that layer has no fill.
    func buffer(for layer: Int) -> MTLBuffer? {
        let segment = Self.segmentIndex(for: layer)
        lock.lock()
        defer { lock.unlock() }
        guard filledLayer[segment] == layer else { return nil }
        return segments[segment].buffer
    }

    /// Whether the segment for `layer` holds that layer's bytes or is
    /// currently filling them. The layer files are immutable for a run, so a
    /// completed fill stays valid until another layer overwrites the segment.
    func holdsOrFills(layer: Int) -> Bool {
        let segment = Self.segmentIndex(for: layer)
        lock.lock()
        defer { lock.unlock() }
        return filledLayer[segment] == layer
    }

    /// Start reading `length` bytes of `fd` (the layer's expert file) into the
    /// segment for `layer`, on the store's serial queue. The descriptor is
    /// duplicated, so the caller may close or reuse `fd` immediately.
    ///
    /// Returns without waiting. A file larger than a segment is refused here
    /// rather than read partially.
    func beginFill(layer: Int, fd: Int32, length: Int) throws {
        guard length <= segmentBytes else {
            throw StoreError.fileTooLarge(bytes: length, segmentBytes: segmentBytes)
        }
        let segment = Self.segmentIndex(for: layer)
        let duplicated = dup(fd)
        guard duplicated >= 0 else {
            throw StoreError.duplicateDescriptorFailed(errno: errno)
        }
        // The ring exists to keep its bytes out of the page cache; the
        // descriptor is closed when the fill ends.
        _ = fcntl(duplicated, F_NOCACHE, 1)

        let group = DispatchGroup()
        group.enter()
        lock.lock()
        if fillInFlight {
            // Two fills at once would split the drive and delay the one the
            // consumer is waiting for; the caller always fills one layer
            // ahead, so this is a programming error, not a warm path.
            lock.unlock()
            close(duplicated)
            group.leave()
            throw StoreError.unexpectedFillState(layer: layer, segment: segment)
        }
        fillInFlight = true
        filledLayer[segment] = layer
        fillGroup[segment] = group
        fillError[segment] = nil
        lock.unlock()

        let buffer = segments[segment].buffer
        let segmentBytes = segmentBytes
        queue.async { [weak self] in
            var failure: Error?
            do {
                try Self.readWhole(duplicated, into: buffer, length: length,
                                   capacity: segmentBytes)
            } catch {
                failure = error
            }
            close(duplicated)
            guard let self else { return }
            self.lock.lock()
            self.fillInFlight = false
            self.fillError[segment] = failure
            self.lock.unlock()
            group.leave()
        }
    }

    /// Wait for the fill for `layer` to end, and rethrow its failure.
    func waitForFill(layer: Int) throws {
        let segment = Self.segmentIndex(for: layer)
        lock.lock()
        let group = fillGroup[segment]
        lock.unlock()
        guard let group else {
            throw StoreError.unexpectedFillState(layer: layer, segment: segment)
        }
        group.wait()
        lock.lock()
        defer { lock.unlock() }
        guard filledLayer[segment] == layer else {
            throw StoreError.unexpectedFillState(layer: layer, segment: segment)
        }
        if let error = fillError[segment] {
            throw error
        }
    }

    /// Drop every fill's claim on a segment. Called when a prefill ends so a
    /// later chunk cannot mistake a stale segment for its layer.
    func invalidate() {
        queue.sync {}   // let a running fill finish before taking the lock
        lock.lock()
        filledLayer = [Int](repeating: -1, count: Self.segmentCount)
        fillGroup = [DispatchGroup?](repeating: nil, count: Self.segmentCount)
        fillError = [Error?](repeating: nil, count: Self.segmentCount)
        fillInFlight = false
        lock.unlock()
    }

    static func segmentIndex(for layer: Int) -> Int {
        ((layer % segmentCount) + segmentCount) % segmentCount
    }

    private static func readWhole(_ fd: Int32,
                                  into buffer: MTLBuffer,
                                  length: Int,
                                  capacity: Int) throws {
        precondition(length <= capacity)
        let destination = buffer.contents()
        var offset = 0
        while offset < length {
            let read = pread(fd, destination.advanced(by: offset),
                             length - offset, off_t(offset))
            if read < 0 {
                throw StoreError.readFailed(errno: errno, offset: offset,
                                            requested: length - offset)
            }
            if read == 0 { break }   // short file: the rest keeps its old bytes
            offset += read
        }
    }
}
