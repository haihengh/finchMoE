import Testing
import Foundation
@testable import FinchMoE

/// The Phase 7 checkpoint ladder: prefix matching, replacement, and the two
/// bounds. Checkpoints are built directly — their payload is opaque to the
/// ladder, which only cares about the position and the bytes.
@Suite struct PrefillCheckpointLadderTests {
    private func checkpoint(_ position: Int,
                            bytes: Int = 64) -> RealForwardRunner.StateCheckpoint {
        RealForwardRunner.StateCheckpoint(
            position: position,
            decodePositionOffset: 0,
            gdnRecurrent: [.exact(Data(count: bytes))],
            gdnConv: [],
            pleConv: Data(),
            pleConvNext: Data(),
            pleTail: [],
            qsa: nil)
    }

    private func ids(_ count: Int) -> [Int32] {
        (1...count).map(Int32.init)
    }

    @Test func theLongestSharedPrefixWins() {
        var ladder = PrefillCheckpointLadder()
        ladder.record(kind: .turnBoundary, tokenIDs: ids(3),
                      checkpoint: checkpoint(3))
        ladder.record(kind: .turnBoundary, tokenIDs: ids(5),
                      checkpoint: checkpoint(5))

        #expect(ladder.match(ids(5) + [9, 9])?.position == 5)
        #expect(ladder.match(ids(3) + [9])?.position == 3)
        #expect(ladder.match([7, 2, 3, 4]) == nil)
    }

    @Test func aFullLengthMatchIsNotUsable() {
        var ladder = PrefillCheckpointLadder()
        ladder.record(kind: .turnBoundary, tokenIDs: ids(3),
                      checkpoint: checkpoint(3))

        // Nothing would be left to prefill, so there would be no logits.
        #expect(ladder.match(ids(3)) == nil)
        // A point longer than the request cannot match either.
        #expect(ladder.match(ids(2)) == nil)
    }

    @Test func theSamePrefixReplacesTheOlderPoint() {
        var ladder = PrefillCheckpointLadder()
        ladder.record(kind: .turnBoundary, tokenIDs: ids(3),
                      checkpoint: checkpoint(3, bytes: 64))
        ladder.record(kind: .turnBoundary, tokenIDs: ids(3),
                      checkpoint: checkpoint(3, bytes: 128))

        #expect(ladder.points.count == 1)
        #expect(ladder.byteCount == 128)
    }

    @Test func capacityDropsTheOldest() {
        var ladder = PrefillCheckpointLadder(capacity: 2, byteBudget: 1 << 20)
        for count in 1...3 {
            ladder.record(kind: .turnBoundary, tokenIDs: ids(count),
                          checkpoint: checkpoint(count))
        }

        #expect(ladder.points.map(\.position) == [2, 3])
        #expect(ladder.match([1, 9]) == nil,
                "the evicted one-token point must be gone")
        #expect(ladder.match(ids(2) + [9])?.position == 2,
                "the surviving two-token point still matches")
        #expect(ladder.match(ids(2)) == nil,
                "the two-token point is now a full-length match, so unusable")
    }

    @Test func theByteBudgetDropsTheOldest() {
        var ladder = PrefillCheckpointLadder(capacity: 8, byteBudget: 100)
        ladder.record(kind: .turnBoundary, tokenIDs: ids(3),
                      checkpoint: checkpoint(3, bytes: 40))
        ladder.record(kind: .turnBoundary, tokenIDs: ids(4),
                      checkpoint: checkpoint(4, bytes: 40))
        #expect(ladder.points.count == 2)

        ladder.record(kind: .turnBoundary, tokenIDs: ids(5),
                      checkpoint: checkpoint(5, bytes: 40))
        #expect(ladder.points.map(\.position) == [4, 5])
        #expect(ladder.byteCount == 80)
    }

    @Test func anOversizedPointIsRefused() {
        var ladder = PrefillCheckpointLadder(capacity: 2, byteBudget: 100)
        ladder.record(kind: .turnBoundary, tokenIDs: ids(3),
                      checkpoint: checkpoint(3, bytes: 40))
        ladder.record(kind: .turnBoundary, tokenIDs: ids(4),
                      checkpoint: checkpoint(4, bytes: 200))

        #expect(ladder.points.map(\.position) == [3],
                "a point bigger than the whole budget must not evict the rest")
        #expect(ladder.byteCount == 40)
    }

    @Test func recordRefusesInconsistentPoints() {
        var ladder = PrefillCheckpointLadder()
        // The tokens must be exactly what the checkpoint position backs.
        ladder.record(kind: .turnBoundary, tokenIDs: [1, 2],
                      checkpoint: checkpoint(3))
        #expect(ladder.points.isEmpty)
        ladder.record(kind: .turnBoundary, tokenIDs: ids(3),
                      checkpoint: checkpoint(0))
        #expect(ladder.points.isEmpty)
    }

    @Test func invalidateDropsEveryPoint() {
        var ladder = PrefillCheckpointLadder()
        ladder.record(kind: .turnBoundary, tokenIDs: ids(3),
                      checkpoint: checkpoint(3))
        ladder.invalidate()

        #expect(ladder.points.isEmpty)
        #expect(ladder.byteCount == 0)
        #expect(ladder.match(ids(3) + [9]) == nil)
    }
}
