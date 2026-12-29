import Foundation
import Testing
@testable import FinchMoEAppCore
@testable import FinchMoE

@Suite struct ReplyPageStoreTests {
    private func checkpoint(position: Int, bytes: Int = 8) -> RealForwardRunner.StateCheckpoint {
        RealForwardRunner.StateCheckpoint(
            position: position,
            decodePositionOffset: 0,
            gdnRecurrent: [],
            gdnConv: [Data(repeating: 0, count: bytes)],
            pleConv: Data(),
            pleConvNext: Data(),
            pleTail: [],
            qsa: nil)
    }

    private func logits() -> Data { Data(repeating: 0, count: 16) }

    @Test func pagesCarryTheirReplyOffsets() throws {
        var store = ReplyPageStore()
        store.begin(promptTokenCount: 100)
        store.record(position: 132,
                     tokenIDs: Array(repeating: 7, count: 132),
                     textLength: 24,
                     checkpoint: checkpoint(position: 132),
                     logits: logits())

        let page = try #require(store.page(at: 132))
        #expect(page.replyTokenOffset == 32)
        #expect(page.textLength == 24)
        #expect(page.tokenIDs.count == 132)

        let snapshot = store.snapshot(replyTokenCount: 40, replyCharacterCount: 30)
        #expect(snapshot.pages == [AppReplyPage(position: 132,
                                                replyTokenOffset: 32,
                                                textLength: 24)])
        #expect(snapshot.replyTokenCount == 40)
        #expect(snapshot.replyCharacterCount == 30)
    }

    @Test func beginningAReplyDropsThePreviousPages() {
        var store = ReplyPageStore()
        store.begin(promptTokenCount: 4)
        store.record(position: 36,
                     tokenIDs: Array(repeating: 1, count: 36),
                     textLength: 8,
                     checkpoint: checkpoint(position: 36),
                     logits: logits())
        #expect(!store.pages.isEmpty)

        store.begin(promptTokenCount: 50)
        #expect(store.pages.isEmpty)
        // A page at or before the new prompt is not a reply page.
        store.record(position: 50,
                     tokenIDs: Array(repeating: 1, count: 50),
                     textLength: 8,
                     checkpoint: checkpoint(position: 50),
                     logits: logits())
        #expect(store.pages.isEmpty)
    }

    @Test func truncationKeepsOnlyPagesBehindTheFork() {
        var store = ReplyPageStore()
        store.begin(promptTokenCount: 10)
        for position in [42, 74, 106] {
            store.record(position: position,
                         tokenIDs: Array(repeating: 1, count: position),
                         textLength: position - 10,
                         checkpoint: checkpoint(position: position),
                         logits: logits())
        }
        store.truncate(after: 74)
        #expect(store.pages.map(\.position) == [42, 74])
    }

    @Test func theNewestPagesSurviveTheCountBound() {
        var store = ReplyPageStore(capacity: 2, byteBudget: 1 << 20)
        store.begin(promptTokenCount: 0)
        for position in [64, 128, 192] {
            store.record(position: position,
                         tokenIDs: Array(repeating: 1, count: position),
                         textLength: position,
                         checkpoint: checkpoint(position: position),
                         logits: logits())
        }
        #expect(store.pages.map(\.position) == [128, 192])
    }

    @Test func anOversizedPageIsRefusedRatherThanEvictingEveryPage() {
        var store = ReplyPageStore(capacity: 4, byteBudget: 32)
        store.begin(promptTokenCount: 0)
        store.record(position: 64,
                     tokenIDs: Array(repeating: 1, count: 64),
                     textLength: 4,
                     checkpoint: checkpoint(position: 64, bytes: 8),
                     logits: logits())
        #expect(store.pages.count == 1)

        // 40 bytes of coded state alone exceeds the 32-byte budget; the page
        // is refused and the surviving one is untouched.
        store.record(position: 128,
                     tokenIDs: Array(repeating: 1, count: 128),
                     textLength: 8,
                     checkpoint: checkpoint(position: 128, bytes: 40),
                     logits: logits())
        #expect(store.pages.map(\.position) == [64])
    }

    @Test func aPageNeedsTheFullPrefixItClaimed() {
        var store = ReplyPageStore()
        store.begin(promptTokenCount: 10)
        store.record(position: 42,
                     tokenIDs: Array(repeating: 1, count: 40),
                     textLength: 8,
                     checkpoint: checkpoint(position: 42),
                     logits: logits())
        #expect(store.pages.isEmpty)
    }

    @Test func theDefaultStoreHoldsALongContextPage() {
        // A 32K QSA-coded page on 3.8 is ~98 MB. The default budget must not
        // refuse the only page a long-context reply could offer.
        var store = ReplyPageStore()
        #expect(store.byteBudget == 128 << 20)
        store.begin(promptTokenCount: 4_096)
        store.record(position: 4_100,
                     tokenIDs: Array(repeating: 1, count: 4_100),
                     textLength: 8,
                     checkpoint: checkpoint(position: 4_100, bytes: 100 << 20),
                     logits: logits())
        #expect(store.page(at: 4_100) != nil)
    }

    @Test func invalidatingDropsTheAnchorToo() {
        var store = ReplyPageStore()
        store.begin(promptTokenCount: 10)
        store.record(position: 42,
                     tokenIDs: Array(repeating: 1, count: 42),
                     textLength: 8,
                     checkpoint: checkpoint(position: 42),
                     logits: logits())
        store.invalidate()
        #expect(store.pages.isEmpty)
        store.record(position: 42,
                     tokenIDs: Array(repeating: 1, count: 42),
                     textLength: 8,
                     checkpoint: checkpoint(position: 42),
                     logits: logits())
        #expect(store.pages.isEmpty)
    }
}
