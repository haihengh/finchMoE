import Foundation
import FinchMoE

/// One reply page the UI can offer: a checkpoint captured inside the reply
/// being decoded, so a regenerate from it costs no prefill. The page's state
/// and the logits row sampled at its position were captured together; the
/// row is the distribution for the reply's next token.
///
/// Positions are absolute KV positions, which is what the regenerate request
/// hands back. `replyTokenOffset` and `textLength` are relative to the reply's
/// start, which is what the UI shows and slices.
public struct AppReplyPage: Equatable, Sendable, Identifiable {
    public let position: Int
    /// Tokens generated into the reply before this page.
    public let replyTokenOffset: Int
    /// Visible reply characters emitted before this page.
    public let textLength: Int

    public var id: Int { position }

    public init(position: Int, replyTokenOffset: Int, textLength: Int) {
        self.position = position
        self.replyTokenOffset = replyTokenOffset
        self.textLength = textLength
    }
}

/// The reply pages captured during the last generation, oldest first. Empty
/// when the last run could not capture (a pure-greedy turn runs the fused
/// head, which never writes the logits row a page needs) or when the session
/// no longer holds its KV.
public struct AppReplyPages: Equatable, Sendable {
    public var pages: [AppReplyPage]
    /// Tokens generated into the reply so far.
    public var replyTokenCount: Int
    /// Visible characters the reply has emitted so far.
    public var replyCharacterCount: Int

    public static let empty = AppReplyPages(
        pages: [], replyTokenCount: 0, replyCharacterCount: 0)

    public init(pages: [AppReplyPage],
                replyTokenCount: Int,
                replyCharacterCount: Int) {
        self.pages = pages
        self.replyTokenCount = replyTokenCount
        self.replyCharacterCount = replyCharacterCount
    }

    public var isEmpty: Bool { pages.isEmpty }
}

/// A capability, like the other client protocols: only the in-process client
/// captures reply pages; the AFM and decode-service clients do not.
public protocol AppInferenceReplyPaging: AnyObject {
    /// The reply pages of the most recent generation.
    var replyPages: AppReplyPages { get }
}

/// The reply pages of the most recent generation, bounded by count and by the
/// coded state's bytes. A page is only useful while the KV still backs its
/// prefix, so the store is invalidated by the next turn (or when the session
/// unloads) and truncated to the fork position when a regenerate starts from
/// one of its pages.
struct ReplyPageStore {
    struct Page {
        var position: Int
        /// The whole KV-backed stream `[0, position)`.
        var tokenIDs: [Int32]
        var replyTokenOffset: Int
        var textLength: Int
        var checkpoint: RealForwardRunner.StateCheckpoint
        var logits: Data
    }

    /// The most pages held at once; the oldest is dropped first.
    let capacity: Int
    /// The most coded state held at once. A page that alone exceeds this is
    /// refused rather than evicting everything else. 128 MB matches the
    /// session's checkpoint ladder: it holds the ~98 MB a 32K QSA-coded page
    /// costs on 3.8 (still a useful fork) and six short-context pages.
    let byteBudget: Int
    /// Where the reply starts in the KV stream (the prompt's token count).
    private(set) var replyStart: Int?
    private(set) var pages: [Page] = []

    init(capacity: Int = 6, byteBudget: Int = 128 << 20) {
        precondition(capacity > 0, "a reply-page store needs at least one slot")
        precondition(byteBudget > 0, "a reply-page store needs a positive budget")
        self.capacity = capacity
        self.byteBudget = byteBudget
    }

    var byteCount: Int {
        pages.reduce(0) { $0 + $1.checkpoint.byteCount + $1.logits.count }
    }

    /// Start a fresh reply: the previous generation's pages are dropped and
    /// `promptTokenCount` anchors the reply-relative offsets.
    mutating func begin(promptTokenCount: Int) {
        pages.removeAll()
        replyStart = promptTokenCount
    }

    /// Keep only the pages at or before `position`. A fork rewinds the KV to
    /// that position; pages beyond it describe rows about to be overwritten.
    mutating func truncate(after position: Int) {
        pages.removeAll { $0.position > position }
    }

    mutating func invalidate() {
        pages.removeAll()
        replyStart = nil
    }

    mutating func record(position: Int,
                         tokenIDs: [Int32],
                         textLength: Int,
                         checkpoint: RealForwardRunner.StateCheckpoint,
                         logits: Data) {
        guard let replyStart,
              position > replyStart,
              tokenIDs.count == position,
              checkpoint.position == position,
              checkpoint.byteCount <= byteBudget else { return }
        let page = Page(position: position,
                        tokenIDs: tokenIDs,
                        replyTokenOffset: position - replyStart,
                        textLength: textLength,
                        checkpoint: checkpoint,
                        logits: logits)
        pages.removeAll { $0.position == position }
        pages.append(page)
        while pages.count > capacity {
            pages.removeFirst()
        }
        while byteCount > byteBudget, pages.count > 1 {
            pages.removeFirst()
        }
    }

    func page(at position: Int) -> Page? {
        pages.first { $0.position == position }
    }

    /// The snapshot the UI reads. `replyTokenCount` is positions generated
    /// into the reply; the last page's offset plus the tokens after it is not
    /// tracked here, so the caller passes what the generation reported.
    func snapshot(replyTokenCount: Int, replyCharacterCount: Int) -> AppReplyPages {
        AppReplyPages(
            pages: pages.map {
                AppReplyPage(position: $0.position,
                             replyTokenOffset: $0.replyTokenOffset,
                             textLength: $0.textLength)
            },
            replyTokenCount: replyTokenCount,
            replyCharacterCount: replyCharacterCount)
    }
}
