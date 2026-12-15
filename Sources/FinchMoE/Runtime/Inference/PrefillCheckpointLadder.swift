import Foundation

/// A small ladder of state checkpoints at recognised points of a chat
/// (Phase 7): each point holds the state and the token IDs the KV backs at
/// its position, so a later request can find the longest prefix it shares
/// with the current prompt, restore that point, and prefill only the delta.
///
/// The points a session records are deliberately few and coarse — a turn's
/// last whole page before its generation tail, not every token. The KV is
/// positional and is *not* part of a point: a restore rewinds the cursor and
/// the branch's prefill overwrites the stale rows. The state codec makes each
/// point ~29 MB on Qwen 3.8 (~16 MB on 3.6), so the ladder is bounded by both
/// a count and a byte budget.
public struct PrefillCheckpointLadder: Sendable {
    /// Why a point exists. The kind is informational today; the ladder only
    /// matches token prefixes.
    public enum PointKind: Sendable, Equatable {
        /// The system prompt + tools, shared by conversations with the same
        /// head.
        case head
        /// The last whole page before a turn's generation tail.
        case turnBoundary
        /// The state after the last user message, for regenerate.
        case lastUserMessage
        /// A finished reply page, for a mid-reply regenerate.
        case replyPage
        /// A rolling prefill checkpoint (long-prefill cancellation safety).
        case prefill
    }

    public struct Point: Sendable {
        public let kind: PointKind
        /// The KV-backed token IDs `[0, checkpoint.position)`.
        public let tokenIDs: [Int32]
        public let checkpoint: RealForwardRunner.StateCheckpoint

        public var position: Int { checkpoint.position }
    }

    /// The most points held at once; the oldest is dropped first.
    public let capacity: Int
    /// The most coded state held at once. A point that alone exceeds this is
    /// refused rather than evicting everything else.
    public let byteBudget: Int

    /// Oldest first.
    public private(set) var points: [Point] = []

    public init(capacity: Int = 3, byteBudget: Int = 96 << 20) {
        precondition(capacity > 0, "a checkpoint ladder needs at least one slot")
        precondition(byteBudget > 0, "a checkpoint ladder needs a positive budget")
        self.capacity = capacity
        self.byteBudget = byteBudget
    }

    public var byteCount: Int {
        points.reduce(0) { $0 + $1.checkpoint.byteCount }
    }

    /// Record a point. A point with the same token prefix replaces the older
    /// one — same branch, newer state — then the oldest points are evicted
    /// until both bounds hold.
    public mutating func record(kind: PointKind,
                                tokenIDs: [Int32],
                                checkpoint: RealForwardRunner.StateCheckpoint) {
        guard checkpoint.position > 0,
              tokenIDs.count == checkpoint.position,
              checkpoint.byteCount <= byteBudget else { return }
        points.removeAll { $0.tokenIDs == tokenIDs }
        points.append(Point(kind: kind, tokenIDs: tokenIDs, checkpoint: checkpoint))
        while points.count > capacity {
            points.removeFirst()
        }
        while byteCount > byteBudget, points.count > 1 {
            points.removeFirst()
        }
    }

    /// The point sharing the longest strict token prefix with `tokens`, or
    /// nil. A strict prefix is required: a point at the full prompt would
    /// leave nothing to prefill and so no logits for the first token.
    public func match(_ tokens: [Int32]) -> Point? {
        var best: Point?
        for point in points {
            let count = point.tokenIDs.count
            guard count > 0, count < tokens.count else { continue }
            if best != nil, count <= best!.tokenIDs.count { continue }
            guard tokens.prefix(count).elementsEqual(point.tokenIDs) else { continue }
            best = point
        }
        return best
    }

    public mutating func invalidate() {
        points.removeAll()
    }
}

/// Where a session takes its automatic ladder points. Shared by the app and
/// the server so the two cannot drift on the page size or the floor.
public enum PrefillCheckpointPolicy {
    /// Values per page in the automatic point positions.
    public static let pageTokens = 32

    /// The page boundary before the prompt's end: a regenerate re-prefills at
    /// most one page, and the point sits before most templates' reply tail so
    /// its token prefix stays stable across turns. Short prompts skip it —
    /// a point costs a state-sized allocation and re-prefilling 1,024 tokens
    /// is only a few seconds, so the point starts paying for itself past that.
    public static func turnBoundary(promptTokenCount: Int) -> Int? {
        guard promptTokenCount >= 1_024 else { return nil }
        var position = promptTokenCount - promptTokenCount % pageTokens
        if position == promptTokenCount { position -= pageTokens }
        return position > 0 ? position : nil
    }

    /// Every whole 4,096-token mark of a long prompt (a cancelled prefill
    /// retries from the last one), plus the turn boundary, ascending and
    /// deduplicated.
    public static func positions(promptTokenCount: Int,
                                 turnBoundary: Int?) -> [Int] {
        var positions: [Int] = []
        if promptTokenCount > 4_096 {
            for mark in stride(from: 4_096, to: promptTokenCount, by: 4_096) {
                positions.append(mark)
            }
        }
        if let turnBoundary, !positions.contains(turnBoundary) {
            positions.append(turnBoundary)
        }
        return positions
    }
}
