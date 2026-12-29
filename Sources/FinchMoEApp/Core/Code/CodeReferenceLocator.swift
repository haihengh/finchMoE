import Foundation

/// One workspace file pulled into a Code turn because the request named it
/// (by path or by a symbol it contains). It is project data, like the
/// workspace snapshot, and is bounded by the caller's character budget.
public struct CodeReference: Equatable, Sendable {
    public var path: String
    public var text: String
    public var truncated: Bool
    public var matchedTerms: [String]

    public init(path: String,
                text: String,
                truncated: Bool,
                matchedTerms: [String]) {
        self.path = path
        self.text = text
        self.truncated = truncated
        self.matchedTerms = matchedTerms
    }
}

/// A read-only codebase lookup that runs before a Code turn: it finds files
/// whose path or contents mention a path, symbol, or natural-language word
/// from the user's request, so the model can reference code it was not
/// already handed. A path the user spells out is read even from generated
/// folders such as `dist/`. It never leaves the workspace, skips hidden and
/// generated folders during the scan, and bounds how many files it scans and
/// how much text it returns.
public struct CodeReferenceLocator: Sendable {
    public struct Limits: Equatable, Sendable {
        public var maximumFileCount: Int
        public var maximumFileCharacters: Int
        public var maximumTotalCharacters: Int
        public var maximumScannedFiles: Int
        public var maximumScannedBytes: Int
        public var maximumFileBytes: Int
        public var maximumTerms: Int
        public var maximumKeywords: Int

        public init(maximumFileCount: Int = 4,
                    maximumFileCharacters: Int = 3_000,
                    maximumTotalCharacters: Int = 7_000,
                    maximumScannedFiles: Int = 2_000,
                    maximumScannedBytes: Int = 8 * 1024 * 1024,
                    maximumFileBytes: Int = 512 * 1024,
                    maximumTerms: Int = 8,
                    maximumKeywords: Int = 14) {
            self.maximumFileCount = maximumFileCount
            self.maximumFileCharacters = maximumFileCharacters
            self.maximumTotalCharacters = maximumTotalCharacters
            self.maximumScannedFiles = maximumScannedFiles
            self.maximumScannedBytes = maximumScannedBytes
            self.maximumFileBytes = maximumFileBytes
            self.maximumTerms = maximumTerms
            self.maximumKeywords = maximumKeywords
        }
    }

    private static let pathExtensions: Set<String> = [
        "swift", "py", "pyi", "js", "mjs", "cjs", "ts", "tsx", "jsx",
        "json", "jsonl", "md", "markdown", "html", "htm", "css", "scss",
        "sh", "zsh", "bash", "yml", "yaml", "toml", "txt", "xml", "sql",
        "astro", "svelte", "vue",
        "c", "h", "cpp", "hpp", "rs", "go", "java", "kt", "rb", "php",
        "pl", "lua", "r", "m", "mm",
    ]

    public init() {}

    public func locate(workspace: URL,
                       request: String,
                       excluding excludedPaths: Set<String> = [],
                       limits: Limits = Limits()) -> [CodeReference] {
        let terms = Self.terms(in: request, limit: limits.maximumTerms)
        let keywords = Self.keywords(in: request, limit: limits.maximumKeywords)
        let phrases = Self.phrases(in: request)
        guard !terms.isEmpty || !phrases.isEmpty || !keywords.isEmpty else {
            return []
        }
        let symbolTerms = terms.filter { !$0.contains("/") }
        let searchKeywords = keywords.filter { keyword in
            !symbolTerms.contains { $0.caseInsensitiveCompare(keyword) == .orderedSame }
                && !terms.contains { $0.caseInsensitiveCompare(keyword) == .orderedSame }
        }
        let searchContent = !symbolTerms.isEmpty || !searchKeywords.isEmpty
        let root = workspace.standardizedFileURL.resolvingSymlinksInPath()
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: root.path,
                                            isDirectory: &isDirectory),
              isDirectory.boolValue else { return [] }

        struct Candidate {
            var path: String
            var score: Int
            var text: String
            var matched: [String]
        }
        var candidates: [Candidate] = []
        var candidatePaths = Set<String>()
        var texts: [String: String] = [:]
        var scanned = 0
        var readBytes = 0

        // A path the user names explicitly is read even when it lives in a
        // generated folder such as dist/ — that is often the reference the
        // user is asking the edit to match.
        for term in terms where term.contains("/") {
            guard let relative = Self.relativePath(forTerm: term, root: root),
                  !excludedPaths.contains(relative),
                  !candidatePaths.contains(relative) else { continue }
            let url = root.appendingPathComponent(relative).standardizedFileURL
            guard let values = try? url.resourceValues(
                    forKeys: [.isDirectoryKey, .fileSizeKey]),
                  values.isDirectory != true,
                  CodeFileService.kind(for: relative).isTextual,
                  let size = values.fileSize,
                  size <= limits.maximumFileBytes,
                  let text = try? String(contentsOf: url, encoding: .utf8)
            else { continue }
            candidatePaths.insert(relative)
            texts[relative] = text
            readBytes += size
            candidates.append(Candidate(path: relative,
                                        score: 100 + Self.sourceBonus(relative),
                                        text: text, matched: [term]))
        }

        func walk(_ directory: URL, prefix: String) {
            guard scanned < limits.maximumScannedFiles,
                  readBytes < limits.maximumScannedBytes else { return }
            guard let children = try? FileManager.default.contentsOfDirectory(
                at: directory,
                includingPropertiesForKeys: [.isDirectoryKey,
                                             .isSymbolicLinkKey,
                                             .fileSizeKey],
                options: [.skipsHiddenFiles]) else { return }
            for child in children {
                guard scanned < limits.maximumScannedFiles else { return }
                let name = child.lastPathComponent
                if name.hasPrefix(".") { continue }
                let values = try? child.resourceValues(
                    forKeys: [.isDirectoryKey, .isSymbolicLinkKey,
                              .fileSizeKey])
                if values?.isSymbolicLink == true { continue }
                let relative = prefix.isEmpty ? name : prefix + "/" + name
                if values?.isDirectory == true {
                    if CodeFileService.ignoredDirectoryNames.contains(name)
                        || CodeWorkspaceScanner.promptIgnoredDirectoryNames
                            .contains(name) {
                        continue
                    }
                    walk(child, prefix: relative)
                    continue
                }
                scanned += 1
                if excludedPaths.contains(relative)
                    || candidatePaths.contains(relative) { continue }
                guard CodeFileService.kind(for: relative).isTextual else {
                    continue
                }
                if let size = values?.fileSize,
                   size > limits.maximumFileBytes {
                    continue
                }
                let pathScore = Self.pathScore(relative,
                                               terms: terms + searchKeywords,
                                               phrases: phrases)
                if pathScore == 0 && !searchContent { continue }
                let fileBytes = values?.fileSize ?? 0
                guard readBytes + fileBytes <= limits.maximumScannedBytes else {
                    continue
                }
                guard let text = try? String(contentsOf: child,
                                             encoding: .utf8) else {
                    continue
                }
                readBytes += fileBytes
                texts[relative] = text
                let (contentScore, matched) = searchContent
                    ? Self.contentScore(text, terms: symbolTerms,
                                        keywords: searchKeywords)
                    : (0, [])
                let matchedScore = pathScore + contentScore
                guard matchedScore > 0 else { continue }
                let score = matchedScore + Self.sourceBonus(relative)
                candidatePaths.insert(relative)
                candidates.append(Candidate(path: relative,
                                            score: score,
                                            text: text,
                                            matched: matched))
            }
        }
        walk(root, prefix: "")

        // Editing a component usually means editing its importer too (the
        // page or layout that passes its props). Pull those files in when
        // they are already scanned.
        let stems = Set(candidates
            .sorted { $0.score > $1.score }
            .prefix(max(4, limits.maximumFileCount))
            .map { (($0.path as NSString).lastPathComponent as NSString)
                .deletingPathExtension }
            .filter { !$0.isEmpty })
        if !stems.isEmpty {
            for (path, text) in texts where !candidatePaths.contains(path) {
                for stem in stems {
                    if text.contains("/\(stem).")
                        || text.contains("/\(stem)\"")
                        || text.contains("/\(stem)'") {
                        candidatePaths.insert(path)
                        candidates.append(Candidate(path: path,
                                                    score: 6 + Self.sourceBonus(path),
                                                    text: text,
                                                    matched: [stem]))
                        break
                    }
                }
            }
        }

        // A vague follow-up ("still doesn't look right") can match nothing by
        // keyword. Fall back to the project's entry files so the model still
        // sees the page it is being asked about.
        if candidates.isEmpty {
            let entryPaths = [
                "src/pages/index.astro", "src/pages/index.tsx",
                "src/pages/index.jsx", "src/App.astro", "src/App.tsx",
                "src/App.jsx", "app/page.tsx", "app/page.jsx",
                "src/main.ts", "src/main.tsx", "src/main.js",
                "src/layouts/Layout.astro", "src/styles/global.css",
                "index.html", "main.py", "app.py", "src/main.py",
                "App.swift", "Sources/App/main.swift",
            ]
            for relative in entryPaths {
                guard candidates.count < limits.maximumFileCount,
                      !excludedPaths.contains(relative),
                      !candidatePaths.contains(relative),
                      CodeFileService.kind(for: relative).isTextual else {
                    continue
                }
                let url = root.appendingPathComponent(relative)
                guard let values = try? url.resourceValues(
                        forKeys: [.isDirectoryKey, .fileSizeKey]),
                      values.isDirectory != true,
                      let size = values.fileSize,
                      size <= limits.maximumFileBytes,
                      let text = try? String(contentsOf: url,
                                             encoding: .utf8)
                else { continue }
                candidatePaths.insert(relative)
                candidates.append(Candidate(
                    path: relative,
                    score: 1 + Self.sourceBonus(relative),
                    text: text, matched: []))
            }
        }

        candidates.sort { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            return lhs.path.localizedStandardCompare(rhs.path)
                == .orderedAscending
        }

        let excerptTerms = terms + searchKeywords
        var results: [CodeReference] = []
        var used = 0
        for (index, candidate) in candidates.enumerated() {
            guard results.count < limits.maximumFileCount,
                  used < limits.maximumTotalCharacters else { break }
            // Share the remaining budget across the candidates that can
            // still fit. Keep a floor for every later candidate so one or
            // two huge files cannot consume the whole reference budget before
            // a smaller relevant file (e.g. ProductGrid.tsx) is shown in
            // full; the top candidate can still use unused headroom for a
            // large file the request names directly.
            let remainingTotal = limits.maximumTotalCharacters - used
            let remainingCandidates = max(1, min(
                candidates.count - index,
                limits.maximumFileCount - results.count))
            let fairShare = remainingTotal / remainingCandidates
            let floorForLater = min(6_000, fairShare)
            let headroom = remainingTotal
                - floorForLater * (remainingCandidates - 1)
            let budget = min(limits.maximumFileCharacters,
                             min(remainingTotal, max(fairShare, headroom)))
            guard budget >= 200 else { break }
            let excerpt = Self.excerpt(candidate.text,
                                       terms: excerptTerms,
                                       budget: budget)
            results.append(CodeReference(path: candidate.path,
                                         text: excerpt.text,
                                         truncated: excerpt.truncated,
                                         matchedTerms: candidate.matched))
            used += excerpt.text.count
        }
        return results
    }

    // MARK: - Terms

    /// Paths and symbols named in the request. Ordinary prose words are
    /// ignored: a term is a path, a dotted name, a snake_case name, or a
    /// camelCase/PascalCase identifier.
    public static func terms(in request: String, limit: Int = 8) -> [String] {
        var terms: [String] = []
        var seen = Set<String>()
        func add(_ raw: String) {
            var term = raw.trimmingCharacters(
                in: CharacterSet(charactersIn: "\"'`()[]{}<>.,;:!?"))
            guard term.count >= 3 else { return }
            if term.hasPrefix("./") { term.removeFirst(2) }
            guard !term.isEmpty,
                  seen.insert(term.lowercased()).inserted,
                  terms.count < limit else { return }
            terms.append(term)
        }
        for raw in request.split(whereSeparator: { $0.isWhitespace }) {
            var token = String(raw).trimmingCharacters(
                in: CharacterSet(charactersIn: "\"'`()[]{}<>.,;:!?"))
            guard !token.isEmpty else { continue }
            while token.hasSuffix(".") && !token.contains("/") {
                token.removeLast()
            }
            guard !token.isEmpty else { continue }
            let ext = (token as NSString).pathExtension.lowercased()
            if token.contains("/") || pathExtensions.contains(ext) {
                add(token)
                continue
            }
            let hasInnerUppercase = token.dropFirst().contains {
                $0.isUppercase
            }
            if token.contains("_") || token.contains(".")
                || hasInnerUppercase {
                add(token)
            }
        }
        return terms
    }

    /// Natural-language words from the request, used to find source files
    /// that talk about the thing the user is editing ("download button",
    /// "icon size") without requiring an exact path or symbol. Generic chat
    /// words are dropped; simple plurals also match their singular form.
    public static func keywords(in request: String,
                                limit: Int = 14) -> [String] {
        var result: [String] = []
        var seen = Set<String>()
        func add(_ word: String) {
            guard word.count >= 3,
                  !keywordStopwords.contains(word),
                  !pathExtensions.contains(word),
                  seen.insert(word).inserted,
                  result.count < limit else { return }
            result.append(word)
        }
        for raw in request.lowercased().split(whereSeparator: {
            !$0.isLetter && !$0.isNumber
        }) {
            let word = String(raw)
            add(word)
            if word.count >= 4, word.hasSuffix("s"), !word.hasSuffix("ss") {
                add(String(word.dropLast()))
            }
        }
        return result
    }

    private static let keywordStopwords: Set<String> = [
        "the", "and", "for", "with", "that", "this", "these", "those",
        "from", "into", "onto", "about", "above", "below", "over", "under",
        "then", "than", "too", "very", "just", "still", "only", "also",
        "are", "was", "were", "has", "have", "had", "not", "but", "you",
        "your", "yours", "our", "ours", "its", "can", "could", "should",
        "would", "will", "shall", "may", "might", "must", "does", "did",
        "doing", "done", "what", "when", "where", "which", "who", "whom",
        "why", "how", "all", "any", "both", "each", "few", "more", "most",
        "other", "some", "such", "nor", "own", "same", "so", "please",
        "help", "make", "made", "need", "needs", "want", "wants", "like",
        "look", "looks", "looking", "seem", "seems", "try", "trying",
        "keep", "change", "changes", "changed", "fix", "fixing", "fixed",
        "update", "updates", "work", "working", "works", "code", "file",
        "files", "site", "app", "apps", "project", "using", "use", "used",
        "one", "two", "couple", "thing", "things", "problem", "problems",
        "issue", "issues", "way", "good", "bad", "new", "old", "now",
        "currently", "right", "left", "odd", "mess", "became", "well",
    ]

    /// Workspace-relative path for a path term (absolute or relative),
    /// confined to `root`. Returns nil when the term escapes the workspace.
    private static func relativePath(forTerm term: String,
                                     root: URL) -> String? {
        let rootPath = root.path
        let candidate: URL
        if term.hasPrefix("/") {
            candidate = URL(fileURLWithPath: term).standardizedFileURL
        } else {
            candidate = root.appendingPathComponent(term).standardizedFileURL
        }
        let resolved: String
        if FileManager.default.fileExists(atPath: candidate.path) {
            resolved = candidate.resolvingSymlinksInPath().path
        } else {
            resolved = candidate.path
        }
        guard resolved.hasPrefix(rootPath + "/") else { return nil }
        return String(resolved.dropFirst(rootPath.count + 1))
    }

    // MARK: - Scoring

    /// Adjacent word pairs from the request, normalized to letters and
    /// digits, so "theme toggle" matches `ThemeToggle.astro` without the
    /// user knowing the exact symbol.
    public static func phrases(in request: String,
                               limit: Int = 8) -> [String] {
        let words = request.lowercased().split {
            !$0.isLetter && !$0.isNumber
        }.map(String.init)
        guard words.count >= 2 else { return [] }
        var phrases: [String] = []
        var seen = Set<String>()
        for index in 0..<(words.count - 1) {
            let first = words[index]
            let second = words[index + 1]
            guard first.count >= 3, second.count >= 3 else { continue }
            let combined = first + second
            guard combined.count >= 6,
                  seen.insert(combined).inserted else { continue }
            phrases.append(combined)
            if phrases.count >= limit { break }
        }
        return phrases
    }

    private static let sourceExtensions: Set<String> = [
        "swift", "py", "pyi", "js", "mjs", "cjs", "ts", "tsx", "jsx",
        "astro", "svelte", "vue", "css", "scss", "html", "htm",
        "sh", "zsh", "bash", "c", "h", "cpp", "hpp", "rs", "go",
        "java", "kt", "rb", "php", "lua", "r", "m", "mm", "sql",
    ]

    private static let sourceDirectoryPrefixes: [String] = [
        "src/", "app/", "pages/", "components/", "layouts/", "styles/",
        "scripts/", "lib/", "public/", "sources/", "packages/",
    ]

    /// Source files should beat configs, logs, and JSON when both mention a
    /// request keyword.
    private static func sourceBonus(_ relativePath: String) -> Int {
        let lower = relativePath.lowercased()
        let ext = (lower as NSString).pathExtension
        var bonus = 0
        if sourceExtensions.contains(ext) { bonus += 4 }
        if sourceDirectoryPrefixes.contains(where: { lower.hasPrefix($0) }) {
            bonus += 4
        }
        return bonus
    }

    private static func pathScore(_ relativePath: String,
                                  terms: [String],
                                  phrases: [String]) -> Int {
        let path = relativePath.lowercased()
        let name = (relativePath as NSString).lastPathComponent.lowercased()
        var score = 0
        for term in terms {
            let needle = term.lowercased()
                .trimmingCharacters(in: CharacterSet(charactersIn: "./"))
            guard needle.count >= 3 else { continue }
            if path.contains(needle) { score += 6 }
            if name == needle { score += 4 }
        }
        let normalizedName = name.filter { $0.isLetter || $0.isNumber }
        for phrase in phrases {
            if normalizedName.hasPrefix(phrase)
                || normalizedName.contains(phrase) {
                score += 5
                break
            }
        }
        return score
    }

    private static func contentScore(_ text: String,
                                     terms: [String],
                                     keywords: [String]) -> (Int, [String]) {
        var score = 0
        var matched: [String] = []
        for term in terms {
            let needle = (term as NSString).lastPathComponent
            guard needle.count >= 3 else { continue }
            if text.range(of: needle, options: .caseInsensitive) != nil {
                score += 2
                matched.append(term)
            }
        }
        // Natural-language keywords match whole words, not substrings:
        // "icon" must not match "Silicon", and "web" must not match
        // "Webkit"/"-webkit-". Count occurrences (bounded) so a file that
        // actually defines several icons outranks one passing mention.
        let wanted = Set(keywords.filter { $0.count >= 3 })
        guard !wanted.isEmpty else { return (score, matched) }
        var counts: [String: Int] = [:]
        for raw in text.lowercased().split(whereSeparator: {
            !$0.isLetter && !$0.isNumber
        }) {
            let word = String(raw)
            if wanted.contains(word) {
                counts[word, default: 0] += 1
            } else if word.count > 3, word.hasSuffix("s") {
                let singular = String(word.dropLast())
                if wanted.contains(singular) {
                    counts[singular, default: 0] += 1
                }
            }
        }
        for keyword in keywords where keyword.count >= 3 {
            guard let count = counts[keyword], count > 0 else { continue }
            score += 2 + min(count - 1, 4)
            matched.append(keyword)
        }
        return (score, matched)
    }

    // MARK: - Excerpts

    private static func excerpt(_ text: String,
                                terms: [String],
                                budget: Int) -> (text: String,
                                                 truncated: Bool) {
        guard text.count > budget else { return (text, false) }
        var firstMatch: String.Index?
        for term in terms {
            let needle = (term as NSString).lastPathComponent
            guard needle.count >= 3,
                  let range = text.range(of: needle,
                                         options: .caseInsensitive) else {
                continue
            }
            if firstMatch == nil || range.lowerBound < firstMatch! {
                firstMatch = range.lowerBound
            }
        }
        let anchor = firstMatch ?? text.startIndex
        let before = min(budget / 2,
                         text.distance(from: text.startIndex, to: anchor))
        var start = text.index(anchor, offsetBy: -before)
        if start > text.startIndex,
           let newline = text[start...].firstIndex(of: "\n"),
           newline < anchor {
            start = text.index(after: newline)
        }
        let end = text.index(start, offsetBy: budget,
                             limitedBy: text.endIndex) ?? text.endIndex
        let prefix = start > text.startIndex ? "…\n" : ""
        let suffix = end < text.endIndex ? "\n…" : ""
        return (prefix + String(text[start..<end]) + suffix, true)
    }
}
