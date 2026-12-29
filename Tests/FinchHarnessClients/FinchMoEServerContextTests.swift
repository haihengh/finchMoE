import Testing
@testable import FinchHarnessClients

@Suite struct FinchMoEServerContextTests {
    @Test func contextsSnapUpToServerBuckets() {
        #expect(FinchMoEServerContext.bucket(atLeast: 1) == 4_096)
        #expect(FinchMoEServerContext.bucket(atLeast: 4_096) == 4_096)
        #expect(FinchMoEServerContext.bucket(atLeast: 4_097) == 8_192)
        #expect(FinchMoEServerContext.bucket(atLeast: 16_384) == 16_384)
        #expect(FinchMoEServerContext.bucket(atLeast: 45_600) == 65_536)
        #expect(FinchMoEServerContext.bucket(atLeast: 68_000) == 131_072)
        #expect(FinchMoEServerContext.bucket(atLeast: 262_144) == 262_144)
        #expect(FinchMoEServerContext.bucket(atLeast: 300_000) == 262_144)
    }
}
