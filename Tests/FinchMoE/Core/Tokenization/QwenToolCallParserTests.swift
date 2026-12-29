import Testing
import FinchMoE

@Suite("Qwen tool calls")
struct QwenToolCallParserTests {
    @Test func parsesOneCallAndKeepsProse() throws {
        let text = """
        Let me inspect the file.
        <tool_call>
        <function=read_file>
        <parameter=path>
        math_utils.py
        </parameter>
        </function>
        </tool_call>
        Then I will fix it.
        """
        let parsed = try QwenToolCallParser().parse(
            text,
            allowedTools: ["read_file"],
            idGenerator: { "call_fixed" })
        #expect(parsed.calls.count == 1)
        #expect(parsed.calls[0].id == "call_fixed")
        #expect(parsed.calls[0].name == "read_file")
        #expect(parsed.calls[0].arguments.objectValue?["path"]
            == .string("math_utils.py"))
        #expect(parsed.calls[0].argumentsJSON == #"{"path":"math_utils.py"}"#)
        #expect(parsed.content == "Let me inspect the file.\n\nThen I will fix it.")
    }

    @Test func parsesMultipleCallsInOrder() throws {
        let text = """
        <tool_call>
        <function=read_file>
        <parameter=path>
        a.py
        </parameter>
        </function>
        </tool_call>
        <tool_call>
        <function=read_file>
        <parameter=path>
        b.py
        </parameter>
        </function>
        </tool_call>
        """
        let parsed = try QwenToolCallParser().parse(
            text,
            allowedTools: ["read_file"],
            idGenerator: { "call_fixed" })
        #expect(parsed.calls.count == 2)
        #expect(parsed.calls.map(\.argumentsJSON)
            == [#"{"path":"a.py"}"#, #"{"path":"b.py"}"#])
        #expect(parsed.content.isEmpty)
    }

    @Test func preservesCodeBlockWhitespace() throws {
        let text = """
        <tool_call>
        <function=write_file>
        <parameter=path>
        script.py
        </parameter>
        <parameter=content>
        def f(x):
            return x + 1
        </parameter>
        </function>
        </tool_call>
        """
        let parsed = try QwenToolCallParser().parse(
            text,
            allowedTools: ["write_file"],
            idGenerator: { "call_1" })
        #expect(parsed.calls[0].arguments.objectValue?["content"]
            == .string("def f(x):\n    return x + 1"))
    }

    @Test func decodesTypedParameterValues() throws {
        let text = """
        <tool_call>
        <function=configure>
        <parameter=enabled>
        true
        </parameter>
        <parameter=count>
        12
        </parameter>
        <parameter=label>
        12 files
        </parameter>
        </function>
        </tool_call>
        """
        let parsed = try QwenToolCallParser().parse(
            text,
            allowedTools: ["configure"],
            idGenerator: { "call_1" })
        let arguments = try #require(parsed.calls[0].arguments.objectValue)
        #expect(arguments["enabled"] == .bool(true))
        #expect(arguments["count"] == .integer(12))
        #expect(arguments["label"] == .string("12 files"))
    }

    @Test func rejectsUnknownToolAndMalformedBlock() {
        do {
            _ = try QwenToolCallParser().parse(
                """
                <tool_call>
                <function=write_file>
                <parameter=path>x</parameter>
                </function>
                </tool_call>
                """,
                allowedTools: ["read_file"],
                idGenerator: { "call_1" })
            Issue.record("expected an unknown-tool error")
        } catch let error as QwenToolCallParserError {
            #expect(error == .unknownTool("write_file"))
        } catch {
            Issue.record("unexpected error: \(error)")
        }
        #expect(throws: QwenToolCallParserError.self) {
            try QwenToolCallParser().parse(
                """
                <tool_call>
                <function=read_file>
                <parameter=path>x</parameter>
                </function>
                """,
                allowedTools: ["read_file"],
                idGenerator: { "call_1" })
        }
    }
}
