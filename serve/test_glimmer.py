import threading
import unittest
from types import SimpleNamespace

from serve.frontend import effort_kwargs
from serve.glimmer import GlimmerParser, GlimmerTemplate, name_tool_results
from serve.server import ByteTokenizer, MockEngine, Service


class GlimmerText(unittest.TestCase):
    def setUp(self):
        self.template = GlimmerTemplate({
            "tokenizer.chat_template": "{{ bos_token }}{{ reasoning_effort }}:{{ messages[-1].content }}",
            "tokenizer.ggml.bos_token_id": 0,
        }, SimpleNamespace(tokens=["<bos>"]))

    def test_effort(self):
        for level in ("low", "medium", "high", "xhigh"):
            self.assertEqual(self.template.render([{"content": "Hi"}], **effort_kwargs(level)),
                             f"<bos>{level}:Hi")
        with self.assertRaises(ValueError):
            self.template.render([], enable_thinking=False)

    def test_segment_boundaries(self):
        reply = (" to=self<|message|>private<|eom|><|start|>assistant to=commentary<|message|>hold"
                 "<|eom|><|start|>assistant to=user<|message|>42<|eot|>")
        for i in range(len(reply)+1):
            parser = GlimmerParser()
            events = parser.feed(reply[:i]) + parser.feed(reply[i:]) + parser.finish()
            self.assertEqual("".join(e.text for e in events), "42")
            self.assertTrue(all(e.kind == "content" for e in events))

    def test_tool_calls(self):
        tools = [{"name": "write", "parameters": {"properties": {"path": {"type": "string"}, "n": {"type": "integer"},
                                                                 "text": {"type": "string"}}}}]
        call = ('<atem:function_calls>\n<atem:invoke name="write">\n<atem:parameter name="path">7</atem:parameter>\n'
                '<atem:parameter name="n">7</atem:parameter>\n<atem:parameter name="text"> a </atem:parameter> "b"\n'
                '</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        reply = (" to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>Writing"
                 f"<|eom|><|start|>assistant to=write<|message|>{call}<|eom|>"
                 f"<|start|>assistant to=write<|message|>{call}<|eot|>")
        for i in range(len(reply)+1):
            parser = GlimmerTemplate.output_parser(tools)
            events = parser.feed(reply[:i]) + parser.feed(reply[i:]) + parser.finish()
            text = {k: "".join(e.text for e in events if e.kind == k) for k in ("reasoning", "content")}
            self.assertEqual(text, {"reasoning": "plan", "content": "Writing"})
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls],
                             [("write", {"path": "7", "n": 7, "text": ' a </atem:parameter> "b"\n'})] * 2)
        # The server stops at the end token without passing it to the parser.
        tokenizer = ByteTokenizer()
        service = Service(MockEngine(tokenizer, reply), tokenizer, self.template, "glimmer")
        service.loop_guard = False
        for text in (reply, reply.removesuffix("<|eot|>")):
            service.engine = MockEngine(tokenizer, text)
            events = [e for kind, e in service.run([1], True, tools, 2000, {}, threading.Event()) if kind == "event"]
            self.assertEqual(len([e for e in events if e.kind == "tool_call"]), 2)
            self.assertNotIn("atem", "".join(e.text for e in events))
        invoke = call[call.index("<atem:invoke"):call.index("</atem:function_calls>")]
        double = " to=write<|message|>" + call.replace(invoke, invoke * 2) + "<|eot|>"
        self.assertEqual([e.call.arguments["n"] for e in GlimmerParser(tools).feed(double)], [7, 7])
        parser = GlimmerParser(tools)
        events = parser.feed(reply[:reply.index("</atem:invoke>")]) + parser.finish()
        self.assertFalse([e for e in events if e.kind == "tool_call"])

    def test_tool_results(self):
        calls = [{"function": {"name": n, "arguments": {}}} for n in ("read", "bash")]
        named = name_tool_results([{"role": "assistant", "tool_calls": calls}, {"role": "tool", "content": "a"},
                                   {"role": "tool", "content": "b"}, {"role": "user", "content": "c"}])
        self.assertEqual([m.get("name") for m in named], [None, "read", "bash", None])

    def test_incomplete(self):
        for reply in (" to=self<|message|>hidden", " to=user<|mess", " to=other<|message|>unknown"):
            parser = GlimmerParser()
            self.assertEqual(parser.feed(reply) + parser.finish(), [])

    def test_service_stream(self):
        tokenizer = ByteTokenizer()
        engine = MockEngine(tokenizer, " to=self<|message|>hidden<|eom|><|start|>assistant to=user<|message|>sí<|eot|>")
        service = Service(engine, tokenizer, self.template, "glimmer")
        service.loop_guard = False
        events = list(service.run([1], True, [], 200, {}, threading.Event()))
        answer = "".join(e.text for kind, e in events if kind == "event")
        self.assertEqual(answer, "sí")
        self.assertEqual(events[-1][0], "done")


if __name__ == "__main__":
    unittest.main()
