"""Text and tool calls for Muse Glimmer 1.5 on the resident Tintero engine."""
from __future__ import annotations

import html
import re
import threading

from serve.frontend import ChatTemplate, Event, OutputParser, ToolCall, _arg_value

INVOKE = re.compile(r'<atem:invoke name="([^"]*)">(.*)</atem:invoke>', re.S)
# A value can quote the closing tag, so it ends only where another parameter or the end of the call follows.
PARAMETER = re.compile(r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>(?=\s*(?:<atem:parameter name="|\Z))', re.S)


def name_tool_results(messages):
    """The template labels each result with its tool. The server keeps results in call order but drops their IDs."""
    out, names = [], []
    for m in messages:
        if m.get("role") == "tool":
            m = {**m, "name": m.get("name") or (names.pop(0) if names else "tool")}
        else:
            names = [c["function"]["name"] for c in m.get("tool_calls") or []]
        out.append(m)
    return out


class GlimmerTemplate(ChatTemplate):
    def __init__(self, metadata, tokenizer, effort="low"):
        super().__init__(source=metadata["tokenizer.chat_template"])
        self.bos = tokenizer.tokens[metadata["tokenizer.ggml.bos_token_id"]]
        self.effort = effort

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        effort = kwargs.get("effort_name") or kwargs.get("reasoning_effort") or self.effort
        if kwargs.get("enable_thinking") is False:
            raise ValueError("Glimmer requires reasoning. Use reasoning_effort=low for short answers.")
        effort = {"max": "xhigh", "auto": None}.get(effort, effort)
        return self.template.render(messages=name_tool_results(messages), tools=tools, bos_token=self.bos, reasoning_effort=effort,
                                    add_generation_prompt=add_generation_prompt)

    @staticmethod
    def output_parser(tools=None):
        return GlimmerParser(tools)


class GlimmerParser(OutputParser):
    """Emit text only after a complete user header. A turn can contain several private messages.

    With tools, a message addressed to one is a call. Reasoning and commentary go out too, since
    agents show them and send them back with the results."""

    def __init__(self, tools=None):
        super().__init__(tools=tools)
        self.agent = bool(tools)
        self.header = True

    def _call(self, body):
        invoke = INVOKE.search(body)
        if not invoke:
            self.malformed.append(body)
            return Event("content", body)
        name = html.unescape(invoke[1])
        props = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
        args = {}
        for key, value in PARAMETER.findall(invoke[2]):
            key = html.unescape(key)
            args[key] = _arg_value(value, (props.get(key) or {}).get("type"))
        return Event("tool_call", call=ToolCall(name=name, arguments=args))

    def feed(self, delta):
        self.buf += delta
        events = []
        while self.buf:
            if self.header:
                header, sep, body = self.buf.partition("<|message|>")
                if not sep:
                    break
                self.buf = body
                to = header.strip().removeprefix("<|start|>assistant").strip()
                if to == "to=user" or (self.agent and to == "to=commentary"):
                    self.state = "content"
                elif self.agent and to.startswith("to=") and to != "to=self":
                    self.state = "call"
                else:
                    self.state = "reasoning"
                self.header = False
            endings = ("<|eom|>", "<|eot|>", "<|end_of_text|>")
            at = min((self.buf.index(tag) for tag in endings if tag in self.buf), default=-1)
            if self.state == "call" and at < 0:
                break  # a call goes out whole
            end = at if at >= 0 else len(self.buf) - self._hold(self.buf, endings)
            if self.state == "call":
                events.append(self._call(self.buf[:end]))
            elif end and (self.state == "content" or self.agent):
                events.append(Event(self.state, self.buf[:end]))
            self.buf = self.buf[end:]
            if at < 0:
                break
            self.buf = self.buf.split("|>", 1)[1]
            self.header = True
            self.state = "reasoning"
        return events

    def finish(self):
        # A call cut off by the token limit must not run. Show it as text.
        cut = self.state == "call" and not self.header and self.buf
        self.buf = ""
        return [Event("content", cut)] if cut else []


def run_server(args, tokenizer, template):
    from serve.server import Service, StrataEngine, serve

    class TextService(Service):
        def check_request(self, req):
            super().check_request(req)
            if req.get("temperature") not in (0, None) or req.get("thinking_budget"):
                raise ValueError("Glimmer currently supports greedy decoding without a thinking budget")
            choice = req.get("tool_choice")
            if choice == "required" or isinstance(choice, dict) and choice.get("type") not in ("auto", "none"):
                raise ValueError("Glimmer cannot force a tool call. Use tool_choice auto or none")
            if StrataEngine.penalty_keys(req):
                raise ValueError("Glimmer does not support repetition penalties")

    command = [args.model, str(args.context)]
    if args.draft:
        command.extend([args.draft, str(args.width)])
    engine = StrataEngine(args.exe, command)
    try:
        service = TextService(engine, tokenizer, template, "glimmer", sampling_defaults={"temperature": 0})
        service.stop_ids = service.eos_ids = {tokenizer.special_ids["tokenizer.ggml." + name + "_token_id"]
                                              for name in ("eot", "eos")}
        service.loop_guard = False
        service.think_end_id = None
        server = serve(service, port=args.port)
        print(f"Glimmer listening on http://127.0.0.1:{server.server_port}/v1", flush=True)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server.server_close()
    finally:
        engine.shutdown()
