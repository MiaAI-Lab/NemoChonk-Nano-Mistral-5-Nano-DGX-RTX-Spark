"""Tests for the Anthropic-compatible POST /v1/messages endpoint (issue #15)."""

import contextlib
import io
import json
import os
import socket
import sys
import unittest
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from http_server import make_handler
from tekken_tokenizer import TekkenTokenizer

MODEL_DIR = Path(os.environ.get("MODEL_DIR") or Path.home() / "models/hf/NemoChonk-Nano-95B-A7B-Preview")
SPECIALS = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>")


class FakeEngine:
    def __init__(self, out_ids):
        self.out_ids = out_ids
        self.requests = []

    def health(self):
        return {"max_seq_len": 524288, "max_slots": 8}

    def stream_tokens(self, req, keepalive_s=0.0):
        self.requests.append(req)
        for tok in self.out_ids:
            yield {"token": tok}
        yield {
            "done": True,
            "prompt_tokens": len(req["prompt_ids"]),
            "cached_tokens": 5,
            "generated_tokens": len(self.out_ids),
            "tool_header": True,
        }


def parse_sse(raw: str) -> list[tuple[str, dict]]:
    events = []
    cur_ev = None
    for line in raw.splitlines():
        if line.startswith("event: "):
            cur_ev = line[7:]
        elif line.startswith("data: ") and cur_ev is not None:
            events.append((cur_ev, json.loads(line[6:])))
            cur_ev = None
    return events


@unittest.skipUnless((MODEL_DIR / "tekken.json").is_file(), f"no tekken.json in {MODEL_DIR} (set MODEL_DIR)")
class AnthropicMessagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with contextlib.redirect_stdout(io.StringIO()):
            cls.tok = TekkenTokenizer(str(MODEL_DIR))

    @classmethod
    def ids(cls, text):
        special = cls.tok._mc_tok.instruct_tokenizer.tokenizer.get_special_token
        out, i = [], 0
        while i < len(text):
            hit = next((s for s in SPECIALS if text.startswith(s, i)), None)
            if hit:
                out.append(special(hit))
                i += len(hit)
                continue
            j = min([text.find(s, i) for s in SPECIALS if text.find(s, i) >= 0] or [len(text)])
            out.extend(cls.tok.encode_text(text[i:j]))
            i = j
        return out

    def post(self, out_ids, **body):
        self.engine = FakeEngine(out_ids)
        data = json.dumps({"model": "NemoChonk-Nano", **body}).encode()
        req = (
            b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
            b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(data)
        )
        reply = io.BytesIO()
        client, server = socket.socketpair()
        sock = Mock(wraps=server)
        sock.setsockopt = Mock()
        sock.makefile.return_value = io.BytesIO(req + data)
        sock.sendall.side_effect = reply.write
        handler = make_handler(self.engine, self.tok, "NemoChonk-Nano")
        env = {"API_KEY": "", "NC_API_KEY": "", "NC_MAX_BODY_BYTES": "1048576"}
        try:
            with patch.dict(os.environ, env), patch.object(handler, "log_message"):
                handler(sock, ("127.0.0.1", 1), None)
        finally:
            client.close()
            server.close()
        sock.makefile.return_value = io.BytesIO(reply.getvalue())
        with HTTPResponse(sock) as resp:
            resp.begin()
            return resp.status, resp.getheader("Content-Type"), resp.read().decode("utf-8")

    def test_text_and_system_non_streaming(self):
        st, ct, raw = self.post(
            self.ids("[THINK]easy[/THINK]Hello!</s>"),
            system="Be concise.",
            messages=[{"role": "user", "content": "Say hi"}],
            max_tokens=64,
        )
        self.assertEqual((st, ct), (200, "application/json"))
        d = json.loads(raw)
        self.assertEqual(d["type"], "message")
        self.assertEqual(d["role"], "assistant")
        self.assertEqual(d["stop_reason"], "end_turn")
        self.assertEqual(d["content"][0], {"type": "thinking", "thinking": "easy"})
        self.assertEqual(d["content"][1], {"type": "text", "text": "Hello!"})
        self.assertEqual(d["usage"]["cache_read_input_tokens"], 5)
        prompt_text = self.tok.decode_ids(self.engine.requests[0]["prompt_ids"])
        self.assertIn("Be concise.", prompt_text)

    def test_tools_tool_use_and_tool_result(self):
        tools = [{
            "name": "get_weather",
            "description": "Weather lookup",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }]
        st, _, raw = self.post(
            self.ids('[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}</s>'),
            tools=tools,
            messages=[{"role": "user", "content": "Weather in Paris?"}],
        )
        self.assertEqual(st, 200)
        d = json.loads(raw)
        self.assertEqual(d["stop_reason"], "tool_use")
        tu = d["content"][0]
        self.assertEqual(tu["type"], "tool_use")
        self.assertEqual(tu["name"], "get_weather")
        self.assertEqual(tu["input"], {"city": "Paris"})

        # Round-trip tool_use + tool_result
        st2, _, raw2 = self.post(
            self.ids("It is sunny in Paris.</s>"),
            tools=tools,
            messages=[
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": [tu]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu["id"], "content": "Sunny 22C"}]},
            ],
        )
        self.assertEqual(st2, 200)
        self.assertEqual(json.loads(raw2)["content"], [{"type": "text", "text": "It is sunny in Paris."}])

    def test_streaming_sse_events_and_stop_reasons(self):
        st, ct, raw = self.post(
            self.ids("[THINK]hm[/THINK]Answer is 42.</s>"),
            messages=[{"role": "user", "content": "6*7?"}],
            stream=True,
        )
        self.assertEqual((st, ct), (200, "text/event-stream"))
        evs = parse_sse(raw)
        names = [e[0] for e in evs]
        self.assertEqual(names[0], "message_start")
        self.assertEqual(names[-1], "message_stop")
        self.assertIn("message_delta", names)
        think = "".join(d["delta"]["thinking"] for n, d in evs if n == "content_block_delta" and d["delta"]["type"] == "thinking_delta")
        text = "".join(d["delta"]["text"] for n, d in evs if n == "content_block_delta" and d["delta"]["type"] == "text_delta")
        self.assertEqual((think, text), ("hm", "Answer is 42."))
        delta_ev = [d for n, d in evs if n == "message_delta"][-1]
        self.assertEqual(delta_ev["delta"]["stop_reason"], "end_turn")

        # Streaming max_tokens cutoff (no EOS)
        st2, _, raw2 = self.post(self.ids("halfway"), messages=[{"role": "user", "content": "hi"}], max_tokens=2, stream=True)
        self.assertEqual(st2, 200)
        delta2 = [d for n, d in parse_sse(raw2) if n == "message_delta"][-1]
        self.assertEqual(delta2["delta"]["stop_reason"], "max_tokens")

    def test_streaming_tool_use_and_stop_sequences(self):
        st, _, raw = self.post(
            self.ids('[TOOL_CALLS]calc[ARGS]{"x":3}</s>'),
            tools=[{"name": "calc", "input_schema": {"type": "object"}}],
            messages=[{"role": "user", "content": "calc 3"}],
            stream=True,
        )
        self.assertEqual(st, 200)
        evs = parse_sse(raw)
        delta = [d for n, d in evs if n == "message_delta"][-1]
        self.assertEqual(delta["delta"]["stop_reason"], "tool_use")
        args_json = "".join(
            d["delta"]["partial_json"] for n, d in evs if n == "content_block_delta" and d["delta"]["type"] == "input_json_delta"
        )
        self.assertEqual(json.loads(args_json), {"x": 3})

        # Stop sequence
        st2, _, raw2 = self.post(
            self.ids("alpha DONE omega</s>"),
            messages=[{"role": "user", "content": "hi"}],
            stop_sequences=["DONE"],
        )
        self.assertEqual(st2, 200)
        d2 = json.loads(raw2)
        self.assertEqual((d2["stop_reason"], d2["stop_sequence"]), ("stop_sequence", "DONE"))
        self.assertEqual(d2["content"], [{"type": "text", "text": "alpha "}])

    def test_thinking_disabled_and_budget_and_errors(self):
        st, _, raw = self.post(
            self.ids("Direct!</s>"),
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "disabled"},
        )
        self.assertEqual(st, 200)
        req = self.engine.requests[0]
        self.assertEqual(req["prompt_ids"][-2:], [self.tok.special_id("[THINK]"), self.tok.special_id("[/THINK]")])
        self.assertEqual(req["cache_before_suffix"], 2)

        st2, _, _ = self.post(
            self.ids("ok</s>"),
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "enabled", "budget_tokens": 128},
        )
        self.assertEqual(st2, 200)
        self.assertEqual(self.engine.requests[0]["thinking_budget"], 128)

        st3, _, raw3 = self.post([], messages=[])
        self.assertEqual(st3, 400)
        self.assertEqual(json.loads(raw3)["type"], "error")


if __name__ == "__main__":
    unittest.main()
