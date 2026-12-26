"""Thinking budget, reply caps, abandoned requests and over-long prompts, without a model, GPU or listening socket."""

import io
import json
import os
import socket
import sys
import time
import unittest
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from http_server import _generate, make_handler
from tekken_tokenizer import TekkenTokenizer


THINK, END, EOS = 34, 35, 2
ANSWER = (500, 501)
WINDOW = 4096


class ScriptedEngine:
    """Replays [THINK] t*n [/THINK] answer EOS, with the reasoning closed at the request's thinking_budget as the
    engine does (src/engine.cu): when the budget token leaves room for one more token, [/THINK] comes next."""

    def __init__(self, think_len, keepalives=0, eos=True, done=True):
        self.requests, self.closed = [], 0
        self.think_len, self.keepalives, self.eos, self.done = think_len, keepalives, eos, done

    def health(self):
        return {"max_seq_len": WINDOW}

    def stream_tokens(self, req, keepalive_s=0.0):
        self.requests.append(req)
        try:
            for _ in range(self.keepalives):
                yield {"keepalive": True}
            think_len, budget = self.think_len, req.get("thinking_budget", 0)
            if 0 < budget < think_len and budget + 2 < req["max_tokens"]:
                think_len = budget
            toks = [THINK, *[100] * think_len, END, *ANSWER]
            if self.eos:
                toks.append(EOS)
            toks = toks[: req["max_tokens"]]
            for tok in toks:
                yield {"token": tok}
            if self.done:
                yield {"done": True, "prompt_tokens": len(req["prompt_ids"]), "generated_tokens": len(toks),
                       "cached_tokens": len(req["prompt_ids"]) - 1}
        finally:
            self.closed += 1


def generate(engine, budget, max_tokens=1000, gone=None):
    req = {"prompt_ids": [1, 7, 8], "max_tokens": max_tokens}
    events = list(_generate(engine, req, (THINK, END), budget, gone=gone))
    done = [ev for ev in events if ev.get("done")]
    return [ev["token"] for ev in events if "token" in ev], done[0] if done else None


class GenerateTest(unittest.TestCase):
    def test_no_budget_passes_the_reply_through(self):
        engine = ScriptedEngine(think_len=50)
        toks, done = generate(engine, budget=0)
        self.assertEqual(toks, [THINK, *[100] * 50, END, *ANSWER, EOS])
        self.assertEqual((done["reasoning_tokens"], done["generated_tokens"], len(engine.requests)), (50, 55, 1))

    def test_budget_goes_to_the_engine_in_one_request(self):
        engine = ScriptedEngine(think_len=50)
        toks, done = generate(engine, budget=10)
        self.assertEqual(toks, [THINK, *[100] * 10, END, *ANSWER, EOS])
        self.assertEqual((len(engine.requests), engine.closed), (1, 1))
        req = engine.requests[0]
        self.assertEqual((req["thinking_budget"], req["think_ids"], req["in_think"]), (10, [THINK, END], 0))
        self.assertEqual(req["prompt_ids"], [1, 7, 8])
        self.assertEqual((done["prompt_tokens"], done["generated_tokens"], done["reasoning_tokens"]), (3, 15, 10))
        self.assertEqual(done["cached_tokens"], 2)  # the engine's count, no longer clamped to the prompt

    def test_without_a_budget_the_engine_still_gets_the_think_ids(self):
        engine = ScriptedEngine(think_len=5)
        list(_generate(engine, {"prompt_ids": [1], "max_tokens": 100}, (THINK, END), in_think=True))
        req = engine.requests[0]
        self.assertEqual((req["thinking_budget"], req["think_ids"], req["in_think"]), (0, [THINK, END], 1))

    def test_budget_above_the_reasoning_changes_nothing(self):
        engine = ScriptedEngine(think_len=5)
        _, done = generate(engine, budget=10)
        self.assertEqual((len(engine.requests), done["reasoning_tokens"]), (1, 5))

    def test_max_tokens_inside_the_reasoning_counts_the_reasoning(self):
        engine = ScriptedEngine(think_len=50)
        toks, done = generate(engine, budget=10, max_tokens=12)
        self.assertEqual((len(engine.requests), len(toks), toks[-1]), (1, 12, 100))
        self.assertEqual(done["reasoning_tokens"], 11)

    def test_client_gone_on_a_keepalive(self):
        engine = ScriptedEngine(think_len=5, keepalives=2)
        events = list(_generate(engine, {"prompt_ids": [1], "max_tokens": 100}, (THINK, END), gone=lambda: True))
        self.assertEqual(events, [{"gone": True}])
        self.assertEqual(engine.closed, 1)

    def test_client_gone_while_tokens_flow(self):
        class Busy(ScriptedEngine):  # a busy engine sends no keepalives
            def stream_tokens(self, req, keepalive_s=0.0):
                try:
                    for _ in range(100000):
                        time.sleep(0.01)
                        yield {"token": 100}
                finally:
                    self.closed += 1

        engine = Busy(think_len=0)
        start = time.monotonic()
        _, done = generate(engine, budget=0, gone=lambda: time.monotonic() - start > 0.5)
        self.assertIsNone(done)
        self.assertEqual(engine.closed, 1)
        self.assertLess(time.monotonic() - start, 2.0)


class LimitsHttpTest(unittest.TestCase):
    def post(self, engine, prompt_len=3, env=None, **options):
        tokenizer = TekkenTokenizer.__new__(TekkenTokenizer)
        tokenizer.eos_id = EOS
        tokenizer._mc_tok = None
        tokenizer.special_by_str = {"[THINK]": THINK, "[/THINK]": END, "[TOOL_CALLS]": 36, "[ARGS]": 37, "[CALL_ID]": 38}
        tokenizer.encode_chat = Mock(return_value=(list(range(prompt_len)), []))
        names = {THINK: "[THINK]", END: "[/THINK]", EOS: "</s>", 100: "t", 500: "4", 501: "2"}
        tokenizer.decode_ids = lambda ids, **kw: "".join(names[i] for i in ids)
        body = json.dumps({"model": "test", "messages": [{"role": "user", "content": "Hi"}], **options}).encode()
        request = (
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
            b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body)
        )
        reply = io.BytesIO()
        # A real socket pair as the connection: the handler asks it whether the client has left.
        client, server = socket.socketpair()
        sock = Mock(wraps=server)
        sock.setsockopt = Mock()  # TCP_NODELAY does not apply to a Unix socket pair
        sock.makefile.return_value = io.BytesIO(request + body)
        sock.sendall.side_effect = reply.write
        handler = make_handler(engine, tokenizer, "test")
        env = {"API_KEY": "", "NC_API_KEY": "", "NC_MAX_BODY_BYTES": "65536", "NC_THINKING_BUDGET": "",
               "NC_DEFAULT_MAX_TOKENS": "", **(env or {})}
        try:
            with patch.dict(os.environ, env), patch.object(handler, "log_message"):
                handler(sock, ("127.0.0.1", 1), None)
        finally:
            client.close()
            server.close()
        sock.makefile.return_value = io.BytesIO(reply.getvalue())
        with HTTPResponse(sock) as response:
            response.begin()
            return response.status, response.read()

    def test_no_max_tokens_gets_the_rest_of_the_window(self):
        engine = ScriptedEngine(think_len=3)
        status, payload = self.post(engine, prompt_len=96)
        self.assertEqual(status, 200)
        self.assertEqual(engine.requests[0]["max_tokens"], WINDOW - 96)
        self.assertEqual(json.loads(payload)["choices"][0]["finish_reason"], "stop")

    def test_default_max_tokens_caps_the_rest_of_the_window(self):
        engine = ScriptedEngine(think_len=3)
        self.post(engine, env={"NC_DEFAULT_MAX_TOKENS": "300"})
        self.assertEqual(engine.requests[0]["max_tokens"], 300)
        engine = ScriptedEngine(think_len=3)
        self.post(engine, env={"NC_DEFAULT_MAX_TOKENS": "300"}, max_tokens=50)
        self.assertEqual(engine.requests[0]["max_tokens"], 50)

    def test_a_reply_cut_off_by_its_cap_reports_length(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, payload = self.post(ScriptedEngine(think_len=50), max_tokens=10, stream=stream)
                self.assertEqual(status, 200)
                if stream:
                    chunks = [json.loads(line[6:]) for line in payload.splitlines()
                              if line.startswith(b"data: {")]
                    finish = [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices")]
                    self.assertEqual(finish[-1], "length")
                else:
                    self.assertEqual(json.loads(payload)["choices"][0]["finish_reason"], "length")

    def test_prompt_that_fills_the_window_is_refused(self):
        engine = ScriptedEngine(think_len=3)
        status, payload = self.post(engine, prompt_len=WINDOW)
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(payload)["error"]["type"], "invalid_request_error")
        self.assertEqual(engine.requests, [])

    def test_thinking_budget_and_reasoning_tokens_in_usage(self):
        for source in ({"thinking_budget": 4}, {"env": {"NC_THINKING_BUDGET": "4"}}):
            with self.subTest(source=source):
                engine = ScriptedEngine(think_len=50)
                status, payload = self.post(engine, **source)
                self.assertEqual(status, 200)
                self.assertEqual([r["thinking_budget"] for r in engine.requests], [4])
                reply = json.loads(payload)
                self.assertEqual(reply["choices"][0]["message"]["content"], "42")
                self.assertEqual(reply["usage"]["completion_tokens_details"]["reasoning_tokens"], 4)


if __name__ == "__main__":
    unittest.main()
