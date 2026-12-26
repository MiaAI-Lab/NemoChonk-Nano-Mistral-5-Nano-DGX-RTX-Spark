"""Chat histories and replies that clients send, through the HTTP handler with the real Tekken v15 tokenizer.

The tokenizer reads tekken.json from $MODEL_DIR (default: scripts/config.sh's DEFAULT_MODEL_DIR). Without it these
tests are skipped. A fake engine replays fixed token ids, so no GPU, engine or listening socket is used.
"""

import base64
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
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}}}}
USER = {"role": "user", "content": "weather?"}
CALL = {"id": "call_abc", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Athens"}'}}
CALLED = {"role": "assistant", "content": None, "tool_calls": [CALL]}


class FakeEngine:
    def __init__(self, out_ids, end="done"):
        self.out_ids, self.end, self.requests = out_ids, end, []

    def health(self):
        return {"max_seq_len": 524288, "max_slots": 8}

    def stream_tokens(self, req, keepalive_s=0.0):
        self.requests.append(req)
        if self.end == "error":  # the engine refuses a request before its first token (src/main.cpp)
            yield {"error": "image 0 could not be read from shared memory or its file"}
            return
        for tok in self.out_ids:
            yield {"token": tok}
        if self.end == "reset":
            raise ConnectionResetError("engine went away")
        if self.end == "done":
            yield {"done": True, "prompt_tokens": len(req["prompt_ids"]), "cached_tokens": 0,
                   "generated_tokens": len(self.out_ids)}


@unittest.skipUnless((MODEL_DIR / "tekken.json").is_file(), f"no tekken.json in {MODEL_DIR} (set MODEL_DIR)")
class ConversationsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with contextlib.redirect_stdout(io.StringIO()):
            cls.tok = TekkenTokenizer(str(MODEL_DIR))
        cls.ok = cls.ids("ok</s>")

    @classmethod
    def ids(cls, text):
        """Reply ids, with the control tokens in `text` encoded as control tokens."""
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

    def post(self, out_ids, end="done", tokenizer=None, **body):
        """(status, payload, raw reply) for one chat request through the real handler."""
        self.engine = FakeEngine(out_ids, end)
        data = json.dumps({"model": "test", **body}).encode()
        request = (
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
            b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(data)
        )
        reply = io.BytesIO()
        # A real socket pair as the connection: the handler asks it whether the client has left.
        client, server = socket.socketpair()
        sock = Mock(wraps=server)
        sock.setsockopt = Mock()  # TCP_NODELAY does not apply to a Unix socket pair
        sock.makefile.return_value = io.BytesIO(request + data)
        sock.sendall.side_effect = reply.write
        handler = make_handler(self.engine, tokenizer or self.tok, "test")
        env = {"API_KEY": "", "NC_API_KEY": "", "NC_MAX_BODY_BYTES": "1048576"}
        try:
            with patch.dict(os.environ, env), patch.object(handler, "log_message"), \
                    contextlib.redirect_stderr(io.StringIO()):
                handler(sock, ("127.0.0.1", 1), None)
        finally:
            client.close()
            server.close()
        sock.makefile.return_value = io.BytesIO(reply.getvalue())
        with HTTPResponse(sock) as response:
            response.begin()
            return response.status, response.read().decode(), reply.getvalue().decode("utf-8", "replace")

    def prompt(self):
        return self.tok.decode_ids(self.engine.requests[-1]["prompt_ids"])

    @staticmethod
    def events(payload):
        return [line[6:] for line in payload.split("\n") if line.startswith("data: ")]

    def streamed(self, payload):
        """(content, reasoning, {index: arguments}, finish_reason) of an SSE body."""
        content, reasoning, args, finish = "", "", {}, None
        for event in self.events(payload):
            if event == "[DONE]":
                continue
            chunk = json.loads(event)
            if not chunk.get("choices"):
                continue
            delta = chunk["choices"][0]["delta"]
            content += delta.get("content") or ""
            reasoning += delta.get("reasoning") or ""
            for tc in delta.get("tool_calls") or []:
                args[tc["index"]] = args.get(tc["index"], "") + tc["function"].get("arguments", "")
            finish = chunk["choices"][0].get("finish_reason") or finish
        return content, reasoning, args, finish

    def test_late_system_message_becomes_a_marked_user_turn(self):
        messages = [{"role": "system", "content": "S1"}, USER, {"role": "assistant", "content": "a"},
                    {"role": "system", "content": "Answer in French."}, {"role": "user", "content": "q2"}]
        status, payload, _ = self.post(self.ok, messages=messages)
        self.assertEqual(status, 200, payload[:200])
        self.assertIn("[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT]", self.prompt())
        self.assertIn("[System instruction]\nAnswer in French.", self.prompt())
        messages = [USER, CALLED, {"role": "tool", "tool_call_id": "call_abc", "content": "sun"},
                    {"role": "system", "content": "be brief"}]
        self.assertEqual(self.post(self.ok, messages=messages, tools=[WEATHER])[0], 200)

    def test_empty_assistant_turn_is_left_out(self):
        for empty in ({"role": "assistant", "content": ""},
                      {"role": "assistant", "content": "", "reasoning_content": "hmm"},
                      {"role": "assistant", "content": None, "tool_calls": []}):
            with self.subTest(empty=empty):
                status, payload, _ = self.post(self.ok, messages=[USER, empty, {"role": "user", "content": "again"}])
                self.assertEqual(status, 200, payload[:200])
                self.assertIn("again", self.prompt())

    def test_tool_result_parts_reach_the_model_as_text_and_images(self):
        messages = [USER, CALLED, {"role": "tool", "tool_call_id": "call_abc",
                                   "content": [{"type": "text", "text": "sunny 20C"}]}]
        status, payload, _ = self.post(self.ok, messages=messages, tools=[WEATHER])
        self.assertEqual(status, 200, payload[:200])
        self.assertIn("[TOOL_RESULTS]sunny 20C[/TOOL_RESULTS]", self.prompt())
        try:
            import cv2  # noqa: F401
            from PIL import Image
        except ImportError:
            self.skipTest("the image part needs opencv and Pillow")
        png = io.BytesIO()
        Image.new("RGB", (56, 56), (200, 30, 30)).save(png, "PNG")
        url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
        messages[-1] = {"role": "tool", "tool_call_id": "call_abc", "content": [
            {"type": "text", "text": "shot:"}, {"type": "image_url", "image_url": {"url": url}}]}
        status, payload, _ = self.post(self.ok, messages=messages, tools=[WEATHER])
        self.assertEqual(status, 200, payload[:200])
        self.assertEqual(len(self.engine.requests[-1].get("images", [])), 1)
        self.assertNotIn("base64", self.prompt())

    def test_unanswered_tool_call_gets_a_placeholder_result(self):
        messages = [USER, CALLED, {"role": "user", "content": "never mind"}, {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "hi"}]
        self.assertEqual(self.post(self.ok, messages=messages, tools=[WEATHER])[0], 200)
        self.assertIn("(no result: the call was not answered)", self.prompt())
        status, _, _ = self.post(self.ok, messages=[USER, CALLED, {"role": "tool", "content": "sunny"}],
                                 tools=[WEATHER])
        self.assertEqual(status, 200)
        self.assertIn("[TOOL_RESULTS]sunny[/TOOL_RESULTS]", self.prompt())

    def test_tool_without_parameters(self):
        status, payload, _ = self.post(self.ok, messages=[USER],
                                       tools=[{"type": "function", "function": {"name": "now"}}])
        self.assertEqual(status, 200, payload[:200])
        self.assertIn("now", self.prompt())

    def test_tool_with_fields_mistral_common_does_not_define(self):
        tool = {"type": "function", "function": {"name": "now", "description": "the time",
                                                 "response": {"type": "string"},
                                                 "parameters": {"type": "object", "properties": {}}}}
        status, payload, _ = self.post(self.ok, messages=[USER], tools=[tool])
        self.assertEqual(status, 200, payload[:200])
        self.assertIn("now", self.prompt())
        self.assertNotIn("response", self.prompt())

    def test_reasoning_effort_spellings(self):
        for body in ({"chat_template_kwargs": {"reasoning_effort": "max"}}, {"reasoning": {"effort": "max"}}):
            with self.subTest(body=body):
                self.post(self.ok, messages=[USER], **body)
                self.assertIn('"reasoning_effort": "max"', self.prompt())
        self.post(self.ok, messages=[USER], reasoning_effort="low", chat_template_kwargs={"reasoning_effort": "max"})
        self.assertIn('"reasoning_effort": "low"', self.prompt())

    def test_tool_call_cut_off_by_max_tokens_reports_length(self):
        cut = self.ids('[THINK]x[/THINK][TOOL_CALLS]write[ARGS]{"path": "a.py", "body": "print(')
        whole = self.ids('[THINK]x[/THINK][TOOL_CALLS]f[ARGS]{"a": 1}</s>')
        for out, finish in ((cut, "length"), (whole, "tool_calls")):
            with self.subTest(finish=finish):
                self.assertEqual(self.streamed(self.post(out, messages=[USER], stream=True)[1])[3], finish)
                reply = json.loads(self.post(out, messages=[USER])[1])
                self.assertEqual(reply["choices"][0]["finish_reason"], finish)

    def test_call_token_inside_the_reasoning_stays_reasoning(self):
        out = self.ids('[THINK]I could call [TOOL_CALLS]f[ARGS]{"a": 1} maybe[/THINK]Answer: 4</s>')
        content, _, args, finish = self.streamed(self.post(out, messages=[USER], stream=True)[1])
        self.assertEqual((content, args, finish), ("Answer: 4", {}, "stop"))
        msg = json.loads(self.post(out, messages=[USER])[1])["choices"][0]["message"]
        self.assertEqual(msg["content"], "Answer: 4")
        self.assertFalse(msg.get("tool_calls"))

    def test_call_markup_spelled_in_text_stays_text(self):
        text = 'Mistral calls look like [TOOL_CALLS]name[ARGS]{"a": 1} in raw output.'
        out = self.ids("[THINK]x[/THINK]") + self.tok.encode_text(text) + self.ids("</s>")
        choice = json.loads(self.post(out, messages=[USER])[1])["choices"][0]
        self.assertEqual(choice["message"]["content"], text)
        self.assertFalse(choice["message"].get("tool_calls"))
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(self.streamed(self.post(out, messages=[USER], stream=True)[1])[0], text)

    def test_failed_stream_ends_with_an_error_event_and_done(self):
        for end in ("reset", "eof"):
            with self.subTest(end=end):
                _, payload, raw = self.post(self.ids("[THINK]x[/THINK]Hel"), end=end, messages=[USER], stream=True)
                events = self.events(payload)
                self.assertEqual(raw.count("HTTP/1.1 "), 1)
                self.assertEqual(events[-1], "[DONE]")
                self.assertIn("error", json.loads(events[-2]))
        status, payload, _ = self.post(self.ids("Hel"), end="eof", messages=[USER])
        self.assertEqual(status, 500)
        self.assertIn("error", json.loads(payload))

    def test_engine_error_event_is_an_http_error(self):
        status, payload, _ = self.post([], end="error", messages=[USER])
        self.assertEqual(status, 500)
        self.assertIn("could not be read", json.loads(payload)["error"]["message"])
        status, payload, raw = self.post([], end="error", messages=[USER], stream=True)
        events = self.events(payload)
        self.assertEqual((status, raw.count("HTTP/1.1 "), events[-1]), (200, 1, "[DONE]"))
        self.assertIn("could not be read", json.loads(events[-2])["error"]["message"])

    def test_tool_reply_has_null_content(self):
        msg = json.loads(self.post(self.ids('[TOOL_CALLS]f[ARGS]{"a": 1}</s>'), messages=[USER])[1])
        msg = msg["choices"][0]["message"]
        self.assertIsNone(msg["content"])
        self.assertTrue(msg["tool_calls"])

    def test_small_request_fixes(self):
        self.post(self.ok, messages=[{"role": "user", "content": [{"type": "input_text", "text": "hello there"}]}])
        self.assertIn("[INST]hello there[/INST]", self.prompt())
        self.assertEqual(self.post(self.ok, messages=[{"role": "user", "content": None}])[0], 200)
        self.assertNotIn("None", self.prompt())
        self.post(self.ok, messages=[USER], seed=-1)
        self.assertTrue(0 <= self.engine.requests[-1]["seed"] < 2 ** 32)

    def test_fallback_tokenizer_refuses_tools(self):
        fallback = TekkenTokenizer.__new__(TekkenTokenizer)
        fallback.__dict__.update(self.tok.__dict__)
        fallback._mc_tok = None
        fallback.special_by_str, fallback.special_by_id, fallback.id_to_bytes, fallback.bytes_to_id = {}, {}, {}, {}
        fallback._load_raw_tekken(fallback.tekken_path)
        with self.assertRaises(ValueError):
            fallback.encode_chat([USER, CALLED, {"role": "tool", "tool_call_id": "call_abc", "content": "sun"}],
                                 tools=[WEATHER])

    def test_tool_call_ids_differ_between_replies(self):
        call = self.ids('[TOOL_CALLS]get_weather[ARGS]{"city": "Athens"}</s>')
        for stream in (False, True):
            seen = []
            for _ in range(2):
                status, payload, _ = self.post(call, messages=[USER], tools=[WEATHER], stream=stream)
                self.assertEqual(status, 200, payload[:200])
                if stream:
                    ids = [tc["id"] for e in self.events(payload) if e != "[DONE]"
                           for c in json.loads(e).get("choices", []) for tc in c["delta"].get("tool_calls") or []
                           if tc.get("id")]
                else:
                    ids = [tc["id"] for tc in json.loads(payload)["choices"][0]["message"]["tool_calls"]]
                self.assertEqual(len(ids), 1, payload[:300])
                seen += ids
            self.assertNotEqual(seen[0], seen[1], f"stream={stream}")
            self.assertTrue(all(i.startswith("call_") and len(i) == 29 for i in seen), seen)

    def test_tool_choice_none_keeps_the_tools_and_ends_at_a_call(self):
        out = self.ids('Here you go.[TOOL_CALLS]get_weather[ARGS]{"city": "Athens"}</s>')
        stop = self.tok.special_id("[TOOL_CALLS]")
        for stream in (False, True):
            # the fake engine replays every id; the real one stops at the stop id, so cut the replay there
            status, payload, _ = self.post(out[:out.index(stop) + 1], messages=[USER], tools=[WEATHER],
                                           tool_choice="none", stream=stream)
            self.assertEqual(status, 200, payload[:200])
            self.assertIn("[AVAILABLE_TOOLS]", self.prompt())
            self.assertIn(stop, self.engine.requests[-1]["stop_ids"])
            if stream:
                content, _, args, finish = self.streamed(payload)
            else:
                choice = json.loads(payload)["choices"][0]
                content, finish = choice["message"]["content"], choice["finish_reason"]
                args = choice["message"].get("tool_calls") or {}
            self.assertEqual((content, args, finish), ("Here you go.", {}, "stop"), f"stream={stream}")

    def test_continue_a_reply_with_closed_reasoning(self):
        # the gateway's thinking guard sends this shape (mini-llm-gateway turn.go closeWith)
        partial = {"role": "assistant", "content": "<think>\nIt is sunny.\nI will answer now.\n</think>\n\n"}
        for flag in ({"continue_final_message": True, "add_generation_prompt": False}, {"add_generation_prompt": False}):
            for stream in (False, True):
                status, payload, _ = self.post(self.ids("Sunny.</s>"), messages=[USER, partial], stream=stream, **flag)
                self.assertEqual(status, 200, payload[:200])
                self.assertTrue(self.prompt().endswith("[THINK]It is sunny.\nI will answer now.[/THINK]"),
                                repr(self.prompt()[-80:]))
                if stream:
                    content, reasoning, _, finish = self.streamed(payload)
                else:
                    msg = json.loads(payload)["choices"][0]["message"]
                    content, reasoning, finish = msg["content"], msg.get("reasoning") or "", "stop"
                self.assertEqual((content, reasoning, finish), ("Sunny.", "", "stop"), f"{flag} stream={stream}")

    def test_continue_a_reply_inside_its_reasoning(self):
        partial = {"role": "assistant", "content": "<think>\nLet me check"}
        out = self.ids(" the sky.[/THINK]Sunny.</s>")
        for stream in (False, True):
            status, payload, _ = self.post(out, messages=[USER, partial], continue_final_message=True, stream=stream,
                                           thinking_budget=1000)
            self.assertEqual(status, 200, payload[:200])
            self.assertTrue(self.prompt().endswith("[THINK]Let me check"), repr(self.prompt()[-60:]))
            if stream:
                content, reasoning, _, _ = self.streamed(payload)
                usage = json.loads([e for e in self.events(payload) if e != "[DONE]"][-1])["usage"]
            else:
                d = json.loads(payload)
                content, reasoning, usage = d["choices"][0]["message"]["content"], d["choices"][0]["message"]["reasoning"], d["usage"]
            self.assertEqual((content, reasoning.strip()), ("Sunny.", "the sky."), f"stream={stream}")
            self.assertGreater(usage["completion_tokens_details"]["reasoning_tokens"], 0)

    def test_without_the_flag_a_final_assistant_message_is_history(self):
        status, _, _ = self.post(self.ok, messages=[USER, {"role": "assistant", "content": "Earlier."},
                                                    {"role": "user", "content": "And now?"}])
        self.assertEqual(status, 200)
        self.assertIn("Earlier.</s>", self.prompt())

    def test_null_sampling_fields_take_their_defaults(self):
        status, payload, _ = self.post(self.ok, messages=[USER], temperature=None, top_p=None, min_p=None)
        self.assertEqual(status, 200, payload[:200])
        req = self.engine.requests[-1]
        self.assertEqual((req["temperature"], req["top_p"], req["min_p"]), (1.0, 1.0, 0.005))

    def test_unseeded_requests_get_different_seeds(self):
        seeds = []
        with patch("time.time", return_value=1798000000.0):  # two requests in the same millisecond
            for _ in range(2):
                self.post(self.ok, messages=[USER])
                seeds.append(self.engine.requests[-1]["seed"])
        self.assertNotEqual(seeds[0], seeds[1])
        self.post(self.ok, messages=[USER], seed=-1)
        self.assertEqual(self.engine.requests[-1]["seed"], 0xFFFFFFFF)

    def test_parallel_tool_calls_false_keeps_the_first_call(self):
        two = self.ids('[TOOL_CALLS]get_weather[ARGS]{"city": "Athens"}[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}</s>')
        for stream in (False, True):
            for flag, want in ((False, 1), (True, 2), (None, 2)):
                body = {} if flag is None else {"parallel_tool_calls": flag}
                status, payload, _ = self.post(two, messages=[USER], tools=[WEATHER], stream=stream, **body)
                self.assertEqual(status, 200, payload[:200])
                if stream:
                    _, _, args, finish = self.streamed(payload)
                    calls = list(args.values())
                else:
                    choice = json.loads(payload)["choices"][0]
                    calls = [c["function"]["arguments"] for c in choice["message"]["tool_calls"]]
                    finish = choice["finish_reason"]
                self.assertEqual((len(calls), finish), (want, "tool_calls"), f"stream={stream} flag={flag}")
                self.assertIn("Athens", calls[0])

    def test_a_tool_loop_keeps_its_reasoning(self):
        result = {"role": "tool", "tool_call_id": "call_abc", "content": "sun"}
        for key in ("reasoning_content", "reasoning"):
            called = {**CALLED, key: "CODEWORD-PELICAN"}
            for tail in ([result], [result, {"role": "user", "content": "<system-reminder>be brief</system-reminder>"}]):
                status, payload, _ = self.post(self.ok, messages=[USER, called, *tail], tools=[WEATHER])
                self.assertEqual(status, 200, payload[:200])
                self.assertIn("[THINK]CODEWORD-PELICAN[/THINK][TOOL_CALLS]get_weather", self.prompt(), f"{key} {len(tail)}")

    def test_reasoning_before_the_last_user_turn_is_dropped(self):
        old = {"role": "assistant", "content": "It is sunny.", "reasoning_content": "OLD-THOUGHT"}
        new = {**CALLED, "reasoning_content": "NEW-THOUGHT"}
        messages = [USER, old, {"role": "user", "content": "And tomorrow?"}, new,
                    {"role": "tool", "tool_call_id": "call_abc", "content": "rain"}]
        status, payload, _ = self.post(self.ok, messages=messages, tools=[WEATHER])
        self.assertEqual(status, 200, payload[:200])
        self.assertNotIn("OLD-THOUGHT", self.prompt())
        self.assertIn("It is sunny.", self.prompt())
        self.assertIn("[THINK]NEW-THOUGHT[/THINK]", self.prompt())


class UnknownPathTest(unittest.TestCase):
    def test_post_to_an_unknown_path_is_404_without_reading_the_body(self):
        # swap layers probe POST /internal/persist with an empty body and treat 404 as "nothing to persist"
        engine = Mock()
        for body in (b"", b"not json"):
            request = (b"POST /internal/persist HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n"
                       % len(body)) + body
            sock = Mock()
            sock.makefile.return_value = io.BytesIO(request)
            reply = io.BytesIO()
            sock.sendall.side_effect = reply.write
            handler = make_handler(engine, Mock(), "test")
            with patch.dict(os.environ, {"API_KEY": "", "NC_API_KEY": ""}), patch.object(handler, "log_message"):
                handler(sock, ("127.0.0.1", 1), None)
            sock.makefile.return_value = io.BytesIO(reply.getvalue())
            with HTTPResponse(sock) as response:
                response.begin()
                self.assertEqual(response.status, 404, body)
            engine.stream_tokens.assert_not_called()


if __name__ == "__main__":
    unittest.main()
