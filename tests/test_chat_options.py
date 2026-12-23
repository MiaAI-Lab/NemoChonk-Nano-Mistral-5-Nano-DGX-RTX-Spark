"""Exercise the HTTP handler in memory, without a model, GPU or listening socket."""

import io
import json
import os
import sys
import unittest
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from http_server import _parse_args, make_handler
from tekken_tokenizer import TekkenTokenizer


TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
NAMED = {"type": "function", "function": {"name": "lookup"}}
SECOND = {"type": "function", "function": {"name": "calculator", "parameters": {"type": "object"}}}
START, ARGS, CALL_ID, EOS = 701, 702, 703, 704
MARKERS = {"[TOOL_CALLS]": START, "[ARGS]": ARGS, "[CALL_ID]": CALL_ID}


class ChatOptionsTest(unittest.TestCase):
    def post(self, pieces=("ok",), *, done=True, confirmed=True, fallback=False, **options):
        self.engine = Mock()
        # Use the real forced-tool logic without loading the model vocabulary.
        self.tokenizer = TekkenTokenizer.__new__(TekkenTokenizer)
        self.tokenizer.eos_id = EOS
        self.tokenizer.encode_chat = Mock(return_value=([42], []))
        self.tokenizer._mc_tok = None if fallback else Mock()
        if not fallback:
            native = self.tokenizer._mc_tok.instruct_tokenizer.tokenizer
            native.get_special_token.side_effect = MARKERS.__getitem__
            native.encode.side_effect = lambda text, **kw: list(text.encode())
        # Integers are control IDs. Strings represent ordinary decoded tokens.
        vocab = {i: piece for i, piece in enumerate(pieces) if isinstance(piece, str)}
        vocab.update({v: k for k, v in MARKERS.items()})
        self.tokenizer.decode_ids = lambda ids, **kw: "".join(vocab[i] for i in ids)
        events = [{"token": i if isinstance(piece, str) else piece} for i, piece in enumerate(pieces)]
        if done:
            events.append({"done": True, "tool_header": confirmed, "generated_tokens": len(pieces), "cached_tokens": 7})
        self.engine.stream_tokens.return_value = events
        messages = [{"role": "user", "content": "Hello"}]
        body = json.dumps({"model": "test", "messages": messages, **options}).encode()
        request = (
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
            b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body)
        )
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(request + body)
        reply = io.BytesIO()
        sock.sendall.side_effect = reply.write
        handler = make_handler(self.engine, self.tokenizer, "test")
        env = {"API_KEY": "", "NC_API_KEY": "", "NC_MAX_BODY_BYTES": "65536"}
        with patch.dict(os.environ, env), patch.object(handler, "log_message"):
            handler(sock, ("127.0.0.1", 1), None)
        sock.makefile.return_value = io.BytesIO(reply.getvalue())
        with HTTPResponse(sock) as response:
            response.begin()
            return response.status, response.getheader("Content-Type"), response.read()

    def assert_rejected(self, param, value, tools=TOOLS, **kwargs):
        for stream in (False, True):
            with self.subTest(param=param, value=value, stream=stream):
                status, content_type, payload = self.post(tools=tools, stream=stream, **kwargs, **{param: value})
                self.assertEqual(status, 400)
                self.assertEqual(content_type, "application/json")
                error = json.loads(payload)["error"]
                self.assertEqual(error["type"], "invalid_request_error")
                self.assertEqual(error["param"], param)
                self.assertTrue(error["message"])
                self.tokenizer.encode_chat.assert_not_called()
                self.engine.stream_tokens.assert_not_called()

    def test_invalid_forced_requests(self):
        for tools in (None, [], {}, [None], TOOLS * 2, [{"type": "custom"}], [{"type": "function"}],
                      [{"type": "function", "function": {"name": "x[ARGS]"}}],
                      [{"type": "function", "function": {"name": "x", "strict": True}}]):
            self.assert_rejected("tool_choice", "required", tools=tools)
        self.assert_rejected("tool_choice", NAMED, tools=[SECOND])
        self.assert_rejected("tool_choice", NAMED, fallback=True)
        self.assert_rejected("tool_choice", {"type": "function", "function": {"name": []}})

    def test_force_another_call_after_a_result(self):
        prior = {"id": "Trial0001", "type": "function", "function": {
            "name": "calculator", "arguments": '{"expression":"7*8"}'}}
        messages = [
            {"role": "user", "content": "What is 7 times 8?"},
            {"role": "assistant", "content": None, "tool_calls": [prior]},
            {"role": "tool", "name": "calculator", "tool_call_id": prior["id"], "content": "56"},
        ]
        named = {"type": "function", "function": {"name": "calculator"}}
        for choice, tools in (("required", [SECOND]), (named, [SECOND, *TOOLS])):
            with self.subTest(choice=choice):
                pieces = (START, *b'calculator', ARGS, '{"expression":', '"7*8"}', EOS)
                status, _, payload = self.post(pieces, messages=messages, tools=tools, tool_choice=choice)
                self.assertEqual(status, 200)
                self.assertEqual(self.tokenizer.encode_chat.call_args.args[0], messages)
                req = self.engine.stream_tokens.call_args.args[0]
                self.assertEqual(req["prompt_ids"], [42])
                self.assertEqual(req["tool_header_ids"], [START, *b"calculator", ARGS])
                self.assertEqual(req["stop_ids"], [EOS, START])
                response = json.loads(payload)
                self.assertEqual(response["usage"]["completion_tokens"], len(pieces))
                result, = response["choices"]
                self.assertEqual(result["finish_reason"], "tool_calls")
                self.assertIsNone(result["message"]["content"])
                call, = result["message"]["tool_calls"]
                self.assertRegex(call["id"], r"^[a-zA-Z0-9]{9}$")
                self.assertNotEqual(call["id"], prior["id"])
                self.assertEqual(call["function"], prior["function"])

    def test_multi_tool_required_allows_model_selection(self):
        args = '{"text":"[TOOL_CALLS] [ARGS] </s>"}'
        for name in ("calculator", "lookup"):
            with self.subTest(name=name):
                pieces = (START, *name.encode(), ARGS, args, START)
                status, _, payload = self.post(pieces, tools=[SECOND, *TOOLS], tool_choice="required")
                self.assertEqual(status, 200)
                req = self.engine.stream_tokens.call_args.args[0]
                self.assertEqual(req["prompt_ids"], [42])
                self.assertEqual(req["tool_header_ids"], [START, *b"calculator", ARGS, -1, START, *b"lookup", ARGS])
                call, = json.loads(payload)["choices"][0]["message"]["tool_calls"]
                self.assertEqual(call["function"], {"name": name, "arguments": args})

    def test_named_choice_with_conflicting_prompt_and_shared_prefix(self):
        archive = {"type": "function", "function": {"name": "lookup_archive"}}
        choice = {"type": "function", "function": {"name": "lookup_archive"}}
        tools = [*TOOLS, archive]
        messages = [{"role": "user", "content": "Use lookup for Paris."}]
        pieces = (START, *b"lookup_archive", ARGS, '{"city":"Paris"}', EOS)
        for mode in (choice, "required", "auto"):
            with self.subTest(mode=mode):
                output = ("ok", EOS) if mode == "auto" else pieces
                status, _, _ = self.post(output, messages=messages, tools=tools, tool_choice=mode)
                self.assertEqual(status, 200)
                self.tokenizer.encode_chat.assert_called_once_with(
                    messages, reasoning_effort="high", tools=[archive] if mode == choice else tools)
                if mode == choice:
                    req = self.engine.stream_tokens.call_args.args[0]
                    self.assertEqual(req["tool_header_ids"], [START, *b"lookup_archive", ARGS])
                self.assertEqual(tools, [*TOOLS, archive])

    def test_stream_validated_tool_and_usage(self):
        status, mime, payload = self.post((START, *b'lookup', ARGS, '{"id":42}', EOS), tools=TOOLS, tool_choice=NAMED, stream=True)
        self.assertEqual((status, mime), (200, "text/event-stream"))
        first, last, end = [line[6:] for line in payload.splitlines() if line.startswith(b"data: ")]
        self.assertEqual(end, b"[DONE]")
        first, last = json.loads(first), json.loads(last)
        self.assertEqual(first["object"], "chat.completion.chunk")
        self.assertEqual(first["id"], last["id"])
        delta = first["choices"][0]["delta"]
        self.assertEqual(delta["role"], "assistant")
        call, = delta["tool_calls"]
        self.assertEqual((call["index"], call["type"]), (0, "function"))
        self.assertEqual(call["function"], {"name": "lookup", "arguments": '{"id":42}'})
        self.assertEqual(last["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(last["usage"]["prompt_tokens_details"]["cached_tokens"], 7)
        self.assertEqual(last["usage"]["completion_tokens"], 10)

    def test_invalid_output_never_reaches_clients_as_a_call(self):
        for stream in (False, True):
            for pieces in ((), (EOS,), ("answer", EOS), ("{", EOS), ("[]", EOS), ('{"n":NaN}', EOS),
                           ('{"x":NaN,"x":1}', EOS), ('{"x":{"y":1,"y":2}}', EOS), ('{"x":1e999}', EOS),
                           ('{"x":"', ARGS, '"}', EOS),
                           ("{} trailing", EOS), ("{}",), ("{}", START, "{}", EOS),
                           ("calculator", ARGS, "{}", EOS)):
                with self.subTest(stream=stream, pieces=pieces):
                    status, mime, payload = self.post((START, *b"lookup", ARGS, *pieces), tools=[SECOND, *TOOLS], tool_choice=NAMED,
                                                     stream=stream)
                    self.assertEqual((status, mime), (502, "application/json"))
                    self.assertEqual(json.loads(payload)["error"]["code"], "invalid_tool_call")
                    self.assertNotIn(b"tool_calls", payload)
            for pieces in ((START, *b"unknown", ARGS, "{}", EOS), ("lookup[ARGS]{}", EOS),
                           (START, *b"lookup", CALL_ID, ARGS, "{}", EOS)):
                status, _, _ = self.post(pieces, tools=[SECOND, *TOOLS], tool_choice="required", stream=stream)
                self.assertEqual(status, 502)
            valid = (START, *b"lookup", ARGS, "{}", EOS)
            for flags in ({"done": False}, {"confirmed": False}):
                status, _, _ = self.post(valid, tools=TOOLS, tool_choice="required", stream=stream, **flags)
                self.assertEqual(status, 502)
            wrong = (START, *b"calculator", ARGS, "{}", EOS)
            status, _, _ = self.post(wrong, tools=[SECOND, *TOOLS], tool_choice=NAMED, stream=stream)
            self.assertEqual(status, 502)

    def test_other_unsupported_tool_choices(self):
        for choice in ("none", "invalid", {}, [], False):
            self.assert_rejected("tool_choice", choice)

    def test_unsupported_response_formats(self):
        schema = {"name": "result", "strict": True, "schema": {"type": "object"}}
        for fmt in ({"type": "json_schema", "json_schema": schema}, {"type": "json_object"}, {}, [], "text"):
            self.assert_rejected("response_format", fmt)

    def test_default_and_plain_text(self):
        for options in ({}, {"tool_choice": None, "response_format": None},
                        {"tool_choice": "auto", "tools": TOOLS, "response_format": {"type": "text"}}):
            with self.subTest(options=options):
                status, _, payload = self.post(**options)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(payload)["choices"][0]["message"]["content"], "ok")

    def test_auto_still_streams_tool_calls(self):
        pieces = ("[TOOL_CALLS]", "lookup", "[ARGS]", '{"id":', "42}")
        status, content_type, payload = self.post(pieces, stream=True, tools=TOOLS, tool_choice="auto")
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "text/event-stream")
        self.assertEqual(self.tokenizer.encode_chat.call_args.kwargs["tools"], TOOLS)
        req = self.engine.stream_tokens.call_args.args[0]
        self.assertEqual(req["prompt_ids"], [42])
        self.assertEqual(req["stop_ids"], [EOS])
        self.assertNotIn("tool_header_ids", req)
        self.assertGreater(self.engine.stream_tokens.call_args.kwargs["keepalive_s"], 0)
        data = [line[6:] for line in payload.splitlines() if line.startswith(b"data: ")]
        self.assertEqual(data.pop(), b"[DONE]")
        choices = [json.loads(item)["choices"][0] for item in data]
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        calls = [tc["function"] for c in choices for tc in c["delta"].get("tool_calls", [])]
        self.assertEqual(calls[0]["name"], "lookup")
        self.assertEqual(json.loads("".join(c["arguments"] for c in calls)), {"id": 42})

    def test_custom_served_model_name_cli_and_env(self):
        base = ["--socket", "/tmp/test.sock", "--model-dir", "/tmp/model"]
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_parse_args(base).model_name, "NemoChonk-Nano")
        with patch.dict(os.environ, {"MODEL_NAME": "custom-env-name"}, clear=True):
            self.assertEqual(_parse_args(base).model_name, "custom-env-name")
            self.assertEqual(_parse_args([*base, "--model-name", "cli-name"]).model_name, "cli-name")
            self.assertEqual(_parse_args([*base, "--served-model-name", "vllm-alias"]).model_name, "vllm-alias")

    def _raw_request(self, path, body_dict, tokenizer=None, engine=None, env_extra=None):
        if tokenizer is None:
            tokenizer = Mock()
            tokenizer.eos_id = EOS
            tokenizer.encode_chat.return_value = ([42], [])
            tokenizer.forced_tool.return_value = None
            tokenizer.decode_ids.return_value = "ok"
        if engine is None:
            engine = Mock()
            engine.health.return_value = {"max_seq_len": 1048576}
            engine.stream_tokens.return_value = [{"token": 0}, {"done": True, "generated_tokens": 1, "cached_tokens": 0}]
        body = json.dumps(body_dict).encode()
        request = (
            f"POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode()
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(request + body)
        reply = io.BytesIO()
        sock.sendall.side_effect = reply.write
        handler = make_handler(engine, tokenizer, "test")
        env = {"API_KEY": "", "NC_API_KEY": "", "NC_MAX_BODY_BYTES": "65536", **(env_extra or {})}
        with patch.dict(os.environ, env), patch.object(handler, "log_message"):
            handler(sock, ("127.0.0.1", 1), None)
        sock.makefile.return_value = io.BytesIO(reply.getvalue())
        with HTTPResponse(sock) as response:
            response.begin()
            raw = response.read()
            parsed = json.loads(raw) if response.getheader("Content-Type") == "application/json" else raw
            return response.status, parsed, tokenizer, engine

    def test_chat_template_kwargs_reasoning_effort(self):
        # omp payload: chat_template_kwargs with xhigh
        status, _, tok, _ = self._raw_request(
            "/v1/chat/completions",
            {
                "model": "test",
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_kwargs": {"thinking": True, "enable_thinking": True, "reasoning_effort": "xhigh"},
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(tok.encode_chat.call_args.kwargs["reasoning_effort"], "xhigh")

        # enable_thinking=False maps to reasoning_effort="none"
        status, _, tok, _ = self._raw_request(
            "/v1/chat/completions",
            {
                "model": "test",
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(tok.encode_chat.call_args.kwargs["reasoning_effort"], "none")

        # Default reasoning_effort remains "high" when omitted and env is unset
        status, _, tok, _ = self._raw_request(
            "/v1/chat/completions",
            {"model": "test", "messages": [{"role": "user", "content": "Hello"}]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(tok.encode_chat.call_args.kwargs["reasoning_effort"], "high")

        # NC_DEFAULT_REASONING_EFFORT and NC_DEFAULT_MAX_TOKENS override defaults when omitted
        status, _, tok, eng = self._raw_request(
            "/v1/chat/completions",
            {"model": "test", "messages": [{"role": "user", "content": "Hello"}]},
            env_extra={"NC_DEFAULT_REASONING_EFFORT": "max", "NC_DEFAULT_MAX_TOKENS": "8192"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(tok.encode_chat.call_args.kwargs["reasoning_effort"], "max")
        self.assertEqual(eng.stream_tokens.call_args.args[0]["max_tokens"], 8192)

    def test_stop_sequences_non_streaming_and_streaming(self):
        status, _, payload = self.post(("one, two, ", "three, four, fi", "ve, six"), stop=["five"])
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)["choices"][0]["message"]["content"], "one, two, three, four, ")

        status, _, payload = self.post(
            ("one, two, ", "three, four, fi", "ve, six"),
            stream=True,
            stop="five",
        )
        self.assertEqual(status, 200)
        data = [line[6:] for line in payload.splitlines() if line.startswith(b"data: ")]
        self.assertEqual(data.pop(), b"[DONE]")
        chunks = [json.loads(item) for item in data]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        self.assertEqual(text, "one, two, three, four, ")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

        # Keepalive mid-stop-sequence must not flush partial stop prefix
        tok = Mock()
        tok.eos_id = EOS
        tok.forced_tool.return_value = None
        tok.encode_chat.return_value = ([42], [])
        tok.special_by_str = {}
        tok.decode_ids.side_effect = lambda ids, skip_special=False: ["one, fi", "ve, six"][ids[0]]
        eng = Mock()
        eng.health.return_value = {"max_seq_len": 1048576}
        eng.stream_tokens.return_value = [
            {"token": 0},
            {"keepalive": True},
            {"token": 1},
            {"done": True, "generated_tokens": 2, "cached_tokens": 0},
        ]
        status, raw, _, _ = self._raw_request(
            "/v1/chat/completions",
            {"model": "test", "messages": [{"role": "user", "content": "hi"}], "stream": True, "stop": "five"},
            tokenizer=tok,
            engine=eng,
        )
        self.assertEqual(status, 200)
        data = [line[6:] for line in raw.splitlines() if line.startswith(b"data: ")]
        self.assertEqual(data.pop(), b"[DONE]")
        stream_text = "".join(json.loads(item)["choices"][0]["delta"].get("content", "") for item in data)
        self.assertEqual(stream_text, "one, ")

    def test_error_envelope_boundary_checks(self):
        # Missing messages -> 400
        status, data, _, _ = self._raw_request("/v1/chat/completions", {"model": "test", "max_tokens": 10})
        self.assertEqual(status, 400)
        self.assertEqual(data["error"]["param"], "messages")

        # Unknown model -> 404
        status, data, _, _ = self._raw_request(
            "/v1/chat/completions",
            {"model": "nonexistent_model_xyz", "messages": [{"role": "user", "content": "Ping"}], "max_tokens": 10},
        )
        self.assertEqual(status, 404)
        self.assertEqual(data["error"]["param"], "model")

        # max_tokens > max_seq_len -> 400
        status, data, _, _ = self._raw_request(
            "/v1/chat/completions",
            {"model": "test", "messages": [{"role": "user", "content": "Ping"}], "max_tokens": 100_000_000},
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"]["param"], "max_tokens")

        # Bool max_tokens -> 400
        status, data, _, _ = self._raw_request(
            "/v1/chat/completions",
            {"model": "test", "messages": [{"role": "user", "content": "Ping"}], "max_tokens": True},
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"]["param"], "max_tokens")

        # Prompt length >= max_seq_len -> 400
        tok = Mock()
        tok.forced_tool.return_value = None
        tok.encode_chat.return_value = ([1] * 128, [])
        eng = Mock()
        eng.health.return_value = {"max_seq_len": 128}
        status, data, _, _ = self._raw_request(
            "/v1/chat/completions",
            {"model": "test", "messages": [{"role": "user", "content": "Too long"}], "max_tokens": 10},
            tokenizer=tok,
            engine=eng,
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"]["code"], "context_length_exceeded")
        self.assertEqual(eng.health.call_count, 1)


if __name__ == "__main__":
    unittest.main()
