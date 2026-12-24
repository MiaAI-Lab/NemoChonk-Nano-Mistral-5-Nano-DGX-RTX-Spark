"""Tool call ids must be unique across replies, not per-reply counters.

Before: a call the model wrote without [CALL_ID] got call_0, call_1, ... in
every reply (streamed via _ToolCallStreamer, whole via split_reasoning_and_tools),
so a conversation's second tool turn reused the first turn's ids and clients
that key results by id (Claude Code does) matched them to the wrong call.
Now: call_ + 24 random hex digits, as forced calls already did.

No model, GPU or socket needed.
"""

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from http_server import _ToolCallStreamer
from tekken_tokenizer import split_reasoning_and_tools

HEX24 = re.compile(r"^call_[0-9a-f]{24}$")
ONE_CALL = '[TOOL_CALLS]get_weather[ARGS]{"city":"Beijing"}'
TWO_CALLS = ONE_CALL + '[TOOL_CALLS]get_time[ARGS]{"tz":"UTC"}'


class ToolCallIdTest(unittest.TestCase):
    # ---- whole (non-streamed) path -------------------------------------
    def test_whole_reply_id_shape(self):
        _, _, calls = split_reasoning_and_tools(ONE_CALL)
        self.assertEqual(len(calls), 1)
        self.assertRegex(calls[0]["id"], HEX24)

    def test_two_whole_replies_do_not_share_an_id(self):
        a = split_reasoning_and_tools(ONE_CALL)[2][0]["id"]
        b = split_reasoning_and_tools(ONE_CALL)[2][0]["id"]
        self.assertNotEqual(a, b, "a second tool turn reused the first turn's id")

    def test_calls_in_one_reply_differ(self):
        _, _, calls = split_reasoning_and_tools(TWO_CALLS)
        ids = [c["id"] for c in calls]
        self.assertEqual(len(ids), 2)
        self.assertEqual(len(set(ids)), 2, "two calls in one reply share an id")

    def test_model_supplied_call_id_is_kept(self):
        text = '[TOOL_CALLS]get_weather[CALL_ID]call_abc123[ARGS]{"city":"Beijing"}'
        _, _, calls = split_reasoning_and_tools(text)
        self.assertEqual(calls[0]["id"], "call_abc123")

    # ---- streamed path -------------------------------------------------
    def _stream_one_reply(self):
        s = _ToolCallStreamer()
        s.start_call()
        deltas = s._emit_header_and_tail("get_weather", '{"city":"Beijing"}')
        return [d["id"] for d in deltas if "id" in d]

    def test_streamed_id_shape(self):
        ids = self._stream_one_reply()
        self.assertTrue(ids)
        self.assertRegex(ids[0], HEX24)

    def test_two_streamed_replies_do_not_share_an_id(self):
        self.assertNotEqual(self._stream_one_reply()[0], self._stream_one_reply()[0])

    def test_streamed_delta_index_still_sequential(self):
        # The OpenAI delta "index" field must stay 0-based inside one reply;
        # only the id became random.
        s = _ToolCallStreamer()
        s.start_call()
        first = s._emit_header_and_tail("get_weather", '{"city":"Beijing"}')
        s.start_call()
        second = s._emit_header_and_tail("get_time", '{"tz":"UTC"}')
        idx = [d["index"] for d in first + second if "index" in d]
        self.assertEqual(min(idx), 0)
        self.assertEqual(max(idx), 1)


if __name__ == "__main__":
    unittest.main()
