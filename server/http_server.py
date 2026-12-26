#!/usr/bin/env python3
"""OpenAI-compatible multimodal HTTP/SSE frontend for nemochonk_engine (LAN-accessible)."""

from __future__ import annotations

import argparse
import ctypes
import hmac
import json
import os
import secrets
import select
import signal
import socket
import subprocess
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

# Prevent CPU thread oversubscription across multiprocess HTTP/tokenizer workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")

from tekken_tokenizer import TekkenTokenizer, new_call_id, split_reasoning_and_tools, split_think_prefix


class ShmImageRingClient:
    """Process-shared 3-slot FP32 POSIX SHM Image Ring client (backed by build/libnc_shm.so)."""

    def __init__(self, sock_path: str) -> None:
        self._lib = None
        self._ring = None
        self._shm_name = b""
        so_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build", "libnc_shm.so"))
        if not os.path.exists(so_path):
            return
        try:
            lib = ctypes.CDLL(so_path)
            lib.nc_shm_ring_name_from_sock.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
            lib.nc_shm_ring_name_from_sock.restype = None
            lib.nc_shm_ring_open.argtypes = [ctypes.c_char_p]
            lib.nc_shm_ring_open.restype = ctypes.c_void_p
            lib.nc_shm_ring_close.argtypes = [ctypes.c_void_p]
            lib.nc_shm_ring_close.restype = None
            lib.nc_shm_ring_reserve.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.nc_shm_ring_reserve.restype = ctypes.c_int
            lib.nc_shm_ring_write.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            lib.nc_shm_ring_write.restype = ctypes.c_int
            lib.nc_shm_ring_commit.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.nc_shm_ring_commit.restype = ctypes.c_int
            lib.nc_shm_ring_abort.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.nc_shm_ring_abort.restype = None

            name_buf = ctypes.create_string_buffer(128)
            lib.nc_shm_ring_name_from_sock(sock_path.encode("utf-8"), name_buf, 128)
            self._shm_name = name_buf.value
            self._lib = lib
            self._ring = lib.nc_shm_ring_open(self._shm_name)
        except Exception:
            self._lib = None
            self._ring = None

    def _ensure_open(self) -> bool:
        if self._ring:
            return True
        if self._lib and self._shm_name:
            self._ring = self._lib.nc_shm_ring_open(self._shm_name)
        return bool(self._ring)

    def publish_images(self, images: list[tuple[int, int, bytes]]) -> tuple[list[dict[str, Any]], list[int], list[int]] | None:
        """Atomically publish 1..3 FP32 CHW images into the shared ring; returns (descs, slots, gens) or None."""
        n = len(images)
        if n <= 0 or n > 3 or not self._ensure_open():
            return None
        c_slots = (ctypes.c_int * 3)()
        c_gens = (ctypes.c_uint64 * 3)()
        reserved = False
        for _ in range(10):
            if self._lib.nc_shm_ring_reserve(self._ring, n, c_slots, c_gens) == 0:
                reserved = True
                break
            time.sleep(0.002)
        if not reserved:
            return None

        slots = [int(c_slots[i]) for i in range(n)]
        gens = [int(c_gens[i]) for i in range(n)]
        descs: list[dict[str, Any]] = []
        for i, (h, w, raw_f32) in enumerate(images):
            buf = ctypes.c_char_p(raw_f32)
            rc = self._lib.nc_shm_ring_write(
                self._ring, slots[i], gens[i], int(h), int(w), ctypes.cast(buf, ctypes.c_void_p), len(raw_f32)
            )
            if rc != 0:
                self._lib.nc_shm_ring_abort(self._ring, n, c_slots, c_gens)
                return None
            descs.append({"height": h, "width": w, "shm_slot": slots[i], "shm_gen": gens[i]})

        if self._lib.nc_shm_ring_commit(self._ring, n, c_slots, c_gens) != 0:
            self._lib.nc_shm_ring_abort(self._ring, n, c_slots, c_gens)
            return None
        return descs, slots, gens

    def abort(self, slots: list[int], gens: list[int]) -> None:
        if not slots or not self._ring or not self._lib:
            return
        n = len(slots)
        c_slots = (ctypes.c_int * 3)()
        c_gens = (ctypes.c_uint64 * 3)()
        for i in range(n):
            c_slots[i] = slots[i]
            c_gens[i] = gens[i]
        self._lib.nc_shm_ring_abort(self._ring, n, c_slots, c_gens)


class ReusePortThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 256

    def __init__(self, server_address, RequestHandlerClass, reuse_port: bool = False):
        self._reuse_port = reuse_port
        super().__init__(server_address, RequestHandlerClass)

    def server_bind(self) -> None:
        if self._reuse_port and hasattr(socket, "SO_REUSEPORT"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        super().server_bind()


def _extract_prediction_text(pred: Any) -> str:
    if isinstance(pred, str):
        return pred
    if isinstance(pred, dict):
        c = pred.get("content", "")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            parts = []
            for item in c:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts)
    return ""


def _output_tokens(value: str | int) -> int:
    # The engine reads max_tokens into a signed C++ int.
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 1 <= value <= 2**31 - 1:
        raise ValueError("expected an integer from 1 to 2147483647")
    return value


def _normalize_stop_sequences(stop_val: Any) -> list[str]:
    if isinstance(stop_val, str):
        return [stop_val] if stop_val else []
    if isinstance(stop_val, list):
        return [s for s in stop_val if isinstance(s, str) and s]
    return []


def _find_stop_sequence(text: str, stop_seqs: list[str]) -> tuple[str, str | None]:
    earliest: int | None = None
    matched: str | None = None
    for seq in stop_seqs:
        idx = text.find(seq)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
            matched = seq
    if earliest is None:
        return text, None
    return text[:earliest], matched


def _anthropic_to_openai_chat(body: dict[str, Any]) -> tuple[dict[str, Any], list[str], int, bool]:
    """Convert an Anthropic `/v1/messages` body into internal chat options.

    Returns `(openai_body, stop_sequences, thinking_budget, is_disabled_thinking)`.
    """
    messages: list[dict[str, Any]] = []

    sys_val = body.get("system")
    if isinstance(sys_val, str) and sys_val:
        messages.append({"role": "system", "content": sys_val})
    elif isinstance(sys_val, list):
        sys_parts = [
            p.get("text", "") for p in sys_val if isinstance(p, dict) and p.get("type") == "text"
        ]
        sys_text = "\n".join(s for s in sys_parts if s)
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    def _img_part(src: Any) -> dict[str, Any] | None:
        if not isinstance(src, dict):
            return None
        stype = src.get("type")
        if stype == "base64":
            media = src.get("media_type") or "image/png"
            data = src.get("data") or ""
            return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}
        if stype == "url" and isinstance(src.get("url"), str):
            return {"type": "image_url", "image_url": {"url": src["url"]}}
        return None

    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ValueError("'messages' must be a non-empty list.")

    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": "" if content is None else str(content)})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            think_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    text_parts.append(str(blk.get("text", "")))
                elif btype == "thinking":
                    t = blk.get("thinking", "")
                    if isinstance(t, str) and t:
                        think_parts.append(t)
                elif btype == "tool_use":
                    inp = blk.get("input")
                    args_str = inp if isinstance(inp, str) else json.dumps(inp if inp is not None else {})
                    tool_calls.append({
                        "id": str(blk.get("id") or f"toolu_{uuid.uuid4().hex[:24]}"),
                        "type": "function",
                        "function": {"name": str(blk.get("name", "")), "arguments": args_str},
                    })
            amsg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or (None if tool_calls else "")}
            if think_parts:
                amsg["reasoning_content"] = "\n".join(think_parts)
            if tool_calls:
                amsg["tool_calls"] = tool_calls
            messages.append(amsg)
        else:
            # user message: tool_result blocks become separate role=tool messages, remaining parts stay role=user
            user_parts: list[dict[str, Any]] = []
            tool_msgs: list[dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    tcontent = blk.get("content", "")
                    if isinstance(tcontent, list):
                        tparts: list[dict[str, Any]] = []
                        for tb in tcontent:
                            if not isinstance(tb, dict):
                                continue
                            if tb.get("type") == "text":
                                tparts.append({"type": "text", "text": str(tb.get("text", ""))})
                            elif tb.get("type") == "image":
                                ip = _img_part(tb.get("source"))
                                if ip is not None:
                                    tparts.append(ip)
                        if any(p["type"] == "image_url" for p in tparts):
                            tc_out: Any = tparts
                        else:
                            tc_out = "".join(p["text"] for p in tparts)
                    elif tcontent is None:
                        tc_out = ""
                    else:
                        tc_out = str(tcontent)
                    tool_msgs.append({
                        "role": "tool",
                        "tool_call_id": str(blk.get("tool_use_id") or ""),
                        "content": tc_out,
                    })
                elif btype == "text":
                    user_parts.append({"type": "text", "text": str(blk.get("text", ""))})
                elif btype == "image":
                    ip = _img_part(blk.get("source"))
                    if ip is not None:
                        user_parts.append(ip)
            messages.extend(tool_msgs)
            if user_parts:
                if any(p["type"] == "image_url" for p in user_parts):
                    messages.append({"role": "user", "content": user_parts})
                else:
                    messages.append({"role": "user", "content": "".join(p["text"] for p in user_parts)})

    tools_out: list[dict[str, Any]] | None = None
    raw_tools = body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        tools_out = []
        for t in raw_tools:
            if not isinstance(t, dict) or not t.get("name"):
                continue
            fn: dict[str, Any] = {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
            }
            tools_out.append({"type": "function", "function": fn})

    oai: dict[str, Any] = {"messages": messages}
    if tools_out:
        oai["tools"] = tools_out

    tc = body.get("tool_choice")
    if isinstance(tc, dict):
        tctype = tc.get("type")
        if tctype == "auto":
            oai["tool_choice"] = "auto"
        elif tctype == "any":
            oai["tool_choice"] = "required"
        elif tctype == "none":
            oai["tool_choice"] = "none"
        elif tctype == "tool" and isinstance(tc.get("name"), str):
            oai["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
        if tc.get("disable_parallel_tool_use") is True:
            oai["parallel_tool_calls"] = False

    if "temperature" in body:
        oai["temperature"] = body["temperature"]
    if "top_p" in body:
        oai["top_p"] = body["top_p"]
    if "max_tokens" in body:
        oai["max_tokens"] = body["max_tokens"]

    thinking = body.get("thinking")
    budget = 0
    disabled = False
    if isinstance(thinking, dict):
        th_type = str(thinking.get("type", "")).strip().lower()
        if th_type == "disabled":
            disabled = True
            oai["thinking"] = {"type": "disabled"}
        elif th_type == "enabled":
            bt = thinking.get("budget_tokens")
            if bt is not None:
                if isinstance(bt, bool) or not isinstance(bt, int) or bt < 0:
                    raise ValueError("Invalid thinking.budget_tokens: expected a non-negative integer.")
                budget = bt
    stop_seqs = _normalize_stop_sequences(body.get("stop_sequences"))
    return oai, stop_seqs, budget, disabled


def _thinking_disabled(body: dict[str, Any], effort: Any) -> tuple[bool, str]:
    """Return `(disabled, param_name)` when a caller requests direct answers without reasoning."""
    if isinstance(effort, str) and effort.strip().lower() == "none":
        return True, "reasoning_effort"
    ctk = body.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        if ctk.get("enable_thinking") is False:
            return True, "chat_template_kwargs.enable_thinking"
        if ctk.get("thinking") is False:
            return True, "chat_template_kwargs.thinking"
        mode = ctk.get("thinking_mode")
        if isinstance(mode, str) and mode.strip().lower() in ("disabled", "off", "chat", "none"):
            return True, "chat_template_kwargs.thinking_mode"
    if body.get("enable_thinking") is False:
        return True, "enable_thinking"
    top_thinking = body.get("thinking")
    if top_thinking is False:
        return True, "thinking"
    if isinstance(top_thinking, dict) and str(top_thinking.get("type", "")).strip().lower() == "disabled":
        return True, "thinking"
    return False, ""


def _validate_chat_constraints(body: dict[str, Any]) -> tuple[str, str] | None:
    """Validate chat options before encoding the tool constraints."""
    kwargs = body.get("chat_template_kwargs")
    if kwargs is not None:
        if not isinstance(kwargs, dict):
            return "chat_template_kwargs", "Expected an object for chat_template_kwargs."
        if "enable_thinking" in kwargs and not isinstance(kwargs["enable_thinking"], bool):
            return "chat_template_kwargs.enable_thinking", "Expected a boolean for enable_thinking."
    if "response_format" in body and body["response_format"] is not None:
        rf = body["response_format"]
        if not isinstance(rf, dict):
            return (
                "response_format",
                f"Invalid response_format={rf!r}: expected an object with type='text' or omitted.",
            )
        rf_type = rf.get("type")
        if rf_type != "text":
            return (
                "response_format",
                f"Unsupported response_format type={rf_type!r}: this server does not enforce "
                "structured output or JSON constraints (only omitted or {'type': 'text'} is supported).",
            )

    return None


class _ToolCallStreamer:
    """Incrementally converts Mistral Tekken v15 `[TOOL_CALLS]` tokens into OpenAI SSE deltas.

    Streams:
      [TOOL_CALLS]<name>([CALL_ID]<id>)?[ARGS]<json>([TOOL_CALLS]...)*
    emitting header and argument chunks immediately so clients never hit
    idle stream timeouts while generating large multi-file tool calls. Falls back
    to legacy JSON parsing via `split_reasoning_and_tools` if `[ARGS]` never appears.
    """

    def __init__(self) -> None:
        self.active = False
        self.mode = "header"  # "header" | "args"
        self.header_buf = ""
        self.args_pending = ""
        self.index = -1
        self.emitted_any = False

    def start_call(self) -> list[dict[str, Any]]:
        deltas: list[dict[str, Any]] = []
        if self.active and self.mode == "args":
            deltas.extend(self._flush_args(final=True))
        self.active = True
        self.mode = "header"
        self.header_buf = ""
        self.args_pending = ""
        self.index += 1
        return deltas

    def _emit_header_and_tail(self, head: str, tail: str) -> list[dict[str, Any]]:
        call_id = new_call_id()
        if "[CALL_ID]" in head:
            name_part, id_part = head.split("[CALL_ID]", 1)
            name = name_part.strip()
            if id_part.strip():
                call_id = id_part.strip()
        else:
            name = head.strip()
        deltas: list[dict[str, Any]] = []
        if name:
            self.emitted_any = True
            deltas.append(
                {
                    "index": self.index,
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": ""},
                }
            )
            self.mode = "args"
            if tail:
                deltas.extend(self._push_args(tail))
        else:
            # Degenerate empty name; fall back to buffering until done
            self.header_buf = head + "[ARGS]" + tail
        return deltas

    def _push_args(self, text: str) -> list[dict[str, Any]]:
        if not text:
            return []
        self.args_pending += text
        # Strip complete EOS markers and hold back only a short possible prefix of "</s>".
        self.args_pending = self.args_pending.replace("</s>", "")
        hold = 0
        for k in (3, 2, 1):
            if self.args_pending.endswith("</s>"[:k]):
                hold = k
                break
        if hold:
            emit = self.args_pending[:-hold]
            self.args_pending = self.args_pending[-hold:]
        else:
            emit = self.args_pending
            self.args_pending = ""
        if not emit:
            return []
        return [{"index": self.index, "function": {"arguments": emit}}]

    def _flush_args(self, final: bool = False) -> list[dict[str, Any]]:
        if not self.args_pending:
            return []
        emit = self.args_pending.replace("</s>", "") if final else self.args_pending
        self.args_pending = ""
        if not emit:
            return []
        return [{"index": self.index, "function": {"arguments": emit}}]

    def feed(self, piece: str) -> list[dict[str, Any]]:
        if not self.active or not piece:
            return []
        if self.mode == "header":
            self.header_buf += piece
            if "[ARGS]" in self.header_buf:
                head, tail = self.header_buf.split("[ARGS]", 1)
                self.header_buf = ""
                return self._emit_header_and_tail(head, tail)
            return []
        return self._push_args(piece)

    def finish(self) -> tuple[list[dict[str, Any]], str]:
        """Returns (final_tool_call_deltas, leftover_content_if_unparsed)."""
        if not self.active:
            return [], ""
        if self.mode == "args":
            return self._flush_args(final=True), ""
        # Never saw [ARGS]: fall back to legacy JSON tool-call parsing
        if not self.emitted_any and self.header_buf:
            _, leftover, parsed = split_reasoning_and_tools("[TOOL_CALLS]" + self.header_buf)
            if parsed:
                self.emitted_any = True
                return [{"index": ti, **tc} for ti, tc in enumerate(parsed)], ""
            return [], leftover
        return [], ""


class EngineClient:
    def __init__(self, sock_path: str) -> None:
        self.sock_path = sock_path

    def health(self) -> dict[str, Any]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(5.0)
            s.connect(self.sock_path)
            s.sendall(b'{"health":true}\n')
            data = s.recv(8192).decode("utf-8")
            return json.loads(data.strip())

    def stream_tokens(self, payload: dict[str, Any], keepalive_s: float = 0.0) -> Iterator[dict[str, Any]]:
        ipc_timeout = float(os.environ.get("NC_IPC_TIMEOUT", "600"))
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            if keepalive_s <= 0.0 and ipc_timeout > 0.0:
                s.settimeout(ipc_timeout)
            s.connect(self.sock_path)
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            buf = b""
            while True:
                if keepalive_s > 0.0:
                    r, _, _ = select.select([s], [], [], keepalive_s)
                    if not r:
                        yield {"keepalive": True}
                        continue
                chunk = s.recv(16384)
                if not chunk:
                    break
                buf += chunk
                batch_events: list[dict[str, Any]] = []
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line:
                        batch_events.append(json.loads(line.decode("utf-8")))
                for bi, ev in enumerate(batch_events):
                    if bi == len(batch_events) - 1:
                        ev["_flush"] = True
                    yield ev


def _format_prometheus_metrics(h: dict[str, Any], model_name: str) -> str:
    max_slots = max(1, int(h.get("max_slots", 1)))
    max_seq = max(1, int(h.get("max_seq_len", 1048576)))
    active = int(h.get("active_sessions", 0))
    pending = int(h.get("pending_requests", 0))
    kv_used = int(h.get("kv_used_tokens", 0))
    kv_cap = max(1, int(h.get("kv_capacity_tokens", max_slots * max_seq)))
    kv_ratio = min(1.0, max(0.0, kv_used / float(kv_cap)))
    p_tok = int(h.get("prompt_tokens_total", 0))
    c_tok = int(h.get("cached_tokens_total", 0))
    g_tok = int(h.get("generation_tokens_total", 0))
    hits = int(h.get("prefix_cache_hits", 0))
    queries = int(h.get("prefix_cache_queries", 0))
    mtp_d = int(h.get("mtp_drafted_total", 0))
    mtp_a = int(h.get("mtp_accepted_total", 0))
    copy_a = int(h.get("copy_draft_accepted_total", 0))
    lbl = f'model_name="{model_name}"'
    lines = [
        "# HELP nemochonk_up Engine health status (1=up).",
        "# TYPE nemochonk_up gauge",
        "nemochonk_up 1",
        "# HELP vllm:num_requests_running Number of active concurrent requests.",
        "# TYPE vllm:num_requests_running gauge",
        f"vllm:num_requests_running{{{lbl}}} {active}",
        "# HELP vllm:num_requests_waiting Number of queued requests.",
        "# TYPE vllm:num_requests_waiting gauge",
        f"vllm:num_requests_waiting{{{lbl}}} {pending}",
        "# HELP vllm:gpu_cache_usage_perc Fraction of KV/SSM slot capacity in use.",
        "# TYPE vllm:gpu_cache_usage_perc gauge",
        f"vllm:gpu_cache_usage_perc{{{lbl}}} {kv_ratio:.6f}",
        "# HELP vllm:prompt_tokens_total Cumulative prompt tokens processed.",
        "# TYPE vllm:prompt_tokens_total counter",
        f"vllm:prompt_tokens_total{{{lbl}}} {p_tok}",
        "# HELP vllm:generation_tokens_total Cumulative generated tokens emitted.",
        "# TYPE vllm:generation_tokens_total counter",
        f"vllm:generation_tokens_total{{{lbl}}} {g_tok}",
        "# HELP vllm:prefix_cache_hits_total Prefix cache hit count.",
        "# TYPE vllm:prefix_cache_hits_total counter",
        f"vllm:prefix_cache_hits_total{{{lbl}}} {hits}",
        "# HELP vllm:prefix_cache_queries_total Prefix cache query count.",
        "# TYPE vllm:prefix_cache_queries_total counter",
        f"vllm:prefix_cache_queries_total{{{lbl}}} {queries}",
        "# HELP nemochonk_prompt_tokens_cached_total Cumulative prompt tokens served from hybrid prefix cache.",
        "# TYPE nemochonk_prompt_tokens_cached_total counter",
        f"nemochonk_prompt_tokens_cached_total{{{lbl}}} {c_tok}",
        "# HELP nemochonk_mtp_drafted_total Cumulative MTP speculative tokens drafted.",
        "# TYPE nemochonk_mtp_drafted_total counter",
        f"nemochonk_mtp_drafted_total{{{lbl}}} {mtp_d}",
        "# HELP nemochonk_mtp_accepted_total Cumulative MTP speculative tokens accepted.",
        "# TYPE nemochonk_mtp_accepted_total counter",
        f"nemochonk_mtp_accepted_total{{{lbl}}} {mtp_a}",
        "# HELP nemochonk_copy_draft_accepted_total Cumulative zero-cost copy-draft tokens accepted.",
        "# TYPE nemochonk_copy_draft_accepted_total counter",
        f"nemochonk_copy_draft_accepted_total{{{lbl}}} {copy_a}",
        "# HELP nemochonk_max_model_len Maximum context length per slot.",
        "# TYPE nemochonk_max_model_len gauge",
        f"nemochonk_max_model_len{{{lbl}}} {max_seq}",
        "# HELP nemochonk_max_slots Maximum concurrent slots.",
        "# TYPE nemochonk_max_slots gauge",
        f"nemochonk_max_slots{{{lbl}}} {max_slots}",
    ]
    return "\n".join(lines) + "\n"


class EngineError(RuntimeError):
    """The engine refused a request with an error event, such as an image it could not read (src/main.cpp)."""


def _generate(
    client: EngineClient,
    req: dict[str, Any],
    think_ids: tuple[int, int],
    budget: int = 0,
    gone: Any = None,
    in_think: bool = False,
) -> Iterator[dict[str, Any]]:
    """The engine's events for a chat request, with a thinking budget and an end for abandoned requests.

    The engine keeps the budget (src/engine.cu): once the reply has thought for `budget` tokens it makes `[/THINK]`
    the next token, so the model answers next. The reply stays one engine request, and no reasoning is prefilled
    twice. `gone`, when given, is asked on every keepalive and at most once a second while tokens flow (a busy
    engine sends no keepalives), and ends the request with a `gone` event once the client has left. Keepalives are
    passed on. The done event gains the reply's reasoning_tokens. `in_think` says the prompt ends inside an open
    think block (a continued reply). An engine error event raises EngineError.
    """
    think_open, think_close = think_ids
    req = dict(req, think_ids=[think_open, think_close], thinking_budget=max(0, int(budget)), in_think=int(in_think))
    reasoning = 0
    asked = time.monotonic()
    events = client.stream_tokens(req, keepalive_s=5.0)
    try:
        for ev in events:
            if gone is not None and (ev.get("keepalive") or time.monotonic() - asked >= 1.0):
                asked = time.monotonic()
                if gone():
                    yield {"gone": True}
                    return
            if ev.get("keepalive"):
                yield ev
                continue
            if "error" in ev:
                raise EngineError(str(ev["error"]))
            if ev.get("done"):
                ev["reasoning_tokens"] = reasoning
                yield ev
                return
            if "token" in ev:
                tok = int(ev["token"])
                if tok == think_open:
                    in_think = True
                elif tok == think_close:
                    in_think = False
                elif in_think:
                    reasoning += 1
            yield ev
    finally:
        events.close()


def _num(body: dict[str, Any], key: str, default: float) -> float:
    """A sampling field, with an explicit null read as unset (OpenAI clients send `"temperature": null`)."""
    v = body.get(key)
    return default if v is None else float(v)


def _seed(body: dict[str, Any]) -> int:
    """The request's seed in 32 bits (the engine casts it from a double to uint64, where a negative value is
    undefined), or a random one: a fixed default or the millisecond clock made unseeded requests repeat a sample."""
    v = body.get("seed")
    return (secrets.randbits(32) if v is None else int(v)) & 0xFFFFFFFF


def _sse_error(message: str) -> bytes:
    """An OpenAI-style error event and the stream's end, for a stream that cannot finish."""
    err = {"error": {"message": message, "type": "server_error"}}
    return f"data: {json.dumps(err)}\n\ndata: [DONE]\n\n".encode("utf-8")


def make_handler(
    client: EngineClient,
    tokenizer: TekkenTokenizer,
    model_name: str,
    shm_ring: ShmImageRingClient | None = None,
    max_output_tokens: int | None = None,
):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def _cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _client_gone(self) -> bool:
            """Whether the client closed its connection: readable with nothing to read."""
            try:
                readable, _, _ = select.select([self.connection], [], [], 0)
                return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                return True

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self._cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, code: int, text: str, content_type: str = "text/plain; version=0.0.4; charset=utf-8") -> None:
            body = text.encode("utf-8")
            self.send_response(code)
            self._cors_headers()
            self.send_header("Content-Type", content_type)
            if content_type == "text/event-stream":
                self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _check_auth(self) -> bool:
            # Keyless 0.0.0.0:8888 by default; set API_KEY or NC_API_KEY to opt in to Bearer auth.
            expected = os.environ.get("API_KEY") or os.environ.get("NC_API_KEY") or ""
            if not expected:
                return True
            hdr = self.headers.get("Authorization", "")
            if hdr.startswith("Bearer ") and hmac.compare_digest(hdr[7:], expected):
                return True
            self._send_json(401, {"error": "unauthorized"})
            return False

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                try:
                    self._send_json(200, client.health())
                except Exception as exc:
                    self._send_json(503, {"status": "unavailable", "error": str(exc)})
            elif path == "/metrics":
                try:
                    h = client.health()
                    self._send_text(200, _format_prometheus_metrics(h, model_name))
                except Exception as exc:
                    self._send_text(503, f"# nemochonk_up 0 ({exc})\nnemochonk_up 0\n")
            elif path == "/props":
                try:
                    h = client.health()
                except Exception:
                    h = {}
                max_seq = int(h.get("max_seq_len", 1048576))
                self._send_json(
                    200,
                    {
                        "default_generation_settings": {
                            "n_ctx": max_seq,
                            "model": model_name,
                        },
                        "total_slots": int(h.get("max_slots", 4)),
                        "model_path": model_name,
                        "modalities": {"vision": bool(h.get("vision", True)), "audio": False},
                    },
                )
            elif path == "/v1/models":
                if not self._check_auth():
                    return
                max_seq = 1048576
                try:
                    max_seq = int(client.health().get("max_seq_len", 1048576))
                except Exception:
                    pass
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "mistralai",
                                "max_model_len": max_seq,
                            }
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path.startswith("/v1/") and not self._check_auth():
                return
            if path not in ("/v1/chat/completions", "/v1/completions", "/v1/messages"):
                # before the body is read: a caller probing an endpoint (POST /internal/persist with no body) gets
                # 404, where the JSON check answered 400. The unread body would be the next request on this
                # keep-alive connection, so it closes
                self.close_connection = True
                self._send_json(404, {"error": "not found"})
                return
            max_body = int(os.environ.get("NC_MAX_BODY_BYTES", str(64 * 1024 * 1024)))
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if length < 0:
                self._send_json(400, {"error": "negative Content-Length"})
                return
            if length > max_body:
                self._send_json(413, {"error": f"request body too large (max {max_body} bytes)"})
                return
            try:
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid JSON: {exc}"})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"error": "JSON body must be an object"})
                return

            if path == "/v1/chat/completions":
                self._handle_chat(body)
            elif path == "/v1/messages":
                self._handle_anthropic_messages(body)
            else:
                self._handle_completion(body)

        def _resolve_default_output_limit(self, fallback: int) -> int:
            if max_output_tokens is not None:
                return max_output_tokens
            env_val = os.environ.get("NC_DEFAULT_MAX_TOKENS") or os.environ.get("NC_MAX_OUTPUT_TOKENS")
            if env_val:
                return _output_tokens(env_val)
            return fallback

        def _send_anthropic_error(self, code: int, err_type: str, message: str) -> None:
            self._send_json(code, {"type": "error", "error": {"type": err_type, "message": message}})

        def _handle_chat(self, body: dict[str, Any]) -> None:
            constraint_err = _validate_chat_constraints(body)
            forced = None
            if constraint_err is None:
                try:
                    forced = tokenizer.forced_tool(body.get("tool_choice"), body.get("tools"))
                except ValueError as exc:
                    constraint_err = ("tool_choice", str(exc))
            messages = body.get("messages")
            if constraint_err is None and (not isinstance(messages, list) or len(messages) == 0):
                self._send_json(
                    400,
                    {
                        "error": {
                            "message": "'messages' must be a non-empty list.",
                            "type": "invalid_request_error",
                            "param": "messages",
                            "code": "invalid_value",
                        }
                    },
                )
                return
            if not isinstance(messages, list):
                messages = []

            max_param = "max_tokens"
            raw_max = body.get("max_tokens")
            if raw_max is None and body.get("max_completion_tokens") is not None:
                max_param = "max_completion_tokens"
                raw_max = body.get("max_completion_tokens")
            explicit_max: int | None = None
            if constraint_err is None and raw_max is not None:
                try:
                    explicit_max = _output_tokens(raw_max)
                except ValueError as exc:
                    self._send_json(
                        400,
                        {
                            "error": {
                                "message": f"Invalid {max_param}: {exc}",
                                "type": "invalid_request_error",
                                "param": max_param,
                                "code": "invalid_value",
                            }
                        },
                    )
                    return

            stop_seqs = _normalize_stop_sequences(body.get("stop"))
            kwargs = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
            reasoning_obj = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
            effort = (
                body.get("reasoning_effort")
                or kwargs.get("reasoning_effort")
                or reasoning_obj.get("effort")
                or os.environ.get("NC_DEFAULT_REASONING_EFFORT")
                or "high"
            )
            # continue_final_message (or vLLM's add_generation_prompt: false) continues a final assistant message.
            # Its reasoning comes as `<think>` text; one left open means the reply starts inside the think block
            last = messages[-1] if messages and isinstance(messages[-1], dict) else {}
            continue_final = last.get("role") == "assistant" and not last.get("tool_calls") and (
                bool(body.get("continue_final_message")) or body.get("add_generation_prompt") is False)
            thinking, closed, _ = split_think_prefix(str(last.get("content") or "")) if continue_final else (None, True, "")
            open_think = thinking is not None and not closed

            suffix = []
            # Forced calls already start with a constrained tool header, and continue_final resumes mid-turn.
            # For ordinary chat, prime the assistant with an empty thinking block before decoding.
            if constraint_err is None and not forced and not continue_final:
                disable_think, disable_param = _thinking_disabled(body, effort)
                if disable_think:
                    try:
                        suffix = tokenizer.empty_thinking_block()
                        effort = "low"
                    except ValueError as exc:
                        constraint_err = (disable_param, str(exc))
            if constraint_err is not None:
                param, msg = constraint_err
                self._send_json(
                    400,
                    {
                        "error": {
                            "message": msg,
                            "type": "invalid_request_error",
                            "param": param,
                            "code": "unsupported_parameter",
                        }
                    },
                )
                return

            tools = body.get("tools")
            if forced and isinstance(body["tool_choice"], dict):
                # Show only the eligible definition on a named request. The GPU
                # still enforces the header, even when user text names a rival.
                selected = body["tool_choice"]["function"]["name"]
                tools = [tool for tool in tools if tool["function"]["name"] == selected]

            tmp_img_paths: list[str] = []
            sse_open = False
            shm_slots: list[int] = []
            shm_gens: list[int] = []
            try:
                prompt_ids, images = tokenizer.encode_chat(messages, reasoning_effort=effort, tools=tools,
                                                           continue_final=continue_final)
                if suffix:
                    prompt_ids = list(prompt_ids) + suffix
                img_descs: list[dict[str, Any]] = []
                if images:
                    shm_pub = shm_ring.publish_images(images) if shm_ring is not None else None
                    if shm_pub is not None:
                        img_descs, shm_slots, shm_gens = shm_pub
                    else:
                        for idx, (h, w, raw_f32) in enumerate(images):
                            fpath = f"/dev/shm/nc_img_{uuid.uuid4().hex}_{idx}.f32"
                            with open(fpath, "wb") as f:
                                f.write(raw_f32)
                            tmp_img_paths.append(fpath)
                            img_descs.append({"height": h, "width": w, "path": fpath})

                max_seq = int(client.health()["max_seq_len"])
                if len(prompt_ids) >= max_seq:
                    self._send_json(
                        400,
                        {
                            "error": {
                                "message": f"the prompt is {len(prompt_ids)} tokens and the context window {max_seq}",
                                "type": "invalid_request_error",
                                "param": "messages",
                                "code": "context_length_exceeded",
                            }
                        },
                    )
                    return
                if explicit_max is not None:
                    max_toks = explicit_max
                else:
                    # no cap asked: the rest of the window, or NC_DEFAULT_MAX_TOKENS / NC_MAX_OUTPUT_TOKENS /
                    # --max-output-tokens when set. A fixed 2,048 cut effort-high replies off inside their reasoning
                    max_toks = max_seq - len(prompt_ids)
                    cap = max_output_tokens
                    if cap is None:
                        env_cap = os.environ.get("NC_DEFAULT_MAX_TOKENS") or os.environ.get("NC_MAX_OUTPUT_TOKENS")
                        if env_cap:
                            cap = _output_tokens(env_cap)
                    if cap is not None:
                        max_toks = min(max_toks, cap)
                budget = int(body.get("thinking_budget") or os.environ.get("NC_THINKING_BUDGET") or 0)
                think_ids = (tokenizer.special_id("[THINK]"), tokenizer.special_id("[/THINK]"))
                req: dict[str, Any] = {
                    "prompt_ids": prompt_ids,
                    "temperature": _num(body, "temperature", 1.0),
                    "top_p": _num(body, "top_p", 1.0),
                    "min_p": _num(body, "min_p", 0.005),
                    "max_tokens": int(max_toks),
                    "seed": _seed(body),
                    "stop_ids": [tokenizer.eos_id],
                }
                # Only the HTTP-added suffix disappears when chat history is re-encoded.
                # Never trust a caller-supplied cache boundary or infer one from text.
                if suffix and not images and os.environ.get("NC_DIRECT_PREFIX_CACHE", "1") != "0":
                    req["cache_before_suffix"] = len(suffix)
                if forced:
                    req["tool_header_ids"] = forced.wire_ids()
                    req["stop_ids"].append(forced.start_id)
                # tool_choice "none": the tools stay in the prompt, since Tekken puts them right after the system
                # prompt and dropping them would re-prefill the whole history, and a call ends the reply. The engine
                # stops on the token inside the reasoning too, so such a reply keeps only its reasoning
                no_call = tokenizer.special_id("[TOOL_CALLS]") if body.get("tool_choice") == "none" else None
                one_call = body.get("parallel_tool_calls") is False
                if no_call is not None:
                    req["stop_ids"].append(no_call)
                if img_descs:
                    req["images"] = img_descs
                pred_text = _extract_prediction_text(body.get("prediction"))
                if pred_text:
                    req["prediction_ids"] = tokenizer.encode_text(pred_text)

                req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
                created = int(time.time())

                # Buffer forced calls until validated, including for SSE clients.
                # Once headers have been sent we can't return a clean HTTP error.
                if body.get("stream", False) and not forced:
                    self.send_response(200)
                    self._cors_headers()
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    sse_open = True

                    in_think = open_think
                    dropping = False
                    tc_streamer = _ToolCallStreamer()
                    utf8_pending: list[int] = []
                    sse_buf = bytearray()
                    pending_stop_buf = ""
                    max_stop_len = max((len(s) for s in stop_seqs), default=0)
                    stopped_by_seq = False
                    stream_gen_toks = 0
                    stream_reasoning_toks = 0

                    def _write_sse(payload_bytes: bytes | bytearray) -> bool:
                        try:
                            self.wfile.write(payload_bytes)
                            self.wfile.flush()
                            return True
                        except OSError:
                            return False

                    def _append_delta(delta: dict[str, Any]) -> None:
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        sse_buf.extend(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))

                    def _emit_tc_deltas(deltas: list[dict[str, Any]]) -> None:
                        if deltas:
                            _append_delta({"tool_calls": deltas})

                    def _write_end_chunk(reason: str, p_toks: int, c_toks: int, g_toks: int, r_toks: int) -> bool:
                        end_chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": reason}],
                            "usage": {
                                "prompt_tokens": p_toks,
                                "completion_tokens": g_toks,
                                "total_tokens": p_toks + g_toks,
                                "prompt_tokens_details": {"cached_tokens": c_toks},
                                "completion_tokens_details": {"reasoning_tokens": r_toks},
                            },
                        }
                        return _write_sse(f"data: {json.dumps(end_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))

                    stream_closed = False
                    finished = False
                    saw_eos = False
                    for ev in _generate(client, req, think_ids, budget, in_think=open_think):
                        if ev.get("keepalive"):
                            if sse_buf:
                                if not _write_sse(sse_buf):
                                    stream_closed = True
                                    break
                                sse_buf.clear()
                            if not _write_sse(b": keepalive\n\n"):
                                stream_closed = True
                                break
                            continue
                        if "token" in ev:
                            tok = int(ev["token"])
                            if tok == tokenizer.eos_id or tok == no_call:
                                saw_eos = True
                                continue
                            stream_gen_toks += 1
                            if utf8_pending:
                                utf8_pending.append(tok)
                                piece = tokenizer.decode_ids(utf8_pending, skip_special=False)
                                if "\ufffd" in piece and len(utf8_pending) < 4:
                                    continue
                                n_emitted = len(utf8_pending)
                                utf8_pending.clear()
                            else:
                                piece = tokenizer.decode_ids([tok], skip_special=False)
                                if "\ufffd" in piece:
                                    utf8_pending.append(tok)
                                    continue
                                n_emitted = 1
                            if piece == "[THINK]":
                                in_think = True
                                continue
                            if piece == "[/THINK]":
                                in_think = False
                                continue
                            if dropping:
                                continue
                            if piece == "[TOOL_CALLS]" and not in_think and one_call and tc_streamer.index >= 0:
                                # parallel_tool_calls false: the reply keeps its first call. The model still
                                # finishes the rest, which is dropped, so the engine ends the request as usual
                                dropping = True
                                continue
                            if piece == "[TOOL_CALLS]" and not in_think:
                                if pending_stop_buf:
                                    truncated, matched = _find_stop_sequence(pending_stop_buf, stop_seqs)
                                    pending_stop_buf = ""
                                    if truncated:
                                        _append_delta({"content": truncated})
                                    if matched is not None:
                                        stopped_by_seq = True
                                        if sse_buf and not _write_sse(sse_buf):
                                            stream_closed = True
                                        sse_buf.clear()
                                        break
                                # Flush any preceding content text immediately so it never stalls behind tool args.
                                if sse_buf:
                                    if not _write_sse(sse_buf):
                                        stream_closed = True
                                        break
                                    sse_buf.clear()
                                _emit_tc_deltas(tc_streamer.start_call())
                                if sse_buf:
                                    if not _write_sse(sse_buf):
                                        stream_closed = True
                                        break
                                    sse_buf.clear()
                                continue
                            if tc_streamer.active:
                                _emit_tc_deltas(tc_streamer.feed(piece))
                                if ev.get("_flush") and sse_buf:
                                    if not _write_sse(sse_buf):
                                        stream_closed = True
                                        break
                                    sse_buf.clear()
                                continue
                            if in_think:
                                stream_reasoning_toks += n_emitted
                                _append_delta({"reasoning": piece})
                            elif stop_seqs:
                                pending_stop_buf += piece
                                truncated, matched = _find_stop_sequence(pending_stop_buf, stop_seqs)
                                if matched is not None:
                                    if truncated:
                                        _append_delta({"content": truncated})
                                    pending_stop_buf = ""
                                    stopped_by_seq = True
                                    if sse_buf:
                                        if not _write_sse(sse_buf):
                                            stream_closed = True
                                        sse_buf.clear()
                                    break
                                safe_len = len(pending_stop_buf) - (max_stop_len - 1)
                                if safe_len > 0:
                                    emit_text = pending_stop_buf[:safe_len]
                                    pending_stop_buf = pending_stop_buf[safe_len:]
                                    _append_delta({"content": emit_text})
                            else:
                                _append_delta({"content": piece})
                            if ev.get("_flush") and sse_buf:
                                if not _write_sse(sse_buf):
                                    stream_closed = True
                                    break
                                sse_buf.clear()
                        elif ev.get("done"):
                            finished = True
                            if utf8_pending:
                                n_left = len(utf8_pending)
                                leftover = tokenizer.decode_ids(utf8_pending, skip_special=False)
                                utf8_pending.clear()
                                if leftover:
                                    if tc_streamer.active:
                                        _emit_tc_deltas(tc_streamer.feed(leftover))
                                    elif in_think:
                                        stream_reasoning_toks += n_left
                                        _append_delta({"reasoning": leftover})
                                    elif stop_seqs:
                                        pending_stop_buf += leftover
                                    else:
                                        _append_delta({"content": leftover})
                            finish_reason = "stop" if saw_eos else "length"
                            if tc_streamer.active:
                                final_tc_deltas, leftover_content = tc_streamer.finish()
                                _emit_tc_deltas(final_tc_deltas)
                                if tc_streamer.emitted_any:
                                    # a call cut off by max_tokens or the window has partial arguments: say length
                                    finish_reason = "tool_calls" if saw_eos else "length"
                                elif leftover_content:
                                    _append_delta({"content": leftover_content})
                            if pending_stop_buf:
                                truncated, matched = _find_stop_sequence(pending_stop_buf, stop_seqs)
                                pending_stop_buf = ""
                                if truncated:
                                    _append_delta({"content": truncated})
                                if matched is not None:
                                    finish_reason = "stop"
                            if sse_buf:
                                if not _write_sse(sse_buf):
                                    stream_closed = True
                                    break
                                sse_buf.clear()

                            if not _write_end_chunk(
                                finish_reason,
                                ev.get("prompt_tokens", len(prompt_ids)),
                                ev.get("cached_tokens", 0),
                                ev.get("generated_tokens", 0),
                                ev.get("reasoning_tokens", 0),
                            ):
                                stream_closed = True
                    if stopped_by_seq and not stream_closed:
                        finished = True
                        _write_end_chunk("stop", len(prompt_ids), 0, stream_gen_toks, stream_reasoning_toks)
                    if not stream_closed and not finished:
                        sse_buf += _sse_error("the engine closed the request before it finished")
                        _write_sse(sse_buf)
                    return

                gen_ids: list[int] = []
                stats: dict[str, Any] = {}
                saw_eos = False
                for ev in _generate(client, req, think_ids, budget, gone=self._client_gone, in_think=open_think):
                    if "token" in ev:
                        tok = int(ev["token"])
                        if tok == no_call:
                            saw_eos = True
                            continue
                        if tok == tokenizer.eos_id:
                            saw_eos = True
                        if forced or tok != tokenizer.eos_id:
                            gen_ids.append(tok)
                    elif ev.get("done"):
                        stats = ev
                    elif ev.get("gone"):
                        return  # the client left; closing the engine's socket ended its request
                if not stats and not forced:  # a forced call without the engine's confirmation is answered 502 below
                    self._send_json(500, {"error": {"message": "the engine closed the request before it finished",
                                                    "type": "server_error"}})
                    return

                if forced:
                    try:
                        if stats.get("tool_header") is not True:
                            raise ValueError("Missing engine confirmation")
                        tool_calls = [forced.parse(tokenizer, gen_ids)]
                    except (ValueError, RecursionError):
                        self._send_json(502, {"error": {
                            "type": "server_error", "code": "invalid_tool_call",
                            "message": "The model did not complete a valid call to the requested function.",
                        }})
                        return
                    reasoning, content = None, None
                else:
                    reasoning, content, tool_calls = tokenizer.split_reply(
                        [think_ids[0], *gen_ids] if open_think else gen_ids)
                    if stop_seqs and content:
                        content, matched_stop = _find_stop_sequence(content, stop_seqs)
                        if matched_stop is not None:
                            saw_eos = True
                    if one_call:
                        tool_calls = tool_calls[:1]
                msg: dict[str, Any] = {"role": "assistant", "content": content or (None if tool_calls else "")}
                if reasoning is not None:
                    msg["reasoning"] = reasoning
                if tool_calls:
                    msg["tool_calls"] = tool_calls

                p_toks = stats.get("prompt_tokens", len(prompt_ids))
                c_toks = stats.get("cached_tokens", 0)
                g_toks = stats.get("generated_tokens", len(gen_ids))
                usage = {
                    "prompt_tokens": p_toks,
                    "completion_tokens": g_toks,
                    "total_tokens": p_toks + g_toks,
                    "prompt_tokens_details": {"cached_tokens": c_toks},
                    "completion_tokens_details": {"reasoning_tokens": stats.get("reasoning_tokens", 0)},
                }
                if forced and body.get("stream", False):
                    base = {"id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name}
                    delta = {"role": "assistant", "tool_calls": [{"index": 0, **tool_calls[0]}]}
                    first = {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                    last = {
                        **base, "usage": usage,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                    }
                    events = f"data: {json.dumps(first)}\n\ndata: {json.dumps(last)}\n\ndata: [DONE]\n\n"
                    self._send_text(200, events, "text/event-stream")
                    return
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": msg,
                                "finish_reason": ("tool_calls" if tool_calls else "stop") if saw_eos else "length",
                            }
                        ],
                        "usage": usage,
                        "nemochonk_metrics": {
                            "prefill_tok_s": stats.get("prefill_tok_s", 0.0),
                            "decode_tok_s": stats.get("decode_tok_s", 0.0),
                            "mtp_accept_pct": stats.get("mtp_accept_pct", 0.0),
                            "mtp_cycles": stats.get("mtp_cycles", 0),
                            "mtp_drafted": stats.get("mtp_drafted", 0),
                            "mtp_accepted": stats.get("mtp_accepted", 0),
                            "cached_tokens": c_toks,
                            "copy_draft_accepted": stats.get("copy_draft_accepted", 0),
                            "prefill_ms": stats.get("prefill_ms", 0.0),
                            "decode_ms": stats.get("decode_ms", 0.0),
                        },
                    },
                )
            except EngineError as exc:
                if not sse_open:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                else:
                    try:
                        self.wfile.write(_sse_error(str(exc)))
                        self.wfile.flush()
                    except OSError:
                        pass
            except Exception as exc:
                import traceback
                traceback.print_exc()
                if not sse_open:
                    self._send_json(500, {"error": str(exc)})
                else:  # the 200 and its headers are out: end the event stream instead of starting a second response
                    try:
                        self.wfile.write(_sse_error(str(exc)))
                        self.wfile.flush()
                    except OSError:
                        pass
            finally:
                if shm_slots and shm_ring is not None:
                    shm_ring.abort(shm_slots, shm_gens)
                for p in tmp_img_paths:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

        def _handle_anthropic_messages(self, body: dict[str, Any]) -> None:
            try:
                oai, stop_seqs, think_budget, disabled = _anthropic_to_openai_chat(body)
            except ValueError as exc:
                self._send_anthropic_error(400, "invalid_request_error", str(exc))
                return

            forced = None
            try:
                forced = tokenizer.forced_tool(oai.get("tool_choice"), oai.get("tools"))
            except ValueError as exc:
                self._send_anthropic_error(400, "invalid_request_error", str(exc))
                return

            explicit_max: int | None = None
            if oai.get("max_tokens") is not None:
                try:
                    explicit_max = _output_tokens(oai["max_tokens"])
                except ValueError as exc:
                    self._send_anthropic_error(400, "invalid_request_error", f"Invalid max_tokens: {exc}")
                    return

            messages = oai["messages"]
            tools = oai.get("tools")
            if forced and isinstance(oai.get("tool_choice"), dict):
                selected = oai["tool_choice"]["function"]["name"]
                tools = [t for t in (tools or []) if t["function"]["name"] == selected]

            effort = os.environ.get("NC_DEFAULT_REASONING_EFFORT") or "high"
            suffix: list[int] = []
            if not forced and disabled:
                try:
                    suffix = tokenizer.empty_thinking_block()
                    effort = "low"
                except ValueError as exc:
                    self._send_anthropic_error(400, "invalid_request_error", str(exc))
                    return

            tmp_img_paths: list[str] = []
            sse_open = False
            shm_slots: list[int] = []
            shm_gens: list[int] = []
            try:
                prompt_ids, images = tokenizer.encode_chat(messages, reasoning_effort=effort, tools=tools)
                if suffix:
                    prompt_ids = list(prompt_ids) + suffix
                img_descs: list[dict[str, Any]] = []
                if images:
                    shm_pub = shm_ring.publish_images(images) if shm_ring is not None else None
                    if shm_pub is not None:
                        img_descs, shm_slots, shm_gens = shm_pub
                    else:
                        for idx, (h, w, raw_f32) in enumerate(images):
                            fpath = f"/dev/shm/nc_img_{uuid.uuid4().hex}_{idx}.f32"
                            with open(fpath, "wb") as f:
                                f.write(raw_f32)
                            tmp_img_paths.append(fpath)
                            img_descs.append({"height": h, "width": w, "path": fpath})

                max_seq = int(client.health()["max_seq_len"])
                if len(prompt_ids) >= max_seq:
                    self._send_anthropic_error(
                        400,
                        "invalid_request_error",
                        f"Prompt length ({len(prompt_ids)} tokens) exceeds context window ({max_seq}).",
                    )
                    return

                if explicit_max is not None:
                    max_toks = explicit_max
                else:
                    max_toks = max_seq - len(prompt_ids)
                    cap = max_output_tokens
                    if cap is None:
                        env_cap = os.environ.get("NC_DEFAULT_MAX_TOKENS") or os.environ.get("NC_MAX_OUTPUT_TOKENS")
                        if env_cap:
                            cap = _output_tokens(env_cap)
                    if cap is not None:
                        max_toks = min(max_toks, cap)

                budget = think_budget or int(os.environ.get("NC_THINKING_BUDGET") or 0)
                think_ids = (tokenizer.special_id("[THINK]"), tokenizer.special_id("[/THINK]"))
                req: dict[str, Any] = {
                    "prompt_ids": prompt_ids,
                    "temperature": _num(oai, "temperature", 1.0),
                    "top_p": _num(oai, "top_p", 1.0),
                    "min_p": 0.005,
                    "max_tokens": int(max_toks),
                    "seed": _seed(body),
                    "stop_ids": [tokenizer.eos_id],
                }
                if suffix and not images and os.environ.get("NC_DIRECT_PREFIX_CACHE", "1") != "0":
                    req["cache_before_suffix"] = len(suffix)
                if forced:
                    req["tool_header_ids"] = forced.wire_ids()
                    req["stop_ids"].append(forced.start_id)
                no_call = tokenizer.special_id("[TOOL_CALLS]") if oai.get("tool_choice") == "none" else None
                one_call = oai.get("parallel_tool_calls") is False
                if no_call is not None:
                    req["stop_ids"].append(no_call)
                if img_descs:
                    req["images"] = img_descs

                msg_id = f"msg_{uuid.uuid4().hex[:24]}"
                resp_model = body.get("model") or model_name

                if body.get("stream", False) and not forced:
                    self.send_response(200)
                    self._cors_headers()
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    sse_open = True

                    def _send_ev(name: str, data: dict[str, Any]) -> bool:
                        try:
                            payload = f"event: {name}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
                            self.wfile.write(payload)
                            self.wfile.flush()
                            return True
                        except OSError:
                            return False

                    if not _send_ev(
                        "message_start",
                        {
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "content": [],
                                "model": resp_model,
                                "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                            },
                        },
                    ):
                        return

                    block_idx = -1
                    block_kind: str | None = None
                    in_think = False
                    dropping = False
                    tc_streamer = _ToolCallStreamer()
                    seen_tool_ids: set[int] = set()
                    utf8_pending: list[int] = []
                    pending_stop_buf = ""
                    max_stop_len = max((len(s) for s in stop_seqs), default=0)
                    stopped_by_seq: str | None = None
                    saw_eos = False
                    finished = False
                    out_toks = 0
                    emitted_any_tool = False

                    def _close_block() -> bool:
                        nonlocal block_kind
                        if block_kind is None:
                            return True
                        ok = _send_ev("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                        block_kind = None
                        return ok

                    def _open_block(kind: str, extra: dict[str, Any] | None = None) -> bool:
                        nonlocal block_idx, block_kind
                        if block_kind == kind and kind != "tool_use":
                            return True
                        if not _close_block():
                            return False
                        block_idx += 1
                        block_kind = kind
                        cb: dict[str, Any] = {"type": kind}
                        if kind == "text":
                            cb["text"] = ""
                        elif kind == "thinking":
                            cb["thinking"] = ""
                        if extra:
                            cb.update(extra)
                        return _send_ev(
                            "content_block_start",
                            {"type": "content_block_start", "index": block_idx, "content_block": cb},
                        )

                    def _emit_text(text: str) -> bool:
                        if not text:
                            return True
                        if not _open_block("text"):
                            return False
                        return _send_ev(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_idx,
                                "delta": {"type": "text_delta", "text": text},
                            },
                        )

                    def _emit_thinking(text: str) -> bool:
                        if not text:
                            return True
                        if not _open_block("thinking"):
                            return False
                        return _send_ev(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_idx,
                                "delta": {"type": "thinking_delta", "thinking": text},
                            },
                        )

                    def _emit_tc_deltas(deltas: list[dict[str, Any]]) -> bool:
                        nonlocal emitted_any_tool
                        for d in deltas:
                            d_idx = d.get("index", 0)
                            if d_idx not in seen_tool_ids:
                                seen_tool_ids.add(d_idx)
                                emitted_any_tool = True
                                fn = d.get("function") or {}
                                if not _open_block(
                                    "tool_use",
                                    {"id": d.get("id") or f"toolu_{uuid.uuid4().hex[:24]}", "name": fn.get("name", ""), "input": {}},
                                ):
                                    return False
                            args_part = (d.get("function") or {}).get("arguments", "")
                            if args_part:
                                if not _send_ev(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": block_idx,
                                        "delta": {"type": "input_json_delta", "partial_json": args_part},
                                    },
                                ):
                                    return False
                        return True

                    stream_closed = False
                    for ev in _generate(client, req, think_ids, budget):
                        if ev.get("keepalive"):
                            if not _send_ev("ping", {"type": "ping"}):
                                stream_closed = True
                                break
                            continue
                        if "token" in ev:
                            tok = int(ev["token"])
                            if tok == tokenizer.eos_id or tok == no_call:
                                saw_eos = True
                                continue
                            out_toks += 1
                            if utf8_pending:
                                utf8_pending.append(tok)
                                piece = tokenizer.decode_ids(utf8_pending, skip_special=False)
                                if "\ufffd" in piece and len(utf8_pending) < 4:
                                    continue
                                utf8_pending.clear()
                            else:
                                piece = tokenizer.decode_ids([tok], skip_special=False)
                                if "\ufffd" in piece:
                                    utf8_pending.append(tok)
                                    continue
                            if piece == "[THINK]":
                                in_think = True
                                continue
                            if piece == "[/THINK]":
                                in_think = False
                                if block_kind == "thinking" and not _close_block():
                                    stream_closed = True
                                    break
                                continue
                            if dropping:
                                continue
                            if piece == "[TOOL_CALLS]" and not in_think and one_call and tc_streamer.index >= 0:
                                dropping = True
                                continue
                            if piece == "[TOOL_CALLS]" and not in_think:
                                if pending_stop_buf:
                                    trunc, matched = _find_stop_sequence(pending_stop_buf, stop_seqs)
                                    pending_stop_buf = ""
                                    if trunc and not _emit_text(trunc):
                                        stream_closed = True
                                        break
                                    if matched is not None:
                                        stopped_by_seq = matched
                                        break
                                if not _emit_tc_deltas(tc_streamer.start_call()):
                                    stream_closed = True
                                    break
                                continue
                            if tc_streamer.active:
                                if not _emit_tc_deltas(tc_streamer.feed(piece)):
                                    stream_closed = True
                                    break
                                continue
                            if in_think:
                                if not _emit_thinking(piece):
                                    stream_closed = True
                                    break
                            elif stop_seqs:
                                pending_stop_buf += piece
                                trunc, matched = _find_stop_sequence(pending_stop_buf, stop_seqs)
                                if matched is not None:
                                    if trunc and not _emit_text(trunc):
                                        stream_closed = True
                                        break
                                    pending_stop_buf = ""
                                    stopped_by_seq = matched
                                    break
                                safe_len = len(pending_stop_buf) - (max_stop_len - 1)
                                if safe_len > 0:
                                    emit_t = pending_stop_buf[:safe_len]
                                    pending_stop_buf = pending_stop_buf[safe_len:]
                                    if not _emit_text(emit_t):
                                        stream_closed = True
                                        break
                            else:
                                if not _emit_text(piece):
                                    stream_closed = True
                                    break
                        elif ev.get("done"):
                            finished = True
                            if utf8_pending:
                                leftover = tokenizer.decode_ids(utf8_pending, skip_special=False)
                                utf8_pending.clear()
                                if leftover:
                                    if tc_streamer.active:
                                        _emit_tc_deltas(tc_streamer.feed(leftover))
                                    elif in_think:
                                        _emit_thinking(leftover)
                                    elif stop_seqs:
                                        pending_stop_buf += leftover
                                    else:
                                        _emit_text(leftover)
                            if tc_streamer.active:
                                final_tc_deltas, leftover_content = tc_streamer.finish()
                                _emit_tc_deltas(final_tc_deltas)
                                if not tc_streamer.emitted_any and leftover_content:
                                    _emit_text(leftover_content)
                            if pending_stop_buf:
                                trunc, matched = _find_stop_sequence(pending_stop_buf, stop_seqs)
                                pending_stop_buf = ""
                                if trunc:
                                    _emit_text(trunc)
                                if matched is not None:
                                    stopped_by_seq = matched
                            _close_block()
                            if stopped_by_seq is not None:
                                stop_reason = "stop_sequence"
                            elif not saw_eos:
                                stop_reason = "max_tokens"
                            elif emitted_any_tool or tc_streamer.emitted_any:
                                stop_reason = "tool_use"
                            else:
                                stop_reason = "end_turn"
                            p_toks = ev.get("prompt_tokens", len(prompt_ids))
                            c_toks = ev.get("cached_tokens", 0)
                            g_toks = ev.get("generated_tokens", out_toks)
                            _send_ev(
                                "message_delta",
                                {
                                    "type": "message_delta",
                                    "delta": {"stop_reason": stop_reason, "stop_sequence": stopped_by_seq},
                                    "usage": {
                                        "input_tokens": p_toks,
                                        "output_tokens": g_toks,
                                        "cache_read_input_tokens": c_toks,
                                    },
                                },
                            )
                            _send_ev("message_stop", {"type": "message_stop"})
                    if stopped_by_seq is not None and not finished and not stream_closed:
                        finished = True
                        _close_block()
                        _send_ev(
                            "message_delta",
                            {
                                "type": "message_delta",
                                "delta": {"stop_reason": "stop_sequence", "stop_sequence": stopped_by_seq},
                                "usage": {"input_tokens": len(prompt_ids), "output_tokens": out_toks},
                            },
                        )
                        _send_ev("message_stop", {"type": "message_stop"})
                    if not stream_closed and not finished:
                        _send_ev("error", {"type": "error", "error": {"type": "api_error", "message": "the engine closed the request before it finished"}})
                    return

                gen_ids: list[int] = []
                stats: dict[str, Any] = {}
                saw_eos = False
                for ev in _generate(client, req, think_ids, budget, gone=self._client_gone):
                    if "token" in ev:
                        tok = int(ev["token"])
                        if tok == no_call:
                            saw_eos = True
                            continue
                        if tok == tokenizer.eos_id:
                            saw_eos = True
                        if forced or tok != tokenizer.eos_id:
                            gen_ids.append(tok)
                    elif ev.get("done"):
                        stats = ev
                    elif ev.get("gone"):
                        return
                if not stats and not forced:
                    self._send_anthropic_error(500, "api_error", "the engine closed the request before it finished")
                    return

                stop_seq_hit: str | None = None
                if forced:
                    try:
                        if stats.get("tool_header") is not True:
                            raise ValueError("Missing engine confirmation")
                        tool_calls = [forced.parse(tokenizer, gen_ids)]
                    except (ValueError, RecursionError):
                        self._send_anthropic_error(502, "api_error", "The model did not complete a valid call to the requested function.")
                        return
                    reasoning, content = None, ""
                else:
                    reasoning, content, tool_calls = tokenizer.split_reply(gen_ids)
                    if stop_seqs and content:
                        content, stop_seq_hit = _find_stop_sequence(content, stop_seqs)
                        if stop_seq_hit is not None:
                            saw_eos = True
                    if one_call:
                        tool_calls = tool_calls[:1]

                blocks: list[dict[str, Any]] = []
                if reasoning is not None and reasoning:
                    blocks.append({"type": "thinking", "thinking": reasoning})
                if content:
                    blocks.append({"type": "text", "text": content})
                for tc in tool_calls:
                    args_str = tc["function"]["arguments"]
                    try:
                        parsed_inp = json.loads(args_str) if isinstance(args_str, str) else args_str
                        if not isinstance(parsed_inp, dict):
                            parsed_inp = {}
                    except ValueError:
                        parsed_inp = {}
                    blocks.append({
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "input": parsed_inp,
                    })

                if stop_seq_hit is not None:
                    stop_reason = "stop_sequence"
                elif forced:
                    stop_reason = "tool_use"
                elif not saw_eos:
                    stop_reason = "max_tokens"
                elif tool_calls:
                    stop_reason = "tool_use"
                else:
                    stop_reason = "end_turn"

                p_toks = stats.get("prompt_tokens", len(prompt_ids))
                c_toks = stats.get("cached_tokens", 0)
                g_toks = stats.get("generated_tokens", len(gen_ids))
                usage = {
                    "input_tokens": p_toks,
                    "output_tokens": g_toks,
                    "cache_read_input_tokens": c_toks,
                }

                if forced and body.get("stream", False):
                    def _ev_str(name: str, data: dict[str, Any]) -> str:
                        return f"event: {name}\ndata: {json.dumps(data)}\n\n"
                    tu = blocks[0]
                    out_s = "".join([
                        _ev_str("message_start", {"type": "message_start", "message": {
                            "id": msg_id, "type": "message", "role": "assistant", "content": [],
                            "model": resp_model, "stop_reason": None, "stop_sequence": None,
                            "usage": {"input_tokens": p_toks, "output_tokens": 0},
                        }}),
                        _ev_str("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {
                            "type": "tool_use", "id": tu["id"], "name": tu["name"], "input": {},
                        }}),
                        _ev_str("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {
                            "type": "input_json_delta", "partial_json": json.dumps(tu["input"]),
                        }}),
                        _ev_str("content_block_stop", {"type": "content_block_stop", "index": 0}),
                        _ev_str("message_delta", {"type": "message_delta", "delta": {
                            "stop_reason": "tool_use", "stop_sequence": None,
                        }, "usage": usage}),
                        _ev_str("message_stop", {"type": "message_stop"}),
                    ])
                    self._send_text(200, out_s, "text/event-stream")
                    return

                self._send_json(
                    200,
                    {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "content": blocks,
                        "model": resp_model,
                        "stop_reason": stop_reason,
                        "stop_sequence": stop_seq_hit,
                        "usage": usage,
                    },
                )
            except EngineError as exc:
                if not sse_open:
                    self._send_anthropic_error(500, "api_error", str(exc))
                else:
                    try:
                        self.wfile.write(f"event: error\ndata: {json.dumps({'type': 'error', 'error': {'type': 'api_error', 'message': str(exc)}})}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except OSError:
                        pass
            except Exception as exc:
                import traceback
                traceback.print_exc()
                if not sse_open:
                    self._send_anthropic_error(500, "api_error", str(exc))
                else:
                    try:
                        self.wfile.write(f"event: error\ndata: {json.dumps({'type': 'error', 'error': {'type': 'api_error', 'message': str(exc)}})}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except OSError:
                        pass
            finally:
                if shm_slots and shm_ring is not None:
                    shm_ring.abort(shm_slots, shm_gens)
                for p in tmp_img_paths:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

        def _handle_completion(self, body: dict[str, Any]) -> None:
            try:
                prompt = body.get("prompt", "")
                if not isinstance(prompt, str):
                    self._send_json(400, {"error": "prompt must be a string"})
                    return
                raw_max = body.get("max_tokens")
                if raw_max is not None:
                    try:
                        max_toks = _output_tokens(raw_max)
                    except ValueError as exc:
                        self._send_json(
                            400,
                            {
                                "error": {
                                    "message": f"Invalid max_tokens: {exc}",
                                    "type": "invalid_request_error",
                                    "param": "max_tokens",
                                    "code": "invalid_value",
                                }
                            },
                        )
                        return
                else:
                    max_toks = self._resolve_default_output_limit(256)
                prompt_ids = [tokenizer.bos_id] + tokenizer.encode_text(prompt)
                try:
                    max_seq = int(client.health()["max_seq_len"])
                except Exception:
                    max_seq = None
                if max_seq is not None and len(prompt_ids) >= max_seq:
                    self._send_json(
                        400,
                        {
                            "error": {
                                "message": f"Prompt length ({len(prompt_ids)} tokens) exceeds context window ({max_seq}).",
                                "type": "invalid_request_error",
                                "param": "prompt",
                                "code": "context_length_exceeded",
                            }
                        },
                    )
                    return
                req = {
                    "prompt_ids": prompt_ids,
                    "temperature": _num(body, "temperature", 1.0),
                    "top_p": _num(body, "top_p", 1.0),
                    "min_p": _num(body, "min_p", 0.005),
                    "max_tokens": max_toks,
                    "seed": _seed(body),
                    "stop_ids": [tokenizer.eos_id],
                }
                gen_ids: list[int] = []
                stats: dict[str, Any] = {}
                last_token: int | None = None
                for ev in client.stream_tokens(req):
                    if "token" in ev:
                        last_token = int(ev["token"])
                        if last_token != tokenizer.eos_id:
                            gen_ids.append(last_token)
                    elif ev.get("done"):
                        stats = ev
                text = tokenizer.decode_ids(gen_ids, skip_special=True)
                p_toks = stats.get("prompt_tokens", len(prompt_ids))
                g_toks = stats.get("generated_tokens", len(gen_ids))
                reason = (
                    "length"
                    if g_toks >= max_toks and last_token != 2 and last_token not in req["stop_ids"]
                    else "stop"
                )
                self._send_json(
                    200,
                    {
                        "id": f"cmpl-{uuid.uuid4().hex[:16]}",
                        "object": "text_completion",
                        "created": int(time.time()),
                        "model": model_name,
                        "choices": [{"index": 0, "text": text, "finish_reason": reason}],
                        "usage": {
                            "prompt_tokens": p_toks,
                            "completion_tokens": g_toks,
                            "total_tokens": p_toks + g_toks,
                        },
                    },
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def _run_multiprocess_master(args: argparse.Namespace) -> None:
    workers = max(1, int(args.workers))
    base_cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--socket", args.socket,
        "--model-dir", args.model_dir,
        "--model-name", args.model_name,
        "--host", args.host,
        "--port", str(args.port),
        "--workers", "1",
        "--reuse-port",
    ]
    if args.max_output_tokens is not None:
        base_cmd.extend(["--max-output-tokens", str(args.max_output_tokens)])
    procs: list[subprocess.Popen] = []
    stopping = False

    def _handle_stop(signum, _frame) -> None:
        nonlocal stopping
        stopping = True
        for p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except OSError:
                    pass

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    print(
        f"[http-master] Launching {workers} independent SO_REUSEPORT HTTP/tokenizer workers "
        f"on http://{args.host}:{args.port} (OMP/OPENBLAS/RAYON_NUM_THREADS=1)",
        flush=True,
    )
    for wid in range(workers):
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["RAYON_NUM_THREADS"] = "1"
        env["NC_HTTP_WORKER_ID"] = str(wid)
        procs.append(subprocess.Popen(base_cmd, env=env))

    try:
        while not stopping:
            for i, p in enumerate(procs):
                rc = p.poll()
                if rc is not None and not stopping:
                    print(f"[http-master] Worker {i} (pid={p.pid}) exited rc={rc}; respawning...", flush=True)
                    env = os.environ.copy()
                    env["OMP_NUM_THREADS"] = "1"
                    env["OPENBLAS_NUM_THREADS"] = "1"
                    env["RAYON_NUM_THREADS"] = "1"
                    env["NC_HTTP_WORKER_ID"] = str(i)
                    procs[i] = subprocess.Popen(base_cmd, env=env)
            time.sleep(0.2)
    finally:
        for p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except OSError:
                    pass
        deadline = time.time() + 5.0
        for p in procs:
            rem = max(0.0, deadline - time.time())
            try:
                p.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                p.kill()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True, help="Unix socket path of nemochonk_engine")
    ap.add_argument("--model-dir", required=True, help="Model directory containing tekken.json")
    ap.add_argument(
        "--model-name",
        "--served-model-name",
        dest="model_name",
        default=os.environ.get("MODEL_NAME", "NemoChonk-Nano"),
        help="Exposed OpenAI model ID (alias: --served-model-name; default: $MODEL_NAME or NemoChonk-Nano)",
    )
    ap.add_argument(
        "--max-output-tokens",
        type=_output_tokens,
        default=(os.environ.get("NC_DEFAULT_MAX_TOKENS") or os.environ.get("NC_MAX_OUTPUT_TOKENS") or None),
        help="Default output tokens when omitted (NC_DEFAULT_MAX_TOKENS / NC_MAX_OUTPUT_TOKENS)",
    )
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8888)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("HTTP_WORKERS", "4")))
    ap.add_argument("--reuse-port", action="store_true", help="Enable SO_REUSEPORT (used by multiprocess workers)")
    return ap.parse_args(argv)


def main() -> None:
    args = _parse_args()

    if args.workers > 1:
        _run_multiprocess_master(args)
        return

    tok = TekkenTokenizer(args.model_dir)
    client = EngineClient(args.socket)
    shm_ring = ShmImageRingClient(args.socket)
    wid = os.environ.get("NC_HTTP_WORKER_ID", "0")
    server = ReusePortThreadingHTTPServer(
        (args.host, args.port),
        make_handler(client, tok, args.model_name, shm_ring, max_output_tokens=args.max_output_tokens),
        reuse_port=args.reuse_port,
    )
    print(
        f"[http-w{wid}] OpenAI-compatible multimodal server listening on http://{args.host}:{args.port} "
        f"(reuse_port={args.reuse_port}, shm_ring={'on' if shm_ring._ring else 'fallback'})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
