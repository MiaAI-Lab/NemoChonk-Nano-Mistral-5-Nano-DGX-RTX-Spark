#!/usr/bin/env python3
"""Tekken v15 multimodal tokenizer & Mistral 5 reasoning/tool parser.

Supports:
  - Official `mistral_common` (exact Tekken v15 BPE, `[MODEL_SETTINGS]` reasoning_effort,
    and Pixtral image resizing/normalization + `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` layout).
  - Pure-Python + Pillow/NumPy fallback if `mistral_common` is unavailable.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import uuid
from dataclasses import dataclass
from typing import Any
from urllib.request import Request, urlopen

from PIL import Image

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore


PIXTRAL_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXTRAL_STD = (0.26862954, 0.26130258, 0.27577711)


def load_pil_image(url_or_data: str) -> Image.Image:
    """Load an image from a data URI, HTTP(S) URL, or (opt-in) local path.

    Local filesystem paths are disabled by default for safety on keyless LAN
    servers; set NC_ALLOW_LOCAL_IMAGES=1 to enable them. Remote HTTP(S) URLs
    are enabled by default (disable with NC_ALLOW_REMOTE_IMAGES=0).
    """
    max_bytes = int(os.environ.get("NC_MAX_IMAGE_BYTES", str(32 * 1024 * 1024)))
    if url_or_data.startswith("data:"):
        _, b64 = url_or_data.split(",", 1)
        if len(b64) > (max_bytes * 4) // 3 + 16:
            raise ValueError(f"data URI image exceeds limit ({max_bytes} bytes)")
        raw = base64.b64decode(b64)
        if len(raw) > max_bytes:
            raise ValueError(f"decoded image exceeds limit ({max_bytes} bytes)")
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if url_or_data.startswith(("http://", "https://")):
        if os.environ.get("NC_ALLOW_REMOTE_IMAGES", "1") == "0":
            raise ValueError("remote image URLs disabled (NC_ALLOW_REMOTE_IMAGES=0)")
        req = Request(url_or_data, headers={"User-Agent": "NemoChonk-Engine/1.0"})
        with urlopen(req, timeout=30) as resp:
            raw = resp.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError(f"remote image exceeds limit ({max_bytes} bytes)")
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if os.environ.get("NC_ALLOW_LOCAL_IMAGES", "0") != "1":
        raise ValueError(
            "local image paths are disabled by default (use data URI/URL or set NC_ALLOW_LOCAL_IMAGES=1)"
        )
    return Image.open(url_or_data).convert("RGB")


def preprocess_pixtral_fallback(
    img: Image.Image,
    patch_size: int = 14,
    spatial_merge_size: int = 2,
    max_image_size: int = 1540,
) -> tuple[int, int, bytes]:
    """Resize & CLIP-normalize RGB image into contiguous CHW float32 bytes."""
    w, h = img.size
    unit = patch_size * spatial_merge_size  # 28
    scale = min(1.0, max_image_size / float(max(h, w)))
    new_h = max(unit, min(max_image_size, int(round((h * scale) / unit)) * unit))
    new_w = max(unit, min(max_image_size, int(round((w * scale) / unit)) * unit))
    if (new_w, new_h) != (w, h):
        img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    if np is not None:
        arr = np.asarray(img, dtype=np.float32) / 255.0  # [H, W, 3]
        mean = np.array(PIXTRAL_MEAN, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(PIXTRAL_STD, dtype=np.float32).reshape(1, 1, 3)
        arr = (arr - mean) / std
        chw = np.ascontiguousarray(arr.transpose(2, 0, 1), dtype=np.float32)
        return new_h, new_w, chw.tobytes()
    # Pure-Python fallback (slow, only if numpy missing)
    import struct

    pixels = list(img.getdata())
    out = bytearray(3 * new_h * new_w * 4)
    idx = 0
    for c in range(3):
        m, s = PIXTRAL_MEAN[c], PIXTRAL_STD[c]
        for px in pixels:
            struct.pack_into("<f", out, idx, (px[c] / 255.0 - m) / s)
            idx += 4
    return new_h, new_w, bytes(out)


def new_call_id() -> str:
    """An id for a call the model wrote without `[CALL_ID]`. Clients key tool results by id across the whole
    conversation, so numbering calls from 0 in each reply gave every reply's first call the same id."""
    return f"call_{uuid.uuid4().hex[:24]}"


def split_think_prefix(content: str) -> tuple[str | None, bool, str]:
    """`(thinking, closed, text)` of a partial assistant reply that a client asks to continue. A reply that starts
    with `<think>` carries its reasoning as text, the way OpenAI-compatible gateways send it back; without a
    `</think>` the reasoning is still open."""
    stripped = content.lstrip()
    if not stripped.startswith("<think>"):
        return None, True, content
    inner = stripped[len("<think>"):]
    if "</think>" not in inner:
        return inner.lstrip("\n"), False, ""
    thinking, text = inner.split("</think>", 1)
    return thinking.strip("\n"), True, text.lstrip("\n")


def pair_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give every tool call a result before the conversation moves on, as mistral_common requires.

    A tool message without `tool_call_id` takes the next unanswered call's id. A call left unanswered when a user,
    assistant or system message follows, as after a client cancels a call, gets a result saying so.
    """
    out: list[dict[str, Any]] = []
    pending: list[str] = []
    for m in messages:
        role = m.get("role")
        if role == "tool":
            if not m.get("tool_call_id") and pending:
                m = {**m, "tool_call_id": pending[0]}
            if m.get("tool_call_id") in pending:
                pending.remove(m["tool_call_id"])
        else:
            out.extend({"role": "tool", "tool_call_id": cid, "content": "(no result: the call was not answered)"}
                       for cid in pending)
            pending = []
            if role == "assistant":
                pending = [str(tc.get("id") or f"call_{ci}") for ci, tc in enumerate(m.get("tool_calls") or [])
                           if isinstance(tc, dict)]
        out.append(m)
    return out


class TekkenTokenizer:
    def __init__(self, model_dir: str) -> None:
        self.model_dir = model_dir
        self.tekken_path = os.path.join(model_dir, "tekken.json")
        self._mc_tok = None
        self.special_by_str: dict[str, int] = {}
        self.special_by_id: dict[int, str] = {}
        self.id_to_bytes: dict[int, bytes] = {}
        self.bytes_to_id: dict[bytes, int] = {}
        self.num_special = 1000
        self.bos_id = 1
        self.eos_id = 2

        try:
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer  # type: ignore

            self._mc_tok = MistralTokenizer.from_file(self.tekken_path)
            self.eos_id = self._mc_tok.instruct_tokenizer.tokenizer.eos_id
            self.bos_id = self._mc_tok.instruct_tokenizer.tokenizer.bos_id
            print(f"[tokenizer] Loaded official mistral_common Tekken v15 ({self.tekken_path})", flush=True)
        except Exception as exc:
            print(f"[tokenizer] mistral_common unavailable ({exc}); using pure-Python fallback", flush=True)
            if os.path.exists(self.tekken_path):
                self._load_raw_tekken(self.tekken_path)

    def _load_raw_tekken(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data.get("config", {})
        self.num_special = int(cfg.get("default_num_special_tokens", 1000))
        for sp in data.get("special_tokens", []):
            rank = int(sp["rank"])
            tok_str = sp["token_str"]
            self.special_by_id[rank] = tok_str
            self.special_by_str[tok_str] = rank
            if tok_str == "<s>":
                self.bos_id = rank
            elif tok_str == "</s>":
                self.eos_id = rank

        for entry in data.get("vocab", []):
            rank = int(entry["rank"]) + self.num_special
            raw = base64.b64decode(entry["token_bytes"])
            self.id_to_bytes[rank] = raw
            if raw not in self.bytes_to_id:
                self.bytes_to_id[raw] = rank

    def special_id(self, token_str: str) -> int:
        """The id of a control token such as `[THINK]`."""
        if self._mc_tok is not None:
            return self._mc_tok.instruct_tokenizer.tokenizer.get_special_token(token_str)
        return self.special_by_str[token_str]

    def encode_chat(
        self,
        messages: list[dict[str, Any]],
        reasoning_effort: str = "high",
        tools: list[dict[str, Any]] | None = None,
        continue_final: bool = False,
    ) -> tuple[list[int], list[tuple[int, int, bytes]]]:
        """Return `(token_ids, preprocessed_images)` where each image is `(H, W, chw_f32_bytes)`.

        With `continue_final`, a final assistant message is a prefix the model continues, with no end of turn."""
        if self._mc_tok is not None:
            return self._encode_chat_mistral_common(messages, reasoning_effort, tools, continue_final)
        if tools or any(m.get("role") == "tool" or m.get("tool_calls") for m in messages):
            raise ValueError("tool calls need mistral_common, the fallback template has none (run ./scripts/setup_wsl.sh)")
        return self._encode_chat_fallback(messages)

    def empty_thinking_block(self) -> list[int]:
        """Prefill a completed, empty v15 reasoning block at the assistant boundary."""
        if self._mc_tok is None:
            raise ValueError("Direct answers require the official Tekken v15 tokenizer.")
        try:
            special = self._mc_tok.instruct_tokenizer.tokenizer.get_special_token
            ids = [special("[THINK]"), special("[/THINK]")]
        except (ValueError, KeyError, AttributeError) as exc:
            raise ValueError("Tokenizer lacks the Tekken v15 thinking markers.") from exc
        if ids[0] == ids[1] or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("Invalid Tekken v15 thinking markers.")
        return ids

    def _encode_chat_mistral_common(
        self,
        messages: list[dict[str, Any]],
        reasoning_effort: str,
        tools: list[dict[str, Any]] | None,
        continue_final: bool = False,
    ) -> tuple[list[int], list[tuple[int, int, bytes]]]:
        from mistral_common.protocol.instruct.chunk import ThinkChunk  # type: ignore
        from mistral_common.protocol.instruct.messages import (  # type: ignore
            AssistantMessage,
            ImageChunk,
            SystemMessage,
            TextChunk,
            ToolMessage,
            UserMessage,
        )
        from mistral_common.protocol.instruct.request import ChatCompletionRequest  # type: ignore
        from mistral_common.protocol.instruct.tool_calls import FunctionCall, ToolCall  # type: ignore

        def content_chunks(parts: list[Any]) -> list[Any]:
            chunks = []
            for part in parts:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype in ("text", "input_text"):
                    chunks.append(TextChunk(text=part.get("text", "")))
                elif ptype == "image_url":
                    img_url = part.get("image_url", {})
                    url_str = img_url.get("url", "") if isinstance(img_url, dict) else str(img_url)
                    chunks.append(ImageChunk(image=load_pil_image(url_str)))
            return chunks

        mc_msgs = []
        paired = pair_tool_results(messages)
        # Assistant turns after the conversation's last user turn keep their reasoning (reasoning_content or reasoning),
        # as Anthropic keeps thinking within a tool loop and drops it across user turns. A user message right after
        # tool results belongs to that loop (clients add text such as reminders beside their results). Without this a
        # model that always thinks lost its reasoning after every tool call and started its analysis over
        turn_start = max((i for i, x in enumerate(paired)
                          if x.get("role") == "user" and not (i and paired[i - 1].get("role") == "tool")), default=-1)
        for mi, m in enumerate(paired):
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                if isinstance(content, list):
                    content = "\n".join(
                        p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                    )
                if any(isinstance(x, (AssistantMessage, ToolMessage)) for x in mc_msgs):
                    # mistral_common rejects a system message after an assistant or tool turn, and Tekken has no
                    # in-conversation system block, so it goes in as a marked user turn
                    mc_msgs.append(UserMessage(content=f"[System instruction]\n{content}"))
                    continue
                mc_msgs.append(SystemMessage(content=content))
            elif role == "assistant":
                if isinstance(content, list):
                    content = "\n".join(
                        p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                    )
                mc_tcs = None
                raw_tcs = m.get("tool_calls")
                if raw_tcs:
                    mc_tcs = []
                    for ci, tc in enumerate(raw_tcs):
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") or {}
                        name = str(fn.get("name") or tc.get("name") or "")
                        args = fn.get("arguments", tc.get("arguments", "{}"))
                        if not isinstance(args, str):
                            args = json.dumps(args)
                        mc_tcs.append(
                            ToolCall(
                                id=str(tc.get("id") or f"call_{ci}"),
                                function=FunctionCall(name=name, arguments=args),
                            )
                        )
                if content is None:
                    content = ""
                # mistral_common rejects assistant messages with neither content nor tool_calls
                # (e.g. a turn cancelled after reasoning tokens, before any text). Skip them.
                if not str(content).strip() and not mc_tcs:
                    continue
                if continue_final and mi == len(paired) - 1 and not mc_tcs:
                    thinking, closed, text = split_think_prefix(str(content))
                    if thinking is not None:
                        parts: list[Any] = [ThinkChunk(thinking=thinking, closed=closed)]
                        content = parts + [TextChunk(text=text)] if closed and text else parts
                    mc_msgs.append(AssistantMessage(content=content, prefix=True))
                    continue
                reasoning = m.get("reasoning_content") or m.get("reasoning")
                if mi > turn_start and isinstance(reasoning, str) and reasoning.strip():
                    parts = [ThinkChunk(thinking=reasoning, closed=True)]
                    content = parts + [TextChunk(text=str(content))] if str(content).strip() else parts
                mc_msgs.append(AssistantMessage(content=content, tool_calls=mc_tcs))
            elif role == "tool":
                if isinstance(content, list):
                    chunks = content_chunks(content)
                    has_image = any(isinstance(c, ImageChunk) for c in chunks)
                    content = chunks if has_image else "".join(c.text for c in chunks)
                elif content is None:
                    content = ""
                mc_msgs.append(
                    ToolMessage(
                        content=content if isinstance(content, (str, list)) else json.dumps(content),
                        tool_call_id=m.get("tool_call_id", "call_0"),
                        name=m.get("name", "tool"),
                    )
                )
            else:
                if isinstance(content, list):
                    mc_msgs.append(UserMessage(content=content_chunks(content)))
                else:
                    mc_msgs.append(UserMessage(content="" if content is None else str(content)))

        req_kwargs: dict[str, Any] = {"messages": mc_msgs}
        if tools:
            # OpenAI makes `parameters` optional, mistral_common requires it. mistral_common also refuses fields it
            # does not define, which OpenAI ignores: BFCL sends each function's `response` schema
            no_args = {"type": "object", "properties": {}}
            fn_keys = ("name", "description", "parameters", "strict")
            req_kwargs["tools"] = [
                {"type": t.get("type", "function"),
                 "function": {**{k: v for k, v in t["function"].items() if k in fn_keys},
                              "parameters": t["function"].get("parameters") or no_args}}
                if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
                for t in tools
            ]

        # The HTTP handler handles "none" separately. Tekken only supports low, high and max.
        eff_map = {"low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
        norm_effort = eff_map.get(str(reasoning_effort).lower()) if reasoning_effort else None

        # Handle Mistral v15 model_settings / reasoning_effort gracefully across mistral-common versions
        if norm_effort is not None:
            try:
                from mistral_common.protocol.instruct.request import ModelSettings  # type: ignore

                req_kwargs["model_settings"] = ModelSettings(reasoning_effort=norm_effort)
                req = ChatCompletionRequest(**req_kwargs)
            except Exception:
                req_kwargs.pop("model_settings", None)
                try:
                    req_kwargs["reasoning_effort"] = norm_effort
                    req = ChatCompletionRequest(**req_kwargs)
                except Exception:
                    req_kwargs.pop("reasoning_effort", None)
                    req = ChatCompletionRequest(**req_kwargs)
        else:
            req = ChatCompletionRequest(**req_kwargs)

        enc = self._mc_tok.encode_chat_completion(req)
        images_out: list[tuple[int, int, bytes]] = []
        for arr in getattr(enc, "images", []) or []:
            # mistral_common returns float32 CHW array [3, H, W] (already resized to mult of 28 & normalized!)
            a = np.ascontiguousarray(arr, dtype=np.float32)
            if a.ndim == 3 and a.shape[0] != 3 and a.shape[-1] == 3:
                a = np.ascontiguousarray(a.transpose(2, 0, 1), dtype=np.float32)
            _, h, w = a.shape
            images_out.append((int(h), int(w), a.tobytes()))
        return list(enc.tokens), images_out

    def _encode_chat_fallback(
        self, messages: list[dict[str, Any]]
    ) -> tuple[list[int], list[tuple[int, int, bytes]]]:
        ids: list[int] = [self.bos_id]
        images_out: list[tuple[int, int, bytes]] = []

        if "[SYSTEM_PROMPT]" in self.special_by_str:
            sys_parts = [m["content"] for m in messages if m.get("role") == "system"]
            if sys_parts:
                ids.append(self.special_by_str["[SYSTEM_PROMPT]"])
                ids.extend(self.encode_text("\n".join(str(x) for x in sys_parts)))
                if "[/SYSTEM_PROMPT]" in self.special_by_str:
                    ids.append(self.special_by_str["[/SYSTEM_PROMPT]"])

        for m in messages:
            role = m.get("role", "user")
            if role == "system":
                continue
            content = m.get("content", "")
            if role == "user":
                ids.append(self.special_by_str.get("[INST]", 3))
                if isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        if part.get("type") == "text":
                            ids.extend(self.encode_text(part.get("text", "")))
                        elif part.get("type") == "image_url":
                            img_url = part.get("image_url", {})
                            url_str = img_url.get("url", "") if isinstance(img_url, dict) else str(img_url)
                            h, w, raw_f32 = preprocess_pixtral_fallback(load_pil_image(url_str))
                            images_out.append((h, w, raw_f32))
                            h_m, w_m = h // 28, w // 28
                            for r in range(h_m):
                                ids.extend([10] * w_m)
                                ids.append(12 if r < h_m - 1 else 13)
                else:
                    ids.extend(self.encode_text(str(content)))
                ids.append(self.special_by_str.get("[/INST]", 4))
            elif role == "assistant":
                ids.extend(self.encode_text(str(content)))
                ids.append(self.eos_id)
        return ids, images_out

    def forced_tool(self, choice: Any, tools: Any) -> ForcedTool | None:
        """Build allowed v15 token paths for a mandatory function call."""
        if choice in (None, "auto", "none"):
            return None  # "none" keeps the tools in the prompt and stops the reply at [TOOL_CALLS] (http_server.py)
        if choice != "required" and not (
            isinstance(choice, dict) and choice.get("type") == "function"
            and isinstance(choice.get("function"), dict)
            and isinstance(choice["function"].get("name"), str)
        ):
            raise ValueError('Use "auto", "required" or a named function for tool_choice.')

        if not isinstance(tools, list) or not 1 <= len(tools) <= 128:
            raise ValueError("Forced tool_choice requires between 1 and 128 tools.")
        names: list[str] = []
        for tool in tools:
            if not isinstance(tool, dict) or tool.get("type") != "function":
                raise ValueError("Forced tool_choice supports only function tools.")
            fn = tool.get("function")
            name = fn.get("name") if isinstance(fn, dict) else None
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) or name in names:
                raise ValueError("Forced tool_choice requires valid, unique function names.")
            if fn.get("strict"):
                raise ValueError("Forced tool_choice does not support strict function schemas.")
            names.append(name)
        if choice != "required":
            selected = choice["function"]["name"]
            if selected not in names:
                raise ValueError("The function named in tool_choice must be declared in tools.")
            names = [selected]

        # The fallback omits the tool definitions. Encoding the markers as
        # ordinary text also produces different IDs from the v15 protocol.
        if self._mc_tok is None:
            raise ValueError("Forced tool_choice requires the official Tekken v15 tokenizer.")
        try:
            special = self._mc_tok.instruct_tokenizer.tokenizer.get_special_token
            start, args = special("[TOOL_CALLS]"), special("[ARGS]")
        except (ValueError, KeyError, AttributeError) as exc:
            raise ValueError("Tokenizer lacks the required Tekken v15 tool markers.") from exc
        paths = {tuple(self.encode_text(name)): name for name in names}
        if len(paths) != len(names) or any(not 1 <= len(path) <= 64 for path in paths):
            raise ValueError("Function names must encode to distinct paths of 1 to 64 tokens.")
        return ForcedTool(paths, start, args)

    def split_reply(self, ids: list[int]) -> tuple[str | None, str, list[dict[str, Any]]]:
        """`split_reasoning_and_tools` on token ids: only the control tokens mark reasoning and calls, so a reply
        that spells `[TOOL_CALLS]` in its text keeps it as text, and a call token inside reasoning stays reasoning."""
        think, end, calls, args, call_id = (
            self.special_id(t) for t in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]")
        )
        reasoning_ids: list[int] | None = None
        content_ids: list[int] = []
        segs: list[dict[str, Any]] = []
        part = content_ids
        for t in ids:
            if t == think and reasoning_ids is None and not segs:
                reasoning_ids = part = []
            elif reasoning_ids is not None and part is reasoning_ids:
                if t == end:
                    part = content_ids
                else:
                    part.append(t)
            elif t == calls:
                segs.append({"name": [], "id": [], "args": [], "has_args": False})
                part = segs[-1]["name"]
            elif segs and t == call_id and part is segs[-1]["name"]:
                part = segs[-1]["id"]
            elif segs and t == args and not segs[-1]["has_args"]:
                segs[-1]["has_args"] = True
                part = segs[-1]["args"]
            else:
                part.append(t)

        def text(x: list[int]) -> str:
            return self.decode_ids(x, skip_special=False).strip()

        reasoning = text(reasoning_ids) if reasoning_ids is not None else None
        tool_calls: list[dict[str, Any]] = []
        if segs and not any(seg["has_args"] for seg in segs):
            # legacy JSON format: [TOOL_CALLS][{"name": ..., "arguments": ...}]
            _, _, tool_calls = split_reasoning_and_tools("[TOOL_CALLS]" + text(segs[0]["name"]))
            return reasoning, text(content_ids), tool_calls
        decoder = json.JSONDecoder()
        for ci, seg in enumerate(segs):
            name, args_str = text(seg["name"]), text(seg["args"])
            if not name or not seg["has_args"]:
                continue
            try:
                args_out = json.dumps(decoder.raw_decode(args_str)[0])
            except ValueError:
                args_out = args_str or "{}"
            tool_calls.append(
                {
                    "id": text(seg["id"]) or new_call_id(),
                    "type": "function",
                    "function": {"name": name, "arguments": args_out},
                }
            )
        return reasoning, text(content_ids), tool_calls

    def encode_text(self, text: str) -> list[int]:
        if self._mc_tok is not None:
            return list(self._mc_tok.instruct_tokenizer.tokenizer.encode(text, bos=False, eos=False))
        raw = text.encode("utf-8")
        if not self.bytes_to_id:
            return [b for b in raw]
        out: list[int] = []
        i = 0
        n = len(raw)
        while i < n:
            matched = False
            for length in range(min(32, n - i), 0, -1):
                sub = raw[i : i + length]
                tid = self.bytes_to_id.get(sub)
                if tid is not None:
                    out.append(tid)
                    i += length
                    matched = True
                    break
            if not matched:
                out.append(self.num_special + raw[i])
                i += 1
        return out

    def decode_ids(self, ids: list[int], skip_special: bool = False) -> str:
        if self._mc_tok is not None:
            if skip_special:
                return self._mc_tok.instruct_tokenizer.tokenizer.decode(ids)
            # Keep control tokens like [THINK] / [/THINK] / [TOOL_CALLS] intact
            try:
                from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy  # type: ignore

                return self._mc_tok.instruct_tokenizer.tokenizer.decode(
                    ids, special_token_policy=SpecialTokenPolicy.KEEP
                )
            except Exception:
                return self._mc_tok.instruct_tokenizer.tokenizer.decode(ids)
        chunks: list[bytes] = []
        for tid in ids:
            if tid in self.special_by_id:
                if not skip_special:
                    chunks.append(self.special_by_id[tid].encode("utf-8"))
            elif tid in self.id_to_bytes:
                chunks.append(self.id_to_bytes[tid])
        return b"".join(chunks).decode("utf-8", errors="replace")


def _unique_arguments(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Ambiguous duplicate tool argument")
    return obj


@dataclass
class ForcedTool:
    paths: dict[tuple[int, ...], str]
    start_id: int
    args_id: int

    def wire_ids(self) -> list[int]:
        """The engine IPC parser reads flat integer arrays. Separate paths with -1."""
        ids: list[int] = []
        for path in self.paths:
            if ids:
                ids.append(-1)
            ids.extend((self.start_id, *path, self.args_id))
        return ids

    def parse(self, tokenizer: TekkenTokenizer, tokens: list[int]) -> dict[str, Any]:
        """Validate the engine output before exposing any executable call."""
        # The engine emits the stop token. A done event alone can also mean
        # the token limit was reached. A second tool marker ends the first call.
        if len(tokens) < 5 or tokens[0] != self.start_id or tokens[-1] not in (tokenizer.eos_id, self.start_id):
            raise ValueError("Missing tool call boundary")
        sep = tokens.index(self.args_id)
        name = self.paths.get(tuple(tokens[1:sep]))
        if name is None:
            raise ValueError("Unexpected function")
        tokens = tokens[sep + 1:-1]
        if self.start_id in tokens or self.args_id in tokens or tokenizer.eos_id in tokens:
            raise ValueError("Unexpected control token in arguments")
        arguments = tokenizer.decode_ids(tokens, skip_special=False).strip()
        obj = json.loads(arguments, object_pairs_hook=_unique_arguments)
        if not isinstance(obj, dict):
            raise ValueError("Expected a JSON object")
        json.dumps(obj, allow_nan=False)  # Reject NaN and infinities accepted by json.loads.
        return {
            "id": uuid.uuid4().hex[:9],
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }


def split_reasoning_and_tools(text: str) -> tuple[str | None, str, list[dict[str, Any]]]:
    """Extract `[THINK]...[/THINK]` reasoning and Mistral `[TOOL_CALLS]` blocks (v15 `[ARGS]` and JSON)."""
    reasoning: str | None = None
    content = text

    m = re.search(r"\[THINK\](.*?)\[/THINK\]", content, flags=re.DOTALL)
    if m:
        reasoning = m.group(1).strip()
        content = (content[: m.start()] + content[m.end() :]).strip()
    elif "[THINK]" in content:
        idx = content.find("[THINK]")
        reasoning = content[idx + 7 :].strip()
        content = content[:idx].strip()

    tool_calls: list[dict[str, Any]] = []
    if "[TOOL_CALLS]" in content:
        idx = content.find("[TOOL_CALLS]")
        raw_tc = content[idx + len("[TOOL_CALLS]") :].replace("</s>", "").strip()
        content = content[:idx].strip()

        # Primary format (Mistral Tekken v15):
        #   [TOOL_CALLS]<name>[ARGS]<json_obj>([TOOL_CALLS]<name>[ARGS]<json_obj>)*
        # Optional [CALL_ID]<id> may appear before [ARGS].
        if "[ARGS]" in raw_tc:
            decoder = json.JSONDecoder()
            segments = raw_tc.split("[TOOL_CALLS]")
            for ci, seg in enumerate(segments):
                seg = seg.strip()
                if not seg or "[ARGS]" not in seg:
                    continue
                head, args_raw = seg.split("[ARGS]", 1)
                call_id = new_call_id()
                if "[CALL_ID]" in head:
                    name_part, id_part = head.split("[CALL_ID]", 1)
                    name = name_part.strip()
                    if id_part.strip():
                        call_id = id_part.strip()
                else:
                    name = head.strip()
                args_str = args_raw.strip()
                try:
                    parsed_args, _ = decoder.raw_decode(args_str)
                    args_out = json.dumps(parsed_args)
                except Exception:
                    args_out = args_str if args_str else "{}"
                if name:
                    tool_calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": args_out,
                            },
                        }
                    )
        else:
            # Legacy JSON format: [TOOL_CALLS][{"name": ..., "arguments": ...}]
            try:
                parsed = json.loads(raw_tc)
                if isinstance(parsed, dict):
                    parsed = [parsed]
                if isinstance(parsed, list):
                    for ci, call in enumerate(parsed):
                        if not isinstance(call, dict):
                            continue
                        args = call.get("arguments", {})
                        if not isinstance(args, str):
                            args = json.dumps(args)
                        tool_calls.append(
                            {
                                "id": call.get("id") or new_call_id(),
                                "type": "function",
                                "function": {
                                    "name": call.get("name", ""),
                                    "arguments": args,
                                },
                            }
                        )
            except Exception:
                pass

    return reasoning, content, tool_calls
