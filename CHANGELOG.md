# Changelog

All notable changes to **NemoChonk Nano for DGX & RTX Spark (`nemochonk-engine`)** are documented in this file.

## Unreleased

### Added
- **Thinking budget** (`server/http_server.py`): a request's `thinking_budget`, or `NC_THINKING_BUDGET`, caps a reply's reasoning. At the cap the engine makes `[/THINK]` the next token (`src/engine.cu`), so the model answers. Off by default. Usage reports `completion_tokens_details.reasoning_tokens`.

- **Continuing an assistant reply** (`continue_final_message`, or `add_generation_prompt: false`): a request that ends with an assistant message continues it, with no end of turn. A leading `<think>` block in it is the reasoning, closed by `</think>` or still open, as OpenAI-compatible gateways send it back. Such a request answered 500 (`Expected last role User or Tool`).
### Fixed
- **Replies without `max_tokens` stopped at 2,048 tokens** with `finish_reason` `"stop"`. Effort-high thinking spends that before answering. They now get the rest of the context window (or `NC_DEFAULT_MAX_TOKENS`), and a reply cut off by its cap reports `"length"`.
- **Abandoned non-streamed requests kept generating**: the server now checks the client every 5 s and ends the engine request once it has gone. This also removes the 600 s IPC timeout on queued non-streamed requests.
- **Prompts that fill the context window** are answered 400 instead of reaching the engine.
- **A system message after an assistant or tool turn answered 500** (`Unexpected role 'system' after role 'assistant'`): mistral_common allows system messages only before the conversation's first reply. Such a message now goes in as a user turn that starts `[System instruction]`. Clients that send system turns mid-conversation, as Claude Code and Codex do through OpenAI-compatible gateways, no longer fail.
- **Tool results sent as content parts reached the model as JSON**: a list `content` on a `tool` message was `json.dumps`ed, so text parts arrived as `[{"type": "text", ...}]` and an image part as its base64 data URL in text. Text parts are now joined, and images go to the vision encoder as Tekken v15 allows in tool results. User messages also read `input_text` parts, and a `null` user content no longer renders as `None`.
- **A tool call without a result answered 500** once the conversation moved on (`Not the same number of function calls and responses`), as after a client cancels a call. Such a call now gets the result `(no result: the call was not answered)`, and a `tool` message without `tool_call_id` takes the id of the next unanswered call.
- **A tool defined without `parameters` answered 500** (`Field required`). OpenAI makes `parameters` optional, so such tools now get an empty object schema.
- **A tool with fields mistral_common does not define answered 500** (`Extra inputs are not permitted`). BFCL sends each function's `response` schema; OpenAI ignores such fields, and now the server drops them.
- **`reasoning_effort` was read only at the top level**: `chat_template_kwargs.reasoning_effort` and the Responses-style `reasoning.effort` were ignored and the reply ran at `high`. Both are now read, after the top-level field.
- **A non-streamed reply that spelled `[TOOL_CALLS]` in its text returned a phantom tool call** and lost the rest of its answer: the parser searched the decoded text for control-token strings. Whole replies are now split on the control-token ids, as the stream already was, so a reply that quotes Mistral's call format keeps it as text, and a call token inside the reasoning stays reasoning.
- **A `[TOOL_CALLS]` token inside the reasoning took over a streamed reply**: the rest of the reasoning and the whole answer streamed as that call's arguments with `finish_reason` `"tool_calls"`, where the non-streamed reply returned the answer. Inside `[THINK]` the token now streams as reasoning.
- **A tool call cut off by `max_tokens` reported `finish_reason` `"tool_calls"`** with partial arguments, streamed and whole, so agents ran a call with broken arguments. A reply that ends without the end-of-sequence token now reports `"length"`, with or without calls.
- **A stream that failed after its first event ended without `[DONE]`**: an engine error wrote a second `HTTP/1.1 500` response into the event stream, and an engine socket that closed early ended the stream with no finish. Both now end with an OpenAI-style `error` event and `data: [DONE]`. A non-streamed request whose engine socket closes early gets a 500 where it was answered with the tokens it had, as if complete.
- Smaller fixes: a reply with tool calls and no text has `content: null`, as OpenAI sends, where it had `""`. Seeds are masked to 32 bits, so `seed: -1` no longer reaches the engine's `double`-to-`uint64` cast as a negative value. Without mistral_common, a request with tools or tool messages fails with an error naming the cause, where the fallback template silently dropped the tools, calls and results.
- **Tool call ids repeated across replies**: a call the model wrote without `[CALL_ID]` got `call_0`, `call_1`, ... in every reply, so a conversation's second tool turn reused the first one's ids, and clients that key results by id (Claude Code) matched results to the wrong call. Such calls now get `call_` and 24 random hex digits, as forced calls already did. Ids are not in the Tekken prompt, so prefix caching is unchanged.
- **`tool_choice: "none"` answered 400**: OpenAI accepts it, and agent clients send it. The tools stay in the prompt, since Tekken places them after the system prompt and dropping them would re-prefill the whole history, and a `[TOOL_CALLS]` token ends the reply with `finish_reason` `"stop"`.
- **A POST to an unknown path answered 400** (`invalid JSON`) when its body was empty, because the body was parsed before the path was checked. It now gets 404 before the body is read.
- **Request fields**: `temperature`, `top_p` or `min_p` sent as `null` answered 500 and now take their defaults. `parallel_tool_calls: false` was ignored; the reply now keeps its first call. Unseeded requests drew their seed from the millisecond clock, and `/v1/completions` used 42, so identical unseeded requests could repeat a sample; they now get a random seed.
- **A request could hang forever when the engine reused a socket fd** (`src/main.cpp`): the IPC writer closed a finished connection before it erased the fd from its map. A request accepted on the same fd number in between lost its entry, so its tokens were never sent, and the fd's hang-up event spun the IO thread. The writer now erases first, only while the entry is still that connection, and skips an event that belongs to the closed connection.
- **An image the engine could not read was dropped silently** (`src/main.cpp`): when the shared-memory ring read failed and no file was given, the request went on without that image, its `[IMG]` tokens stayed in the prompt, and the next image's embeddings shifted into its span. The engine now answers such a request with an error event, and the server turns any engine error event into a 500 (or an SSE `error` event and `[DONE]`) that carries the engine's message.
- **A reply that reached the thinking budget prefilled its reasoning again**: the server ended the engine request at the cap and sent the prompt, the reasoning and `[/THINK]` as a second one, which matched the end-of-reply cache entry only when the cut lost no tokens of its decode step, 21% of hits by our estimate. At an 8,000-token budget a miss cost 1.8 s of prefill. The request now carries the budget and the `[THINK]`/`[/THINK]` ids, and the engine counts the reasoning it emits. At the budget it ends the decode step at that token and makes `[/THINK]` the next one, as it replaces a rejected draft, so the reply stays one request. Usage no longer clamps `cached_tokens` to the prompt.
- **Reasoning was dropped from history**: an assistant turn's `reasoning_content` (or `reasoning`) never reached the prompt, so after every tool call the model lost its reasoning and started its analysis over. Assistant turns after the last user turn now keep it as a closed think block, which Tekken v15 encodes; a user message right after tool results counts as part of the tool loop. Earlier turns drop their reasoning, as Anthropic's API does.

## v1.03 — 2026-12-23

### Added
- **Required and named `tool_choice` enforcement (#12):** enforces `"tool_choice": "required"` and named `{"type": "function", "function": {"name": "..."}}` directly in the CUDA sampler (`include/nc_tool_choice.h`, `src/engine.cu`, `src/main.cpp`), pausing speculative decoding and bypassing the fused sampling graph during the constrained `[TOOL_CALLS]... [ARGS]` header. Named requests expose only the selected tool definition to Tekken v15, and the HTTP server validates complete JSON object arguments before returning JSON or buffered SSE (HTTP 502 on invalid/truncated output; HTTP 400 on unsupported options). Includes standalone host tests (`tests/test_tool_choice.cpp`, `tests/test_chat_options.py`).
- **vLLM-style `--served-model-name` alias (#9):** `server/http_server.py` now accepts `--served-model-name` as an alias for `--model-name` and defaults from the `MODEL_NAME` environment variable.
- **Short-context TC split-K decode attention (#8):** enabled `short_ctx_splitk` for the engine's trunk-verify and MTP-draft decode attention paths (`max_valid_pos <= dsa_topk`), reusing the Tensor-Core split-K kernel with an added short-context parity check in `tests/test_kernels.cu` (`rmse = 5.53e-07`).
- **Dual-weight `GDP_QUANT=mxfp4` mode (#11):** keeps MXFP8 GDP main weights for Track B prefill while loading optional MXFP4 decode copies (`wqkv_gate_mx4`, `wo_mx4`) for decode batches up to `R=32` rows via templated `gemv_mxfp4_tc_kernel<M_TILES, ...>` (`M_TILES=1/2`). Default remains `GDP_QUANT=mxfp8`.
- **Track B prefill default on DGX/RTX Spark (#7):** `scripts/start.sh` defaults to `NC_DENSE_PREFILL_MX8=15` and `NC_MOE_PREFILL_QMMA=1` on compute capability `12.1` (engine/CLI defaults stay strict Track A).

### Fixed
- **Forward `MODEL_NAME` to HTTP server (#9):** `scripts/start.sh` now passes `--model-name "${MODEL_NAME}"` in `HTTP_ARGS` so custom model names apply to `/v1/models`, responses, and `/metrics`.
- **Reject unsupported `tool_choice` / `response_format` (#6):** returns HTTP 400 for `tool_choice: "none"` and unsupported `response_format` types instead of silently ignoring them.
- **Skip empty assistant messages in Tekken history (#4):** prevents HTTP 500 from `mistral_common` validation when a prior assistant message has empty content and no `tool_calls`.
- **Docker wrapper & security hardening (#3, #5):** added `docker/` wrapper (runs non-root by default with isolated `/dev/shm` and `mistral-common[opencv]`).

### Documentation
- Documented `MODEL_NAME` / `--served-model-name` (#9), `GDP_QUANT=mxfp4` dual-weight behavior (#11), forced tool-choice usage & host tests (#12), and community DGX Spark GB10 tuning notes (`NC_DRAFT_TEMP_SCALE=0.80` option and `~79–83s` cold restart with `NC_KV_POOL_PAGES=8192`) (#10).

## v1.02 — 2026-12-22

### Fixed
- **Multimodal OpenCV dependency (#2):** updated `scripts/setup_wsl.sh` to install `mistral-common[opencv]` (and `opencv-python-headless`) and verify `import cv2`, preventing `500 ImportError: opencv is not installed` on image requests through the official Tekken v15 tokenizer path. Added a startup warning in `scripts/start.sh` if `mistral_common` is present without `cv2`.
- **`python3-numpy` / Quick Start docs (#1):** documented `./scripts/setup_wsl.sh` (works on DGX Spark Linux as well as WSL2), `python3-numpy` requirement, `.venv/bin/python`, and `--rank 256` for `scripts/build_pca_head.py` in `README.md`.

## v1.01 — 2026-12-22

### Fixed
- **Incremental OpenAI SSE `delta.tool_calls` streaming** (`server/http_server.py`): added `_ToolCallStreamer` to stream Mistral Tekken v15 `[TOOL_CALLS]<name>([CALL_ID]<id>)?[ARGS]<json>` chunks in real time instead of buffering entire multi-file tool-call batches until `done`. Prevents client idle-stream timeouts (e.g., 120s `StreamIdle`) during long tool calls and flushes preceding content text immediately on `[TOOL_CALLS]`.
- Handles split `[ARGS]`, `[CALL_ID]`, and `</s>` tokens across token boundaries, falls back cleanly to legacy JSON parsing when `[ARGS]` is absent, and exits cleanly on client disconnects.
- **Launcher & security polish:** kept keyless `0.0.0.0:8888` as default with opt-in `API_KEY` Bearer auth on `/v1/*` and opt-in `NC_ALLOW_LOCAL_IMAGES=1`; added request-body/image size caps, `dict` validation, monotonic smoke-test timing, `LD_LIBRARY_PATH` trailing-colon fix, `SKIP_PCA=1` handling, `NC_DSA_DENSE_BQ4`/`NC_STREAM_PRIO` forwarding, strict PID validation in `scripts/stop.sh`, and `.gitattributes` (CRLF for `*.bat`, LF for `*.sh`/source).

## v1.00 — 2026-12-22

- Initial release of **NemoChonk Nano for DGX & RTX Spark** (`nemochonk-engine`, SM120/SM121 C++17/C11/CUDA 13 engine by MiaAI-Lab).
- Added Linux launcher stack (`start.sh`, `scripts/config.sh`, `scripts/banner.sh`, `DRY_RUN=1`, `flock` lock, log archiving, `/metrics` status summary, startup smoke test, 5s animated truecolor chonk-cat banner).
- Added Windows **RTX Spark** end-to-end launcher (`start.bat` + `scripts/setup_wsl.sh`) targeting WSL2 (Ubuntu).
- Added **Apache License 2.0** (`LICENSE`), credits, hero GIF, and verified sparkDash decode/prefill benchmarks (`512k` context × `8` concurrent slots, `17m 10s` measured restart, `86.79 GiB` resident).
