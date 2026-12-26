# Changelog

All notable changes to **NemoChonk Nano for DGX & RTX Spark (`nemochonk-engine`)** are documented in this file.

## Unreleased

### Added
- **Longer copy drafts (#22):** with one decoding session, a 12-token suffix match that follows a fully accepted copy now drafts 7 tokens instead of 3 (`NC_LONG_COPY`, `0` = previous behavior). The recurrent rollback buffers grow by about 26 MiB per slot, also when it is off. The long-context DSA scorer runs once per 4 rows of a lane, so 8-row steps stay on the Tensor Core path.
- **Thinking budget (#19, #24):** a request's `thinking_budget`, or `NC_THINKING_BUDGET`, caps a reply's reasoning. At the cap the engine makes `[/THINK]` the next token (`src/engine.cu`), so the model answers. Off by default. Usage reports `completion_tokens_details.reasoning_tokens`.
- **Continuing an assistant reply (#23):** (`continue_final_message`, or `add_generation_prompt: false`): a request that ends with an assistant message continues it, with no end of turn. A leading `<think>` block in it is the reasoning, closed by `</think>` or still open, as OpenAI-compatible gateways send it back. Such a request answered 500 (`Expected last role User or Tool`).

### Changed
- **Batched loads in the wide-residual write/read/norm kernel (#27):** `wide_write_dual_read_rmsnorm_kernel` issues the loads of 6 columns together instead of one column at a time. Output bits are unchanged.

### Fixed
- **Replies without `max_tokens` stopped at 2,048 tokens (#14, #19, #31):** with `finish_reason` `"stop"`. Effort-high thinking spends that before answering. They now get the rest of the context window (or `NC_DEFAULT_MAX_TOKENS` / `NC_MAX_OUTPUT_TOKENS`), and a reply cut off by its cap reports `"length"`.
- **Abandoned non-streamed requests kept generating (#19):** the server now checks the client every 5 s and ends the engine request once it has gone. This also removes the 600 s IPC timeout on queued non-streamed requests.
- **Prompts that fill the context window (#19):** are answered 400 instead of reaching the engine.
- **A system message after an assistant or tool turn answered 500 (#20):** (`Unexpected role 'system' after role 'assistant'`): mistral_common allows system messages only before the conversation's first reply. Such a message now goes in as a user turn that starts `[System instruction]`.
- **Tool results sent as content parts reached the model as JSON (#20):** text parts are now joined, and images go to the vision encoder as Tekken v15 allows in tool results. User messages also read `input_text` parts, and a `null` user content no longer renders as `None`.
- **A tool call without a result answered 500 (#20):** (`Not the same number of function calls and responses`), as after a client cancels a call. Such a call now gets the result `(no result: the call was not answered)`, and a `tool` message without `tool_call_id` takes the id of the next unanswered call.
- **A tool defined without `parameters` answered 500 (#20):** (`Field required`). OpenAI makes `parameters` optional, so such tools now get an empty object schema.
- **A tool with fields mistral_common does not define answered 500 (#20):** (`Extra inputs are not permitted`). Drops unknown function fields (such as BFCL's `response` schema).
- **`reasoning_effort` was read only at the top level (#16, #20):** `chat_template_kwargs.reasoning_effort` and Responses-style `reasoning.effort` are now read after the top-level field.
- **A non-streamed reply that spelled `[TOOL_CALLS]` in its text returned a phantom tool call (#20):** whole replies are now split on control-token ids, as the stream already was.
- **A `[TOOL_CALLS]` token inside the reasoning took over a streamed reply (#20):** inside `[THINK]` the token now streams as reasoning.
- **A tool call cut off by `max_tokens` reported `finish_reason` `"tool_calls"` (#20):** a reply that ends without the end-of-sequence token now reports `"length"`, with or without calls.
- **A stream that failed after its first event ended without `[DONE]` (#20):** engine errors and early socket closes now end with an OpenAI-style `error` event and `data: [DONE]`. Non-streamed early closes return HTTP 500.
- **Smaller HTTP fixes (#20, #23):** `content: null` beside tool calls, 32-bit masked seeds, fallback tokenizer error when tools are present, `temperature`/`top_p`/`min_p` `null` defaults, `parallel_tool_calls: false`, random unseeded seeds.
- **Tool call ids repeated across replies (#23, #30):** calls without `[CALL_ID]` now get `call_` + 24 random hex digits.
- **`tool_choice: "none"` answered 400 (#23):** tools stay in the prompt for prefix cache stability and `[TOOL_CALLS]` ends the reply with `finish_reason` `"stop"`.
- **A POST to an unknown path answered 400 (#23):** path is now checked before reading the body, returning 404.
- **FD reuse hang in `AsyncIpcWriter` (#24, #26):** erases the fd entry before `close()`, only if it still points to that connection, and ignores stale events on closed connections.
- **Unreadable image silently dropped (#24):** engine now replies with an error event instead of shifting subsequent image embeddings; HTTP server surfaces it as HTTP 500 or SSE `error` event + `[DONE]`.
- **Single-request engine thinking budget (#24):** eliminates double-prefill of reasoning on budget hits; removes `cached_tokens` clamping to prompt length.
- **Reasoning kept within tool loops (#25):** assistant turns after the last user turn keep `reasoning_content` / `reasoning` as a closed think block (user reminders after tool results remain inside the loop); earlier turns drop reasoning.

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
