# Changelog

All notable changes to **NemoChonk Nano for DGX & RTX Spark (`nemochonk-engine`)** are documented in this file.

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
