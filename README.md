<h1 align="center">NemoChonk Nano for DGX &amp; RTX Spark</h1>

<p align="center">
  <img src="assets/hero.gif" alt="NemoChonk Nano for DGX & RTX Spark" width="100%">
</p>

<p align="center">
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="42" /></a>
</p>

<p align="center"><strong><a href="CHANGELOG.md">v1.02</a> · Powered by <code>nemochonk-engine</code> — created by <a href="https://github.com/MiaAI-Lab">MiaAI-Lab</a>.</strong></p>

A custom, bare-metal **C++17 / C11 / CUDA 13** inference engine built from scratch for **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** on **NVIDIA DGX Spark (`SM121` / GB10)** and **NVIDIA RTX PRO 6000 Blackwell (`SM120`)**.

---

## Why this engine exists & why it beats other engines for NemoChonk-Nano

General-purpose serving frameworks (`vLLM`, `SGLang`, `llama.cpp`) treat NemoChonk-Nano as a generic transformer/MoE graph. **`nemochonk-engine` is built specifically around NemoChonk-Nano's exact math, memory layout, and Blackwell SM120/SM121 hardware limits**, removing every layer of framework overhead:

| Engine | How `nemochonk-engine` compares on SM120 / SM121 |
|---|---|
| **vLLM / SGLang** | Mistral's reference vLLM fork only whitelists `SM100`/`SM103` for its CuTe-DSL MXFP4 MoE and FlashMLA kernels — leaving `SM120`/`SM121` blocked. `nemochonk-engine` compiles natively as a dual-arch **`sm_120a` + `sm_121a`** fatbin with **zero Python, PyTorch, or vLLM runtime dependencies**, while still supporting paged KV with COW prefix sharing, 32-slot concurrent batching, MTP=3 speculative decoding, and an OpenAI-compatible HTTP API. |
| **TensorFold** | Closest in philosophy (compiled native runtime + bespoke SM121 CUDA kernels + CUDA Graphs). TensorFold is a multi-model/EXL3 engine suited for multi-Spark TP=2 (e.g., NemoChonk-Flash-422B); `nemochonk-engine` is a single-GPU C++/CUDA engine specialized directly for Nano's exact MXFP8/MXFP4 weights, `ReLU²` activation sparsity, and PCA-256 MTP=3 draft head. |
| **`llama.cpp`** | Similar minimal native footprint, but without Nano-specific Blackwell `m16n8k32` MXFP8/MXFP4 kernels, `W2StripeK32` sparse MoE execution, register-resident Rank-3 Householder GDP with exact rollback, 1M-context FP8 DSA sparse MQA, or dual-stream shortcut MoE overlap. |

---

## What Is Unique to `nemochonk-engine`

1. **Single-Copy `W2StripeK32` Activation-Sparse Clamped-`ReLU²` MoE W2 (`0 B` extra VRAM)**
   - Repacks routed MoE W2 (`[E=512, N=768, K=4096]`) at load into `W2StripeK32` and exploits empirical clamped-`ReLU²` joint-zero sparsity (**78–86% dead at `C=1`, 74–77% at `C=32`, ~40.5% on `BM=96` prefill**).
   - Non-atomic W1 zero masks drive predicated 2-stage 16 B `cp.async.cg.L2::256B` loads in W2 with UE8M0 pre-scaling and `split_k = 4` across `T=2..32` — eliminating hot-expert straggler tails and dropping `C=1` step latency by **`-4.0 ms/step`**.
2. **Register-Resident Rank-3 Householder GDP with Exact MTP Rollback**
   - On-the-fly load-time quantization of the 32 BF16 GDP layers to **MXFP8** (`2.04 GB`) by default; `GDP_QUANT=mxfp4` keeps the MXFP8 weights for prefill and adds **MXFP4** decode copies (`1.05 GB`) used for decode batches up to `R=32` rows.
   - Single-pass kernel keeps `24` heads × `64×128` FP32 state in registers across all 3 Householder updates and 4-token MTP verification, with exact `conv_state` & `ssm_state` rollback.
3. **Two-Stage PCA-256 MTP=3 Speculative Draft LM Head**
   - Keeps target verification **exact** (full 262,144-vocab MXFP8/BF16 FP32 logits via 64-tile multi-SM parallel verification), while the 3 MTP draft steps run through a tiny **`66.5 MiB` PCA-256 sidecar** (`nc_pca256.bin`, or `nc_pca64.bin` via `scripts/build_pca_head.py`), cutting draft LM-head DRAM traffic dramatically with zero loss in target distribution exactness.
4. **1M-Context Paged FP8 Sparse MQA + Shared-Prefix Flattened-Queue DSA**
   - **`528 B/tok` FP8 Sparse MQA KV** + **`132 B/tok` FP8 DSA Lightning Indexer** with exact radix Top-2048 selection (scaling up to **1M context** across 16,384 physical pages = **4M shared tokens** with copy-on-write prefix sharing).
   - **CUDA-graph-safe shared-prefix DSA (`NC_DSA_SHARED_PREFIX=1`):** Groups up to 4 query rows sharing `>= 8` immutable prefix pages to cut redundant `IndexPage` DRAM reads and prevent L2 thrashing at `128K–256K` concurrency.
   - **Dense causal `BQ=4` Flash-MQA prefill (`NC_DSA_DENSE_BQ4=1`):** 4 query rows share 1 double-buffered `BK=16` FP8 KV tile with `exp2f` base-2 online softmax and `L2::256B` prefetch (**`1.50×` faster** than 4-warp dense prefill, `cos = 0.99999993`).
5. **Hardware-Tuned Dual-Stream Overlap & Zero-Spill Fatbin**
   - **Dual-stream Shortcut MoE overlap** (`shortcut_moe_pos1` runs the 512-expert MXFP4 `768 ↔ 4096` routed MoE concurrently with GDP/Sparse-MQA + shared experts) with **`cudaStreamCreateWithPriority`** (`NC_STREAM_PRIO=1`: high-priority main stream, low-priority MoE stream).
   - **Fused cross-block 3-stream wide residual** write + dual read + RMSNorm.
   - **`cp.async.cg.shared.global.L2::256B` / `L2::128B`** cache-fetch hints across MoE weights, `W2StripeK32`, FP8 KV, and `IndexPage` loads.
   - **Native Pixtral 30-layer Vision Encoder** (`vision_kernels.cu`) + POSIX shared-memory image ring (`src/shm_ring.c`) for zero-copy multimodal serving.
   - **Lightweight multiprocess OpenAI HTTP frontend** (`server/http_server.py`) with `SO_REUSEPORT`, `TCP_NODELAY`, SSE streaming, and the official `mistral_common` Tekken tokenizer (no PyTorch/vLLM/SGLang deps).
   - Automatic `POSIX_FADV_DONTNEED` OS page-cache eviction on load (critical for DGX Spark unified memory).
   - Compiles cleanly with **`0` warnings, `0` stack frames, and `0` register spills** across both `sm_120a` and `sm_121a`.

---

## Verified GB10 (`SM121`) Performance

Default via `./start.sh` on DGX Spark: **Track B prefill** (MXFP8 cuBLASLt dense GEMMs + QMMA MoE) with 8-bit MXFP8 weights (`gdp=mxfp8, trunk=mxfp8, lm_head=mxfp8`, `mtp=3`, `slots=32`, `ctx=1048576`, `kv_paged=true`, **`55.18 GiB`** GPU weights, **`33 / 33` kernel tests passing**):

| Workload | Throughput / Latency | Notes |
|---|---|---|
| **Decode `C=1`** | **`71.0 – 79.2 tok/s`** | `STEP_PROF: 32.67 ms/step` |
| **Decode `C=4`** | **`141.3 – 156.9 agg tok/s`** | `155.3–156.4 sum tok/s` |
| **Decode `C=16`** | **`232.1 agg tok/s`** | `247.4–251.4 sum tok/s` |
| **Decode `C=28`** | **`273.0 agg tok/s`** | `NC_PARTIAL_SPEC_MAX_B=28` |
| **Decode `C=32`** | **`287.4 – 291.0 agg tok/s`** | `300.35 agg` with opt-in `INT4-g32` trunk |
| **Track B Prefill (default via `./start.sh` on DGX Spark)** | **`4,272 tok/s` @ `64K`** | `NC_DENSE_PREFILL_MX8=15 NC_MOE_PREFILL_QMMA=1` (opt-out: set both `0`) |
| **Track A Prefill (strict, opt-out)** | **`3,430 – 3,500 tok/s`** | Engine default; launcher opt-out: `NC_DENSE_PREFILL_MX8=0 NC_MOE_PREFILL_QMMA=0`; `256K` Needle **PASS** (`73.66s` TTFT) |
| **Dense Causal MQA (`T=2048`, 8L)** | **`10.05 ms` (`1.50×`)** | `BQ=4` + `L2::256B` + `exp2f` (vs `15.08 ms` legacy) |
| **Decode MQA Split-K (`B=16..32`)** | **`0.0767 ms/layer` (`-8.4%`)** | `L2::256B` + `exp2f` (vs `0.0837 ms`) |
| **Measured Restart (`ctx=524288`, `slots=8`)** | **`17m 10s`** (`1,030s`) on RTX Spark N1X; **`~79–83s`** reported on DGX Spark GB10 (`NC_KV_POOL_PAGES=8192`) | `86.79 GiB` resident GPU mem with strict Track A; `81.00 GiB` with Track B prefill (`5.95 GiB` BF16 shadows drop to `0.02 GiB`; `55.18 GiB` weights, `23.20 GiB` paged FP8 KV+Idx pool / `4,194,304` tok) |

### sparkDash live benchmarks (`ctx=524288`, `slots=8`)

**Decode** (Prose, `temperature=1`, thinking on):

| Concurrency | Aggregate | Per-stream | TTFT |
|---|---:|---:|---:|
| **`×1`** | **`72.3 tok/s`** | `72.3 tok/s` | `47 ms` |
| **`×2`** | **`109.8 tok/s`** | `55.4 tok/s` | `80 ms` |
| **`×4`** | **`162.6 tok/s`** | `42.5 tok/s` | `273 ms` |
| **`×8`** | **`281.4 tok/s`** | `37.3 tok/s` | `309 ms` |

**Prefill**:

| Context | Throughput | TTFT | Prompt tokens |
|---|---:|---:|---:|
| **`4k`** | **`3,901.7 tok/s`** | `1.27 s` | `4,126` |
| **`8k`** | **`3,700.3 tok/s`** | `2.44 s` | `8,223` |
| **`16k`** | **`3,596.8 tok/s`** | `4.78 s` | `16,414` |
| **`32k`** | **`3,556.4 tok/s`** | `9.44 s` | `32,798` |
| **`64k`** | **`3,512.0 tok/s`** | `18.89 s` | `65,567` |
| **`128k`** | **`3,494.1 tok/s`** | `37.74 s` | `131,102` |
| **`256k`** | **`3,440.1 tok/s`** | `76.43 s` | `262,172` |

*The sparkDash prefill table above was measured with strict Track A; Track B prefill (launcher default on DGX Spark) is ~22% faster on GB10 (4,270–4,520 tok/s across 2K–64K prompts vs 3,040–3,520 tok/s for Track A).*

*Track B prefill quantizes prefill activations to MXFP8 and runs the routed MoE via native QMMA (`E4M3 × E2M1`) instead of the bitwise-exact BF16 shadow path. On a 26-task greedy QA/needle suite both tracks scored 26/26 with identical answers, while open-ended greedy generations are not bit-identical to Track A. Set `NC_DENSE_PREFILL_MX8=0 NC_MOE_PREFILL_QMMA=0` to restore strict Track A. The engine/CLI default remains strict Track A (`33 / 33` kernel tests unchanged).*

*Trade-offs worth noting:* `nemochonk-engine` is intentionally **single-GPU** and **model-specific** (multi-GPU TP/EP and general multi-model serving are out of scope). Initial cold startup performs on-the-fly quantization and `W2StripeK32` repacking from safetensors (~17 min measured on RTX Spark N1X / SM121), which takes longer than pre-quantized checkpoint formats.

---

## Build

```bash
# Build dual-architecture fatbin for BOTH RTX PRO 6000 (sm_120a) and DGX Spark (sm_121a):
make -j$(nproc)

# Or build for a single GPU target:
make -j$(nproc) TARGET=spark     # DGX Spark (GB10, sm_121a)
make -j$(nproc) TARGET=pro6000   # RTX PRO 6000 Blackwell (sm_120a)

# Run host tests, then GPU numerical parity & microbenchmark suite (33/33 suites, < 200 MiB VRAM):
make test
```

## Quick Start

```bash
# 0. Install lightweight Python frontend deps into .venv (numpy, pillow, mistral-common[opencv], huggingface_hub)
#    (Works on both DGX Spark Linux and Windows RTX Spark WSL2; or install system python3-numpy manually.)
./scripts/setup_wsl.sh

# 1. Download checkpoint (~59 GiB; includes low-RAM safety guard for DGX Spark)
./scripts/download_model.sh ~/models/hf/NemoChonk-Nano-95B-A7B-Preview

# 2. (Optional, auto-run by start.sh) Build the PCA MTP draft head sidecar
#    Requires numpy (included in .venv above, or: sudo apt install -y python3-numpy)
.venv/bin/python scripts/build_pca_head.py \
  --model-dir ~/models/hf/NemoChonk-Nano-95B-A7B-Preview \
  --out ~/models/hf/NemoChonk-Nano-95B-A7B-Preview/nc_pca256.bin \
  --rank 256

# 3. Launch engine daemon + OpenAI HTTP server (keyless 0.0.0.0:8888 by default)
./start.sh

# Check status / preview animated banner / dry-run / stop services
./start.sh status
./start.sh banner
DRY_RUN=1 ./start.sh
./stop.sh
```

## Windows RTX Spark (`start.bat`)

NVIDIA **RTX Spark** uses the same Blackwell `SM121` chip as DGX Spark, running Windows. Because `nemochonk_engine` uses Linux/POSIX APIs (`epoll`, `AF_UNIX`, `shm_open`, `mmap`, `posix_fadvise`), [`start.bat`](start.bat) runs the full native CUDA 13 engine end-to-end inside **WSL2 (Ubuntu)** with direct GPU pass-through.

### Prerequisites
1. **NVIDIA RTX Spark Windows driver** with WSL2 CUDA support enabled.
2. **WSL2 Ubuntu** (from Administrator PowerShell, then reboot):
   ```powershell
   wsl --install -d Ubuntu
   ```
3. **WSL2 unified memory budget** — NemoChonk-Nano needs ~90+ GiB. If WSL2 reports less, add `%USERPROFILE%\.wslconfig` and run `wsl --shutdown`:
   ```ini
   [wsl2]
   memory=116GB
   ```

### Usage
```bat
REM First run checks GPU/CUDA, installs OS + Python deps (.venv),
REM downloads NemoChonk-Nano (~59 GiB), builds the engine + PCA-256 head,
REM and starts serving on http://0.0.0.0:8888
start.bat

REM Optional: auto-install CUDA Toolkit inside WSL2 Ubuntu if nvcc is missing
set AUTO_INSTALL_CUDA=1 && start.bat

REM Management commands
start.bat status
start.bat banner
start.bat restart
start.bat stop
set DRY_RUN=1 && start.bat
```

### LAN Access on Windows
`start.bat` binds to `0.0.0.0:8888` inside WSL2. Under default WSL2 NAT mode, Windows Firewall alone does **not** forward LAN traffic to WSL2 — pick one option:

1. **Recommended (mirrored networking):** add to `%USERPROFILE%\.wslconfig`, then run `wsl --shutdown`:
   ```ini
   [wsl2]
   networkingMode=mirrored
   ```
2. **Or NAT port forwarding** (Administrator PowerShell):
   ```powershell
   netsh interface portproxy add v4tov4 listenport=8888 listenaddress=0.0.0.0 connectport=8888 connectaddress=<WSL_IP>
   ```

Then allow inbound TCP `8888` through Windows Firewall (Administrator PowerShell):
```powershell
New-NetFirewallRule -DisplayName "NemoChonk 8888" -Direction Inbound -Protocol TCP -LocalPort 8888 -Action Allow
```

*Overrides work via `set KEY=VALUE` before `start.bat` (e.g. `WSL_DISTRO`, `PORT`, `MAX_SEQ_LEN`, `MAX_SLOTS`, `GDP_QUANT`, `TRUNK_QUANT`, `MTP_STEPS`, `HF_TOKEN`, `DRY_RUN=1`, `NO_ANIM=1`, `NO_COLOR=1`) or persistently in `scripts/local.sh` / `.env`.*

### Common Runtime Overrides

| Env Flag | Default | Purpose |
|---|---|---|
| `GDP_QUANT` / `TRUNK_QUANT` / `LM_HEAD_QUANT` | `mxfp8` | `bf16` \| `mxfp8` \| `mxfp4` (`GDP_QUANT=mxfp4` / `TRUNK_QUANT=mxfp4`: keep MXFP8 weights for prefill, add MXFP4 copies for decode up to 32 rows; opt-in `int4_g32` trunk for max decode) |
| `MODEL_NAME` | `NemoChonk-Nano` | Exposed model ID in `/v1/models`, responses, and `/metrics` (CLI: `--model-name` or vLLM-style `--served-model-name`) |
| `MAX_SEQ_LEN` / `MAX_SLOTS` | `524288` / `8` | Max context length & concurrent slots (override in `scripts/local.sh` or `.env`) |
| `HOST` / `PORT` | `0.0.0.0` / `8888` | HTTP bind host & port (keyless by default) |
| `API_KEY` | *(unset)* | Optional opt-in Bearer token for `/v1/*` endpoints (keyless when unset) |
| `NC_ALLOW_LOCAL_IMAGES` | `0` | Opt-in to allow local filesystem image paths in `image_url` |
| `NC_ALLOW_REMOTE_IMAGES` | `1` | Allow fetching `http://`/`https://` URLs in `image_url` (`0` to disable) |
| `NC_THINKING_BUDGET` | `0` | Most reasoning tokens a reply may think before `[/THINK]` is inserted and it answers (`0`: no limit). A request's `thinking_budget` field overrides it |
| `NC_DEFAULT_MAX_TOKENS` / `NC_MAX_OUTPUT_TOKENS` | *(unset)* | Reply cap for requests that send no `max_tokens` (CLI: `--max-output-tokens`; unset: the rest of the context window) |
| `NC_DEFAULT_REASONING_EFFORT` | `high` | Default reasoning effort when omitted (`low`, `high`, `max`, or `none`) |
| `NC_DIRECT_PREFIX_CACHE` | `1` | Snapshot the hybrid prefix before transient `[THINK][/THINK]` direct-answer markers (`0` to disable) |
| `NC_IPC_TIMEOUT` | `600` | Socket read timeout (seconds) for non-keepalive IPC requests |
| `NC_W2_KMAJOR` | `1` | Single-copy `W2StripeK32` sparse ReLU² MoE W2 |
| `NC_DSA_SHARED_PREFIX` | `1` | CUDA-graph-safe 4-query shared-prefix DSA scorer |
| `NC_DSA_DENSE_BQ4` | `1` | Dense causal `BQ=4` Flash-MQA prefill (`exp2f`, `L2::256B`) |
| `NC_DENSE_PREFILL_MX8` | `15` via `start.sh` on DGX Spark; engine default `0` | Track B dense prefill mask (bits: `1` FFN, `2` SMQA, `4` GDP `wo`, `8` GDP `wqkv_gate`); `0` = strict Track A |
| `NC_MOE_PREFILL_QMMA` | `1` via `start.sh` on DGX Spark; engine default `0` | Track B QMMA.SF (`E4M3 × E2M1`) MoE prefill; `0` = BF16 TC |
| `NC_DRAFT_TEMP_SCALE` | `0.92` | MTP draft sampling temperature scale (exact target distribution preserved; `0.80` reported +7–10% `C=1` decode on DGX Spark GB10 in #10) |
| `NC_LONG_COPY` | `7` | Copied drafts per step after a 12-token match, with one decoding session (`0` = at most 3) |
| `NC_STREAM_PRIO` | `1` | High-priority main stream / low-priority MoE stream |
| `NC_PARTIAL_SPEC_MAX_B` | `28` | Max concurrency for partial speculative drafting (`R <= 32`) |

## Query Example

```bash
curl http://localhost:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "NemoChonk-Nano",
    "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
    "reasoning_effort": "high",
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "stream": true
  }'
```

---

## Direct answers (experimental)

On `/v1/chat/completions`, pass either `"reasoning_effort": "none"` or
`"chat_template_kwargs": {"enable_thinking": false}`. Either setting requests
a direct answer, even if the other field requests thinking. Omit both to
keep the default (high). Low, high and max are the native effort levels.

For ordinary chat and automatic tools, the server encodes low effort and
prefills the two native Tekken v15 tokens `[THINK][/THINK]` at the start of
the assistant reply. These count as prompt tokens. Required and named tool
calls keep their existing constrained headers. This requires the official
tokenizer. The direct answer itself works with the existing engine.

This is a prompt hint. The model can still generate a new reasoning block,
show its work in the answer or lose accuracy. The server keeps any generated
reasoning visible to the client. Previously, `"none"` fell back to high,
including for clients that send it automatically on background requests.

### Caching direct answers

Rebuild the engine and restart both services to reuse the part of a direct
chat prompt before the empty thinking block. The next request omits that
block when serializing the assistant reply. For text-only chat with paged
KV, the server asks the engine to snapshot the real state just before the
two markers. The model still receives both. Exact prompt retries can also
hit the cache. For direct answers this replaces saving the generated tail,
which usually cannot match re-encoded chat history.

An extra prefill step may cost time on cold requests, reduce batching or
change sampled output. Cache entries are shared and can be evicted. To
disable this optimization while keeping direct answers, set
`NC_DIRECT_PREFIX_CACHE=0` for the HTTP service and restart it.

For the native regression test use an idle, isolated paged-KV engine with
at least two slots, 16 prefix entries, 8192 context tokens and MTP enabled.
Omit `--expect-mtp` if MTP is disabled.

```sh
python3 tests/direct_cache_test.py --socket "$TEST_SOCKET" --expect-mtp
```

## Required and named function calls

Rebuild the engine and restart the HTTP server together. The official Tekken
v15 tokenizer supplies token IDs for the function names and control markers.
Provide 1 to 128 function tools with distinct names and one of these options.

- `"tool_choice": "required"` lets the model choose one declared function.
- `"tool_choice": {"type":"function","function":{"name":"calculator"}}` limits the choice to that function.

Named requests expose only the requested function definition to the model.
Changing this selection can reduce prompt cache reuse across turns.

The engine masks the next token through the function name and argument marker.
The header counts toward the completion budget and starts immediately, skipping
free-form reasoning. Speculative decoding resumes for arguments. The server
checks that arguments form a complete JSON object. Validate them against the
function schema before execution. Strict function schemas in forced mode
and JSON response formats return HTTP 400. `tool_choice: "none"` keeps the
tools in the prompt and ends the reply at a call.

Forced streams wait for the full call before emitting the tool delta, finish
event with usage and `[DONE]`. Invalid or truncated calls return HTTP 502
before any tool delta is sent. Ordinary automatic streaming stays incremental.

Run the host tests without a GPU from the repository root.

```sh
make test-host
python3 -m unittest discover -s tests -p 'test_*.py'
```

`tests/test_conversations.py` encodes prompts with the real Tekken v15 tokenizer, so it reads `tekken.json` from
`MODEL_DIR` (default: `DEFAULT_MODEL_DIR` in `scripts/config.sh`) and skips when the file is missing.

## Credits

- **Engine & launcher:** created by **[MiaAI-Lab](https://github.com/MiaAI-Lab)** (`nemochonk-engine`, custom SM120/SM121 CUDA kernels, speculative PCA draft head, paged FP8 DSA stack, serving runtime, and DGX/RTX Spark launchers).
- **Model & tokenizer:** **[Mistral AI](https://mistral.ai/)** for [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and `mistral_common` (downloaded/installed at runtime, subject to their respective licenses).
- **Inspiration:** thanks to **Ash Hart / [TensorFold](https://github.com/ashhart/TensorFold)** for the roofline multi-stream draft-depth allocator idea referenced in `src/engine.cu`.

## License

Code in this repository is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE). Model weights and third-party runtime packages are governed by their own licenses.
