# Docker

Runs NemoChonk Nano (`nemochonk_engine` + `server/http_server.py`) in one container. Same config as `scripts/start.sh`; weights stay on the host.

Needs: NVIDIA driver with CUDA 13 support, Docker + NVIDIA Container Toolkit.

## Quickstart

```bash
./docker/start.sh download   # ~59 GiB into MODEL_DIR (skip if already downloaded)
./docker/start.sh            # builds the image if missing, starts, waits for /health
./docker/start.sh logs       # follow logs (cold start quantizes weights, ~17 min)
./docker/start.sh status
./docker/start.sh restart
./docker/stop.sh
./docker/start.sh build      # (re)build the image
DRY_RUN=1 ./docker/start.sh  # print the docker commands only
```

## Build args

| arg | default | values |
|---|---|---|
| `CUDA_VERSION` | `13.3.1` | `nvidia/cuda:<v>-{devel,runtime}-ubuntu24.04` (13.3.1 published for amd64 + arm64) |
| `TARGET` | `both` (start.sh: `spark` on aarch64, `pro6000` on x86_64) | `spark` (GB10, sm_121a), `pro6000` (sm_120a), `both` |

Manual build from repo root: `docker build -f docker/Dockerfile --build-arg TARGET=spark -t nemochonk-nano:spark .`

## Config

Precedence as `scripts/config.sh`: exported env > `scripts/local.sh` > `.env` > defaults.

| var | default | |
|---|---|---|
| `MODEL_DIR` | HF cache snapshot, else `~/models/hf/NemoChonk-Nano-95B-A7B-Preview` | bind-mounted at the same path |
| `HOST` / `PORT` | `0.0.0.0` / `8888` | host networking |
| `GDP_QUANT` `TRUNK_QUANT` `LM_HEAD_QUANT` | `mxfp8` | |
| `MAX_SEQ_LEN` `MAX_SLOTS` `MTP_STEPS` `HTTP_WORKERS` | `524288` `8` `3` `4` | |
| `ENGINE_TIMEOUT` `HTTP_TIMEOUT` `SMOKE_TEST` | `1800` `30` `1` | |
| `HF_TOKEN` `AUTO_DOWNLOAD` `API_KEY` | unset | `AUTO_DOWNLOAD=1` downloads on start if missing |
| `NC_*` | unset | all engine knobs (e.g. `NC_KV_POOL_PAGES`) are forwarded |
| `IMAGE` `CONTAINER_NAME` | `nemochonk-nano:$TARGET` `nemochonk-nano` | |
| `IPC_MODE` `SHM_SIZE` | `private` `256m` | see below |
| `SOCK_PATH` | `/tmp/nemochonk_engine.sock` (`/tmp/$CONTAINER_NAME.sock` with `IPC_MODE=host`) | engine socket; names the `/dev/shm` ring |
| `CONTAINER_USER` | `$(id -u):$(id -g)` | `--user` for serve and download, so files on the bind mount are yours; `root` runs as root, empty omits `--user` |

## Shared memory

The image ring (`include/nc_shm_ring.h`) is 4096 + 3 × 28,463,104 B ≈ 81.4 MiB in `/dev/shm`, above Docker's 64 MiB default. By default (`IPC_MODE=private`) the container gets its own `/dev/shm` sized by `--shm-size $SHM_SIZE`, so it cannot collide with a host instance or another container. `IPC_MODE=host` shares the host `/dev/shm` (no size flag); the ring name `/nc_imgring_<hash>` is derived from `SOCK_PATH`, so the stock socket path is then scoped to `/tmp/$CONTAINER_NAME.sock` (an explicitly set `SOCK_PATH` is kept). Use a distinct `CONTAINER_NAME` per container.

On stop the entrypoint terminates engine and HTTP server and removes the socket and its own ring object only.
