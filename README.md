# polystrata-rs

English | [中文](README_ZH.md)

A single-binary Rust rewrite of [`polystrata-go`](https://github.com/zerodegress/polystrata-go): an OpenAI-compatible local HTTP/SSE server and LocalAI gRPC backend that reads tokenizer metadata directly from GGUF v3 files and drives a resident `strata-poly` engine over stdin/stdout. No Python runtime is required.

## Features

- **Single binary, minimal `unsafe`**: Zero runtime dependencies beyond the `strata-poly` engine binary (and optional vision encoder). The library uses `#![deny(unsafe_code)]` (only `fcntl(F_SETFD, 0)` in `profile_lock.rs` `pre_exec` inherits `profile.lock` into the engine child); the binary stays `#![forbid(unsafe_code)]`.
- **OpenAI-compatible HTTP API**: Supports `/v1/models`, `/v1/chat/completions` (streaming SSE and non-streaming), `/tokenize`, `/detokenize`, `/health`, and `/stats`.
- **LocalAI gRPC backend**: Implements the `backend.proto` `Backend` service (`Health`, `Status`, `LoadModel`, `Free`, `Predict`, `PredictStream`, `TokenizeString`, `Detokenize`).
- **Native GGUF v3 & BPE tokenizer**: Streams GGUF metadata (skipping tensor data) with a contiguous string arena and non-backtracking GPT-2 byte-level BPE for supported model families:
  - **Qwen4** (`qwen4exp`, `gpt2`, pre-tokenizer `qwen4`)
  - **Inkling2** (`inkling2` / `inkling2_loop`, `gpt2`, pre-tokenizer `inkling2`)
- **Reasoning, tools, and vision**:
  - `reasoning_effort` (`off`, `low`, `high`, `xhigh`) with separate `thinking` / `non_thinking` default sampling profiles.
  - OpenAI Function Calling (`tools`, `tool_choice`, `parallel_tool_calls`) for both Qwen XML/JSON tool blocks and Inkling native tool blocks.
  - Multimodal `image_url` (base64 / `data:image/...;base64,...`) via an on-demand vision encoder subprocess with automatic idle reclamation.
- **Managed optimization & adaptive draft vocabulary**: Automatically discovers and validates `expert-profile.txt` and `draft-vocab.bin` sidecars, coordinates concurrent wrappers with `profile.lock`, and optionally tracks token frequencies (`adaptive_vocab`) to build adaptive draft vocabularies.
- **Resilient engine supervision**: Fixed-capacity admission queue (`17` = 1 active + 16 waiting), progress timeouts, graceful `STOP` cancellation with forced-kill fallback, and automatic restart (up to 3 retries with exponential backoff) on unexpected engine exit.

## Prerequisites

- **Rust toolchain** (Edition 2021, `cargo` / `rustc`)
- **Protocol Buffers compiler** (`protoc`), required at build time to compile `internal/backend/backend.proto`
- **`strata-poly`** engine binary and a supported GGUF model (plus a vision encoder and `mmproj` file if using image inputs)

Engine and vision stdin/stdout protocols are verified against PolyStrata v0.2.20-poly.20.

## Quick Start

### 1. Build

```sh
cargo build --release
```

The compiled binary is at `target/release/polystrata-rs`.

### 2. Configure

Copy `config.example.json` to `config.json` and update the engine executable and model paths:

```sh
cp config.example.json config.json
```

Validate the configuration and verify that the GGUF tokenizer loads cleanly:

```sh
./target/release/polystrata-rs -config config.json -check-config
```

### 3. Run HTTP Server

```sh
./target/release/polystrata-rs -config config.json
```

Verify health, loaded model, and chat completions:

```sh
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-local",
    "messages": [{"role": "user", "content": "Hello!"}],
    "reasoning_effort": "low"
  }'
```

### 4. Run LocalAI gRPC Backend

Pass a loopback address via `-addr` (or `--addr`):

```sh
./target/release/polystrata-rs -config config.json -addr 127.0.0.1:50051
```

In LocalAI mode, `model_id` and `tokenizer_gguf` / `--model` may be omitted in `config.json` because LocalAI supplies them dynamically in `LoadModel`.

## CLI Reference

Both single-dash (`-flag`) and double-dash (`--flag`) forms are accepted for Go CLI compatibility:

| Flag | Default | Description |
|---|---|---|
| `-config`, `--config <PATH>` | `config.json` | Path to JSON service configuration file (max 1 MiB, unknown fields rejected). |
| `-check-config`, `--check-config` | `false` | Validate configuration, read GGUF tokenizer metadata, print summary, and exit. |
| `-addr`, `--addr <HOST:PORT>` | *(empty)* | Start LocalAI gRPC backend on a loopback address instead of the HTTP server. |

> Both HTTP `listen` and gRPC `-addr` are strictly restricted to loopback IP addresses (e.g., `127.0.0.1:8080`, `[::1]:50051`).

## Configuration Reference

`config.json` must contain a single JSON object; unknown fields are rejected.

```json
{
  "model_id": "qwen4-local",
  "listen": "127.0.0.1:8080",
  "tokenizer_gguf": "",
  "data_dir": "",
  "adaptive_vocab": false,
  "max_tokens": 65536,
  "max_request_bytes": 8388608,
  "startup_timeout_seconds": 180,
  "progress_timeout_seconds": 300,
  "default_sampling": {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40,
    "min_p": 0.05,
    "thinking": {
      "temperature": 0.6,
      "top_p": 0.95
    },
    "non_thinking": {
      "temperature": 0.7,
      "top_p": 0.8
    }
  },
  "default_penalties": {
    "repeat_penalty": 1.05,
    "frequency_penalty": 0.0,
    "penalty_last_n": 64
  },
  "engine": {
    "executable": "/path/to/strata-poly",
    "cwd": ".",
    "args": [
      "--model", "/path/to/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
      "--max-context", "4096"
    ]
  },
  "vision": {
    "executable": "/path/to/vision-encoder",
    "mmproj": "/path/to/mmproj.gguf",
    "args": [],
    "limit_images": 4
  }
}
```

### Key Fields

| Field | Default | Notes |
|---|---|---|
| `model_id` | *(required in HTTP mode)* | Exposed model identifier in `/v1/models`, `/stats`, and `/v1/chat/completions`. Optional in LocalAI gRPC mode. |
| `listen` | `127.0.0.1:8080` | Loopback `host:port` for the HTTP server. |
| `tokenizer_gguf` | *(inferred from `--model`)* | GGUF file used to load tokenizer metadata; defaults to the last `--model PATH` in `engine.args`. |
| `data_dir` | *(see below)* | Managed optimization state directory. Set to `"-"` to disable managed optimization. |
| `adaptive_vocab` | `false` | Enables token-frequency histogram collection and adaptive `draft-vocab.bin` generation. |
| `max_tokens` | `0` (`65536`) | Default generation token cap when omitted in a request (`0` means `65536`). |
| `max_request_bytes` | `0` (`8388608`) | Maximum HTTP request body / gRPC decoding message size in bytes (`0` means 8 MiB). |
| `startup_timeout_seconds` | `0` (`1800`) | Engine startup timeout in seconds (`0` becomes `1800`; valid range `1..=86400`). |
| `progress_timeout_seconds` | `0` (`300`) | Stall timeout in seconds when no prefill/token progress is reported (`0` means `300`; valid range `0..=86400`). |
| `default_sampling` | *(none)* | Default sampling parameters (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`, `penalty_last_n`) with optional `thinking` and `non_thinking` sub-profiles (non-nested). |
| `default_penalties` | *(none)* | Default penalty parameters (`repeat_penalty`, `frequency_penalty`, `penalty_last_n`). Applied for fields not already set by the request or `default_sampling`. |
| `engine.executable` | *(required)* | Path or `PATH` binary name for `strata-poly`. `--serve` is automatically appended if not already present in `engine.args`. |
| `engine.cwd` | config directory | Working directory for the engine subprocess. |
| `engine.args` | `[]` | Arguments passed to `strata-poly`. |
| `vision.executable` | *(none)* | Vision encoder executable invoked as `<executable> --mmproj <mmproj> <args...>`. |
| `vision.mmproj` | *(none)* | Multimodal projector file path. |
| `vision.args` | `[]` | Extra arguments passed to the vision encoder. |
| `vision.limit_images` | `0` (unlimited) | Maximum images allowed per request (`0` disables the count cap). |

### Relative Path Resolution

- `data_dir`, `engine.cwd`, and `tokenizer_gguf` resolve relative to the directory containing `config.json`.
- `engine.executable` (when containing `/` or `\`), `vision.executable` (when containing a path separator), `vision.mmproj`, and `--model` / `--shard` / `--ple-gguf` / `--loop-adapter` paths in `engine.args` resolve relative to `engine.cwd`.

### Environment Variables

| Variable | Purpose |
|---|---|
| `POLYSTRATA_DATA_DIR` | Overrides the managed optimization directory when `config.data_dir` is empty. |
| `LOCALAI_DATA_PATH` | Fallback base directory (`<LOCALAI_DATA_PATH>/polystrata-data`, or `"-"` to disable). |
| `XDG_STATE_HOME` | Fallback state directory (`$XDG_STATE_HOME/polystrata-go`, or `$HOME/.local/state/polystrata-go`). |
| `RUST_LOG` | Tracing log filter for stderr logs (defaults to `info`). |
| `POLYSTRATA_TEST_GGUF` | Optional path to a real Qwen4 GGUF shard for running the optional tokenizer integration test. |

## HTTP API

All endpoints return JSON (`Content-Type: application/json`), except streaming chat completions which return Server-Sent Events (`Content-Type: text/event-stream`). Error responses follow `{"error": {"message": "...", "type": "..."}}`.

| Method & Path | Description |
|---|---|
| `GET /health` | Returns `{"status":"ok","context_size":<N>}` when healthy, or `503` (`engine_unavailable`). |
| `GET /stats` | Returns `{"model":"...","last_completion":{...}}` with metrics from the most recent completed generation (prefill/decode throughput, MTP draft acceptance, expert cache stats, etc.). |
| `GET /v1/models` | OpenAI-compatible model list containing the configured `model_id` (`owned_by: "local"`). |
| `POST /v1/chat/completions` | Chat completions (plain JSON or `stream: true` SSE). Supports `reasoning_effort` (`off`/`low`/`high`/`xhigh`), `tools`, `tool_choice`, `parallel_tool_calls`, `stream_options.include_usage`, `stop` (up to 4 sequences), `logit_bias`, sampling/penalty params, and `image_url` parts. |
| `POST /tokenize` | Request `{"content":"..."}` → Response `{"tokens":[...],"count":N}`. |
| `POST /detokenize` | Request `{"tokens":[...]}` → Response `{"content":"..."}` (fails with `400` on out-of-range IDs or incomplete UTF-8). |

### Error Status Codes

- `400 Bad Request` (`invalid_request_error`): malformed JSON, unknown fields, body size limit exceeded, invalid parameters, prompt exceeding context window, or invalid image input.
- `429 Too Many Requests` (`engine_error`): admission queue is full (capacity 17: 1 running + 16 waiting).
- `502 Bad Gateway` (`engine_error`): engine protocol or execution failure.
- `503 Service Unavailable` (`engine_error` / `engine_unavailable`): engine unhealthy or service shutting down.
- `504 Gateway Timeout` (`engine_error`): generation exceeded `progress_timeout_seconds` (if SSE has already started, emitted as an SSE error event without `[DONE]`).

## LocalAI gRPC Backend

Implemented RPCs from `internal/backend/backend.proto`:

- `Health` (`OK`), `Status` (`UNINITIALIZED` / `READY` / `BUSY` / `ERROR`), `LoadModel`, `Free`
- `Predict`, `PredictStream` (emits incremental `ChatDeltas` and final token counts)
- `TokenizeString`, `Detokenize`

Common `ModelOptions.Options` entries (`key:value` or `key=value`):

- **Model selection & family**: `model-dir` / `model-path` / `gguf-dir`, `family` (`qwen4` / `inkling`), `size` / `quant`
- **Vision**: `mmproj`, `vision` (`on`/`off`)
- **Engine tuning & pass-through**: `data-dir`, `inkling-small-card` / `small-card`, `engine-arg` (`--flag` or `--flag=value`, including repeated `--shard=...`), `basinkv`, `ple-direct`, `vram-pool`, `draft-head-q4`, `no-draft`, `stage-ring`, `context` / `context-size` / `max-context`, `threads`, `kv`, `ple-gguf`, `basinkv-index`, `basinkv-kv-quant`, `vram-reserve-mib`, `ram-experts-mib`, `window`, `draft-vocab-file`, `tail-skip`, `defer-rank`, `expert-profile`, `prompt-batch`, `stage-ahead`, `stage-mib`, `prompt-cache`

Unsupported `PredictOptions` (`grammar`, `audios`, `videos`, `logprobs`, `top_logprobs`, `ignore_eos`) are explicitly rejected with `InvalidArgument`; prompt-cache fields are ignored to match `polystrata-go`.

## Managed Optimization & Adaptive Draft Vocab

Unless disabled (`data_dir: "-"`), `polystrata-rs` computes a SHA-256 model fingerprint across the model GGUF, its shards, and auxiliary files (`--ple-gguf`, `--loop-adapter`), storing per-model state under:

```text
<data_dir>/v1/models/<model-fingerprint>/
  ├── profile.lock
  ├── expert-profile.txt
  ├── draft-vocab.bin
  └── token-frequency-v1-<tokenizer-fingerprint>.bin
<data_dir>/v1/tokenizers/<tokenizer-fingerprint>/
  └── draft-vocab-base-v1.bin
```

- Sidecar files next to the model (`<model-stem>.expert-profile.txt`, `<model-stem>.draft_vocab.bin`, or directory-level equivalents when unambiguous) are validated and atomically imported.
- Managed `draft-vocab.bin` discovery is skipped when `--dmtp` or `--draft-screen` appears in `engine.args`, when `STRATA_POLY_DMTP_DIR` is non-empty, or when `STRATA_POLY_DRAFT_SCREEN` is truthy (`1`/`on`/`true`/`yes`, case-insensitive).
- `profile.lock` prevents conflicting writes across concurrent wrapper instances; if already held, the secondary instance logs a warning and runs without managed optimization flags.
- When `adaptive_vocab` is enabled, non-control token frequencies from completed, non-canceled requests are flushed every 30 seconds and on graceful shutdown, rebuilding `draft-vocab.bin` once sufficient observations accumulate.

## Development & Testing

Run formatting, lints, and the full test suite:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Run the optional real-GGUF tokenizer test against a local Qwen4 shard:

```sh
POLYSTRATA_TEST_GGUF=/path/to/first-qwen4-shard.gguf \
  cargo test --test tokenizer_tests test_qwen4_gguf_optional
```

## Documentation & License

- Technical architecture, wire protocols, and binary disk formats: [`DESIGN.md`](DESIGN.md)
- Bundled draft vocabulary seed and upstream MIT license notice: [`assets/README.md`](assets/README.md), [`assets/PolyStrata-LICENSE`](assets/PolyStrata-LICENSE)
