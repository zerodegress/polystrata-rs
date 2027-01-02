# polystrata-rs

[English](README.md) | 中文

[`polystrata-go`](https://github.com/zerodegress/polystrata-go) 的单二进制 Rust 重写：提供 OpenAI 兼容的本地 HTTP/SSE 服务与 LocalAI gRPC 后端，直接从 GGUF v3 文件流式读取分词器元数据，并通过 stdin/stdout 驱动常驻 `strata-poly` 推理引擎。无需 Python 运行时。

## 核心特性

- **单二进制、极小 `unsafe` 边界**：除 `strata-poly` 引擎二进制（以及可选的视觉编码器）外无额外运行时依赖。库 crate 使用 `#![deny(unsafe_code)]`（仅 `profile_lock.rs` 的 `pre_exec` 调用 `fcntl(F_SETFD, 0)` 将 `profile.lock` 继承给引擎子进程），二进制保持 `#![forbid(unsafe_code)]`。
- **OpenAI 兼容 HTTP API**：支持 `/v1/models`、`/v1/chat/completions`（流式 SSE 与非流式）、`/tokenize`、`/detokenize`、`/health` 与 `/stats`。
- **LocalAI gRPC 后端**：完整实现 `backend.proto` 的 `Backend` 服务（`Health`、`Status`、`LoadModel`、`Free`、`Predict`、`PredictStream`、`TokenizeString`、`Detokenize`）。
- **原生 GGUF v3 与 BPE 分词器**：跳过张量区流式解析 GGUF 元数据，采用连续内存字符串 arena 与无回溯 GPT-2 字节级 BPE，支持以下模型家族：
  - **Qwen4**（`qwen4exp`，`gpt2`，预分词 `qwen4`）
  - **Inkling2**（`inkling2` / `inkling2_loop`，`gpt2`，预分词 `inkling2`）
- **推理控制、工具调用与多模态视觉**：
  - 支持 `reasoning_effort`（`off` / `low` / `high` / `xhigh`），可独立配置 `thinking` 与 `non_thinking` 默认采样参数。
  - 支持 OpenAI Function Calling（`tools`、`tool_choice`、`parallel_tool_calls`），兼容 Qwen XML/JSON 与 Inkling 原生工具块。
  - 通过按需拉起的视觉编码器子进程支持 `image_url`（base64 / `data:image/...;base64,...`），空闲自动回收。
- **托管优化与自适应草稿词表**：自动发现并校验 `expert-profile.txt` 与 `draft-vocab.bin` sidecar，通过 `profile.lock` 协调并发实例，并支持开启 `adaptive_vocab` 统计词频以构建自适应草稿词表。
- **高可靠引擎托管**：固定容量准入队列（17 = 1 运行中 + 16 等待）、进度超时保护、客户端断开时发送 `STOP` 并在宽限超时后强杀回收，以及引擎异常退出自动重启（最多 3 次指数退避）。

## 环境要求

- **Rust 工具链**（Edition 2021，`cargo` / `rustc`）
- **Protocol Buffers 编译器**（`protoc`），构建阶段用于编译 `internal/backend/backend.proto`
- **`strata-poly`** 引擎可执行文件及受支持的 GGUF 模型（如需图像输入，还需视觉编码器及对应 `mmproj` 文件）

引擎与 Vision 的 stdin/stdout 协议已按 PolyStrata v0.2.20-poly.20 验证。

## 快速开始

### 1. 构建

```sh
cargo build --release
```

编译产物位于 `target/release/polystrata-rs`。

### 2. 配置与自检

复制示例配置 `config.example.json` 为 `config.json`，并填写引擎路径与模型路径：

```sh
cp config.example.json config.json
```

校验配置并测试从 GGUF 加载分词器：

```sh
./target/release/polystrata-rs -config config.json -check-config
```

### 3. 启动 HTTP 服务

```sh
./target/release/polystrata-rs -config config.json
```

验证健康检查、模型列表与对话补全：

```sh
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-local",
    "messages": [{"role": "user", "content": "你好！"}],
    "reasoning_effort": "low"
  }'
```

### 4. 启动 LocalAI gRPC 后端

通过 `-addr`（或 `--addr`）指定回环监听地址：

```sh
./target/release/polystrata-rs -config config.json -addr 127.0.0.1:50051
```

在 LocalAI 模式下，`config.json` 中可以省略 `model_id` 以及 `tokenizer_gguf` / `--model`，由 LocalAI 在调用 `LoadModel` 时动态传入。

## 命令行参数

为兼容 Go 版 CLI，同时支持单横线（`-flag`）和双横线（`--flag`）写法：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `-config`, `--config <PATH>` | `config.json` | JSON 配置文件路径（上限 1 MiB，严格拒绝未知字段）。 |
| `-check-config`, `--check-config` | `false` | 校验配置并读取 GGUF 分词器元数据，输出摘要后退出。 |
| `-addr`, `--addr <HOST:PORT>` | *(空)* | 在指定 loopback 地址启动 LocalAI gRPC 后端（而非 HTTP 服务）。 |

> HTTP 的 `listen` 与 gRPC 的 `-addr` 均强制限制为回环 IP 地址（例如 `127.0.0.1:8080`、`[::1]:50051`）。

## 配置说明

`config.json` 必须是单个 JSON 对象，未知字段会导致校验失败。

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

### 字段详解

| 字段 | 默认值 | 说明 |
|---|---|---|
| `model_id` | *(HTTP 模式必填)* | `/v1/models`、`/stats` 及 `/v1/chat/completions` 对外暴露的模型 ID；LocalAI gRPC 模式可省略。 |
| `listen` | `127.0.0.1:8080` | HTTP 服务监听地址，必须为 loopback IP 的 `host:port`。 |
| `tokenizer_gguf` | *(从 `--model` 推断)* | 读取分词器元数据的 GGUF 路径；留空时取 `engine.args` 中最后一组 `--model PATH`。 |
| `data_dir` | *(见下文环境变量)* | 托管优化状态目录；设为 `"-"` 可禁用托管优化。 |
| `adaptive_vocab` | `false` | 是否启用 token 频次直方图收集与自适应 `draft-vocab.bin` 构建。 |
| `max_tokens` | `0`（即 `65536`） | 请求未指定生成上限时的默认 token 上限（`0` 表示 `65536`）。 |
| `max_request_bytes` | `0`（即 `8388608`） | HTTP 请求体与 gRPC 最大接收消息字节数（`0` 表示 8 MiB）。 |
| `startup_timeout_seconds` | `0`（即 `1800`） | 引擎启动超时时间（秒，`0` 规范化为 `1800`，有效范围 `1..=86400`）。 |
| `progress_timeout_seconds` | `0`（即 `300`） | 推理无 prefill/token 进展时的卡死超时（秒，`0` 表示 `300`，有效范围 `0..=86400`）。 |
| `default_sampling` | *(无)* | 默认采样参数（`temperature`、`top_p`、`top_k`、`min_p`、`repeat_penalty`、`frequency_penalty`、`presence_penalty`、`penalty_last_n`），支持 `thinking` / `non_thinking` 子配置（不可再嵌套）。 |
| `default_penalties` | *(无)* | 默认惩罚参数（`repeat_penalty`、`frequency_penalty`、`penalty_last_n`），仅补齐请求与 `default_sampling` 未指定的项。 |
| `engine.executable` | *(必填)* | `strata-poly` 路径或 `PATH` 中的命令名；若 `engine.args` 未含 `--serve` 会自动追加。 |
| `engine.cwd` | 配置文件所在目录 | 引擎子进程的工作目录。 |
| `engine.args` | `[]` | 传给 `strata-poly` 的命令行参数列表。 |
| `vision.executable` | *(无)* | 视觉编码器可执行文件，启动命令为 `<executable> --mmproj <mmproj> <args...>`。 |
| `vision.mmproj` | *(无)* | 多模态投影器文件路径。 |
| `vision.args` | `[]` | 传给视觉编码器的附加参数。 |
| `vision.limit_images` | `0`（不限制） | 单次请求允许的最大图像数（`0` 表示不限制数量）。 |

### 相对路径解析规则

- `data_dir`、`engine.cwd`、`tokenizer_gguf` 相对于 `config.json` 所在目录解析。
- `engine.executable`（含 `/` 或 `\` 时）、`vision.executable`（含路径分隔符时）、`vision.mmproj` 以及 `engine.args` 中的 `--model` / `--shard` / `--ple-gguf` / `--loop-adapter` 路径，均相对于 `engine.cwd` 解析。

### 环境变量

| 环境变量 | 用途 |
|---|---|
| `POLYSTRATA_DATA_DIR` | 当 `config.data_dir` 为空时指定托管优化状态目录。 |
| `LOCALAI_DATA_PATH` | 备选状态根目录（使用 `<LOCALAI_DATA_PATH>/polystrata-data`，设为 `"-"` 则禁用）。 |
| `XDG_STATE_HOME` | 默认状态目录基础路径（`$XDG_STATE_HOME/polystrata-go`，否则回退到 `$HOME/.local/state/polystrata-go`）。 |
| `RUST_LOG` | 控制输出到 stderr 的日志过滤级别（默认 `info`）。 |
| `POLYSTRATA_TEST_GGUF` | 可选的真实 Qwen4 GGUF 分片路径，用于运行分词器可选集成测试。 |

## HTTP 接口

除流式补全返回 SSE（`Content-Type: text/event-stream`）外，其余接口均返回 JSON（`Content-Type: application/json`）。错误响应统一采用 `{"error": {"message": "...", "type": "..."}}` 格式。

| 方法与路径 | 说明 |
|---|---|
| `GET /health` | 健康时返回 `{"status":"ok","context_size":<N>}`，否则返回 `503`（`engine_unavailable`）。 |
| `GET /stats` | 返回 `{"model":"...","last_completion":{...}}`，记录最近一次成功推理的吞吐、MTP 草稿命中率与专家缓存统计等指标。 |
| `GET /v1/models` | OpenAI 兼容模型列表，返回当前配置的 `model_id`（`owned_by: "local"`）。 |
| `POST /v1/chat/completions` | 对话补全接口（普通 JSON 或 `stream: true` 流式 SSE）。支持 `reasoning_effort`（`off`/`low`/`high`/`xhigh`）、`tools`、`tool_choice`、`parallel_tool_calls`、`stream_options.include_usage`、`stop`（最多 4 项）、`logit_bias`、采样/惩罚参数以及 `image_url` 图文输入。 |
| `POST /tokenize` | 请求 `{"content":"..."}` → 返回 `{"tokens":[...],"count":N}`。 |
| `POST /detokenize` | 请求 `{"tokens":[...]}` → 返回 `{"content":"..."}`（越界 ID 或不完整 UTF-8 返回 `400`）。 |

### HTTP 状态码映射

- `400 Bad Request`（`invalid_request_error`）：JSON 非法、含未知字段、请求体超限、参数越界、prompt 超出上下文窗口或图像输入非法。
- `429 Too Many Requests`（`engine_error`）：准入队列已满（总容量 17：1 运行中 + 16 等待）。
- `502 Bad Gateway`（`engine_error`）：引擎协议或执行异常。
- `503 Service Unavailable`（`engine_error` / `engine_unavailable`）：引擎不可用或服务正在优雅停机。
- `504 Gateway Timeout`（`engine_error`）：推理超过 `progress_timeout_seconds`（若 SSE 流已启动，则输出 SSE error 事件且不发送 `[DONE]`）。

## LocalAI gRPC 后端

实现 `internal/backend/backend.proto` 中的以下 RPC：

- `Health`（返回 `OK`）、`Status`（`UNINITIALIZED` / `READY` / `BUSY` / `ERROR`）、`LoadModel`、`Free`
- `Predict`、`PredictStream`（持续推送增量 `ChatDeltas`，末尾携带完整 token 统计）
- `TokenizeString`、`Detokenize`

常用 `ModelOptions.Options` 项（支持 `key:value` 或 `key=value`）：

- **模型选择与家族校验**：`model-dir` / `model-path` / `gguf-dir`、`family`（`qwen4` / `inkling`）、`size` / `quant`
- **视觉控制**：`mmproj`、`vision`（`on`/`off`）
- **引擎调优与透传**：`data-dir`、`inkling-small-card` / `small-card`、`engine-arg`（`--flag` 或 `--flag=value`，支持重复 `--shard=...`）、`basinkv`、`ple-direct`、`vram-pool`、`draft-head-q4`、`no-draft`、`stage-ring`、`context` / `context-size` / `max-context`、`threads`、`kv`、`ple-gguf`、`basinkv-index`、`basinkv-kv-quant`、`vram-reserve-mib`、`ram-experts-mib`、`window`、`draft-vocab-file`、`tail-skip`、`defer-rank`、`expert-profile`、`prompt-batch`、`stage-ahead`、`stage-mib`、`prompt-cache`

对于不支持的 `PredictOptions`（`grammar`、`audios`、`videos`、`logprobs`、`top_logprobs`、`ignore_eos`），后端将返回 `InvalidArgument`；prompt-cache 字段与上游 `polystrata-go` 保持一致予以忽略。

## 托管优化与自适应草稿词表

除非显式禁用（`data_dir: "-"`），`polystrata-rs` 会对模型主文件、分片及辅助文件（`--ple-gguf`、`--loop-adapter`）计算 SHA-256 指纹，并在状态目录下维护优化资产：

```text
<data_dir>/v1/models/<model-fingerprint>/
  ├── profile.lock
  ├── expert-profile.txt
  ├── draft-vocab.bin
  └── token-frequency-v1-<tokenizer-fingerprint>.bin
<data_dir>/v1/tokenizers/<tokenizer-fingerprint>/
  └── draft-vocab-base-v1.bin
```

- 自动发现模型同级 sidecar 文件（`<model-stem>.expert-profile.txt`、`<model-stem>.draft_vocab.bin`，以及目录无歧义时的目录级同名文件），校验合法后原子导入。
- 当 `engine.args` 含 `--dmtp` 或 `--draft-screen`、`STRATA_POLY_DMTP_DIR` 非空，或 `STRATA_POLY_DRAFT_SCREEN` 为真值（`1`/`on`/`true`/`yes`，大小写不敏感）时，跳过托管 `draft-vocab.bin` 发现。
- 通过 `profile.lock` 防止多实例并发写入冲突；若锁已被其他进程持有，次实例将记录日志并回退为不附加托管优化参数。
- 开启 `adaptive_vocab` 后，仅统计正常完成且未取消请求中的非控制 token 频次，每 30 秒及优雅退出时落盘，在累计观测达到阈值后重建托管 `draft-vocab.bin`。

## 开发与测试

执行格式检查、静态检查与完整测试套件：

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

使用本地真实 Qwen4 GGUF 分片运行可选分词器集成测试：

```sh
POLYSTRATA_TEST_GGUF=/path/to/first-qwen4-shard.gguf \
  cargo test --test tokenizer_tests test_qwen4_gguf_optional
```

## 文档与许可

- 架构设计、协议细节与二进制磁盘格式：[`DESIGN.md`](DESIGN.md)
- 内置英文草稿词表种子与上游 MIT 许可声明：[`assets/README.md`](assets/README.md)、[`assets/PolyStrata-LICENSE`](assets/PolyStrata-LICENSE)
