# PolyStrata Rust 设计与对齐规范

本文件记录对 `zerodegress/polystrata-go`（commit `724c2b428ff30a94410610ffa188c3dbffcf26d4`）的行为研读结果，以及 Rust 重写的模块边界。Go 源码与测试是唯一行为规范；任何协议、模板或二进制细节均取自该仓库。

## 1. 架构与模块

| 模块 | 职责 | 对应 Go |
|---|---|---|
| `config.rs` | CLI 配置、严格未知字段校验、路径解析、LocalAI `modelConfig` 选项映射 | `main.go`, `load_options.go` |
| `gguf.rs` | 手写流式 GGUF v3 metadata 读取器，128MiB 上限，连续 `Vec<u8>` 字符串 arena，跳过张量区 | `gguf.go` |
| `tokenizer.rs` | GPT-2 byte-level BPE、无回溯 Qwen/Inkling 预分词、模板渲染、`decodeIDs`、UTF-8 校验 | `tokenizer.go` |
| `inkling.rs` | Inkling 模板与 Inkling 输出状态机辅助 | `inkling.go` |
| `types.rs` | OpenAI 请求/响应、采样与惩罚默认值、`GEN`/`GENI` 命令编码、验证 | `api.go`, `core.go` |
| `tools.rs` | Function Calling 校验、历史重排、工具模板、XML/JSON 调用解析、工具状态机 | `tools.go` |
| `engine.rs` | 常驻引擎驱动 Actor、stdin/stdout 协议、STOP/宽限期/强杀/进度超时、准入与预约队列、stderr 环形日志 | `engine.go` |
| `completion_metrics.rs` | `DONE` 字段与指标解析 | `completion_metrics.go` |
| `vision.rs` | Vision encoder 子进程、120s 空闲回收、SVE1 校验与拼接 | `vision.go` |
| `optimization.rs` | 状态目录解析、分片枚举、64KiB 三采样指纹、profile 锁、sidecar 导入/校验/原子写入 | `optimization.go`, `profile_lock_*.go` |
| `draft_vocab.rs` | tokenizer 指纹、内嵌英文种子、CJK 扩展、base draft 缓存 | `draft_vocab.go` |
| `token_frequency.rs` | adaptive 直方图读取/累计/30s 落盘/自适应 draft 构建 | `token_frequency.go` |
| `api.rs` | axum 路由、SSE 增量与终态、流式/非流式推理、错误映射、准备信号量 | `api.go`, `core.go` |
| `localai.rs` | tonic `Backend` 服务实现与 gRPC 状态/错误映射 | `localai.go`, `internal/backend/backend.proto` |
| `main.rs` | 单二进制入口、信号、服务生命周期、最多 3 次引擎异常重启 | `main.go` |

核心并发模型：请求先取得全局准入许可（容量固定 17 = 1 运行中 + 16 等待；`try_acquire` 满队即 429），随后最多 2 个请求并行做图像编码与分词。HTTP handler 只持有引擎事件的 `mpsc::Receiver` 与取消 Drop Guard；真正的引擎 I/O 由 `tokio::spawn` 的驱动 Actor 独占。Actor 串行写入 `GEN`/`GENI`、读取 stdout 事件、维护推理槽；客户端断开时 Actor 先发送 `STOP` 并回收 `DONE`/`ERR` 或 15s 宽限后强杀，再把终态事件发给 Receiver 并释放推理槽。SSE 响应体流持有同一取消 Guard，断开连接触发取消。

## 2. 配置、CLI 与路径

- CLI 接受 `-config`/`--config`（默认 `config.json`）、`-check-config`/`--check-config`、`-addr`/`--addr`。单横线长选项在解析前规范化为双横线。
- 配置文件以 1MiB 为读取上限，严格解析单个 JSON 对象并拒绝未知字段。`model_id` 与 `engine.executable` 必填（LocalAI 模式可省略 `model_id`）。
- `listen` 默认 `127.0.0.1:8080`，必须是带 loopback IP 的 `host:port`；gRPC `-addr` 同样必须是 loopback。
- 相对路径：`data_dir` 对配置文件目录解析；`engine.cwd` 对配置文件目录解析；`engine.executable` 含 `/` 或 `\` 时对 `engine.cwd` 解析，否则按 PATH 查找；`vision.mmproj` 对 `engine.cwd` 解析；`vision.executable` 含路径分隔符时对 `engine.cwd` 解析；`tokenizer_gguf` 对配置目录解析；否则扫描 `engine.args` 中最后一组 `--model PATH`，相对 `engine.cwd` 解析。
- 数值校验：`max_tokens`/`max_request_bytes` 不得为负；`progress_timeout_seconds` ∈ [0, 86400]（0 表示默认 300s）；`startup_timeout_seconds` 0 时改为 1800，且必须 ∈ [1, 86400]。`max_tokens=0` 表示默认 65536；`max_request_bytes=0` 表示默认 8MiB。
- `default_penalties` 仅接受 `repeat_penalty`/`frequency_penalty`/`penalty_last_n`，拒绝 `repeat_penalty == 0`，并按请求采样范围校验。`default_sampling` 接受八个基础字段及 `thinking`/`non_thinking` 子对象（子对象不可再嵌套）；顶层字段作为基础值，thinking 分支先套用再补齐顶层，非 thinking 分支同理。
- LocalAI `modelConfig` 从 `ModelOptions.Options` 解析 `key:value`/`key=value`、开关值（空/on/true/yes/1 为真，off/false/no/0 为假）、`engine_arg`、`--shard`、模型目录/大小过滤、Qwen4 与 Inkling 系列校验；覆盖项写回 `Engine.Args`，不修改基础配置。

## 3. GGUF 与 BPE 边界

### 3.1 GGUF

- 仅接受小端 `GGUF` v3；header 依次为 magic(4)、version(u32)、tensor_count(u64)、metadata_count(u64)。总 metadata 读取上限 128MiB，字段数上限 65536，字符串上限 16MiB，数组长度上限 1,048,576，嵌套数组（类型 9）不支持。
- 读取键：`general.architecture`、`tokenizer.ggml.model`、`tokenizer.ggml.pre`、`tokenizer.ggml.eos_token_id`、`tokenizer.ggml.tokens`、`tokenizer.ggml.merges`、`tokenizer.ggml.token_type`、`qwen4exp.block_count`、`qwen4exp.nextn_predict_layers`、`qwen4exp.expert_count`、`split.count`。其余类型化值按 GGUF 大小表跳过，不触碰张量区。token 数组与 merge 数组以连续 `Vec<u8>` arena + 结束偏移存放，避免逐字符串分配。
- 支持架构：`qwen4exp` + model `gpt2` + pre `qwen4`；`inkling2`/`inkling2_loop` + model `gpt2` + pre `inkling2`。要求 token/type 等长非空、merges 非空、存在合法 eos。
- 控制 token 类型为 3 或 4（unused/special 视为控制）；其余 token 按 GPT-2 byte alphabet 逆映射到原始字节，映射失败或空字节串的 token 无 piece。必须覆盖全部 0..=255 字节 ID。必需控制串：Qwen 为 `<|im_start|>`、`<|im_end|>`、`<think>`、`</think>`；Inkling 为 `<|message_user|>`、`<|message_system|>`、`<|message_model|>`、`<|content_text|>`、`<|content_thinking|>`、`<|end_message|>`、`<|content_model_end_sampling|>`。
- merge 行按首个空格切分左右，必须可逆映射为字节；merge 可产生不在词表中的虚拟符号，ID 从词表长度向后分配；最终输出若仍为虚拟 ID 则报错 `BPE merge produced an unknown token`。

### 3.2 BPE 与模板

- 预分词正则不引入回溯/lookahead；Qwen 使用 Qwen35 规则，Inkling 使用其大小写混合规则；末尾空白由 `splitSpace` 模拟 `\s+(?!\S)`。实现同时保留 ASCII 快速路径并在非 ASCII 时回退 `regex`。
- 编码按预分词片段进行：若整片段是词表 token 且类型不为 5 则直接输出；否则按每个字节映射 `byteIDs`，用 `FxHashMap<u64, MergeRule>` 查 `(left<<32)|right`，以 (rank, 位置) 最小堆按 rank 顺序合并；合并后原位更新邻接候选。片段循环每 256 次、堆/合并每 1024 次检查取消标志。预算检查为 `len(out) >= limit` 或 `(len(s)-1)/maxPieceBytes >= limit-len(out)`。超限错误 `prompt and generation budget exceed the model context window`；空字符串直接返回。
- 模板控制 token 不参与 byte-BPE（内容与特殊标记分开编码）。Qwen 系统头 `system\nReasoning effort is set to {effort}.`，工具说明仅在 allowed 非空时注入；历史 assistant 用 `<think>` 包裹 TrimSpace(reasoning)，随后 TrimSpace(content) 与工具调用；tool 角色后追加换行；末尾助手 `<think>` 在 thinking 模式不闭合，`effort=off` 或存在 forced 工具时补 `</think>`。
- `reasoning_effort` 仅接受 `off`/`low`/`high`/`xhigh`，缺省归为 `off`。Inkling effort 横幅映射 `""/off→0`、`low→0.2`、`high→0.9`、`xhigh→0.99`，并在首个非 system 消息前注入；工具声明序列化为按 key 排序的 JSON。
- `/tokenize` 调用 `encodeText`，返回 `{tokens,count}`；`/detokenize` 对越界 ID 报错，控制 token 用自身名称拼接，非控制 token 拼接解码 piece，最终必须为完整 UTF-8，否则报 `token sequence is not complete UTF-8`。

## 4. 引擎 stdin/stdout 行协议与可靠性

引擎以 `executable + args (+ --serve 若缺失)` 启动，cwd 为 `engine.cwd`。每行事件上限 1MiB，行分隔 `\n`，去除尾部 `\r`。stderr 实时转发到服务 stderr，同时在内存保留最后 4096 字节（空白 trim 后用于启动错误）。

| 方向 | 格式 | 语义 |
|---|---|---|
| 引擎→服务 | `READY <context> stop`（可带额外字段） | context 必须为正整数；启动完成 |
| 引擎→服务 | `ERR <text>` | 启动阶段直接失败；生成阶段除非已进入 STOP，否则返回引擎拒绝错误 |
| 服务→引擎 | `<command>\n` | 支持单次写入超时 5s；`GEN n [params...] <ids>\n`、`GENI n image_pad=<id> [params...] <picture-file> <ids>\n`、`STOP\n`、`QUIT\n` |
| 引擎→服务 | `T <id>`（`T` 后空格，可多空格/可选负号，尾部允许空格/`\r`） | token 事件；`T\t` 解析为坏 token 并导致引擎被强杀（非 STOP 阶段）。越界 token 由输出层报错 |
| 引擎→服务 | `PP <n> ...` / `RESUME <n> ...` | n 单调大于已见 prefill 时重置进度计时 |
| 引擎→服务 | `DONE <generated> <prompt> <prefill_ms> <decode_ms> <finish> [counters...]` | 至少 6 字段；前两个计数非负；解析并更新 `/stats`；结束一次生成 |

`GEN` 参数顺序固定为：采样六个（`min_p`,`penalty_repeat`,`temperature`,`top_p`,`penalty_freq`,`penalty_present` 仅非空时输出，浮点使用 Go `strconv.FormatFloat(v,'g',-1,64)` 风格）、`top_k`、`logit_bias=<id:value,...>`（ID 升序）、`penalty_last_n`（显式值；否则若 repeat!=1 或 freq/presence!=0 则自动 64）、`seed`、然后（仅 GENI）图片路径，最后逗号分隔 token ID。

可靠性规则：

- 进度计时默认 300s；prefill 推进与新 token 重置，重置节流间隔 `min(1s, timeout/4)`。超时置 stalled 标志并发送 `STOP`。
- 取消（客户端断开或服务停机）发送 `STOP`，进度计时停止并忽略后续 token/进度；等待终态 `DONE`/`ERR`，宽限默认 15s；宽限耗尽则强杀进程并返回组合错误。处于 STOP 阶段到达的 `DONE` 不会返回 `length`（统一 `stop`），返回原始取消/超时错误；`ERR` 若处于 STOP 返回取消错误。
- 只有在 STOP 之前到达的 token 才进入频次 pending；仅当完成时无取消错误才提交频次。
- 健康判定：未 stalled、进程未退出、未被关闭。引擎异常退出最多由 `main` 自动重启 3 次，退避 1s、2s、4s（第 4 次退出直接失败）。
- 准入容量 17（try_acquire，满队错误 `inference queue is full` → 429）；推理槽 1。队列或等待推理槽期间服务停机 → 503；推理超时 → 504（SSE 已启动则改为 SSE `engine_error` 事件且不发送 `[DONE]`）；其余引擎错误 → 502；prompt 过长/图片输入错误 → 400。
- `/stats` 保存最近一次 `DONE` 的指标（ArcSwap），`last_completion=null` 表示尚无有效样本；字段包含 generated/prompt tokens、prefill/decode ms、finish 及可选 MTP/缓存/比例指标。

## 5. Vision 子进程

- 仅当消息含 image part 时使用；禁用、缺 mmproj/executable、图片数超过 `limit_images`、非 base64 或非 data:image/...;base64 均报 `invalid image input`。
- 启动命令 `executable --mmproj <mmproj> <args...>`，等待首行 `READY `（前缀匹配）受 progress timeout 限制；失败/超时杀进程。Linux 优先在 `/dev/shm` 创建 `polystrata-*` 临时目录，否则用系统临时目录；路径含空白或 `=` 报错。
- 每次 `ENC <img> <rec>` 读取一行输出；`ERR ...` 映射无效图片；`OK <rows>` 要求 rows ≥ 1 且不超过剩余 context 预算，否则 prompt 过长。空闲 120s 自动 `QUIT` 并最多等 3s 后强杀；退出时关闭。
- 嵌入记录 20 字节头：`SVE1`、rows(u32 LE)、width(u32 LE)、height(u32 LE)、row_width(u32 LE)，后接 rows*row_width*4 字节数据；要求 rows 匹配请求、内积尺寸一致、row_width>0、rows ≤ 1M、文件大小精确为 `20+rows*row_width*4`。单图直接使用记录文件并校验；多图按顺序拼接完整记录到 `embeddings` 文件。请求结束清理临时目录。

## 6. 优化状态目录与二进制格式

状态目录解析顺序：`config.data_dir` → `POLYSTRATA_DATA_DIR` → `($LOCALAI_DATA_PATH == "-" ? "-" : $LOCALAI_DATA_PATH/polystrata-data)` → `($XDG_STATE_HOME 为绝对路径 ? 其值 : $HOME/.local/state)/polystrata-go`。配置中的相对路径在配置读取时相对配置目录解析；环境变量相对路径在启动优化时按服务进程 cwd 转绝对路径；`"-"` 禁用托管优化。

- 模型文件列表：`model` + 显式 `--shard`（相对 engine.cwd）或按 `-00001-of-<5位>.gguf` 与 `split.count` 推断后续分片（外部 `--ple-gguf` 时最后分片缺失可提前停止；count=2 且有 PLE 时允许重命名主干）；随后追加空路径占位符、`--ple-gguf`、`--loop-adapter` 的值（相对 engine.cwd，未设时为空串），以保留各文件角色。
- 模型指纹 SHA-256：逐文件；空串写入 i64 LE `-1`（8 字节 `ff`）；否则校验非空普通文件，写入 int64 LE 文件大小，再依次取 `[0, max(0,size-65536)/2, max(0,size-65536)]` 三个起点各最多 65536 字节原样哈希。`v1/models/<64位小写hex>/` 为模型状态目录。
- Tokenizer 指纹 SHA-256（小端 uint32 长度前缀）：`[architecture, model, pre]` 三个字符串、全部 tokens、全部 merges、`types.len` 与每个 type、`eos`。`v1/tokenizers/<hex>/draft-vocab-base-v1.bin` 仅在指纹等于内嵌英文种子所验证的 Qwen4 tokenizer 指纹时生成。
- `profile.lock`：创建/读写模式 0600，非阻塞独占文件锁（flock 语义）。锁由运行中的引擎生命周期持有；第二个 wrapper 获取失败时记录日志并退化为不使用托管优化参数。
- `expert-profile.txt`：字节上限 4MiB；每非空行 3 个空白分隔字段 `layer expert count`；layer ∈ [0, blocks-nextn)、expert ∈ [0, experts)、count 为正整数、重复 `(layer,expert)` 非法、至少一行。
- `draft-vocab.bin`：小端 u32 token ID 数组；长度非零、4 的倍数、数量 ≤ 词表；每个 ID < 词表且不重复。导入上限 `4 * vocab` 字节。
- Sidecar 发现：优先 `<model-stem>.<name>`（如 `model.draft_vocab.bin` / `model.expert-profile.txt`）；若目录中除本模型/同组分片/mmproj 外还有其他 `.gguf`，则不再尝试目录级 `draft_vocab.bin` / `expert-profile.txt`。导入采用同目录 `.import-*` 临时文件 + fsync + rename 原子替换；已有目标文件仅在读取成功时校验，不再覆盖或重新导入。
- `adaptive_vocab=true`：`v1/models/<fp>/token-frequency-v1-<tokenizer-fp>.bin` 为按 token ID 索引的小端 u64 固定长度直方图。启动读取必须长度精确，否则禁用频次收集并记录日志。仅统计非控制 token（type 非 3/4），在成功且未被取消的请求提交；累加饱和到 u64::MAX；每 30s 且仅在 dirty 时落盘，优雅退出时 flush 并等待 writer 结束（失败恢复 dirty）。
- 自适应 draft：先取合法 base（失败则空），按频次降序、ID 升序追加未 seen 的非控制候选，直到 seen+追加 token 覆盖 ≥ `floor(total * 0.99)` 的观测次数；总观测 ≥1000 且结果通过 `validDraft` 时覆盖托管 `draft-vocab.bin`。无种子时可构建英文种子+CJK 范围的 `draft-vocab-base-v1.bin`。
- `GET /stats` 只保留进程内最新完成指标；`adaptive_vocab` 直方图不记录 prompt/输出文本。

## 7. 工具调用与输出状态机

- 工具名 `^[a-zA-Z0-9_-]{1,64}$`；`type` 必须为 `function`；重名、`strict:true`、非法 parameters schema、未知 tool_choice 均 400。参数 schema 读取 `properties.<name>.type`（字符串或字符串数组，映射 string/array/object/boolean/null/number/integer/any）与 `required`。
- `tool_choice`: 缺省/null/auto/none/required 或严格对象 `{type:function,function:{name}}`；命名 choice 等价 required 且只允许该函数。`required` 无可用函数报错。`parallel_tool_calls:false` 允许至多一个调用，终止后续调用捕获。
- 历史验证：tool 结果必须紧跟 assistant 的 tool_calls 且按位置重排到调用 ID 对应顺序；每个 result 必须有匹配 ID、无 tool_calls/reasoning；assistant 调用须为合法函数型且 arguments 是 JSON 对象。消息末条须为 user/tool；role 仅 user/system/developer/assistant/tool；reasoning_content 仅 assistant 可用；n 仅 1；max_tokens 与 max_completion_tokens 互斥，预算正整数。
- Qwen 工具说明注入 `<tools>` XML 风格；模型调用格式为 `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>...\n</function>\n</tool_call>`，也兼容 JSON 对象 `{"name":...,"arguments":{...}}`。解析时根据 schema 类型决定 JSON 字面量或字符串；整数仅接受有符号 64 位；参数名不能空或含 `<`、换行；字符串非法 UTF-8 替换为 U+FFFD。
- 流式工具捕获状态机需识别原生/普通 BPE 拼出的完整 `<tool_call>`/`</tool_call>`，延迟疑似前缀，处理嵌套 `</tool_call>`（若 body 仍是不完整 `<function=...` 或 JSON 对象则作为数据补回），并屏蔽行内反引号与 ```/~~~ 代码围栏中的伪调用；`finish(length)` 丢弃不完整调用，`finish(stop)` 捕获中缺少闭合报 `model returned an incomplete tool call`。每个调用 ID 为 `call_<completion-id>_<index>`，`arguments` 为按 key 排序的紧凑 JSON 字符串。
- Inkling 输出状态机原生监听 `message_model` → 工具名（≤512 字节）→ `content_invoke_tool_json` → JSON body 直到 `end_message`；body 解析为 `{name,args}`，若截断于 JSON 字符串内则把 `end_message` 当文本继续；header 名字不匹配报 `Inkling tool header mismatch`。

## 8. HTTP 与 gRPC 协议

HTTP 路由：`GET /health`（健康 `{"status":"ok","context_size":N}`，否则 503 `engine_unavailable`）、`GET /stats`（`{model,last_completion}`）、`GET /v1/models`（OpenAI list 单模型 `owned_by:local`）、`POST /v1/chat/completions`、`POST /tokenize`、`POST /detokenize`。错误体统一 `{"error":{"message":...,"type":...}}`。请求体按 `max_request_bytes`（0 时 8MiB）限制，超限映射 400。`Content-Type: application/json`；SSE 使用 `text/event-stream` + `Cache-Control: no-cache`，每个事件 `data: <json>\n\n`，结束 `data: [DONE]\n\n`。流式首包含 role assistant；内容/推理增量保持 OpenAI `choices[0].delta` 结构；工具调用完成在 finish 之前逐个发送 `delta.tool_calls[{index,id,type,function:{name,arguments}}]`；`include_usage` 时在 finish 后发 choices 为空且带 usage 的 chunk。

LocalAI gRPC 复用 `internal/backend/backend.proto` 编译生成，实现 `Health`（Reply "OK"）、`Status`（TryLock 失败或队列非空为 BUSY，未加载 UNINITIALIZED，不健康 ERROR，否则 READY）、`LoadModel`（覆盖模型/上下文/线程等，系列匹配，重加载先释放旧模型）、`Free`、`Predict`、`PredictStream`（非最终 delta 作为 ChatDeltas 发送，最终 Reply 带 Token/PromptTokens 与最终 ChatDeltas）、`TokenizeString`、`Detokenize`。拒绝 grammar/media/logprobs/ignore_eos 及 isolated prompt cache（`PredictOptions` 中 `prompt_cache_all`/`prompt_cache_ro`/`prompt_cache_path`/`no_prompt_cache`/`prompt_cache_salt` 任一非默认即拒绝）请求；错误映射 InvalidArgument/FailedPrecondition/ResourceExhausted 等。gRPC 最大接收消息为 `max_request_bytes`（0 时 8MiB）。单 worker 单模型常驻。

实现差异说明：上游 Go 的 `localai.go` 仅显式拒绝 grammar/Audios/Videos/logprobs/top_logprobs/ignore_eos，并未检查 prompt-cache 字段；Rust 版按任务对齐清单额外拒绝上述 prompt-cache 请求，这是唯一有意的协议扩展。其余差异限于 serde 与 encoding/json 的错误文案、字段顺序等非语义细节；托管 profile 锁由服务进程持有到引擎关闭，而非通过 fd 3 让引擎子进程继承，正常并发 wrapper 与锁互斥行为一致。

## 9. 测试与验收

按五阶段执行，每阶段运行 `cargo fmt --check`、`cargo clippy --all-targets -- -D warnings`、`cargo test`。测试移植：Inkling 切分/模板/原生块、提示预算、工具历史与状态机边界、引擎可靠性（STOP 回收、进度超时、宽限强杀、准入 503/504/429）、HTTP 流与非流、优化导入/fingerprint/历史重排、采样与惩罚默认值、LocalAI Predict/PredictStream/Tokenize/Detokenize 及选项覆盖、指标与频次持久化。`POLYSTRATA_TEST_GGUF` 可选测试跳过，不影响默认通过。
