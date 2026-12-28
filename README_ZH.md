# polystrata-rs

`polystrata-go` 的单二进制 Rust 重写：提供 OpenAI 兼容本地 HTTP 服务与 LocalAI gRPC 后端；从 GGUF 读取分词器元数据，并通过 stdin/stdout 驱动常驻 `strata-poly` 引擎。无需 Python 运行时。

## 构建

```sh
cargo build --release
```

产物为 `target/release/polystrata-rs`。

## 使用

复制 `config.example.json` 为 `config.json`，设置引擎可执行文件与模型路径。

```sh
./target/release/polystrata-rs -config config.json -check-config
./target/release/polystrata-rs -config config.json
curl http://127.0.0.1:8080/v1/models
```

在 loopback 地址上运行 LocalAI gRPC 后端：

```sh
./target/release/polystrata-rs -config config.json -addr 127.0.0.1:50051
```

协议与磁盘格式详见 `DESIGN.md`。

## 测试

```sh
cargo test
POLYSTRATA_TEST_GGUF=/path/to/first-qwen4-shard.gguf cargo test --test tokenizer_tests test_qwen4_gguf_optional
```
