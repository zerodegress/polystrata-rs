# polystrata-rs

A single-binary Rust rewrite of `polystrata-go`: an OpenAI-compatible local HTTP server and LocalAI gRPC backend that reads tokenizer metadata from GGUF and drives a resident `strata-poly` engine over stdin/stdout. No Python runtime is required.

## Build

```sh
cargo build --release
```

The binary is `target/release/polystrata-rs`.

## Usage

Copy `config.example.json` to `config.json` and set the engine executable and model paths.

```sh
./target/release/polystrata-rs -config config.json -check-config
./target/release/polystrata-rs -config config.json
curl http://127.0.0.1:8080/v1/models
```

Run the LocalAI gRPC backend on a loopback address:

```sh
./target/release/polystrata-rs -config config.json -addr 127.0.0.1:50051
```

See `DESIGN.md` for protocol and disk-format details.

## Test

```sh
cargo test
POLYSTRATA_TEST_GGUF=/path/to/first-qwen4-shard.gguf cargo test --test tokenizer_tests test_qwen4_gguf_optional
```
