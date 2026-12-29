use std::sync::Arc;

use polystrata_rs::api::Api;
use polystrata_rs::config::{self, Config, EngineConfig};
use polystrata_rs::engine::Engine;
use polystrata_rs::gguf::{ArenaStrings, TokenizerMetadata};
use polystrata_rs::localai::{predict_request, Backend};
use polystrata_rs::proto;
use polystrata_rs::proto::backend_client::BackendClient;
use polystrata_rs::proto::backend_server::BackendServer;
use polystrata_rs::runtime::LoadedModel;
use polystrata_rs::tokenizer::{byte_alphabet, Tokenizer};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tonic::transport::{Channel, Endpoint, Server};
use tonic::Code;

fn tokenizer_metadata() -> TokenizerMetadata {
    let alphabet = byte_alphabet();
    let mut tokens: Vec<String> = Vec::with_capacity(264);
    for ch in alphabet {
        tokens.push(ch.to_string());
    }
    tokens.extend(
        [
            "<|im_end|>",
            "<|im_start|>",
            "<think>",
            "</think>",
            "he",
            "hel",
            "lo",
            "hello",
        ]
        .iter()
        .map(|s| s.to_string()),
    );
    let mut types = vec![0u32; 256];
    types.extend_from_slice(&[3, 3, 4, 4, 1, 1, 1, 1]);
    let merges: Vec<String> = ["h e", "he l", "l o", "hel lo"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    TokenizerMetadata {
        architecture: "qwen4exp".to_string(),
        model: "gpt2".to_string(),
        pre: "qwen4".to_string(),
        tokens: ArenaStrings::from_strings(&tokens),
        merges: ArenaStrings::from_strings(&merges),
        types,
        eos: 256,
        has_eos: true,
        ..Default::default()
    }
}

fn push_string(buffer: &mut Vec<u8>, value: &str) {
    buffer.extend_from_slice(&(value.len() as u64).to_le_bytes());
    buffer.extend_from_slice(value.as_bytes());
}

fn raw_field(key: &str, kind: u32) -> Vec<u8> {
    let mut out = Vec::new();
    push_string(&mut out, key);
    out.extend_from_slice(&kind.to_le_bytes());
    out
}

fn string_field(key: &str, value: &str) -> Vec<u8> {
    let mut out = raw_field(key, 8);
    push_string(&mut out, value);
    out
}

fn u32_field(key: &str, value: u32) -> Vec<u8> {
    let mut out = raw_field(key, 4);
    out.extend_from_slice(&value.to_le_bytes());
    out
}

fn string_array_field(key: &str, values: &[String]) -> Vec<u8> {
    let mut out = raw_field(key, 9);
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values {
        push_string(&mut out, value);
    }
    out
}

fn u32_array_field(key: &str, values: &[u32]) -> Vec<u8> {
    let mut out = raw_field(key, 9);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn gguf_fixture(metadata: &TokenizerMetadata) -> Vec<u8> {
    let tokens: Vec<String> = metadata.tokens.iter().map(str::to_string).collect();
    let merges: Vec<String> = metadata.merges.iter().map(str::to_string).collect();
    let fields = vec![
        string_field("general.architecture", &metadata.architecture),
        string_field("tokenizer.ggml.model", &metadata.model),
        string_field("tokenizer.ggml.pre", &metadata.pre),
        u32_field("tokenizer.ggml.eos_token_id", metadata.eos),
        string_array_field("tokenizer.ggml.tokens", &tokens),
        string_array_field("tokenizer.ggml.merges", &merges),
        u32_array_field("tokenizer.ggml.token_type", &metadata.types),
    ];
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&(fields.len() as u64).to_le_bytes());
    for field in fields {
        out.extend_from_slice(&field);
    }
    out
}

async fn mock_engine() -> Arc<Engine> {
    let script = format!(
        "{}/tests/support/mock_engine.sh",
        env!("CARGO_MANIFEST_DIR")
    );
    let config = EngineConfig {
        executable: "bash".to_string(),
        args: vec![script],
        ..Default::default()
    };
    Engine::start(config, std::time::Duration::from_secs(5))
        .await
        .expect("start mock engine")
}

async fn loaded_model() -> LoadedModel {
    let config = Config {
        model: "test".to_string(),
        ..Default::default()
    };
    let tokenizer = Arc::new(Tokenizer::new(tokenizer_metadata()).expect("tokenizer"));
    let engine = mock_engine().await;
    let api = Arc::new(Api::new(&config, engine, tokenizer));
    LoadedModel {
        api,
        lease: None,
        flush: None,
    }
}

struct TestBackend {
    client: BackendClient<Channel>,
    shutdown: Option<oneshot::Sender<()>>,
    handle: tokio::task::JoinHandle<()>,
    backend: Arc<Backend>,
}

impl TestBackend {
    async fn start(backend: Backend) -> Self {
        let backend = Arc::new(backend);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let mut builder = Server::builder();
        let router = builder.add_service(BackendServer::from_arc(backend.clone()));
        let (shutdown, shutdown_rx) = oneshot::channel();
        let handle = tokio::spawn(async move {
            let _ = router
                .serve_with_incoming_shutdown(
                    tonic::transport::server::TcpIncoming::from(listener),
                    async move {
                        let _ = shutdown_rx.await;
                    },
                )
                .await;
        });
        let channel = Endpoint::from_shared(format!("http://{addr}"))
            .expect("endpoint")
            .connect()
            .await
            .expect("connect");
        Self {
            client: BackendClient::new(channel),
            shutdown: Some(shutdown),
            handle,
            backend,
        }
    }

    async fn stop(mut self) {
        drop(self.client);
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        let _ = self.handle.await;
        self.backend.release().await;
    }
}

#[tokio::test]
async fn localai_grpc_roundtrip() {
    let server = TestBackend::start(Backend::with_current(
        Config::default(),
        Some(loaded_model().await),
    ))
    .await;
    let mut client = server.client.clone();

    let health = client
        .health(proto::HealthMessage {})
        .await
        .expect("health")
        .into_inner();
    assert_eq!(health.message, b"OK");

    let status = client
        .status(proto::HealthMessage {})
        .await
        .expect("status")
        .into_inner();
    assert_eq!(status.state, proto::status_response::State::Ready as i32);

    let ids = client
        .tokenize_string(proto::PredictOptions {
            prompt: "世界".to_string(),
            ..Default::default()
        })
        .await
        .expect("tokenize")
        .into_inner();
    assert_eq!(ids.length, ids.tokens.len() as i32);
    assert!(!ids.tokens.is_empty());
    let detokenized = client
        .detokenize(proto::DetokenizeRequest {
            tokens: ids.tokens.clone(),
        })
        .await
        .expect("detokenize")
        .into_inner();
    assert_eq!(detokenized.content, "世界");

    let options = proto::PredictOptions {
        tokens: 2,
        messages: vec![proto::Message {
            role: "user".to_string(),
            content: "Say OK.".to_string(),
            ..Default::default()
        }],
        model_identity: "test".to_string(),
        ..Default::default()
    };
    let reply = client
        .predict(options.clone())
        .await
        .expect("predict")
        .into_inner();
    assert!(!reply.message.is_empty());
    assert_eq!(reply.tokens, 2);
    assert_eq!(reply.prompt_tokens, 20);
    assert_eq!(reply.chat_deltas.len(), 1);
    assert_eq!(reply.chat_deltas[0].content, "OK");

    let mut stream = client
        .predict_stream(options.clone())
        .await
        .expect("predict stream")
        .into_inner();
    let mut text = String::new();
    let mut final_reply = None;
    while let Some(reply) = stream.message().await.expect("stream message") {
        for delta in &reply.chat_deltas {
            assert!(
                !(delta.content.is_empty() && delta.reasoning_content.is_empty()),
                "empty stream delta"
            );
        }
        text.push_str(&String::from_utf8_lossy(&reply.message));
        final_reply = Some(reply);
    }
    let final_reply = final_reply.expect("final reply");
    assert_eq!(final_reply.tokens, 2);
    assert_eq!(final_reply.prompt_tokens, 20);
    assert!(final_reply.chat_deltas.is_empty());
    assert!(!text.is_empty());

    let mut raw = client
        .predict_stream(proto::PredictOptions {
            prompt: "raw".to_string(),
            tokens: 3,
            ..Default::default()
        })
        .await
        .expect("raw stream")
        .into_inner();
    let chunk = raw.message().await.expect("chunk").expect("chunk present");
    assert_eq!(chunk.chat_deltas.len(), 1);
    assert_eq!(chunk.chat_deltas[0].reasoning_content, "R");
    assert!(chunk.chat_deltas[0].content.is_empty());
    assert!(chunk.message.is_empty());
    let counts = raw
        .message()
        .await
        .expect("counts")
        .expect("counts present");
    assert_eq!(counts.prompt_tokens, 21);
    assert_eq!(counts.tokens, 3);
    assert!(counts.chat_deltas.is_empty());
    assert!(raw.message().await.expect("eof").is_none());

    let freed = client
        .free(proto::HealthMessage {})
        .await
        .expect("free")
        .into_inner();
    assert!(freed.success);
    let error = client
        .predict(options)
        .await
        .expect_err("predict after free");
    assert_eq!(error.code(), Code::FailedPrecondition);

    server.stop().await;
}

#[test]
fn model_config_applies_options() {
    let root = tempfile::tempdir().expect("tempdir");
    for name in [
        "net-00001-of-00002.gguf",
        "net-00002-of-00002.gguf",
        "mmproj.gguf",
    ] {
        std::fs::write(root.path().join(name), b"").expect("write fixture");
    }
    let base = Config {
        engine: EngineConfig {
            args: vec![
                "--threads",
                "2",
                "--kv-sparse",
                "--vram-pool",
                "--threads",
                "1",
                "--stage-ring",
                "0",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            ..Default::default()
        },
        ..Default::default()
    };
    let original = base.engine.args.clone();
    let mut options = proto::ModelOptions {
        model: "chat".to_string(),
        model_file: ".".to_string(),
        model_path: root.path().to_string_lossy().into_owned(),
        threads: 4,
        context_size: 100,
        options: vec![
            "threads=8",
            "basinkv:false",
            "vram_pool:off",
            "ple_direct:true",
            "ple_gguf:table with space",
            "engine_arg:--extra=value with space",
            "stage_ring:on",
        ]
        .into_iter()
        .map(String::from)
        .collect(),
        ..Default::default()
    };
    let configured = config::model_config(&base, &options).expect("model config");
    let path = root.path().join("net-00001-of-00002.gguf");
    let path = path.to_string_lossy().into_owned();
    let expected: Vec<String> = vec![
        "--max-context",
        "100",
        "--threads",
        "8",
        "--ple-direct",
        "--ple-gguf",
        "table with space",
        "--extra",
        "value with space",
        "--stage-ring",
        "1",
        "--model",
        path.as_str(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(configured.engine.args, expected);
    assert_eq!(base.engine.args, original);
    assert_eq!(configured.tokenizer, path);

    options.model_file = "net-00002-of-00002.gguf".to_string();
    assert!(config::model_config(&base, &options).is_err());
    options.model_file = path;
    options.options = vec!["stage_ring:maybe".to_string()];
    assert!(config::model_config(&base, &options).is_err());
}

#[test]
fn predict_request_maps_images() {
    let options = proto::PredictOptions {
        prompt: "describe".to_string(),
        images: vec!["/9j/".to_string()],
        ..Default::default()
    };
    let request = predict_request(&options, "m").expect("predict request");
    assert_eq!(request.model, "m");
    assert_eq!(request.messages.len(), 1);
    assert_eq!(request.messages[0].role, "user");
    assert_eq!(request.messages[0].content, "describe");
    assert_eq!(request.messages[0].parts.len(), 2);
    assert_eq!(request.messages[0].parts[0].text, "describe");
    assert!(!request.messages[0].parts[0].image);
    assert_eq!(request.messages[0].parts[1].source, "/9j/");
    assert!(request.messages[0].parts[1].image);
    assert!(request.raw_prompt.is_none());

    let no_user = proto::PredictOptions {
        prompt: "hi".to_string(),
        images: vec!["/9j/".to_string()],
        messages: vec![proto::Message {
            role: "assistant".to_string(),
            content: "hello".to_string(),
            ..Default::default()
        }],
        ..Default::default()
    };
    assert!(predict_request(&no_user, "m").is_err());
}

#[test]
fn predict_request_rejects_unsupported_options() {
    let unsupported = [
        proto::PredictOptions {
            prompt: "x".to_string(),
            grammar: "root".to_string(),
            ..Default::default()
        },
        proto::PredictOptions {
            prompt: "x".to_string(),
            audios: vec!["a".to_string()],
            ..Default::default()
        },
        proto::PredictOptions {
            prompt: "x".to_string(),
            videos: vec!["v".to_string()],
            ..Default::default()
        },
        proto::PredictOptions {
            prompt: "x".to_string(),
            logprobs: 1,
            ..Default::default()
        },
        proto::PredictOptions {
            prompt: "x".to_string(),
            top_logprobs: 1,
            ..Default::default()
        },
        proto::PredictOptions {
            prompt: "x".to_string(),
            ignore_eos: true,
            ..Default::default()
        },
    ];
    for options in unsupported {
        let error = predict_request(&options, "m").expect_err("unsupported request");
        assert_eq!(error, "unsupported grammar, media, logprobs or ignore_eos");
    }
    let prompt_cache_allowed = [
        proto::PredictOptions {
            prompt: "x".to_string(),
            prompt_cache_all: true,
            ..Default::default()
        },
        proto::PredictOptions {
            prompt: "x".to_string(),
            prompt_cache_ro: true,
            ..Default::default()
        },
        proto::PredictOptions {
            prompt: "x".to_string(),
            prompt_cache_path: "cache".to_string(),
            ..Default::default()
        },
        proto::PredictOptions {
            prompt: "x".to_string(),
            no_prompt_cache: true,
            ..Default::default()
        },
        proto::PredictOptions {
            prompt: "x".to_string(),
            prompt_cache_salt: "salt".to_string(),
            ..Default::default()
        },
    ];
    for options in prompt_cache_allowed {
        predict_request(&options, "m").expect("prompt cache options should be accepted like Go");
    }
}

#[test]
fn predict_request_accepts_lenient_localai_json() {
    let options = proto::PredictOptions {
        messages: vec![
            proto::Message {
                role: "assistant".to_string(),
                tool_calls: r#"[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"hi\"}","extra":true}}]"#.to_string(),
                ..Default::default()
            },
            proto::Message {
                role: "tool".to_string(),
                tool_call_id: "call_1".to_string(),
                content: "ok".to_string(),
                tool_calls: "null".to_string(),
                ..Default::default()
            },
        ],
        tools: r#"[{"type":"function","extra":1,"function":{"name":"lookup","description":null,"strict":null,"parameters":null}}]"#.to_string(),
        logit_bias: "null".to_string(),
        ..Default::default()
    };
    let request = predict_request(&options, "m").expect("lenient localai json");
    assert_eq!(request.messages[0].tool_calls.len(), 1);
    assert_eq!(request.messages[0].tool_calls[0].id, "call_1");
    assert!(request.messages[1].tool_calls.is_empty());
    assert_eq!(request.tools.len(), 1);
    assert_eq!(
        request.tools[0]
            .function
            .parameters
            .as_ref()
            .map(|raw| raw.get()),
        Some("null")
    );
    assert!(request.bias.is_empty());

    let null_tools = proto::PredictOptions {
        prompt: "hi".to_string(),
        tools: "null".to_string(),
        logit_bias: r#"{"1":2.5,"2":null}"#.to_string(),
        ..Default::default()
    };
    let request = predict_request(&null_tools, "m").expect("null tools and bias value");
    assert!(request.tools.is_empty());
    assert_eq!(request.bias.get(&1), Some(&2.5));
    assert_eq!(request.bias.get(&2), Some(&0.0));
}

#[tokio::test]
async fn localai_load_model_and_free() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model_path = dir.path().join("model.gguf");
    let metadata = tokenizer_metadata();
    std::fs::write(&model_path, gguf_fixture(&metadata)).expect("write gguf");
    let script = format!(
        "{}/tests/support/mock_engine.sh",
        env!("CARGO_MANIFEST_DIR")
    );
    let config_path = dir.path().join("config.json");
    let config_json = serde_json::json!({
        "model_id": "test",
        "data_dir": dir.path().join("data").to_string_lossy(),
        "engine": {
            "executable": "bash",
            "args": [script],
        },
    });
    std::fs::write(
        &config_path,
        serde_json::to_vec(&config_json).expect("config json"),
    )
    .expect("write config");
    let config =
        config::read_config(config_path.to_str().expect("utf8"), true).expect("read config");
    let server = TestBackend::start(Backend::new(config)).await;
    let mut client = server.client.clone();

    let status = client
        .status(proto::HealthMessage {})
        .await
        .expect("status")
        .into_inner();
    assert_eq!(
        status.state,
        proto::status_response::State::Uninitialized as i32
    );
    let loaded = client
        .load_model(proto::ModelOptions {
            model: "test".to_string(),
            model_file: model_path.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .await
        .expect("load model")
        .into_inner();
    assert!(loaded.success);
    let status = client
        .status(proto::HealthMessage {})
        .await
        .expect("status")
        .into_inner();
    assert_eq!(status.state, proto::status_response::State::Ready as i32);
    let reply = client
        .predict(proto::PredictOptions {
            tokens: 2,
            messages: vec![proto::Message {
                role: "user".to_string(),
                content: "Say OK.".to_string(),
                ..Default::default()
            }],
            model_identity: "test".to_string(),
            ..Default::default()
        })
        .await
        .expect("predict")
        .into_inner();
    assert_eq!(reply.message, b"OK");
    let freed = client
        .free(proto::HealthMessage {})
        .await
        .expect("free")
        .into_inner();
    assert!(freed.success);
    let status = client
        .status(proto::HealthMessage {})
        .await
        .expect("status after free")
        .into_inner();
    assert_eq!(
        status.state,
        proto::status_response::State::Uninitialized as i32
    );
    let reloaded = client
        .load_model(proto::ModelOptions {
            model: "test".to_string(),
            model_file: model_path.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .await
        .expect("reload model after free")
        .into_inner();
    assert!(reloaded.success);
    let reply = client
        .predict(proto::PredictOptions {
            tokens: 2,
            messages: vec![proto::Message {
                role: "user".to_string(),
                content: "Say OK.".to_string(),
                ..Default::default()
            }],
            model_identity: "test".to_string(),
            ..Default::default()
        })
        .await
        .expect("predict after reload")
        .into_inner();
    assert_eq!(reply.message, b"OK");
    let rejected = client
        .load_model(proto::ModelOptions {
            model: "test".to_string(),
            model_file: dir
                .path()
                .join("missing.gguf")
                .to_string_lossy()
                .into_owned(),
            ..Default::default()
        })
        .await
        .expect_err("missing model");
    assert_eq!(rejected.code(), Code::InvalidArgument);

    server.stop().await;
}

#[tokio::test]
async fn serve_backend_requires_loopback() {
    for address in [
        "0.0.0.0:8080",
        "203.0.113.1:8080",
        "localhost:8080",
        "not-an-address",
    ] {
        let error = polystrata_rs::localai::serve_backend(address, "missing-config.json")
            .await
            .expect_err(address);
        assert_eq!(error, "gRPC requires a loopback IP");
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("missing.json");
    let error = polystrata_rs::localai::serve_backend("[::1]:0", missing.to_str().expect("utf8"))
        .await
        .expect_err("ipv6 loopback");
    assert_ne!(error, "gRPC requires a loopback IP");
    let error = polystrata_rs::localai::serve_backend(
        "[::ffff:127.0.0.1]:0",
        missing.to_str().expect("utf8"),
    )
    .await
    .expect_err("ipv4-mapped loopback");
    assert_ne!(error, "gRPC requires a loopback IP");
}

#[tokio::test]
async fn load_model_timeout_and_predict_stream_pre_token_error_and_cancel() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model_path = dir.path().join("model.gguf");
    let metadata = tokenizer_metadata();
    std::fs::write(&model_path, gguf_fixture(&metadata)).expect("write gguf");

    // 1. LoadModel startup timeout returns DeadlineExceeded.
    let silent = format!(
        "{}/tests/support/silent_engine.sh",
        env!("CARGO_MANIFEST_DIR")
    );
    let timeout_cfg_path = dir.path().join("timeout.json");
    std::fs::write(
        &timeout_cfg_path,
        serde_json::to_vec(&serde_json::json!({
            "model_id": "test",
            "startup_timeout_seconds": 1,
            "data_dir": "-",
            "engine": { "executable": "bash", "args": [silent] },
        }))
        .unwrap(),
    )
    .unwrap();
    let timeout_cfg = config::read_config(timeout_cfg_path.to_str().unwrap(), true).unwrap();
    let server = TestBackend::start(Backend::new(timeout_cfg)).await;
    let mut client = server.client.clone();
    let err = client
        .load_model(proto::ModelOptions {
            model: "test".to_string(),
            model_file: model_path.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .await
        .expect_err("startup timeout");
    assert_eq!(err.code(), Code::DeadlineExceeded, "{err}");
    server.stop().await;

    // 2. PredictStream pre-token PromptTooLong returns InvalidArgument on open,
    // and dropping a slow stream cancels generation and frees the lane.
    let mock = format!(
        "{}/tests/support/mock_engine.sh",
        env!("CARGO_MANIFEST_DIR")
    );
    let cfg_path = dir.path().join("config.json");
    std::fs::write(
        &cfg_path,
        serde_json::to_vec(&serde_json::json!({
            "model_id": "test",
            "startup_timeout_seconds": 5,
            "progress_timeout_seconds": 5,
            "data_dir": "-",
            "engine": { "executable": "bash", "args": [mock] },
        }))
        .unwrap(),
    )
    .unwrap();
    let cfg = config::read_config(cfg_path.to_str().unwrap(), true).unwrap();
    let server = TestBackend::start(Backend::new(cfg)).await;
    let mut client = server.client.clone();
    client
        .load_model(proto::ModelOptions {
            model: "test".to_string(),
            model_file: model_path.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .await
        .expect("load model");
    let too_long = client
        .predict_stream(proto::PredictOptions {
            prompt: "a".repeat(600),
            tokens: 4,
            model_identity: "test".to_string(),
            ..Default::default()
        })
        .await
        .expect_err("prompt too long should fail before headers");
    assert_eq!(too_long.code(), Code::InvalidArgument, "{too_long}");

    let mut slow_stream = client
        .predict_stream(proto::PredictOptions {
            prompt: "hi".to_string(),
            tokens: 5,
            model_identity: "test".to_string(),
            ..Default::default()
        })
        .await
        .expect("open slow stream")
        .into_inner();
    let first = slow_stream
        .message()
        .await
        .expect("first frame")
        .expect("reply");
    assert_eq!(first.message, b"A");
    drop(slow_stream);

    // Follow-up request succeeds immediately once lane is recovered.
    let recovered = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        client.predict(proto::PredictOptions {
            prompt: "hi".to_string(),
            tokens: 2,
            model_identity: "test".to_string(),
            ..Default::default()
        }),
    )
    .await
    .expect("recovery timeout")
    .expect("recovery predict")
    .into_inner();
    assert_eq!(recovered.message, b"OK");
    server.stop().await;
}
