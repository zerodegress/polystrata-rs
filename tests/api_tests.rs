use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::{header, Request, StatusCode};
use axum::response::Response;
use axum::Router;
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

use polystrata_rs::api::Api;
use polystrata_rs::config::{Config, EngineConfig};
use polystrata_rs::engine::Engine;
use polystrata_rs::gguf::{ArenaStrings, TokenizerMetadata};
use polystrata_rs::tokenizer::{byte_alphabet, Tokenizer};
use polystrata_rs::types::{decode_single, ChatRequest};

fn test_tokenizer() -> Arc<Tokenizer> {
    let alphabet = byte_alphabet();
    let mut tokens: Vec<String> = alphabet.iter().map(|ch| ch.to_string()).collect();
    let mut types = vec![0u32; 256];
    for token in [
        "<|im_end|>",
        "<|im_start|>",
        "<think>",
        "</think>",
        "he",
        "hel",
        "lo",
        "hello",
        "<tool_call>",
        "</tool_call>",
    ] {
        tokens.push(token.to_string());
    }
    types.extend([3, 3, 4, 4, 1, 1, 1, 1, 3, 3]);
    let merges: Vec<String> = ["h e", "he l", "l o", "hel lo"]
        .iter()
        .map(|value| value.to_string())
        .collect();
    let metadata = TokenizerMetadata {
        architecture: "qwen4exp".to_string(),
        model: "gpt2".to_string(),
        pre: "qwen4".to_string(),
        tokens: ArenaStrings::from_strings(&tokens),
        merges: ArenaStrings::from_strings(&merges),
        types,
        eos: 256,
        has_eos: true,
        blocks: 0,
        nextn: 0,
        experts: 0,
        shards: 0,
    };
    Arc::new(Tokenizer::new(metadata).expect("build test tokenizer"))
}

fn api_router(engine: Arc<Engine>, config: Config) -> Router {
    let api = Arc::new(Api::new(&config, engine, test_tokenizer()));
    api.routes()
}

fn config_for(model: &str) -> Config {
    Config {
        model: model.to_string(),
        ..Config::default()
    }
}

async fn start_mock_engine() -> Arc<Engine> {
    let script = format!(
        "{}/tests/support/mock_engine.sh",
        env!("CARGO_MANIFEST_DIR")
    );
    let config = EngineConfig {
        executable: script,
        args: Vec::new(),
        dir: String::new(),
        frequency: None,
        profile_lease: None,
    };
    Engine::start(config, Duration::from_secs(5))
        .await
        .expect("start mock engine")
}

fn post_json(uri: &str, body: impl Into<String>) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.into()))
        .expect("build request")
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .expect("build request")
}

async fn send(router: &Router, request: Request<Body>) -> Response {
    tokio::time::timeout(Duration::from_secs(10), router.clone().oneshot(request))
        .await
        .expect("request timed out")
        .expect("router failed")
}

async fn response_text(response: Response) -> String {
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();
    String::from_utf8_lossy(&bytes).into_owned()
}

async fn response_json(response: Response) -> Value {
    let text = response_text(response).await;
    serde_json::from_str(&text).unwrap_or_else(|err| panic!("invalid JSON {text}: {err}"))
}

fn chat_body(model: &str, max_tokens: i64, stream: bool) -> String {
    format!(
        concat!(
            "{{\"model\":\"{}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hi\"}}],",
            "\"max_completion_tokens\":{},\"stream\":{}}}"
        ),
        model, max_tokens, stream
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn http_and_cancel_recovery() {
    let engine = start_mock_engine().await;
    let router = api_router(engine.clone(), config_for("test-model"));

    let first_body = r#"{"model":"test-model","messages":[{"role":"user","content":"Hi"}],"stream":true,"max_tokens":5}"#;
    let response = send(&router, post_json("/v1/chat/completions", first_body)).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("text/event-stream")
    );
    assert_eq!(
        response
            .headers()
            .get(header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-cache")
    );
    let mut body = response.into_body();
    let mut streamed = String::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let frame = tokio::time::timeout_at(deadline, body.frame())
            .await
            .expect("timed out waiting for first streamed token")
            .expect("stream ended before first token")
            .expect("stream frame error");
        if let Some(data) = frame.data_ref() {
            streamed.push_str(&String::from_utf8_lossy(data));
        }
        if streamed.contains("\"content\":\"A\"") {
            break;
        }
    }
    assert!(
        streamed.contains("\"role\":\"assistant\""),
        "missing role delta: {streamed}"
    );
    drop(body);

    let second = send(
        &router,
        post_json("/v1/chat/completions", chat_body("test-model", 2, false)),
    )
    .await;
    assert_eq!(second.status(), StatusCode::OK);
    let value = response_json(second).await;
    assert!(value["id"]
        .as_str()
        .unwrap_or_default()
        .starts_with("chatcmpl-"));
    assert_eq!(value["object"], "chat.completion");
    assert_eq!(value["model"], "test-model");
    assert_eq!(value["choices"][0]["index"], 0);
    assert_eq!(value["choices"][0]["message"]["role"], "assistant");
    assert_eq!(value["choices"][0]["message"]["content"], "OK");
    assert_eq!(value["choices"][0]["finish_reason"], "length");
    assert_eq!(value["usage"]["prompt_tokens"], 20);
    assert_eq!(value["usage"]["completion_tokens"], 2);
    assert_eq!(value["usage"]["total_tokens"], 22);

    let third_body = r#"{"model":"test-model","messages":[{"role":"user","content":"Hi"}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":2}"#;
    let third = send(&router, post_json("/v1/chat/completions", third_body)).await;
    assert_eq!(third.status(), StatusCode::OK);
    let text = response_text(third).await;
    assert!(
        text.contains("\"completion_tokens\":2"),
        "unexpected SSE: {text}"
    );
    assert!(text.contains("\"usage\":"), "missing usage chunk: {text}");
    assert!(text.ends_with("data: [DONE]\n\n"), "missing DONE: {text}");

    let stats = send(&router, get("/stats")).await;
    assert_eq!(stats.status(), StatusCode::OK);
    let stats = response_json(stats).await;
    assert_eq!(stats["model"], "test-model");
    assert_eq!(stats["last_completion"]["generated_tokens"], 2);
    assert_eq!(stats["last_completion"]["prompt_tokens"], 20);
    assert_eq!(stats["last_completion"]["finish"], "length");
}

#[tokio::test(flavor = "multi_thread")]
async fn inference_progress_and_recovery() {
    let engine = start_mock_engine().await;
    engine.set_progress_timeout(Duration::from_millis(200));
    engine.set_stop_grace(Duration::from_millis(300));
    let router = api_router(engine.clone(), config_for("m"));

    let prefill = send(
        &router,
        post_json("/v1/chat/completions", chat_body("m", 11, false)),
    )
    .await;
    assert_eq!(prefill.status(), StatusCode::OK);
    let value = response_json(prefill).await;
    assert_eq!(value["choices"][0]["message"]["content"], "A");

    let stalled = send(
        &router,
        post_json("/v1/chat/completions", chat_body("m", 7, false)),
    )
    .await;
    assert_eq!(stalled.status(), StatusCode::GATEWAY_TIMEOUT);
    let value = response_json(stalled).await;
    assert_eq!(value["error"]["type"], "engine_error");
    assert!(value["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("stopped making progress"));

    let stalled_stream = send(
        &router,
        post_json("/v1/chat/completions", chat_body("m", 5, true)),
    )
    .await;
    assert_eq!(stalled_stream.status(), StatusCode::OK);
    let text = response_text(stalled_stream).await;
    assert!(
        text.contains("\"content\":\"A\""),
        "missing first delta: {text}"
    );
    assert!(text.contains("\"error\""), "missing SSE error: {text}");
    assert!(
        !text.contains("[DONE]"),
        "unexpected DONE after error: {text}"
    );

    let recovered = send(
        &router,
        post_json("/v1/chat/completions", chat_body("m", 2, false)),
    )
    .await;
    assert_eq!(recovered.status(), StatusCode::OK);
    let value = response_json(recovered).await;
    assert_eq!(value["choices"][0]["message"]["content"], "OK");

    let unresponsive = send(
        &router,
        post_json("/v1/chat/completions", chat_body("m", 9, false)),
    )
    .await;
    assert_eq!(unresponsive.status(), StatusCode::GATEWAY_TIMEOUT);
    assert!(!engine.healthy());
}

#[tokio::test(flavor = "multi_thread")]
async fn reasoning_stream_and_plain() {
    let engine = start_mock_engine().await;
    let router = api_router(engine, config_for("m"));

    let plain = send(
        &router,
        post_json("/v1/chat/completions", chat_body("m", 3, false)),
    )
    .await;
    assert_eq!(plain.status(), StatusCode::OK);
    let value = response_json(plain).await;
    assert_eq!(value["choices"][0]["message"]["content"], "");
    assert_eq!(value["choices"][0]["message"]["reasoning_content"], "R");
    assert_eq!(value["choices"][0]["finish_reason"], "length");
    assert_eq!(value["usage"]["prompt_tokens"], 21);
    assert_eq!(value["usage"]["completion_tokens"], 3);
    assert_eq!(value["usage"]["total_tokens"], 24);

    let streamed = send(
        &router,
        post_json("/v1/chat/completions", chat_body("m", 3, true)),
    )
    .await;
    assert_eq!(streamed.status(), StatusCode::OK);
    let text = response_text(streamed).await;
    assert!(
        text.contains("\"role\":\"assistant\""),
        "missing role event: {text}"
    );
    assert!(
        text.contains("\"reasoning_content\":\"R\""),
        "missing reasoning delta: {text}"
    );
    assert!(
        text.contains("\"finish_reason\":\"length\""),
        "missing finish chunk: {text}"
    );
    assert!(
        !text.contains("\"content\""),
        "unexpected content delta: {text}"
    );
    assert!(text.ends_with("data: [DONE]\n\n"), "missing DONE: {text}");
    let events: Vec<&str> = text.split("\n\n").filter(|part| !part.is_empty()).collect();
    assert_eq!(events.len(), 4, "unexpected SSE events: {text}");
    for event in &events[..3] {
        let payload = event.strip_prefix("data: ").expect("SSE data prefix");
        let _: Value = serde_json::from_str(payload).expect("valid SSE JSON");
    }
    assert_eq!(events[3], "data: [DONE]");
}

#[tokio::test(flavor = "multi_thread")]
async fn request_options() {
    let body = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"top_k":5,"min_p":0.1,"repeat_penalty":1.1,"penalty_last_n":32,"logit_bias":{"9":3,"2":-5}}"#;
    let mut request: ChatRequest = decode_single(body).expect("parse request");
    request.validate("m").expect("validate request");
    assert_eq!(request.messages[0].content, "hi");
    assert_eq!(
        request.command(&[1], 2),
        "GEN 2 min_p=0.1 penalty_repeat=1.1 top_k=5 logit_bias=2:-5,9:3 penalty_last_n=32 1\n"
    );

    let engine = Engine::test_stub(512, 1);
    let router = api_router(engine, config_for("m"));
    let tokenized = send(&router, post_json("/tokenize", r#"{"content":"Hi"}"#)).await;
    assert_eq!(tokenized.status(), StatusCode::OK);
    let value = response_json(tokenized).await;
    assert_eq!(value, json!({"tokens": [72, 105], "count": 2}));

    let detokenized = send(&router, post_json("/detokenize", r#"{"tokens":[72,105]}"#)).await;
    assert_eq!(detokenized.status(), StatusCode::OK);
    let value = response_json(detokenized).await;
    assert_eq!(value, json!({"content": "Hi"}));

    let long = format!("{{\"content\":\"{}\"}}", "a".repeat(600));
    let too_long = send(&router, post_json("/tokenize", long)).await;
    assert_eq!(too_long.status(), StatusCode::BAD_REQUEST);
    let value = response_json(too_long).await;
    assert_eq!(value["error"]["type"], "invalid_request_error");
    assert!(value["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("context window"));
}

#[tokio::test(flavor = "multi_thread")]
async fn health_models_stats_token_errors_and_limits() {
    let engine = Engine::test_stub(512, 2);
    let mut config = config_for("m");
    config.body_limit = 64;
    let router = api_router(engine.clone(), config);

    let health = send(&router, get("/health")).await;
    assert_eq!(health.status(), StatusCode::OK);
    assert_eq!(
        response_json(health).await,
        json!({"status": "ok", "context_size": 512})
    );

    let models = send(&router, get("/v1/models")).await;
    assert_eq!(models.status(), StatusCode::OK);
    assert_eq!(
        response_json(models).await,
        json!({"object": "list", "data": [{"id": "m", "object": "model", "owned_by": "local"}]})
    );

    let stats = send(&router, get("/stats")).await;
    assert_eq!(stats.status(), StatusCode::OK);
    assert_eq!(
        response_json(stats).await,
        json!({"model": "m", "last_completion": null})
    );

    let empty = send(&router, post_json("/tokenize", "{}")).await;
    assert_eq!(empty.status(), StatusCode::OK);
    assert_eq!(
        response_json(empty).await,
        json!({"tokens": [], "count": 0})
    );

    let missing = send(&router, post_json("/detokenize", "{}")).await;
    assert_eq!(missing.status(), StatusCode::OK);
    assert_eq!(response_json(missing).await, json!({"content": ""}));

    let null_tokens = send(&router, post_json("/detokenize", r#"{"tokens":null}"#)).await;
    assert_eq!(null_tokens.status(), StatusCode::OK);
    assert_eq!(response_json(null_tokens).await, json!({"content": ""}));

    let unknown = send(
        &router,
        post_json("/tokenize", r#"{"content":"Hi","extra":1}"#),
    )
    .await;
    assert_eq!(unknown.status(), StatusCode::BAD_REQUEST);
    let value = response_json(unknown).await;
    assert_eq!(value["error"]["type"], "invalid_request_error");
    assert!(value["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("unknown field"));

    let trailing = send(
        &router,
        post_json("/tokenize", r#"{"content":"Hi"}{"content":"x"}"#),
    )
    .await;
    assert_eq!(trailing.status(), StatusCode::BAD_REQUEST);
    let value = response_json(trailing).await;
    assert_eq!(value["error"]["message"], "expected one JSON object");

    let bad_token = send(&router, post_json("/detokenize", r#"{"tokens":[9999]}"#)).await;
    assert_eq!(bad_token.status(), StatusCode::BAD_REQUEST);
    let value = response_json(bad_token).await;
    assert_eq!(value["error"]["type"], "invalid_request_error");
    assert_eq!(value["error"]["message"], "token ID outside vocabulary");

    let oversized = format!("{{\"content\":\"{}\"}}", "a".repeat(200));
    let limited = send(&router, post_json("/tokenize", oversized.clone())).await;
    assert_eq!(limited.status(), StatusCode::BAD_REQUEST);
    let value = response_json(limited).await;
    assert_eq!(value["error"]["type"], "invalid_request_error");
    assert!(value["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("too large"));

    let chat_limited = send(&router, post_json("/v1/chat/completions", oversized)).await;
    assert_eq!(chat_limited.status(), StatusCode::BAD_REQUEST);
    let value = response_json(chat_limited).await;
    assert_eq!(value["error"]["type"], "invalid_request_error");

    let chunks = vec![Ok::<Bytes, std::io::Error>(Bytes::from(vec![b'a'; 200]))];
    let chunked = Request::builder()
        .method("POST")
        .uri("/tokenize")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from_stream(tokio_stream::iter(chunks)))
        .expect("build chunked request");
    let chunked_limited = send(&router, chunked).await;
    assert_eq!(chunked_limited.status(), StatusCode::BAD_REQUEST);
    let value = response_json(chunked_limited).await;
    assert_eq!(value["error"]["type"], "invalid_request_error");
    assert_eq!(value["error"]["message"], "http: request body too large");

    let chat_unknown = send(
        &router,
        post_json(
            "/v1/chat/completions",
            r#"{"model":"m","messages":[{"role":"user","content":"Hi"}],"extra":true}"#,
        ),
    )
    .await;
    assert_eq!(chat_unknown.status(), StatusCode::BAD_REQUEST);
    let value = response_json(chat_unknown).await;
    assert_eq!(value["error"]["type"], "invalid_request_error");

    let wrong_model = send(
        &router,
        post_json(
            "/v1/chat/completions",
            r#"{"model":"other","messages":[{"role":"user","content":"Hi"}]}"#,
        ),
    )
    .await;
    assert_eq!(wrong_model.status(), StatusCode::BAD_REQUEST);
    let value = response_json(wrong_model).await;
    assert_eq!(
        value["error"]["message"],
        "model is required and must match the loaded model"
    );

    engine.mark_unavailable();
    let health = send(&router, get("/health")).await;
    assert_eq!(health.status(), StatusCode::SERVICE_UNAVAILABLE);
    let value = response_json(health).await;
    assert_eq!(value["error"]["type"], "engine_unavailable");
    assert_eq!(value["error"]["message"], "inference engine is unavailable");

    let chat = send(
        &router,
        post_json("/v1/chat/completions", chat_body("m", 2, false)),
    )
    .await;
    assert_eq!(chat.status(), StatusCode::SERVICE_UNAVAILABLE);
    let value = response_json(chat).await;
    assert_eq!(value["error"]["type"], "engine_error");
}

#[tokio::test(flavor = "multi_thread")]
async fn prompt_and_image_errors_are_bad_requests() {
    let engine = Engine::test_stub(512, 2);
    let router = api_router(engine, config_for("m"));

    let long = format!(
        "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
        "a".repeat(600)
    );
    let too_long = send(&router, post_json("/v1/chat/completions", long)).await;
    assert_eq!(too_long.status(), StatusCode::BAD_REQUEST);
    let value = response_json(too_long).await;
    assert_eq!(value["error"]["type"], "invalid_request_error");
    assert!(value["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("context window"));

    let image = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]}"#;
    let bad_image = send(&router, post_json("/v1/chat/completions", image)).await;
    assert_eq!(bad_image.status(), StatusCode::BAD_REQUEST);
    let value = response_json(bad_image).await;
    assert_eq!(value["error"]["type"], "invalid_request_error");
    assert!(value["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("invalid image input"));
}

#[tokio::test(flavor = "multi_thread")]
async fn queue_full_returns_429_before_parsing_body() {
    let engine = Engine::test_stub(512, 2);
    let first = engine.admit().expect("first permit");
    let second = engine.admit().expect("second permit");
    let router = api_router(engine.clone(), config_for("m"));

    let health = send(&router, get("/health")).await;
    assert_eq!(health.status(), StatusCode::OK);

    let response = send(&router, post_json("/v1/chat/completions", "not json")).await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let value = response_json(response).await;
    assert_eq!(value["error"]["type"], "engine_error");
    assert_eq!(value["error"]["message"], "inference queue is full");

    drop(first);
    drop(second);
}

#[tokio::test(flavor = "multi_thread")]
async fn openai_name_and_explicit_null_fields() {
    let engine = Engine::test_stub(512, 2);
    let router = api_router(engine, config_for("m"));

    let req: ChatRequest = decode_single(
        r#"{"model":"m","messages":[{"role":"user","name":"alice","content":"hi"}],"stream":null,"stream_options":null,"tools":null,"logit_bias":null,"user":null,"reasoning_effort":null}"#,
    )
    .expect("name and explicit nulls should parse");
    assert_eq!(req.messages[0].content, "hi");
    assert!(!req.stream);
    assert!(req.tools.is_empty());
    assert!(req.bias.is_empty());

    let bad_underscore: Result<ChatRequest, _> = decode_single(
        r#"{"model":"m","messages":[{"role":"user","_name":"alice","content":"hi"}]}"#,
    );
    assert!(bad_underscore.is_err(), "_name must be rejected");

    let null_tokenize = send(&router, post_json("/tokenize", "null")).await;
    assert_eq!(null_tokenize.status(), StatusCode::OK);
    assert_eq!(
        response_json(null_tokenize).await,
        json!({"tokens": [], "count": 0})
    );

    let null_detokenize = send(&router, post_json("/detokenize", r#"{"tokens":[null]}"#)).await;
    assert_eq!(null_detokenize.status(), StatusCode::OK);
    assert_eq!(
        response_json(null_detokenize).await,
        json!({"content": "\0"})
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn body_limit_precedence_after_admit_and_405() {
    let engine = Engine::test_stub(512, 1);
    let mut config = config_for("m");
    config.body_limit = 16;
    let router = api_router(engine.clone(), config);
    let oversized = format!(
        "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
        "a".repeat(64)
    );

    let wrong_method = Request::builder()
        .method("GET")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_LENGTH, oversized.len())
        .body(Body::from(oversized.clone()))
        .unwrap();
    assert_eq!(
        send(&router, wrong_method).await.status(),
        StatusCode::METHOD_NOT_ALLOWED
    );

    let held = engine.admit().expect("fill queue");
    let full_resp = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, oversized.len())
        .body(Body::from(oversized.clone()))
        .unwrap();
    assert_eq!(
        send(&router, full_resp).await.status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    drop(held);

    engine.mark_unavailable();
    let down_resp = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, oversized.len())
        .body(Body::from(oversized))
        .unwrap();
    assert_eq!(
        send(&router, down_resp).await.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn streaming_output_errors_and_bad_token_502() {
    // 1. Bad token protocol error returns 502 (not masked as 503).
    let bad_script = format!(
        "{}/tests/support/mock_bad_token.sh",
        env!("CARGO_MANIFEST_DIR")
    );
    let bad_engine = Engine::start(
        EngineConfig {
            executable: bad_script,
            args: Vec::new(),
            dir: String::new(),
            frequency: None,
            profile_lease: None,
        },
        Duration::from_secs(5),
    )
    .await
    .expect("start bad token engine");
    let router = api_router(bad_engine, config_for("m"));
    let resp = send(
        &router,
        post_json("/v1/chat/completions", chat_body("m", 2, false)),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    let value = response_json(resp).await;
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("invalid token event"),
        "{value}"
    );

    // 2. Output accept error before first delta -> 502 JSON; after first delta -> SSE error event.
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("oob_engine.sh");
    std::fs::write(
        &script,
        r#"#!/usr/bin/env bash
printf 'READY 512 stop\n'
while IFS= read -r line; do
  case "$line" in
    QUIT) exit 0 ;;
    "GEN 1 "*)
      printf 'T 999999\nDONE 1 5 1 1 stop\n'
      ;;
    "GEN 2 "*)
      printf 'T 65\nT 999999\nDONE 2 5 1 1 stop\n'
      ;;
    "GEN 3 "*)
      printf 'T 65\nT 66\nT 67\nDONE 3 5 1 1 length\n'
      ;;
    STOP) ;;
  esac
done
"#,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let freq_path = dir.path().join("freq.bin");
    let frequency =
        polystrata_rs::token_frequency::TokenFrequency::open(&freq_path, vec![0u32; 264])
            .expect("frequency");
    let engine = Engine::start(
        EngineConfig {
            executable: script.to_string_lossy().into_owned(),
            args: Vec::new(),
            dir: String::new(),
            frequency: Some(frequency.clone()),
            profile_lease: None,
        },
        Duration::from_secs(5),
    )
    .await
    .expect("start oob engine");
    let router = api_router(engine.clone(), config_for("m"));

    let pre = send(
        &router,
        post_json("/v1/chat/completions", chat_body("m", 1, true)),
    )
    .await;
    assert_eq!(pre.status(), StatusCode::BAD_GATEWAY);
    let value = response_json(pre).await;
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("outside the vocabulary"),
        "{value}"
    );

    let mid = send(
        &router,
        post_json("/v1/chat/completions", chat_body("m", 2, true)),
    )
    .await;
    assert_eq!(mid.status(), StatusCode::OK);
    let text = response_text(mid).await;
    assert!(text.contains("\"content\":\"A\""), "{text}");
    assert!(text.contains("\"error\""), "SSE error swallowed: {text}");
    assert!(!text.contains("[DONE]"), "{text}");
    // Frequency must NOT commit when output.accept() failed.
    assert_eq!(frequency.counts_snapshot()[65], 0);

    // 3. Stop sequence matching on DONE ... length reports finish_reason "stop"
    // and does NOT count post-stop token 67 in frequency.
    let stop_body =
        r#"{"model":"m","messages":[{"role":"user","content":"Hi"}],"max_tokens":3,"stop":["B"]}"#;
    let stopped = send(&router, post_json("/v1/chat/completions", stop_body)).await;
    assert_eq!(stopped.status(), StatusCode::OK);
    let value = response_json(stopped).await;
    assert_eq!(value["choices"][0]["message"]["content"], "A");
    assert_eq!(value["choices"][0]["finish_reason"], "stop");
    assert_eq!(frequency.counts_snapshot()[65], 1);
    assert_eq!(frequency.counts_snapshot()[66], 1);
    assert_eq!(frequency.counts_snapshot()[67], 0);

    engine.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn parallel_tool_calls_false_stops_immediately_without_trailing_text() {
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("single_tool_engine.sh");
    let payload = "<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>TAIL<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>";
    let token_lines: String = payload.bytes().map(|byte| format!("T {byte}\\n")).collect();
    std::fs::write(
        &script,
        format!(
            "#!/usr/bin/env bash\nprintf 'READY 2048 stop\\n'\nwhile IFS= read -r line; do\n  case \"$line\" in\n    QUIT) exit 0 ;;\n    \"GEN \"*) printf '{token_lines}DONE 10 5 1 1 length\\n' ;;\n    STOP) ;;\n  esac\ndone\n"
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let engine = Engine::start(
        EngineConfig {
            executable: script.to_string_lossy().into_owned(),
            args: Vec::new(),
            dir: String::new(),
            frequency: None,
            profile_lease: None,
        },
        Duration::from_secs(5),
    )
    .await
    .expect("start single tool engine");
    let router = api_router(engine.clone(), config_for("m"));
    let body = r#"{"model":"m","messages":[{"role":"user","content":"call f"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{}}}}],"parallel_tool_calls":false,"max_tokens":10}"#;
    let resp = send(&router, post_json("/v1/chat/completions", body)).await;
    let status = resp.status();
    let value = response_json(resp).await;
    assert_eq!(status, StatusCode::OK, "{value}");
    let message = &value["choices"][0]["message"];
    assert_eq!(message["content"], "", "{value}");
    let tool_calls = message["tool_calls"].as_array().expect("tool_calls array");
    assert_eq!(tool_calls.len(), 1, "{value}");
    assert_eq!(tool_calls[0]["function"]["name"], "f", "{value}");
    assert_eq!(
        value["choices"][0]["finish_reason"], "tool_calls",
        "{value}"
    );
    engine.close().await;
}
