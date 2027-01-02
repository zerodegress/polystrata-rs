use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use polystrata_rs::cancel::Cancellation;
use polystrata_rs::completion_metrics::parse_completion_metrics;
use polystrata_rs::config::{EngineConfig, VisionConfig};
use polystrata_rs::engine::{
    Engine, Generation, GenerationEvent, GenerationResult, DEFAULT_PROGRESS_TIMEOUT,
    QUEUE_CAPACITY, STOP_TIMEOUT,
};
use polystrata_rs::error::AppError;
use polystrata_rs::profile_lock::lock_profile;
use polystrata_rs::token_frequency::TokenFrequency;
use polystrata_rs::types::{ChatMessage, ChatRequest, ContentPart};
use polystrata_rs::vision::VisionEncoder;

fn support(name: &str) -> String {
    format!("{}/tests/support/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn engine_config(name: &str) -> EngineConfig {
    EngineConfig {
        executable: support(name),
        args: vec!["--native-test-arg".to_string()],
        dir: String::new(),
        frequency: None,
        profile_lease: None,
    }
}

async fn start_mock(name: &str) -> std::sync::Arc<Engine> {
    Engine::start(engine_config(name), Duration::from_secs(5))
        .await
        .unwrap()
}

async fn start_generation(engine: &Engine, command: &[u8]) -> Generation {
    let cancel = Cancellation::new();
    let lane = engine.acquire_lane(&cancel).await.unwrap();
    engine
        .start_generation(command.to_vec(), lane, cancel)
        .unwrap()
}

async fn collect_until_finished(
    generation: &mut Generation,
) -> (Vec<usize>, Result<GenerationResult, AppError>) {
    let mut tokens = Vec::new();
    while let Some(event) = generation.events.recv().await {
        match event {
            GenerationEvent::Token(id) => tokens.push(id),
            GenerationEvent::Finished(result) => return (tokens, result),
        }
    }
    panic!("generation stream ended without a Finished event");
}

fn vision_config(limit: i64) -> VisionConfig {
    VisionConfig {
        executable: support("mock_vision.sh"),
        mmproj: "/tmp/mock-mmproj.gguf".to_string(),
        args: Vec::new(),
        limit,
        disabled: false,
    }
}

fn image_request(sources: &[&str]) -> ChatRequest {
    ChatRequest {
        messages: vec![ChatMessage {
            role: "user".to_string(),
            parts: sources
                .iter()
                .map(|source| ContentPart {
                    source: (*source).to_string(),
                    image: true,
                    ..ContentPart::default()
                })
                .collect(),
            ..ChatMessage::default()
        }],
        ..ChatRequest::default()
    }
}

fn encoded(bytes: &[u8]) -> String {
    BASE64_STANDARD.encode(bytes)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admission_queue_lane_permits_and_shutdown() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let engine = Engine::test_stub(512, 2);
        assert_eq!(engine.max_context(), 512);
        assert_eq!(engine.queue_capacity(), 2);
        assert_eq!(engine.queue_len(), 0);
        assert!(engine.healthy());
        assert_eq!(engine.progress_timeout(), DEFAULT_PROGRESS_TIMEOUT);
        let first = engine.admit().unwrap();
        assert_eq!(engine.queue_len(), 1);
        let second = engine.admit().unwrap();
        assert_eq!(engine.queue_len(), 2);
        let error = engine.admit().unwrap_err();
        assert!(error.is_queue_full());
        assert_eq!(error.to_string(), "inference queue is full");
        drop(first);
        assert_eq!(engine.queue_len(), 1);
        let third = engine.admit().unwrap();
        assert_eq!(engine.queue_len(), 2);
        drop(second);
        drop(third);
        assert_eq!(engine.queue_len(), 0);
        let cancel_first = Cancellation::new();
        let lane = engine.acquire_lane(&cancel_first).await.unwrap();
        let cancel_waiting = Cancellation::new();
        let waiting = {
            let engine = engine.clone();
            let cancel = cancel_waiting.clone();
            tokio::spawn(async move { engine.acquire_lane(&cancel).await })
        };
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(!waiting.is_finished());
        cancel_waiting.cancel();
        let error = waiting.await.unwrap().unwrap_err();
        assert!(error.is_canceled(), "{error}");
        let held = engine.admit().unwrap();
        let cancel_shutdown = Cancellation::new();
        let waiting_shutdown = {
            let engine = engine.clone();
            let cancel = cancel_shutdown.clone();
            tokio::spawn(async move { engine.acquire_lane(&cancel).await })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        let shutdown = engine.shutdown_token();
        assert!(!shutdown.is_cancelled());
        engine.mark_unavailable();
        assert!(shutdown.is_cancelled());
        assert!(!engine.healthy());
        let error = waiting_shutdown.await.unwrap().unwrap_err();
        assert!(error.is_unavailable(), "{error}");
        let error = engine.admit().unwrap_err();
        assert!(error.is_unavailable(), "{error}");
        drop(lane);
        let cancel_after = Cancellation::new();
        let error = engine.acquire_lane(&cancel_after).await.unwrap_err();
        assert!(error.is_unavailable(), "{error}");
        drop(held);
        assert_eq!(engine.queue_len(), 0);
        engine.close().await;
        assert!(engine.closed());
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mock_engine_start_close_and_queue_recycling() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let engine = start_mock("mock_engine.sh").await;
        assert_eq!(engine.max_context(), 512);
        assert_eq!(engine.queue_capacity(), QUEUE_CAPACITY);
        assert_eq!(engine.queue_len(), 0);
        assert_eq!(engine.progress_timeout(), DEFAULT_PROGRESS_TIMEOUT);
        assert!(engine.healthy());
        assert!(!engine.closed());
        assert!(engine.last_completion().is_none());
        engine.set_progress_timeout(Duration::from_secs(2));
        engine.set_stop_grace(Duration::from_secs(1));
        assert_eq!(engine.progress_timeout(), Duration::from_secs(2));
        let queue = engine.admit().unwrap();
        assert_eq!(engine.queue_len(), 1);
        let cancel = Cancellation::new();
        let lane = engine.acquire_lane(&cancel).await.unwrap();
        let mut generation = engine
            .start_generation(b"GEN 2 1,2\n".to_vec(), lane, cancel)
            .unwrap();
        let (tokens, result) = collect_until_finished(&mut generation).await;
        assert_eq!(tokens, vec![79, 75]);
        let result = result.unwrap();
        assert_eq!(result.tokens, 2);
        assert_eq!(result.prompt_tokens, 20);
        assert_eq!(result.finish, "length");
        drop(generation);
        drop(queue);
        assert_eq!(engine.queue_len(), 0);
        let metrics = engine.last_completion().unwrap();
        assert_eq!(metrics.generated_tokens, 2);
        assert_eq!(metrics.prompt_tokens, 20);
        assert_eq!(metrics.finish, "length");
        let queue = engine.admit().unwrap();
        assert_eq!(engine.queue_len(), 1);
        let cancel = Cancellation::new();
        let lane = engine.acquire_lane(&cancel).await.unwrap();
        let mut generation = engine
            .start_generation(b"GEN 3 1,2\n".to_vec(), lane, cancel)
            .unwrap();
        let (tokens, result) = collect_until_finished(&mut generation).await;
        assert_eq!(tokens, vec![258, 82, 259]);
        let result = result.unwrap();
        assert_eq!(result.tokens, 3);
        assert_eq!(result.prompt_tokens, 21);
        assert_eq!(result.finish, "length");
        drop(generation);
        drop(queue);
        assert_eq!(engine.queue_len(), 0);
        assert!(engine.healthy());
        engine.close().await;
        assert!(engine.closed());
        tokio::time::timeout(Duration::from_secs(1), engine.wait_closed())
            .await
            .unwrap();
        assert_eq!(engine.wait_error(), None);
        assert_eq!(engine.exit_error(), None);
        assert!(!engine.healthy());
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn poly20_auxiliary_stdout_lines_are_ignored() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let engine = start_mock("poly20_engine.sh").await;
        assert_eq!(engine.max_context(), 512);
        let mut generation = start_generation(&engine, b"GEN 2 1,2\n").await;
        let (tokens, result) = collect_until_finished(&mut generation).await;
        assert_eq!(tokens, vec![65, 66]);
        let result = result.unwrap();
        assert_eq!(result.prompt_tokens, 4);
        assert_eq!(result.tokens, 2);
        assert_eq!(result.finish, "stop");
        assert!(engine.healthy());
        engine.close().await;
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn progress_timeout_categories_and_recovery() {
    tokio::time::timeout(Duration::from_secs(15), async {
        let engine = start_mock("mock_engine.sh").await;
        engine.set_progress_timeout(Duration::from_millis(200));
        engine.set_stop_grace(Duration::from_millis(300));
        let started = Instant::now();
        let mut prefill = start_generation(&engine, b"GEN 11 1,2\n").await;
        let (tokens, result) = collect_until_finished(&mut prefill).await;
        assert_eq!(tokens, vec![65]);
        let result = result.unwrap();
        assert_eq!(result.tokens, 1);
        assert_eq!(result.prompt_tokens, 20);
        assert_eq!(result.finish, "stop");
        assert!(started.elapsed() >= Duration::from_millis(250));
        assert!(engine.healthy());
        let mut stalled = start_generation(&engine, b"GEN 7 1,2\n").await;
        let (tokens, result) = collect_until_finished(&mut stalled).await;
        assert!(tokens.is_empty());
        let error = result.unwrap_err();
        assert!(error.is_stalled(), "{error}");
        assert!(error.to_string().contains("stopped making progress"));
        assert!(engine.healthy());
        let metrics = engine.last_completion().unwrap();
        assert_eq!(metrics.generated_tokens, 2);
        assert_eq!(metrics.prompt_tokens, 20);
        assert_eq!(metrics.finish, "cancel");
        let mut stalled_after_token = start_generation(&engine, b"GEN 5 1,2\n").await;
        let first = stalled_after_token.events.recv().await.unwrap();
        assert!(matches!(first, GenerationEvent::Token(65)));
        let (tokens, result) = collect_until_finished(&mut stalled_after_token).await;
        assert!(tokens.is_empty());
        let error = result.unwrap_err();
        assert!(error.is_stalled(), "{error}");
        assert!(engine.healthy());
        let mut recovery = start_generation(&engine, b"GEN 2 1,2\n").await;
        let (tokens, result) = collect_until_finished(&mut recovery).await;
        assert_eq!(tokens, vec![79, 75]);
        let result = result.unwrap();
        assert_eq!(result.tokens, 2);
        assert_eq!(result.prompt_tokens, 20);
        assert_eq!(result.finish, "length");
        assert!(engine.healthy());
        let metrics = engine.last_completion().unwrap();
        assert_eq!(metrics.generated_tokens, 2);
        assert_eq!(metrics.finish, "length");
        let started = Instant::now();
        let mut unresponsive = start_generation(&engine, b"GEN 9 1,2\n").await;
        let (tokens, result) = collect_until_finished(&mut unresponsive).await;
        assert!(tokens.is_empty());
        let error = result.unwrap_err();
        assert!(error.is_stalled(), "{error}");
        assert!(error.to_string().contains("did not finish after STOP"));
        assert!(started.elapsed() >= Duration::from_millis(450));
        assert!(engine.closed());
        assert!(!engine.healthy());
        tokio::time::timeout(Duration::from_secs(1), engine.wait_closed())
            .await
            .unwrap();
        assert_eq!(engine.wait_error().as_deref(), Some("signal: killed"));
        assert!(engine.exit_error().is_some());
        let error = engine.admit().unwrap_err();
        assert!(error.is_unavailable(), "{error}");
        let cancel = Cancellation::new();
        let error = engine.acquire_lane(&cancel).await.unwrap_err();
        assert!(error.is_unavailable(), "{error}");
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_stop_and_receiver_drop_recover_lane_and_continue() {
    tokio::time::timeout(Duration::from_secs(15), async {
        let engine = start_mock("mock_engine.sh").await;
        engine.set_progress_timeout(Duration::from_millis(800));
        engine.set_stop_grace(Duration::from_millis(500));
        let cancel = Cancellation::new();
        let lane = engine.acquire_lane(&cancel).await.unwrap();
        let mut generation = engine
            .start_generation(b"GEN 5 1,2\n".to_vec(), lane, cancel.clone())
            .unwrap();
        let first = generation.events.recv().await.unwrap();
        assert!(matches!(first, GenerationEvent::Token(65)));
        generation.cancel.cancel();
        let (tokens, result) = collect_until_finished(&mut generation).await;
        assert!(tokens.is_empty());
        let error = result.unwrap_err();
        assert!(error.is_canceled(), "{error}");
        assert!(engine.healthy());
        let mut recovery = start_generation(&engine, b"GEN 2 1,2\n").await;
        let (tokens, result) = collect_until_finished(&mut recovery).await;
        assert_eq!(tokens, vec![79, 75]);
        let result = result.unwrap();
        assert_eq!(result.tokens, 2);
        assert_eq!(result.finish, "length");
        let cancel = Cancellation::new();
        let lane = engine.acquire_lane(&cancel).await.unwrap();
        let mut generation = engine
            .start_generation(b"GEN 5 1,2\n".to_vec(), lane, cancel)
            .unwrap();
        let first = generation.events.recv().await.unwrap();
        assert!(matches!(first, GenerationEvent::Token(65)));
        generation.stop.cancel();
        let (tokens, result) = collect_until_finished(&mut generation).await;
        assert!(tokens.is_empty());
        let result = result.unwrap();
        assert_eq!(result.tokens, 2);
        assert_eq!(result.prompt_tokens, 20);
        assert_eq!(result.finish, "stop");
        assert!(engine.healthy());
        let cancel = Cancellation::new();
        let lane = engine.acquire_lane(&cancel).await.unwrap();
        let mut generation = engine
            .start_generation(b"GEN 5 1,2\n".to_vec(), lane, cancel)
            .unwrap();
        let first = generation.events.recv().await.unwrap();
        assert!(matches!(first, GenerationEvent::Token(65)));
        drop(generation);
        let cancel = Cancellation::new();
        let lane = tokio::time::timeout(Duration::from_secs(1), engine.acquire_lane(&cancel))
            .await
            .expect("lane was not released after receiver close")
            .unwrap();
        let mut recovery = engine
            .start_generation(b"GEN 2 1,2\n".to_vec(), lane, cancel)
            .unwrap();
        let (tokens, result) = collect_until_finished(&mut recovery).await;
        assert_eq!(tokens, vec![79, 75]);
        let result = result.unwrap();
        assert_eq!(result.tokens, 2);
        assert_eq!(result.finish, "length");
        assert!(engine.healthy());
        engine.close().await;
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bad_token_kills_engine_and_reports_invalid_event() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let engine = start_mock("mock_bad_token.sh").await;
        engine.set_progress_timeout(Duration::from_secs(3));
        engine.set_stop_grace(Duration::from_secs(1));
        let mut generation = start_generation(&engine, b"GEN 2 1,2\n").await;
        let (tokens, result) = collect_until_finished(&mut generation).await;
        assert!(tokens.is_empty());
        let error = result.unwrap_err();
        assert!(error.to_string().contains("invalid token event"), "{error}");
        assert!(!error.is_stalled());
        assert!(engine.closed());
        assert!(!engine.healthy());
        tokio::time::timeout(Duration::from_secs(1), engine.wait_closed())
            .await
            .unwrap();
        assert_eq!(engine.wait_error().as_deref(), Some("signal: killed"));
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn startup_appends_serve_uses_cwd_and_closes_cleanly() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for args in [
            vec!["--native-test-arg".to_string()],
            vec!["--serve".to_string(), "--native-test-arg".to_string()],
        ] {
            let cfg = EngineConfig {
                executable: support("serve_probe_engine.sh"),
                args,
                dir: String::new(),
                frequency: None,
                profile_lease: None,
            };
            let engine = Engine::start(cfg, Duration::from_secs(3)).await.unwrap();
            assert_eq!(engine.max_context(), 321);
            engine.close().await;
            assert!(engine.closed());
            assert_eq!(engine.wait_error(), None);
        }
        let temp = tempfile::tempdir().unwrap();
        let script = temp.path().join("cwd_engine.sh");
        std::fs::copy(support("cwd_engine.sh"), &script).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let cfg = EngineConfig {
            executable: script.to_string_lossy().into_owned(),
            args: vec!["--native-test-arg".to_string()],
            dir: temp.path().to_string_lossy().into_owned(),
            frequency: None,
            profile_lease: None,
        };
        let engine = Engine::start(cfg, Duration::from_secs(3)).await.unwrap();
        assert_eq!(engine.max_context(), 256);
        assert!(engine.log_tail().is_empty());
        engine.close().await;
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn startup_failures_and_line_limit() {
    tokio::time::timeout(Duration::from_secs(15), async {
        let error = Engine::start(
            engine_config("startup_error_engine.sh"),
            Duration::from_secs(3),
        )
        .await
        .unwrap_err();
        assert!(
            error.starts_with("start strata-poly: ERR startup boom"),
            "{error}"
        );
        assert!(error.contains("TAILMARK"), "{error}");
        assert!(error.contains("exit status 3"), "{error}");
        let tail = error.rsplit('\n').next().unwrap();
        assert!(tail.ends_with("TAILMARK"));
        assert!(tail.bytes().filter(|byte| *byte == b'x').count() <= 4096);
        assert!(tail.bytes().filter(|byte| *byte == b'x').count() >= 4000);
        let error = Engine::start(
            engine_config("invalid_context_engine.sh"),
            Duration::from_secs(3),
        )
        .await
        .unwrap_err();
        assert!(
            error.contains("invalid context in \"READY 0 stop\""),
            "{error}"
        );
        assert!(error.contains("signal: killed"), "{error}");
        let started = Instant::now();
        let error = Engine::start(
            engine_config("silent_engine.sh"),
            Duration::from_millis(120),
        )
        .await
        .unwrap_err();
        assert!(error.contains("context deadline exceeded"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(3));
        let started = Instant::now();
        let error = Engine::start(
            engine_config("oversize_stdout_engine.sh"),
            Duration::from_secs(5),
        )
        .await
        .unwrap_err();
        assert!(error.contains("token too long"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(3));
        assert!(STOP_TIMEOUT >= Duration::from_secs(15));
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vision_single_multi_limit_and_failures() {
    tokio::time::timeout(Duration::from_secs(15), async {
        let encoder = VisionEncoder::new(vision_config(10), Duration::from_secs(5));
        let mut request = image_request(&[&encoded(b"one")]);
        let cleanup = encoder.encode_images(&mut request, 10).await.unwrap();
        assert_eq!(request.messages[0].parts[0].rows, 2);
        let picture = PathBuf::from(&request.picture_file);
        let bytes = std::fs::read(&picture).unwrap();
        assert_eq!(bytes.len(), 28);
        assert_eq!(&bytes[..4], b"SVE1");
        assert_eq!(
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            2
        );
        let dir = picture.parent().unwrap().to_path_buf();
        drop(cleanup);
        assert!(!dir.exists());
        let mut request = image_request(&[&encoded(b"one"), &encoded(b"two")]);
        let cleanup = encoder.encode_images(&mut request, 10).await.unwrap();
        assert_eq!(request.messages[0].parts[0].rows, 2);
        assert_eq!(request.messages[0].parts[1].rows, 3);
        let picture = PathBuf::from(&request.picture_file);
        let bytes = std::fs::read(&picture).unwrap();
        assert_eq!(bytes.len(), 28 + 32);
        assert_eq!(&bytes[..4], b"SVE1");
        assert_eq!(&bytes[28..32], b"SVE1");
        assert_eq!(
            u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]),
            3
        );
        let dir = picture.parent().unwrap().to_path_buf();
        drop(cleanup);
        assert!(!dir.exists());
        let mut request = image_request(&[&encoded(b"one"), &encoded(b"two")]);
        let error = VisionEncoder::new(vision_config(1), Duration::from_secs(5))
            .encode_images(&mut request, 10)
            .await
            .unwrap_err();
        assert!(error.is_image_input(), "{error}");
        assert!(error.to_string().contains("too many images"));
        let mut disabled = vision_config(10);
        disabled.disabled = true;
        let mut request = image_request(&[&encoded(b"one")]);
        let error = VisionEncoder::new(disabled, Duration::from_secs(5))
            .encode_images(&mut request, 10)
            .await
            .unwrap_err();
        assert!(error.is_image_input(), "{error}");
        let mut missing = vision_config(10);
        missing.mmproj = String::new();
        let mut request = image_request(&[&encoded(b"one")]);
        let error = VisionEncoder::new(missing, Duration::from_secs(5))
            .encode_images(&mut request, 10)
            .await
            .unwrap_err();
        assert!(error.is_image_input(), "{error}");
        let mut request = image_request(&[&encoded(b"one")]);
        let error = encoder.encode_images(&mut request, 1).await.unwrap_err();
        assert!(error.is_prompt_too_long(), "{error}");
        let mut request = image_request(&[&encoded(b"one")]);
        let cleanup = encoder.encode_images(&mut request, 10).await.unwrap();
        assert_eq!(request.messages[0].parts[0].rows, 2);
        drop(cleanup);
        let mut request = image_request(&[&encoded(b"FAIL")]);
        let error = encoder.encode_images(&mut request, 10).await.unwrap_err();
        assert!(error.is_image_input(), "{error}");
        assert!(error.to_string().contains("ERR bad image"));
        let mut request = image_request(&[&encoded(b"BADREC")]);
        let error = encoder.encode_images(&mut request, 10).await.unwrap_err();
        assert!(
            error.to_string().contains("failed to fill whole buffer")
                || error.to_string().contains("unexpected end of file")
                || error
                    .to_string()
                    .contains("invalid vision embedding record"),
            "{error}"
        );
        let mut request = image_request(&[&encoded(b"one")]);
        let cleanup = encoder.encode_images(&mut request, 10).await.unwrap();
        assert_eq!(request.messages[0].parts[0].rows, 2);
        drop(cleanup);
        encoder.close().await;
        let mut closed_request = image_request(&[&encoded(b"one")]);
        let error = encoder
            .encode_images(&mut closed_request, 10)
            .await
            .unwrap_err();
        assert!(error.is_unavailable(), "{error}");
        let mut empty_request = image_request(&[]);
        let cleanup = encoder.encode_images(&mut empty_request, 10).await.unwrap();
        drop(cleanup);
    })
    .await
    .unwrap();
}

async fn next_event(generation: &mut Generation) -> GenerationEvent {
    tokio::time::timeout(Duration::from_secs(5), generation.events.recv())
        .await
        .expect("event timeout")
        .expect("event channel closed")
}

async fn finish_generation(generation: &mut Generation) -> Result<GenerationResult, AppError> {
    loop {
        match next_event(generation).await {
            GenerationEvent::Token(_) => {}
            GenerationEvent::Finished(outcome) => return outcome,
        }
    }
}

#[test]
fn completion_metrics_follow_done_fields_and_bounds() {
    let fields = [
        "DONE", "8", "10", "4", "20", "length", "2", "4", "6", "100", "120", "3", "4", "1.5", "4",
        "1",
    ];
    let metrics = parse_completion_metrics(&fields, 8).expect("metrics");
    assert_eq!(metrics.generated_tokens, 8);
    assert_eq!(metrics.prompt_tokens, 10);
    assert_eq!(metrics.prefill_ms, 4.0);
    assert_eq!(metrics.decode_ms, 20.0);
    assert_eq!(metrics.finish, "length");
    assert_eq!(metrics.drafts_accepted, Some(2));
    assert_eq!(metrics.drafts_offered, Some(4));
    assert_eq!(metrics.prompt_tokens_reused, Some(6));
    assert_eq!(metrics.experts_from_vram, Some(100));
    assert_eq!(metrics.experts, Some(120));
    assert_eq!(metrics.ram_blobs, Some(3));
    assert_eq!(metrics.file_blobs, Some(4));
    assert_eq!(metrics.file_mb, Some(1.5));
    assert_eq!(metrics.prompt_tokens_read, Some(4));
    assert_eq!(metrics.offloaded, Some(1));
    assert_eq!(metrics.prefill_tokens_per_second, Some(1000.0));
    assert_eq!(metrics.decode_tokens_per_second, Some(400.0));
    assert_eq!(metrics.draft_acceptance_rate, Some(0.5));

    let legacy = parse_completion_metrics(&["DONE", "2", "20", "0", "0", "stop"], 2)
        .expect("legacy metrics");
    assert_eq!(legacy.finish, "stop");
    assert_eq!(legacy.drafts_accepted, None);
    assert_eq!(legacy.drafts_offered, None);
    assert_eq!(legacy.prompt_tokens_reused, None);
    assert_eq!(legacy.experts_from_vram, None);
    assert_eq!(legacy.experts, None);
    assert_eq!(legacy.ram_blobs, None);
    assert_eq!(legacy.file_blobs, None);
    assert_eq!(legacy.file_mb, None);
    assert_eq!(legacy.prompt_tokens_read, None);
    assert_eq!(legacy.offloaded, None);
    assert_eq!(legacy.prefill_tokens_per_second, None);
    assert_eq!(legacy.decode_tokens_per_second, None);
    assert_eq!(legacy.draft_acceptance_rate, None);
    let json = serde_json::to_value(&legacy).unwrap();
    assert!(json.get("drafts_accepted").is_none());

    assert!(parse_completion_metrics(&["DONE", "2", "20", "NaN", "0", "stop"], 2).is_none());
    assert!(parse_completion_metrics(&["DONE", "2", "20", "0", "NaN", "stop"], 2).is_none());
    assert!(parse_completion_metrics(&["DONE", "2", "20", "Inf", "0", "stop"], 2).is_none());
    assert!(parse_completion_metrics(&["DONE", "2", "20", "0", "0"], 2).is_none());
    assert!(parse_completion_metrics(&["DONE", "2", "x", "0", "0", "stop"], 2).is_none());

    let optional_nan = [
        "DONE", "2", "20", "4", "20", "stop", "0", "0", "0", "0", "0", "0", "0", "NaN",
    ];
    let metrics = parse_completion_metrics(&optional_nan, 2).expect("optional nan");
    assert_eq!(metrics.file_mb, None);

    let both_rates = [
        "DONE", "2", "10", "4", "20", "length", "0", "0", "6", "0", "0", "0", "0", "0", "4",
    ];
    let metrics = parse_completion_metrics(&both_rates, 2).expect("both rates");
    assert_eq!(metrics.prefill_tokens_per_second, Some(1000.0));

    let reused = ["DONE", "1", "10", "4", "2", "stop", "0", "0", "6"];
    let metrics = parse_completion_metrics(&reused, 1).expect("reused");
    assert_eq!(metrics.prefill_tokens_per_second, Some(1000.0));
    let too_reused = ["DONE", "1", "10", "4", "2", "stop", "0", "0", "11"];
    let metrics = parse_completion_metrics(&too_reused, 1).expect("too reused");
    assert_eq!(metrics.prefill_tokens_per_second, None);
    let too_accepted = ["DONE", "1", "10", "4", "2", "stop", "5", "4"];
    let metrics = parse_completion_metrics(&too_accepted, 1).expect("too accepted");
    assert_eq!(metrics.draft_acceptance_rate, None);
    let zeros = [
        "DONE", "0", "0", "0", "0", "stop", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0",
    ];
    let metrics = parse_completion_metrics(&zeros, 0).expect("zeros");
    assert_eq!(metrics.prefill_tokens_per_second, None);
    assert_eq!(metrics.decode_tokens_per_second, None);
    assert_eq!(metrics.draft_acceptance_rate, None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn token_frequency_tracks_and_commits_only_without_error() {
    tokio::time::timeout(Duration::from_secs(15), async {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("frequency.bin");
        let frequency = TokenFrequency::open(&path, vec![0u32; 300]).expect("frequency");
        assert_eq!(Arc::strong_count(&frequency), 1);
        let cfg = EngineConfig {
            executable: support("mock_engine.sh"),
            args: vec!["--native-test-arg".to_string()],
            dir: String::new(),
            frequency: Some(frequency.clone()),
            profile_lease: None,
        };
        let engine = Engine::start(cfg, Duration::from_secs(5)).await.unwrap();
        assert_eq!(Arc::strong_count(&frequency), 2);
        engine.set_progress_timeout(Duration::from_secs(2));
        engine.set_stop_grace(Duration::from_millis(500));

        let mut generation = start_generation(&engine, b"GEN 2 1,2\n").await;
        let (tokens, result) = collect_until_finished(&mut generation).await;
        assert_eq!(tokens, vec![79, 75]);
        assert!(result.is_ok());
        let counts = frequency.counts_snapshot();
        assert_eq!(counts[79], 1);
        assert_eq!(counts[75], 1);

        let mut generation = start_generation(&engine, b"GEN 5 1,2\n").await;
        assert!(matches!(
            next_event(&mut generation).await,
            GenerationEvent::Token(65)
        ));
        generation.cancel.cancel();
        let error = finish_generation(&mut generation).await.unwrap_err();
        assert!(error.is_canceled(), "{error}");
        let counts = frequency.counts_snapshot();
        assert_eq!(counts[65], 0);
        assert_eq!(counts[88], 0);

        let mut generation = start_generation(&engine, b"GEN 5 1,2\n").await;
        assert!(matches!(
            next_event(&mut generation).await,
            GenerationEvent::Token(65)
        ));
        generation.stop.cancel();
        let result = finish_generation(&mut generation).await.unwrap();
        assert_eq!(result.finish, "stop");
        let counts = frequency.counts_snapshot();
        assert_eq!(counts[65], 1);
        assert_eq!(counts[88], 0);

        engine.close().await;
        assert!(engine.closed());
        assert_eq!(Arc::strong_count(&frequency), 1);
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn close_releases_profile_lease_and_frequency_references() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let dir = tempfile::tempdir().unwrap();
        let lease_path = dir.path().join("profile.lock");
        let lease = Arc::new(lock_profile(&lease_path).expect("first lease"));
        assert!(lock_profile(&lease_path).is_err());
        let frequency_path = dir.path().join("frequency.bin");
        let frequency = TokenFrequency::open(&frequency_path, vec![0u32; 300]).expect("frequency");
        let cfg = EngineConfig {
            executable: support("mock_engine.sh"),
            args: vec!["--native-test-arg".to_string()],
            dir: String::new(),
            frequency: Some(frequency.clone()),
            profile_lease: Some(lease),
        };
        let engine = Engine::start(cfg, Duration::from_secs(5)).await.unwrap();
        assert_eq!(Arc::strong_count(&frequency), 2);
        assert!(lock_profile(&lease_path).is_err());
        engine.close().await;
        assert!(engine.closed());
        assert!(engine.is_closed());
        assert_eq!(engine.wait_error(), None);
        tokio::time::timeout(Duration::from_secs(1), engine.wait_closed())
            .await
            .unwrap();
        assert_eq!(Arc::strong_count(&frequency), 1);
        let second = lock_profile(&lease_path).expect("lease released after close");
        drop(second);
    })
    .await
    .unwrap();
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn profile_lock_inherited_by_child_after_parent_drop() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let dir = tempfile::tempdir().unwrap();
        let lease_path = dir.path().join("profile.lock");
        let lease = Arc::new(lock_profile(&lease_path).expect("first lease"));
        let cfg = EngineConfig {
            executable: support("mock_engine.sh"),
            args: vec!["--native-test-arg".to_string()],
            dir: String::new(),
            frequency: None,
            profile_lease: Some(lease.clone()),
        };
        let engine = Engine::start(cfg, Duration::from_secs(5)).await.unwrap();
        // Drop both the Arc and EngineConfig; only the child process holds the inherited fd now.
        drop(lease);
        assert!(
            lock_profile(&lease_path).is_err(),
            "child process must retain flock after parent drops lease"
        );
        engine.close().await;
        let second = lock_profile(&lease_path).expect("lease released when child exited");
        drop(second);
    })
    .await
    .unwrap();
}
