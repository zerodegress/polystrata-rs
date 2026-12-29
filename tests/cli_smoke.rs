use std::fs::File;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use polystrata_rs::gguf::{ArenaStrings, TokenizerMetadata};
use polystrata_rs::tokenizer::byte_alphabet;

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
        .map(|value| value.to_string()),
    );
    let mut types = vec![0u32; 256];
    types.extend_from_slice(&[3, 3, 4, 4, 1, 1, 1, 1]);
    let merges: Vec<String> = ["h e", "he l", "l o", "hel lo"]
        .iter()
        .map(|value| value.to_string())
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

fn write_config(dir: &Path, model: &Path, script: &Path) -> std::path::PathBuf {
    let path = dir.join("config.json");
    let config = serde_json::json!({
        "model_id": "test",
        "listen": "127.0.0.1:0",
        "max_tokens": 8,
        "max_request_bytes": 4096,
        "startup_timeout_seconds": 5,
        "progress_timeout_seconds": 5,
        "data_dir": "-",
        "tokenizer_gguf": model.to_string_lossy(),
        "engine": {
            "executable": "bash",
            "args": [script.to_string_lossy()],
            "cwd": dir.to_string_lossy()
        }
    });
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    path
}

fn http(addr: &str, request: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).unwrap();
    String::from_utf8_lossy(&response).into_owned()
}

fn wait_for_port(log: &Path) -> String {
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        if let Ok(text) = std::fs::read_to_string(log) {
            if let Some(index) = text.find("at http://127.0.0.1:") {
                let rest = &text[index + "at http://".len()..];
                if let Some(end) = rest.find("/v1") {
                    return rest[..end].to_string();
                }
            }
        }
        assert!(Instant::now() < deadline, "server did not become ready");
        std::thread::sleep(Duration::from_millis(25));
    }
}

#[cfg(unix)]
fn terminate(child: &mut Child) {
    let status = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(status.success());
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success(), "server exit: {status:?}");
            return;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("server did not exit on SIGTERM");
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

#[test]
fn binary_check_config_and_http_smoke() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    std::fs::write(&model, gguf_fixture(&tokenizer_metadata())).unwrap();
    let script = Path::new("tests/support/mock_engine.sh")
        .canonicalize()
        .unwrap();
    let config = write_config(dir.path(), &model, &script);
    let binary = env!("CARGO_BIN_EXE_polystrata-rs");

    let checked = Command::new(binary)
        .args(["-config", config.to_str().unwrap(), "-check-config"])
        .output()
        .unwrap();
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stderr)
    );
    let stdout = String::from_utf8_lossy(&checked.stdout);
    assert!(stdout.contains("qwen4 tokenizer loaded from"), "{stdout}");
    assert!(stdout.contains("(264 tokens)"), "{stdout}");

    let invalid = Command::new(binary)
        .args([
            "-config",
            config.to_str().unwrap(),
            "-addr",
            "0.0.0.0:50051",
        ])
        .output()
        .unwrap();
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("gRPC requires a loopback IP"));

    let log_path = dir.path().join("server.log");
    let log = File::create(&log_path).unwrap();
    let log_clone = log.try_clone().unwrap();
    let mut child = Command::new(binary)
        .args(["-config", config.to_str().unwrap()])
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log_clone))
        .spawn()
        .unwrap();
    let addr = wait_for_port(&log_path);

    let health = http(
        &addr,
        "GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
    );
    assert!(health.starts_with("HTTP/1.1 200"), "{health}");
    assert!(health.contains("\"status\":\"ok\""), "{health}");
    assert!(health.contains("\"context_size\":512"), "{health}");

    let models = http(
        &addr,
        "GET /v1/models HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
    );
    assert!(models.starts_with("HTTP/1.1 200"), "{models}");
    assert!(models.contains("\"id\":\"test\""), "{models}");

    let tokenize_body = r#"{"content":"Hi"}"#;
    let tokenize = http(
        &addr,
        &format!(
            "POST /tokenize HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            tokenize_body.len(),
            tokenize_body
        ),
    );
    assert!(tokenize.starts_with("HTTP/1.1 200"), "{tokenize}");
    assert!(tokenize.contains("\"tokens\":[72,105]"), "{tokenize}");
    assert!(tokenize.contains("\"count\":2"), "{tokenize}");

    let chat_body =
        r#"{"model":"test","messages":[{"role":"user","content":"Hi"}],"max_tokens":2}"#;
    let chat = http(
        &addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            chat_body.len(),
            chat_body
        ),
    );
    assert!(chat.starts_with("HTTP/1.1 200"), "{chat}");
    assert!(chat.contains("\"content\":\"OK\""), "{chat}");
    assert!(chat.contains("\"finish_reason\":\"length\""), "{chat}");
    assert!(chat.contains("\"prompt_tokens\":20"), "{chat}");

    let stream_body = r#"{"model":"test","messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"stream":true,"stream_options":{"include_usage":true}}"#;
    let stream = http(
        &addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            stream_body.len(),
            stream_body
        ),
    );
    assert!(stream.starts_with("HTTP/1.1 200"), "{stream}");
    assert!(stream.contains("text/event-stream"), "{stream}");
    assert!(stream.contains("\"content\":\"O\""), "{stream}");
    assert!(stream.contains("\"completion_tokens\":2"), "{stream}");
    assert!(stream.contains("data: [DONE]"), "{stream}");

    #[cfg(unix)]
    terminate(&mut child);
    #[cfg(not(unix))]
    {
        let _ = child.kill();
        let _ = child.wait();
    }
    let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
    assert!(!log_text.contains("panicked"), "{log_text}");
}

#[test]
fn cli_go_flag_compatibility_and_sigterm_during_startup() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    std::fs::write(&model, gguf_fixture(&tokenizer_metadata())).unwrap();
    let script = Path::new("tests/support/silent_engine.sh")
        .canonicalize()
        .unwrap();
    let config = write_config(dir.path(), &model, &script);
    let binary = env!("CARGO_BIN_EXE_polystrata-rs");

    // Repeated -config (last wins).
    let repeated = Command::new(binary)
        .args([
            "-config",
            "does-not-exist.json",
            "-config",
            config.to_str().unwrap(),
            "-check-config=true",
        ])
        .output()
        .unwrap();
    assert!(
        repeated.status.success(),
        "{}",
        String::from_utf8_lossy(&repeated.stderr)
    );

    // -check-config=true -check-config=false => false (attempts to start instead of check-config).
    let toggled = Command::new(binary)
        .args([
            "-config",
            "does-not-exist.json",
            "-check-config=true",
            "-check-config=false",
        ])
        .output()
        .unwrap();
    assert_eq!(toggled.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&toggled.stderr).contains("does-not-exist.json"));

    // Hyphen-prefixed flag value and positional terminator.
    let hyphen_val = Command::new(binary)
        .args(["-config", "-weird.json", "-check-config"])
        .output()
        .unwrap();
    assert_eq!(hyphen_val.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&hyphen_val.stderr).contains("-weird.json"));

    let pos = Command::new(binary)
        .args([
            "-config",
            config.to_str().unwrap(),
            "-check-config",
            "--",
            "-unknown",
        ])
        .output()
        .unwrap();
    assert!(pos.status.success());

    // Triple dash, -hfoo, -V rejected with exit 2; -h prints to stderr with exit 0.
    for bad in [
        vec!["---check-config=true"],
        vec!["-hfoo"],
        vec!["-V"],
        vec!["-check-config=TrUe"],
    ] {
        let out = Command::new(binary).args(&bad).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "{bad:?}");
    }
    let help = Command::new(binary).args(["-h"]).output().unwrap();
    assert_eq!(help.status.code(), Some(0));
    assert!(help.stdout.is_empty());
    assert!(String::from_utf8_lossy(&help.stderr).contains("Usage of"));

    // SIGTERM during slow engine startup exits promptly (< 3s).
    #[cfg(unix)]
    {
        let slow_cfg = dir.path().join("slow.json");
        std::fs::write(
            &slow_cfg,
            serde_json::to_vec(&serde_json::json!({
                "model_id": "test",
                "listen": "127.0.0.1:0",
                "startup_timeout_seconds": 30,
                "data_dir": "-",
                "tokenizer_gguf": model.to_string_lossy(),
                "engine": {
                    "executable": "bash",
                    "args": [script.to_string_lossy()],
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let mut child = Command::new(binary)
            .args(["-config", slow_cfg.to_str().unwrap()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        std::thread::sleep(Duration::from_millis(200));
        let start = Instant::now();
        let status = Command::new("kill")
            .args(["-TERM", &child.id().to_string()])
            .status()
            .unwrap();
        assert!(status.success());
        let deadline = start + Duration::from_secs(3);
        loop {
            if let Some(exit) = child.try_wait().unwrap() {
                assert!(
                    exit.success(),
                    "unexpected exit on startup SIGTERM: {exit:?}"
                );
                break;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("SIGTERM during startup hung");
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }
}
