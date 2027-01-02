use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use polystrata_rs::config::VisionConfig;
use polystrata_rs::error::AppError;
use polystrata_rs::types::{ChatMessage, ChatRequest, ContentPart};
use polystrata_rs::vision::{
    append_record, image_bytes, validate_record, VisionCleanup, VisionEncoder,
};

fn image_part(source: &str) -> ContentPart {
    ContentPart {
        source: source.to_string(),
        image: true,
        ..Default::default()
    }
}

fn text_part(text: &str) -> ContentPart {
    ContentPart {
        text: text.to_string(),
        ..Default::default()
    }
}

fn request_with_parts(parts: Vec<ContentPart>) -> ChatRequest {
    ChatRequest {
        messages: vec![ChatMessage {
            role: "user".to_string(),
            parts,
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn request_with_images(sources: &[&str]) -> ChatRequest {
    request_with_parts(sources.iter().map(|source| image_part(source)).collect())
}

fn sample_record(rows: u32, width: u32, height: u32, row_width: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0x31455653u32.to_le_bytes());
    bytes.extend_from_slice(&rows.to_le_bytes());
    bytes.extend_from_slice(&width.to_le_bytes());
    bytes.extend_from_slice(&height.to_le_bytes());
    bytes.extend_from_slice(&row_width.to_le_bytes());
    bytes.resize(20 + rows as usize * row_width as usize * 4, 0);
    bytes
}

fn write_stub(dir: &Path, name: &str, script: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, script).unwrap();
    let mut permissions = fs::metadata(&path).unwrap().permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&path, permissions).unwrap();
    path
}

fn stub_config(executable: &Path, args: Vec<String>) -> VisionConfig {
    VisionConfig {
        executable: executable.to_string_lossy().into_owned(),
        mmproj: "mmproj.gguf".to_string(),
        args,
        limit: 0,
        disabled: false,
    }
}

const OK_TWO_SCRIPT: &str = r#"#!/bin/sh
printf 'READY stub\n'
marker="$3"
while IFS= read -r line; do
  case "$line" in
    QUIT*)
      if [ -n "$marker" ]; then printf 'quit\n' > "$marker"; fi
      exit 0
      ;;
    ENC*)
      set -- $line
      printf '\123\126\105\061\002\000\000\000\002\000\000\000\001\000\000\000\001\000\000\000' > "$3"
      printf '\000\000\000\000\000\000\000\000' >> "$3"
      printf 'OK 2\n'
      ;;
  esac
done
"#;

const POLY20_SCRIPT: &str = r#"#!/bin/sh
printf 'READY 1024 own shm=1\n'
while IFS= read -r line; do
  case "$line" in
    QUIT*) exit 0 ;;
    ENC*)
      set -- $line
      printf '\123\126\105\061\002\000\000\000\002\000\000\000\001\000\000\000\001\000\000\000' > "$3"
      printf '\000\000\000\000\000\000\000\000' >> "$3"
      printf 'OK 2 1 1 5 grid=1x1\n'
      ;;
  esac
done
"#;

#[test]
fn test_image_bytes_decoding() {
    let jpeg_prefix = vec![0xff, 0xd8, 0xff];
    assert_eq!(image_bytes("/9j/").unwrap(), jpeg_prefix);
    assert_eq!(image_bytes("  /9j/\n").unwrap(), jpeg_prefix);
    assert_eq!(
        image_bytes("data:image/jpeg;base64,/9j/").unwrap(),
        jpeg_prefix
    );
    assert_eq!(
        image_bytes("data:image/png;base64,/9j/").unwrap(),
        jpeg_prefix
    );
    for source in [
        "",
        "!!!!",
        "data:image/png;base64,",
        "data:text/plain;base64,/9j/",
        "data:image/png,/9j/",
        "data:image/png;base64",
    ] {
        assert!(image_bytes(source).unwrap_err().is_image_input());
    }
    assert_eq!(
        image_bytes("data:text/plain;base64,/9j/").unwrap_err(),
        AppError::image_input("expected a base64 image data URL")
    );
    assert_eq!(
        image_bytes("!!!!").unwrap_err(),
        AppError::image_input("expected an inline base64 image")
    );
    assert_eq!(
        image_bytes("data:image/png;base64,").unwrap_err(),
        AppError::image_input("expected an inline base64 image")
    );
}

#[test]
fn test_inline_image_mapping() {
    let message: ChatMessage = serde_json::from_str(
        r#"{"role":"user","content":[{"type":"image_url","image_url":{"url":"/9j/"}},{"type":"text","text":"after"}]}"#,
    )
    .unwrap();
    assert_eq!(message.parts.len(), 2);
    assert!(message.parts[0].image);
    assert_eq!(message.parts[0].source, "/9j/");
    assert!(!message.parts[1].image);
    assert_eq!(message.parts[1].text, "after");
    assert_eq!(message.content, "after");
}

#[test]
fn test_vision_records() {
    let dir = tempfile::tempdir().unwrap();
    let record = sample_record(2, 2, 1, 1);
    let path = dir.path().join("record");
    fs::write(&path, &record).unwrap();
    validate_record(&path, 2).unwrap();
    assert_eq!(
        validate_record(&path, 3).unwrap_err(),
        AppError::other("invalid vision embedding record")
    );
    let mut joined = Vec::new();
    append_record(&mut joined, &path, 2).unwrap();
    assert_eq!(joined, record);
    assert!(append_record(&mut joined, &path, 3).is_err());
    assert_eq!(joined, record);
    let mut bad_magic = record.clone();
    bad_magic[0] = b'X';
    fs::write(&path, &bad_magic).unwrap();
    assert!(validate_record(&path, 2).is_err());
    let mut short = PathBuf::from(&path);
    short.set_file_name("short");
    fs::write(&short, &record[..27]).unwrap();
    assert!(validate_record(&short, 2).is_err());
    let mut wrong_rows = sample_record(2, 1, 1, 1);
    fs::write(&path, &wrong_rows).unwrap();
    assert!(validate_record(&path, 2).is_err());
    wrong_rows[16..20].copy_from_slice(&0u32.to_le_bytes());
    fs::write(&path, &wrong_rows).unwrap();
    assert!(validate_record(&path, 2).is_err());
    let huge_rows = (1u32 << 20) + 1;
    let mut huge = Vec::new();
    huge.extend_from_slice(&0x31455653u32.to_le_bytes());
    huge.extend_from_slice(&huge_rows.to_le_bytes());
    huge.extend_from_slice(&1u32.to_le_bytes());
    huge.extend_from_slice(&1u32.to_le_bytes());
    huge.extend_from_slice(&1u32.to_le_bytes());
    fs::write(&path, &huge).unwrap();
    assert!(validate_record(&path, i64::from(huge_rows)).is_err());
}

#[tokio::test]
async fn test_vision_rows_and_embeddings_with_stub() {
    let dir = tempfile::tempdir().unwrap();
    let stub = write_stub(dir.path(), "vision-stub.sh", OK_TWO_SCRIPT);
    let encoder = VisionEncoder::new(stub_config(&stub, Vec::new()), Duration::from_secs(5));
    let mut request = request_with_parts(vec![
        text_part("one <|image_pad|>"),
        image_part("/9j/"),
        text_part("two"),
        image_part("/9j/"),
    ]);
    let cleanup = encoder.encode_images(&mut request, 10).await.unwrap();
    assert_eq!(request.messages[0].parts[1].rows, 2);
    assert_eq!(request.messages[0].parts[3].rows, 2);
    let picture = PathBuf::from(&request.picture_file);
    assert_eq!(picture.file_name().unwrap(), "embeddings");
    let record = sample_record(2, 2, 1, 1);
    let mut expected = record.clone();
    expected.extend_from_slice(&record);
    assert_eq!(fs::read(&picture).unwrap(), expected);
    let work_dir = picture.parent().unwrap();
    for i in 0..2 {
        let image_path = work_dir.join(format!("image{i}"));
        assert_eq!(fs::read(&image_path).unwrap(), vec![0xff, 0xd8, 0xff]);
        assert_eq!(
            fs::metadata(&image_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let rec_path = work_dir.join(format!("record{i}"));
        validate_record(&rec_path, 2).unwrap();
    }
    let work_dir = work_dir.to_path_buf();
    drop(cleanup);
    assert!(!work_dir.exists());
    encoder.close().await;
    let mut closed_request = request_with_images(&["/9j/"]);
    let err = encoder
        .encode_images(&mut closed_request, 10)
        .await
        .unwrap_err();
    assert_eq!(
        err,
        AppError::Unavailable("inference engine is unavailable".to_string())
    );
}

#[tokio::test]
async fn test_vision_prompt_budget_and_single_record() {
    let dir = tempfile::tempdir().unwrap();
    let stub = write_stub(dir.path(), "vision-stub.sh", OK_TWO_SCRIPT);
    let encoder = VisionEncoder::new(stub_config(&stub, Vec::new()), Duration::from_secs(5));
    let mut single = request_with_images(&["/9j/"]);
    assert_eq!(
        encoder.encode_images(&mut single, 1).await.unwrap_err(),
        AppError::PromptTooLong
    );
    assert_eq!(single.messages[0].parts[0].rows, 0);
    assert_eq!(single.picture_file, "");
    let cleanup = encoder.encode_images(&mut single, 2).await.unwrap();
    assert_eq!(single.messages[0].parts[0].rows, 2);
    let record = PathBuf::from(&single.picture_file);
    assert_eq!(record.file_name().unwrap(), "record0");
    validate_record(&record, 2).unwrap();
    drop(cleanup);
    let mut multi = request_with_images(&["/9j/", "/9j/"]);
    let err = encoder.encode_images(&mut multi, 3).await.unwrap_err();
    assert_eq!(err, AppError::PromptTooLong);
    assert_eq!(multi.messages[0].parts[0].rows, 2);
    assert_eq!(multi.messages[0].parts[1].rows, 0);
    assert_eq!(multi.picture_file, "");
    let cleanup = encoder.encode_images(&mut multi, 4).await.unwrap();
    assert_eq!(multi.messages[0].parts[1].rows, 2);
    assert!(Path::new(&multi.picture_file).exists());
    drop(cleanup);
    encoder.close().await;
}

#[tokio::test]
async fn test_vision_accepts_poly20_ready_and_ok_extras() {
    let dir = tempfile::tempdir().unwrap();
    let stub = write_stub(dir.path(), "poly20-stub.sh", POLY20_SCRIPT);
    let encoder = VisionEncoder::new(stub_config(&stub, Vec::new()), Duration::from_secs(5));
    let mut request = request_with_images(&["/9j/"]);
    let cleanup = encoder.encode_images(&mut request, 4).await.unwrap();
    assert_eq!(request.messages[0].parts[0].rows, 2);
    drop(cleanup);
    encoder.close().await;
}

#[tokio::test]
async fn test_vision_config_and_input_errors() {
    let no_images = request_with_parts(vec![text_part("hello")]);
    let disabled = VisionConfig {
        executable: "vision".to_string(),
        mmproj: "mmproj.gguf".to_string(),
        limit: 0,
        disabled: true,
        ..Default::default()
    };
    let encoder = VisionEncoder::new(disabled, Duration::from_secs(1));
    let mut no_images = no_images;
    let cleanup: VisionCleanup = encoder.encode_images(&mut no_images, 4).await.unwrap();
    drop(cleanup);
    let mut images = request_with_images(&["/9j/"]);
    let err = encoder.encode_images(&mut images, 4).await.unwrap_err();
    assert_eq!(
        err,
        AppError::image_input("image input requires an enabled vision encoder and projector")
    );
    let missing_executable = VisionConfig {
        executable: String::new(),
        mmproj: "mmproj.gguf".to_string(),
        ..Default::default()
    };
    let encoder = VisionEncoder::new(missing_executable, Duration::from_secs(1));
    let err = encoder.encode_images(&mut images, 4).await.unwrap_err();
    assert_eq!(
        err.to_string(),
        "invalid image input: image input requires an enabled vision encoder and projector"
    );
    let missing_mmproj = VisionConfig {
        executable: "vision".to_string(),
        ..Default::default()
    };
    let encoder = VisionEncoder::new(missing_mmproj, Duration::from_secs(1));
    let err = encoder.encode_images(&mut images, 4).await.unwrap_err();
    assert!(err.is_image_input());
    let too_many = VisionConfig {
        executable: "vision".to_string(),
        mmproj: "mmproj.gguf".to_string(),
        limit: 1,
        disabled: false,
        ..Default::default()
    };
    let encoder = VisionEncoder::new(too_many, Duration::from_secs(1));
    let mut two = request_with_images(&["/9j/", "/9j/"]);
    let err = encoder.encode_images(&mut two, 4).await.unwrap_err();
    assert_eq!(err, AppError::image_input("too many images"));
    let enabled = VisionConfig {
        executable: "/bin/true".to_string(),
        mmproj: "mmproj.gguf".to_string(),
        ..Default::default()
    };
    let encoder = VisionEncoder::new(enabled, Duration::from_secs(1));
    let mut bad_url = request_with_images(&["data:text/plain;base64,/9j/"]);
    assert_eq!(
        encoder.encode_images(&mut bad_url, 4).await.unwrap_err(),
        AppError::image_input("expected a base64 image data URL")
    );
    let mut bad_base64 = request_with_images(&["not base64"]);
    assert_eq!(
        encoder.encode_images(&mut bad_base64, 4).await.unwrap_err(),
        AppError::image_input("expected an inline base64 image")
    );
}

#[tokio::test]
async fn test_vision_encoder_error_responses() {
    let dir = tempfile::tempdir().unwrap();
    let err_script = write_stub(
        dir.path(),
        "err.sh",
        "#!/bin/sh\nprintf 'READY stub\\n'\nwhile IFS= read -r line; do\n  case \"$line\" in\n    QUIT*) exit 0 ;;\n    ENC*) printf 'ERR bad pixels\\n' ;;\n  esac\ndone\n",
    );
    let encoder = VisionEncoder::new(stub_config(&err_script, Vec::new()), Duration::from_secs(2));
    let mut request = request_with_images(&["/9j/"]);
    let err = encoder.encode_images(&mut request, 4).await.unwrap_err();
    assert_eq!(err, AppError::image_input("ERR bad pixels"));
    assert_eq!(err.to_string(), "invalid image input: ERR bad pixels");
    encoder.close().await;
    let zero_script = write_stub(
        dir.path(),
        "zero.sh",
        "#!/bin/sh\nprintf 'READY stub\\n'\nwhile IFS= read -r line; do\n  case \"$line\" in\n    QUIT*) exit 0 ;;\n    ENC*) printf 'OK 0\\n' ;;\n  esac\ndone\n",
    );
    let encoder = VisionEncoder::new(
        stub_config(&zero_script, Vec::new()),
        Duration::from_secs(2),
    );
    let mut request = request_with_images(&["/9j/"]);
    let err = encoder.encode_images(&mut request, 4).await.unwrap_err();
    assert!(
        matches!(err, AppError::Other(ref message) if message.contains("vision encoder: OK 0"))
    );
    encoder.close().await;
    let bad_ready = write_stub(
        dir.path(),
        "bad-ready.sh",
        "#!/bin/sh\nprintf 'HELLO\\n'\nexit 0\n",
    );
    let encoder = VisionEncoder::new(stub_config(&bad_ready, Vec::new()), Duration::from_secs(2));
    let mut request = request_with_images(&["/9j/"]);
    let err = encoder.encode_images(&mut request, 4).await.unwrap_err();
    assert!(
        matches!(err, AppError::Other(ref message) if message.starts_with("invalid vision encoder response: HELLO"))
    );
}

#[tokio::test]
async fn test_vision_timeouts_and_quit_marker() {
    let dir = tempfile::tempdir().unwrap();
    let slow_ready = write_stub(
        dir.path(),
        "slow-ready.sh",
        "#!/bin/sh\nsleep 2\nprintf 'READY late\\n'\n",
    );
    let encoder = VisionEncoder::new(
        stub_config(&slow_ready, Vec::new()),
        Duration::from_millis(300),
    );
    let mut request = request_with_images(&["/9j/"]);
    let err = encoder.encode_images(&mut request, 4).await.unwrap_err();
    assert_eq!(
        err,
        AppError::other("vision encoder timed out before READY")
    );
    let slow_enc = write_stub(
        dir.path(),
        "slow-enc.sh",
        "#!/bin/sh\nprintf 'READY stub\\n'\nIFS= read -r line\nsleep 1\nprintf 'OK 2\\n'\n",
    );
    let encoder = VisionEncoder::new(
        stub_config(&slow_enc, Vec::new()),
        Duration::from_millis(400),
    );
    let mut request = request_with_images(&["/9j/"]);
    let err = encoder.encode_images(&mut request, 4).await.unwrap_err();
    assert_eq!(err, AppError::other("vision encoder timed out"));
    let marker = dir.path().join("quit-marker");
    let stub = write_stub(dir.path(), "quit-stub.sh", OK_TWO_SCRIPT);
    let encoder = VisionEncoder::new(
        stub_config(&stub, vec![marker.to_string_lossy().into_owned()]),
        Duration::from_secs(2),
    );
    let mut request = request_with_images(&["/9j/"]);
    let cleanup = encoder.encode_images(&mut request, 4).await.unwrap();
    assert!(!marker.exists());
    encoder.close().await;
    assert_eq!(fs::read_to_string(&marker).unwrap(), "quit\n");
    drop(cleanup);
}

#[tokio::test]
async fn test_vision_idle_timeout_sends_quit_and_cancel_recovers() {
    let dir = tempfile::tempdir().unwrap();
    let marker = dir.path().join("idle-quit-marker");
    let stub = write_stub(dir.path(), "idle-quit-stub.sh", OK_TWO_SCRIPT);
    let encoder = VisionEncoder::new(
        stub_config(&stub, vec![marker.to_string_lossy().into_owned()]),
        Duration::from_secs(2),
    );
    encoder.set_idle_timeout(Duration::from_millis(120));
    let mut request = request_with_images(&["/9j/"]);
    let cleanup = encoder.encode_images(&mut request, 4).await.unwrap();
    assert!(!marker.exists());
    tokio::time::sleep(Duration::from_millis(350)).await;
    assert_eq!(
        fs::read_to_string(&marker).expect("idle timeout must send QUIT"),
        "quit\n"
    );
    drop(cleanup);
    encoder.close().await;

    let cancel_script = write_stub(
        dir.path(),
        "cancel-enc.sh",
        r#"#!/bin/sh
printf 'READY stub\n'
while IFS= read -r line; do
  case "$line" in
    QUIT*) exit 0 ;;
    ENC*)
      set -- $line
      if [ "$(cat "$2" 2>/dev/null || true)" = "SLOW" ]; then
        sleep 10
        exit 0
      fi
      printf '\123\126\105\061\002\000\000\000\002\000\000\000\001\000\000\000\001\000\000\000' > "$3"
      printf '\000\000\000\000\000\000\000\000' >> "$3"
      printf 'OK 2\n'
      ;;
  esac
done
"#,
    );
    let encoder = VisionEncoder::new(
        stub_config(&cancel_script, Vec::new()),
        Duration::from_secs(10),
    );
    let cancel = polystrata_rs::cancel::Cancellation::new();
    let shutdown = polystrata_rs::cancel::Cancellation::new();
    let cancel_trigger = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        cancel_trigger.cancel();
    });
    let mut slow_req = request_with_images(&["U0xPVw=="]); // base64("SLOW")
    let err = tokio::time::timeout(
        Duration::from_secs(5),
        encoder.encode_images_with_cancel(&mut slow_req, 4, &cancel, &shutdown),
    )
    .await
    .expect("cancel must not hang")
    .unwrap_err();
    assert!(err.is_canceled(), "{err}");
    let mut ok_req = request_with_images(&["/9j/"]);
    let cleanup = encoder.encode_images(&mut ok_req, 4).await.unwrap();
    assert_eq!(ok_req.messages[0].parts[0].rows, 2);
    drop(cleanup);
    encoder.close().await;
}
