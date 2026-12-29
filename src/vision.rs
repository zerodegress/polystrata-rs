use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::alphabet::STANDARD as BASE64_ALPHABET;
use base64::engine::general_purpose::GeneralPurpose;
use base64::engine::GeneralPurposeConfig;
use base64::Engine;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinHandle;

use crate::cancel::Cancellation;
use crate::config::VisionConfig;
use crate::error::AppError;
use crate::types::ChatRequest;

const BASE64_GO_STANDARD: GeneralPurpose = GeneralPurpose::new(
    &BASE64_ALPHABET,
    GeneralPurposeConfig::new().with_decode_allow_trailing_bits(true),
);

#[derive(Debug, Default)]
pub struct VisionCleanup {
    path: Option<PathBuf>,
}

impl Drop for VisionCleanup {
    fn drop(&mut self) {
        if let Some(path) = &self.path {
            let _ = fs::remove_dir_all(path);
        }
    }
}

struct VisionInner {
    cfg: VisionConfig,
    timeout_ns: AtomicU64,
    idle_timeout_ns: AtomicU64,
    mu: AsyncMutex<State>,
}

struct State {
    closed: bool,
    dirty: bool,
    idle_gen: u64,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stdout: Option<BufReader<ChildStdout>>,
    idle_task: Option<JoinHandle<()>>,
}

impl State {
    fn new() -> Self {
        Self {
            closed: false,
            dirty: false,
            idle_gen: 0,
            child: None,
            stdin: None,
            stdout: None,
            idle_task: None,
        }
    }
}

pub struct VisionEncoder {
    inner: Arc<VisionInner>,
}

impl VisionEncoder {
    pub fn new(cfg: VisionConfig, timeout: Duration) -> Self {
        let timeout = if timeout.is_zero() {
            crate::engine::DEFAULT_PROGRESS_TIMEOUT
        } else {
            timeout
        };
        Self {
            inner: Arc::new(VisionInner {
                cfg,
                timeout_ns: AtomicU64::new(duration_ns(timeout)),
                idle_timeout_ns: AtomicU64::new(duration_ns(Duration::from_secs(120))),
                mu: AsyncMutex::new(State::new()),
            }),
        }
    }

    pub fn set_timeout(&self, duration: Duration) {
        let timeout = if duration.is_zero() {
            crate::engine::DEFAULT_PROGRESS_TIMEOUT
        } else {
            duration
        };
        self.inner
            .timeout_ns
            .store(duration_ns(timeout), Ordering::SeqCst);
    }

    pub fn set_idle_timeout(&self, duration: Duration) {
        self.inner
            .idle_timeout_ns
            .store(duration_ns(duration), Ordering::SeqCst);
    }

    pub async fn encode_images(
        &self,
        request: &mut ChatRequest,
        limit: isize,
    ) -> Result<VisionCleanup, AppError> {
        let cancel = Cancellation::new();
        let shutdown = Cancellation::new();
        self.encode_images_with_cancel(request, limit, &cancel, &shutdown)
            .await
    }

    pub async fn encode_images_with_cancel(
        &self,
        request: &mut ChatRequest,
        limit: isize,
        cancel: &Cancellation,
        shutdown: &Cancellation,
    ) -> Result<VisionCleanup, AppError> {
        let mut images = Vec::new();
        for (message_index, message) in request.messages.iter().enumerate() {
            for (part_index, part) in message.parts.iter().enumerate() {
                if part.image {
                    images.push((message_index, part_index));
                }
            }
        }
        if images.is_empty() {
            return Ok(VisionCleanup::default());
        }
        let cfg = &self.inner.cfg;
        if cfg.disabled || cfg.mmproj.is_empty() || cfg.executable.is_empty() {
            return Err(AppError::image_input(
                "image input requires an enabled vision encoder and projector",
            ));
        }
        if cfg.limit > 0 && images.len() as i64 > cfg.limit {
            return Err(AppError::image_input("too many images"));
        }
        let dir = vision_temp_dir().map_err(AppError::from)?;
        if dir
            .to_string_lossy()
            .chars()
            .any(|character| matches!(character, ' ' | '\t' | '\r' | '\n' | '='))
        {
            let _ = fs::remove_dir_all(&dir);
            return Err(AppError::other(
                "GENI requires a temporary path without whitespace or equals signs",
            ));
        }
        let cleanup = VisionCleanup {
            path: Some(dir.clone()),
        };
        let mut state = tokio::select! {
            biased;
            _ = shutdown.cancelled() => return Err(AppError::unavailable()),
            _ = cancel.cancelled() => return Err(AppError::Canceled),
            guard = self.inner.mu.lock() => guard,
        };
        if state.closed || shutdown.is_cancelled() {
            return Err(AppError::unavailable());
        }
        if cancel.is_cancelled() {
            return Err(AppError::Canceled);
        }
        if state.dirty {
            self.inner.stop_locked(&mut state).await;
        }
        let result = self
            .inner
            .encode_all(&mut state, request, &images, &dir, limit, cancel, shutdown)
            .await;
        self.inner.reset_idle_locked(&mut state);
        result?;
        Ok(cleanup)
    }

    pub async fn close(&self) {
        let mut state = self.inner.mu.lock().await;
        state.closed = true;
        self.inner.stop_locked(&mut state).await;
    }
}

impl VisionInner {
    fn timeout(&self) -> Duration {
        duration_from_ns(self.timeout_ns.load(Ordering::SeqCst))
    }

    fn reset_idle_locked(self: &Arc<Self>, state: &mut State) {
        state.idle_gen = state.idle_gen.wrapping_add(1);
        let expected_gen = state.idle_gen;
        if let Some(task) = state.idle_task.take() {
            task.abort();
        }
        let idle = duration_from_ns(self.idle_timeout_ns.load(Ordering::SeqCst));
        if idle.is_zero() {
            return;
        }
        let weak = Arc::downgrade(self);
        let task = tokio::spawn(async move {
            tokio::time::sleep(idle).await;
            if let Some(inner) = weak.upgrade() {
                let mut state = inner.mu.lock().await;
                if state.idle_gen != expected_gen {
                    return;
                }
                state.idle_task = None;
                inner.stop_process_locked(&mut state).await;
            }
        });
        state.idle_task = Some(task);
    }

    #[allow(clippy::too_many_arguments)]
    async fn encode_all(
        self: &Arc<Self>,
        state: &mut State,
        request: &mut ChatRequest,
        images: &[(usize, usize)],
        dir: &Path,
        mut limit: isize,
        cancel: &Cancellation,
        shutdown: &Cancellation,
    ) -> Result<(), AppError> {
        let mut records = Vec::with_capacity(images.len());
        let mut row_counts = Vec::with_capacity(images.len());
        for (index, &(message_index, part_index)) in images.iter().enumerate() {
            let source = request.messages[message_index].parts[part_index]
                .source
                .clone();
            let data = image_bytes(&source)?;
            let image_path = dir.join(format!("image{index}"));
            write_private(&image_path, &data).map_err(AppError::from)?;
            let record_path = dir.join(format!("record{index}"));
            let line = self
                .encode_one(state, &image_path, &record_path, cancel, shutdown)
                .await?;
            if line.starts_with("ERR ") {
                return Err(AppError::image_input(truncate_text(&line, 512)));
            }
            let rows = parse_ok_rows(&line).ok_or_else(|| {
                AppError::other(format!("vision encoder: {}", truncate_text(&line, 512)))
            })?;
            if rows as i128 > limit as i128 {
                return Err(AppError::PromptTooLong);
            }
            limit -= rows as isize;
            request.messages[message_index].parts[part_index].rows = rows;
            records.push(record_path);
            row_counts.push(rows);
        }
        if records.len() == 1 {
            validate_record(&records[0], row_counts[0])?;
            request.picture_file = records[0].to_string_lossy().into_owned();
            return Ok(());
        }
        let embeddings = dir.join("embeddings");
        let mut output = File::create(&embeddings).map_err(AppError::from)?;
        for (record, rows) in records.iter().zip(row_counts.iter()) {
            append_record(&mut output, record, *rows)?;
        }
        drop(output);
        request.picture_file = embeddings.to_string_lossy().into_owned();
        Ok(())
    }

    async fn start(
        &self,
        state: &mut State,
        cancel: &Cancellation,
        shutdown: &Cancellation,
    ) -> Result<(), AppError> {
        if state.child.is_some() {
            return Ok(());
        }
        if shutdown.is_cancelled() {
            return Err(AppError::unavailable());
        }
        if cancel.is_cancelled() {
            return Err(AppError::Canceled);
        }
        let mut args = vec!["--mmproj".to_string(), self.cfg.mmproj.clone()];
        args.extend(self.cfg.args.iter().cloned());
        let mut command = Command::new(&self.cfg.executable);
        command
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let mut child = command
            .spawn()
            .map_err(|error| AppError::other(error.to_string()))?;
        let Some(stdin) = child.stdin.take() else {
            kill_and_wait(&mut child).await;
            return Err(AppError::other("vision encoder: stdin unavailable"));
        };
        let Some(stdout) = child.stdout.take() else {
            kill_and_wait(&mut child).await;
            return Err(AppError::other("vision encoder: stdout unavailable"));
        };
        let Some(stderr) = child.stderr.take() else {
            kill_and_wait(&mut child).await;
            return Err(AppError::other("vision encoder: stderr unavailable"));
        };
        let stderr_buffer = Arc::new(Mutex::new(Vec::<u8>::new()));
        let stderr_collector = stderr_buffer.clone();
        let stderr_task = tokio::spawn(async move {
            let mut reader = BufReader::new(stderr);
            let mut chunk = [0u8; 4096];
            loop {
                match reader.read(&mut chunk).await {
                    Ok(0) | Err(_) => break,
                    Ok(count) => {
                        let mut collected = stderr_collector
                            .lock()
                            .unwrap_or_else(|error| error.into_inner());
                        if collected.len() < 64 * 1024 {
                            let remaining = 64 * 1024 - collected.len();
                            let take = count.min(remaining);
                            collected.extend_from_slice(&chunk[..take]);
                        }
                    }
                }
            }
        });
        let mut reader = BufReader::new(stdout);
        let mut buffer = Vec::new();
        let timeout = self.timeout();
        enum StartWait {
            Shutdown,
            Canceled,
            Timeout,
            Read(std::io::Result<usize>),
        }
        let outcome = tokio::select! {
            biased;
            _ = shutdown.cancelled() => StartWait::Shutdown,
            _ = cancel.cancelled() => StartWait::Canceled,
            _ = tokio::time::sleep(timeout) => StartWait::Timeout,
            read = reader.read_until(b'\n', &mut buffer) => StartWait::Read(read),
        };
        match outcome {
            StartWait::Shutdown => {
                kill_and_wait(&mut child).await;
                finish_stderr(stderr_task).await;
                drop(stdin);
                Err(AppError::unavailable())
            }
            StartWait::Canceled => {
                kill_and_wait(&mut child).await;
                finish_stderr(stderr_task).await;
                drop(stdin);
                Err(AppError::Canceled)
            }
            StartWait::Timeout => {
                kill_and_wait(&mut child).await;
                finish_stderr(stderr_task).await;
                drop(stdin);
                Err(AppError::other("vision encoder timed out before READY"))
            }
            StartWait::Read(Err(error)) => {
                drop(stdin);
                wait_or_kill(&mut child).await;
                finish_stderr(stderr_task).await;
                let collected = stderr_buffer
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .clone();
                let text = String::from_utf8_lossy(&collected).into_owned();
                Err(AppError::other(format!(
                    "vision encoder: {error}: {}",
                    truncate_text(&text, 512)
                )))
            }
            StartWait::Read(Ok(0)) | StartWait::Read(Ok(_)) if buffer.last() != Some(&b'\n') => {
                drop(stdin);
                wait_or_kill(&mut child).await;
                finish_stderr(stderr_task).await;
                let collected = stderr_buffer
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .clone();
                let text = String::from_utf8_lossy(&collected).into_owned();
                Err(AppError::other(format!(
                    "vision encoder: EOF: {}",
                    truncate_text(&text, 512)
                )))
            }
            StartWait::Read(Ok(_)) => {
                let line = String::from_utf8_lossy(&buffer).into_owned();
                if !line.starts_with("READY ") {
                    kill_and_wait(&mut child).await;
                    finish_stderr(stderr_task).await;
                    drop(stdin);
                    return Err(AppError::other(format!(
                        "invalid vision encoder response: {}",
                        truncate_text(&line, 512)
                    )));
                }
                state.child = Some(child);
                state.stdin = Some(stdin);
                state.stdout = Some(reader);
                state.dirty = false;
                drop(stderr_task);
                Ok(())
            }
        }
    }

    async fn encode_one(
        &self,
        state: &mut State,
        image_path: &Path,
        record_path: &Path,
        cancel: &Cancellation,
        shutdown: &Cancellation,
    ) -> Result<String, AppError> {
        if state.child.is_none() {
            self.start(state, cancel, shutdown).await?;
        }
        let command = format!(
            "ENC {} {}\n",
            image_path.to_string_lossy(),
            record_path.to_string_lossy()
        );
        state.dirty = true;
        if let Err(err) = self
            .write_enc_cancellable(state, command.as_bytes(), cancel, shutdown)
            .await
        {
            self.stop_locked(state).await;
            if err.is_canceled() || err.is_unavailable() {
                return Err(err);
            }
            self.start(state, cancel, shutdown).await?;
            state.dirty = true;
            if let Err(error) = self
                .write_enc_cancellable(state, command.as_bytes(), cancel, shutdown)
                .await
            {
                self.stop_locked(state).await;
                return Err(error);
            }
        }
        let mut buffer = Vec::new();
        let timeout = self.timeout();
        enum ReadWait {
            Shutdown,
            Canceled,
            Timeout,
            Read(std::io::Result<usize>),
        }
        let outcome = {
            let Some(reader) = state.stdout.as_mut() else {
                self.stop_locked(state).await;
                return Err(AppError::other("vision encoder: stdout unavailable"));
            };
            tokio::select! {
                biased;
                _ = shutdown.cancelled() => ReadWait::Shutdown,
                _ = cancel.cancelled() => ReadWait::Canceled,
                _ = tokio::time::sleep(timeout) => ReadWait::Timeout,
                read = reader.read_until(b'\n', &mut buffer) => ReadWait::Read(read),
            }
        };
        match outcome {
            ReadWait::Shutdown => {
                self.stop_locked(state).await;
                Err(AppError::unavailable())
            }
            ReadWait::Canceled => {
                self.stop_locked(state).await;
                Err(AppError::Canceled)
            }
            ReadWait::Timeout => {
                self.stop_locked(state).await;
                Err(AppError::other("vision encoder timed out"))
            }
            ReadWait::Read(Err(error)) => {
                self.stop_locked(state).await;
                Err(AppError::other(format!("vision encoder: {error}")))
            }
            ReadWait::Read(Ok(0)) => {
                self.stop_locked(state).await;
                Err(AppError::other("vision encoder: EOF"))
            }
            ReadWait::Read(Ok(_)) => {
                if buffer.last() != Some(&b'\n') {
                    self.stop_locked(state).await;
                    return Err(AppError::other("vision encoder: EOF"));
                }
                state.dirty = false;
                Ok(String::from_utf8_lossy(&buffer).trim().to_string())
            }
        }
    }

    async fn write_enc_cancellable(
        &self,
        state: &mut State,
        bytes: &[u8],
        cancel: &Cancellation,
        shutdown: &Cancellation,
    ) -> Result<(), AppError> {
        let Some(stdin) = state.stdin.as_mut() else {
            return Err(AppError::other("vision encoder stdin is closed"));
        };
        let timeout = self.timeout();
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => Err(AppError::unavailable()),
            _ = cancel.cancelled() => Err(AppError::Canceled),
            _ = tokio::time::sleep(timeout) => Err(AppError::other("vision encoder timed out")),
            result = async {
                stdin.write_all(bytes).await?;
                stdin.flush().await
            } => result.map_err(|error| AppError::other(error.to_string())),
        }
    }

    async fn stop_process_locked(&self, state: &mut State) {
        state.dirty = false;
        let Some(mut child) = state.child.take() else {
            state.stdin = None;
            state.stdout = None;
            return;
        };
        if let Some(mut stdin) = state.stdin.take() {
            let _ = stdin.write_all(b"QUIT\n").await;
            drop(stdin);
        }
        state.stdout = None;
        if tokio::time::timeout(Duration::from_secs(3), child.wait())
            .await
            .is_err()
        {
            let _ = child.start_kill();
            let _ = child.wait().await;
        }
    }

    async fn stop_locked(&self, state: &mut State) {
        state.idle_gen = state.idle_gen.wrapping_add(1);
        if let Some(task) = state.idle_task.take() {
            task.abort();
        }
        self.stop_process_locked(state).await;
    }
}

pub fn image_bytes(source: &str) -> Result<Vec<u8>, AppError> {
    let source = source.trim();
    let encoded = if source.starts_with("data:") {
        let Some((header, data)) = source.split_once(',') else {
            return Err(AppError::image_input("expected a base64 image data URL"));
        };
        if !header.starts_with("data:image/") || !header.ends_with(";base64") {
            return Err(AppError::image_input("expected a base64 image data URL"));
        }
        data
    } else {
        source
    };
    let cleaned: String = encoded
        .chars()
        .filter(|character| *character != '\r' && *character != '\n')
        .collect();
    match BASE64_GO_STANDARD.decode(cleaned.as_bytes()) {
        Ok(bytes) if !bytes.is_empty() => Ok(bytes),
        _ => Err(AppError::image_input("expected an inline base64 image")),
    }
}

pub fn validate_record(path: impl AsRef<Path>, rows: i64) -> Result<(), AppError> {
    let mut file = File::open(path).map_err(AppError::from)?;
    read_record_header(&mut file, rows).map_err(AppError::from)?;
    Ok(())
}

pub fn append_record<W: Write + ?Sized>(
    output: &mut W,
    path: impl AsRef<Path>,
    rows: i64,
) -> Result<(), AppError> {
    let mut file = File::open(path).map_err(AppError::from)?;
    let header = read_record_header(&mut file, rows).map_err(AppError::from)?;
    output.write_all(&header).map_err(AppError::from)?;
    std::io::copy(&mut file, output).map_err(AppError::from)?;
    Ok(())
}

fn read_record_header(file: &mut File, rows: i64) -> std::io::Result<[u8; 20]> {
    let mut header = [0u8; 20];
    file.read_exact(&mut header)?;
    let count = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as i64;
    let width = u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as i64;
    let height = u32::from_le_bytes([header[12], header[13], header[14], header[15]]) as i64;
    let row_width = u32::from_le_bytes([header[16], header[17], header[18], header[19]]) as i64;
    let size = file.metadata()?.len();
    let expected = 20i128 + count as i128 * row_width as i128 * 4;
    if &header[..4] != b"SVE1"
        || count != rows
        || count > 1 << 20
        || row_width == 0
        || width as i128 * height as i128 != count as i128
        || size as i128 != expected
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid vision embedding record",
        ));
    }
    Ok(header)
}

fn parse_ok_rows(line: &str) -> Option<i64> {
    let mut fields = line.split_whitespace();
    if fields.next() != Some("OK") {
        return None;
    }
    let token = fields.next()?;
    let bytes = token.as_bytes();
    let mut end = 0;
    if end < bytes.len() && (bytes[end] == b'+' || bytes[end] == b'-') {
        end += 1;
    }
    let digits_start = end;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == digits_start {
        return None;
    }
    let rows = token[..end].parse::<i64>().ok()?;
    if rows >= 1 {
        Some(rows)
    } else {
        None
    }
}

fn vision_temp_dir() -> std::io::Result<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(metadata) = fs::metadata("/dev/shm") {
            if metadata.is_dir() {
                if let Ok(dir) = create_temp_dir(Path::new("/dev/shm")) {
                    return Ok(dir);
                }
            }
        }
    }
    create_temp_dir(&std::env::temp_dir())
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn create_temp_dir(base: &Path) -> std::io::Result<PathBuf> {
    let pid = std::process::id();
    for _ in 0..100 {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = base.join(format!("polystrata-{pid}-{nanos:x}-{counter:x}"));
        match create_private_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not create vision temp directory",
    ))
}

fn create_private_dir(path: &Path) -> std::io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)
}

fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)
}

async fn kill_and_wait(child: &mut Child) {
    let _ = child.start_kill();
    if tokio::time::timeout(Duration::from_secs(3), child.wait())
        .await
        .is_err()
    {
        let _ = child.wait().await;
    }
}

async fn wait_or_kill(child: &mut Child) {
    if tokio::time::timeout(Duration::from_secs(3), child.wait())
        .await
        .is_err()
    {
        kill_and_wait(child).await;
    }
}

async fn finish_stderr(mut task: JoinHandle<()>) {
    if tokio::time::timeout(Duration::from_secs(1), &mut task)
        .await
        .is_err()
    {
        task.abort();
    }
}

fn truncate_text(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let mut end = max_bytes;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

fn duration_ns(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

fn duration_from_ns(nanos: u64) -> Duration {
    Duration::from_nanos(nanos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ChatMessage, ContentPart};

    fn record_bytes(rows: u32, width: u32, height: u32, row_width: u32) -> Vec<u8> {
        let mut record = Vec::new();
        record.extend_from_slice(b"SVE1");
        record.extend_from_slice(&rows.to_le_bytes());
        record.extend_from_slice(&width.to_le_bytes());
        record.extend_from_slice(&height.to_le_bytes());
        record.extend_from_slice(&row_width.to_le_bytes());
        record.resize(20 + rows as usize * row_width as usize * 4, 7);
        record
    }

    #[test]
    fn decodes_inline_and_data_url_images() {
        assert_eq!(image_bytes("/9j/").unwrap(), vec![0xff, 0xd8, 0xff]);
        assert_eq!(
            image_bytes(" data:image/jpeg;base64,/9j/ ").unwrap(),
            vec![0xff, 0xd8, 0xff]
        );
        assert_eq!(
            image_bytes("data:image/png;base64,QUJD\r\n").unwrap(),
            b"ABC".to_vec()
        );
        for bad in [
            "",
            "!not-base64!",
            "data:image/png;base64,",
            "data:text/plain;base64,QUJD",
            "data:image/png,QUJD",
            "data:image/png;base64",
            "data:image/png;base64,!!!!",
        ] {
            let error = image_bytes(bad).unwrap_err();
            assert!(error.is_image_input(), "{bad}: {error}");
        }
    }

    #[test]
    fn validates_and_appends_sve1_records() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("record");
        let record = record_bytes(2, 2, 1, 1);
        assert_eq!(record.len(), 28);
        fs::write(&path, &record).unwrap();
        validate_record(&path, 2).unwrap();
        assert!(validate_record(&path, 3).is_err());
        assert!(validate_record(&path, 2).is_ok());
        let mut joined = Vec::new();
        append_record(&mut joined, &path, 2).unwrap();
        assert_eq!(joined, record);
        assert!(append_record(&mut joined, &path, 3).is_err());
        assert_eq!(joined, record);
        for (name, mutated) in [
            ("magic", {
                let mut value = record.clone();
                value[0] = b'X';
                value
            }),
            ("width", {
                let mut value = record.clone();
                value[8..12].copy_from_slice(&3u32.to_le_bytes());
                value
            }),
            ("row_width", {
                let mut value = record.clone();
                value[16..20].copy_from_slice(&0u32.to_le_bytes());
                value
            }),
            ("short", record[..27].to_vec()),
            ("long", {
                let mut value = record.clone();
                value.push(0);
                value
            }),
        ] {
            let bad_path = temp.path().join(name);
            fs::write(&bad_path, mutated).unwrap();
            assert!(validate_record(&bad_path, 2).is_err(), "{name}");
        }
        let too_many = temp.path().join("huge");
        let header = record_bytes((1 << 20) + 1, (1 << 20) + 1, 1, 1);
        fs::write(&too_many, &header[..20]).unwrap();
        assert!(validate_record(&too_many, 1 << 20).is_err());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn encodes_images_and_stops_after_idle_timeout() {
        let executable = format!(
            "{}/tests/support/mock_vision.sh",
            env!("CARGO_MANIFEST_DIR")
        );
        let cfg = VisionConfig {
            executable,
            mmproj: "/tmp/mock-mmproj.gguf".to_string(),
            args: Vec::new(),
            limit: 10,
            disabled: false,
        };
        let encoder = VisionEncoder::new(cfg, Duration::from_secs(5));
        encoder.set_idle_timeout(Duration::from_millis(120));
        let source = BASE64_GO_STANDARD.encode(b"picture");
        let mut request = ChatRequest {
            messages: vec![ChatMessage {
                role: "user".to_string(),
                parts: vec![ContentPart {
                    source,
                    image: true,
                    ..ContentPart::default()
                }],
                ..ChatMessage::default()
            }],
            ..ChatRequest::default()
        };
        let cleanup = encoder.encode_images(&mut request, 10).await.unwrap();
        assert_eq!(request.messages[0].parts[0].rows, 2);
        let picture = PathBuf::from(&request.picture_file);
        assert!(picture.exists());
        let mut expected = record_bytes(2, 2, 1, 1);
        expected[20..].fill(0);
        assert_eq!(fs::read(&picture).unwrap(), expected);
        let dir = picture.parent().unwrap().to_path_buf();
        drop(cleanup);
        assert!(!dir.exists());
        tokio::time::sleep(Duration::from_millis(350)).await;
        let state = encoder.inner.mu.lock().await;
        assert!(state.child.is_none());
        drop(state);
        encoder.close().await;
    }
}
