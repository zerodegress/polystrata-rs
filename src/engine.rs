use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::process::{ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arc_swap::ArcSwapOption;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinHandle;
use tokio::time::Instant;

use crate::cancel::Cancellation;
use crate::completion_metrics::{parse_completion_metrics, CompletionMetrics};
use crate::config::EngineConfig;
use crate::error::AppError;
use crate::token_frequency::TokenFrequency;

pub const QUEUE_CAPACITY: usize = 17;
pub const DEFAULT_PROGRESS_TIMEOUT: Duration = Duration::from_secs(300);
pub const STOP_TIMEOUT: Duration = Duration::from_secs(15);
const STDOUT_LIMIT: usize = 1 << 20;
const STDERR_LIMIT: usize = 4096;
const WRITE_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone)]
pub enum LaunchError {
    Timeout(String),
    Canceled(String),
    Other(String),
}

impl fmt::Display for LaunchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout(message) | Self::Canceled(message) | Self::Other(message) => {
                f.write_str(message)
            }
        }
    }
}

impl std::error::Error for LaunchError {}

#[derive(Debug)]
pub enum TokenDecision {
    Continue,
    Stop,
    Error(AppError),
}

pub struct SyncGeneration {
    pub events: mpsc::Receiver<i64>,
    pub ack: mpsc::Sender<TokenDecision>,
    pub finished: oneshot::Receiver<Result<GenerationResult, AppError>>,
}

#[derive(Debug, Clone, Default)]
pub struct GenerationResult {
    pub prompt_tokens: i64,
    pub tokens: i64,
    pub finish: String,
}

#[derive(Debug)]
pub enum GenerationEvent {
    Token(usize),
    Finished(Result<GenerationResult, AppError>),
}

pub struct Generation {
    pub events: mpsc::Receiver<GenerationEvent>,
    pub cancel: Cancellation,
    pub stop: Cancellation,
}

pub struct QueuePermit {
    _permit: OwnedSemaphorePermit,
}

impl fmt::Debug for QueuePermit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("QueuePermit")
    }
}

pub struct LanePermit {
    _permit: OwnedSemaphorePermit,
}

impl fmt::Debug for LanePermit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LanePermit")
    }
}

struct Shared {
    queue: Arc<Semaphore>,
    queue_capacity: usize,
    lane: Arc<Semaphore>,
    shutdown: Cancellation,
    progress_timeout_ns: AtomicU64,
    stop_grace_ns: AtomicU64,
    stalled: AtomicBool,
    last_completion: ArcSwapOption<CompletionMetrics>,
    frequency: Mutex<Option<Arc<TokenFrequency>>>,
    log: Mutex<Vec<u8>>,
    wait_error: Mutex<Option<String>>,
    closed: Cancellation,
    actor_done: Cancellation,
}

impl Shared {
    fn new(queue_capacity: usize, frequency: Option<Arc<TokenFrequency>>) -> Self {
        Self {
            queue: Arc::new(Semaphore::new(queue_capacity)),
            queue_capacity,
            lane: Arc::new(Semaphore::new(1)),
            shutdown: Cancellation::new(),
            progress_timeout_ns: AtomicU64::new(duration_ns(DEFAULT_PROGRESS_TIMEOUT)),
            stop_grace_ns: AtomicU64::new(duration_ns(STOP_TIMEOUT)),
            stalled: AtomicBool::new(false),
            last_completion: ArcSwapOption::new(None),
            frequency: Mutex::new(frequency),
            log: Mutex::new(Vec::new()),
            wait_error: Mutex::new(None),
            closed: Cancellation::new(),
            actor_done: Cancellation::new(),
        }
    }

    fn progress_timeout(&self) -> Duration {
        Duration::from_nanos(self.progress_timeout_ns.load(Ordering::SeqCst))
    }

    fn stop_grace(&self) -> Duration {
        Duration::from_nanos(self.stop_grace_ns.load(Ordering::SeqCst))
    }

    fn log_tail(&self) -> String {
        let tail = self.log.lock().unwrap_or_else(|error| error.into_inner());
        String::from_utf8_lossy(&tail).trim().to_string()
    }

    fn set_exit(&self, status: Option<ExitStatus>) {
        if let Some(status) = status {
            if let Some(text) = exit_error_text(&status) {
                *self
                    .wait_error
                    .lock()
                    .unwrap_or_else(|error| error.into_inner()) = Some(text);
            }
        }
    }

    fn frequency_arc(&self) -> Option<Arc<TokenFrequency>> {
        self.frequency
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    fn clear_frequency(&self) {
        *self
            .frequency
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = None;
    }
}

pub struct Engine {
    shared: Arc<Shared>,
    max_context: i64,
    actor_tx: Option<mpsc::UnboundedSender<ActorCommand>>,
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Engine")
    }
}

enum ActorCommand {
    Generate {
        command: Vec<u8>,
        lane_permit: LanePermit,
        cancel: Cancellation,
        stop: Cancellation,
        tx: mpsc::Sender<GenerationEvent>,
    },
    GenerateSync {
        command: Vec<u8>,
        lane_permit: LanePermit,
        cancel: Cancellation,
        events_tx: mpsc::Sender<i64>,
        ack_rx: mpsc::Receiver<TokenDecision>,
        finished_tx: oneshot::Sender<Result<GenerationResult, AppError>>,
    },
    Quit,
    ForceKill,
}

enum LineMsg {
    Line(Vec<u8>),
    Closed(Option<String>),
}

struct Actor {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    line_rx: mpsc::Receiver<LineMsg>,
    cmd_rx: mpsc::UnboundedReceiver<ActorCommand>,
    shared: Arc<Shared>,
    stderr_task: Option<JoinHandle<()>>,
    stdout_task: JoinHandle<()>,
    ready_tx: Option<oneshot::Sender<Result<i64, String>>>,
}

enum LoopEvent {
    Shutdown,
    Cancel,
    Stop,
    ReceiverClosed,
    Reserved,
    ProgressTimeout,
    StopTimeout,
    Cmd(Option<ActorCommand>),
    Line(Option<LineMsg>),
}

enum CloseWait {
    ActorDone,
    Lane(OwnedSemaphorePermit),
    Timeout,
}

impl Engine {
    pub fn test_stub(max_context: i64, queue_capacity: usize) -> Arc<Self> {
        Arc::new(Self {
            shared: Arc::new(Shared::new(queue_capacity, None)),
            max_context,
            actor_tx: None,
        })
    }

    pub async fn start(cfg: EngineConfig, startup_timeout: Duration) -> Result<Arc<Self>, String> {
        Self::start_with_cancel(cfg, startup_timeout, Cancellation::new())
            .await
            .map_err(|err| err.to_string())
    }

    pub async fn start_with_cancel(
        cfg: EngineConfig,
        startup_timeout: Duration,
        cancel: Cancellation,
    ) -> Result<Arc<Self>, LaunchError> {
        if cancel.is_cancelled() {
            return Err(LaunchError::Canceled(
                "start strata-poly: context canceled".to_string(),
            ));
        }
        let mut args = cfg.args.clone();
        if !args.iter().any(|arg| arg == "--serve") {
            args.push("--serve".to_string());
        }
        let mut command = Command::new(&cfg.executable);
        command
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if !cfg.dir.is_empty() {
            command.current_dir(&cfg.dir);
        }
        if let Some(lease) = &cfg.profile_lease {
            lease.inherit_on_command(&mut command);
        }
        let mut child = command
            .spawn()
            .map_err(|error| LaunchError::Other(error.to_string()))?;
        let Some(stdin) = child.stdin.take() else {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(LaunchError::Other(
                "engine stdin is unavailable".to_string(),
            ));
        };
        let Some(stdout) = child.stdout.take() else {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(LaunchError::Other(
                "engine stdout is unavailable".to_string(),
            ));
        };
        let Some(stderr) = child.stderr.take() else {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(LaunchError::Other(
                "engine stderr is unavailable".to_string(),
            ));
        };
        let shared = Arc::new(Shared::new(QUEUE_CAPACITY, cfg.frequency.clone()));
        let log_shared = shared.clone();
        let stderr_task = tokio::spawn(async move {
            let mut reader = BufReader::new(stderr);
            let mut service_stderr = tokio::io::stderr();
            let mut buffer = [0u8; 4096];
            loop {
                match reader.read(&mut buffer).await {
                    Ok(0) | Err(_) => break,
                    Ok(count) => {
                        append_log(&log_shared.log, &buffer[..count]);
                        let _ = service_stderr.write_all(&buffer[..count]).await;
                        let _ = service_stderr.flush().await;
                    }
                }
            }
        });
        let (line_tx, line_rx) = mpsc::channel::<LineMsg>(128);
        let stdout_task = tokio::spawn(async move {
            let mut reader = BufReader::new(stdout);
            let mut error = None;
            loop {
                match read_line_bounded(&mut reader, STDOUT_LIMIT).await {
                    Ok(Some(line)) => {
                        if line_tx.send(LineMsg::Line(line)).await.is_err() {
                            return;
                        }
                    }
                    Ok(None) => break,
                    Err(err) => {
                        error = Some(err.to_string());
                        break;
                    }
                }
            }
            let _ = line_tx.send(LineMsg::Closed(error)).await;
        });
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let (ready_tx, ready_rx) = oneshot::channel();
        let actor = Actor {
            child: Some(child),
            stdin: Some(stdin),
            line_rx,
            cmd_rx,
            shared: shared.clone(),
            stderr_task: Some(stderr_task),
            stdout_task,
            ready_tx: Some(ready_tx),
        };
        tokio::spawn(actor_main(actor));
        let deadline = Instant::now() + startup_timeout;
        let wait = tokio::select! {
            biased;
            _ = cancel.cancelled() => CloseStartup::Canceled,
            result = ready_rx => CloseStartup::Ready(result.unwrap_or_else(|_| Err("engine closed stdout before READY".to_string()))),
            _ = tokio::time::sleep_until(deadline) => CloseStartup::Timeout,
        };
        match wait {
            CloseStartup::Ready(Ok(max_context)) => Ok(Arc::new(Self {
                shared,
                max_context,
                actor_tx: Some(cmd_tx),
            })),
            other => {
                let (kind, reason) = match other {
                    CloseStartup::Ready(Err(reason)) => (0u8, reason),
                    CloseStartup::Timeout => (1u8, "context deadline exceeded".to_string()),
                    CloseStartup::Canceled => (2u8, "context canceled".to_string()),
                    CloseStartup::Ready(Ok(_)) => unreachable!(),
                };
                let _ = cmd_tx.send(ActorCommand::ForceKill);
                let _ = tokio::time::timeout(Duration::from_secs(5), shared.actor_done.cancelled())
                    .await;
                let status = shared
                    .wait_error
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .clone();
                let tail = shared.log_tail();
                let formatted = format!(
                    "start strata-poly: {reason} (process: {})\n{tail}",
                    status.as_deref().unwrap_or("<nil>")
                );
                Err(match kind {
                    1 => LaunchError::Timeout(formatted),
                    2 => LaunchError::Canceled(formatted),
                    _ => LaunchError::Other(formatted),
                })
            }
        }
    }

    pub fn max_context(&self) -> i64 {
        self.max_context
    }

    pub fn set_progress_timeout(&self, duration: Duration) {
        self.shared
            .progress_timeout_ns
            .store(duration_ns(duration), Ordering::SeqCst);
    }

    pub fn set_stop_grace(&self, duration: Duration) {
        self.shared
            .stop_grace_ns
            .store(duration_ns(duration), Ordering::SeqCst);
    }

    pub fn progress_timeout(&self) -> Duration {
        self.shared.progress_timeout()
    }

    pub fn healthy(&self) -> bool {
        !self.shared.stalled.load(Ordering::SeqCst)
            && !self.shared.closed.is_cancelled()
            && !self.shared.shutdown.is_cancelled()
    }

    pub fn admit(&self) -> Result<QueuePermit, AppError> {
        if !self.healthy() {
            return Err(AppError::unavailable());
        }
        self.shared
            .queue
            .clone()
            .try_acquire_owned()
            .map(|permit| QueuePermit { _permit: permit })
            .map_err(|error| match error {
                tokio::sync::TryAcquireError::NoPermits => AppError::QueueFull,
                tokio::sync::TryAcquireError::Closed => AppError::unavailable(),
            })
    }

    pub fn queue_len(&self) -> usize {
        self.shared
            .queue_capacity
            .saturating_sub(self.shared.queue.available_permits())
    }

    pub fn queue_capacity(&self) -> usize {
        self.shared.queue_capacity
    }

    pub async fn acquire_lane(&self, cancel: &Cancellation) -> Result<LanePermit, AppError> {
        let permit = tokio::select! {
            biased;
            _ = self.shared.shutdown.cancelled() => return Err(AppError::unavailable()),
            _ = self.shared.closed.cancelled() => return Err(AppError::unavailable()),
            _ = cancel.cancelled() => return Err(AppError::Canceled),
            permit = self.shared.lane.clone().acquire_owned() => permit.map_err(|_| AppError::unavailable())?,
        };
        if self.shared.shutdown.is_cancelled() {
            drop(permit);
            return Err(AppError::unavailable());
        }
        if cancel.is_cancelled() {
            drop(permit);
            return Err(AppError::Canceled);
        }
        if !self.healthy() {
            drop(permit);
            return Err(AppError::unavailable());
        }
        Ok(LanePermit { _permit: permit })
    }

    pub fn start_generation_sync(
        &self,
        command: Vec<u8>,
        lane_permit: LanePermit,
        cancel: Cancellation,
    ) -> Result<SyncGeneration, AppError> {
        if cancel.is_cancelled() {
            if self.shared.shutdown.is_cancelled() {
                return Err(AppError::unavailable());
            }
            return Err(AppError::Canceled);
        }
        if !self.healthy() {
            return Err(AppError::unavailable());
        }
        let actor_tx = self.actor_tx.as_ref().ok_or_else(AppError::unavailable)?;
        let (events_tx, events_rx) = mpsc::channel(1);
        let (ack_tx, ack_rx) = mpsc::channel(1);
        let (finished_tx, finished_rx) = oneshot::channel();
        actor_tx
            .send(ActorCommand::GenerateSync {
                command,
                lane_permit,
                cancel,
                events_tx,
                ack_rx,
                finished_tx,
            })
            .map_err(|_| AppError::unavailable())?;
        Ok(SyncGeneration {
            events: events_rx,
            ack: ack_tx,
            finished: finished_rx,
        })
    }

    pub fn start_generation(
        &self,
        command: Vec<u8>,
        lane_permit: LanePermit,
        cancel: Cancellation,
    ) -> Result<Generation, AppError> {
        if cancel.is_cancelled() {
            if self.shared.shutdown.is_cancelled() {
                return Err(AppError::unavailable());
            }
            return Err(AppError::Canceled);
        }
        if !self.healthy() {
            return Err(AppError::unavailable());
        }
        let actor_tx = self.actor_tx.as_ref().ok_or_else(AppError::unavailable)?;
        let (events_tx, events_rx) = mpsc::channel(128);
        let stop = Cancellation::new();
        actor_tx
            .send(ActorCommand::Generate {
                command,
                lane_permit,
                cancel: cancel.clone(),
                stop: stop.clone(),
                tx: events_tx,
            })
            .map_err(|_| AppError::unavailable())?;
        Ok(Generation {
            events: events_rx,
            cancel,
            stop,
        })
    }

    pub fn mark_unavailable(&self) {
        self.shared.shutdown.cancel();
    }

    pub fn shutdown_token(&self) -> Cancellation {
        self.shared.shutdown.clone()
    }

    pub fn closed(&self) -> bool {
        self.shared.closed.is_cancelled()
    }

    pub fn is_closed(&self) -> bool {
        self.closed()
    }

    pub async fn wait_closed(&self) {
        self.shared.closed.cancelled().await;
    }

    pub fn last_completion(&self) -> Option<Arc<CompletionMetrics>> {
        self.shared.last_completion.load_full()
    }

    pub fn wait_error(&self) -> Option<String> {
        self.shared
            .wait_error
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    pub fn exit_error(&self) -> Option<String> {
        self.wait_error()
    }

    pub fn log_tail(&self) -> String {
        self.shared.log_tail()
    }

    pub async fn close(self: &Arc<Self>) {
        if self.actor_tx.is_none() {
            self.shared.shutdown.cancel();
            self.shared.closed.cancel();
            self.shared.actor_done.cancel();
            self.clear_resources();
            return;
        }
        let deadline = Instant::now() + STOP_TIMEOUT;
        if self.shared.actor_done.is_cancelled() {
            self.shared.closed.cancel();
            self.clear_resources();
            return;
        }
        let wait = tokio::select! {
            biased;
            _ = self.shared.actor_done.cancelled() => CloseWait::ActorDone,
            permit = self.shared.lane.clone().acquire_owned() => match permit {
                Ok(permit) => CloseWait::Lane(permit),
                Err(_) => CloseWait::Timeout,
            },
            _ = tokio::time::sleep_until(deadline) => CloseWait::Timeout,
        };
        let lane_permit = match wait {
            CloseWait::ActorDone => {
                self.shared.closed.cancel();
                self.clear_resources();
                return;
            }
            CloseWait::Lane(permit) => Some(permit),
            CloseWait::Timeout => None,
        };
        if lane_permit.is_some() {
            if let Some(actor_tx) = &self.actor_tx {
                let _ = actor_tx.send(ActorCommand::Quit);
            }
        }
        let finished = if lane_permit.is_some() {
            tokio::time::timeout_at(deadline, self.shared.actor_done.cancelled())
                .await
                .is_ok()
        } else {
            false
        };
        if !finished && !self.shared.actor_done.is_cancelled() {
            if let Some(actor_tx) = &self.actor_tx {
                let _ = actor_tx.send(ActorCommand::ForceKill);
            }
            let _ =
                tokio::time::timeout(Duration::from_secs(5), self.shared.actor_done.cancelled())
                    .await;
        }
        drop(lane_permit);
        self.clear_resources();
        self.shared.closed.cancel();
    }

    fn clear_resources(&self) {
        self.shared.clear_frequency();
    }
}

enum CloseStartup {
    Ready(Result<i64, String>),
    Timeout,
    Canceled,
}

async fn actor_main(mut actor: Actor) {
    let startup = actor.wait_ready().await;
    match startup {
        Ok(max_context) => {
            if let Some(ready_tx) = actor.ready_tx.take() {
                let _ = ready_tx.send(Ok(max_context));
            }
            actor.idle_loop().await;
        }
        Err(reason) => {
            if let Some(ready_tx) = actor.ready_tx.take() {
                let _ = ready_tx.send(Err(reason));
            }
            actor.startup_failure_wait().await;
        }
    }
    actor.finish().await;
}

impl Actor {
    async fn wait_ready(&mut self) -> Result<i64, String> {
        loop {
            let event = tokio::select! {
                cmd = self.cmd_rx.recv() => StartupEvent::Cmd(cmd),
                msg = self.line_rx.recv() => StartupEvent::Line(msg),
            };
            match event {
                StartupEvent::Cmd(Some(ActorCommand::ForceKill)) | StartupEvent::Cmd(None) => {
                    self.terminate().await;
                    return Err("context deadline exceeded".to_string());
                }
                StartupEvent::Cmd(Some(ActorCommand::Quit)) => {
                    self.terminate().await;
                    return Err("context canceled".to_string());
                }
                StartupEvent::Cmd(Some(ActorCommand::GenerateSync {
                    lane_permit,
                    finished_tx,
                    ..
                })) => {
                    drop(lane_permit);
                    let _ = finished_tx.send(Err(AppError::unavailable()));
                }
                StartupEvent::Cmd(Some(ActorCommand::Generate {
                    lane_permit, tx, ..
                })) => {
                    drop(lane_permit);
                    let _ = tx
                        .send(GenerationEvent::Finished(Err(AppError::unavailable())))
                        .await;
                }
                StartupEvent::Line(Some(LineMsg::Line(raw))) => {
                    let text = String::from_utf8_lossy(&raw);
                    let fields: Vec<&str> = text.split_whitespace().collect();
                    if fields.len() >= 3 && fields[0] == "READY" && fields[2] == "stop" {
                        match fields[1].parse::<i64>() {
                            Ok(context) if context >= 1 => return Ok(context),
                            _ => return Err(format!("invalid context in {:?}", text.as_ref())),
                        }
                    }
                    if text.starts_with("ERR ") {
                        return Err(text.into_owned());
                    }
                }
                StartupEvent::Line(Some(LineMsg::Closed(error))) => {
                    if error.is_some() {
                        self.terminate().await;
                    } else {
                        self.reap().await;
                    }
                    return Err(
                        error.unwrap_or_else(|| "engine closed stdout before READY".to_string())
                    );
                }
                StartupEvent::Line(None) => {
                    self.reap().await;
                    return Err("engine closed stdout before READY".to_string());
                }
            }
        }
    }

    async fn startup_failure_wait(&mut self) {
        loop {
            let event = tokio::select! {
                cmd = self.cmd_rx.recv() => StartupEvent::Cmd(cmd),
                msg = self.line_rx.recv() => StartupEvent::Line(msg),
            };
            match event {
                StartupEvent::Cmd(Some(ActorCommand::ForceKill)) | StartupEvent::Cmd(None) => {
                    self.terminate().await;
                    break;
                }
                StartupEvent::Cmd(Some(ActorCommand::Quit)) => {
                    self.terminate().await;
                    break;
                }
                StartupEvent::Cmd(Some(ActorCommand::GenerateSync {
                    lane_permit,
                    finished_tx,
                    ..
                })) => {
                    drop(lane_permit);
                    let _ = finished_tx.send(Err(AppError::unavailable()));
                }
                StartupEvent::Cmd(Some(ActorCommand::Generate {
                    lane_permit, tx, ..
                })) => {
                    drop(lane_permit);
                    let _ = tx
                        .send(GenerationEvent::Finished(Err(AppError::unavailable())))
                        .await;
                }
                StartupEvent::Line(Some(LineMsg::Line(_))) => continue,
                StartupEvent::Line(Some(LineMsg::Closed(error))) => {
                    if error.is_some() {
                        self.terminate().await;
                    } else {
                        self.reap().await;
                    }
                    break;
                }
                StartupEvent::Line(None) => {
                    self.reap().await;
                    break;
                }
            }
        }
    }

    async fn idle_loop(&mut self) {
        loop {
            let event = tokio::select! {
                cmd = self.cmd_rx.recv() => IdleEvent::Cmd(cmd),
                msg = self.line_rx.recv() => IdleEvent::Line(msg),
                status = async {
                    match self.child.as_mut() {
                        Some(child) => child.wait().await.ok(),
                        None => std::future::pending().await,
                    }
                }, if self.child.is_some() => IdleEvent::Exited(status),
            };
            match event {
                IdleEvent::Cmd(None) | IdleEvent::Cmd(Some(ActorCommand::ForceKill)) => {
                    self.terminate().await;
                    break;
                }
                IdleEvent::Cmd(Some(ActorCommand::Quit)) => {
                    self.handle_quit().await;
                    break;
                }
                IdleEvent::Cmd(Some(ActorCommand::Generate {
                    command,
                    lane_permit,
                    cancel,
                    stop,
                    tx,
                })) => {
                    self.run_generation(command, lane_permit, cancel, stop, tx)
                        .await;
                    if self.child.is_none() {
                        break;
                    }
                }
                IdleEvent::Cmd(Some(ActorCommand::GenerateSync {
                    command,
                    lane_permit,
                    cancel,
                    events_tx,
                    ack_rx,
                    finished_tx,
                })) => {
                    self.run_generation_sync(
                        command,
                        lane_permit,
                        cancel,
                        events_tx,
                        ack_rx,
                        finished_tx,
                    )
                    .await;
                    if self.child.is_none() {
                        break;
                    }
                }
                IdleEvent::Line(Some(LineMsg::Line(_))) => continue,
                IdleEvent::Line(Some(LineMsg::Closed(error))) => {
                    if error.is_some() {
                        self.terminate().await;
                    } else {
                        self.reap().await;
                    }
                    break;
                }
                IdleEvent::Line(None) => {
                    self.reap().await;
                    break;
                }
                IdleEvent::Exited(status) => {
                    self.child = None;
                    self.complete_exit(status).await;
                    break;
                }
            }
        }
    }

    async fn handle_quit(&mut self) {
        let send_result = match self.stdin.as_mut() {
            Some(stdin) => write_command(stdin, b"QUIT\n").await,
            None => Ok(()),
        };
        let _ = send_result;
        loop {
            let event = tokio::select! {
                cmd = self.cmd_rx.recv() => IdleEvent::Cmd(cmd),
                msg = self.line_rx.recv() => IdleEvent::Line(msg),
                status = async {
                    match self.child.as_mut() {
                        Some(child) => child.wait().await.ok(),
                        None => std::future::pending().await,
                    }
                }, if self.child.is_some() => IdleEvent::Exited(status),
            };
            match event {
                IdleEvent::Cmd(None) | IdleEvent::Cmd(Some(ActorCommand::ForceKill)) => {
                    self.terminate().await;
                    break;
                }
                IdleEvent::Cmd(Some(ActorCommand::Quit)) => continue,
                IdleEvent::Cmd(Some(ActorCommand::Generate {
                    lane_permit, tx, ..
                })) => {
                    drop(lane_permit);
                    let _ = tx
                        .send(GenerationEvent::Finished(Err(AppError::unavailable())))
                        .await;
                }
                IdleEvent::Cmd(Some(ActorCommand::GenerateSync {
                    lane_permit,
                    finished_tx,
                    ..
                })) => {
                    drop(lane_permit);
                    let _ = finished_tx.send(Err(AppError::unavailable()));
                }
                IdleEvent::Line(Some(LineMsg::Line(_))) => continue,
                IdleEvent::Line(Some(LineMsg::Closed(error))) => {
                    if error.is_some() {
                        self.terminate().await;
                    } else {
                        self.reap().await;
                    }
                    break;
                }
                IdleEvent::Line(None) => {
                    self.reap().await;
                    break;
                }
                IdleEvent::Exited(status) => {
                    self.child = None;
                    self.complete_exit(status).await;
                    break;
                }
            }
        }
    }

    async fn run_generation_sync(
        &mut self,
        command: Vec<u8>,
        lane_permit: LanePermit,
        cancel: Cancellation,
        events_tx: mpsc::Sender<i64>,
        mut ack_rx: mpsc::Receiver<TokenDecision>,
        finished_tx: oneshot::Sender<Result<GenerationResult, AppError>>,
    ) {
        let shared = self.shared.clone();
        if shared.shutdown.is_cancelled() || cancel.is_cancelled() {
            let error = if shared.shutdown.is_cancelled() {
                AppError::unavailable()
            } else {
                AppError::Canceled
            };
            drop(lane_permit);
            drop(events_tx);
            let _ = finished_tx.send(Err(error));
            return;
        }
        let send_result = match self.stdin.as_mut() {
            Some(stdin) => write_command(stdin, &command).await,
            None => Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "engine stdin is unavailable",
            )),
        };
        if let Err(error) = send_result {
            self.terminate().await;
            let error = AppError::other(format!("send GEN: {error}"));
            drop(lane_permit);
            drop(events_tx);
            let _ = finished_tx.send(Err(error));
            return;
        }
        let progress_timeout = shared.progress_timeout();
        let mut last_reset = Instant::now();
        let mut progress_deadline = Some(last_reset + progress_timeout);
        let reset_every = std::cmp::min(Duration::from_secs(1), progress_timeout / 4);
        let mut stop_deadline: Option<Instant> = None;
        let mut request_err: Option<AppError> = None;
        let mut prefilled: i64 = -1;
        let mut pending: Option<BTreeMap<usize, u64>> =
            shared.frequency_arc().map(|_| BTreeMap::new());
        let outcome: Result<GenerationResult, AppError> = 'generation: loop {
            let progress_at = progress_deadline.unwrap_or(last_reset);
            let stop_at = stop_deadline.unwrap_or(last_reset);
            let event = tokio::select! {
                _ = shared.shutdown.cancelled(), if stop_deadline.is_none() => LoopEvent::Shutdown,
                _ = cancel.cancelled(), if stop_deadline.is_none() => LoopEvent::Cancel,
                cmd = self.cmd_rx.recv() => LoopEvent::Cmd(cmd),
                _ = tokio::time::sleep_until(progress_at), if progress_deadline.is_some() => LoopEvent::ProgressTimeout,
                _ = tokio::time::sleep_until(stop_at), if stop_deadline.is_some() => LoopEvent::StopTimeout,
                msg = self.line_rx.recv() => LoopEvent::Line(msg),
            };
            match event {
                LoopEvent::Shutdown => {
                    if let Err(error) = self
                        .begin_stop(
                            &mut progress_deadline,
                            &mut stop_deadline,
                            &mut request_err,
                            Some(AppError::unavailable()),
                        )
                        .await
                    {
                        break 'generation Err(error);
                    }
                }
                LoopEvent::Cancel => {
                    let error = if shared.shutdown.is_cancelled() {
                        AppError::unavailable()
                    } else {
                        AppError::Canceled
                    };
                    if let Err(error) = self
                        .begin_stop(
                            &mut progress_deadline,
                            &mut stop_deadline,
                            &mut request_err,
                            Some(error),
                        )
                        .await
                    {
                        break 'generation Err(error);
                    }
                }
                LoopEvent::Stop | LoopEvent::ReceiverClosed | LoopEvent::Reserved => {}
                LoopEvent::ProgressTimeout => {
                    shared.stalled.store(true, Ordering::SeqCst);
                    if let Err(error) = self
                        .begin_stop(
                            &mut progress_deadline,
                            &mut stop_deadline,
                            &mut request_err,
                            Some(AppError::stalled()),
                        )
                        .await
                    {
                        break 'generation Err(error);
                    }
                }
                LoopEvent::StopTimeout => {
                    let grace_error = "strata-poly did not finish after STOP";
                    let error = match request_err.take() {
                        Some(AppError::Stalled(message)) => {
                            AppError::Stalled(format!("{message}\n{grace_error}"))
                        }
                        Some(AppError::Unavailable(message)) => {
                            AppError::Unavailable(format!("{message}\n{grace_error}"))
                        }
                        Some(AppError::Other(message)) => {
                            AppError::Other(format!("{message}\n{grace_error}"))
                        }
                        Some(other) => other,
                        None => AppError::other(grace_error),
                    };
                    self.terminate().await;
                    break 'generation Err(error);
                }
                LoopEvent::Cmd(cmd) => match cmd {
                    None | Some(ActorCommand::ForceKill) => {
                        self.terminate().await;
                        let error = request_err.take().unwrap_or_else(AppError::unavailable);
                        break 'generation Err(error);
                    }
                    Some(ActorCommand::Quit) => {}
                    Some(ActorCommand::Generate {
                        lane_permit: extra_lane,
                        tx: extra_tx,
                        ..
                    }) => {
                        drop(extra_lane);
                        let _ = extra_tx
                            .send(GenerationEvent::Finished(Err(AppError::unavailable())))
                            .await;
                    }
                    Some(ActorCommand::GenerateSync {
                        lane_permit: extra_lane,
                        finished_tx: extra_finished,
                        ..
                    }) => {
                        drop(extra_lane);
                        let _ = extra_finished.send(Err(AppError::unavailable()));
                    }
                },
                LoopEvent::Line(msg) => match msg {
                    Some(LineMsg::Line(raw)) => {
                        let text = String::from_utf8_lossy(&raw);
                        if raw.len() >= 2 && raw[0] == b'T' && (raw[1] == b' ' || raw[1] == b'\t') {
                            if let Some(id) = parse_token_bytes(&raw) {
                                if stop_deadline.is_some() {
                                    continue 'generation;
                                }
                                let now = Instant::now();
                                reset_progress(
                                    &shared,
                                    now,
                                    &mut last_reset,
                                    &mut progress_deadline,
                                    reset_every,
                                );
                                if let (Some(frequency), Some(map)) =
                                    (shared.frequency_arc(), pending.as_mut())
                                {
                                    if id >= 0 {
                                        frequency.track(map, id as usize);
                                    }
                                }
                                // Synchronously hand token to caller and await its decision,
                                // matching Go's inline `onToken(ev.id)` semantics.
                                enum AckWait {
                                    Sent,
                                    Decision(Option<TokenDecision>),
                                    Shutdown,
                                    Cancel,
                                    ProgressTimeout,
                                    Cmd(Option<ActorCommand>),
                                }
                                let send_wait = {
                                    let progress_at = progress_deadline.unwrap_or(last_reset);
                                    tokio::select! {
                                        biased;
                                        _ = shared.shutdown.cancelled() => AckWait::Shutdown,
                                        _ = cancel.cancelled() => AckWait::Cancel,
                                        cmd = self.cmd_rx.recv() => AckWait::Cmd(cmd),
                                        _ = tokio::time::sleep_until(progress_at), if progress_deadline.is_some() => AckWait::ProgressTimeout,
                                        res = events_tx.send(id) => match res {
                                            Ok(()) => AckWait::Sent,
                                            Err(_) => AckWait::Decision(None),
                                        }
                                    }
                                };
                                let ack_wait = match send_wait {
                                    AckWait::Sent => {
                                        let progress_at = progress_deadline.unwrap_or(last_reset);
                                        tokio::select! {
                                            biased;
                                            _ = shared.shutdown.cancelled() => AckWait::Shutdown,
                                            _ = cancel.cancelled() => AckWait::Cancel,
                                            cmd = self.cmd_rx.recv() => AckWait::Cmd(cmd),
                                            _ = tokio::time::sleep_until(progress_at), if progress_deadline.is_some() => AckWait::ProgressTimeout,
                                            dec = ack_rx.recv() => AckWait::Decision(dec),
                                        }
                                    }
                                    other => other,
                                };
                                match ack_wait {
                                    AckWait::Sent
                                    | AckWait::Decision(Some(TokenDecision::Continue)) => {}
                                    AckWait::Decision(Some(TokenDecision::Stop)) => {
                                        if let Err(error) = self
                                            .begin_stop(
                                                &mut progress_deadline,
                                                &mut stop_deadline,
                                                &mut request_err,
                                                None,
                                            )
                                            .await
                                        {
                                            break 'generation Err(error);
                                        }
                                    }
                                    AckWait::Decision(Some(TokenDecision::Error(err))) => {
                                        if let Err(error) = self
                                            .begin_stop(
                                                &mut progress_deadline,
                                                &mut stop_deadline,
                                                &mut request_err,
                                                Some(err),
                                            )
                                            .await
                                        {
                                            break 'generation Err(error);
                                        }
                                    }
                                    AckWait::Decision(None) => {
                                        let err = if shared.shutdown.is_cancelled() {
                                            AppError::unavailable()
                                        } else {
                                            AppError::Canceled
                                        };
                                        if let Err(error) = self
                                            .begin_stop(
                                                &mut progress_deadline,
                                                &mut stop_deadline,
                                                &mut request_err,
                                                Some(err),
                                            )
                                            .await
                                        {
                                            break 'generation Err(error);
                                        }
                                    }
                                    AckWait::Shutdown => {
                                        if let Err(error) = self
                                            .begin_stop(
                                                &mut progress_deadline,
                                                &mut stop_deadline,
                                                &mut request_err,
                                                Some(AppError::unavailable()),
                                            )
                                            .await
                                        {
                                            break 'generation Err(error);
                                        }
                                    }
                                    AckWait::Cancel => {
                                        let err = if shared.shutdown.is_cancelled() {
                                            AppError::unavailable()
                                        } else {
                                            AppError::Canceled
                                        };
                                        if let Err(error) = self
                                            .begin_stop(
                                                &mut progress_deadline,
                                                &mut stop_deadline,
                                                &mut request_err,
                                                Some(err),
                                            )
                                            .await
                                        {
                                            break 'generation Err(error);
                                        }
                                    }
                                    AckWait::ProgressTimeout => {
                                        shared.stalled.store(true, Ordering::SeqCst);
                                        if let Err(error) = self
                                            .begin_stop(
                                                &mut progress_deadline,
                                                &mut stop_deadline,
                                                &mut request_err,
                                                Some(AppError::stalled()),
                                            )
                                            .await
                                        {
                                            break 'generation Err(error);
                                        }
                                    }
                                    AckWait::Cmd(None | Some(ActorCommand::ForceKill)) => {
                                        self.terminate().await;
                                        let error = request_err
                                            .take()
                                            .unwrap_or_else(AppError::unavailable);
                                        break 'generation Err(error);
                                    }
                                    AckWait::Cmd(Some(ActorCommand::Quit)) => {}
                                    AckWait::Cmd(Some(ActorCommand::Generate {
                                        lane_permit: extra_lane,
                                        tx: extra_tx,
                                        ..
                                    })) => {
                                        drop(extra_lane);
                                        let _ = extra_tx
                                            .send(GenerationEvent::Finished(Err(
                                                AppError::unavailable(),
                                            )))
                                            .await;
                                    }
                                    AckWait::Cmd(Some(ActorCommand::GenerateSync {
                                        lane_permit: extra_lane,
                                        finished_tx: extra_finished,
                                        ..
                                    })) => {
                                        drop(extra_lane);
                                        let _ = extra_finished.send(Err(AppError::unavailable()));
                                    }
                                }
                            } else {
                                if stop_deadline.is_some() {
                                    continue 'generation;
                                }
                                self.terminate().await;
                                let error = AppError::other(format!(
                                    "invalid token event {:?}",
                                    text.as_ref()
                                ));
                                break 'generation Err(error);
                            }
                            continue 'generation;
                        }
                        let fields: Vec<&str> = text.split_whitespace().collect();
                        if fields.is_empty() {
                            continue 'generation;
                        }
                        match fields[0] {
                            "RESUME" | "PP" => {
                                if fields.len() >= 2 && stop_deadline.is_none() {
                                    if let Ok(progress) = fields[1].parse::<i64>() {
                                        if progress > prefilled {
                                            prefilled = progress;
                                            let now = Instant::now();
                                            reset_progress(
                                                &shared,
                                                now,
                                                &mut last_reset,
                                                &mut progress_deadline,
                                                reset_every,
                                            );
                                        }
                                    }
                                }
                            }
                            "DONE" => {
                                if fields.len() < 6 {
                                    self.terminate().await;
                                    let error = AppError::other(format!(
                                        "invalid completion event {:?}",
                                        text.as_ref()
                                    ));
                                    break 'generation Err(error);
                                }
                                let tokens = match fields[1].parse::<i64>() {
                                    Ok(tokens) if tokens >= 0 => tokens,
                                    _ => {
                                        self.terminate().await;
                                        let error = AppError::other(format!(
                                            "invalid completion event {:?}",
                                            text.as_ref()
                                        ));
                                        break 'generation Err(error);
                                    }
                                };
                                let prompt = match fields[2].parse::<i64>() {
                                    Ok(prompt) if prompt >= 0 => prompt,
                                    _ => {
                                        self.terminate().await;
                                        let error = AppError::other(format!(
                                            "invalid prompt token count in {:?}",
                                            text.as_ref()
                                        ));
                                        break 'generation Err(error);
                                    }
                                };
                                let metrics = parse_completion_metrics(&fields, tokens);
                                shared.last_completion.store(metrics.map(Arc::new));
                                if request_err.is_none() {
                                    if let (Some(frequency), Some(map)) =
                                        (shared.frequency_arc(), pending.as_ref())
                                    {
                                        frequency.commit(map);
                                    }
                                }
                                let finish = if fields[5] == "length" && stop_deadline.is_none() {
                                    "length"
                                } else {
                                    "stop"
                                };
                                shared.stalled.store(false, Ordering::SeqCst);
                                let result = GenerationResult {
                                    prompt_tokens: prompt,
                                    tokens,
                                    finish: finish.to_string(),
                                };
                                let error = request_err.take();
                                break 'generation match error {
                                    Some(error) => Err(error),
                                    None => Ok(result),
                                };
                            }
                            "ERR" => {
                                shared.stalled.store(false, Ordering::SeqCst);
                                eprintln!("strata-poly: {}", text);
                                let error = match request_err.take() {
                                    Some(error) => error,
                                    None => {
                                        let reason =
                                            text.strip_prefix("ERR").unwrap_or(&text).trim();
                                        AppError::other(format!(
                                            "engine rejected generation: {reason}"
                                        ))
                                    }
                                };
                                break 'generation Err(error);
                            }
                            _ => {}
                        }
                    }
                    Some(LineMsg::Closed(read_error)) => {
                        if read_error.is_some() {
                            self.terminate().await;
                        } else {
                            self.reap().await;
                        }
                        let error = finish_unavailable_error(request_err.take(), read_error);
                        break 'generation Err(error);
                    }
                    None => {
                        self.reap().await;
                        let error = finish_unavailable_error(request_err.take(), None);
                        break 'generation Err(error);
                    }
                },
            }
        };
        drop(lane_permit);
        drop(events_tx);
        let _ = finished_tx.send(outcome);
    }

    async fn run_generation(
        &mut self,
        command: Vec<u8>,
        lane_permit: LanePermit,
        cancel: Cancellation,
        stop: Cancellation,
        tx: mpsc::Sender<GenerationEvent>,
    ) {
        let shared = self.shared.clone();
        if shared.shutdown.is_cancelled() || cancel.is_cancelled() {
            let error = if shared.shutdown.is_cancelled() {
                AppError::unavailable()
            } else {
                AppError::Canceled
            };
            drop(lane_permit);
            let _ = tx.send(GenerationEvent::Finished(Err(error))).await;
            return;
        }
        let send_result = match self.stdin.as_mut() {
            Some(stdin) => write_command(stdin, &command).await,
            None => Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "engine stdin is unavailable",
            )),
        };
        if let Err(error) = send_result {
            self.terminate().await;
            let error = AppError::other(format!("send GEN: {error}"));
            drop(lane_permit);
            let _ = tx.send(GenerationEvent::Finished(Err(error))).await;
            return;
        }
        let progress_timeout = shared.progress_timeout();
        let mut last_reset = Instant::now();
        let mut progress_deadline = Some(last_reset + progress_timeout);
        let reset_every = std::cmp::min(Duration::from_secs(1), progress_timeout / 4);
        let mut stop_deadline: Option<Instant> = None;
        let mut request_err: Option<AppError> = None;
        let mut prefilled: i64 = -1;
        let mut pending: Option<BTreeMap<usize, u64>> =
            shared.frequency_arc().map(|_| BTreeMap::new());
        let mut pending_out: VecDeque<GenerationEvent> = VecDeque::new();
        let mut receiver_closed = false;
        let mut trigger_override: Option<Option<AppError>> = None;
        let outcome: Result<GenerationResult, AppError> = 'generation: loop {
            if receiver_closed {
                pending_out.clear();
            } else {
                while let Some(event) = pending_out.pop_front() {
                    match tx.try_send(event) {
                        Ok(()) => {}
                        Err(mpsc::error::TrySendError::Full(event)) => {
                            pending_out.push_front(event);
                            break;
                        }
                        Err(mpsc::error::TrySendError::Closed(_)) => {
                            receiver_closed = true;
                            pending_out.clear();
                            break;
                        }
                    }
                }
            }
            if stop_deadline.is_none() {
                let trigger = trigger_override
                    .take()
                    .or_else(|| pending_trigger(&shared, &cancel, &stop, receiver_closed));
                if let Some(new_error) = trigger {
                    if let Err(error) = self
                        .begin_stop(
                            &mut progress_deadline,
                            &mut stop_deadline,
                            &mut request_err,
                            new_error,
                        )
                        .await
                    {
                        break 'generation Err(error);
                    }
                    continue 'generation;
                }
            }
            let pending_mode =
                !pending_out.is_empty() && !receiver_closed && stop_deadline.is_none();
            let progress_at = progress_deadline.unwrap_or(last_reset);
            let stop_at = stop_deadline.unwrap_or(last_reset);
            let event = if pending_mode {
                tokio::select! {
                    _ = shared.shutdown.cancelled(), if stop_deadline.is_none() => LoopEvent::Shutdown,
                    _ = cancel.cancelled(), if stop_deadline.is_none() => LoopEvent::Cancel,
                    _ = stop.cancelled(), if stop_deadline.is_none() => LoopEvent::Stop,
                    _ = tx.closed(), if !receiver_closed && stop_deadline.is_none() => LoopEvent::ReceiverClosed,
                    cmd = self.cmd_rx.recv() => LoopEvent::Cmd(cmd),
                    _ = tokio::time::sleep_until(progress_at), if progress_deadline.is_some() => LoopEvent::ProgressTimeout,
                    _ = tokio::time::sleep_until(stop_at), if stop_deadline.is_some() => LoopEvent::StopTimeout,
                    permit = tx.reserve() => {
                        match permit {
                            Ok(permit) => {
                                if let Some(event) = pending_out.pop_front() {
                                    permit.send(event);
                                }
                            }
                            Err(_) => receiver_closed = true,
                        }
                        LoopEvent::Reserved
                    }
                }
            } else {
                tokio::select! {
                    _ = shared.shutdown.cancelled(), if stop_deadline.is_none() => LoopEvent::Shutdown,
                    _ = cancel.cancelled(), if stop_deadline.is_none() => LoopEvent::Cancel,
                    _ = stop.cancelled(), if stop_deadline.is_none() => LoopEvent::Stop,
                    _ = tx.closed(), if !receiver_closed && stop_deadline.is_none() => LoopEvent::ReceiverClosed,
                    cmd = self.cmd_rx.recv() => LoopEvent::Cmd(cmd),
                    _ = tokio::time::sleep_until(progress_at), if progress_deadline.is_some() => LoopEvent::ProgressTimeout,
                    _ = tokio::time::sleep_until(stop_at), if stop_deadline.is_some() => LoopEvent::StopTimeout,
                    msg = self.line_rx.recv() => LoopEvent::Line(msg),
                }
            };
            match event {
                LoopEvent::Shutdown => {
                    trigger_override = Some(Some(AppError::unavailable()));
                }
                LoopEvent::Cancel => {
                    let error = if shared.shutdown.is_cancelled() {
                        AppError::unavailable()
                    } else {
                        AppError::Canceled
                    };
                    trigger_override = Some(Some(error));
                }
                LoopEvent::Stop => {
                    trigger_override = Some(None);
                }
                LoopEvent::ReceiverClosed => {
                    receiver_closed = true;
                    pending_out.clear();
                    let error = if shared.shutdown.is_cancelled() {
                        AppError::unavailable()
                    } else {
                        AppError::Canceled
                    };
                    trigger_override = Some(Some(error));
                }
                LoopEvent::Reserved => {}
                LoopEvent::ProgressTimeout => {
                    shared.stalled.store(true, Ordering::SeqCst);
                    if let Err(error) = self
                        .begin_stop(
                            &mut progress_deadline,
                            &mut stop_deadline,
                            &mut request_err,
                            Some(AppError::stalled()),
                        )
                        .await
                    {
                        break 'generation Err(error);
                    }
                }
                LoopEvent::StopTimeout => {
                    let grace_error = "strata-poly did not finish after STOP";
                    let error = match request_err.take() {
                        Some(AppError::Stalled(message)) => {
                            AppError::Stalled(format!("{message}\n{grace_error}"))
                        }
                        Some(AppError::Unavailable(message)) => {
                            AppError::Unavailable(format!("{message}\n{grace_error}"))
                        }
                        Some(AppError::Other(message)) => {
                            AppError::Other(format!("{message}\n{grace_error}"))
                        }
                        Some(other) => other,
                        None => AppError::other(grace_error),
                    };
                    self.terminate().await;
                    break 'generation Err(error);
                }
                LoopEvent::Cmd(cmd) => match cmd {
                    None | Some(ActorCommand::ForceKill) => {
                        self.terminate().await;
                        let error = request_err.take().unwrap_or_else(AppError::unavailable);
                        break 'generation Err(error);
                    }
                    Some(ActorCommand::Quit) => {}
                    Some(ActorCommand::Generate {
                        lane_permit: extra_lane,
                        tx: extra_tx,
                        ..
                    }) => {
                        drop(extra_lane);
                        let _ = extra_tx
                            .send(GenerationEvent::Finished(Err(AppError::unavailable())))
                            .await;
                    }
                    Some(ActorCommand::GenerateSync {
                        lane_permit: extra_lane,
                        finished_tx: extra_finished,
                        ..
                    }) => {
                        drop(extra_lane);
                        let _ = extra_finished.send(Err(AppError::unavailable()));
                    }
                },
                LoopEvent::Line(msg) => match msg {
                    Some(LineMsg::Line(raw)) => {
                        let text = String::from_utf8_lossy(&raw);
                        if raw.len() >= 2 && raw[0] == b'T' && (raw[1] == b' ' || raw[1] == b'\t') {
                            if let Some(id) = parse_token_bytes(&raw) {
                                if stop_deadline.is_some() {
                                    continue 'generation;
                                }
                                let now = Instant::now();
                                reset_progress(
                                    &shared,
                                    now,
                                    &mut last_reset,
                                    &mut progress_deadline,
                                    reset_every,
                                );
                                if let (Some(frequency), Some(map)) =
                                    (shared.frequency_arc(), pending.as_mut())
                                {
                                    frequency.track(map, id as usize);
                                }
                                if !receiver_closed {
                                    let event = GenerationEvent::Token(id as usize);
                                    match tx.try_send(event) {
                                        Ok(()) => {}
                                        Err(mpsc::error::TrySendError::Full(event)) => {
                                            pending_out.push_back(event);
                                        }
                                        Err(mpsc::error::TrySendError::Closed(_)) => {
                                            receiver_closed = true;
                                            pending_out.clear();
                                        }
                                    }
                                }
                            } else {
                                if stop_deadline.is_some() {
                                    continue 'generation;
                                }
                                self.terminate().await;
                                let error = AppError::other(format!(
                                    "invalid token event {:?}",
                                    text.as_ref()
                                ));
                                break 'generation Err(error);
                            }
                            continue 'generation;
                        }
                        let fields: Vec<&str> = text.split_whitespace().collect();
                        if fields.is_empty() {
                            continue 'generation;
                        }
                        match fields[0] {
                            "RESUME" | "PP" => {
                                if fields.len() >= 2 && stop_deadline.is_none() {
                                    if let Ok(progress) = fields[1].parse::<i64>() {
                                        if progress > prefilled {
                                            prefilled = progress;
                                            let now = Instant::now();
                                            reset_progress(
                                                &shared,
                                                now,
                                                &mut last_reset,
                                                &mut progress_deadline,
                                                reset_every,
                                            );
                                        }
                                    }
                                }
                            }
                            "DONE" => {
                                if fields.len() < 6 {
                                    self.terminate().await;
                                    let error = AppError::other(format!(
                                        "invalid completion event {:?}",
                                        text.as_ref()
                                    ));
                                    break 'generation Err(error);
                                }
                                let tokens = match fields[1].parse::<i64>() {
                                    Ok(tokens) if tokens >= 0 => tokens,
                                    _ => {
                                        self.terminate().await;
                                        let error = AppError::other(format!(
                                            "invalid completion event {:?}",
                                            text.as_ref()
                                        ));
                                        break 'generation Err(error);
                                    }
                                };
                                let prompt = match fields[2].parse::<i64>() {
                                    Ok(prompt) if prompt >= 0 => prompt,
                                    _ => {
                                        self.terminate().await;
                                        let error = AppError::other(format!(
                                            "invalid prompt token count in {:?}",
                                            text.as_ref()
                                        ));
                                        break 'generation Err(error);
                                    }
                                };
                                let metrics = parse_completion_metrics(&fields, tokens);
                                shared.last_completion.store(metrics.map(Arc::new));
                                if request_err.is_none() {
                                    if let (Some(frequency), Some(map)) =
                                        (shared.frequency_arc(), pending.as_ref())
                                    {
                                        frequency.commit(map);
                                    }
                                }
                                let finish = if fields[5] == "length" && stop_deadline.is_none() {
                                    "length"
                                } else {
                                    "stop"
                                };
                                shared.stalled.store(false, Ordering::SeqCst);
                                let result = GenerationResult {
                                    prompt_tokens: prompt,
                                    tokens,
                                    finish: finish.to_string(),
                                };
                                let error = request_err.take();
                                break 'generation match error {
                                    Some(error) => Err(error),
                                    None => Ok(result),
                                };
                            }
                            "ERR" => {
                                shared.stalled.store(false, Ordering::SeqCst);
                                eprintln!("strata-poly: {}", text);
                                let error = match request_err.take() {
                                    Some(error) => error,
                                    None => {
                                        let reason =
                                            text.strip_prefix("ERR").unwrap_or(&text).trim();
                                        AppError::other(format!(
                                            "engine rejected generation: {reason}"
                                        ))
                                    }
                                };
                                break 'generation Err(error);
                            }
                            _ => {}
                        }
                    }
                    Some(LineMsg::Closed(read_error)) => {
                        if read_error.is_some() {
                            self.terminate().await;
                        } else {
                            self.reap().await;
                        }
                        let error = finish_unavailable_error(request_err.take(), read_error);
                        break 'generation Err(error);
                    }
                    None => {
                        self.reap().await;
                        let error = finish_unavailable_error(request_err.take(), None);
                        break 'generation Err(error);
                    }
                },
            }
        };
        drop(lane_permit);
        if !receiver_closed {
            for event in pending_out.drain(..) {
                if tx.send(event).await.is_err() {
                    return;
                }
            }
            let _ = tx.send(GenerationEvent::Finished(outcome)).await;
        }
    }

    async fn begin_stop(
        &mut self,
        progress_deadline: &mut Option<Instant>,
        stop_deadline: &mut Option<Instant>,
        request_err: &mut Option<AppError>,
        new_error: Option<AppError>,
    ) -> Result<(), AppError> {
        *progress_deadline = None;
        *request_err = new_error;
        let send_result = match self.stdin.as_mut() {
            Some(stdin) => write_command(stdin, b"STOP\n").await,
            None => Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "engine stdin is unavailable",
            )),
        };
        match send_result {
            Ok(()) => {
                *stop_deadline = Some(Instant::now() + self.shared.stop_grace());
                Ok(())
            }
            Err(error) => {
                self.terminate().await;
                let send_error = AppError::other(format!("send STOP: {error}"));
                let final_error = match request_err.take() {
                    Some(AppError::Stalled(message)) => {
                        AppError::Stalled(format!("{message}\n{send_error}"))
                    }
                    _ => send_error,
                };
                Err(final_error)
            }
        }
    }

    async fn terminate(&mut self) {
        self.shared.closed.cancel();
        if let Some(mut child) = self.child.take() {
            let _ = child.start_kill();
            let status = match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
                Ok(result) => result.ok(),
                Err(_) => child.wait().await.ok(),
            };
            self.complete_exit(status).await;
        }
    }

    async fn reap(&mut self) {
        if let Some(mut child) = self.child.take() {
            let status = match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
                Ok(result) => result.ok(),
                Err(_) => {
                    let _ = child.start_kill();
                    child.wait().await.ok()
                }
            };
            self.complete_exit(status).await;
        }
    }

    async fn complete_exit(&mut self, status: Option<ExitStatus>) {
        self.shared.set_exit(status);
        if let Some(mut stderr_task) = self.stderr_task.take() {
            if tokio::time::timeout(Duration::from_secs(1), &mut stderr_task)
                .await
                .is_err()
            {
                stderr_task.abort();
            }
        }
        self.shared.closed.cancel();
    }

    async fn finish(mut self) {
        if self.child.is_some() {
            self.terminate().await;
        }
        if let Some(mut stderr_task) = self.stderr_task.take() {
            if tokio::time::timeout(Duration::from_secs(1), &mut stderr_task)
                .await
                .is_err()
            {
                stderr_task.abort();
            }
        }
        self.stdout_task.abort();
        self.shared.closed.cancel();
        self.shared.actor_done.cancel();
    }
}

enum StartupEvent {
    Cmd(Option<ActorCommand>),
    Line(Option<LineMsg>),
}

enum IdleEvent {
    Cmd(Option<ActorCommand>),
    Line(Option<LineMsg>),
    Exited(Option<ExitStatus>),
}

fn duration_ns(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

fn append_log(log: &Mutex<Vec<u8>>, bytes: &[u8]) {
    let mut tail = log.lock().unwrap_or_else(|error| error.into_inner());
    tail.extend_from_slice(bytes);
    if tail.len() > STDERR_LIMIT {
        let excess = tail.len() - STDERR_LIMIT;
        tail.drain(..excess);
    }
}

#[cfg(unix)]
fn exit_signal(status: &ExitStatus) -> Option<i32> {
    use std::os::unix::process::ExitStatusExt;
    status.signal()
}

#[cfg(not(unix))]
fn exit_signal(_status: &ExitStatus) -> Option<i32> {
    None
}

fn exit_error_text(status: &ExitStatus) -> Option<String> {
    if status.success() {
        return None;
    }
    if let Some(signal) = exit_signal(status) {
        return Some(match signal {
            9 => "signal: killed".to_string(),
            15 => "signal: terminated".to_string(),
            other => format!("signal: {other}"),
        });
    }
    status
        .code()
        .map(|code| format!("exit status {code}"))
        .or_else(|| Some(status.to_string()))
}

fn pending_trigger(
    shared: &Shared,
    cancel: &Cancellation,
    stop: &Cancellation,
    receiver_closed: bool,
) -> Option<Option<AppError>> {
    if shared.shutdown.is_cancelled() {
        Some(Some(AppError::unavailable()))
    } else if cancel.is_cancelled() || receiver_closed {
        Some(Some(AppError::Canceled))
    } else if stop.is_cancelled() {
        Some(None)
    } else {
        None
    }
}

fn append_lines(mut base: String, extras: &[String]) -> String {
    for extra in extras {
        base.push('\n');
        base.push_str(extra);
    }
    base
}

fn finish_unavailable_error(primary: Option<AppError>, read_error: Option<String>) -> AppError {
    let mut extras = Vec::new();
    if primary.is_some() {
        extras.push("inference engine is unavailable".to_string());
    }
    if let Some(error) = read_error {
        extras.push(error);
    }
    match primary {
        Some(AppError::Stalled(message)) => AppError::Stalled(append_lines(message, &extras)),
        Some(AppError::Unavailable(message)) => {
            AppError::Unavailable(append_lines(message, &extras))
        }
        Some(AppError::Other(message)) => AppError::Other(append_lines(message, &extras)),
        Some(AppError::Canceled) => AppError::Canceled,
        Some(other) => other,
        None => AppError::Unavailable(append_lines(
            "inference engine is unavailable".to_string(),
            &extras,
        )),
    }
}

fn reset_progress(
    shared: &Shared,
    now: Instant,
    last_reset: &mut Instant,
    progress_deadline: &mut Option<Instant>,
    reset_every: Duration,
) {
    if now.saturating_duration_since(*last_reset) >= reset_every {
        *progress_deadline = Some(now + shared.progress_timeout());
        *last_reset = now;
    }
}

async fn write_command(stdin: &mut ChildStdin, command: &[u8]) -> std::io::Result<()> {
    match tokio::time::timeout(WRITE_TIMEOUT, async {
        stdin.write_all(command).await?;
        stdin.flush().await
    })
    .await
    {
        Ok(result) => result,
        Err(_) => Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "write timed out",
        )),
    }
}

fn parse_token_bytes(bytes: &[u8]) -> Option<i64> {
    if bytes.len() < 3 || bytes[0] != b'T' || bytes[1] != b' ' {
        return None;
    }
    let mut index = 2;
    while index < bytes.len() && bytes[index] == b' ' {
        index += 1;
    }
    if index == bytes.len() {
        return None;
    }
    let mut negative = false;
    if bytes[index] == b'-' {
        negative = true;
        index += 1;
    }
    if index == bytes.len() {
        return None;
    }
    let mut value: i64 = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if !byte.is_ascii_digit() {
            while index < bytes.len() {
                if bytes[index] != b' ' && bytes[index] != b'\r' {
                    return None;
                }
                index += 1;
            }
            break;
        }
        value = value.wrapping_mul(10).wrapping_add((byte - b'0') as i64);
        index += 1;
    }
    if negative {
        value = value.wrapping_neg();
    }
    Some(value)
}

async fn read_line_bounded<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    limit: usize,
) -> std::io::Result<Option<Vec<u8>>> {
    let mut line = Vec::new();
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if line.is_empty() {
                return Ok(None);
            }
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            return Ok(Some(line));
        }
        if let Some(position) = available.iter().position(|&byte| byte == b'\n') {
            if line.len() + position + 1 > limit {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "bufio.Scanner: token too long",
                ));
            }
            line.extend_from_slice(&available[..position]);
            reader.consume(position + 1);
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            return Ok(Some(line));
        }
        let length = available.len();
        if line.len() + length > limit {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bufio.Scanner: token too long",
            ));
        }
        line.extend_from_slice(available);
        reader.consume(length);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_token_lines_like_upstream() {
        assert_eq!(parse_token_bytes(b"T 65"), Some(65));
        assert_eq!(parse_token_bytes(b"T    65   \r"), Some(65));
        assert_eq!(parse_token_bytes(b"T -12"), Some(-12));
        assert_eq!(parse_token_bytes(b"T  -0"), Some(0));
        assert_eq!(parse_token_bytes(b"T - "), Some(0));
        assert_eq!(parse_token_bytes(b"T \t"), None);
        assert_eq!(parse_token_bytes(b"T\t65"), None);
        assert_eq!(parse_token_bytes(b"T 5x"), None);
        assert_eq!(parse_token_bytes(b"T 5 6"), None);
        assert_eq!(parse_token_bytes(b"T "), None);
        assert_eq!(parse_token_bytes(b"T -"), None);
        assert_eq!(parse_token_bytes(b"T"), None);
    }
}
