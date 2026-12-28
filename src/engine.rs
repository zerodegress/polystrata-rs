use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{mpsc, OwnedSemaphorePermit, Semaphore};

use crate::cancel::Cancellation;
use crate::config::EngineConfig;
use crate::error::AppError;

pub const QUEUE_CAPACITY: usize = 17;
pub const DEFAULT_PROGRESS_TIMEOUT: Duration = Duration::from_secs(300);
pub const STOP_TIMEOUT: Duration = Duration::from_secs(15);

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
}

pub struct QueuePermit {
    _permit: OwnedSemaphorePermit,
}

pub struct LanePermit {
    _permit: OwnedSemaphorePermit,
}

pub struct Engine {
    queue: Arc<Semaphore>,
    lane: Arc<Semaphore>,
    shutdown: Cancellation,
    max_context: i64,
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str("Engine") }
}

impl Engine {
    pub fn test_stub(max_context: i64, queue_capacity: usize) -> Arc<Self> {
        Arc::new(Self {
            queue: Arc::new(Semaphore::new(queue_capacity)),
            lane: Arc::new(Semaphore::new(1)),
            shutdown: Cancellation::new(),
            max_context,
        })
    }
    pub async fn start(_cfg: EngineConfig, _startup_timeout: Duration) -> Result<Arc<Self>, String> {
        Err("not implemented".to_string())
    }
    pub fn max_context(&self) -> i64 { self.max_context }
    pub fn set_progress_timeout(&self, _duration: Duration) {}
    pub fn set_stop_grace(&self, _duration: Duration) {}
    pub fn healthy(&self) -> bool { !self.shutdown.is_cancelled() }
    pub fn admit(&self) -> Result<QueuePermit, AppError> {
        if !self.healthy() { return Err(AppError::unavailable()); }
        self.queue.clone().try_acquire_owned().map(|permit| QueuePermit { _permit: permit }).map_err(|_| AppError::QueueFull)
    }
    pub fn queue_len(&self) -> usize { self.queue.clone().available_permits() }
    pub async fn acquire_lane(&self, cancel: &Cancellation) -> Result<LanePermit, AppError> {
        tokio::select! {
            permit = self.lane.clone().acquire_owned() => permit.map(|permit| LanePermit { _permit: permit }).map_err(|_| AppError::unavailable()),
            _ = cancel.cancelled() => Err(AppError::Canceled),
            _ = self.shutdown.cancelled() => Err(AppError::unavailable()),
        }
    }
    pub fn start_generation(&self, _command: Vec<u8>, _lane: LanePermit, _cancel: Cancellation) -> Result<Generation, AppError> {
        Err(AppError::unavailable())
    }
    pub fn mark_unavailable(&self) { self.shutdown.cancel(); }
    pub async fn close(self: &Arc<Self>) {}
    pub fn last_completion(&self) -> Option<Arc<CompletionMetrics>> { None }
}

pub use crate::completion_metrics::CompletionMetrics;
