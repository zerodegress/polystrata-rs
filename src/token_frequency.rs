use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::optimization::{read_sidecar, valid_draft, write_optimization_file};

#[derive(Debug)]
struct FrequencyState {
    counts: Vec<u64>,
    dirty: bool,
}

#[derive(Debug)]
pub struct TokenFrequency {
    path: PathBuf,
    types: Vec<u32>,
    state: Mutex<FrequencyState>,
}

pub struct FrequencyWriter {
    handle: Option<tokio::task::JoinHandle<()>>,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
}

impl FrequencyWriter {
    pub async fn stop(mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.await;
        }
    }
}

impl TokenFrequency {
    pub fn open(path: &Path, types: Vec<u32>) -> Option<Arc<Self>> {
        const WIDTH: usize = 8;
        let mut counts = vec![0u64; types.len()];
        let limit = (types.len() as i64).saturating_mul(WIDTH as i64);
        match read_sidecar(path, limit) {
            Ok(data) if data.len() == types.len() * WIDTH => {
                for (slot, chunk) in counts.iter_mut().zip(data.as_chunks::<WIDTH>().0) {
                    *slot = u64::from_le_bytes(*chunk);
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => {
                eprintln!("token frequency unavailable at {}: {err}", path.display());
                return None;
            }
            Ok(_) => {
                eprintln!(
                    "token frequency unavailable at {}: unexpected file size",
                    path.display()
                );
                return None;
            }
        }
        Some(Arc::new(Self {
            path: path.to_path_buf(),
            types,
            state: Mutex::new(FrequencyState {
                counts,
                dirty: false,
            }),
        }))
    }

    fn lock_state(&self) -> MutexGuard<'_, FrequencyState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn track(&self, pending: &mut BTreeMap<usize, u64>, id: usize) {
        if id < self.types.len() && self.types[id] != 3 && self.types[id] != 4 {
            let count = pending.entry(id).or_insert(0);
            *count = count.wrapping_add(1);
        }
    }

    pub fn commit(&self, pending: &BTreeMap<usize, u64>) {
        if pending.is_empty() {
            return;
        }
        let mut state = self.lock_state();
        for (id, count) in pending {
            if let Some(slot) = state.counts.get_mut(*id) {
                *slot = slot.saturating_add(*count);
            }
        }
        state.dirty = true;
    }

    pub fn start(self: &Arc<Self>) -> FrequencyWriter {
        let frequency = Arc::clone(self);
        let (stop, mut stop_rx) = tokio::sync::oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(30));
            ticker.tick().await;
            loop {
                tokio::select! {
                    _ = ticker.tick() => frequency.flush_async().await,
                    _ = &mut stop_rx => {
                        frequency.flush_async().await;
                        break;
                    }
                }
            }
        });
        FrequencyWriter {
            handle: Some(handle),
            stop: Some(stop),
        }
    }

    pub fn total(&self) -> u64 {
        let state = self.lock_state();
        state
            .counts
            .iter()
            .fold(0u64, |sum, count| sum.wrapping_add(*count))
    }

    pub fn build_adaptive_draft(&self, base: &[u8]) -> Vec<u8> {
        let counts = {
            let state = self.lock_state();
            state.counts.clone()
        };
        let vocab = counts.len();
        let mut seen = vec![false; vocab];
        let mut out = Vec::new();
        if valid_draft(base, vocab) {
            out.extend_from_slice(base);
            for chunk in base.as_chunks::<4>().0 {
                let id = u32::from_le_bytes(*chunk) as usize;
                if id < seen.len() {
                    seen[id] = true;
                }
            }
        }
        struct Candidate {
            id: usize,
            count: u64,
        }
        let mut total = 0u64;
        let mut candidates = Vec::new();
        for (id, count) in counts.iter().enumerate() {
            if *count == 0 || self.types[id] == 3 || self.types[id] == 4 {
                continue;
            }
            total = total.wrapping_add(*count);
            if !seen[id] {
                candidates.push(Candidate { id, count: *count });
            }
        }
        if total == 0 || candidates.is_empty() {
            return out;
        }
        candidates.sort_by(|left, right| {
            right
                .count
                .cmp(&left.count)
                .then_with(|| left.id.cmp(&right.id))
        });
        let mut covered = 0u64;
        for (id, count) in counts.iter().enumerate() {
            if seen[id] {
                covered = covered.wrapping_add(*count);
            }
        }
        let target = (total as f64 * 0.99) as u64;
        for candidate in candidates {
            if covered >= target {
                break;
            }
            out.extend_from_slice(&(candidate.id as u32).to_le_bytes());
            covered = covered.wrapping_add(candidate.count);
        }
        out
    }

    pub fn counts_snapshot(&self) -> Vec<u64> {
        self.lock_state().counts.clone()
    }

    pub fn types_snapshot(&self) -> Vec<u32> {
        self.types.clone()
    }

    async fn flush_async(self: &Arc<Self>) {
        let data = {
            let mut state = self.lock_state();
            if !state.dirty {
                return;
            }
            let mut data = Vec::with_capacity(8 * state.counts.len());
            for count in &state.counts {
                data.extend_from_slice(&count.to_le_bytes());
            }
            state.dirty = false;
            data
        };
        let path = self.path.clone();
        let result =
            tokio::task::spawn_blocking(move || write_optimization_file(&path, &data)).await;
        match result {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                eprintln!("save token frequency: {err}");
                self.lock_state().dirty = true;
            }
            Err(err) => {
                eprintln!("save token frequency: {err}");
                self.lock_state().dirty = true;
            }
        }
    }

    #[allow(dead_code)]
    fn flush(&self) {
        let data = {
            let mut state = self.lock_state();
            if !state.dirty {
                return;
            }
            let mut data = Vec::with_capacity(8 * state.counts.len());
            for count in &state.counts {
                data.extend_from_slice(&count.to_le_bytes());
            }
            state.dirty = false;
            data
        };
        if let Err(err) = write_optimization_file(&self.path, &data) {
            eprintln!("save token frequency: {err}");
            self.lock_state().dirty = true;
        }
    }
}
