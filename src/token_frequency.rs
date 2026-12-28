use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug)]
pub struct TokenFrequency {
    types: Vec<u32>,
}

pub struct FrequencyWriter {
    _handle: Option<tokio::task::JoinHandle<()>>,
}

impl FrequencyWriter {
    pub async fn stop(mut self) {
        if let Some(handle) = self._handle.take() {
            handle.abort();
        }
    }
}

impl TokenFrequency {
    pub fn open(_path: &Path, _types: Vec<u32>) -> Option<Arc<Self>> {
        None
    }

    pub fn track(&self, _pending: &mut BTreeMap<usize, u64>, _id: usize) {}
    pub fn commit(&self, _pending: &BTreeMap<usize, u64>) {}
    pub fn start(self: &Arc<Self>) -> FrequencyWriter {
        FrequencyWriter { _handle: None }
    }
    pub fn total(&self) -> u64 { 0 }
    pub fn build_adaptive_draft(&self, _base: &[u8]) -> Vec<u8> { Vec::new() }
    pub fn counts_snapshot(&self) -> Vec<u64> { vec![0; self.types.len()] }
    pub fn types_snapshot(&self) -> Vec<u32> { self.types.clone() }
}
