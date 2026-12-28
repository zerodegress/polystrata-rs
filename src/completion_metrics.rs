use serde::Serialize;

#[derive(Debug, Clone, Default, Serialize)]
pub struct CompletionMetrics {
    pub generated_tokens: u64,
    pub prompt_tokens: u64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub finish: String,
}

pub fn parse_completion_metrics(_fields: &[&str], _generated: i64) -> Option<CompletionMetrics> {
    None
}
