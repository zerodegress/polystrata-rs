use crate::config::Config;
use crate::config::EngineConfig;
use crate::error::AppError;
use crate::gguf::TokenizerMetadata;
use crate::profile_lock::ProfileLease;
use crate::tokenizer::Tokenizer;
use std::sync::Arc;

pub fn prepare_optimization(
    _config: &Config,
    _metadata: &TokenizerMetadata,
    _tokenizer: Option<&Tokenizer>,
) -> (EngineConfig, Option<Arc<ProfileLease>>) {
    (EngineConfig::default(), None)
}

pub fn optimization_data_dir(_configured: &str) -> Result<String, String> {
    Err("not implemented".to_string())
}
pub fn model_fingerprint(_files: &[String]) -> Result<String, AppError> {
    Err(AppError::other("not implemented"))
}
pub fn valid_profile(_data: &[u8], _layers: u32, _experts: u32) -> bool { false }
pub fn valid_draft(_data: &[u8], _vocab: usize) -> bool { false }
pub fn last_engine_value(_args: &[String], _flag: &str) -> String { String::new() }
pub fn has_engine_option(_args: &[String], _flags: &[&str]) -> bool { false }
pub fn draft_discovery_allowed(_args: &[String]) -> bool { false }
