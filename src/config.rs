use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;

use crate::profile_lock::ProfileLease;
use crate::token_frequency::TokenFrequency;
use crate::types::{PenaltyDefaults, SamplingDefaults};

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisionConfig {
    #[serde(default)]
    pub executable: String,
    #[serde(default)]
    pub mmproj: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(rename = "limit_images", default)]
    pub limit: i64,
    #[serde(skip)]
    pub disabled: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    #[serde(default)]
    pub executable: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(rename = "cwd", default)]
    pub dir: String,
    #[serde(skip)]
    pub frequency: Option<Arc<TokenFrequency>>,
    #[serde(skip)]
    pub profile_lease: Option<Arc<ProfileLease>>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub vision: VisionConfig,
    #[serde(skip)]
    pub family: String,
    #[serde(rename = "default_penalties", default)]
    pub default_penalties: Option<PenaltyDefaults>,
    #[serde(rename = "default_sampling", default)]
    pub default_sampling: Option<SamplingDefaults>,
    #[serde(rename = "max_tokens", default)]
    pub default_tokens: i64,
    #[serde(rename = "max_request_bytes", default)]
    pub body_limit: i64,
    #[serde(rename = "adaptive_vocab", default)]
    pub adaptive_vocab: bool,
    #[serde(rename = "data_dir", default)]
    pub data_dir: String,
    #[serde(rename = "model_id", default)]
    pub model: String,
    #[serde(default)]
    pub listen: String,
    #[serde(rename = "tokenizer_gguf", default)]
    pub tokenizer: String,
    #[serde(rename = "progress_timeout_seconds", default)]
    pub progress_timeout: i64,
    #[serde(rename = "startup_timeout_seconds", default)]
    pub start_timeout: i64,
    #[serde(default)]
    pub engine: EngineConfig,
}

pub fn load_config(_path: &str) -> Result<Config, String> {
    Err("not implemented".to_string())
}

pub fn read_config(_path: &str, _for_local_ai: bool) -> Result<Config, String> {
    Err("not implemented".to_string())
}

pub fn resolve(base: &Path, path: &str) -> PathBuf {
    let candidate = Path::new(path);
    if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        base.join(candidate)
    }
}

pub fn model_file(_path: &str, _size: &str, _exclude: &[String]) -> Result<String, String> {
    Err("not implemented".to_string())
}

pub fn switch_value(_value: &str) -> Result<bool, String> {
    Err("not implemented".to_string())
}

pub fn model_config(_base: &Config, _options: &crate::proto::ModelOptions) -> Result<Config, String> {
    Err("not implemented".to_string())
}

pub fn request_limit(body_limit: i64) -> i64 {
    if body_limit > 0 { body_limit } else { 8 << 20 }
}
