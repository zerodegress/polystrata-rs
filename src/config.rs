use std::ffi::OsString;
use std::fs::{self, File};
use std::io::Read;
use std::net::IpAddr;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, OnceLock};

use regex::Regex;
use serde::Deserialize;

use crate::profile_lock::ProfileLease;
use crate::token_frequency::TokenFrequency;
use crate::types::{deserialize_null_default, ChatRequest, PenaltyDefaults, SamplingDefaults};

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisionConfig {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub executable: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub mmproj: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub args: Vec<String>,
    #[serde(
        rename = "limit_images",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub limit: i64,
    #[serde(skip)]
    pub disabled: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub executable: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub args: Vec<String>,
    #[serde(rename = "cwd", default, deserialize_with = "deserialize_null_default")]
    pub dir: String,
    #[serde(skip)]
    pub frequency: Option<Arc<TokenFrequency>>,
    #[serde(skip)]
    pub profile_lease: Option<Arc<ProfileLease>>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub vision: VisionConfig,
    #[serde(skip)]
    pub family: String,
    #[serde(rename = "default_penalties", default)]
    pub default_penalties: Option<PenaltyDefaults>,
    #[serde(rename = "default_sampling", default)]
    pub default_sampling: Option<SamplingDefaults>,
    #[serde(
        rename = "max_tokens",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub default_tokens: i64,
    #[serde(
        rename = "max_request_bytes",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub body_limit: i64,
    #[serde(
        rename = "adaptive_vocab",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub adaptive_vocab: bool,
    #[serde(
        rename = "data_dir",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub data_dir: String,
    #[serde(
        rename = "model_id",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub model: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub listen: String,
    #[serde(
        rename = "tokenizer_gguf",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub tokenizer: String,
    #[serde(
        rename = "progress_timeout_seconds",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub progress_timeout: i64,
    #[serde(
        rename = "startup_timeout_seconds",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub start_time: i64,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub engine: EngineConfig,
}

pub(crate) fn rewrite_unknown_field_error(message: &str) -> Option<String> {
    let rest = message.strip_prefix("unknown field `")?;
    let field = if let Some((field, _)) = rest.split_once("`, expected ") {
        field
    } else {
        let end = rest.find('`')?;
        &rest[..end]
    };
    Some(format!("json: unknown field \"{field}\""))
}

fn format_json_error(err: &serde_json::Error) -> String {
    let message = err.to_string();
    rewrite_unknown_field_error(&message).unwrap_or(message)
}

fn parse_config(data: &[u8]) -> Result<Config, String> {
    let mut decoder = serde_json::Deserializer::from_slice(data);
    let config = Config::deserialize(&mut decoder).map_err(|err| format_json_error(&err))?;
    match decoder.end() {
        Ok(()) => Ok(config),
        Err(err) => {
            let message = err.to_string();
            if message.starts_with("trailing characters") {
                Err("expected one configuration object".to_string())
            } else {
                Err(message)
            }
        }
    }
}

pub fn parse_loopback_host_port(addr: &str) -> Result<(IpAddr, &str), String> {
    let (host, port) = if let Some(rest) = addr.strip_prefix('[') {
        let Some(end) = rest.find(']') else {
            return Err("missing ']' in address".to_string());
        };
        let (host, tail) = rest.split_at(end);
        let Some(port) = tail.strip_prefix("]:") else {
            return Err("missing port in address".to_string());
        };
        if port.contains(':') || port.contains('[') || port.contains(']') {
            return Err("too many colons in address".to_string());
        }
        (host, port)
    } else {
        let Some(index) = addr.rfind(':') else {
            return Err("missing port in address".to_string());
        };
        let host = &addr[..index];
        let port = &addr[index + 1..];
        if host.contains(':')
            || host.contains('[')
            || host.contains(']')
            || port.contains('[')
            || port.contains(']')
        {
            return Err("invalid host:port".to_string());
        }
        (host, port)
    };
    let ip: IpAddr = host.parse().map_err(|_| "invalid IP address".to_string())?;
    let loopback = match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6
                    .to_ipv4_mapped()
                    .is_some_and(|mapped| mapped.is_loopback())
        }
    };
    if !loopback {
        return Err("address is not loopback".to_string());
    }
    let normalized = match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(ip, IpAddr::V4),
        other => other,
    };
    Ok((normalized, port))
}

fn is_loopback_listen(listen: &str) -> bool {
    parse_loopback_host_port(listen).is_ok()
}

pub async fn bind_loopback(addr: &str, err_msg: &str) -> Result<tokio::net::TcpListener, String> {
    let (ip, port) = parse_loopback_host_port(addr).map_err(|_| err_msg.to_string())?;
    let socket = if port.is_empty() {
        std::net::SocketAddr::new(ip, 0)
    } else if let Ok(port_num) = port.parse::<u16>() {
        std::net::SocketAddr::new(ip, port_num)
    } else {
        let host_port = match ip {
            IpAddr::V4(v4) => format!("{v4}:{port}"),
            IpAddr::V6(v6) => format!("[{v6}]:{port}"),
        };
        let mut resolved = tokio::net::lookup_host(host_port)
            .await
            .map_err(|err| err.to_string())?;
        resolved
            .next()
            .ok_or_else(|| format!("unknown port {port}"))?
    };
    tokio::net::TcpListener::bind(socket)
        .await
        .map_err(|err| err.to_string())
}

fn normalize_components(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    let mut parts: Vec<OsString> = Vec::new();
    let mut root = false;
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => out.push(prefix.as_os_str()),
            Component::RootDir => root = true,
            Component::CurDir => {}
            Component::ParentDir => {
                if let Some(last) = parts.last() {
                    if last != ".." {
                        parts.pop();
                    } else if !root {
                        parts.push(OsString::from(".."));
                    }
                } else if !root {
                    parts.push(OsString::from(".."));
                }
            }
            Component::Normal(name) => parts.push(name.to_os_string()),
        }
    }
    if root {
        out.push(std::path::MAIN_SEPARATOR.to_string());
    }
    for part in parts {
        out.push(part);
    }
    if out.as_os_str().is_empty() {
        out.push(".");
    }
    out
}

fn normalize_join(base: &Path, path: &Path) -> PathBuf {
    let mut combined = base.to_path_buf();
    combined.push(path);
    if combined.as_os_str().is_empty() {
        return combined;
    }
    normalize_components(&combined)
}

pub(crate) fn go_abs(path: &str) -> Result<String, String> {
    let input = Path::new(path);
    let result = if input.is_absolute() {
        normalize_components(input)
    } else {
        let current = std::env::current_dir().map_err(|err| err.to_string())?;
        normalize_join(&current, input)
    };
    Ok(path_string(result))
}

pub(crate) fn path_string(path: PathBuf) -> String {
    path.to_string_lossy().into_owned()
}

fn go_ext(path: &str) -> &str {
    let base_start = path.rfind('/').map_or(0, |index| index + 1);
    let base = &path[base_start..];
    match base.rfind('.') {
        Some(index) => &base[index..],
        None => "",
    }
}

fn trim_ext(path: &str) -> &str {
    let ext = go_ext(path);
    if ext.is_empty() {
        path
    } else {
        &path[..path.len() - ext.len()]
    }
}

pub(crate) fn model_stem(path: &str) -> &str {
    trim_ext(path)
}

fn split_regex() -> &'static Regex {
    static SPLIT: OnceLock<Regex> = OnceLock::new();
    SPLIT.get_or_init(|| {
        Regex::new(r"(?i)-([0-9]{5})-of-[0-9]{5}\.gguf$").expect("valid shard regex")
    })
}

fn split_group(name: &str) -> Option<String> {
    split_regex()
        .captures(name)
        .and_then(|captures| captures.get(1))
        .map(|matched| matched.as_str().to_string())
}

pub fn load_config(path: &str) -> Result<Config, String> {
    read_config(path, false)
}

pub fn read_config(path: &str, for_local_ai: bool) -> Result<Config, String> {
    let absolute = go_abs(path)?;
    let file = File::open(&absolute).map_err(|err| format!("open {absolute}: {err}"))?;
    let mut data = Vec::new();
    file.take(1 << 20)
        .read_to_end(&mut data)
        .map_err(|err| err.to_string())?;
    let mut config = parse_config(&data)?;
    if (!for_local_ai && config.model.is_empty()) || config.engine.executable.is_empty() {
        return Err("model_id and engine.executable are required".to_string());
    }
    if let Some(penalties) = config.default_penalties.as_ref() {
        let mut request = ChatRequest::default();
        penalties.apply(&mut request);
        if request.repeat_penalty == Some(0.0) {
            return Err("default_penalties: repeat_penalty must be positive".to_string());
        }
        request
            .validate_sampling()
            .map_err(|err| format!("default_penalties: {err}"))?;
    }
    if let Some(sampling) = config.default_sampling.as_ref() {
        sampling
            .validate(false)
            .map_err(|err| format!("default_sampling: {err}"))?;
    }
    if config.listen.is_empty() {
        config.listen = "127.0.0.1:8080".to_string();
    }
    if !is_loopback_listen(&config.listen) {
        return Err("listen must use a loopback IP, such as 127.0.0.1:8080".to_string());
    }
    let base_dir = Path::new(&absolute)
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    if !config.data_dir.is_empty() && config.data_dir != "-" {
        config.data_dir = path_string(resolve(&base_dir, &config.data_dir));
    }
    config.engine.dir = path_string(resolve(&base_dir, &config.engine.dir));
    if config.engine.executable.contains('/') || config.engine.executable.contains('\\') {
        config.engine.executable = path_string(resolve(
            Path::new(&config.engine.dir),
            &config.engine.executable,
        ));
    }
    if !config.vision.mmproj.is_empty() {
        config.vision.mmproj = path_string(resolve(
            Path::new(&config.engine.dir),
            &config.vision.mmproj,
        ));
    }
    if config.vision.executable.contains(std::path::MAIN_SEPARATOR) {
        config.vision.executable = path_string(resolve(
            Path::new(&config.engine.dir),
            &config.vision.executable,
        ));
    }
    if !config.tokenizer.is_empty() {
        config.tokenizer = path_string(resolve(&base_dir, &config.tokenizer));
    } else {
        let args = &config.engine.args;
        for index in 0..args.len() {
            if args[index] == "--model" && index + 1 < args.len() {
                config.tokenizer =
                    path_string(resolve(Path::new(&config.engine.dir), &args[index + 1]));
            }
        }
    }
    if !for_local_ai && config.tokenizer.is_empty() {
        return Err("provide tokenizer_gguf or engine.args with --model PATH".to_string());
    }
    if config.default_tokens < 0 || config.body_limit < 0 {
        return Err("invalid max_tokens or max_request_bytes".to_string());
    }
    if config.progress_timeout < 0 || config.progress_timeout > 86400 {
        return Err("progress_timeout_seconds must be between 0 and 86400".to_string());
    }
    if config.start_time == 0 {
        config.start_time = 1800;
    }
    if config.start_time < 1 || config.start_time > 86400 {
        return Err("startup_timeout_seconds must be between 1 and 86400".to_string());
    }
    Ok(config)
}

pub fn resolve(base: &Path, path: &str) -> PathBuf {
    let candidate = Path::new(path);
    if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        normalize_join(base, candidate)
    }
}

fn is_gguf_extension(path: &str) -> bool {
    go_ext(path).eq_ignore_ascii_case(".gguf")
}

pub fn model_file(path: &str, size: &str, exclude: &[String]) -> Result<String, String> {
    let absolute = go_abs(path)?;
    let metadata = fs::metadata(&absolute).map_err(|err| format!("stat {absolute}: {err}"))?;
    if !metadata.is_dir() {
        if !is_gguf_extension(&absolute) {
            return Err("expected a GGUF file".to_string());
        }
        if let Some(group) = split_group(&absolute) {
            if group != "00001" {
                return Err("select the first GGUF shard".to_string());
            }
        }
        return Ok(absolute);
    }
    let mut directory = PathBuf::from(&absolute);
    let base_size = Path::new(size).file_name().and_then(|name| name.to_str());
    if !size.is_empty()
        && size != "."
        && size != ".."
        && !size.contains('/')
        && base_size == Some(size)
    {
        let sub = directory.join(size);
        if let Ok(sub_meta) = fs::metadata(&sub) {
            if sub_meta.is_dir() {
                directory = sub;
            }
        }
    }
    let entries = fs::read_dir(&directory).map_err(|err| err.to_string())?;
    let size_lower = size.to_lowercase();
    let base_name = directory
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("")
        .to_lowercase();
    let match_size = !size_lower.is_empty() && !base_name.contains(&size_lower);
    let mut matches = Vec::new();
    for entry_result in entries {
        let entry = entry_result.map_err(|err| err.to_string())?;
        let candidate = directory.join(entry.file_name());
        let candidate_text = path_string(candidate);
        if exclude.iter().any(|value| value == &candidate_text) {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let lower = name.to_lowercase();
        let file_type = entry.file_type().map_err(|err| err.to_string())?;
        if file_type.is_dir()
            || !lower.ends_with(".gguf")
            || lower.contains("mmproj")
            || (match_size && !lower.contains(&size_lower))
        {
            continue;
        }
        if let Some(group) = split_group(&lower) {
            if group != "00001" {
                continue;
            }
        }
        matches.push(candidate_text);
    }
    if matches.len() != 1 {
        return Err(format!(
            "found {} candidate GGUF models in directory; specify ModelFile",
            matches.len()
        ));
    }
    Ok(matches.remove(0))
}

pub fn switch_value(value: &str) -> Result<bool, String> {
    match value.to_lowercase().as_str() {
        "" | "on" | "true" | "yes" | "1" => Ok(true),
        "off" | "false" | "no" | "0" => Ok(false),
        _ => Err(format!("invalid boolean {value:?}")),
    }
}

fn set_arg(args: &mut Vec<String>, key: &str, value: &str, takes_value: bool, enabled: bool) {
    let old = std::mem::take(args);
    let mut out = Vec::with_capacity(old.len() + 2);
    let mut index = 0;
    while index < old.len() {
        if old[index] == key {
            if takes_value && index + 1 < old.len() && !old[index + 1].starts_with("--") {
                index += 1;
            }
            index += 1;
            continue;
        }
        out.push(old[index].clone());
        index += 1;
    }
    if enabled {
        out.push(key.to_string());
        if takes_value {
            out.push(value.to_string());
        }
    }
    *args = out;
}

pub fn model_config(base: &Config, options: &crate::proto::ModelOptions) -> Result<Config, String> {
    let mut config = base.clone();
    let mut args = config.engine.args.clone();
    if options.context_size > 0 {
        set_arg(
            &mut args,
            "--max-context",
            &options.context_size.to_string(),
            true,
            true,
        );
    }
    if options.threads > 0 {
        set_arg(
            &mut args,
            "--threads",
            &options.threads.to_string(),
            true,
            true,
        );
    }
    let root = resolve(Path::new(&config.engine.dir), &options.model_path);
    let mut file = if options.model_file.is_empty() {
        options.model.clone()
    } else {
        options.model_file.clone()
    };
    let mut size = String::new();
    let mut shards: Vec<String> = Vec::new();
    if !options.mm_proj.is_empty() {
        config.vision.mmproj = path_string(resolve(&root, &options.mm_proj));
    }
    if options.limit_image_per_prompt > 0 {
        config.vision.limit = i64::from(options.limit_image_per_prompt);
    }
    for option in &options.options {
        let (key_raw, value) = match option.find([':', '=']) {
            Some(index) => (
                option[..index].to_string(),
                option[index + 1..].trim().to_string(),
            ),
            None => (option.clone(), String::new()),
        };
        let key = key_raw.trim().to_lowercase().replace('_', "-");
        match key.as_str() {
            "data-dir" => config.data_dir = value,
            "model-dir" | "model-path" | "gguf-dir" => file = value,
            "family" => config.family = value.to_lowercase(),
            "size" | "quant" => size = value,
            "mmproj" => {
                config.vision.mmproj = path_string(resolve(&root, &value));
            }
            "vision" => {
                let enabled = switch_value(&value)?;
                config.vision.disabled = !enabled;
            }
            "inkling-small-card" | "small-card" => {
                let enabled = switch_value(&value)?;
                set_arg(&mut args, "--attn-requant", "q5_k", true, enabled);
                set_arg(&mut args, "--loop-bf16", "", false, enabled);
                set_arg(&mut args, "--tail-skip", "4", true, enabled);
            }
            "engine-arg" => {
                let (flag, arg_value, has_value) = match value.find(['=', ' ', '\t']) {
                    Some(index) => (
                        value[..index].to_string(),
                        value[index + 1..].trim().to_string(),
                        true,
                    ),
                    None => (value.clone(), String::new(), false),
                };
                if !flag.starts_with("--") || flag.len() < 3 {
                    return Err("engine_arg expects --flag or --flag=value".to_string());
                }
                if flag == "--shard" {
                    if !has_value || arg_value.is_empty() {
                        return Err("--shard needs a path".to_string());
                    }
                    shards.push(arg_value);
                } else {
                    set_arg(&mut args, &flag, &arg_value, has_value, true);
                }
            }
            "basinkv" | "ple-direct" | "vram-pool" | "draft-head-q4" | "no-draft" => {
                let enabled = switch_value(&value)?;
                if key == "basinkv" {
                    set_arg(&mut args, "--kv-sparse", "", false, false);
                }
                if key == "ple-direct" {
                    set_arg(&mut args, "--ple-mmap", "", false, !enabled);
                }
                set_arg(&mut args, &format!("--{key}"), "", false, enabled);
            }
            "stage-ring" => {
                let enabled = switch_value(&value)?;
                let value = if enabled { "1" } else { "0" };
                set_arg(&mut args, "--stage-ring", value, true, true);
            }
            "context" | "context-size" | "max-context" | "threads" | "kv" | "ple-gguf"
            | "basinkv-index" | "basinkv-kv-quant" | "vram-reserve-mib" | "ram-experts-mib"
            | "window" | "draft-vocab-file" | "tail-skip" | "defer-rank" | "expert-profile"
            | "prompt-batch" | "stage-ahead" | "stage-mib" | "prompt-cache" => {
                let normalized = if key == "context" || key == "context-size" {
                    "max-context"
                } else {
                    key.as_str()
                };
                if value.is_empty() {
                    return Err(format!("missing value for {normalized}"));
                }
                set_arg(&mut args, &format!("--{normalized}"), &value, true, true);
            }
            _ => {}
        }
    }
    if file.is_empty() {
        return Err("missing model".to_string());
    }
    let mut aux = vec![config.vision.mmproj.clone()];
    for flag in ["--ple-gguf", "--loop-adapter", "--draft-model"] {
        let value = crate::optimization::last_engine_value(&args, flag);
        if !value.is_empty() {
            aux.push(path_string(resolve(Path::new(&config.engine.dir), &value)));
        }
    }
    let resolved_model = resolve(&root, &file);
    let path = model_file(&path_string(resolved_model), &size, &aux)?;
    let old_model = crate::optimization::last_engine_value(&config.engine.args, "--model");
    if !shards.is_empty()
        || (!old_model.is_empty()
            && path_string(resolve(Path::new(&config.engine.dir), &old_model)) != path)
    {
        set_arg(&mut args, "--shard", "", true, false);
    }
    for shard in &shards {
        args.push("--shard".to_string());
        args.push(shard.clone());
    }
    set_arg(&mut args, "--model", &path, true, true);
    config.engine.args = args;
    config.tokenizer = path.clone();
    config.model = options.model.clone();
    if config.model.is_empty() {
        config.model = path;
    }
    Ok(config)
}

pub fn request_limit(body_limit: i64) -> i64 {
    if body_limit > 0 {
        body_limit
    } else {
        8 << 20
    }
}
