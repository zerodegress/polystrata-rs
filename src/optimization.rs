use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::config::{path_string, resolve, Config, EngineConfig};
use crate::error::AppError;
use crate::gguf::TokenizerMetadata;
use crate::profile_lock::ProfileLease;
use crate::token_frequency::TokenFrequency;
use crate::tokenizer::Tokenizer;

const PROFILE_NAME: &str = "expert-profile.txt";
const DRAFT_NAME: &str = "draft-vocab.bin";

fn log_message(message: impl AsRef<str>) {
    eprintln!("{}", message.as_ref());
}

fn env_value(name: &str) -> String {
    std::env::var(name).unwrap_or_default()
}

pub fn optimization_data_dir(configured: &str) -> Result<String, String> {
    if !configured.is_empty() {
        return Ok(configured.to_string());
    }
    let data_dir = env_value("POLYSTRATA_DATA_DIR");
    if !data_dir.is_empty() {
        return Ok(data_dir);
    }
    let localai = env_value("LOCALAI_DATA_PATH");
    if !localai.is_empty() {
        if localai == "-" {
            return Ok("-".to_string());
        }
        return Ok(path_string(resolve(Path::new(&localai), "polystrata-data")));
    }
    let mut state = env_value("XDG_STATE_HOME");
    if !Path::new(&state).is_absolute() {
        let home = env_value("HOME");
        if home.is_empty() {
            return Err("$HOME is not defined".to_string());
        }
        state = path_string(resolve(Path::new(&home), ".local/state"));
    }
    Ok(path_string(resolve(Path::new(&state), "polystrata-go")))
}

fn engine_values(args: &[String], flag: &str) -> Vec<String> {
    let mut values = Vec::new();
    let mut index = 0;
    while index + 1 < args.len() {
        if args[index] == flag {
            index += 1;
            values.push(args[index].clone());
        }
        index += 1;
    }
    values
}

pub fn last_engine_value(args: &[String], flag: &str) -> String {
    engine_values(args, flag).pop().unwrap_or_default()
}

pub fn has_engine_option(args: &[String], flags: &[&str]) -> bool {
    args.iter().any(|arg| flags.iter().any(|flag| arg == flag))
}

pub fn draft_discovery_allowed(args: &[String]) -> bool {
    let q4 = has_engine_option(args, &["--draft-head-q4"])
        || env_value("STRATA_QWEN4_DRAFT_HEAD_Q4") == "1";
    let window = last_engine_value(args, "--window")
        .parse::<i64>()
        .unwrap_or(0);
    let draft_screen = env_value("STRATA_POLY_DRAFT_SCREEN").to_ascii_lowercase();
    q4 && window != 1
        && !has_engine_option(
            args,
            &[
                "--no-draft",
                "--draft-model",
                "--dflash2",
                "--batch-mtp",
                "--draft-vocab",
                "--draft-vocab-file",
                "--dmtp",
                "--draft-screen",
            ],
        )
        && env_value("STRATA_QWEN4_DRAFT_VOCAB_FILE").is_empty()
        && env_value("STRATA_POLY_DF2_VOCAB").is_empty()
        && env_value("STRATA_POLY_DMTP_DIR").is_empty()
        && !matches!(draft_screen.as_str(), "1" | "on" | "true" | "yes")
        && !env_value("STRATA_QWEN4_DRAFT_HEAD2").starts_with('1')
}

pub fn model_files(cfg: &EngineConfig, model: &str, count: u32) -> Result<Vec<String>, String> {
    let mut files = vec![model.to_string()];
    let explicit = engine_values(&cfg.args, "--shard");
    for shard in &explicit {
        files.push(path_string(resolve(Path::new(&cfg.dir), shard)));
    }
    let ple = last_engine_value(&cfg.args, "--ple-gguf");
    if explicit.is_empty() && count > 1 {
        if count > 99999 {
            return Err("invalid GGUF split count".to_string());
        }
        let suffix = format!("-00001-of-{count:05}.gguf");
        if let Some(stem) = model.strip_suffix(&suffix) {
            for index in 2..=count {
                let shard = format!("{stem}-{index:05}-of-{count:05}.gguf");
                if !ple.is_empty() && index == count {
                    if let Err(err) = fs::metadata(&shard) {
                        if err.kind() == ErrorKind::NotFound {
                            break;
                        }
                    }
                }
                files.push(shard);
            }
        } else if !(count == 2 && !ple.is_empty()) {
            return Err(format!("cannot infer GGUF shards for {model}"));
        }
    }
    files.push(String::new());
    for option in ["--ple-gguf", "--loop-adapter"] {
        let mut value = last_engine_value(&cfg.args, option);
        if !value.is_empty() {
            value = path_string(resolve(Path::new(&cfg.dir), &value));
        }
        files.push(value);
    }
    Ok(files)
}

pub fn model_fingerprint(files: &[String]) -> Result<String, AppError> {
    let mut hasher = Sha256::new();
    for path in files {
        if path.is_empty() {
            hasher.update((-1i64).to_le_bytes());
            continue;
        }
        if let Err(err) = hash_model_sample(&mut hasher, path) {
            return Err(AppError::other(format!("fingerprint {path}: {err}")));
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn hash_model_sample(hasher: &mut Sha256, path: &str) -> Result<(), String> {
    let mut file = File::open(path).map_err(|err| err.to_string())?;
    let metadata = file.metadata().map_err(|err| err.to_string())?;
    let size = metadata.len();
    if !metadata.is_file() || size == 0 {
        return Err("expected a nonempty regular model file".to_string());
    }
    hasher.update(size.to_le_bytes());
    let sample_size: u64 = 64 << 10;
    let end = size.saturating_sub(sample_size);
    for start in [0, end / 2, end] {
        let count = sample_size.min(size - start) as usize;
        let mut buffer = vec![0u8; count];
        file.seek(SeekFrom::Start(start))
            .map_err(|err| err.to_string())?;
        file.read_exact(&mut buffer)
            .map_err(|err| err.to_string())?;
        hasher.update(&buffer);
    }
    Ok(())
}

#[cfg(unix)]
pub fn ensure_private_dir(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true).mode(0o700);
    builder.create(path)
}

#[cfg(not(unix))]
pub fn ensure_private_dir(path: &Path) -> io::Result<()> {
    fs::create_dir_all(path)
}

fn create_temp_file(directory: &Path) -> io::Result<(PathBuf, File)> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    for _ in 0..128 {
        let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let candidate = directory.join(format!(".import-{pid}-{sequence}-{nanos}"));
        let mut options = OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&candidate) {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        ErrorKind::AlreadyExists,
        "cannot create temporary file",
    ))
}

pub fn write_optimization_file(path: &Path, data: &[u8]) -> io::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let (temporary, mut file) = create_temp_file(parent)?;
    let mut result = file.write_all(data).and_then(|_| file.sync_all());
    drop(file);
    if result.is_ok() {
        result = fs::rename(&temporary, path);
    }
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

pub fn read_sidecar(path: &Path, limit: i64) -> io::Result<Vec<u8>> {
    let info = fs::metadata(path)?;
    if !info.is_file() || info.len() as i64 > limit {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "expected a regular sidecar within size limit",
        ));
    }
    let file = File::open(path)?;
    let mut data = Vec::new();
    file.take((limit.max(0) as u64).saturating_add(1))
        .read_to_end(&mut data)?;
    if data.len() as i64 > limit {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "sidecar exceeds size limit",
        ));
    }
    Ok(data)
}

pub fn valid_draft(data: &[u8], vocab: usize) -> bool {
    if data.is_empty() || data.len() % 4 != 0 || data.len() / 4 > vocab {
        return false;
    }
    let mut seen = vec![false; vocab];
    for chunk in data.as_chunks::<4>().0 {
        let id = u32::from_le_bytes(*chunk) as usize;
        if id >= vocab || seen[id] {
            return false;
        }
        seen[id] = true;
    }
    true
}

pub fn valid_profile(data: &[u8], layers: u32, experts: u32) -> bool {
    let text = match std::str::from_utf8(data) {
        Ok(text) => text,
        Err(_) => return false,
    };
    let mut seen = std::collections::HashSet::new();
    for raw_line in text.as_bytes().split_inclusive(|&byte| byte == b'\n') {
        if raw_line.len() > 65536 {
            return false;
        }
        let line_bytes = raw_line.strip_suffix(b"\n").unwrap_or(raw_line);
        let line_bytes = line_bytes.strip_suffix(b"\r").unwrap_or(line_bytes);
        let Ok(line) = std::str::from_utf8(line_bytes) else {
            return false;
        };
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.is_empty() {
            continue;
        }
        if fields.len() != 3 {
            return false;
        }
        let Some(layer) = parse_decimal_u32(fields[0]) else {
            return false;
        };
        let Some(expert) = parse_decimal_u32(fields[1]) else {
            return false;
        };
        let Ok(count) = fields[2].parse::<i64>() else {
            return false;
        };
        if layer >= layers || expert >= experts || count <= 0 || !seen.insert((layer, expert)) {
            return false;
        }
    }
    !seen.is_empty()
}

fn parse_decimal_u32(text: &str) -> Option<u32> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse::<u32>().ok()
}

fn same_split(name: &str, stem: &str, tail: &str) -> bool {
    let Some(suffix) = name.strip_prefix(&format!("{stem}-")) else {
        return false;
    };
    let Some((number, rest)) = suffix.split_once("-of-") else {
        return false;
    };
    rest == tail && number.len() == 5 && number.parse::<i64>().is_ok_and(|id| id > 1)
}

fn exists_not_missing(path: &str) -> bool {
    !matches!(fs::metadata(path), Err(err) if err.kind() == ErrorKind::NotFound)
}

pub fn sidecar_path(model: &str, names: &[&str]) -> String {
    let stem_path = crate::config::model_stem(model);
    for name in names {
        let target = format!("{stem_path}.{name}");
        if exists_not_missing(&target) {
            return target;
        }
    }
    let directory = match Path::new(model).parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        Some(_) => PathBuf::from("."),
        None => PathBuf::from("/"),
    };
    let directory_text = path_string(directory);
    let entries = match fs::read_dir(&directory_text) {
        Ok(entries) => entries,
        Err(_) => return String::new(),
    };
    let base = Path::new(model)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(model);
    let (stem, split_tail, split) = match base.split_once("-00001-of-") {
        Some((stem, tail)) => (stem, tail, true),
        None => (base, "", false),
    };
    for entry_result in entries {
        let entry = match entry_result {
            Ok(entry) => entry,
            Err(_) => return String::new(),
        };
        let file_type = match entry.file_type() {
            Ok(file_type) => file_type,
            Err(_) => return String::new(),
        };
        let name = entry.file_name().to_string_lossy().into_owned();
        if file_type.is_dir()
            || !name.ends_with(".gguf")
            || name == base
            || name.to_lowercase().starts_with("mmproj")
            || (split && same_split(&name, stem, split_tail))
        {
            continue;
        }
        return String::new();
    }
    for name in names {
        let target = path_string(resolve(Path::new(&directory_text), name));
        if exists_not_missing(&target) {
            return target;
        }
    }
    String::new()
}

pub fn seed_optimization(
    model: &str,
    target: &str,
    limit: i64,
    valid: impl Fn(&[u8]) -> bool,
    names: &[&str],
) -> bool {
    match read_sidecar(Path::new(target), limit) {
        Ok(data) => return valid(&data),
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => {
            log_message(format!("cannot read optimization file {target}: {err}"));
            return false;
        }
    }
    let source = sidecar_path(model, names);
    if source.is_empty() {
        return false;
    }
    let data = match read_sidecar(Path::new(&source), limit) {
        Ok(data) => data,
        Err(err) if err.kind() == ErrorKind::NotFound => return false,
        Err(err) => {
            log_message(format!("cannot import optimization file {source}: {err}"));
            return false;
        }
    };
    if !valid(&data) {
        log_message(format!(
            "cannot import optimization file {source}: incompatible or invalid data"
        ));
        return false;
    }
    if let Err(err) = write_optimization_file(Path::new(target), &data) {
        log_message(format!("cannot import optimization file {source}: {err}"));
        return false;
    }
    true
}

pub fn prepare_optimization(
    config: &Config,
    metadata: &TokenizerMetadata,
    tokenizer: Option<&Tokenizer>,
) -> (EngineConfig, Option<Arc<ProfileLease>>) {
    let mut cfg = config.engine.clone();
    let model_arg = last_engine_value(&cfg.args, "--model");
    let mut profile = !has_engine_option(&cfg.args, &["--expert-profile"]);
    let mut draft = draft_discovery_allowed(&cfg.args);
    if model_arg.is_empty() || (!profile && !draft && !config.adaptive_vocab) {
        return (cfg, None);
    }
    let dir = match optimization_data_dir(&config.data_dir) {
        Ok(dir) => dir,
        Err(err) => {
            log_message(format!("optimization state unavailable: {err}"));
            return (cfg, None);
        }
    };
    if dir == "-" {
        return (cfg, None);
    }
    let dir = match crate::config::go_abs(&dir) {
        Ok(dir) => dir,
        Err(err) => {
            log_message(format!("optimization state unavailable: {err}"));
            return (cfg, None);
        }
    };
    let model = path_string(resolve(Path::new(&cfg.dir), &model_arg));
    let m = if model != config.tokenizer {
        match crate::gguf::read_tokenizer_metadata(&model) {
            Ok(loaded) => loaded,
            Err(err) => {
                log_message(format!(
                    "optimization metadata unavailable for {model}: {err}"
                ));
                return (cfg, None);
            }
        }
    } else {
        metadata.clone()
    };
    if m.architecture != "qwen4exp" {
        return (cfg, None);
    }
    profile = profile && m.blocks > m.nextn && m.experts > 0;
    draft = draft && m.nextn > 0 && !m.tokens.is_empty();
    if !profile && !draft && !config.adaptive_vocab {
        return (cfg, None);
    }
    let files = match model_files(&cfg, &model, m.shards) {
        Ok(files) => files,
        Err(err) => {
            log_message(format!("optimization state unavailable: {err}"));
            return (cfg, None);
        }
    };
    let id = match model_fingerprint(&files) {
        Ok(id) => id,
        Err(err) => {
            log_message(format!("optimization state unavailable: {err}"));
            return (cfg, None);
        }
    };
    let state = path_string(resolve(Path::new(&dir), &format!("v1/models/{id}")));
    if let Err(err) = ensure_private_dir(Path::new(&state)) {
        log_message(format!("optimization state unavailable: {err}"));
        return (cfg, None);
    }
    let lock_path = resolve(Path::new(&state), "profile.lock");
    let lease = match crate::profile_lock::lock_profile(&lock_path) {
        Ok(lease) => Arc::new(lease),
        Err(err) => {
            log_message(format!("optimization state unavailable at {state}: {err}"));
            return (cfg, None);
        }
    };
    let mut tokenizer_id = String::new();
    if draft || config.adaptive_vocab {
        tokenizer_id = crate::draft_vocab::tokenizer_fingerprint(&m);
    }
    if config.adaptive_vocab && !m.tokens.is_empty() && m.tokens.len() == m.types.len() {
        let path = path_string(resolve(
            Path::new(&state),
            &format!("token-frequency-v1-{tokenizer_id}.bin"),
        ));
        cfg.frequency = TokenFrequency::open(Path::new(&path), m.types.clone());
    }
    if profile {
        let target = path_string(resolve(Path::new(&state), PROFILE_NAME));
        let layers = m.blocks - m.nextn;
        let experts = m.experts;
        seed_optimization(
            &model,
            &target,
            4 << 20,
            |data| valid_profile(data, layers, experts),
            &[PROFILE_NAME],
        );
        cfg.args.push("--expert-profile".to_string());
        cfg.args.push(target.clone());
        log_message(format!("collecting expert profile at {target}"));
    }
    if draft {
        let target = path_string(resolve(Path::new(&state), DRAFT_NAME));
        let vocab = m.tokens.len();
        let limit = (vocab as i64).saturating_mul(4);
        let mut has_seed = seed_optimization(
            &model,
            &target,
            limit,
            |data| valid_draft(data, vocab),
            &["draft_vocab.bin", DRAFT_NAME],
        );
        if let Some(frequency) = cfg.frequency.as_ref() {
            if frequency.total() >= 1000 {
                let mut base = Vec::new();
                if has_seed {
                    base = read_sidecar(Path::new(&target), limit).unwrap_or_default();
                } else if tokenizer_id == crate::draft_vocab::ENGLISH_SEED_TOKENIZER {
                    base = crate::draft_vocab::ENGLISH_DRAFT_SEED.to_vec();
                }
                let adaptive = frequency.build_adaptive_draft(&base);
                if valid_draft(&adaptive, vocab) {
                    match write_optimization_file(Path::new(&target), &adaptive) {
                        Ok(()) => has_seed = true,
                        Err(err) => {
                            log_message(format!("write adaptive draft vocabulary: {err}"));
                        }
                    }
                }
            }
        }
        if has_seed {
            cfg.args.push("--draft-vocab-file".to_string());
            cfg.args.push(target.clone());
            log_message(format!("using draft vocabulary at {target}"));
        } else {
            match crate::draft_vocab::cached_draft_vocabulary(&dir, &tokenizer_id, &m, tokenizer) {
                Ok(cached) if !cached.is_empty() => {
                    cfg.args.push("--draft-vocab-file".to_string());
                    cfg.args.push(cached.clone());
                    log_message(format!("using generated base draft vocabulary at {cached}"));
                }
                Ok(_) => {}
                Err(err) => {
                    log_message(format!("generate base draft vocabulary: {err}"));
                }
            }
        }
    }
    if !profile && cfg.frequency.is_none() {
        drop(lease);
        return (cfg, None);
    }
    cfg.profile_lease = Some(Arc::clone(&lease));
    (cfg, Some(lease))
}
