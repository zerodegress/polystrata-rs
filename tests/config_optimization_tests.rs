use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use polystrata_rs::config::{
    load_config, model_config, model_file, read_config, request_limit, resolve, switch_value,
    Config, EngineConfig,
};
use polystrata_rs::draft_vocab::{cjk_draft_rune, tokenizer_fingerprint, ENGLISH_SEED_TOKENIZER};
use polystrata_rs::gguf::{ArenaStrings, TokenizerMetadata};
use polystrata_rs::optimization::{
    draft_discovery_allowed, has_engine_option, last_engine_value, model_files, model_fingerprint,
    optimization_data_dir, prepare_optimization, read_sidecar, seed_optimization, sidecar_path,
    valid_draft, valid_profile, write_optimization_file,
};
use polystrata_rs::proto::ModelOptions;
use polystrata_rs::token_frequency::TokenFrequency;
use polystrata_rs::types::ChatRequest;
use sha2::{Digest, Sha256};
use tempfile::tempdir;

static ENV_LOCK: Mutex<()> = Mutex::new(());
const ENV_NAMES: [&str; 10] = [
    "POLYSTRATA_DATA_DIR",
    "LOCALAI_DATA_PATH",
    "XDG_STATE_HOME",
    "HOME",
    "STRATA_QWEN4_DRAFT_HEAD_Q4",
    "STRATA_QWEN4_DRAFT_HEAD2",
    "STRATA_QWEN4_DRAFT_VOCAB_FILE",
    "STRATA_POLY_DF2_VOCAB",
    "STRATA_POLY_DMTP_DIR",
    "STRATA_POLY_DRAFT_SCREEN",
];

struct EnvGuard {
    saved: Vec<(&'static str, Option<OsString>)>,
}

impl EnvGuard {
    fn capture(names: &[&'static str]) -> Self {
        Self {
            saved: names
                .iter()
                .map(|name| (*name, std::env::var_os(name)))
                .collect(),
        }
    }

    fn clear(&self, name: &str) {
        std::env::remove_var(name);
    }

    fn set(&self, name: &str, value: &str) {
        std::env::set_var(name, value);
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (name, value) in &self.saved {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
    }
}

fn write_and_load(directory: &Path, json: &str) -> Result<Config, String> {
    let path = directory.join("config.json");
    fs::write(&path, json).expect("write config fixture");
    load_config(path.to_str().expect("utf8 config path"))
}

fn top_config(extra: &str) -> String {
    format!(
        r#"{{"model_id":"m","engine":{{"executable":"engine","args":["--model","model.gguf"]}},{extra}}}"#
    )
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn default_model_options() -> ModelOptions {
    ModelOptions::default()
}

#[test]
fn default_penalties_match_upstream() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("config.json");
    let load = |defaults: &str| {
        let data = format!(
            r#"{{"model_id":"m","engine":{{"executable":"engine","args":["--model","model.gguf"]}},"default_penalties":{defaults}}}"#
        );
        fs::write(&path, data).unwrap();
        load_config(path.to_str().unwrap())
    };
    for bad in [
        r#"{"repeat_penalty":0}"#,
        r#"{"repeat_penalty":-1}"#,
        r#"{"frequency_penalty":3}"#,
        r#"{"penalty_last_n":-1}"#,
        r#"{"typo":0}"#,
    ] {
        assert!(load(bad).is_err(), "accepted invalid default_penalties");
    }
    let error = load(r#"{"repeat_penalty":0}"#).unwrap_err();
    assert!(error.starts_with("default_penalties: repeat_penalty must be positive"));
    let error = load(r#"{"frequency_penalty":3}"#).unwrap_err();
    assert!(error.starts_with("default_penalties:"));
    let config =
        load(r#"{"repeat_penalty":1.1,"frequency_penalty":0.5,"penalty_last_n":8}"#).unwrap();
    let penalties = config.default_penalties.as_ref().unwrap();
    let mut first = ChatRequest::default();
    penalties.apply(&mut first);
    assert!(first
        .command(&[1], 8)
        .contains("penalty_repeat=1.1 penalty_freq=0.5 penalty_last_n=8 1\n"));
    let mut second = ChatRequest {
        repeat_penalty: Some(1.0),
        frequency_penalty: Some(0.0),
        last_n: Some(0),
        ..Default::default()
    };
    penalties.apply(&mut second);
    assert!(second
        .command(&[1], 8)
        .contains("penalty_repeat=1 penalty_freq=0 penalty_last_n=0 1\n"));
    let mut third = ChatRequest {
        frequency_penalty: Some(0.0),
        ..Default::default()
    };
    penalties.apply(&mut third);
    assert!(third
        .command(&[1], 8)
        .contains("penalty_repeat=1.1 penalty_freq=0 penalty_last_n=8 1\n"));
}

#[test]
fn default_sampling_matches_upstream() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("config.json");
    let load = |defaults: &str| {
        let data = format!(
            r#"{{"model_id":"m","engine":{{"executable":"engine","args":["--model","model.gguf"]}},"default_sampling":{defaults}}}"#
        );
        fs::write(&path, data).unwrap();
        load_config(path.to_str().unwrap())
    };
    for bad in [
        r#"{"temperature":3}"#,
        r#"{"top_p":2}"#,
        r#"{"top_k":-1}"#,
        r#"{"min_p":-0.1}"#,
        r#"{"repeat_penalty":0}"#,
        r#"{"presence_penalty":3}"#,
        r#"{"thinking":{"temperature":3}}"#,
        r#"{"thinking":{"thinking":{"temperature":1}}}"#,
        r#"{"typo":1}"#,
    ] {
        assert!(load(bad).is_err(), "accepted invalid default_sampling");
    }
    let error = load(r#"{"temperature":3}"#).unwrap_err();
    assert!(error.starts_with("default_sampling:"));
    let error = load(r#"{"thinking":{"thinking":{"temperature":1}}}"#).unwrap_err();
    assert!(error.starts_with("default_sampling: thinking:"));
    let config = load(
        r#"{
            "top_k": 20,
            "min_p": 0,
            "thinking": {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0},
            "non_thinking": {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}
        }"#,
    )
    .unwrap();
    let sampling = config.default_sampling.as_ref().unwrap();
    let mut thinking = ChatRequest {
        effort: "high".to_string(),
        ..Default::default()
    };
    sampling.apply(&mut thinking);
    let command = thinking.command(&[1], 8);
    for want in [
        "min_p=0",
        "temperature=1",
        "top_p=0.95",
        "penalty_present=0",
        "top_k=20",
    ] {
        assert!(command.contains(want), "missing {want}");
    }
    let mut non_thinking = ChatRequest {
        effort: "off".to_string(),
        ..Default::default()
    };
    sampling.apply(&mut non_thinking);
    let command = non_thinking.command(&[1], 8);
    for want in [
        "min_p=0",
        "temperature=0.7",
        "top_p=0.8",
        "penalty_present=1.5",
        "top_k=20",
        "penalty_last_n=64",
    ] {
        assert!(command.contains(want), "missing {want}");
    }
    let mut override_temperature = ChatRequest {
        effort: "xhigh".to_string(),
        temperature: Some(0.2),
        ..Default::default()
    };
    sampling.apply(&mut override_temperature);
    let command = override_temperature.command(&[1], 8);
    for want in ["temperature=0.2", "top_p=0.95", "top_k=20"] {
        assert!(command.contains(want), "missing {want}");
    }
}

#[test]
fn config_paths_defaults_and_localai() {
    let directory = tempdir().unwrap();
    let root = directory.path();
    let json = r#"{
        "model_id":"m",
        "engine":{"executable":"engine","cwd":"work","args":["--model","model.gguf","--model","sub/last.gguf"]},
        "vision":{"executable":"bin/vision","mmproj":"mmproj.gguf","limit_images":3,"args":["--x"]},
        "data_dir":"state",
        "tokenizer_gguf":"tok.gguf",
        "startup_timeout_seconds":3600,
        "progress_timeout_seconds":42,
        "max_tokens":1000,
        "max_request_bytes":4096,
        "default_penalties":{"repeat_penalty":1.1},
        "default_sampling":{"temperature":0.7}
    }"#;
    let config = write_and_load(root, json).unwrap();
    assert_eq!(config.model, "m");
    assert_eq!(config.listen, "127.0.0.1:8080");
    assert_eq!(config.start_time, 3600);
    assert_eq!(config.progress_timeout, 42);
    assert_eq!(config.default_tokens, 1000);
    assert_eq!(config.body_limit, 4096);
    assert_eq!(config.data_dir, path_text(&root.join("state")));
    assert_eq!(config.engine.dir, path_text(&root.join("work")));
    assert_eq!(config.engine.executable, "engine");
    assert_eq!(
        config.vision.mmproj,
        path_text(&root.join("work/mmproj.gguf"))
    );
    assert_eq!(
        config.vision.executable,
        path_text(&root.join("work/bin/vision"))
    );
    assert_eq!(config.vision.limit, 3);
    assert_eq!(config.tokenizer, path_text(&root.join("tok.gguf")));
    assert_eq!(request_limit(0), 8 << 20);
    assert_eq!(request_limit(1234), 1234);

    let inferred = write_and_load(
        root,
        r#"{"model_id":"m","engine":{"executable":"/bin/engine","args":["--model","first.gguf","--model","second/last.gguf"]},"data_dir":"-","listen":"[::1]:9090"}"#,
    )
    .unwrap();
    assert_eq!(inferred.data_dir, "-");
    assert_eq!(inferred.listen, "[::1]:9090");
    assert_eq!(inferred.start_time, 1800);
    assert_eq!(inferred.engine.dir, path_text(root));
    assert_eq!(inferred.engine.executable, "/bin/engine");
    assert_eq!(
        inferred.tokenizer,
        path_text(&root.join("second/last.gguf"))
    );

    let local_path = root.join("config.json");
    fs::write(
        &local_path,
        r#"{"engine":{"executable":"engine","args":[]}}"#,
    )
    .unwrap();
    let local = read_config(local_path.to_str().unwrap(), true).unwrap();
    assert_eq!(local.model, "");
    assert_eq!(local.tokenizer, "");
    assert!(load_config(local_path.to_str().unwrap()).is_err());
}

#[test]
fn config_validation_errors_and_limits() {
    let directory = tempdir().unwrap();
    let root = directory.path();
    let error = write_and_load(
        root,
        r#"{"engine":{"executable":"engine","args":["--model","m.gguf"]}}"#,
    )
    .unwrap_err();
    assert_eq!(error, "model_id and engine.executable are required");
    let error = write_and_load(
        root,
        r#"{"model_id":"m","engine":{"args":["--model","m.gguf"]}}"#,
    )
    .unwrap_err();
    assert_eq!(error, "model_id and engine.executable are required");
    let error =
        write_and_load(root, r#"{"model_id":"m","engine":{"executable":"engine"}}"#).unwrap_err();
    assert_eq!(
        error,
        "provide tokenizer_gguf or engine.args with --model PATH"
    );

    for listen in ["0.0.0.0:8080", "localhost:8080", "127.0.0.1", "::1:8080"] {
        let json = top_config(&format!(r#""listen":"{listen}""#));
        let error = write_and_load(root, &json).unwrap_err();
        assert_eq!(
            error,
            "listen must use a loopback IP, such as 127.0.0.1:8080"
        );
    }
    for listen in ["127.0.0.1:8080", "127.0.0.2:80", "[::1]:8080"] {
        let json = top_config(&format!(r#""listen":"{listen}""#));
        assert!(write_and_load(root, &json).is_ok());
    }

    for (extra, message) in [
        (
            r#""max_tokens":-1"#,
            "invalid max_tokens or max_request_bytes",
        ),
        (
            r#""max_request_bytes":-1"#,
            "invalid max_tokens or max_request_bytes",
        ),
        (
            r#""progress_timeout_seconds":-1"#,
            "progress_timeout_seconds must be between 0 and 86400",
        ),
        (
            r#""progress_timeout_seconds":86401"#,
            "progress_timeout_seconds must be between 0 and 86400",
        ),
        (
            r#""startup_timeout_seconds":-1"#,
            "startup_timeout_seconds must be between 1 and 86400",
        ),
        (
            r#""startup_timeout_seconds":86401"#,
            "startup_timeout_seconds must be between 1 and 86400",
        ),
    ] {
        let json = top_config(extra);
        assert_eq!(write_and_load(root, &json).unwrap_err(), message);
    }
    let valid = write_and_load(
        root,
        &top_config(r#""progress_timeout_seconds":86400,"startup_timeout_seconds":1,"max_tokens":0,"max_request_bytes":0"#),
    )
    .unwrap();
    assert_eq!(valid.progress_timeout, 86400);
    assert_eq!(valid.start_time, 1);
    assert_eq!(valid.default_tokens, 0);
    assert_eq!(valid.body_limit, 0);

    for (extra, field) in [
        (r#""typo":1"#, "typo"),
        (r#""default_penalties":{"typo":0}"#, "typo"),
        (r#""vision":{"limit_images":1,"typo":2}"#, "typo"),
        (r#""default_sampling":{"thinking":{"typo":1}}"#, "typo"),
    ] {
        let json = top_config(extra);
        let error = write_and_load(root, &json).unwrap_err();
        assert_eq!(error, format!("json: unknown field \"{field}\""));
    }
    let error = write_and_load(
        root,
        r#"{"model_id":"m","engine":{"executable":"engine","args":["--model","m.gguf"],"typo":1}}"#,
    )
    .unwrap_err();
    assert_eq!(error, r#"json: unknown field "typo""#);

    let valid_json = top_config(r#""max_tokens":0"#);
    let error = write_and_load(root, &format!("{valid_json} {{}}")).unwrap_err();
    assert_eq!(error, "expected one configuration object");
    assert!(write_and_load(root, &format!("{valid_json}   \n")).is_ok());
    assert!(write_and_load(root, "").is_err());

    let mut padded = valid_json.clone();
    padded.push_str(&" ".repeat((1 << 20) - valid_json.len() + 10));
    assert!(write_and_load(root, &padded).is_ok());
    let huge = top_config(&format!(r#""pad":"{}""#, "a".repeat((1 << 20) + 100)));
    assert!(write_and_load(root, &huge).is_err());
}

#[test]
fn switch_value_and_model_file_rules() {
    for value in ["", "on", "true", "TRUE", "yes", "Yes", "1"] {
        assert_eq!(switch_value(value), Ok(true));
    }
    for value in ["off", "false", "FALSE", "no", "No", "0"] {
        assert_eq!(switch_value(value), Ok(false));
    }
    assert!(switch_value("maybe").is_err());

    let directory = tempdir().unwrap();
    let root = directory.path();
    let model = root.join("model.gguf");
    fs::write(&model, b"x").unwrap();
    assert_eq!(
        model_file(model.to_str().unwrap(), "", &[]),
        Ok(path_text(&model))
    );
    let upper = root.join("upper.GGUF");
    fs::write(&upper, b"x").unwrap();
    assert_eq!(
        model_file(upper.to_str().unwrap(), "", &[]),
        Ok(path_text(&upper))
    );
    let other = root.join("model.bin");
    fs::write(&other, b"x").unwrap();
    assert_eq!(
        model_file(other.to_str().unwrap(), "", &[]).unwrap_err(),
        "expected a GGUF file"
    );
    let first = root.join("model-00001-of-00003.gguf");
    let second = root.join("model-00002-of-00003.gguf");
    fs::write(&first, b"x").unwrap();
    fs::write(&second, b"x").unwrap();
    assert_eq!(
        model_file(first.to_str().unwrap(), "", &[]),
        Ok(path_text(&first))
    );
    assert_eq!(
        model_file(second.to_str().unwrap(), "", &[]).unwrap_err(),
        "select the first GGUF shard"
    );
    let shard_dir = root.join("shards");
    fs::create_dir(&shard_dir).unwrap();
    fs::write(shard_dir.join("net.gguf"), b"x").unwrap();
    fs::write(shard_dir.join("mmproj.gguf"), b"x").unwrap();
    fs::write(shard_dir.join("net-00002-of-00002.gguf"), b"x").unwrap();
    assert_eq!(
        model_file(shard_dir.to_str().unwrap(), "", &[]),
        Ok(path_text(&shard_dir.join("net.gguf")))
    );
    let exclude = vec![path_text(&shard_dir.join("net.gguf"))];
    let error = model_file(shard_dir.to_str().unwrap(), "", &exclude).unwrap_err();
    assert_eq!(
        error,
        "found 0 candidate GGUF models in directory; specify ModelFile"
    );
    fs::write(shard_dir.join("other.gguf"), b"x").unwrap();
    let error = model_file(shard_dir.to_str().unwrap(), "", &[]).unwrap_err();
    assert_eq!(
        error,
        "found 2 candidate GGUF models in directory; specify ModelFile"
    );
    let excluded = vec![path_text(&shard_dir.join("other.gguf"))];
    assert_eq!(
        model_file(shard_dir.to_str().unwrap(), "", &excluded),
        Ok(path_text(&shard_dir.join("net.gguf")))
    );
    let quant_dir = root.join("store");
    fs::create_dir(&quant_dir).unwrap();
    fs::write(quant_dir.join("model-Q4_K_M.gguf"), b"x").unwrap();
    fs::write(quant_dir.join("model-Q8_0.gguf"), b"x").unwrap();
    assert_eq!(
        model_file(quant_dir.to_str().unwrap(), "q4_k_m", &[]),
        Ok(path_text(&quant_dir.join("model-Q4_K_M.gguf")))
    );
    let nested = root.join("nested");
    fs::create_dir(&nested).unwrap();
    let sub = nested.join("Q4");
    fs::create_dir(&sub).unwrap();
    fs::write(sub.join("only.gguf"), b"x").unwrap();
    assert_eq!(
        model_file(nested.to_str().unwrap(), "Q4", &[]),
        Ok(path_text(&sub.join("only.gguf")))
    );
    assert_eq!(
        resolve(Path::new("/base"), "b/../c"),
        PathBuf::from("/base/c")
    );
    assert_eq!(
        resolve(Path::new("/base"), "/abs/x"),
        PathBuf::from("/abs/x")
    );
    assert_eq!(resolve(Path::new(""), "x"), PathBuf::from("x"));
}

#[test]
fn load_option_overrides_match_upstream() {
    let directory = tempdir().unwrap();
    let root = directory.path();
    for name in [
        "net-00001-of-00002.gguf",
        "net-00002-of-00002.gguf",
        "mmproj.gguf",
    ] {
        fs::write(root.join(name), b"").unwrap();
    }
    let original: Vec<String> = [
        "--threads",
        "2",
        "--kv-sparse",
        "--vram-pool",
        "--threads",
        "1",
        "--stage-ring",
        "0",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    let base = Config {
        engine: EngineConfig {
            args: original.clone(),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut options = default_model_options();
    options.model = "chat".to_string();
    options.model_file = ".".to_string();
    options.model_path = path_text(root);
    options.threads = 4;
    options.context_size = 100;
    options.options = vec![
        "threads=8".to_string(),
        "basinkv:false".to_string(),
        "vram_pool:off".to_string(),
        "ple_direct:true".to_string(),
        "ple_gguf:table with space".to_string(),
        "engine_arg:--extra=value with space".to_string(),
        "stage_ring:on".to_string(),
    ];
    let config = model_config(&base, &options).unwrap();
    let path = root.join("net-00001-of-00002.gguf");
    let path = path_text(&path);
    let mut want: Vec<String> = [
        "--max-context",
        "100",
        "--threads",
        "8",
        "--ple-direct",
        "--ple-gguf",
        "table with space",
        "--extra",
        "value with space",
        "--stage-ring",
        "1",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    want.push("--model".to_string());
    want.push(path.clone());
    assert_eq!(config.engine.args, want);
    assert_eq!(base.engine.args, original);
    assert_eq!(config.tokenizer, path);
    assert_eq!(config.model, "chat");

    options.model_file = "net-00002-of-00002.gguf".to_string();
    assert!(model_config(&base, &options).is_err());
    options.model_file = path;
    options.options = vec!["stage_ring:maybe".to_string()];
    assert!(model_config(&base, &options).is_err());
}

#[test]
fn engine_tuning_values_match_upstream() {
    let directory = tempdir().unwrap();
    let model = directory.path().join("one.gguf");
    fs::write(&model, b"").unwrap();
    let keys = [
        "basinkv-index",
        "basinkv-kv-quant",
        "vram-reserve-mib",
        "ram-experts-mib",
        "window",
        "draft-vocab-file",
        "tail-skip",
        "defer-rank",
        "expert-profile",
        "prompt-batch",
        "stage-ahead",
        "stage-mib",
        "prompt-cache",
    ];
    let switches = ["basinkv", "draft-head-q4", "no-draft", "vram-pool"];
    let mut options = default_model_options();
    options.model_file = path_text(&model);
    for key in keys {
        options
            .options
            .push(format!("{}:new", key.replace('-', "_")));
    }
    for key in switches {
        options.options.push(format!("{key}:yes"));
    }
    let config = model_config(&Config::default(), &options).unwrap();
    for key in keys {
        assert_eq!(
            last_engine_value(&config.engine.args, &format!("--{key}")),
            "new",
            "missing tuning flag"
        );
    }
    for key in switches {
        let flag = format!("--{key}");
        assert!(
            has_engine_option(&config.engine.args, &[flag.as_str()]),
            "missing switch flag"
        );
    }
}

#[test]
fn model_config_additional_options_and_errors() {
    let directory = tempdir().unwrap();
    let root = directory.path();
    let model = root.join("a.gguf");
    fs::write(&model, b"x").unwrap();
    let old_model = path_text(&root.join("old.gguf"));
    let base = Config {
        engine: EngineConfig {
            executable: "engine".to_string(),
            dir: path_text(root),
            args: vec![
                "--model".to_string(),
                old_model.clone(),
                "--foo".to_string(),
                "keep".to_string(),
            ],
            ..Default::default()
        },
        ..Default::default()
    };
    let mut options = default_model_options();
    options.model_path = path_text(root);
    options.model_file = "a.gguf".to_string();
    options.mm_proj = "mm.gguf".to_string();
    options.limit_image_per_prompt = 7;
    options.options = vec![
        "data_dir:/ignored".to_string(),
        "family:QWEN".to_string(),
        "mmproj:opt-mm.gguf".to_string(),
        "vision:off".to_string(),
        "inkling-small-card:on".to_string(),
        "engine_arg:--extra=value with space".to_string(),
        "engine_arg:--shard shardA".to_string(),
        "engine_arg:--shard=shardB".to_string(),
        "engine_arg:--flag".to_string(),
        "context-size: 123".to_string(),
    ];
    let config = model_config(&base, &options).unwrap();
    let model_path = path_text(&model);
    let want: Vec<String> = [
        "--foo",
        "keep",
        "--attn-requant",
        "q5_k",
        "--loop-bf16",
        "--tail-skip",
        "4",
        "--extra",
        "value with space",
        "--flag",
        "--max-context",
        "123",
        "--shard",
        "shardA",
        "--shard",
        "shardB",
        "--model",
        &model_path,
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    assert_eq!(config.engine.args, want);
    assert_eq!(config.vision.mmproj, path_text(&root.join("opt-mm.gguf")));
    assert_eq!(config.vision.limit, 7);
    assert!(config.vision.disabled);
    assert_eq!(config.family, "qwen");
    assert_eq!(config.data_dir, "/ignored");
    assert_eq!(config.model, model_path);
    assert_eq!(config.tokenizer, model_path);

    let mut bad = default_model_options();
    assert_eq!(
        model_config(&Config::default(), &bad).unwrap_err(),
        "missing model"
    );
    bad.model_file = model_path.clone();
    for (option, message) in [
        (
            "engine_arg:foo",
            "engine_arg expects --flag or --flag=value",
        ),
        ("engine_arg:--shard", "--shard needs a path"),
        ("engine_arg:--shard=", "--shard needs a path"),
        ("context:", "missing value for max-context"),
        ("ple_gguf:", "missing value for ple-gguf"),
        ("vision:maybe", "invalid boolean \"maybe\""),
        ("stage_ring:maybe", "invalid boolean \"maybe\""),
    ] {
        bad.options = vec![option.to_string()];
        assert_eq!(model_config(&base, &bad).unwrap_err(), message);
    }

    let models_dir = root.join("models-q4");
    fs::create_dir(&models_dir).unwrap();
    fs::write(models_dir.join("selected.gguf"), b"x").unwrap();
    let mut directory_options = default_model_options();
    directory_options.model_path = path_text(root);
    directory_options.options = vec!["model_dir:models-q4".to_string(), "quant:q4".to_string()];
    let selected = model_config(&Config::default(), &directory_options).unwrap();
    let selected_path = path_text(&models_dir.join("selected.gguf"));
    assert_eq!(selected.tokenizer, selected_path);
    assert_eq!(selected.model, selected_path);
}

#[test]
fn optimization_data_dir_precedence() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
    let env = EnvGuard::capture(&ENV_NAMES);
    for name in ENV_NAMES {
        env.clear(name);
    }
    env.set("POLYSTRATA_DATA_DIR", "from-env");
    assert_eq!(optimization_data_dir("configured").unwrap(), "configured");
    assert_eq!(optimization_data_dir("").unwrap(), "from-env");
    env.clear("POLYSTRATA_DATA_DIR");
    env.set("LOCALAI_DATA_PATH", "/data");
    assert_eq!(optimization_data_dir("").unwrap(), "/data/polystrata-data");
    env.set("LOCALAI_DATA_PATH", "-");
    assert_eq!(optimization_data_dir("").unwrap(), "-");
    env.clear("LOCALAI_DATA_PATH");
    env.set("XDG_STATE_HOME", "/state");
    assert_eq!(optimization_data_dir("").unwrap(), "/state/polystrata-go");
    env.set("XDG_STATE_HOME", "relative");
    env.set("HOME", "/home/user");
    assert_eq!(
        optimization_data_dir("").unwrap(),
        "/home/user/.local/state/polystrata-go"
    );
    env.clear("XDG_STATE_HOME");
    assert_eq!(
        optimization_data_dir("").unwrap(),
        "/home/user/.local/state/polystrata-go"
    );
    env.clear("HOME");
    assert_eq!(
        optimization_data_dir("").unwrap_err(),
        "$HOME is not defined"
    );
}

#[test]
fn draft_discovery_rules() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
    let env = EnvGuard::capture(&ENV_NAMES);
    for name in ENV_NAMES {
        env.clear(name);
    }
    let enabled: Vec<String> = ["--model", "m.gguf", "--draft-head-q4"]
        .into_iter()
        .map(str::to_string)
        .collect();
    assert!(draft_discovery_allowed(&enabled));
    let mut window_one = enabled.clone();
    window_one.extend(["--window", "1"].into_iter().map(str::to_string));
    assert!(!draft_discovery_allowed(&window_one));
    let mut window_two = enabled.clone();
    window_two.extend(["--window", "2"].into_iter().map(str::to_string));
    assert!(draft_discovery_allowed(&window_two));
    let env_only: Vec<String> = ["--model", "m.gguf"]
        .into_iter()
        .map(str::to_string)
        .collect();
    assert!(!draft_discovery_allowed(&env_only));
    env.set("STRATA_QWEN4_DRAFT_HEAD_Q4", "1");
    assert!(draft_discovery_allowed(&env_only));
    for flag in [
        "--no-draft",
        "--draft-model",
        "--dflash2",
        "--batch-mtp",
        "--draft-vocab",
        "--draft-vocab-file",
    ] {
        let mut args = enabled.clone();
        args.push(flag.to_string());
        assert!(!draft_discovery_allowed(&args));
    }
    env.set("STRATA_QWEN4_DRAFT_VOCAB_FILE", "path");
    assert!(!draft_discovery_allowed(&enabled));
    env.clear("STRATA_QWEN4_DRAFT_VOCAB_FILE");
    env.set("STRATA_POLY_DF2_VOCAB", "path");
    assert!(!draft_discovery_allowed(&enabled));
    env.clear("STRATA_POLY_DF2_VOCAB");
    env.set("STRATA_QWEN4_DRAFT_HEAD2", "1");
    assert!(!draft_discovery_allowed(&enabled));
    env.set("STRATA_QWEN4_DRAFT_HEAD2", "10");
    assert!(!draft_discovery_allowed(&enabled));
    env.set("STRATA_QWEN4_DRAFT_HEAD2", "0");
    assert!(draft_discovery_allowed(&enabled));
    for extra in [
        vec!["--dmtp"],
        vec!["--dmtp", "draft"],
        vec!["--draft-screen"],
    ] {
        let mut args = enabled.clone();
        args.extend(extra.into_iter().map(str::to_string));
        assert!(!draft_discovery_allowed(&args));
    }
    env.set("STRATA_POLY_DMTP_DIR", "dmtp");
    assert!(!draft_discovery_allowed(&enabled));
    env.set("STRATA_POLY_DMTP_DIR", "");
    assert!(draft_discovery_allowed(&enabled));
    env.clear("STRATA_POLY_DMTP_DIR");
    assert!(draft_discovery_allowed(&enabled));
    for value in ["1", "on", "TRUE", "yes"] {
        env.set("STRATA_POLY_DRAFT_SCREEN", value);
        assert!(!draft_discovery_allowed(&enabled), "{value}");
        env.clear("STRATA_POLY_DRAFT_SCREEN");
    }
    for value in ["0", "off", "false", "no", ""] {
        env.set("STRATA_POLY_DRAFT_SCREEN", value);
        assert!(draft_discovery_allowed(&enabled), "{value}");
        env.clear("STRATA_POLY_DRAFT_SCREEN");
    }
    assert!(draft_discovery_allowed(&enabled));
}

#[test]
fn engine_values_and_helpers() {
    let args: Vec<String> = [
        "--shard", "a", "--model", "m", "--shard", "b", "--window", "1",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    assert_eq!(last_engine_value(&args, "--shard"), "b");
    assert_eq!(last_engine_value(&args, "--model"), "m");
    assert_eq!(last_engine_value(&args, "--window"), "1");
    assert_eq!(last_engine_value(&args, "--missing"), "");
    assert!(has_engine_option(&args, &["--window"]));
    assert!(has_engine_option(&args, &["--nope", "--model"]));
    assert!(!has_engine_option(&args, &["--nope"]));
    let consecutive: Vec<String> = ["--window", "1", "--window", "2"]
        .into_iter()
        .map(str::to_string)
        .collect();
    assert_eq!(last_engine_value(&consecutive, "--window"), "2");
}

#[test]
fn model_files_rules() {
    let explicit = EngineConfig {
        dir: "/eng".to_string(),
        args: [
            "--shard",
            "s1",
            "--ple-gguf",
            "ple.gguf",
            "--loop-adapter",
            "/abs/loop.gguf",
            "--shard",
            "/abs/s2",
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
        ..Default::default()
    };
    assert_eq!(
        model_files(&explicit, "/models/m.gguf", 2).unwrap(),
        vec![
            "/models/m.gguf",
            "/eng/s1",
            "/abs/s2",
            "",
            "/eng/ple.gguf",
            "/abs/loop.gguf",
        ]
    );
    let directory = tempdir().unwrap();
    let root = directory.path();
    let model = root.join("net-00001-of-00003.gguf");
    let second = root.join("net-00002-of-00003.gguf");
    let third = root.join("net-00003-of-00003.gguf");
    fs::write(&model, b"1").unwrap();
    fs::write(&second, b"2").unwrap();
    let cfg = EngineConfig {
        dir: path_text(root),
        args: vec![
            "--ple-gguf".to_string(),
            root.join("ple.gguf").to_string_lossy().into_owned(),
        ],
        ..Default::default()
    };
    let missing_third = model_files(&cfg, model.to_str().unwrap(), 3).unwrap();
    assert_eq!(missing_third.len(), 5);
    assert_eq!(missing_third[1], path_text(&second));
    assert_eq!(missing_third[2], "");
    assert_eq!(missing_third[3], path_text(&root.join("ple.gguf")));
    assert_eq!(missing_third[4], "");
    fs::write(&third, b"3").unwrap();
    let with_third = model_files(&cfg, model.to_str().unwrap(), 3).unwrap();
    assert_eq!(with_third.len(), 6);
    assert_eq!(with_third[1], path_text(&second));
    assert_eq!(with_third[2], path_text(&third));
    assert_eq!(with_third[4], path_text(&root.join("ple.gguf")));
    let too_many = model_files(&cfg, model.to_str().unwrap(), 100000).unwrap_err();
    assert_eq!(too_many, "invalid GGUF split count");
    let renamed = EngineConfig {
        args: vec!["--ple-gguf".to_string(), "ple.gguf".to_string()],
        ..Default::default()
    };
    let renamed_files = model_files(&renamed, "trunk.gguf", 2).unwrap();
    assert_eq!(renamed_files, vec!["trunk.gguf", "", "ple.gguf", ""]);
    let no_ple = EngineConfig::default();
    assert_eq!(
        model_files(&no_ple, "trunk.gguf", 2).unwrap_err(),
        "cannot infer GGUF shards for trunk.gguf"
    );
}

#[test]
fn fingerprint_sampling_and_tokenizer_order() {
    let directory = tempdir().unwrap();
    let root = directory.path();
    let small = root.join("small.gguf");
    fs::write(&small, b"model").unwrap();
    let small_path = path_text(&small);
    let mut hasher = Sha256::new();
    hasher.update(5i64.to_le_bytes());
    for _ in 0..3 {
        hasher.update(b"model");
    }
    let expected_small = format!("{:x}", hasher.finalize());
    assert_eq!(
        model_fingerprint(std::slice::from_ref(&small_path)).unwrap(),
        expected_small
    );
    let mut with_placeholder = Sha256::new();
    with_placeholder.update(5i64.to_le_bytes());
    for _ in 0..3 {
        with_placeholder.update(b"model");
    }
    with_placeholder.update((-1i64).to_le_bytes());
    with_placeholder.update(5i64.to_le_bytes());
    for _ in 0..3 {
        with_placeholder.update(b"model");
    }
    let expected_placeholder = format!("{:x}", with_placeholder.finalize());
    assert_eq!(
        model_fingerprint(&[small_path.clone(), String::new(), small_path.clone()]).unwrap(),
        expected_placeholder
    );
    let large = root.join("large.gguf");
    let size = 200_000usize;
    let content: Vec<u8> = (0..size)
        .map(|index| ((index * 31 + 7) % 251) as u8)
        .collect();
    fs::write(&large, &content).unwrap();
    let sample = 64usize << 10;
    let end = size - sample;
    let mut expected_large = Sha256::new();
    expected_large.update((size as i64).to_le_bytes());
    for start in [0usize, end / 2, end] {
        let count = sample.min(size - start);
        expected_large.update(&content[start..start + count]);
    }
    assert_eq!(
        model_fingerprint(&[path_text(&large)]).unwrap(),
        format!("{:x}", expected_large.finalize())
    );
    let empty = root.join("empty.gguf");
    fs::write(&empty, b"").unwrap();
    let error = model_fingerprint(&[path_text(&empty)])
        .unwrap_err()
        .to_string();
    assert!(error.contains("expected a nonempty regular model file"));
    let error = model_fingerprint(&[path_text(root)])
        .unwrap_err()
        .to_string();
    assert!(error.contains("expected a nonempty regular model file"));

    let metadata = TokenizerMetadata {
        architecture: "qwen4exp".to_string(),
        model: "gpt2".to_string(),
        pre: "qwen4".to_string(),
        tokens: ArenaStrings::from_strings(&["a".to_string(), "bc".to_string()]),
        merges: ArenaStrings::from_strings(&["a b".to_string()]),
        types: vec![1, 2],
        eos: 2,
        ..Default::default()
    };
    let mut expected = Sha256::new();
    expected.update(3u32.to_le_bytes());
    for value in ["qwen4exp", "gpt2", "qwen4"] {
        expected.update((value.len() as u32).to_le_bytes());
        expected.update(value.as_bytes());
    }
    expected.update(2u32.to_le_bytes());
    for value in ["a", "bc"] {
        expected.update((value.len() as u32).to_le_bytes());
        expected.update(value.as_bytes());
    }
    expected.update(1u32.to_le_bytes());
    expected.update(3u32.to_le_bytes());
    expected.update(b"a b");
    expected.update(2u32.to_le_bytes());
    expected.update(1u32.to_le_bytes());
    expected.update(2u32.to_le_bytes());
    expected.update(2u32.to_le_bytes());
    assert_eq!(
        tokenizer_fingerprint(&metadata),
        format!("{:x}", expected.finalize())
    );
}

#[test]
fn valid_draft_and_profile_rules() {
    assert!(valid_draft(&[0, 0, 0, 0, 2, 0, 0, 0], 3));
    assert!(!valid_draft(&[], 3));
    assert!(!valid_draft(&[0, 0, 0], 1));
    assert!(!valid_draft(&[0, 0, 0, 0, 0, 0, 0, 0], 1));
    assert!(!valid_draft(&[3, 0, 0, 0], 3));
    assert!(!valid_draft(&[0, 0, 0, 0], 0));

    assert!(valid_profile(b"0 1 42\n", 2, 2));
    assert!(valid_profile(b"0 1 42\r\n\n1 0 1\n", 2, 2));
    assert!(!valid_profile(b"", 2, 2));
    assert!(!valid_profile(b" \n\t\n", 2, 2));
    assert!(!valid_profile(b"0 1 42 extra\n", 2, 2));
    assert!(!valid_profile(b"0 1\n", 2, 2));
    assert!(!valid_profile(b"2 0 1\n", 2, 2));
    assert!(!valid_profile(b"0 2 1\n", 2, 2));
    assert!(!valid_profile(b"0 1 0\n", 2, 2));
    assert!(!valid_profile(b"0 1 -1\n", 2, 2));
    assert!(!valid_profile(b"-1 0 1\n", 2, 2));
    assert!(!valid_profile(b"x 1 42\n", 2, 2));
    assert!(!valid_profile(b"0 1 999999999999999999999\n", 2, 2));
    assert!(!valid_profile(b"+0 1 1\n", 2, 2));
    assert!(!valid_profile(b"0 +1 1\n", 2, 2));
    assert!(!valid_profile(b"0 1 1\n0 1 2\n", 2, 2));
    assert!(!valid_profile(b"0 1 \xff\n", 2, 2));
    let mut huge_row = b"0 1 1\n".to_vec();
    huge_row.extend(std::iter::repeat_n(b' ', 70_000));
    assert!(!valid_profile(&huge_row, 2, 2));
    assert!(valid_profile(b"0 1 1\n0 0 2\n", 2, 2));
}

#[test]
fn qualified_sidecar_and_seed_rules() {
    let directory = tempdir().unwrap();
    let root = directory.path();
    let model = root.join("model.gguf");
    let model_text = path_text(&model);
    for name in [
        "model.gguf",
        "other.gguf",
        "draft_vocab.bin",
        "model.draft-vocab.bin",
        "model.draft_vocab.bin",
    ] {
        fs::write(root.join(name), [1u8, 0, 0, 0]).unwrap();
    }
    fs::write(root.join("model.draft_vocab.bin"), [0u8, 0, 0, 0]).unwrap();
    let target_dir = tempdir().unwrap();
    let target = target_dir.path().join("cached.bin");
    let target_text = path_text(&target);
    let imported = seed_optimization(
        &model_text,
        &target_text,
        4,
        |data| valid_draft(data, 1),
        &["draft_vocab.bin", "draft-vocab.bin"],
    );
    assert!(imported);
    assert_eq!(fs::read(&target).unwrap(), vec![0u8, 0, 0, 0]);
    let leftovers: Vec<_> = fs::read_dir(target_dir.path())
        .unwrap()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(".import-"))
        .collect();
    assert!(leftovers.is_empty());

    let shared_dir = tempdir().unwrap();
    let shared_model = shared_dir.path().join("model.gguf");
    fs::write(&shared_model, b"m").unwrap();
    fs::write(shared_dir.path().join("other.gguf"), b"o").unwrap();
    fs::write(shared_dir.path().join("draft_vocab.bin"), [0u8, 0, 0, 0]).unwrap();
    let shared_target = target_dir.path().join("shared.bin");
    assert!(!seed_optimization(
        &path_text(&shared_model),
        &path_text(&shared_target),
        4,
        |data| valid_draft(data, 1),
        &["draft_vocab.bin"],
    ));
    assert!(!shared_target.exists());

    let single_dir = tempdir().unwrap();
    let single_model = single_dir.path().join("model.gguf");
    fs::write(&single_model, b"m").unwrap();
    fs::write(single_dir.path().join("mmproj.gguf"), b"mm").unwrap();
    fs::write(single_dir.path().join("draft_vocab.bin"), [0u8, 0, 0, 0]).unwrap();
    assert_eq!(
        sidecar_path(&path_text(&single_model), &["draft_vocab.bin"]),
        path_text(&single_dir.path().join("draft_vocab.bin"))
    );
    let single_target = target_dir.path().join("single.bin");
    assert!(seed_optimization(
        &path_text(&single_model),
        &path_text(&single_target),
        4,
        |data| valid_draft(data, 1),
        &["draft_vocab.bin"],
    ));
    assert_eq!(fs::read(&single_target).unwrap(), vec![0u8, 0, 0, 0]);

    let split_dir = tempdir().unwrap();
    let first = split_dir.path().join("net-00001-of-00002.gguf");
    let second = split_dir.path().join("net-00002-of-00002.gguf");
    fs::write(&first, b"1").unwrap();
    fs::write(&second, b"2").unwrap();
    fs::write(split_dir.path().join("draft_vocab.bin"), [2u8, 0, 0, 0]).unwrap();
    assert_eq!(
        sidecar_path(&path_text(&first), &["draft_vocab.bin"]),
        path_text(&split_dir.path().join("draft_vocab.bin"))
    );

    let existing_target = target_dir.path().join("existing.bin");
    fs::write(&existing_target, [1u8, 0, 0, 0]).unwrap();
    let imported_again = seed_optimization(
        &model_text,
        &path_text(&existing_target),
        8,
        |data| valid_draft(data, 2),
        &["draft_vocab.bin", "draft-vocab.bin"],
    );
    assert!(imported_again);
    assert_eq!(fs::read(&existing_target).unwrap(), vec![1u8, 0, 0, 0]);
    let invalid_target = target_dir.path().join("invalid.bin");
    fs::write(&invalid_target, [5u8, 0, 0, 0]).unwrap();
    assert!(!seed_optimization(
        &model_text,
        &path_text(&invalid_target),
        8,
        |data| valid_draft(data, 2),
        &["draft_vocab.bin", "draft-vocab.bin"],
    ));
    assert_eq!(fs::read(&invalid_target).unwrap(), vec![5u8, 0, 0, 0]);
}

#[test]
fn sidecar_io_and_draft_cache_fast_paths() {
    let directory = tempdir().unwrap();
    let root = directory.path();
    let file = root.join("data.bin");
    write_optimization_file(&file, b"abcd").unwrap();
    assert_eq!(fs::read(&file).unwrap(), b"abcd");
    let names: Vec<String> = fs::read_dir(root)
        .unwrap()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    assert!(names.iter().all(|name| !name.starts_with(".import-")));
    assert_eq!(read_sidecar(&file, 4).unwrap(), b"abcd");
    assert!(read_sidecar(&file, 3).is_err());
    assert!(read_sidecar(root, 100).is_err());
    write_optimization_file(&file, b"xyz").unwrap();
    assert_eq!(fs::read(&file).unwrap(), b"xyz");

    let metadata = TokenizerMetadata {
        tokens: ArenaStrings::from_strings(&["a".to_string(), "b".to_string()]),
        ..Default::default()
    };
    assert_eq!(
        polystrata_rs::draft_vocab::cached_draft_vocabulary(
            path_text(root).as_str(),
            "not-the-seed",
            &metadata,
            None,
        )
        .unwrap(),
        ""
    );
    let cached_root = tempdir().unwrap();
    let base = cached_root
        .path()
        .join("v1")
        .join("tokenizers")
        .join(ENGLISH_SEED_TOKENIZER);
    fs::create_dir_all(&base).unwrap_or_else(|_| panic!("create cached draft directory"));
    let expected = base.join("draft-vocab-base-v1.bin");
    fs::write(&expected, [1u8, 0, 0, 0, 0, 0, 0, 0])
        .unwrap_or_else(|_| panic!("write cached draft fixture"));
    let result = polystrata_rs::draft_vocab::cached_draft_vocabulary(
        &path_text(cached_root.path()),
        ENGLISH_SEED_TOKENIZER,
        &metadata,
        None,
    );
    assert!(result.is_ok(), "cached draft fast path should succeed");
    let returned = result.unwrap();
    assert!(
        Path::new(&returned) == expected.as_path(),
        "cached draft path mismatch"
    );
    assert_eq!(fs::read(&expected).unwrap(), [1u8, 0, 0, 0, 0, 0, 0, 0]);
    for rune in [
        '\u{3400}',
        '\u{4dbf}',
        '\u{4e00}',
        '\u{9fff}',
        '\u{20000}',
        '\u{3040}',
        '\u{ff66}',
        '\u{1100}',
        '\u{ac00}',
        '\u{3000}',
        '\u{ff00}',
        '\u{ffa0}',
    ] {
        assert!(cjk_draft_rune(rune));
    }
    for rune in ['A', 'z', '\u{3300}', '\u{2fa20}', '\u{4dc0}'] {
        assert!(!cjk_draft_rune(rune));
    }
}

#[test]
fn prepare_optimization_profile_import_and_lease_lifecycle() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
    let env = EnvGuard::capture(&ENV_NAMES);
    for name in ENV_NAMES {
        env.clear(name);
    }
    let directory = tempdir().unwrap();
    let root = directory.path();
    let model = root.join("model-00001-of-00002.gguf");
    let shard = root.join("model-00002-of-00002.gguf");
    fs::write(&model, b"model").unwrap();
    fs::write(&shard, b"shard 2").unwrap();
    fs::write(root.join("expert-profile.txt"), b"0 1 42\n").unwrap();
    let state_root = root.join("state");
    let model_text = path_text(&model);
    let config = Config {
        data_dir: path_text(&state_root),
        tokenizer: model_text.clone(),
        engine: EngineConfig {
            executable: "engine".to_string(),
            dir: path_text(root),
            args: vec![
                "--model".to_string(),
                model_text.clone(),
                "--draft-head-q4".to_string(),
            ],
            ..Default::default()
        },
        ..Default::default()
    };
    let metadata = TokenizerMetadata {
        architecture: "qwen4exp".to_string(),
        blocks: 2,
        nextn: 1,
        experts: 2,
        shards: 2,
        ..Default::default()
    };
    let (cfg, lease) = prepare_optimization(&config, &metadata, None);
    let lease = lease.expect("profile lease");
    let profile = last_engine_value(&cfg.args, "--expert-profile");
    assert!(!profile.is_empty());
    assert!(!has_engine_option(&cfg.args, &["--draft-vocab-file"]));
    assert_eq!(fs::read(&profile).unwrap(), b"0 1 42\n");
    assert!(Path::new(&profile).parent().unwrap() != root);
    assert!(cfg
        .profile_lease
        .as_ref()
        .is_some_and(|held| Arc::ptr_eq(held, &lease)));
    assert!(cfg.frequency.is_none());
    let state_dir = Path::new(&profile).parent().unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(state_dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        let lock = state_dir.join("profile.lock");
        assert_eq!(
            fs::metadata(&lock).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
    let (busy, other) = prepare_optimization(&config, &metadata, None);
    assert!(other.is_none());
    assert!(!has_engine_option(
        &busy.args,
        &["--expert-profile", "--draft-vocab-file"]
    ));
    assert!(busy.profile_lease.is_none());
    drop(cfg);
    drop(lease);
    fs::write(&profile, b"0 1 50\n").unwrap();
    let (kept, next) = prepare_optimization(&config, &metadata, None);
    let next = next.expect("reacquired profile lease");
    assert_eq!(last_engine_value(&kept.args, "--expert-profile"), profile);
    assert_eq!(fs::read(&profile).unwrap(), b"0 1 50\n");
    drop(kept);
    drop(next);
    fs::write(&shard, b"shard B").unwrap();
    let (changed, replacement) = prepare_optimization(&config, &metadata, None);
    let replacement = replacement.expect("replacement profile lease");
    let changed_profile = last_engine_value(&changed.args, "--expert-profile");
    assert!(!changed_profile.is_empty());
    assert!(changed_profile != profile);
    assert_eq!(fs::read(&changed_profile).unwrap(), b"0 1 42\n");
    drop(changed);
    drop(replacement);
}

#[test]
fn prepare_optimization_skips_and_adaptive_frequency_lease() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
    let env = EnvGuard::capture(&ENV_NAMES);
    for name in ENV_NAMES {
        env.clear(name);
    }
    let directory = tempdir().unwrap();
    let root = directory.path();
    let model = root.join("model.gguf");
    fs::write(&model, b"model").unwrap();
    let model_text = path_text(&model);
    let no_model_config = Config {
        engine: EngineConfig {
            dir: path_text(root),
            ..Default::default()
        },
        ..Default::default()
    };
    let metadata = TokenizerMetadata {
        architecture: "qwen4exp".to_string(),
        blocks: 2,
        nextn: 1,
        experts: 2,
        ..Default::default()
    };
    let (skipped, lease) = prepare_optimization(&no_model_config, &metadata, None);
    assert!(lease.is_none());
    assert!(skipped.args.is_empty());

    let disabled_config = Config {
        data_dir: "-".to_string(),
        tokenizer: model_text.clone(),
        engine: EngineConfig {
            executable: "engine".to_string(),
            dir: path_text(root),
            args: vec!["--model".to_string(), model_text.clone()],
            ..Default::default()
        },
        ..Default::default()
    };
    let (disabled, lease) = prepare_optimization(&disabled_config, &metadata, None);
    assert!(lease.is_none());
    assert!(!has_engine_option(&disabled.args, &["--expert-profile"]));
    let (wrong_arch, lease) = prepare_optimization(
        &disabled_config,
        &TokenizerMetadata {
            architecture: "other".to_string(),
            ..metadata.clone()
        },
        None,
    );
    assert!(lease.is_none());
    assert!(!has_engine_option(&wrong_arch.args, &["--expert-profile"]));

    let adaptive_metadata = TokenizerMetadata {
        tokens: ArenaStrings::from_strings(&["a".to_string(), "b".to_string()]),
        types: vec![0, 0],
        ..metadata
    };
    let adaptive_config = Config {
        data_dir: path_text(&root.join("state")),
        tokenizer: model_text.clone(),
        adaptive_vocab: true,
        engine: EngineConfig {
            executable: "engine".to_string(),
            dir: path_text(root),
            args: vec![
                "--model".to_string(),
                model_text,
                "--expert-profile".to_string(),
            ],
            ..Default::default()
        },
        ..Default::default()
    };
    let (adaptive, lease) = prepare_optimization(&adaptive_config, &adaptive_metadata, None);
    let lease = lease.expect("adaptive frequency lease");
    assert!(adaptive.frequency.is_some());
    assert!(adaptive.profile_lease.is_some());
    assert!(has_engine_option(&adaptive.args, &["--expert-profile"]));
    assert!(!has_engine_option(&adaptive.args, &["--draft-vocab-file"]));
    drop(adaptive);
    drop(lease);
}

#[test]
fn token_frequency_tracking_commit_and_adaptive_build() {
    let directory = tempdir().unwrap();
    let root = directory.path();
    let path = root.join("freq.bin");
    let types = vec![0u32, 0, 0, 0, 3, 4];
    let frequency = TokenFrequency::open(&path, types.clone()).expect("open frequency");
    assert_eq!(frequency.total(), 0);
    assert_eq!(frequency.counts_snapshot(), vec![0u64; 6]);
    assert_eq!(frequency.types_snapshot(), types);
    let mut pending = BTreeMap::new();
    frequency.track(&mut pending, 4);
    frequency.track(&mut pending, 5);
    frequency.track(&mut pending, 99);
    assert!(pending.is_empty());
    frequency.track(&mut pending, 0);
    frequency.track(&mut pending, 0);
    frequency.track(&mut pending, 1);
    assert_eq!(pending.get(&0), Some(&2));
    assert_eq!(pending.get(&1), Some(&1));

    let adaptive_path = root.join("adaptive.bin");
    let adaptive = TokenFrequency::open(&adaptive_path, types.clone()).unwrap();
    let mut counts = BTreeMap::new();
    counts.insert(0, 990u64);
    counts.insert(1, 10u64);
    adaptive.commit(&counts);
    assert_eq!(adaptive.total(), 1000);
    let built = adaptive.build_adaptive_draft(&[]);
    assert_eq!(built, vec![0u8, 0, 0, 0]);
    let mut base = vec![1u8, 0, 0, 0];
    let built_with_base = adaptive.build_adaptive_draft(&base);
    base.extend_from_slice(&[0u8, 0, 0, 0]);
    assert_eq!(built_with_base, base);
    assert_eq!(
        adaptive.build_adaptive_draft(&[0, 0, 0, 0, 0, 0, 0, 0]),
        vec![0u8, 0, 0, 0]
    );

    let tie_path = root.join("tie.bin");
    let tie = TokenFrequency::open(&tie_path, vec![0, 0, 0, 0]).unwrap();
    let mut tie_counts = BTreeMap::new();
    tie_counts.insert(2, 100u64);
    tie_counts.insert(1, 100u64);
    tie.commit(&tie_counts);
    assert_eq!(
        tie.build_adaptive_draft(&[]),
        vec![1u8, 0, 0, 0, 2, 0, 0, 0]
    );

    let control_path = root.join("control.bin");
    let control = TokenFrequency::open(&control_path, vec![0, 0, 3, 4]).unwrap();
    let mut control_counts = BTreeMap::new();
    control_counts.insert(0, 10u64);
    control_counts.insert(2, 1000u64);
    control_counts.insert(3, 1000u64);
    control.commit(&control_counts);
    assert_eq!(control.build_adaptive_draft(&[]), vec![0u8, 0, 0, 0]);

    let saturation_path = root.join("saturation.bin");
    let saturation = TokenFrequency::open(&saturation_path, vec![0, 0]).unwrap();
    let mut saturation_counts = BTreeMap::new();
    saturation_counts.insert(0, u64::MAX - 1);
    saturation.commit(&saturation_counts);
    let mut again = BTreeMap::new();
    again.insert(0, 5u64);
    saturation.commit(&again);
    assert_eq!(saturation.counts_snapshot()[0], u64::MAX);
    assert_eq!(saturation.total(), u64::MAX);
}

#[tokio::test]
async fn token_frequency_flushes_on_stop_and_reloads() {
    let directory = tempdir().unwrap();
    let root = directory.path();
    let path = root.join("frequency.bin");
    let types = vec![0u32, 0, 3, 4];
    let frequency = TokenFrequency::open(&path, types.clone()).expect("open frequency");
    let writer = frequency.start();
    let mut pending = BTreeMap::new();
    frequency.track(&mut pending, 0);
    frequency.track(&mut pending, 0);
    frequency.track(&mut pending, 1);
    frequency.track(&mut pending, 2);
    frequency.track(&mut pending, 3);
    frequency.commit(&pending);
    writer.stop().await;
    let data = fs::read(&path).unwrap();
    assert_eq!(data.len(), types.len() * 8);
    let counts: Vec<u64> = data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| u64::from_le_bytes(*chunk))
        .collect();
    assert_eq!(counts, vec![2, 1, 0, 0]);
    let reopened = TokenFrequency::open(&path, types.clone()).expect("reopen frequency");
    assert_eq!(reopened.counts_snapshot(), vec![2, 1, 0, 0]);
    assert_eq!(reopened.types_snapshot(), types);
    assert_eq!(reopened.total(), 3);

    let truncated = root.join("truncated.bin");
    fs::write(&truncated, &data[..12]).unwrap();
    assert!(TokenFrequency::open(&truncated, types.clone()).is_none());
    let oversized = root.join("oversized.bin");
    let mut oversized_data = data.clone();
    oversized_data.extend_from_slice(&[0u8; 8]);
    fs::write(&oversized, oversized_data).unwrap();
    assert!(TokenFrequency::open(&oversized, types).is_none());
}

#[test]
fn config_null_fields_loopback_edge_cases_and_raw_fingerprint() {
    let dir = tempdir().unwrap();
    let cfg_path = dir.path().join("nulls.json");
    fs::write(
        &cfg_path,
        r#"{
            "model_id": "m",
            "listen": null,
            "data_dir": null,
            "tokenizer_gguf": "tok.gguf",
            "max_tokens": null,
            "max_request_bytes": null,
            "adaptive_vocab": null,
            "progress_timeout_seconds": null,
            "startup_timeout_seconds": null,
            "vision": null,
            "engine": {"executable": "eng", "args": null, "cwd": null}
        }"#,
    )
    .unwrap();
    let cfg = load_config(cfg_path.to_str().unwrap()).expect("explicit nulls in config");
    assert_eq!(cfg.listen, "127.0.0.1:8080");
    assert_eq!(cfg.start_time, 1800);
    assert!(cfg.engine.args.is_empty());

    assert!(polystrata_rs::config::parse_loopback_host_port("127.0.0.1:80[80").is_err());
    assert!(polystrata_rs::config::parse_loopback_host_port("[::1%1]:8080").is_err());
    assert!(polystrata_rs::config::parse_loopback_host_port("[::ffff:127.0.0.1]:0").is_ok());
    assert!(polystrata_rs::config::parse_loopback_host_port("127.0.0.1:").is_ok());

    // Raw non-UTF-8 token bytes must be hashed verbatim in tokenizer_fingerprint (not collapsed to "").
    let mut gguf_a = Vec::new();
    let mut gguf_b = Vec::new();
    let build = |out: &mut Vec<u8>, raw_tok: &[u8]| {
        let push_str = |b: &mut Vec<u8>, s: &[u8]| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s);
        };
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        push_str(out, b"tokenizer.ggml.tokens");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        push_str(out, raw_tok);
    };
    build(&mut gguf_a, &[0xff]);
    build(&mut gguf_b, &[0xfe]);
    let path_a = dir.path().join("a.gguf");
    let path_b = dir.path().join("b.gguf");
    fs::write(&path_a, gguf_a).unwrap();
    fs::write(&path_b, gguf_b).unwrap();
    let meta_a = polystrata_rs::gguf::read_tokenizer_metadata(path_a.to_str().unwrap()).unwrap();
    let meta_b = polystrata_rs::gguf::read_tokenizer_metadata(path_b.to_str().unwrap()).unwrap();
    assert_ne!(
        tokenizer_fingerprint(&meta_a),
        tokenizer_fingerprint(&meta_b)
    );
}
