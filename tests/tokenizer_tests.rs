use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;

use serde_json::value::RawValue;

use polystrata_rs::error::AppError;
use polystrata_rs::gguf::{read_tokenizer_metadata, ArenaStrings, TokenizerMetadata};
use polystrata_rs::inkling::{in_json_string, inkling_prompt};
use polystrata_rs::tokenizer::{byte_alphabet, pre_tokenize, Tokenizer};
use polystrata_rs::types::{
    ChatMessage, ChatRequest, ContentPart, ToolCall, ToolDefinition, ToolFunction,
};

fn build_metadata(
    architecture: &str,
    pre: &str,
    mut tokens: Vec<String>,
    mut types: Vec<u32>,
    merges: Vec<String>,
) -> TokenizerMetadata {
    if tokens.len() == 256 && types.is_empty() {
        types = vec![0; 256];
    }
    tokens.extend(
        [
            "<|im_end|>",
            "<|im_start|>",
            "<think>",
            "</think>",
            "he",
            "hel",
            "lo",
            "hello",
        ]
        .iter()
        .map(|value| (*value).to_string()),
    );
    types.extend([3, 3, 4, 4, 1, 1, 1, 1]);
    TokenizerMetadata {
        architecture: architecture.to_string(),
        model: "gpt2".to_string(),
        pre: pre.to_string(),
        tokens: ArenaStrings::from_strings(&tokens),
        merges: ArenaStrings::from_strings(&merges),
        types,
        eos: 256,
        has_eos: true,
        blocks: 0,
        nextn: 0,
        experts: 0,
        shards: 0,
    }
}

fn test_metadata() -> TokenizerMetadata {
    let tokens: Vec<String> = byte_alphabet().iter().map(|ch| ch.to_string()).collect();
    let merges = vec![
        "h e".to_string(),
        "he l".to_string(),
        "l o".to_string(),
        "hel lo".to_string(),
    ];
    build_metadata("qwen4exp", "qwen4", tokens, vec![0; 256], merges)
}

fn test_tokenizer() -> Tokenizer {
    Tokenizer::new(test_metadata()).expect("tokenizer")
}

fn append_specials(meta: &mut TokenizerMetadata, extra: &[(&str, u32)]) {
    let mut tokens: Vec<String> = meta.tokens.iter().map(str::to_string).collect();
    let mut types = meta.types.clone();
    for (name, kind) in extra {
        tokens.push((*name).to_string());
        types.push(*kind);
    }
    meta.tokens = ArenaStrings::from_strings(&tokens);
    meta.types = types;
}

#[test]
fn test_inkling_split() {
    let pieces = pre_tokenize("HTTPServer wasn't 123456!", true);
    assert_eq!(
        pieces,
        vec!["HTTPServer", " wasn't", " ", "123", "456", "!"]
    );
}

#[test]
fn test_inkling_template() {
    let request = ChatRequest {
        effort: "low".to_string(),
        messages: vec![
            ChatMessage {
                role: "system".to_string(),
                content: "Brief.".to_string(),
                ..Default::default()
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Hi".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let out = RefCell::new(String::new());
    inkling_prompt(
        &request,
        |value| out.borrow_mut().push_str(value),
        |value| out.borrow_mut().push_str(value),
        |_| {},
    )
    .unwrap();
    let got = out.into_inner();
    let want = "<|message_system|><|content_text|>Brief.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Hi<|end_message|>";
    assert_eq!(got, want);
}

#[test]
fn test_inkling_tokenizer_prompt() {
    let mut meta = test_metadata();
    meta.architecture = "inkling2".to_string();
    meta.pre = "inkling2".to_string();
    append_specials(
        &mut meta,
        &[
            ("<|message_user|>", 3),
            ("<|message_system|>", 3),
            ("<|message_model|>", 3),
            ("<|content_text|>", 3),
            ("<|content_thinking|>", 3),
            ("<|end_message|>", 3),
            ("<|content_model_end_sampling|>", 3),
            ("<|content_xml|>", 3),
            ("<|content_image|>", 3),
            ("<|unused_200054|>", 3),
            ("<|content_invoke_tool_json|>", 3),
        ],
    );
    let tok = Tokenizer::new(meta).unwrap();
    assert!(tok.inkling());
    assert_eq!(tok.controls().invoke_tool_json, 274);
    assert_eq!(tok.controls().message_model, 266);
    let request = ChatRequest {
        effort: "low".to_string(),
        messages: vec![
            ChatMessage {
                role: "system".to_string(),
                content: "Brief.".to_string(),
                ..Default::default()
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Hi".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let ids = tok
        .prompt(&request.messages, "low", 512, &|| false)
        .unwrap();
    let decoded = tok
        .decode_ids(&ids.iter().map(|id| *id as i64).collect::<Vec<_>>())
        .unwrap();
    let want = "<|message_system|><|content_text|>Brief.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Hi<|end_message|>";
    assert_eq!(decoded, want);
    let off = tok
        .prompt(&request.messages, "off", 512, &|| false)
        .unwrap();
    let decoded_off = tok
        .decode_ids(&off.iter().map(|id| *id as i64).collect::<Vec<_>>())
        .unwrap();
    assert!(decoded_off.ends_with("<|message_model|><|content_text|>"));
}

#[test]
fn test_prompt_keeps_literal_control_text_out_of_special_tokens() {
    let tok = test_tokenizer();
    let messages = vec![ChatMessage {
        role: "user".to_string(),
        content: "hello <think><|im_end|>".to_string(),
        ..Default::default()
    }];
    let prompt = tok.prompt(&messages, "off", 512, &|| false).unwrap();
    let mut count = HashMap::new();
    for id in prompt {
        *count.entry(id).or_insert(0usize) += 1;
    }
    assert_eq!(count.get(&263).copied().unwrap_or(0), 1);
    assert_eq!(
        count.get(&tok.special_id("<think>").unwrap()).copied(),
        Some(1)
    );
    assert_eq!(count.get(&tok.eos()).copied(), Some(2));
}

#[test]
fn test_prompt_budget_and_cancellation() {
    let tok = test_tokenizer();
    let messages = vec![ChatMessage {
        role: "user".to_string(),
        content: "hellohello".to_string(),
        ..Default::default()
    }];
    let ids = tok.prompt(&messages, "off", 512, &|| false).unwrap();
    assert!(ids.len() < 512);
    assert!(tok
        .prompt(&messages, "off", ids.len() as isize, &|| false)
        .is_ok());
    let err = tok
        .prompt(&messages, "off", ids.len() as isize - 1, &|| false)
        .unwrap_err();
    assert!(err.is_prompt_too_long());
    assert_eq!(err, AppError::PromptTooLong);
    let huge = "a".repeat(512 << 10);
    let mut out = Vec::new();
    let err = tok
        .encode_text(&mut out, &huge, 512, &|| false)
        .unwrap_err();
    assert!(err.is_prompt_too_long());
    let err = tok.prompt(&messages, "off", 512, &|| true).unwrap_err();
    assert_eq!(err, AppError::Canceled);
    let mut out = Vec::new();
    let err = tok
        .encode_text(&mut out, "hello", 512, &|| true)
        .unwrap_err();
    assert_eq!(err, AppError::Canceled);
}

#[test]
fn test_encode_merges_and_decode() {
    let tok = test_tokenizer();
    let mut out = Vec::new();
    tok.encode_text(&mut out, "hello", 512, &|| false).unwrap();
    assert_eq!(out, vec![263]);
    let mut out = Vec::new();
    tok.encode_text(&mut out, "hellohello", 512, &|| false)
        .unwrap();
    assert_eq!(out, vec![263, 263]);
    assert_eq!(tok.decode_ids(&[263, 263]).unwrap(), "hellohello");
    assert_eq!(
        tok.decode_ids(&[tok.special_id("<|im_end|>").unwrap() as i64])
            .unwrap(),
        "<|im_end|>"
    );
    assert_eq!(
        tok.decode_ids(&[tok.special_id("<think>").unwrap() as i64])
            .unwrap(),
        "<think>"
    );
    assert_eq!(tok.decode_ids(&[0xE4, 0xBD, 0xA0]).unwrap(), "你");
    assert_eq!(
        tok.decode_ids(&[0xE4]).unwrap_err(),
        AppError::other("token sequence is not complete UTF-8")
    );
    assert_eq!(
        tok.decode_ids(&[-1]).unwrap_err(),
        AppError::other("token ID outside vocabulary")
    );
    assert_eq!(
        tok.decode_ids(&[tok.token_count() as i64]).unwrap_err(),
        AppError::other("token ID outside vocabulary")
    );
}

#[test]
fn test_tokenizer_introspection_and_errors() {
    let tok = test_tokenizer();
    assert_eq!(tok.token_count(), 264);
    assert_eq!(tok.eos(), 256);
    assert_eq!(tok.special_id("<|im_end|>"), Some(256));
    assert_eq!(tok.special_id("<|im_start|>"), Some(257));
    assert_eq!(tok.special_id("missing"), None);
    assert!(tok.is_control(258));
    assert!(tok.is_control(259));
    assert!(!tok.is_control(263));
    assert_eq!(tok.token_type(256), 3);
    assert_eq!(tok.token_type(258), 4);
    assert_eq!(tok.token_type(263), 1);
    assert_eq!(tok.control_name(258), Some("<think>"));
    assert_eq!(tok.control_name(263), None);
    assert!(!tok.inkling());
    let controls = tok.controls();
    assert_eq!(controls.think, 258);
    assert_eq!(controls.think_end, 259);
    assert_eq!(controls.im_end, 256);
    assert_eq!(controls.content_thinking, -1);
    assert_eq!(controls.tool_open, -1);
    assert_eq!(tok.piece_bytes(263), b"hello");
    assert_eq!(tok.piece_bytes(256), b"");
    assert_eq!(tok.piece_bytes(104), b"h");
    let mut meta = test_metadata();
    meta.model = "llama".to_string();
    assert!(Tokenizer::new(meta)
        .unwrap_err()
        .starts_with("unsupported GGUF tokenizer"));
    let mut meta = test_metadata();
    meta.has_eos = false;
    assert_eq!(
        Tokenizer::new(meta).unwrap_err(),
        "incomplete GGUF tokenizer metadata"
    );
    let mut meta = test_metadata();
    meta.merges = ArenaStrings::from_strings(&["a b".to_string()]);
    let tok = Tokenizer::new(meta).unwrap();
    let mut out = Vec::new();
    assert_eq!(
        tok.encode_text(&mut out, "ab", 64, &|| false).unwrap_err(),
        AppError::other("BPE merge produced an unknown token")
    );
    let mut meta = test_metadata();
    let tokens: Vec<String> = meta.tokens.iter().map(str::to_string).skip(1).collect();
    meta.tokens = ArenaStrings::from_strings(&tokens);
    meta.types.remove(0);
    assert_eq!(
        Tokenizer::new(meta).unwrap_err(),
        "tokenizer is missing byte 0"
    );
}

#[test]
fn test_vision_rows_and_parts() {
    let mut meta = test_metadata();
    append_specials(
        &mut meta,
        &[
            ("<|vision_start|>", 3),
            ("<|image_pad|>", 3),
            ("<|vision_end|>", 3),
        ],
    );
    let tok = Tokenizer::new(meta).unwrap();
    let pad = tok.special_id("<|image_pad|>").unwrap();
    let mut request = ChatRequest {
        effort: "off".to_string(),
        messages: vec![ChatMessage {
            role: "user".to_string(),
            parts: vec![
                ContentPart {
                    text: "one <|image_pad|>".to_string(),
                    ..Default::default()
                },
                ContentPart {
                    image: true,
                    rows: 2,
                    ..Default::default()
                },
                ContentPart {
                    text: "two".to_string(),
                    ..Default::default()
                },
                ContentPart {
                    image: true,
                    rows: 3,
                    ..Default::default()
                },
            ],
            ..Default::default()
        }],
        ..Default::default()
    };
    let ids = tok.request_prompt(&mut request, 512, &|| false).unwrap();
    assert_eq!(request.image_pad, pad as i64);
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < ids.len() {
        if ids[i] != pad {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < ids.len() && ids[j] == pad {
            j += 1;
        }
        runs.push(j - i);
        i = j;
    }
    assert_eq!(runs, vec![2, 3]);
    let err = tok
        .request_prompt(&mut request, ids.len() as isize - 1, &|| false)
        .unwrap_err();
    assert!(err.is_prompt_too_long());
}

#[test]
fn test_inkling_json_helpers_and_tools() {
    assert!(!in_json_string(""));
    assert!(in_json_string("{\"a\":\"b"));
    assert!(!in_json_string("{\"a\":\"b\"}"));
    assert!(in_json_string("{\"a\":\"x\\\""));
    assert_eq!(
        polystrata_rs::inkling::inkling_prefix("run"),
        "{\"name\":\"run\",\"args\":"
    );
    let parameters: Box<RawValue> = serde_json::from_str(
        "{\"properties\":{\"city\":{\"type\":\"string\"}},\"type\":\"object\"}",
    )
    .unwrap();
    let request = ChatRequest {
        effort: "low".to_string(),
        tools: vec![ToolDefinition {
            kind: "function".to_string(),
            function: ToolFunction {
                name: "weather".to_string(),
                description: "Get weather".to_string(),
                parameters: Some(parameters),
                strict: false,
            },
        }],
        policy: polystrata_rs::tools::ToolPolicy {
            allowed: std::collections::BTreeMap::from([(
                "weather".to_string(),
                polystrata_rs::tools::ToolSchema::default(),
            )]),
            forced: String::new(),
            single: false,
        },
        messages: vec![
            ChatMessage {
                role: "user".to_string(),
                content: "Hi".to_string(),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".to_string(),
                tool_calls: vec![ToolCall {
                    id: "call1".to_string(),
                    kind: "function".to_string(),
                    function: polystrata_rs::types::FunctionCall {
                        name: "weather".to_string(),
                        arguments: "{\"city\":\"Paris\"}".to_string(),
                    },
                }],
                ..Default::default()
            },
            ChatMessage {
                role: "tool".to_string(),
                tool_call_id: "call1".to_string(),
                content: "sunny".to_string(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let out = RefCell::new(String::new());
    inkling_prompt(
        &request,
        |value| out.borrow_mut().push_str(value),
        |value| out.borrow_mut().push_str(value),
        |_| {},
    )
    .unwrap();
    let got = out.into_inner();
    let declaration = "[{\"description\":\"Get weather\",\"name\":\"weather\",\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"type\":\"object\"},\"type\":\"function\"}]";
    assert!(
        got.starts_with(&format!(
            "<|message_system|>tool_declare<|content_xml|>{}<|end_message|>",
            declaration
        )),
        "{got}"
    );
    assert!(got.contains("<|message_model|>weather<|content_invoke_tool_json|>{\"name\":\"weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>"));
    assert!(got.contains("<|message_tool|>weather<|content_text|>sunny<|end_message|>"));
}

#[test]
fn test_inkling_tool_declaration_go_json_escaping() {
    let request = ChatRequest {
        effort: "low".to_string(),
        tools: vec![ToolDefinition {
            kind: "function".to_string(),
            function: ToolFunction {
                name: "na\"me\\x".to_string(),
                description: "d<e>&\u{8}\u{c}\u{7f}\u{2028}\u{2029}\u{85}你".to_string(),
                parameters: None,
                strict: false,
            },
        }],
        policy: polystrata_rs::tools::ToolPolicy {
            allowed: std::collections::BTreeMap::from([(
                "na\"me\\x".to_string(),
                polystrata_rs::tools::ToolSchema::default(),
            )]),
            forced: String::new(),
            single: false,
        },
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: "Hi".to_string(),
            ..Default::default()
        }],
        ..Default::default()
    };
    let out = RefCell::new(String::new());
    inkling_prompt(
        &request,
        |value| out.borrow_mut().push_str(value),
        |value| out.borrow_mut().push_str(value),
        |_| {},
    )
    .unwrap();
    let got = out.into_inner();
    let declaration = "[{\"description\":\"d\\u003ce\\u003e\\u0026\\b\\f\u{7f}\\u2028\\u2029\u{85}你\",\"name\":\"na\\\"me\\\\x\",\"parameters\":{},\"type\":\"function\"}]";
    assert!(
        got.starts_with(&format!(
            "<|message_system|>tool_declare<|content_xml|>{}<|end_message|>",
            declaration
        )),
        "{got}"
    );
}

fn push_string(buf: &mut Vec<u8>, value: &str) {
    buf.extend_from_slice(&(value.len() as u64).to_le_bytes());
    buf.extend_from_slice(value.as_bytes());
}

fn raw_field(key: &str, kind: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    push_string(&mut out, key);
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn string_field(key: &str, value: &str) -> Vec<u8> {
    let mut payload = Vec::new();
    push_string(&mut payload, value);
    raw_field(key, 8, &payload)
}

fn u32_field(key: &str, value: u32) -> Vec<u8> {
    raw_field(key, 4, &value.to_le_bytes())
}

fn u16_field(key: &str, value: u16) -> Vec<u8> {
    raw_field(key, 2, &value.to_le_bytes())
}

fn u32_array_field(key: &str, values: &[u32]) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&4u32.to_le_bytes());
    payload.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    raw_field(key, 9, &payload)
}

fn string_array_field(key: &str, values: &[String]) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&8u32.to_le_bytes());
    payload.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values {
        push_string(&mut payload, value);
    }
    raw_field(key, 9, &payload)
}

fn gguf_from_fields(fields: &[Vec<u8>], trailing: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&(fields.len() as u64).to_le_bytes());
    for field in fields {
        out.extend_from_slice(field);
    }
    out.extend_from_slice(trailing);
    out
}

fn gguf_header(version: u32, fields: u64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&fields.to_le_bytes());
    out
}

#[test]
fn test_arena_strings() {
    let arena = ArenaStrings::from_strings(&["a".to_string(), String::new(), "你好".to_string()]);
    assert_eq!(arena.len(), 3);
    assert!(!arena.is_empty());
    assert_eq!(arena.get(0), "a");
    assert_eq!(arena.get(1), "");
    assert_eq!(arena.get(2), "你好");
    assert_eq!(arena.iter().collect::<Vec<_>>(), vec!["a", "", "你好"]);
    let cloned = arena.clone();
    assert_eq!(cloned.get(2), "你好");
    let empty = ArenaStrings::from_strings(&[]);
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.iter().count(), 0);
}

#[test]
fn test_read_synthetic_gguf_metadata() {
    let base = test_metadata();
    let tokens: Vec<String> = base.tokens.iter().map(str::to_string).collect();
    let merges: Vec<String> = base.merges.iter().map(str::to_string).collect();
    let fields = vec![
        string_field("general.architecture", "qwen4exp"),
        string_field("tokenizer.ggml.model", "gpt2"),
        string_field("tokenizer.ggml.pre", "qwen4"),
        u32_field("tokenizer.ggml.eos_token_id", 256),
        string_array_field("tokenizer.ggml.tokens", &tokens),
        string_array_field("tokenizer.ggml.merges", &merges),
        u32_array_field("tokenizer.ggml.token_type", &base.types),
        u32_field("qwen4exp.block_count", 48),
        u16_field("qwen4exp.nextn_predict_layers", 2),
        string_field("qwen4exp.expert_count", "ignored"),
        u32_field("split.count", 2),
        raw_field("unknown.bool", 7, &[1]),
        raw_field("unknown.u64", 10, &7u64.to_le_bytes()),
        u32_array_field("unknown.array", &[1, 2, 3]),
        string_field("unknown.text", "skip me"),
    ];
    let bytes = gguf_from_fields(&fields, &[0xde, 0xad, 0xbe, 0xef]);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    fs::write(&path, &bytes).unwrap();
    let meta = read_tokenizer_metadata(path.to_str().unwrap()).unwrap();
    assert_eq!(meta.architecture, "qwen4exp");
    assert_eq!(meta.model, "gpt2");
    assert_eq!(meta.pre, "qwen4");
    assert_eq!(meta.tokens.len(), tokens.len());
    assert_eq!(
        meta.tokens.iter().collect::<Vec<_>>(),
        tokens.iter().map(String::as_str).collect::<Vec<_>>()
    );
    assert_eq!(
        meta.merges.iter().collect::<Vec<_>>(),
        merges.iter().map(String::as_str).collect::<Vec<_>>()
    );
    assert_eq!(meta.types, base.types);
    assert_eq!(meta.eos, 256);
    assert!(meta.has_eos);
    assert_eq!(meta.blocks, 48);
    assert_eq!(meta.nextn, 2);
    assert_eq!(meta.experts, 0);
    assert_eq!(meta.shards, 2);
    let tok = Tokenizer::new(meta).unwrap();
    let mut out = Vec::new();
    tok.encode_text(&mut out, "hello", 512, &|| false).unwrap();
    assert_eq!(out, vec![263]);
    let mut bad = bytes.clone();
    bad[4] = 2;
    fs::write(&path, &bad).unwrap();
    assert_eq!(
        read_tokenizer_metadata(path.to_str().unwrap()).unwrap_err(),
        "expected a little-endian GGUF v3 file"
    );
    let mut bad = gguf_header(3, 65537);
    bad.extend_from_slice(&bytes[24..]);
    fs::write(&path, &bad).unwrap();
    assert_eq!(
        read_tokenizer_metadata(path.to_str().unwrap()).unwrap_err(),
        "too many GGUF metadata fields"
    );
    let mut over_string = Vec::new();
    push_string(&mut over_string, "tokenizer.ggml.tokens");
    over_string.extend_from_slice(&9u32.to_le_bytes());
    over_string.extend_from_slice(&8u32.to_le_bytes());
    over_string.extend_from_slice(&1u64.to_le_bytes());
    over_string.extend_from_slice(&((16u64 << 20) + 1).to_le_bytes());
    let bytes = gguf_from_fields(&[over_string], &[]);
    fs::write(&path, &bytes).unwrap();
    assert_eq!(
        read_tokenizer_metadata(path.to_str().unwrap()).unwrap_err(),
        "GGUF metadata tokenizer.ggml.tokens: GGUF metadata string is too large"
    );
    let mut over_array = Vec::new();
    push_string(&mut over_array, "tokenizer.ggml.tokens");
    over_array.extend_from_slice(&9u32.to_le_bytes());
    over_array.extend_from_slice(&8u32.to_le_bytes());
    over_array.extend_from_slice(&((1u64 << 20) + 1).to_le_bytes());
    let bytes = gguf_from_fields(&[over_array], &[]);
    fs::write(&path, &bytes).unwrap();
    assert_eq!(
        read_tokenizer_metadata(path.to_str().unwrap()).unwrap_err(),
        "GGUF metadata tokenizer.ggml.tokens: unsupported GGUF metadata array"
    );
    let mut nested = Vec::new();
    push_string(&mut nested, "tokenizer.ggml.tokens");
    nested.extend_from_slice(&9u32.to_le_bytes());
    nested.extend_from_slice(&9u32.to_le_bytes());
    nested.extend_from_slice(&1u64.to_le_bytes());
    let bytes = gguf_from_fields(&[nested], &[]);
    fs::write(&path, &bytes).unwrap();
    assert_eq!(
        read_tokenizer_metadata(path.to_str().unwrap()).unwrap_err(),
        "GGUF metadata tokenizer.ggml.tokens: unsupported GGUF metadata array"
    );
}

#[test]
fn test_qwen4_gguf_optional() {
    let Ok(path) = std::env::var("POLYSTRATA_TEST_GGUF") else {
        return;
    };
    let meta = read_tokenizer_metadata(&path).unwrap();
    let tok = Tokenizer::new(meta).unwrap();
    let no = || false;
    let cases = [
        ("Hello, world!", vec![9419, 11, 1814, 0]),
        (
            "I'm sure they'll say it's DON'T-STOP, wasn't it?",
            vec![
                40, 2688, 2617, 781, 3172, 1910, 424, 579, 42803, 16813, 12, 48964, 11, 5532, 914,
                424, 30,
            ],
        ),
        ("你好，世界！", vec![109266, 3709, 96748, 6115]),
        (" <think>", vec![361, 26003, 29]),
    ];
    for (text, want) in cases {
        let mut got = Vec::new();
        tok.encode_text(&mut got, text, 512, &no).unwrap();
        assert_eq!(got, want, "{text:?}");
    }
    let messages = vec![ChatMessage {
        role: "user".to_string(),
        content: "Write a Python function to merge two sorted linked lists. <think>".to_string(),
        ..Default::default()
    }];
    let got = tok.prompt(&messages, "high", 512, &no).unwrap();
    let want = vec![
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
        198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
        248046, 198, 248045, 74455, 198, 248068,
    ];
    assert_eq!(got, want);
}
