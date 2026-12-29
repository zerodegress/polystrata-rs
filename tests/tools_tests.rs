use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use serde_json::value::RawValue;

use polystrata_rs::gguf::{ArenaStrings, TokenizerMetadata};
use polystrata_rs::tokenizer::{byte_alphabet, Tokenizer};
use polystrata_rs::tools::{
    canonical_arguments, inkling_prefix, parse_call, validate_tools, CompletionOutput,
    InklingOutput, TokenOutput, ToolOutput, ToolPolicy, ToolProperty, ToolSchema, TOOL_CLOSE,
    TOOL_OPEN, TYPE_ANY, TYPE_INTEGER, TYPE_NULL, TYPE_NUMBER, TYPE_STRING,
};
use polystrata_rs::types::{ChatMessage, ChatRequest, FunctionCall, ToolCall};

fn base_tokenizer(extra: &[(&str, u32)], inkling: bool) -> Tokenizer {
    let alphabet = byte_alphabet();
    let mut tokens: Vec<String> = (0..256).map(|b| alphabet[b].to_string()).collect();
    let mut types = vec![0u32; 256];
    if inkling {
        for (name, kind) in [
            ("<|message_user|>", 3u32),
            ("<|message_system|>", 3),
            ("<|message_model|>", 3),
            ("<|content_text|>", 3),
            ("<|content_thinking|>", 3),
            ("<|end_message|>", 3),
            ("<|content_model_end_sampling|>", 3),
            ("<|content_invoke_tool_json|>", 3),
        ] {
            tokens.push(name.to_string());
            types.push(kind);
        }
    } else {
        for (name, kind) in [
            ("<|im_end|>", 3u32),
            ("<|im_start|>", 3),
            ("<think>", 4),
            ("</think>", 4),
            ("he", 1),
            ("hel", 1),
            ("lo", 1),
            ("hello", 1),
        ] {
            tokens.push(name.to_string());
            types.push(kind);
        }
    }
    for (name, kind) in extra {
        tokens.push((*name).to_string());
        types.push(*kind);
    }
    let merges = ["h e", "he l", "l o", "hel lo"].map(str::to_string);
    let metadata = TokenizerMetadata {
        architecture: if inkling { "inkling2" } else { "qwen4exp" }.to_string(),
        model: "gpt2".to_string(),
        pre: if inkling { "inkling2" } else { "qwen4" }.to_string(),
        tokens: ArenaStrings::from_strings(&tokens),
        merges: ArenaStrings::from_strings(&merges),
        types,
        eos: 256,
        has_eos: true,
        ..Default::default()
    };
    Tokenizer::new(metadata).expect("tokenizer metadata should be valid")
}

fn test_tokenizer() -> Tokenizer {
    base_tokenizer(&[], false)
}

fn tool_tokenizer() -> Tokenizer {
    base_tokenizer(&[(TOOL_OPEN, 3), (TOOL_CLOSE, 3)], false)
}

fn inkling_native_tokenizer() -> Tokenizer {
    base_tokenizer(
        &[
            ("<|message_model|>", 3),
            ("<|content_thinking|>", 3),
            ("<|content_text|>", 3),
            ("<|end_message|>", 3),
            ("<|content_invoke_tool_json|>", 3),
        ],
        false,
    )
}

fn inkling_tokenizer() -> Tokenizer {
    base_tokenizer(&[], true)
}

fn raw(text: &str) -> Box<RawValue> {
    serde_json::from_str(text).expect("raw json")
}

fn property(kind: Option<&str>, mask: u8) -> ToolProperty {
    ToolProperty {
        r#type: kind.map(raw),
        mask,
    }
}

fn weather_schema() -> ToolSchema {
    let mut properties = BTreeMap::new();
    properties.insert("city".to_string(), property(Some("\"string\""), 0));
    properties.insert("days".to_string(), property(Some("\"integer\""), 0));
    ToolSchema {
        properties,
        required: vec!["city".to_string()],
    }
}

fn weather_policy() -> ToolPolicy {
    let mut allowed = BTreeMap::new();
    allowed.insert("weather".to_string(), weather_schema());
    ToolPolicy {
        allowed,
        forced: String::new(),
        single: false,
    }
}

fn read_policy() -> ToolPolicy {
    let mut allowed = BTreeMap::new();
    allowed.insert("read".to_string(), ToolSchema::default());
    ToolPolicy {
        allowed,
        forced: String::new(),
        single: false,
    }
}

fn render_ids(tok: &Tokenizer, ids: &[usize]) -> String {
    let mut out = String::new();
    for &id in ids {
        if tok.is_control(id) {
            if let Some(name) = tok.control_name(id) {
                out.push_str(name);
            }
        } else {
            out.push_str(&String::from_utf8_lossy(tok.piece_bytes(id)));
        }
    }
    out
}

fn render_prompt(tok: &Tokenizer, request: &mut ChatRequest) -> String {
    let ids = tok
        .request_prompt(request, 4096, &|| false)
        .expect("prompt should encode");
    render_ids(tok, &ids)
}

fn history_call(id: &str) -> ToolCall {
    ToolCall {
        id: id.to_string(),
        kind: "function".to_string(),
        function: FunctionCall {
            name: "weather".to_string(),
            arguments: "{\"city\":\"Paris\"}".to_string(),
        },
    }
}

#[test]
fn test_tool_history_and_choice() {
    let tok = tool_tokenizer();
    let mut req: ChatRequest = serde_json::from_str(
        r#"{"model":"m","messages":[{"role":"user","content":"weather"}],"tools":[{"type":"function","function":{"name":"weather"}},{"type":"function","function":{"name":"other"}}],"tool_choice":{"type":"function","function":{"name":"weather"}}}"#,
    )
    .expect("request");
    req.validate("m").expect("valid request");
    let prompt = render_prompt(&tok, &mut req);
    assert!(
        prompt.contains("\"name\":\"weather\"") && !prompt.contains("\"name\":\"other\""),
        "{prompt}"
    );
    assert!(
        prompt.ends_with("<tool_call>\n<function=weather>\n"),
        "{prompt}"
    );
    req.tool_choice = Some(raw("\"none\""));
    req.messages.push(ChatMessage {
        tool_calls: vec![history_call("a"), history_call("b")],
        tool_call_id: String::new(),
        role: "assistant".to_string(),
        content: String::new(),
        reasoning: String::new(),
        parts: Vec::new(),
    });
    req.messages.push(ChatMessage {
        tool_calls: Vec::new(),
        tool_call_id: "b".to_string(),
        role: "tool".to_string(),
        content: "second".to_string(),
        reasoning: String::new(),
        parts: Vec::new(),
    });
    req.messages.push(ChatMessage {
        tool_calls: Vec::new(),
        tool_call_id: "a".to_string(),
        role: "tool".to_string(),
        content: "first".to_string(),
        reasoning: String::new(),
        parts: Vec::new(),
    });
    req.validate("m").expect("valid history");
    let prompt = render_prompt(&tok, &mut req);
    assert!(!prompt.contains("<tools>"), "{prompt}");
    assert!(
        prompt
            .contains("<|im_start|>tool\nfirst\n<|im_end|>\n<|im_start|>tool\nsecond\n<|im_end|>"),
        "{prompt}"
    );
    req.messages[3].tool_call_id = "unknown".to_string();
    assert!(req.validate("m").is_err());
}

fn new_tool_output<'a>(
    tok: &'a Tokenizer,
    policy: &'a ToolPolicy,
    sink: Arc<Mutex<String>>,
) -> ToolOutput<'a> {
    ToolOutput::new(
        tok,
        false,
        Vec::new(),
        "",
        policy,
        Box::new(move |text, _| {
            sink.lock().unwrap().push_str(text);
            Ok(())
        }),
    )
}

fn feed(output: &mut ToolOutput<'_>, text: &str) {
    for byte in text.bytes() {
        let stop = output
            .accept(i64::from(byte))
            .unwrap_or_else(|err| panic!("unexpected error: {err}"));
        assert!(!stop, "unexpected early stop");
    }
}

fn feed_inkling(output: &mut InklingOutput<'_>, text: &str) {
    for byte in text.bytes() {
        let stop = output
            .accept(i64::from(byte))
            .unwrap_or_else(|err| panic!("unexpected error: {err}"));
        assert!(!stop, "unexpected early stop");
    }
}

#[test]
fn test_tool_output() {
    let tok = tool_tokenizer();
    let policy = weather_policy();
    let text = Arc::new(Mutex::new(String::new()));
    let mut output = new_tool_output(&tok, &policy, Arc::clone(&text));
    let json_call = format!(
        "{open}{{\"name\":\"weather\",\"arguments\":{{\"city\":\"Paris\"}}}}{close}",
        open = TOOL_OPEN,
        close = TOOL_CLOSE
    );
    let tick = "`";
    let example = format!("{tick}{tick}{tick}xml\n{json_call}\n{tick}{tick}{tick}\n");
    feed(&mut output, &example);
    feed(&mut output, &json_call);
    let open_id = tok.special_id(TOOL_OPEN).expect("tool open token") as i64;
    let close_id = tok.special_id(TOOL_CLOSE).expect("tool close token") as i64;
    output.accept(open_id).expect("native tool open");
    feed(
        &mut output,
        "\n<function=weather>\n<parameter=city>\n123\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n",
    );
    output.accept(close_id).expect("native tool close");
    let reason = output.finish("stop").expect("finish");
    assert_eq!(reason, "tool_calls");
    assert_eq!(output.calls.len(), 2);
    assert_eq!(text.lock().unwrap().as_str(), example);
    assert_eq!(
        output.calls[1].function.arguments,
        "{\"city\":\"123\",\"days\":2}"
    );
    assert_ne!(output.calls[0].id, output.calls[1].id);

    let partial_text = Arc::new(Mutex::new(String::new()));
    let mut partial = new_tool_output(&tok, &policy, partial_text);
    feed(&mut partial, &json_call);
    feed(&mut partial, &format!("{TOOL_OPEN}\n<function=weather>"));
    let reason = partial.finish("length").expect("finish length");
    assert_eq!(reason, "length");
    assert!(partial.calls.is_empty());

    for invalid in [
        "<function=other></function>",
        "<function=weather></function>",
        "{\"name\":\"other\",\"arguments\":{}}",
    ] {
        assert!(parse_call(invalid, &policy.allowed).is_err(), "{invalid}");
    }
}

#[test]
fn test_tool_parsing_boundaries() {
    let tok = tool_tokenizer();
    let policy = read_policy();
    let tick = "`";
    let call = format!("{TOOL_OPEN}<function=read></function>{TOOL_CLOSE}");
    for mode in ["inline", "partial", "nested", "think", "quoted"] {
        let sink = Arc::new(Mutex::new(String::new()));
        let mut output = new_tool_output(&tok, &policy, sink);
        let mut reason = "stop";
        match mode {
            "inline" => feed(&mut output, &format!("Checking now. {call}")),
            "partial" => {
                feed(&mut output, &format!("{call}\n<tool_ca"));
                reason = "length";
            }
            "nested" => feed(
                &mut output,
                "<tool_call><function=read><parameter=text>show </tool_call> here</parameter></function></tool_call>",
            ),
            "think" => {
                let think = tok.special_id("<think>").expect("think") as i64;
                let think_end = tok.special_id("</think>").expect("think end") as i64;
                output.accept(think).expect("think");
                feed(&mut output, &call);
                output.accept(think_end).expect("think end");
            }
            "quoted" => {
                feed(&mut output, &format!("Example: {tick}"));
                let open = tok.special_id(TOOL_OPEN).expect("open") as i64;
                let close = tok.special_id(TOOL_CLOSE).expect("close") as i64;
                output.accept(open).expect("open");
                feed(&mut output, "<function=read></function>");
                output.accept(close).expect("close");
                feed(&mut output, tick);
            }
            _ => unreachable!(),
        }
        let finish = output.finish(reason).expect("finish");
        let want = match mode {
            "inline" | "nested" => "tool_calls",
            "partial" => "length",
            _ => "stop",
        };
        assert_eq!(finish, want, "mode {mode}");
        assert_eq!(
            !output.calls.is_empty(),
            want == "tool_calls",
            "mode {mode}"
        );
    }

    let mut properties = BTreeMap::new();
    properties.insert("count".to_string(), property(Some("\"integer\""), 0));
    properties.insert("id".to_string(), property(Some("[\"string\",\"null\"]"), 0));
    let mut allowed = BTreeMap::new();
    allowed.insert(
        "read".to_string(),
        ToolSchema {
            properties,
            required: Vec::new(),
        },
    );
    assert!(parse_call(
        "<function=read><parameter=count>wrong</parameter><parameter=id>123</parameter></function>",
        &allowed
    )
    .is_err());
    let call = parse_call(
        "<function=read><parameter=id>123</parameter></function>",
        &allowed,
    )
    .expect("id string");
    assert_eq!(call.arguments, "{\"id\":\"123\"}");
    let mut invalid_utf8 = b"<function=read><parameter=id>hi".to_vec();
    invalid_utf8.extend_from_slice(&[0xe9, 0xb9]);
    invalid_utf8.extend_from_slice(b"!</parameter></function>");
    let call = parse_call(&invalid_utf8, &allowed).expect("sanitized utf8");
    assert_eq!(call.arguments, "{\"id\":\"hi\u{fffd}!\"}");
}

#[test]
fn test_tool_incomplete_and_single() {
    let tok = tool_tokenizer();
    let policy = read_policy();
    let sink = Arc::new(Mutex::new(String::new()));
    let mut output = new_tool_output(&tok, &policy, sink);
    feed(&mut output, &format!("{TOOL_OPEN}<function=read>"));
    assert_eq!(
        output
            .finish("stop")
            .expect_err("incomplete tool call")
            .to_string(),
        "model returned an incomplete tool call"
    );

    let mut single_policy = read_policy();
    single_policy.single = true;
    let sink = Arc::new(Mutex::new(String::new()));
    let mut output = new_tool_output(&tok, &single_policy, sink);
    let call = format!("{TOOL_OPEN}<function=read></function>{TOOL_CLOSE}");
    let mut stopped = false;
    for byte in call.bytes() {
        stopped = output.accept(i64::from(byte)).expect("accept");
        if stopped {
            break;
        }
    }
    assert!(stopped, "single policy should stop after one call");
    assert_eq!(output.calls.len(), 1);
    assert_eq!(output.finish("stop").expect("finish"), "tool_calls");
}

#[test]
fn test_inkling_native_blocks() {
    let tok = inkling_native_tokenizer();
    let reason = Arc::new(Mutex::new(String::new()));
    let content = Arc::new(Mutex::new(String::new()));
    let reason_sink = Arc::clone(&reason);
    let content_sink = Arc::clone(&content);
    let mut policy = ToolPolicy::default();
    policy
        .allowed
        .insert("run".to_string(), ToolSchema::default());
    let mut output = InklingOutput::new(
        &tok,
        false,
        Vec::new(),
        "",
        &policy,
        Box::new(move |text, thinking| {
            if thinking {
                reason_sink.lock().unwrap().push_str(text);
            } else {
                content_sink.lock().unwrap().push_str(text);
            }
            Ok(())
        }),
    );
    let parts = [
        "<|message_model|>",
        "<|content_thinking|>",
        "why",
        "<|end_message|>",
        "<|message_model|>",
        "<|content_text|>",
        "yes",
        "<|end_message|>",
        "<|message_model|>",
        "run",
        "<|content_invoke_tool_json|>",
        "{\"name\":\"run\",\"args\":{\"x\":\"",
        "<|end_message|>",
        "\"}}",
        "<|end_message|>",
    ];
    for part in parts {
        if let Some(id) = tok.special_id(part) {
            output.accept(id as i64).expect("control token");
        } else {
            feed_inkling(&mut output, part);
        }
    }
    let finish = output.finish("stop").expect("finish");
    assert_eq!(finish, "tool_calls");
    assert_eq!(output.calls().len(), 1);
    assert_eq!(reason.lock().unwrap().as_str(), "why");
    assert_eq!(content.lock().unwrap().as_str(), "yes");
    assert_eq!(output.calls()[0].function.name, "run");
    assert_eq!(
        output.calls()[0].function.arguments,
        "{\"x\":\"\\u003c|end_message|\\u003e\"}"
    );
}

#[test]
fn test_inkling_header_mismatch_and_forced_completion() {
    let tok = inkling_native_tokenizer();
    let policy = read_policy();
    let mut policy_run = policy.clone();
    policy_run.allowed.clear();
    policy_run
        .allowed
        .insert("run".to_string(), ToolSchema::default());
    let mut output = InklingOutput::new(
        &tok,
        false,
        Vec::new(),
        "",
        &policy_run,
        Box::new(|_, _| Ok(())),
    );
    let model = tok.special_id("<|message_model|>").expect("model") as i64;
    let invoke = tok
        .special_id("<|content_invoke_tool_json|>")
        .expect("invoke") as i64;
    let end = tok.special_id("<|end_message|>").expect("end") as i64;
    output.accept(model).expect("model");
    feed_inkling(&mut output, "other");
    output.accept(invoke).expect("invoke");
    feed_inkling(&mut output, "{\"name\":\"run\",\"args\":{}}");
    assert_eq!(
        output.accept(end).expect_err("mismatch").to_string(),
        "Inkling tool header mismatch"
    );

    let tok = inkling_tokenizer();
    assert!(tok.inkling());
    let mut forced_policy = ToolPolicy::default();
    forced_policy
        .allowed
        .insert("run".to_string(), ToolSchema::default());
    forced_policy.forced = "<function=".to_string() + "run>\n";
    let sink = Arc::new(Mutex::new(String::new()));
    let sink_clone = Arc::clone(&sink);
    let mut output = CompletionOutput::new(
        &tok,
        false,
        Vec::new(),
        "completion",
        &forced_policy,
        &forced_policy.forced,
        Box::new(move |text, _| {
            sink_clone.lock().unwrap().push_str(text);
            Ok(())
        }),
    );
    for byte in b"{\"x\":1}}" {
        output.accept(i64::from(*byte)).expect("accept");
    }
    let end = tok.special_id("<|end_message|>").expect("end") as i64;
    output.accept(end).expect("end message");
    let finish = output.finish("stop").expect("finish");
    assert_eq!(finish, "tool_calls");
    let calls = output.into_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call_completion_0");
    assert_eq!(calls[0].function.name, "run");
    assert_eq!(calls[0].function.arguments, "{\"x\":1}");
}

#[test]
fn test_token_output_buffers_utf8_and_stop() {
    let tok = test_tokenizer();
    let output_text = Arc::new(Mutex::new(String::new()));
    let sink = Arc::clone(&output_text);
    let mut output = TokenOutput::new(
        &tok,
        false,
        vec!["END".to_string()],
        Box::new(move |text, _| {
            sink.lock().unwrap().push_str(text);
            Ok(())
        }),
    );
    let input = "你好END extra".as_bytes();
    for (index, byte) in input.iter().enumerate() {
        let stop = output.accept(i64::from(*byte)).expect("accept");
        if stop {
            assert_eq!(index, "你好END".len() - 1);
            break;
        }
    }
    assert_eq!(output_text.lock().unwrap().as_str(), "你好");
}

#[test]
fn test_token_output_thinking_stop_and_utf8() {
    let tok = test_tokenizer();
    let sink = Arc::new(Mutex::new(Vec::<(String, bool)>::new()));
    let sink_emit = Arc::clone(&sink);
    let mut output = TokenOutput::new(
        &tok,
        true,
        vec!["END".to_string()],
        Box::new(move |text, thinking| {
            sink_emit.lock().unwrap().push((text.to_string(), thinking));
            Ok(())
        }),
    );
    for byte in b"abcEND" {
        assert!(!output.accept(i64::from(*byte)).expect("thinking token"));
    }
    assert!(!output.flush(true).expect("final flush"));
    let emitted = sink.lock().unwrap().clone();
    assert_eq!(
        emitted
            .iter()
            .map(|(text, _)| text.as_str())
            .collect::<String>(),
        "abcEND"
    );
    assert!(emitted.iter().all(|(_, thinking)| *thinking));

    let stop_policy = Arc::new(Mutex::new(String::new()));
    let sink2 = Arc::clone(&stop_policy);
    let mut output = TokenOutput::new(
        &tok,
        true,
        vec!["END".to_string()],
        Box::new(move |text, _| {
            sink2.lock().unwrap().push_str(text);
            Ok(())
        }),
    );
    let think_end = tok.special_id("</think>").expect("think end") as i64;
    output.accept(think_end).expect("think end");
    let mut stopped = false;
    for byte in b"xEND" {
        stopped = output.accept(i64::from(*byte)).expect("accept");
        if stopped {
            break;
        }
    }
    assert!(stopped);
    assert_eq!(stop_policy.lock().unwrap().as_str(), "x");

    let invalid = Arc::new(Mutex::new(String::new()));
    let invalid_sink = Arc::clone(&invalid);
    let mut output = TokenOutput::new(
        &tok,
        false,
        Vec::new(),
        Box::new(move |text, _| {
            invalid_sink.lock().unwrap().push_str(text);
            Ok(())
        }),
    );
    output.accept(0xff).expect("invalid byte token");
    output.accept(i64::from(b'a')).expect("ascii");
    assert_eq!(invalid.lock().unwrap().as_str(), "\u{fffd}a");

    let partial = Arc::new(Mutex::new(String::new()));
    let partial_sink = Arc::clone(&partial);
    let mut output = TokenOutput::new(
        &tok,
        false,
        Vec::new(),
        Box::new(move |text, _| {
            partial_sink.lock().unwrap().push_str(text);
            Ok(())
        }),
    );
    output.accept(0xe4).expect("lead byte");
    output.accept(0xb8).expect("continuation");
    assert_eq!(partial.lock().unwrap().as_str(), "");
    output.flush(true).expect("final flush");
    assert_eq!(partial.lock().unwrap().as_str(), "\u{fffd}");
}

#[test]
fn test_completion_output_qwen_forced_and_stops() {
    let tok = tool_tokenizer();
    let mut policy = weather_policy();
    policy.forced = "<function=weather>\n".to_string();
    let sink = Arc::new(Mutex::new(String::new()));
    let sink_clone = Arc::clone(&sink);
    let mut output = CompletionOutput::new(
        &tok,
        false,
        vec!["STOP".to_string()],
        "completion",
        &policy,
        &policy.forced,
        Box::new(move |text, _| {
            sink_clone.lock().unwrap().push_str(text);
            Ok(())
        }),
    );
    feed_bytes(
        &mut output,
        "<parameter=city>\nParis\n</parameter>\n</function>",
    );
    let close = tok.special_id(TOOL_CLOSE).expect("close") as i64;
    output.accept(close).expect("close");
    let finish = output.finish("stop").expect("finish");
    assert_eq!(finish, "tool_calls");
    let calls = output.into_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call_completion_0");
    assert_eq!(calls[0].function.arguments, "{\"city\":\"Paris\"}");
    assert_eq!(sink.lock().unwrap().as_str(), "");
}

fn feed_bytes(output: &mut CompletionOutput<'_>, text: &str) {
    for byte in text.bytes() {
        let stop = output
            .accept(i64::from(byte))
            .unwrap_or_else(|err| panic!("unexpected error: {err}"));
        assert!(!stop);
    }
}

#[test]
fn test_canonical_arguments_and_validation() {
    assert_eq!(
        canonical_arguments("{\"b\": 1, \"a\": \"x<y>&z\"}").expect("canonical"),
        "{\"a\":\"x\\u003cy\\u003e\\u0026z\",\"b\":1}"
    );
    assert!(canonical_arguments("[]").is_err());
    assert!(canonical_arguments("null").is_err());
    assert!(canonical_arguments("{\"\":1}").is_err());
    assert!(canonical_arguments("{\"a<b\":1}").is_err());
    assert_eq!(inkling_prefix("run"), "{\"name\":\"run\",\"args\":");

    let mut req: ChatRequest = serde_json::from_str(
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"properties":{"s":{"type":"string"},"u":{},"i":{"type":"integer"},"n":{"type":["number","null"]}},"required":["s"]}}}],"parallel_tool_calls":false}"#,
    )
    .expect("request");
    validate_tools(&mut req).expect("validate");
    assert!(req.policy.single);
    let schema = req.policy.allowed.get("f").expect("allowed");
    assert_eq!(schema.required, vec!["s".to_string()]);
    assert_eq!(schema.properties["s"].mask, TYPE_STRING);
    assert_eq!(schema.properties["u"].mask, TYPE_ANY);
    assert_eq!(schema.properties["i"].mask, TYPE_INTEGER);
    assert_eq!(schema.properties["n"].mask, TYPE_NUMBER | TYPE_NULL);

    for (body, message) in [
        (
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","strict":true}}]}"#,
            "strict tool schemas are unsupported",
        ),
        (
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"f"}}]}"#,
            "tools must define uniquely named functions",
        ),
        (
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"bad name"}}]}"#,
            "tools must define uniquely named functions",
        ),
        (
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":"bogus"}"#,
            "invalid tool_choice",
        ),
        (
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"function","function":{"name":"bad name"}}}"#,
            "invalid named tool_choice",
        ),
        (
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"function","function":{"name":"f"},"extra":1}}"#,
            "invalid named tool_choice",
        ),
        (
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}"#,
            "tool_choice requires a declared function",
        ),
        (
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":[]}}]}"#,
            "invalid schema for \"f\"",
        ),
        (
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"properties":{"x":5}}}}]}"#,
            "invalid schema for \"f\"",
        ),
    ] {
        let mut req: ChatRequest = serde_json::from_str(body).expect("request json");
        assert_eq!(validate_tools(&mut req).expect_err(body), message, "{body}");
    }
}

#[test]
fn parameters_null_rendering_and_non_string_json_name() {
    let tok = base_tokenizer(&[(TOOL_OPEN, 3), (TOOL_CLOSE, 3)], false);
    let mut with_null: ChatRequest = serde_json::from_str(
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":null}}]}"#,
    )
    .expect("parse null parameters");
    with_null.validate("m").expect("validate null parameters");
    let qwen_null = render_prompt(&tok, &mut with_null);
    assert!(qwen_null.contains(r#","parameters":null"#), "{qwen_null}");

    let inkling_null_out = std::cell::RefCell::new(String::new());
    polystrata_rs::inkling::inkling_prompt(
        &with_null,
        |t| inkling_null_out.borrow_mut().push_str(t),
        |c| inkling_null_out.borrow_mut().push_str(c),
        |_| {},
    )
    .expect("inkling null prompt");
    let inkling_null_out = inkling_null_out.into_inner();
    assert!(
        inkling_null_out.contains(r#""parameters":null"#),
        "{inkling_null_out}"
    );

    let mut omitted: ChatRequest = serde_json::from_str(
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f"}}]}"#,
    )
    .expect("parse omitted parameters");
    omitted.validate("m").expect("validate omitted parameters");
    let qwen_omitted = render_prompt(&tok, &mut omitted);
    assert!(!qwen_omitted.contains("parameters"), "{qwen_omitted}");

    let inkling_omitted_out = std::cell::RefCell::new(String::new());
    polystrata_rs::inkling::inkling_prompt(
        &omitted,
        |t| inkling_omitted_out.borrow_mut().push_str(t),
        |c| inkling_omitted_out.borrow_mut().push_str(c),
        |_| {},
    )
    .expect("inkling omitted prompt");
    let inkling_omitted_out = inkling_omitted_out.into_inner();
    assert!(
        inkling_omitted_out.contains(r#""parameters":{}"#),
        "{inkling_omitted_out}"
    );

    let allowed = BTreeMap::from([("f".to_string(), ToolSchema::default())]);
    let err = parse_call(r#"{"name":123,"arguments":{}}"#, &allowed).unwrap_err();
    assert_eq!(err.to_string(), "model returned a malformed tool call");
}
