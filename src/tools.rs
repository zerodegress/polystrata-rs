use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::Value;

use crate::error::AppError;
use crate::tokenizer::Tokenizer;
use crate::types::{ChatMessage, ChatRequest, FunctionCall, ToolCall, ToolDefinition};

pub const TOOL_OPEN: &str = "<tool_call>";
pub const TOOL_CLOSE: &str = "</tool_call>";

pub const TYPE_ANY: u8 = 1;
pub const TYPE_STRING: u8 = 2;
pub const TYPE_ARRAY: u8 = 4;
pub const TYPE_OBJECT: u8 = 8;
pub const TYPE_BOOLEAN: u8 = 16;
pub const TYPE_NULL: u8 = 32;
pub const TYPE_NUMBER: u8 = 64;
pub const TYPE_INTEGER: u8 = 128;

pub type EmitCallback<'a> = Box<dyn FnMut(&str, bool) -> Result<(), AppError> + Send + 'a>;

#[derive(Debug, Clone, Default)]
pub struct ToolPolicy {
    pub allowed: BTreeMap<String, ToolSchema>,
    pub forced: String,
    pub single: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ToolSchema {
    pub properties: BTreeMap<String, ToolProperty>,
    pub required: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ToolProperty {
    pub r#type: Option<Box<RawValue>>,
    pub mask: u8,
}

pub fn valid_function_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NamedToolChoice {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    function: Option<NamedToolChoiceFunction>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NamedToolChoiceFunction {
    #[serde(default)]
    name: String,
}

pub fn validate_tools(request: &mut ChatRequest) -> Result<(), String> {
    let mut choice = "auto".to_string();
    let mut named = String::new();
    if let Some(raw) = request.tool_choice.as_deref() {
        if raw.get() != "null" {
            match serde_json::from_str::<Value>(raw.get()) {
                Ok(Value::String(selected)) => choice = selected,
                Ok(Value::Null) => {}
                _ => {
                    let selected = serde_json::from_str::<NamedToolChoice>(raw.get())
                        .map_err(|_| "invalid named tool_choice".to_string())?;
                    let function = selected
                        .function
                        .ok_or_else(|| "invalid named tool_choice".to_string())?;
                    if selected.kind != "function" || !valid_function_name(&function.name) {
                        return Err("invalid named tool_choice".to_string());
                    }
                    named = function.name;
                    choice = "required".to_string();
                }
            }
        }
    }
    if choice != "required" && choice != "auto" && choice != "none" {
        return Err("invalid tool_choice".to_string());
    }
    let mut policy = ToolPolicy {
        allowed: BTreeMap::new(),
        forced: String::new(),
        single: request.parallel_tools == Some(false),
    };
    let mut seen = BTreeSet::new();
    for tool in &request.tools {
        let function = &tool.function;
        if tool.kind != "function"
            || !valid_function_name(&function.name)
            || !seen.insert(function.name.clone())
        {
            return Err("tools must define uniquely named functions".to_string());
        }
        if function.strict {
            return Err("strict tool schemas are unsupported".to_string());
        }
        let mut schema = match &function.parameters {
            Some(parameters) if !parameters.get().is_empty() => {
                parse_tool_schema(parameters.get(), &function.name)?
            }
            _ => ToolSchema::default(),
        };
        for property in schema.properties.values_mut() {
            property.mask = parse_type_mask_raw(property.r#type.as_deref());
        }
        if choice != "none" && (named.is_empty() || named == function.name) {
            policy.allowed.insert(function.name.clone(), schema);
        }
    }
    if choice == "required" {
        if policy.allowed.is_empty() {
            return Err("tool_choice requires a declared function".to_string());
        }
        policy.forced = "<function=".to_string();
        if policy.allowed.len() == 1 {
            if let Some(name) = policy.allowed.keys().next() {
                policy.forced.push_str(name);
                policy.forced.push_str(">\n");
            }
        }
    }
    request.policy = policy;
    order_tool_results(&mut request.messages)
}

fn parse_tool_schema(raw: &str, name: &str) -> Result<ToolSchema, String> {
    let invalid = || format!("invalid schema for {name:?}");
    let value: Value = serde_json::from_str(raw).map_err(|_| invalid())?;
    let object = match value {
        Value::Null => return Ok(ToolSchema::default()),
        Value::Object(object) => object,
        _ => return Err(invalid()),
    };
    let mut schema = ToolSchema::default();
    if let Some(properties) = object.get("properties") {
        match properties {
            Value::Null => {}
            Value::Object(map) => {
                for (key, value) in map {
                    let mut property = ToolProperty::default();
                    match value {
                        Value::Null => {}
                        Value::Object(fields) => {
                            if let Some(kind) = fields.get("type") {
                                property.r#type = Some(
                                    serde_json::value::to_raw_value(kind).map_err(|_| invalid())?,
                                );
                            }
                        }
                        _ => return Err(invalid()),
                    }
                    schema.properties.insert(key.clone(), property);
                }
            }
            _ => return Err(invalid()),
        }
    }
    if let Some(required) = object.get("required") {
        match required {
            Value::Null => {}
            Value::Array(items) => {
                for item in items {
                    match item {
                        Value::String(item) => schema.required.push(item.clone()),
                        Value::Null => schema.required.push(String::new()),
                        _ => return Err(invalid()),
                    }
                }
            }
            _ => return Err(invalid()),
        }
    }
    Ok(schema)
}

fn parse_type_mask_raw(raw: Option<&RawValue>) -> u8 {
    match raw {
        None => TYPE_ANY,
        Some(raw) => parse_type_mask_str(raw.get()),
    }
}

fn parse_type_mask_str(raw: &str) -> u8 {
    let Ok(value) = serde_json::from_str::<Value>(raw) else {
        return 0;
    };
    match value {
        Value::String(one) => type_bit(&one),
        Value::Array(items) => {
            let mut mask = 0;
            for item in items {
                match item {
                    Value::String(one) => mask |= type_bit(&one),
                    Value::Null => {}
                    _ => return 0,
                }
            }
            mask
        }
        _ => 0,
    }
}

fn type_bit(name: &str) -> u8 {
    match name {
        "string" => TYPE_STRING,
        "array" => TYPE_ARRAY,
        "object" => TYPE_OBJECT,
        "boolean" => TYPE_BOOLEAN,
        "null" => TYPE_NULL,
        "number" => TYPE_NUMBER,
        "integer" => TYPE_INTEGER,
        _ => 0,
    }
}

pub fn matches_type(raw: Option<&str>, mask: u8, value: &str) -> bool {
    let mut mask = mask;
    if mask == 0 {
        match raw {
            None => return true,
            Some(raw) => mask = parse_type_mask_str(raw),
        }
    }
    if mask & TYPE_ANY != 0 {
        return true;
    }
    match value.as_bytes().first().copied().unwrap_or(0) {
        b'"' => mask & TYPE_STRING != 0,
        b'[' => mask & TYPE_ARRAY != 0,
        b'{' => mask & TYPE_OBJECT != 0,
        b't' | b'f' => mask & TYPE_BOOLEAN != 0,
        b'n' => mask & TYPE_NULL != 0,
        _ => {
            if mask & TYPE_NUMBER != 0 {
                return true;
            }
            value.parse::<i64>().is_ok() && mask & TYPE_INTEGER != 0
        }
    }
}

fn parse_arguments(raw: &str) -> Result<BTreeMap<String, String>, AppError> {
    let parsed: BTreeMap<String, Box<RawValue>> = serde_json::from_str(raw)
        .map_err(|_| AppError::other("tool arguments must be a JSON object"))?;
    let mut args = BTreeMap::new();
    for (key, value) in parsed {
        if key.is_empty() || key.contains(['<', '>', '\r', '\n']) {
            return Err(AppError::other("invalid tool argument name"));
        }
        args.insert(key, value.get().to_string());
    }
    Ok(args)
}

pub fn canonical_arguments(raw: &str) -> Result<String, AppError> {
    let args = parse_arguments(raw)?;
    Ok(canonical_object(&args))
}

fn canonical_object(args: &BTreeMap<String, String>) -> String {
    let mut out = String::from("{");
    for (index, (key, value)) in args.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&go_json_string(key));
        out.push(':');
        out.push_str(&compact_raw_json(value));
    }
    out.push('}');
    out
}

fn parse_arguments_map_ignored(raw: &str) -> BTreeMap<String, String> {
    parse_arguments(raw).unwrap_or_default()
}

fn go_json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(crate) fn go_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\u{7}' => out.push_str("\\a"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{b}' => out.push_str("\\v"),
            c if c.is_control() || c == '\u{2028}' || c == '\u{2029}' => {
                let code = c as u32;
                if code < 0x100 {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code <= 0xffff {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn compact_raw_json(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut index = 0;
    let mut in_string = false;
    while index < bytes.len() {
        let byte = bytes[index];
        if in_string {
            match byte {
                b'"' => {
                    in_string = false;
                    out.push('"');
                    index += 1;
                }
                b'\\' => {
                    out.push('\\');
                    index += 1;
                    if index < bytes.len() {
                        out.push(bytes[index] as char);
                        index += 1;
                    }
                }
                b'<' => {
                    out.push_str("\\u003c");
                    index += 1;
                }
                b'>' => {
                    out.push_str("\\u003e");
                    index += 1;
                }
                b'&' => {
                    out.push_str("\\u0026");
                    index += 1;
                }
                0xe2 if index + 2 < bytes.len()
                    && bytes[index + 1] == 0x80
                    && (bytes[index + 2] == 0xa8 || bytes[index + 2] == 0xa9) =>
                {
                    if bytes[index + 2] == 0xa8 {
                        out.push_str("\\u2028");
                    } else {
                        out.push_str("\\u2029");
                    }
                    index += 3;
                }
                _ => {
                    let ch = raw[index..].chars().next().unwrap_or('\0');
                    out.push(ch);
                    index += ch.len_utf8();
                }
            }
        } else {
            match byte {
                b'"' => {
                    in_string = true;
                    out.push('"');
                    index += 1;
                }
                b' ' | b'\t' | b'\n' | b'\r' => index += 1,
                _ => {
                    let ch = raw[index..].chars().next().unwrap_or('\0');
                    out.push(ch);
                    index += ch.len_utf8();
                }
            }
        }
    }
    out
}

pub fn order_tool_results(messages: &mut [ChatMessage]) -> Result<(), String> {
    let mut index = 0;
    while index < messages.len() {
        let message = &messages[index];
        if message.role == "tool" || !message.tool_call_id.is_empty() {
            return Err("unexpected tool result".to_string());
        }
        let count = message.tool_calls.len();
        if count == 0 {
            index += 1;
            continue;
        }
        if message.role != "assistant" || messages.len() - index - 1 < count {
            return Err("assistant tool calls require matching results".to_string());
        }
        let calls = message.tool_calls.clone();
        let result_start = index + 1;
        let mut by_id = BTreeMap::new();
        for result in &messages[result_start..result_start + count] {
            if result.role != "tool"
                || result.tool_call_id.is_empty()
                || !result.tool_calls.is_empty()
                || !result.reasoning.is_empty()
            {
                return Err("expected tool results with tool_call_id".to_string());
            }
            by_id.insert(result.tool_call_id.clone(), result.clone());
        }
        for (offset, call) in calls.iter().enumerate() {
            let result = by_id
                .remove(&call.id)
                .ok_or_else(|| "invalid tool call or unmatched tool_call_id".to_string())?;
            if call.kind != "function" || !valid_function_name(&call.function.name) {
                return Err("invalid tool call or unmatched tool_call_id".to_string());
            }
            parse_arguments(&call.function.arguments).map_err(|err| err.to_string())?;
            messages[result_start + offset] = result;
        }
        index += count + 1;
    }
    Ok(())
}

pub fn render_tools(
    request: &ChatRequest,
    text: &mut dyn FnMut(&str),
    special: &mut dyn FnMut(&str),
) {
    if request.policy.allowed.is_empty() {
        return;
    }
    text("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for tool in &request.tools {
        if request.policy.allowed.contains_key(&tool.function.name) {
            let mut raw = serialize_tool_definition(tool);
            raw.push('\n');
            text(&raw);
        }
    }
    text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    special(TOOL_OPEN);
    text("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    special(TOOL_CLOSE);
    if request.policy.single {
        text("\nCall at most one function.");
    }
}

fn serialize_tool_definition(tool: &ToolDefinition) -> String {
    let function = &tool.function;
    let mut out = String::from("{\"type\":");
    out.push_str(&go_json_string(&tool.kind));
    out.push_str(",\"function\":{\"name\":");
    out.push_str(&go_json_string(&function.name));
    if !function.description.is_empty() {
        out.push_str(",\"description\":");
        out.push_str(&go_json_string(&function.description));
    }
    if let Some(parameters) = &function.parameters {
        if !parameters.get().is_empty() {
            out.push_str(",\"parameters\":");
            out.push_str(&compact_raw_json(parameters.get()));
        }
    }
    if function.strict {
        out.push_str(",\"strict\":true");
    }
    out.push_str("}}");
    out
}

pub fn render_function_call(
    call: &ToolCall,
    text: &mut dyn FnMut(&str),
    special: &mut dyn FnMut(&str),
) {
    let args = parse_arguments_map_ignored(&call.function.arguments);
    special(TOOL_OPEN);
    let mut header = String::from("\n<function=");
    header.push_str(&call.function.name);
    header.push_str(">\n");
    text(&header);
    for (key, raw) in args {
        let mut value = raw;
        if value.starts_with('"') {
            if let Ok(decoded) = serde_json::from_str::<String>(&value) {
                value = decoded;
            }
        }
        let mut chunk = String::from("<parameter=");
        chunk.push_str(&key);
        chunk.push_str(">\n");
        chunk.push_str(&value);
        chunk.push_str("\n</parameter>\n");
        text(&chunk);
    }
    text("</function>\n");
    special(TOOL_CLOSE);
}

pub fn inkling_prefix(name: &str) -> String {
    format!("{{\"name\":{},\"args\":", go_quote(name))
}

pub fn forced_inkling_name(policy: &ToolPolicy) -> String {
    if !policy.forced.is_empty() && policy.allowed.len() == 1 {
        policy.allowed.keys().next().cloned().unwrap_or_default()
    } else {
        String::new()
    }
}

fn malformed_tool_call(body: &str, reason: &str) -> AppError {
    let sample = if body.len() > 400 {
        format!(
            "{}...{}",
            String::from_utf8_lossy(&body.as_bytes()[..200]),
            String::from_utf8_lossy(&body.as_bytes()[body.len() - 200..])
        )
    } else {
        body.to_string()
    };
    tracing::warn!(reason, sample, "tool call rejected");
    AppError::other("model returned a malformed tool call")
}

fn cut_parameter(input: &str) -> Option<(&str, &str)> {
    const END: &str = "</parameter>";
    let mut start = 0usize;
    while start < input.len() {
        let offset = input[start..].find(END)?;
        let index = start + offset;
        start = index + END.len();
        let rest = input[start..].trim();
        if rest.is_empty() || rest.starts_with("<parameter=") {
            return Some((&input[..index], rest));
        }
    }
    None
}

fn lookup_case_insensitive<'a>(
    map: &'a BTreeMap<String, Box<RawValue>>,
    field: &str,
) -> Option<&'a str> {
    let mut found = None;
    for (key, value) in map {
        if key.eq_ignore_ascii_case(field) {
            if key == field {
                return Some(value.get());
            }
            found = Some(value.get());
        }
    }
    found
}

fn json_field_string(
    map: &BTreeMap<String, Box<RawValue>>,
    field: &str,
) -> Result<String, AppError> {
    let Some(raw) = lookup_case_insensitive(map, field) else {
        return Ok(String::new());
    };
    if raw == "null" {
        return Ok(String::new());
    }
    serde_json::from_str::<String>(raw)
        .map_err(|err| AppError::other(format!("invalid JSON: {err}")))
}

pub fn parse_call(
    body: impl AsRef<[u8]>,
    allowed: &BTreeMap<String, ToolSchema>,
) -> Result<FunctionCall, AppError> {
    let cleaned = to_valid_utf8_go(body.as_ref());
    let body = cleaned.trim();
    let (name, args) = if body.starts_with('{') {
        let parsed: BTreeMap<String, Box<RawValue>> = serde_json::from_str(body)
            .map_err(|err| malformed_tool_call(body, &format!("invalid JSON: {err}")))?;
        let name = json_field_string(&parsed, "name")
            .map_err(|err| malformed_tool_call(body, &err.to_string()))?;
        let raw_arguments = lookup_case_insensitive(&parsed, "arguments").unwrap_or("");
        let args = parse_arguments(raw_arguments)?;
        (name, args)
    } else {
        let rest = body
            .strip_prefix("<function=")
            .ok_or_else(|| malformed_tool_call(body, "missing <function= prefix"))?;
        let (name, rest) = rest
            .split_once('>')
            .ok_or_else(|| malformed_tool_call(body, "missing > after function name"))?;
        let mut rest = rest
            .strip_suffix("</function>")
            .ok_or_else(|| malformed_tool_call(body, "missing </function> suffix"))?;
        let mut args = BTreeMap::new();
        loop {
            rest = rest.trim();
            if rest.is_empty() {
                break;
            }
            let param = rest
                .strip_prefix("<parameter=")
                .ok_or_else(|| malformed_tool_call(body, "expected <parameter= tag"))?;
            let Some((key, after_key)) = param.split_once('>') else {
                return Err(malformed_tool_call(
                    body,
                    "invalid or duplicate parameter name",
                ));
            };
            if key.is_empty() || key.contains(['<', '\r', '\n']) || args.contains_key(key) {
                return Err(malformed_tool_call(
                    body,
                    "invalid or duplicate parameter name",
                ));
            }
            let Some((value, next)) = cut_parameter(after_key) else {
                return Err(malformed_tool_call(
                    body,
                    "missing </parameter> closing tag",
                ));
            };
            rest = next;
            let value = value.strip_prefix('\n').unwrap_or(value);
            let value = value.strip_suffix('\n').unwrap_or(value);
            let property = allowed
                .get(name)
                .and_then(|schema| schema.properties.get(key));
            let (raw_type, mut mask) = match property {
                Some(property) => (
                    property.r#type.as_deref().map(|raw| raw.get()),
                    property.mask,
                ),
                None => (None, 0),
            };
            if mask == 0 {
                if let Some(raw) = raw_type {
                    if !raw.is_empty() {
                        mask = parse_type_mask_str(raw);
                    }
                }
            }
            let is_valid_json = serde_json::from_str::<Box<RawValue>>(value).is_ok();
            let encoded = if (raw_type.is_some_and(|raw| !raw.is_empty())
                && mask & TYPE_STRING != 0)
                || !is_valid_json
            {
                go_json_string(value)
            } else {
                value.to_string()
            };
            args.insert(key.to_string(), encoded);
        }
        (name.to_string(), args)
    };
    validate_function(&name, &args, allowed)
}

pub fn validate_function(
    name: &str,
    args: &BTreeMap<String, String>,
    allowed: &BTreeMap<String, ToolSchema>,
) -> Result<FunctionCall, AppError> {
    let schema = allowed
        .get(name)
        .ok_or_else(|| AppError::other("model called an unavailable function"))?;
    for key in &schema.required {
        if !args.contains_key(key) {
            return Err(AppError::other(format!("missing tool argument {key:?}")));
        }
    }
    for (key, value) in args {
        let property = schema.properties.get(key);
        let (raw_type, mask) = match property {
            Some(property) => (
                property.r#type.as_deref().map(|raw| raw.get()),
                property.mask,
            ),
            None => (None, 0),
        };
        if !matches_type(raw_type, mask, value) {
            return Err(AppError::other(format!(
                "invalid type for tool argument {key:?}"
            )));
        }
    }
    Ok(FunctionCall {
        name: name.to_string(),
        arguments: canonical_object(args),
    })
}

fn to_valid_utf8_go(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(text) => text.to_string(),
        Err(_) => {
            let mut out = String::with_capacity(bytes.len());
            let mut index = 0usize;
            while index < bytes.len() {
                match std::str::from_utf8(&bytes[index..]) {
                    Ok(text) => {
                        out.push_str(text);
                        break;
                    }
                    Err(err) => {
                        let valid = err.valid_up_to();
                        if valid > 0 {
                            if let Ok(text) = std::str::from_utf8(&bytes[index..index + valid]) {
                                out.push_str(text);
                            }
                            index += valid;
                        }
                        out.push('\u{FFFD}');
                        let Some(size) = err.error_len() else {
                            break;
                        };
                        index += size;
                        while index < bytes.len() {
                            match std::str::from_utf8(&bytes[index..]) {
                                Ok(_) => break,
                                Err(next) => {
                                    if next.valid_up_to() > 0 {
                                        break;
                                    }
                                    match next.error_len() {
                                        Some(size) => index += size,
                                        None => index = bytes.len(),
                                    }
                                }
                            }
                        }
                    }
                }
            }
            out
        }
    }
}

fn in_json_string(bytes: &[u8]) -> bool {
    let mut quoted = false;
    let mut escaped = false;
    for &byte in bytes {
        if escaped {
            escaped = false;
        } else if quoted && byte == b'\\' {
            escaped = true;
        } else if byte == b'"' {
            quoted = !quoted;
        }
    }
    quoted
}

fn bytes_index(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn rune_start(byte: u8) -> bool {
    byte & 0xc0 != 0x80
}

fn full_rune(bytes: &[u8]) -> bool {
    match std::str::from_utf8(bytes) {
        Ok(_) => true,
        Err(err) => err.error_len().is_some(),
    }
}

pub struct TokenOutput<'a> {
    pub tok: &'a Tokenizer,
    pub thinking: bool,
    pub stopped: bool,
    pub stops: Vec<String>,
    pub stop_bytes: Vec<Vec<u8>>,
    pub pending: Vec<u8>,
    pub emit: EmitCallback<'a>,
}

impl<'a> TokenOutput<'a> {
    pub fn new(
        tok: &'a Tokenizer,
        thinking: bool,
        stops: Vec<String>,
        emit: EmitCallback<'a>,
    ) -> Self {
        Self {
            tok,
            thinking,
            stopped: false,
            stops,
            stop_bytes: Vec::new(),
            pending: Vec::new(),
            emit,
        }
    }

    pub fn accept(&mut self, id: i64) -> Result<bool, AppError> {
        let tok = self.tok;
        let count = tok.token_count() as i64;
        if id < 0 || id >= count {
            return Err(AppError::other(format!(
                "engine generated token {id} outside the vocabulary"
            )));
        }
        let controls = tok.controls();
        if id == controls.think || id == controls.content_thinking {
            let result = self.flush(true);
            self.thinking = true;
            return result;
        }
        if id == controls.think_end || id == controls.content_text {
            let result = self.flush(true);
            self.thinking = false;
            return result;
        }
        let token = id as usize;
        if token == tok.eos() || id == controls.im_end || id == controls.end_message {
            return self.flush(true);
        }
        if tok.is_control(token) {
            return Ok(false);
        }
        self.pending.extend_from_slice(tok.piece_bytes(token));
        self.flush(false)
    }

    pub fn flush(&mut self, final_flush: bool) -> Result<bool, AppError> {
        if self.stopped {
            return Ok(true);
        }
        if !self.stops.is_empty() && self.stop_bytes.is_empty() {
            self.stop_bytes = self
                .stops
                .iter()
                .map(|stop| stop.as_bytes().to_vec())
                .collect();
        }
        let mut end = self.pending.len();
        if !self.thinking {
            for stop in &self.stop_bytes {
                if let Some(index) = bytes_index(&self.pending, stop) {
                    end = end.min(index);
                    self.stopped = true;
                }
            }
            if !self.stopped && !final_flush {
                for stop in &self.stop_bytes {
                    let max_n = (stop.len().saturating_sub(1)).min(self.pending.len());
                    for n in (1..=max_n).rev() {
                        if self.pending.ends_with(&stop[..n]) {
                            end = end.min(self.pending.len() - n);
                            break;
                        }
                    }
                }
            }
        }
        if !final_flush && !self.stopped && end > 0 {
            let mut index = end as isize - 1;
            while index >= 0 && index >= end as isize - 3 {
                let position = index as usize;
                if rune_start(self.pending[position]) {
                    if !full_rune(&self.pending[position..end]) {
                        end = position;
                    }
                    break;
                }
                index -= 1;
            }
        }
        let out = if end > 0 {
            match std::str::from_utf8(&self.pending[..end]) {
                Ok(text) => text.to_string(),
                Err(_) => to_valid_utf8_go(&self.pending[..end]),
            }
        } else {
            String::new()
        };
        if self.stopped || end == self.pending.len() {
            self.pending.clear();
        } else if end > 0 {
            self.pending.copy_within(end.., 0);
            let length = self.pending.len() - end;
            self.pending.truncate(length);
        }
        if !out.is_empty() {
            let stopped = self.stopped;
            let thinking = self.thinking;
            (self.emit)(&out, thinking)?;
            return Ok(stopped);
        }
        Ok(self.stopped)
    }
}

pub struct ToolOutput<'a> {
    pub text: TokenOutput<'a>,
    pub policy: &'a ToolPolicy,
    pub prefix: String,
    pub calls: Vec<ToolCall>,
    pub pending: Vec<u8>,
    pub capturing: bool,
    pub body: Vec<u8>,
    pub inline: bool,
    pub line: [u8; 3],
    pub line_len: usize,
    pub fence: String,
}

impl<'a> ToolOutput<'a> {
    pub fn new(
        tok: &'a Tokenizer,
        thinking: bool,
        stops: Vec<String>,
        prefix: &str,
        policy: &'a ToolPolicy,
        emit: EmitCallback<'a>,
    ) -> Self {
        Self {
            text: TokenOutput::new(tok, thinking, stops, emit),
            policy,
            prefix: prefix.to_string(),
            calls: Vec::new(),
            pending: Vec::new(),
            capturing: false,
            body: Vec::new(),
            inline: false,
            line: [0; 3],
            line_len: 0,
            fence: String::new(),
        }
    }

    pub fn accept(&mut self, id: i64) -> Result<bool, AppError> {
        let tok = self.text.tok;
        let count = tok.token_count() as i64;
        if self.policy.allowed.is_empty() || self.text.thinking || id < 0 || id >= count {
            return self.text.accept(id);
        }
        let token = id as usize;
        let controls = tok.controls();
        if id == controls.tool_open {
            self.pending.extend_from_slice(TOOL_OPEN.as_bytes());
        } else if id == controls.tool_close {
            self.pending.extend_from_slice(TOOL_CLOSE.as_bytes());
        } else {
            if tok.is_control(token) {
                return self.text.accept(id);
            }
            self.pending.extend_from_slice(tok.piece_bytes(token));
        }
        self.drain_pending()
    }

    fn drain_pending(&mut self) -> Result<bool, AppError> {
        while !self.pending.is_empty() {
            if self.capturing {
                if let Some(index) = bytes_index(&self.pending, TOOL_CLOSE.as_bytes()) {
                    self.body.extend_from_slice(&self.pending[..index]);
                    self.pending.drain(..index + TOOL_CLOSE.len());
                    let body_text = String::from_utf8_lossy(&self.body);
                    let trimmed = body_text.trim();
                    let function_open = trimmed.starts_with("<function=");
                    let function_closed = trimmed.ends_with("</function>");
                    let json_open = trimmed.starts_with('{');
                    let json_closed = trimmed.ends_with('}');
                    if (function_open && !function_closed) || (json_open && !json_closed) {
                        self.body.extend_from_slice(TOOL_CLOSE.as_bytes());
                        continue;
                    }
                    let function = parse_call(self.body.as_slice(), &self.policy.allowed)?;
                    let id = format!("call_{}_{}", self.prefix, self.calls.len());
                    self.calls.push(ToolCall {
                        id,
                        kind: "function".to_string(),
                        function,
                    });
                    self.body.clear();
                    self.capturing = false;
                    self.line_len = 0;
                    if self.policy.single {
                        self.pending.clear();
                        return Ok(true);
                    }
                    continue;
                }
                let full = self.pending.len().saturating_sub(TOOL_CLOSE.len() - 1);
                self.body.extend_from_slice(&self.pending[..full]);
                self.pending.drain(..full);
                break;
            }
            if !self.inline && self.fence.is_empty() {
                if self.pending.starts_with(TOOL_OPEN.as_bytes()) {
                    let stop = self.text.flush(true)?;
                    if stop {
                        return Ok(true);
                    }
                    self.pending.drain(..TOOL_OPEN.len());
                    self.capturing = true;
                    continue;
                }
                if self.pending.len() < TOOL_OPEN.len()
                    && TOOL_OPEN.as_bytes().starts_with(&self.pending)
                {
                    break;
                }
                if self.line_len == 3 {
                    if let Some(index) = self
                        .pending
                        .iter()
                        .position(|byte| matches!(byte, b'<' | b'\x60' | b'\n'))
                    {
                        if index > 0 {
                            self.text.pending.extend_from_slice(&self.pending[..index]);
                            self.pending.drain(..index);
                            continue;
                        }
                    }
                }
            }
            let byte = self.pending[0];
            self.pending.remove(0);
            if byte == b'\x60' && self.fence.is_empty() {
                self.inline = !self.inline;
            }
            if byte == b'\n' {
                self.inline = false;
                self.line_len = 0;
            } else if self.line_len < 3 && (self.line_len > 0 || (byte != b' ' && byte != b'\t')) {
                self.line[self.line_len] = byte;
                self.line_len += 1;
                if self.line_len == 3 && (self.line == [b'\x60'; 3] || self.line == [b'~'; 3]) {
                    let line = String::from_utf8_lossy(&self.line).into_owned();
                    if self.fence == line {
                        self.fence.clear();
                    } else if self.fence.is_empty() {
                        self.fence = line;
                    }
                }
            }
            self.text.pending.push(byte);
        }
        self.text.flush(false)
    }

    pub fn finish(&mut self, reason: &str) -> Result<String, AppError> {
        if reason == "length" && !self.calls.is_empty() && !self.pending.is_empty() {
            self.calls.clear();
            self.pending.clear();
        }
        if self.capturing {
            if reason != "length" {
                return Err(AppError::other("model returned an incomplete tool call"));
            }
            self.calls.clear();
        } else {
            self.text.pending.extend_from_slice(&self.pending);
        }
        self.text.flush(true)?;
        if self.calls.is_empty() {
            Ok(reason.to_string())
        } else {
            Ok("tool_calls".to_string())
        }
    }

    pub fn calls(&self) -> &[ToolCall] {
        &self.calls
    }

    pub fn into_calls(self) -> Vec<ToolCall> {
        self.calls
    }
}

pub struct InklingOutput<'a> {
    pub tool: ToolOutput<'a>,
    pub header: bool,
    pub name: Vec<u8>,
}

impl<'a> InklingOutput<'a> {
    pub fn new(
        tok: &'a Tokenizer,
        thinking: bool,
        stops: Vec<String>,
        prefix: &str,
        policy: &'a ToolPolicy,
        emit: EmitCallback<'a>,
    ) -> Self {
        Self {
            tool: ToolOutput::new(tok, thinking, stops, prefix, policy, emit),
            header: false,
            name: Vec::new(),
        }
    }

    pub fn accept(&mut self, id: i64) -> Result<bool, AppError> {
        let tok = self.tool.text.tok;
        let count = tok.token_count() as i64;
        if id < 0 || id >= count {
            return self.tool.text.accept(id);
        }
        let token = id as usize;
        let controls = tok.controls();
        if id == controls.end_message && self.tool.capturing {
            let cleaned = to_valid_utf8_go(&self.tool.body);
            let parsed: Result<BTreeMap<String, Box<RawValue>>, _> =
                serde_json::from_str(cleaned.trim());
            let parsed = match parsed {
                Ok(parsed) => parsed,
                Err(err) => {
                    if in_json_string(&self.tool.body) {
                        self.tool.body.extend_from_slice(b"<|end_message|>");
                        return Ok(false);
                    }
                    return Err(AppError::other(err.to_string()));
                }
            };
            let name = json_field_string(&parsed, "name")?;
            if !self.name.is_empty() && name.as_bytes() != self.name.as_slice() {
                return Err(AppError::other("Inkling tool header mismatch"));
            }
            let raw_args = lookup_case_insensitive(&parsed, "args").unwrap_or("");
            let args = parse_arguments(raw_args)?;
            let function = validate_function(&name, &args, &self.tool.policy.allowed)?;
            let call_id = format!("call_{}_{}", self.tool.prefix, self.tool.calls.len());
            self.tool.calls.push(ToolCall {
                id: call_id,
                kind: "function".to_string(),
                function,
            });
            self.tool.body.clear();
            self.name.clear();
            self.tool.capturing = false;
            return Ok(self.tool.policy.single);
        } else if self.tool.capturing {
            if tok.is_control(token) {
                return Err(AppError::other("unexpected control in Inkling tool call"));
            }
            self.tool.body.extend_from_slice(tok.piece_bytes(token));
            return Ok(false);
        } else if id == controls.message_model {
            self.header = true;
            self.name.clear();
            return self.tool.text.flush(true);
        } else if id == controls.invoke_tool_json {
            self.header = false;
            self.tool.capturing = true;
            return Ok(false);
        } else if self.header && !tok.is_control(token) {
            self.name.extend_from_slice(tok.piece_bytes(token));
            if self.name.len() > 512 {
                return Err(AppError::other("invalid Inkling message header"));
            }
            return Ok(false);
        }
        self.header = false;
        self.tool.text.accept(id)
    }

    pub fn finish(&mut self, reason: &str) -> Result<String, AppError> {
        self.tool.finish(reason)
    }

    pub fn calls(&self) -> &[ToolCall] {
        &self.tool.calls
    }

    pub fn into_calls(self) -> Vec<ToolCall> {
        self.tool.calls
    }
}

pub enum CompletionOutput<'a> {
    Qwen(ToolOutput<'a>),
    Inkling(InklingOutput<'a>),
}

impl<'a> CompletionOutput<'a> {
    pub fn new(
        tok: &'a Tokenizer,
        thinking: bool,
        stops: Vec<String>,
        prefix: &str,
        policy: &'a ToolPolicy,
        forced: &str,
        emit: EmitCallback<'a>,
    ) -> Self {
        if tok.inkling() {
            let mut inkling = InklingOutput::new(tok, thinking, stops, prefix, policy, emit);
            let name = forced_inkling_name(policy);
            if !name.is_empty() {
                inkling.tool.capturing = true;
                inkling.name.extend_from_slice(name.as_bytes());
                inkling
                    .tool
                    .body
                    .extend_from_slice(inkling_prefix(&name).as_bytes());
            }
            Self::Inkling(inkling)
        } else {
            let mut output = ToolOutput::new(tok, thinking, stops, prefix, policy, emit);
            if !forced.is_empty() {
                output.capturing = true;
                output.body.extend_from_slice(forced.as_bytes());
            }
            Self::Qwen(output)
        }
    }

    pub fn accept(&mut self, id: i64) -> Result<bool, AppError> {
        match self {
            Self::Qwen(output) => output.accept(id),
            Self::Inkling(output) => output.accept(id),
        }
    }

    pub fn finish(&mut self, reason: &str) -> Result<String, AppError> {
        match self {
            Self::Qwen(output) => output.finish(reason),
            Self::Inkling(output) => output.finish(reason),
        }
    }

    pub fn calls(&self) -> &[ToolCall] {
        match self {
            Self::Qwen(output) => &output.calls,
            Self::Inkling(output) => &output.tool.calls,
        }
    }

    pub fn into_calls(self) -> Vec<ToolCall> {
        match self {
            Self::Qwen(output) => output.calls,
            Self::Inkling(output) => output.tool.calls,
        }
    }
}
