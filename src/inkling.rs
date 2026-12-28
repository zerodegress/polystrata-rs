use std::collections::HashMap;

use crate::error::AppError;
use crate::types::{ChatRequest, ContentPart, ToolDefinition};

fn go_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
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

fn go_json_compact_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_string = false;
    let mut escaped = false;
    for ch in raw.chars() {
        if in_string {
            if escaped {
                out.push(ch);
                escaped = false;
                continue;
            }
            match ch {
                '\\' => {
                    out.push('\\');
                    escaped = true;
                }
                '"' => {
                    out.push('"');
                    in_string = false;
                }
                '<' => out.push_str("\\u003c"),
                '>' => out.push_str("\\u003e"),
                '&' => out.push_str("\\u0026"),
                '\u{2028}' => out.push_str("\\u2028"),
                '\u{2029}' => out.push_str("\\u2029"),
                c => out.push(c),
            }
        } else {
            match ch {
                '"' => {
                    out.push('"');
                    in_string = true;
                }
                ' ' | '\t' | '\r' | '\n' => {}
                c => out.push(c),
            }
        }
    }
    out
}

fn tool_spec(tool: &ToolDefinition) -> String {
    let function = &tool.function;
    let parameters = match &function.parameters {
        Some(raw) if !raw.get().is_empty() => go_json_compact_escape(raw.get()),
        _ => "{}".to_string(),
    };
    format!(
        "{{\"description\":{},\"name\":{},\"parameters\":{},\"type\":{}}}",
        go_json_string(&function.description),
        go_json_string(&function.name),
        parameters,
        go_json_string(&tool.kind)
    )
}

fn emit_block(
    role: &str,
    header: &str,
    kind: &str,
    value: &str,
    tool_name: &str,
    text: &mut impl FnMut(&str),
    control: &mut impl FnMut(&str),
) {
    control(header);
    if role == "tool" {
        text(tool_name);
    }
    control(kind);
    text(value);
    control("<|end_message|>");
}

pub fn inkling_prompt(
    r: &ChatRequest,
    mut text: impl FnMut(&str),
    mut control: impl FnMut(&str),
    mut picture: impl FnMut(&ContentPart),
) -> Result<(), AppError> {
    let mut specs = Vec::new();
    for tool in &r.tools {
        if !r.policy.allowed.contains_key(&tool.function.name) {
            continue;
        }
        specs.push(tool_spec(tool));
    }
    if !specs.is_empty() {
        let raw = format!("[{}]", specs.join(","));
        control("<|message_system|>");
        text("tool_declare");
        control("<|content_xml|>");
        text(&raw);
        control("<|end_message|>");
    }
    let mut names: HashMap<String, String> = HashMap::new();
    let mut banner = false;
    let level = match r.effort.as_str() {
        "" | "off" => "0",
        "low" => "0.2",
        "high" => "0.9",
        "xhigh" => "0.99",
        _ => "",
    };
    for message in &r.messages {
        let mut role = message.role.as_str();
        if role == "developer" {
            role = "system";
        }
        if !banner && role != "system" {
            control("<|message_system|>");
            control("<|content_text|>");
            text(&format!("Thinking effort level: {level}"));
            control("<|end_message|>");
            banner = true;
        }
        if role == "assistant" {
            role = "model";
        }
        let header = format!("<|message_{role}|>");
        let tool_name = names
            .get(&message.tool_call_id)
            .map(String::as_str)
            .unwrap_or("");
        if !message.reasoning.is_empty() {
            emit_block(
                role,
                &header,
                "<|content_thinking|>",
                &message.reasoning,
                tool_name,
                &mut text,
                &mut control,
            );
        }
        if message.parts.is_empty()
            && (!message.content.is_empty()
                || (message.reasoning.is_empty() && message.tool_calls.is_empty()))
        {
            emit_block(
                role,
                &header,
                "<|content_text|>",
                &message.content,
                tool_name,
                &mut text,
                &mut control,
            );
        }
        for part in &message.parts {
            if part.image {
                control(&header);
                control("<|content_image|>");
                picture(part);
                control("<|end_message|>");
            } else {
                emit_block(
                    role,
                    &header,
                    "<|content_text|>",
                    &part.text,
                    tool_name,
                    &mut text,
                    &mut control,
                );
            }
        }
        for call in &message.tool_calls {
            let function = &call.function;
            names.insert(call.id.clone(), function.name.clone());
            let args = crate::tools::canonical_arguments(&function.arguments)?;
            control("<|message_model|>");
            text(&function.name);
            control("<|content_invoke_tool_json|>");
            text(&format!(
                "{}{}{}",
                crate::tools::inkling_prefix(&function.name),
                args,
                "}"
            ));
            control("<|end_message|>");
        }
        if role == "model" {
            control("<|content_model_end_sampling|>");
        }
    }
    let forced = crate::tools::forced_inkling_name(&r.policy);
    if !forced.is_empty() {
        control("<|message_model|>");
        text(&forced);
        control("<|content_invoke_tool_json|>");
        text(&crate::tools::inkling_prefix(&forced));
    } else if r.policy.forced.is_empty() && (r.effort == "off" || r.effort.is_empty()) {
        control("<|message_model|>");
        control("<|content_text|>");
    }
    Ok(())
}

pub fn in_json_string(s: &str) -> bool {
    let mut quoted = false;
    let mut escaped = false;
    for ch in s.chars() {
        if escaped {
            escaped = false;
        } else if quoted && ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            quoted = !quoted;
        }
    }
    quoted
}

pub fn inkling_prefix(name: &str) -> String {
    crate::tools::inkling_prefix(name)
}
