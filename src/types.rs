use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, DeserializeOwned, Deserializer};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::error::AppError;

pub fn decode_single<T: DeserializeOwned>(text: &str) -> Result<T, String> {
    serde_json::from_str::<T>(text).map_err(|err| {
        if err.to_string().starts_with("trailing characters") {
            "expected one JSON object".to_string()
        } else {
            err.to_string()
        }
    })
}

pub(crate) fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

pub(crate) fn deserialize_raw_present<'de, D>(
    deserializer: D,
) -> Result<Option<Box<RawValue>>, D::Error>
where
    D: Deserializer<'de>,
{
    Box::<RawValue>::deserialize(deserializer).map(Some)
}

pub fn format_go_g(value: f64) -> String {
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-Inf".to_string()
        } else {
            "+Inf".to_string()
        };
    }
    if value.is_nan() {
        return "NaN".to_string();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    let abs = value.abs();
    let sci = format!("{abs:e}");
    let (mantissa, exp_text) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let exp: i32 = exp_text.parse().unwrap_or(0);
    if !(-4..6).contains(&exp) {
        let sign = if value.is_sign_negative() { "-" } else { "" };
        let exp_sign = if exp < 0 { "-" } else { "+" };
        format!("{sign}{mantissa}e{exp_sign}{:02}", exp.abs())
    } else {
        format!("{value}")
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct StopSequences(pub Vec<String>);

impl<'de> Deserialize<'de> for StopSequences {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        match value {
            serde_json::Value::Null => Ok(Self::default()),
            serde_json::Value::String(one) => Ok(Self(vec![one])),
            serde_json::Value::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        serde_json::Value::String(s) => out.push(s),
                        _ => return Err(de::Error::custom("invalid stop sequence")),
                    }
                }
                Ok(Self(out))
            }
            _ => Err(de::Error::custom("invalid stop sequences")),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PenaltyDefaults {
    #[serde(
        rename = "repeat_penalty",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub repeat: Option<f64>,
    #[serde(
        rename = "frequency_penalty",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub frequency: Option<f64>,
    #[serde(
        rename = "penalty_last_n",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub last_n: Option<i64>,
}

impl PenaltyDefaults {
    pub fn apply(&self, request: &mut ChatRequest) {
        if request.repeat_penalty.is_none() {
            request.repeat_penalty = self.repeat;
        }
        if request.frequency_penalty.is_none() {
            request.frequency_penalty = self.frequency;
        }
        if request.last_n.is_none() {
            request.last_n = self.last_n;
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingDefaults {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(rename = "top_p", default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(rename = "top_k", default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i64>,
    #[serde(rename = "min_p", default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    #[serde(
        rename = "repeat_penalty",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub repeat: Option<f64>,
    #[serde(
        rename = "frequency_penalty",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub frequency: Option<f64>,
    #[serde(
        rename = "presence_penalty",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub presence: Option<f64>,
    #[serde(
        rename = "penalty_last_n",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub last_n: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<Box<SamplingDefaults>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub non_thinking: Option<Box<SamplingDefaults>>,
}

impl SamplingDefaults {
    pub fn apply_fields(&self, request: &mut ChatRequest) {
        if request.temperature.is_none() {
            request.temperature = self.temperature;
        }
        if request.top_p.is_none() {
            request.top_p = self.top_p;
        }
        if request.top_k.is_none() {
            request.top_k = self.top_k;
        }
        if request.min_p.is_none() {
            request.min_p = self.min_p;
        }
        if request.repeat_penalty.is_none() {
            request.repeat_penalty = self.repeat;
        }
        if request.frequency_penalty.is_none() {
            request.frequency_penalty = self.frequency;
        }
        if request.presence_penalty.is_none() {
            request.presence_penalty = self.presence;
        }
        if request.last_n.is_none() {
            request.last_n = self.last_n;
        }
    }

    pub fn apply(&self, request: &mut ChatRequest) {
        if !request.effort.is_empty() && request.effort != "off" {
            if let Some(profile) = self.thinking.as_deref() {
                profile.apply_fields(request);
            }
        } else if let Some(profile) = self.non_thinking.as_deref() {
            profile.apply_fields(request);
        }
        self.apply_fields(request);
    }

    pub fn validate(&self, nested: bool) -> Result<(), String> {
        if nested && (self.thinking.is_some() || self.non_thinking.is_some()) {
            return Err("nested thinking/non_thinking profiles are not allowed".to_string());
        }
        let mut request = ChatRequest::default();
        self.apply_fields(&mut request);
        if request.repeat_penalty == Some(0.0) {
            return Err("repeat_penalty must be positive".to_string());
        }
        request.validate_sampling()?;
        if let Some(profile) = self.thinking.as_deref() {
            profile
                .validate(true)
                .map_err(|err| format!("thinking: {err}"))?;
        }
        if let Some(profile) = self.non_thinking.as_deref() {
            profile
                .validate(true)
                .map_err(|err| format!("non_thinking: {err}"))?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamOptions {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub include_usage: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FunctionCall {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub name: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub arguments: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolCall {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub id: String,
    #[serde(
        rename = "type",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub kind: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub function: FunctionCall,
}

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolFunction {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub name: String,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "String::is_empty"
    )]
    pub description: String,
    #[serde(
        default,
        deserialize_with = "deserialize_raw_present",
        skip_serializing_if = "Option::is_none"
    )]
    pub parameters: Option<Box<RawValue>>,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "is_false"
    )]
    pub strict: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolDefinition {
    #[serde(
        rename = "type",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub kind: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub function: ToolFunction,
}

#[derive(Debug, Clone, Default)]
pub struct ContentPart {
    pub text: String,
    pub source: String,
    pub image: bool,
    pub rows: i64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ChatMessage {
    #[serde(rename = "tool_calls", default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(
        rename = "tool_call_id",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub tool_call_id: String,
    pub role: String,
    pub content: String,
    #[serde(
        rename = "reasoning_content",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub reasoning: String,
    #[serde(skip)]
    pub parts: Vec<ContentPart>,
}

#[derive(Deserialize)]
struct RawContentPart {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(rename = "image_url", default)]
    image_url: Option<RawImageUrl>,
}

#[derive(Deserialize)]
struct RawImageUrl {
    #[serde(default)]
    url: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawChatMessage {
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    content: Option<Box<RawValue>>,
    #[serde(rename = "reasoning_content", default)]
    reasoning: Option<String>,
    #[serde(rename = "tool_calls", default)]
    tool_calls: Option<Vec<ToolCall>>,
    #[serde(rename = "tool_call_id", default)]
    tool_call_id: Option<String>,
    #[serde(rename = "name", default)]
    _name: Option<String>,
}

impl<'de> Deserialize<'de> for ChatMessage {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawChatMessage::deserialize(deserializer)?;
        let role = raw.role.unwrap_or_default();
        let mut content = String::new();
        let mut parts = Vec::new();
        if let Some(raw_content) = raw.content {
            if let Ok(text) = serde_json::from_str::<String>(raw_content.get()) {
                content = text;
            } else {
                let parsed: Vec<Option<RawContentPart>> =
                    serde_json::from_str(raw_content.get())
                        .map_err(|_| de::Error::custom("expected text content"))?;
                let mut combined = String::new();
                for part in parsed {
                    let Some(part) = part else {
                        return Err(de::Error::custom("invalid content part"));
                    };
                    let kind = part.kind.unwrap_or_default();
                    match kind.as_str() {
                        "image_url" => match part.image_url {
                            Some(image) if image.url.as_deref().is_some_and(|u| !u.is_empty()) => {
                                if role != "user" && role != "tool" {
                                    return Err(de::Error::custom(
                                        "image input requires user or tool role",
                                    ));
                                }
                                parts.push(ContentPart {
                                    text: String::new(),
                                    source: image.url.unwrap_or_default(),
                                    image: true,
                                    rows: 0,
                                });
                            }
                            _ => return Err(de::Error::custom("invalid content part")),
                        },
                        "text" => match part.text {
                            Some(text) => {
                                combined.push_str(&text);
                                parts.push(ContentPart {
                                    text: text.clone(),
                                    source: String::new(),
                                    image: false,
                                    rows: 0,
                                });
                            }
                            None => return Err(de::Error::custom("invalid content part")),
                        },
                        _ => return Err(de::Error::custom("invalid content part")),
                    }
                }
                content = combined;
            }
        }
        Ok(Self {
            tool_calls: raw.tool_calls.unwrap_or_default(),
            tool_call_id: raw.tool_call_id.unwrap_or_default(),
            role,
            content,
            reasoning: raw.reasoning.unwrap_or_default(),
            parts,
        })
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingParam {
    pub api: &'static str,
    pub native: &'static str,
    pub value: Option<f64>,
    pub min: f64,
    pub max: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatRequest {
    #[serde(rename = "top_k", default)]
    pub top_k: Option<i64>,
    #[serde(rename = "min_p", default)]
    pub min_p: Option<f64>,
    #[serde(rename = "repeat_penalty", default)]
    pub repeat_penalty: Option<f64>,
    #[serde(rename = "penalty_last_n", default)]
    pub last_n: Option<i64>,
    #[serde(
        rename = "logit_bias",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub bias: BTreeMap<i64, f64>,
    #[serde(
        rename = "tools",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub tools: Vec<ToolDefinition>,
    #[serde(rename = "tool_choice", default)]
    pub tool_choice: Option<Box<RawValue>>,
    #[serde(rename = "parallel_tool_calls", default)]
    pub parallel_tools: Option<bool>,
    #[serde(skip)]
    pub policy: crate::tools::ToolPolicy,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub model: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub messages: Vec<ChatMessage>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub stream: bool,
    #[serde(rename = "max_tokens", default)]
    pub max_tokens: Option<i64>,
    #[serde(rename = "max_completion_tokens", default)]
    pub max_completion_tokens: Option<i64>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(rename = "top_p", default)]
    pub top_p: Option<f64>,
    #[serde(rename = "frequency_penalty", default)]
    pub frequency_penalty: Option<f64>,
    #[serde(rename = "presence_penalty", default)]
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: StopSequences,
    #[serde(default)]
    pub n: Option<i64>,
    #[serde(
        rename = "reasoning_effort",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub effort: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub user: String,
    #[serde(
        rename = "stream_options",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub stream_options: StreamOptions,
    #[serde(skip)]
    pub picture_file: String,
    #[serde(skip)]
    pub image_pad: i64,
    #[serde(skip)]
    pub raw_prompt: Option<String>,
}

impl ChatRequest {
    pub fn validate(&mut self, model: &str) -> Result<(), String> {
        if self.model != model {
            return Err("model is required and must match the loaded model".to_string());
        }
        if self.raw_prompt.is_none() && self.messages.is_empty() {
            return Err("messages must contain at least one turn".to_string());
        }
        if self.raw_prompt.is_none() {
            let last = self.messages.last().map(|m| m.role.as_str()).unwrap_or("");
            if last != "user" && last != "tool" {
                return Err("the last message must have role user or tool".to_string());
            }
        }
        for message in &self.messages {
            match message.role.as_str() {
                "user" | "system" | "developer" | "assistant" | "tool" => {}
                other => {
                    return Err(format!(
                        "unsupported message role {}",
                        crate::tools::go_quote(other)
                    ));
                }
            }
            if !message.reasoning.is_empty() && message.role != "assistant" {
                return Err("reasoning_content requires an assistant message".to_string());
            }
        }
        if let Some(n) = self.n {
            if n != 1 {
                return Err("n must equal 1".to_string());
            }
        }
        if self.max_tokens.is_some() && self.max_completion_tokens.is_some() {
            return Err("provide only max_tokens or max_completion_tokens".to_string());
        }
        if self.max_completion_tokens.is_some() {
            self.max_tokens = self.max_completion_tokens.take();
        }
        if let Some(max_tokens) = self.max_tokens {
            if max_tokens < 1 {
                return Err("generation budget must be positive".to_string());
            }
        }
        if self.effort.is_empty() {
            self.effort = "off".to_string();
        }
        match self.effort.as_str() {
            "off" | "low" | "high" | "xhigh" => {}
            _ => return Err("reasoning_effort must be off, low, high, or xhigh".to_string()),
        }
        for (&id, &value) in &self.bias {
            if !(0..=2_147_483_647).contains(&id) || !(-100.0..=100.0).contains(&value) {
                return Err("invalid logit_bias".to_string());
            }
        }
        if self.stop.0.len() > 4 {
            return Err("stop supports at most four sequences".to_string());
        }
        for stop in &self.stop.0 {
            if stop.is_empty() || stop.len() > 1024 {
                return Err("stop sequences must contain 1–1024 bytes".to_string());
            }
        }
        self.validate_sampling()?;
        self.validate_tools()?;
        Ok(())
    }

    pub fn validate_sampling(&self) -> Result<(), String> {
        for value in [self.top_k, self.last_n].into_iter().flatten() {
            if !(0..=2_147_483_647).contains(&value) {
                return Err("invalid top_k or penalty_last_n".to_string());
            }
        }
        for param in self.sampling() {
            if let Some(value) = param.value {
                if value < param.min || value > param.max {
                    return Err(format!(
                        "{} must be between {} and {}",
                        param.api,
                        format_go_g(param.min),
                        format_go_g(param.max)
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn sampling(&self) -> Vec<SamplingParam> {
        vec![
            SamplingParam {
                api: "min_p",
                native: "min_p",
                value: self.min_p,
                min: 0.0,
                max: 1.0,
            },
            SamplingParam {
                api: "repeat_penalty",
                native: "penalty_repeat",
                value: self.repeat_penalty,
                min: 0.0,
                max: 100.0,
            },
            SamplingParam {
                api: "temperature",
                native: "temperature",
                value: self.temperature,
                min: 0.0,
                max: 2.0,
            },
            SamplingParam {
                api: "top_p",
                native: "top_p",
                value: self.top_p,
                min: 0.0,
                max: 1.0,
            },
            SamplingParam {
                api: "frequency_penalty",
                native: "penalty_freq",
                value: self.frequency_penalty,
                min: -2.0,
                max: 2.0,
            },
            SamplingParam {
                api: "presence_penalty",
                native: "penalty_present",
                value: self.presence_penalty,
                min: -2.0,
                max: 2.0,
            },
        ]
    }

    pub fn command_bytes(&self, ids: &[u32], n: i64) -> Vec<u8> {
        let mut out = String::new();
        if !self.picture_file.is_empty() {
            out.push_str("GENI ");
            out.push_str(&n.to_string());
            out.push_str(" image_pad=");
            out.push_str(&self.image_pad.to_string());
        } else {
            out.push_str("GEN ");
            out.push_str(&n.to_string());
        }
        for param in self.sampling() {
            if let Some(value) = param.value {
                out.push(' ');
                out.push_str(param.native);
                out.push('=');
                out.push_str(&format_go_g(value));
            }
        }
        if let Some(top_k) = self.top_k {
            out.push_str(" top_k=");
            out.push_str(&top_k.to_string());
        }
        if !self.bias.is_empty() {
            out.push_str(" logit_bias=");
            for (index, (&id, &value)) in self.bias.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&id.to_string());
                out.push(':');
                out.push_str(&format_go_g(value));
            }
        }
        if let Some(last_n) = self.last_n {
            out.push_str(" penalty_last_n=");
            out.push_str(&last_n.to_string());
        } else if self.repeat_penalty.is_some_and(|v| v != 1.0)
            || self.frequency_penalty.is_some_and(|v| v != 0.0)
            || self.presence_penalty.is_some_and(|v| v != 0.0)
        {
            out.push_str(" penalty_last_n=64");
        }
        if let Some(seed) = self.seed {
            out.push_str(" seed=");
            out.push_str(&seed.to_string());
        }
        if !self.picture_file.is_empty() {
            out.push(' ');
            out.push_str(&self.picture_file);
        }
        out.push(' ');
        for (index, id) in ids.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push_str(&id.to_string());
        }
        out.push('\n');
        out.into_bytes()
    }

    pub fn command(&self, ids: &[u32], n: i64) -> String {
        String::from_utf8_lossy(&self.command_bytes(ids, n)).into_owned()
    }
}

impl ChatRequest {
    pub fn validate_tools(&mut self) -> Result<(), String> {
        crate::tools::validate_tools(self)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub total_tokens: i64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ChunkDelta {
    #[serde(rename = "tool_calls", skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolDelta>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub role: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub content: String,
    #[serde(rename = "reasoning_content", skip_serializing_if = "String::is_empty")]
    pub reasoning: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolDelta {
    pub index: i64,
    #[serde(flatten)]
    pub call: ToolCall,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ChatChoice {
    pub index: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<ChatMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta: Option<ChunkDelta>,
    #[serde(rename = "finish_reason")]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Response {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

impl fmt::Display for StopSequences {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

pub fn serialize_json<T: Serialize>(value: &T) -> Result<String, AppError> {
    serde_json::to_string(value).map_err(|err| AppError::other(err.to_string()))
}
