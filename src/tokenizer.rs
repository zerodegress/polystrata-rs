use crate::error::AppError;
use crate::gguf::TokenizerMetadata;
use crate::types::{ChatMessage, ChatRequest};

pub fn byte_alphabet() -> [char; 256] {
    ['\0'; 256]
}

#[derive(Debug, Clone, Default)]
pub struct ControlIds {
    pub think: i64,
    pub think_end: i64,
    pub im_end: i64,
    pub content_thinking: i64,
    pub content_text: i64,
    pub end_message: i64,
    pub message_model: i64,
    pub invoke_tool_json: i64,
    pub tool_open: i64,
    pub tool_close: i64,
}

pub struct Tokenizer {}

impl Tokenizer {
    pub fn new(_metadata: TokenizerMetadata) -> Result<Self, String> {
        Err("not implemented".to_string())
    }
    pub fn token_count(&self) -> usize { 0 }
    pub fn piece_bytes(&self, _id: usize) -> &[u8] { b"" }
    pub fn is_control(&self, _id: usize) -> bool { false }
    pub fn token_type(&self, _id: usize) -> u32 { 0 }
    pub fn eos(&self) -> usize { 0 }
    pub fn special_id(&self, _name: &str) -> Option<usize> { None }
    pub fn controls(&self) -> &ControlIds { static C: ControlIds = ControlIds { think: -1, think_end: -1, im_end: -1, content_thinking: -1, content_text: -1, end_message: -1, message_model: -1, invoke_tool_json: -1, tool_open: -1, tool_close: -1 }; &C }
    pub fn control_name(&self, _id: usize) -> Option<&str> { None }
    pub fn inkling(&self) -> bool { false }
    pub fn encode_text(&self, _out: &mut Vec<usize>, _s: &str, _limit: isize, _cancel: &dyn Fn() -> bool) -> Result<(), AppError> { Err(AppError::other("not implemented")) }
    pub fn decode_ids(&self, _ids: &[i64]) -> Result<String, AppError> { Err(AppError::other("not implemented")) }
    pub fn prompt(&self, _messages: &[ChatMessage], _effort: &str, _limit: isize, _cancel: &dyn Fn() -> bool) -> Result<Vec<usize>, AppError> { Err(AppError::other("not implemented")) }
    pub fn request_prompt(&self, _r: &mut ChatRequest, _limit: isize, _cancel: &dyn Fn() -> bool) -> Result<Vec<usize>, AppError> { Err(AppError::other("not implemented")) }
}
