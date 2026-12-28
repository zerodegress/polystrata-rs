use crate::error::AppError;
use crate::types::{ChatRequest, ContentPart};

pub fn inkling_prompt(
    _r: &ChatRequest,
    _text: impl FnMut(&str),
    _control: impl FnMut(&str),
    _picture: impl FnMut(&ContentPart),
) -> Result<(), AppError> {
    Err(AppError::other("not implemented"))
}

pub fn in_json_string(_s: &str) -> bool { false }
pub fn inkling_prefix(_name: &str) -> String { String::new() }
