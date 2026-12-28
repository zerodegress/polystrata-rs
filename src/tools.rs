use crate::types::ChatRequest;

#[derive(Debug, Clone, Default)]
pub struct ToolPolicy {
    pub allowed: std::collections::BTreeMap<String, ToolSchema>,
    pub forced: String,
    pub single: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ToolSchema {
    pub properties: std::collections::BTreeMap<String, ToolProperty>,
    pub required: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ToolProperty {
    pub type_mask: u8,
}

pub fn validate_tools(_request: &mut ChatRequest) -> Result<(), String> {
    Err("not implemented".to_string())
}
