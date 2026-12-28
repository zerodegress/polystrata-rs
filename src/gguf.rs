#[derive(Debug, Clone, Default)]
pub struct ArenaStrings {
    data: Vec<u8>,
    ends: Vec<usize>,
}

impl ArenaStrings {
    pub fn from_strings(_values: &[String]) -> Self { Self::default() }
    pub fn len(&self) -> usize { self.ends.len() }
    pub fn is_empty(&self) -> bool { self.ends.is_empty() }
    pub fn get(&self, _index: usize) -> &str { "" }
}

#[derive(Debug, Clone, Default)]
pub struct TokenizerMetadata {
    pub architecture: String,
    pub model: String,
    pub pre: String,
    pub tokens: ArenaStrings,
    pub merges: ArenaStrings,
    pub types: Vec<u32>,
    pub eos: u32,
    pub has_eos: bool,
    pub blocks: u32,
    pub nextn: u32,
    pub experts: u32,
    pub shards: u32,
}

pub fn read_tokenizer_metadata(_path: &str) -> Result<TokenizerMetadata, String> {
    Err("not implemented".to_string())
}
