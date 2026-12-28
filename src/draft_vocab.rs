use crate::gguf::TokenizerMetadata;
use crate::tokenizer::Tokenizer;

pub const ENGLISH_DRAFT_SEED: &[u8] = include_bytes!("../assets/draft_vocab_en.bin");
pub const ENGLISH_SEED_TOKENIZER: &str = "2f1ded2f936759e0a867e28701daa434c776084976be6745cc0d93cc7d207e08";

pub fn tokenizer_fingerprint(_metadata: &TokenizerMetadata) -> String { String::new() }
pub fn cjk_draft_rune(_r: char) -> bool { false }
pub fn build_draft_vocabulary(_tok: &Tokenizer, _seed: &[u8]) -> Vec<u8> { Vec::new() }
pub fn cached_draft_vocabulary(_root: &str, _id: &str, _metadata: &TokenizerMetadata, _existing: Option<&Tokenizer>) -> Result<String, String> { Ok(String::new()) }
