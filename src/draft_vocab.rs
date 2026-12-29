use crate::gguf::TokenizerMetadata;
use crate::tokenizer::Tokenizer;

pub const ENGLISH_DRAFT_SEED: &[u8] = include_bytes!("../assets/draft_vocab_en.bin");
pub const ENGLISH_SEED_TOKENIZER: &str =
    "2f1ded2f936759e0a867e28701daa434c776084976be6745cc0d93cc7d207e08";

use sha2::{Digest, Sha256};

use crate::optimization::{ensure_private_dir, read_sidecar, valid_draft, write_optimization_file};

fn hash_u32(hasher: &mut Sha256, value: u32) {
    hasher.update(value.to_le_bytes());
}

fn hash_bytes(hasher: &mut Sha256, value: &[u8]) {
    hash_u32(hasher, value.len() as u32);
    hasher.update(value);
}

fn hash_string(hasher: &mut Sha256, value: &str) {
    hash_bytes(hasher, value.as_bytes());
}

pub fn tokenizer_fingerprint(metadata: &TokenizerMetadata) -> String {
    let mut hasher = Sha256::new();
    hash_u32(&mut hasher, 3);
    hash_string(&mut hasher, &metadata.architecture);
    hash_string(&mut hasher, &metadata.model);
    hash_string(&mut hasher, &metadata.pre);

    hash_u32(&mut hasher, metadata.tokens.len() as u32);
    for index in 0..metadata.tokens.len() {
        hash_bytes(&mut hasher, metadata.tokens.get_bytes(index));
    }
    hash_u32(&mut hasher, metadata.merges.len() as u32);
    for index in 0..metadata.merges.len() {
        hash_bytes(&mut hasher, metadata.merges.get_bytes(index));
    }
    hash_u32(&mut hasher, metadata.types.len() as u32);
    for kind in &metadata.types {
        hash_u32(&mut hasher, *kind);
    }
    hash_u32(&mut hasher, metadata.eos);
    format!("{:x}", hasher.finalize())
}

pub fn cjk_draft_rune(r: char) -> bool {
    const SPANS: [(u32, u32); 13] = [
        (0x3400, 0x4dbf),
        (0x4e00, 0x9fff),
        (0xf900, 0xfaff),
        (0x20000, 0x2fa1f),
        (0x3040, 0x30ff),
        (0x31f0, 0x31ff),
        (0xff66, 0xff9f),
        (0x1100, 0x11ff),
        (0x3130, 0x318f),
        (0xac00, 0xd7af),
        (0x3000, 0x303f),
        (0xff00, 0xff65),
        (0xffa0, 0xffef),
    ];
    let code = r as u32;
    SPANS
        .iter()
        .any(|&(start, end)| (start..=end).contains(&code))
}

pub fn build_draft_vocabulary(tok: &Tokenizer, seed: &[u8]) -> Vec<u8> {
    let mut out = seed.to_vec();
    let vocab = tok.token_count();
    let mut seen = vec![false; vocab];
    for chunk in seed.as_chunks::<4>().0 {
        let id = u32::from_le_bytes(*chunk) as usize;
        if id < seen.len() {
            seen[id] = true;
        }
    }
    for (id, is_seen) in seen.iter().enumerate() {
        if *is_seen {
            continue;
        }
        let Ok(piece) = std::str::from_utf8(tok.piece_bytes(id)) else {
            continue;
        };
        if piece.chars().any(cjk_draft_rune) {
            out.extend_from_slice(&(id as u32).to_le_bytes());
        }
    }
    out
}

pub fn cached_draft_vocabulary(
    root: &str,
    id: &str,
    metadata: &TokenizerMetadata,
    existing: Option<&Tokenizer>,
) -> Result<String, String> {
    if id != ENGLISH_SEED_TOKENIZER {
        return Ok(String::new());
    }
    let directory =
        crate::config::resolve(std::path::Path::new(root), &format!("v1/tokenizers/{id}"));
    let path = crate::config::resolve(&directory, "draft-vocab-base-v1.bin");
    let vocab = metadata.tokens.len();
    let limit = (vocab as i64).saturating_mul(4);
    if let Ok(data) = read_sidecar(&path, limit) {
        if valid_draft(&data, vocab) {
            return Ok(crate::config::path_string(path));
        }
    }
    let owned;
    let tok: &Tokenizer = match existing {
        Some(tokenizer) => tokenizer,
        None => {
            owned = Tokenizer::new(metadata.clone())?;
            &owned
        }
    };
    if !valid_draft(ENGLISH_DRAFT_SEED, tok.token_count()) {
        return Err("invalid embedded English draft seed".to_string());
    }
    ensure_private_dir(&directory).map_err(|err| err.to_string())?;
    let built = build_draft_vocabulary(tok, ENGLISH_DRAFT_SEED);
    write_optimization_file(&path, &built).map_err(|err| err.to_string())?;
    Ok(crate::config::path_string(path))
}
