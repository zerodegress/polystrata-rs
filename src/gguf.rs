use std::fs::File;
use std::io::{BufReader, Read};

const MAX_METADATA: u64 = 128 << 20;
const MAX_FIELDS: u64 = 65536;
const MAX_STRING: u64 = 16 << 20;
const MAX_ARRAY: u64 = 1 << 20;
const TYPE_SIZES: [usize; 13] = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];

#[derive(Debug, Clone, Default)]
pub struct ArenaStrings {
    data: Vec<u8>,
    ends: Vec<usize>,
}

impl ArenaStrings {
    pub fn from_strings(values: &[String]) -> Self {
        let total: usize = values.iter().map(|value| value.len()).sum();
        let mut data = Vec::with_capacity(total);
        let mut ends = Vec::with_capacity(values.len());
        for value in values {
            data.extend_from_slice(value.as_bytes());
            ends.push(data.len());
        }
        Self { data, ends }
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    pub fn get_bytes(&self, index: usize) -> &[u8] {
        let end = self.ends[index];
        let start = if index == 0 { 0 } else { self.ends[index - 1] };
        &self.data[start..end]
    }

    pub fn get(&self, index: usize) -> &str {
        std::str::from_utf8(self.get_bytes(index)).unwrap_or("")
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> + '_ {
        (0..self.len()).map(move |index| self.get(index))
    }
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

struct Reader<R: Read> {
    inner: R,
}

impl<R: Read> Reader<R> {
    fn read_full(&mut self, mut buf: &mut [u8]) -> Result<(), String> {
        let mut read = 0usize;
        while !buf.is_empty() {
            match self.inner.read(buf) {
                Ok(0) => {
                    return Err(if read == 0 {
                        "EOF".to_string()
                    } else {
                        "unexpected EOF".to_string()
                    });
                }
                Ok(n) => {
                    read += n;
                    buf = &mut buf[n..];
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err.to_string()),
            }
        }
        Ok(())
    }

    fn u16(&mut self) -> Result<u16, String> {
        let mut raw = [0u8; 2];
        self.read_full(&mut raw)?;
        Ok(u16::from_le_bytes(raw))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let mut raw = [0u8; 4];
        self.read_full(&mut raw)?;
        Ok(u32::from_le_bytes(raw))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let mut raw = [0u8; 8];
        self.read_full(&mut raw)?;
        Ok(u64::from_le_bytes(raw))
    }

    fn discard(&mut self, mut count: usize) -> Result<(), String> {
        let mut buf = [0u8; 8192];
        while count > 0 {
            let take = count.min(buf.len());
            self.read_full(&mut buf[..take])?;
            count -= take;
        }
        Ok(())
    }

    fn text(&mut self, keep: bool) -> Result<String, String> {
        let length = self.u64()?;
        if length > MAX_STRING {
            return Err("GGUF metadata string is too large".to_string());
        }
        let length = length as usize;
        if !keep {
            self.discard(length)?;
            return Ok(String::new());
        }
        let mut raw = vec![0u8; length];
        self.read_full(&mut raw)?;
        Ok(String::from_utf8(raw)
            .unwrap_or_else(|err| String::from_utf8_lossy(err.as_bytes()).into_owned()))
    }

    fn text_array(&mut self, count: usize) -> Result<ArenaStrings, String> {
        let mut data = Vec::with_capacity(count.saturating_mul(8));
        let mut ends = Vec::with_capacity(count);
        for _ in 0..count {
            let length = self.u64()?;
            if length > MAX_STRING {
                return Err("GGUF metadata string is too large".to_string());
            }
            let length = length as usize;
            let start = data.len();
            data.resize(start + length, 0);
            self.read_full(&mut data[start..])?;
            ends.push(data.len());
        }
        Ok(ArenaStrings { data, ends })
    }

    fn array(&mut self) -> Result<(u32, usize), String> {
        let kind = self.u32()?;
        let count = self.u64()?;
        if count > MAX_ARRAY || kind == 9 {
            return Err("unsupported GGUF metadata array".to_string());
        }
        Ok((kind, count as usize))
    }

    fn skip(&mut self, kind: u32, count: usize) -> Result<(), String> {
        match kind {
            8 => {
                for _ in 0..count {
                    self.text(false)?;
                }
                Ok(())
            }
            9 => {
                let (element, length) = self.array()?;
                self.skip(element, length)
            }
            _ => {
                let size = *TYPE_SIZES
                    .get(kind as usize)
                    .ok_or_else(|| format!("unknown GGUF type {kind}"))?;
                let total = size
                    .checked_mul(count)
                    .ok_or_else(|| "unsupported GGUF metadata array".to_string())?;
                self.discard(total)
            }
        }
    }
}

fn read_field<R: Read>(
    metadata: &mut TokenizerMetadata,
    reader: &mut Reader<R>,
    key: &str,
    kind: u32,
) -> Result<(), String> {
    match key {
        "general.architecture" | "tokenizer.ggml.model" | "tokenizer.ggml.pre" => {
            if kind != 8 {
                return Err("expected a string".to_string());
            }
            let value = reader.text(true)?;
            match key {
                "general.architecture" => metadata.architecture = value,
                "tokenizer.ggml.model" => metadata.model = value,
                _ => metadata.pre = value,
            }
            Ok(())
        }
        "qwen4exp.block_count"
        | "qwen4exp.nextn_predict_layers"
        | "qwen4exp.expert_count"
        | "split.count" => {
            let value = match kind {
                2 => reader.u16()? as u32,
                4 => reader.u32()?,
                _ => return reader.skip(kind, 1),
            };
            match key {
                "qwen4exp.block_count" => metadata.blocks = value,
                "qwen4exp.nextn_predict_layers" => metadata.nextn = value,
                "qwen4exp.expert_count" => metadata.experts = value,
                _ => metadata.shards = value,
            }
            Ok(())
        }
        "tokenizer.ggml.eos_token_id" => {
            if kind != 4 {
                return Err("expected uint32".to_string());
            }
            metadata.eos = reader.u32()?;
            metadata.has_eos = true;
            Ok(())
        }
        "tokenizer.ggml.tokens" | "tokenizer.ggml.merges" | "tokenizer.ggml.token_type" => {
            if kind != 9 {
                return Err("expected an array".to_string());
            }
            let (element, count) = reader.array()?;
            if key.ends_with(".token_type") {
                if element != 4 && element != 5 {
                    return Err("expected a 32-bit token type".to_string());
                }
                let mut types = Vec::with_capacity(count);
                for _ in 0..count {
                    types.push(reader.u32()?);
                }
                metadata.types = types;
                return Ok(());
            }
            if element != 8 {
                return Err("expected a string array".to_string());
            }
            let values = reader.text_array(count)?;
            if key.ends_with(".tokens") {
                metadata.tokens = values;
            } else {
                metadata.merges = values;
            }
            Ok(())
        }
        _ => reader.skip(kind, 1),
    }
}

pub fn read_tokenizer_metadata(path: &str) -> Result<TokenizerMetadata, String> {
    let file = File::open(path).map_err(|err| err.to_string())?;
    let limited = file.take(MAX_METADATA);
    let mut reader = Reader {
        inner: BufReader::with_capacity(64 << 10, limited),
    };
    let mut magic = [0u8; 4];
    reader.read_full(&mut magic)?;
    let version = reader.u32()?;
    if &magic != b"GGUF" || version != 3 {
        return Err("expected a little-endian GGUF v3 file".to_string());
    }
    reader.u64()?;
    let count = reader.u64()?;
    if count > MAX_FIELDS {
        return Err("too many GGUF metadata fields".to_string());
    }
    let mut metadata = TokenizerMetadata::default();
    for _ in 0..count {
        let key = reader.text(true)?;
        let kind = reader.u32()?;
        read_field(&mut metadata, &mut reader, &key, kind)
            .map_err(|err| format!("GGUF metadata {key}: {err}"))?;
    }
    Ok(metadata)
}
