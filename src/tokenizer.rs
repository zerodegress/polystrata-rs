use std::cell::{Cell, RefCell};
use std::sync::OnceLock;

use regex::Regex;
use rustc_hash::FxHashMap;

use crate::error::AppError;
use crate::gguf::TokenizerMetadata;
use crate::types::{ChatMessage, ChatRequest, ContentPart};

pub fn byte_alphabet() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut offset = 256u32;
    for byte in 0..256u32 {
        let r = if (33..=126).contains(&byte)
            || (161..=172).contains(&byte)
            || (174..=255).contains(&byte)
        {
            byte
        } else {
            let r = offset;
            offset += 1;
            r
        };
        out[byte as usize] = char::from_u32(r).unwrap();
    }
    out
}

#[derive(Debug, Clone)]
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

impl Default for ControlIds {
    fn default() -> Self {
        Self {
            think: -1,
            think_end: -1,
            im_end: -1,
            content_thinking: -1,
            content_text: -1,
            end_message: -1,
            message_model: -1,
            invoke_tool_json: -1,
            tool_open: -1,
            tool_close: -1,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct MergeRule {
    rank: i32,
    id: i32,
}

fn pair_key(left: i32, right: i32) -> u64 {
    ((left as u32) as u64) << 32 | (right as u32) as u64
}

#[derive(Debug)]
pub struct Tokenizer {
    inkling: bool,
    plain: FxHashMap<Vec<u8>, usize>,
    ranks: FxHashMap<u64, MergeRule>,
    byte_ids: [i32; 256],
    special: FxHashMap<String, usize>,
    pieces: Vec<Vec<u8>>,
    control: Vec<bool>,
    types: Vec<u32>,
    eos: usize,
    max_piece_bytes: usize,
    controls: ControlIds,
    names: Vec<Vec<u8>>,
}

fn unmap_into(dst: &mut Vec<u8>, text: &str, inverse: &FxHashMap<char, u8>) -> bool {
    for ch in text.chars() {
        match inverse.get(&ch) {
            Some(byte) => dst.push(*byte),
            None => return false,
        }
    }
    true
}

fn symbol_id(
    plain: &FxHashMap<Vec<u8>, usize>,
    virtual_ids: &mut FxHashMap<Vec<u8>, i32>,
    token_count: usize,
    bytes: &[u8],
) -> i32 {
    if let Some(id) = plain.get(bytes) {
        return *id as i32;
    }
    if let Some(id) = virtual_ids.get(bytes) {
        return *id;
    }
    let id = (token_count + virtual_ids.len()) as i32;
    virtual_ids.insert(bytes.to_vec(), id);
    id
}

impl Tokenizer {
    pub fn new(metadata: TokenizerMetadata) -> Result<Self, String> {
        let inkling = (metadata.architecture == "inkling2"
            || metadata.architecture == "inkling2_loop")
            && metadata.pre == "inkling2";
        if metadata.model != "gpt2"
            || !(inkling || (metadata.architecture == "qwen4exp" && metadata.pre == "qwen4"))
        {
            return Err(format!(
                "unsupported GGUF tokenizer {:?}/{:?}/{:?}",
                metadata.architecture, metadata.model, metadata.pre
            ));
        }
        let token_count = metadata.tokens.len();
        if token_count == 0
            || metadata.types.len() != token_count
            || metadata.merges.is_empty()
            || !metadata.has_eos
            || metadata.eos as usize >= token_count
        {
            return Err("incomplete GGUF tokenizer metadata".to_string());
        }
        let alphabet = byte_alphabet();
        let mut inverse: FxHashMap<char, u8> = FxHashMap::default();
        for (byte, ch) in alphabet.iter().enumerate() {
            inverse.insert(*ch, byte as u8);
        }
        let mut special: FxHashMap<String, usize> = FxHashMap::default();
        let mut pieces = vec![Vec::new(); token_count];
        let mut plain: FxHashMap<Vec<u8>, usize> = FxHashMap::default();
        let mut control = vec![false; token_count];
        let mut names = vec![Vec::new(); token_count];
        let mut max_piece_bytes = 0usize;
        for id in 0..token_count {
            if metadata.types[id] == 3 || metadata.types[id] == 4 {
                let raw_bytes = metadata.tokens.get_bytes(id);
                names[id] = raw_bytes.to_vec();
                if let Ok(token) = std::str::from_utf8(raw_bytes) {
                    special.insert(token.to_string(), id);
                }
                control[id] = true;
                continue;
            }
            let token = metadata.tokens.get(id);
            let mut raw = Vec::new();
            if !unmap_into(&mut raw, token, &inverse) || raw.is_empty() {
                continue;
            }
            max_piece_bytes = max_piece_bytes.max(raw.len());
            pieces[id] = raw.clone();
            plain.insert(raw, id);
        }
        let mut byte_ids = [0i32; 256];
        for (byte, slot) in byte_ids.iter_mut().enumerate() {
            let key = [byte as u8];
            match plain.get(key.as_slice()) {
                Some(id) => *slot = *id as i32,
                None => return Err(format!("tokenizer is missing byte {byte}")),
            }
        }
        let required: &[&str] = if inkling {
            &[
                "<|message_user|>",
                "<|message_system|>",
                "<|message_model|>",
                "<|content_text|>",
                "<|content_thinking|>",
                "<|end_message|>",
                "<|content_model_end_sampling|>",
            ]
        } else {
            &["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        };
        for token in required {
            if !special.contains_key(*token) {
                return Err(format!("tokenizer is missing {token}"));
            }
        }
        let mut virtual_ids: FxHashMap<Vec<u8>, i32> = FxHashMap::default();
        let mut ranks: FxHashMap<u64, MergeRule> = FxHashMap::default();
        let mut scratch = Vec::new();
        for (rank, line) in metadata.merges.iter().enumerate() {
            let Some((left, right)) = line.split_once(' ') else {
                return Err(format!("invalid merge at rank {rank}"));
            };
            scratch.clear();
            let a_ok = unmap_into(&mut scratch, left, &inverse);
            let split = scratch.len();
            let b_ok = unmap_into(&mut scratch, right, &inverse);
            if !a_ok || !b_ok || split == 0 || split == scratch.len() {
                return Err(format!("invalid merge at rank {rank}"));
            }
            let left_id = symbol_id(&plain, &mut virtual_ids, token_count, &scratch[..split]);
            let right_id = symbol_id(&plain, &mut virtual_ids, token_count, &scratch[split..]);
            let merged_id = symbol_id(&plain, &mut virtual_ids, token_count, &scratch);
            ranks.insert(
                pair_key(left_id, right_id),
                MergeRule {
                    rank: rank as i32,
                    id: merged_id,
                },
            );
        }
        let control_id =
            |name: &str| -> i64 { special.get(name).map(|id| *id as i64).unwrap_or(-1) };
        let controls = ControlIds {
            think: control_id("<think>"),
            think_end: control_id("</think>"),
            im_end: control_id("<|im_end|>"),
            content_thinking: control_id("<|content_thinking|>"),
            content_text: control_id("<|content_text|>"),
            end_message: control_id("<|end_message|>"),
            message_model: control_id("<|message_model|>"),
            invoke_tool_json: control_id("<|content_invoke_tool_json|>"),
            tool_open: control_id("<tool_call>"),
            tool_close: control_id("</tool_call>"),
        };
        Ok(Self {
            inkling,
            plain,
            ranks,
            byte_ids,
            special,
            pieces,
            control,
            types: metadata.types,
            eos: metadata.eos as usize,
            max_piece_bytes,
            controls,
            names,
        })
    }

    pub fn token_count(&self) -> usize {
        self.pieces.len()
    }

    pub fn piece_bytes(&self, id: usize) -> &[u8] {
        self.pieces.get(id).map(Vec::as_slice).unwrap_or(b"")
    }

    pub fn is_control(&self, id: usize) -> bool {
        self.control.get(id).copied().unwrap_or(false)
    }

    pub fn token_type(&self, id: usize) -> u32 {
        self.types.get(id).copied().unwrap_or(0)
    }

    pub fn eos(&self) -> usize {
        self.eos
    }

    pub fn special_id(&self, name: &str) -> Option<usize> {
        self.special.get(name).copied()
    }

    pub fn controls(&self) -> &ControlIds {
        &self.controls
    }

    pub fn control_name(&self, id: usize) -> Option<&str> {
        if self.is_control(id) {
            self.names
                .get(id)
                .and_then(|bytes| std::str::from_utf8(bytes).ok())
        } else {
            None
        }
    }

    pub fn inkling(&self) -> bool {
        self.inkling
    }

    pub fn encode_text(
        &self,
        out: &mut Vec<usize>,
        s: &str,
        limit: isize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(), AppError> {
        if s.is_empty() {
            return if cancel() {
                out.clear();
                Err(AppError::Canceled)
            } else {
                Ok(())
            };
        }
        let mut scratch = BpeScratch::default();
        let mut rest = s;
        let mut pieces = 0usize;
        while !rest.is_empty() {
            if pieces % 256 == 0 && cancel() {
                out.clear();
                return Err(AppError::Canceled);
            }
            let remaining = limit as i128 - out.len() as i128;
            if out.len() as i128 >= limit as i128
                || (rest.len() as i128 - 1) / self.max_piece_bytes as i128 >= remaining
            {
                out.clear();
                return Err(AppError::PromptTooLong);
            }
            let n = if self.inkling {
                split_piece(rest, inkling_pieces())
            } else {
                split_qwen(rest)
            };
            if n == 0 || n > rest.len() {
                out.clear();
                return Err(AppError::other("invalid tokenizer split"));
            }
            if let Err(err) = self.encode_piece(out, &rest[..n], limit, cancel, &mut scratch) {
                out.clear();
                return Err(err);
            }
            rest = &rest[n..];
            pieces += 1;
        }
        Ok(())
    }

    fn encode_piece(
        &self,
        out: &mut Vec<usize>,
        piece: &str,
        limit: isize,
        cancel: &dyn Fn() -> bool,
        scratch: &mut BpeScratch,
    ) -> Result<(), AppError> {
        if let Some(id) = self.plain.get(piece.as_bytes()) {
            if self.types[*id] != 5 {
                out.push(*id);
                return Ok(());
            }
        }
        let bytes = piece.as_bytes();
        let n = bytes.len();
        scratch.symbols.resize(n, Symbol::default());
        scratch.heap.clear();
        for i in (0..n).rev() {
            if i % 1024 == 0 && cancel() {
                return Err(AppError::Canceled);
            }
            scratch.symbols[i] = Symbol {
                prev: i as i32 - 1,
                next: i as i32 + 1,
                id: self.byte_ids[bytes[i] as usize],
                rank: 0,
                heap_index: -1,
                merged: 0,
            };
            update_candidate(scratch, i as i32, n, &self.ranks);
        }
        let mut merges = 0usize;
        while !scratch.heap.is_empty() {
            if merges % 1024 == 0 && cancel() {
                return Err(AppError::Canceled);
            }
            let i = scratch.remove(0);
            let iu = i as usize;
            let j = scratch.symbols[iu].next;
            let ju = j as usize;
            let j_heap = scratch.symbols[ju].heap_index;
            if j_heap >= 0 {
                scratch.remove(j_heap as usize);
            }
            let next = scratch.symbols[ju].next;
            scratch.symbols[iu].next = next;
            scratch.symbols[iu].id = scratch.symbols[iu].merged;
            if next >= 0 && (next as usize) < n {
                scratch.symbols[next as usize].prev = i;
            }
            update_candidate(scratch, i, n, &self.ranks);
            let prev = scratch.symbols[iu].prev;
            update_candidate(scratch, prev, n, &self.ranks);
            merges += 1;
        }
        let mut i = 0usize;
        while i < n {
            if out.len() as i128 >= limit as i128 {
                return Err(AppError::PromptTooLong);
            }
            if out.len() % 1024 == 0 && cancel() {
                return Err(AppError::Canceled);
            }
            let id = scratch.symbols[i].id;
            if id < 0 || id as usize >= self.pieces.len() {
                return Err(AppError::other("BPE merge produced an unknown token"));
            }
            out.push(id as usize);
            let next = scratch.symbols[i].next;
            i = if next < 0 { n } else { next as usize };
        }
        Ok(())
    }

    pub fn decode_ids(&self, ids: &[i64]) -> Result<String, AppError> {
        let mut bytes = Vec::with_capacity(ids.len().saturating_mul(4));
        for &id in ids {
            if id < 0 || id >= self.pieces.len() as i64 {
                return Err(AppError::other("token ID outside vocabulary"));
            }
            let index = id as usize;
            if self.control[index] {
                bytes.extend_from_slice(&self.names[index]);
            } else {
                bytes.extend_from_slice(&self.pieces[index]);
            }
        }
        String::from_utf8(bytes)
            .map_err(|_| AppError::other("token sequence is not complete UTF-8"))
    }

    pub fn prompt(
        &self,
        messages: &[ChatMessage],
        effort: &str,
        limit: isize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<usize>, AppError> {
        let mut request = ChatRequest {
            messages: messages.to_vec(),
            effort: effort.to_string(),
            ..Default::default()
        };
        self.request_prompt(&mut request, limit, cancel)
    }

    pub fn request_prompt(
        &self,
        r: &mut ChatRequest,
        limit: isize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<usize>, AppError> {
        if self.inkling {
            self.inkling_request_prompt(r, limit, cancel)
        } else {
            self.qwen_request_prompt(r, limit, cancel)
        }
    }

    fn qwen_request_prompt(
        &self,
        r: &mut ChatRequest,
        limit: isize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<usize>, AppError> {
        let image_pad = Cell::new(r.image_pad);
        let cell = RefCell::new(PromptState {
            tok: self,
            ids: Vec::new(),
            err: None,
            limit,
            cancel,
        });
        let (ids, err) = {
            let mut add_text = |text: &str| cell.borrow_mut().add_text(text);
            let mut add_special = |token: &str| cell.borrow_mut().add_special(token);
            add_special("<|im_start|>");
            add_text(&format!("system\nReasoning effort is set to {}.", r.effort));
            crate::tools::render_tools(r, &mut add_text, &mut add_special);
            add_special("<|im_end|>");
            add_text("\n");
            for message in &r.messages {
                if cell.borrow().err.is_some() {
                    break;
                }
                let mut role = message.role.as_str();
                if role == "developer" {
                    role = "system";
                }
                add_special("<|im_start|>");
                if role == "assistant" {
                    add_text("assistant\n");
                    add_special("<think>");
                    add_text(message.reasoning.trim());
                    add_special("</think>");
                    add_text(message.content.trim());
                    for call in &message.tool_calls {
                        crate::tools::render_function_call(call, &mut add_text, &mut add_special);
                    }
                } else {
                    if message.parts.is_empty() {
                        add_text(&format!("{role}\n{}", message.content));
                    } else {
                        let mut text = String::new();
                        text.push_str(role);
                        text.push('\n');
                        for part in &message.parts {
                            if !part.image {
                                text.push_str(&part.text);
                                continue;
                            }
                            add_text(&text);
                            text.clear();
                            add_special("<|vision_start|>");
                            add_image_rows(&cell, part, "<|image_pad|>", &image_pad);
                            add_special("<|vision_end|>");
                        }
                        add_text(&text);
                    }
                    if role == "tool" {
                        add_text("\n");
                    }
                }
                add_special("<|im_end|>");
                add_text("\n");
            }
            add_special("<|im_start|>");
            add_text("assistant\n");
            add_special("<think>");
            if r.effort == "off" || !r.policy.forced.is_empty() {
                add_special("</think>");
            }
            if !r.policy.forced.is_empty() {
                add_special("<tool_call>");
                add_text(&format!("\n{}", r.policy.forced));
            }
            let state = cell.into_inner();
            (state.ids, state.err)
        };
        r.image_pad = image_pad.get();
        match err {
            Some(err) => Err(err),
            None => Ok(ids),
        }
    }

    fn inkling_request_prompt(
        &self,
        r: &mut ChatRequest,
        limit: isize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<usize>, AppError> {
        let image_pad = Cell::new(r.image_pad);
        let cell = RefCell::new(PromptState {
            tok: self,
            ids: Vec::new(),
            err: None,
            limit,
            cancel,
        });
        let result = {
            let add_text = |text: &str| cell.borrow_mut().add_text(text);
            let add_special = |token: &str| cell.borrow_mut().add_special(token);
            let picture = |part: &ContentPart| {
                add_image_rows(&cell, part, "<|unused_200054|>", &image_pad);
            };
            crate::inkling::inkling_prompt(r, add_text, add_special, picture)
        };
        r.image_pad = image_pad.get();
        result?;
        let state = cell.into_inner();
        match state.err {
            Some(err) => Err(err),
            None => Ok(state.ids),
        }
    }
}

struct PromptState<'a> {
    tok: &'a Tokenizer,
    ids: Vec<usize>,
    err: Option<AppError>,
    limit: isize,
    cancel: &'a dyn Fn() -> bool,
}

impl<'a> PromptState<'a> {
    fn add_text(&mut self, text: &str) {
        if self.err.is_some() {
            return;
        }
        match self
            .tok
            .encode_text(&mut self.ids, text, self.limit, self.cancel)
        {
            Ok(()) => {}
            Err(err) => self.err = Some(err),
        }
    }

    fn add_special(&mut self, token: &str) {
        if self.err.is_some() {
            return;
        }
        if self.ids.len() as i128 >= self.limit as i128 {
            self.err = Some(AppError::PromptTooLong);
            return;
        }
        match self.tok.special_id(token) {
            Some(id) => self.ids.push(id),
            None => {
                self.err = Some(AppError::other(format!(
                    "missing tokenizer control {token}"
                )))
            }
        }
    }
}

fn add_image_rows(
    state: &RefCell<PromptState<'_>>,
    part: &ContentPart,
    token: &str,
    image_pad: &Cell<i64>,
) {
    let invalid = {
        let mut st = state.borrow_mut();
        let remaining = st.limit as i128 - st.ids.len() as i128;
        if part.rows <= 0 || part.rows as i128 > remaining {
            st.err = Some(AppError::PromptTooLong);
            true
        } else {
            false
        }
    };
    if invalid {
        return;
    }
    for _ in 0..part.rows {
        state.borrow_mut().add_special(token);
    }
    let pad = state
        .borrow()
        .tok
        .special_id(token)
        .map(|id| id as i64)
        .unwrap_or(0);
    image_pad.set(pad);
}

const ASCII_OTHER: u8 = 0;
const ASCII_LETTER: u8 = 1;
const ASCII_DIGIT: u8 = 2;
const ASCII_SPACE: u8 = 3;
const ASCII_CONTROL: u8 = 4;
const ASCII_NEWLINE: u8 = 5;

const fn build_ascii_class() -> [u8; 128] {
    let mut table = [0u8; 128];
    let mut i = 0usize;
    while i < 128 {
        table[i] = if (i >= b'a' as usize && i <= b'z' as usize)
            || (i >= b'A' as usize && i <= b'Z' as usize)
        {
            ASCII_LETTER
        } else if i >= b'0' as usize && i <= b'9' as usize {
            ASCII_DIGIT
        } else if i == b' ' as usize {
            ASCII_SPACE
        } else if i == b'\r' as usize || i == b'\n' as usize {
            ASCII_NEWLINE
        } else if i >= 0x09 && i <= 0x0d {
            ASCII_CONTROL
        } else {
            ASCII_OTHER
        };
        i += 1;
    }
    table
}

const ASCII_CLASS: [u8; 128] = build_ascii_class();

fn qwen_pieces() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"^(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|^[^\r\n\pL\pN]?[\pL\pM]+|^\pN|^ ?[^\pZ\x09-\x0d\x{85}\pL\pM\pN]+[\r\n]*|^[\pZ\x09-\x0d\x{85}]*[\r\n]+"#)
            .expect("valid Qwen split regex")
    })
}

fn inkling_pieces() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"^(?:[^\r\n\pL\pN]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\pM]*[\p{Ll}\p{Lm}\p{Lo}\pM]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\pL\pN]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\pM]+[\p{Ll}\p{Lm}\p{Lo}\pM]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\pN{1,3}| ?[^\pZ\x09-\x0d\x{85}\pL\pN]+[\r\n/]*|[\pZ\x09-\x0d\x{85}]*[\r\n]+)"#)
            .expect("valid Inkling split regex")
    })
}

fn split_piece(s: &str, pattern: &Regex) -> usize {
    pattern
        .find(s)
        .map(|m| m.end())
        .unwrap_or_else(|| split_space(s))
}

fn split_space(s: &str) -> usize {
    let mut last = 0usize;
    let mut end = 0usize;
    for (i, r) in s.char_indices() {
        if !r.is_whitespace() {
            if last > 0 {
                return last;
            }
            break;
        }
        last = i;
        end = i + r.len_utf8();
    }
    if end == 0 {
        end = s.chars().next().map(char::len_utf8).unwrap_or(0);
    }
    end
}

fn split_qwen(s: &str) -> usize {
    match split_qwen_ascii(s) {
        Some(n) => n,
        None => split_piece(s, qwen_pieces()),
    }
}

fn split_qwen_ascii(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return Some(0);
    }
    let c = bytes[0];
    if c >= 128 {
        return None;
    }
    let class = |i: usize| -> (u8, bool) {
        if i >= bytes.len() {
            return (ASCII_OTHER, false);
        }
        if bytes[i] >= 128 {
            return (0, false);
        }
        (ASCII_CLASS[bytes[i] as usize], true)
    };
    let run = |start: usize, want: u8| -> Option<usize> {
        let mut i = start;
        while i < bytes.len() {
            if bytes[i] >= 128 {
                return None;
            }
            if ASCII_CLASS[bytes[i] as usize] != want {
                break;
            }
            i += 1;
        }
        Some(i)
    };
    let lower = |i: usize| -> u8 {
        if i < bytes.len() {
            bytes[i] | 0x20
        } else {
            0
        }
    };
    if c == b'\'' {
        match lower(1) {
            b's' | b't' | b'm' | b'd' => return Some(2),
            b'r' | b'v' if lower(2) == b'e' => return Some(3),
            b'l' if lower(2) == b'l' => return Some(3),
            _ => {}
        }
    }
    let first = ASCII_CLASS[c as usize];
    if first == ASCII_LETTER {
        return run(1, ASCII_LETTER);
    }
    if first != ASCII_DIGIT && first != ASCII_NEWLINE {
        let (next, ascii) = class(1);
        if bytes.len() > 1 && !ascii {
            return None;
        }
        if next == ASCII_LETTER {
            return run(2, ASCII_LETTER);
        }
    }
    if first == ASCII_DIGIT {
        return Some(1);
    }
    let at = if c == b' ' { 1 } else { 0 };
    let (next, ascii) = class(at);
    if next == ASCII_OTHER && (ascii || (at < bytes.len() && bytes[at] < 128)) {
        let mut end = run(at + 1, ASCII_OTHER)?;
        while end < bytes.len() && (bytes[end] == b'\r' || bytes[end] == b'\n') {
            end += 1;
        }
        return Some(end);
    } else if at < bytes.len() && !ascii {
        return None;
    }
    let mut end = 0usize;
    while end < bytes.len() {
        let b = bytes[end];
        if b >= 128 {
            return None;
        }
        let kind = ASCII_CLASS[b as usize];
        if kind != ASCII_SPACE && kind != ASCII_CONTROL && kind != ASCII_NEWLINE {
            break;
        }
        end += 1;
    }
    if end == 0 {
        return None;
    }
    for i in (0..end).rev() {
        if bytes[i] == b'\r' || bytes[i] == b'\n' {
            return Some(i + 1);
        }
    }
    if end == bytes.len() {
        return Some(end);
    }
    if end > 1 {
        return Some(end - 1);
    }
    Some(1)
}

pub fn pre_tokenize(s: &str, inkling: bool) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = s;
    while !rest.is_empty() {
        let n = if inkling {
            split_piece(rest, inkling_pieces())
        } else {
            split_qwen(rest)
        };
        if n == 0 || n > rest.len() {
            break;
        }
        out.push(&rest[..n]);
        rest = &rest[n..];
    }
    out
}

#[derive(Clone, Copy, Default)]
struct Symbol {
    prev: i32,
    next: i32,
    id: i32,
    rank: i32,
    heap_index: i32,
    merged: i32,
}

#[derive(Default)]
struct BpeScratch {
    symbols: Vec<Symbol>,
    heap: Vec<i32>,
}

fn update_candidate(scratch: &mut BpeScratch, i: i32, n: usize, ranks: &FxHashMap<u64, MergeRule>) {
    if i < 0 {
        return;
    }
    let iu = i as usize;
    let next = scratch.symbols[iu].next;
    let mut found = None;
    if next >= 0 && (next as usize) < n {
        let left_id = scratch.symbols[iu].id;
        let right_id = scratch.symbols[next as usize].id;
        found = ranks.get(&pair_key(left_id, right_id)).copied();
    }
    let Some(rule) = found else {
        let heap_index = scratch.symbols[iu].heap_index;
        if heap_index >= 0 {
            scratch.remove(heap_index as usize);
        }
        return;
    };
    scratch.symbols[iu].rank = rule.rank;
    scratch.symbols[iu].merged = rule.id;
    let heap_index = scratch.symbols[iu].heap_index;
    if heap_index >= 0 {
        scratch.fix(heap_index as usize);
    } else {
        scratch.push(i);
    }
}

impl BpeScratch {
    fn less(&self, a: i32, b: i32) -> bool {
        let x = self.symbols[a as usize].rank;
        let y = self.symbols[b as usize].rank;
        x < y || (x == y && a < b)
    }

    fn swap(&mut self, i: usize, j: usize) {
        let a = self.heap[i];
        let b = self.heap[j];
        self.heap[i] = b;
        self.heap[j] = a;
        self.symbols[a as usize].heap_index = j as i32;
        self.symbols[b as usize].heap_index = i as i32;
    }

    fn up(&mut self, mut j: usize) {
        while j > 0 {
            let i = (j - 1) / 2;
            if !self.less(self.heap[j], self.heap[i]) {
                break;
            }
            self.swap(i, j);
            j = i;
        }
    }

    fn down(&mut self, mut i: usize) -> bool {
        let start = i;
        let n = self.heap.len();
        loop {
            let left = 2 * i + 1;
            if left >= n {
                break;
            }
            let mut j = left;
            let right = left + 1;
            if right < n && self.less(self.heap[right], self.heap[left]) {
                j = right;
            }
            if !self.less(self.heap[j], self.heap[i]) {
                break;
            }
            self.swap(i, j);
            i = j;
        }
        i > start
    }

    fn push(&mut self, symbol: i32) {
        self.symbols[symbol as usize].heap_index = self.heap.len() as i32;
        self.heap.push(symbol);
        self.up(self.heap.len() - 1);
    }

    fn remove(&mut self, i: usize) -> i32 {
        let last = self.heap.len() - 1;
        let symbol = self.heap[i];
        if last != i {
            self.swap(i, last);
        }
        self.heap.truncate(last);
        self.symbols[symbol as usize].heap_index = -1;
        if last != i && !self.down(i) {
            self.up(i);
        }
        symbol
    }

    fn fix(&mut self, i: usize) {
        if !self.down(i) {
            self.up(i);
        }
    }
}
