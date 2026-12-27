use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use serde::Serialize;

use crate::error::{PocketError, Result};
use crate::gguf::GgufFile;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TokenizerKind {
    SentencePiece,
    ByteBpe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ChatTemplate {
    ChatMl,
    Llama3,
    Gemma,
    Mistral,
    Phi3,
    MuseGlimmer,
    Inkling2,
    Lfm3,
    MiniCpm5,
    Raw,
}

impl ChatTemplate {
    pub fn name(self) -> &'static str {
        match self {
            Self::ChatMl => "ChatML",
            Self::Llama3 => "Llama-3",
            Self::Gemma => "Gemma",
            Self::Mistral => "Mistral",
            Self::Phi3 => "Phi-3",
            Self::MuseGlimmer => "Muse-ATEM",
            Self::Inkling2 => "Inkling-2",
            Self::Lfm3 => "LFM3",
            Self::MiniCpm5 => "MiniCPM5",
            Self::Raw => "Raw",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub struct Tokenizer {
    pub kind: TokenizerKind,
    pub chat_template: ChatTemplate,
    /// Raw token strings as stored in GGUF (UTF-8 lossy-safe).
    vocab: Vec<String>,
    /// Pre-decoded byte representation for each token ID (handles `▁`, `<0xHH>`, and GPT-2 byte-unicode).
    decoded_bytes: Vec<Vec<u8>>,
    /// Exact lookup from raw GGUF token string to token ID.
    token_to_id: HashMap<String, u32>,
    /// SentencePiece scores (empty for pure BPE).
    scores: Vec<f32>,
    /// BPE merge table: `(left_id, right_id) -> (rank, merged_id)`.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Special/control tokens sorted longest-first for exact splitting during encoding.
    special_tokens: Vec<(String, u32)>,
    /// Fast byte-fallback token IDs (`<0x00>` .. `<0xFF>` or single-byte GPT-2 unicode tokens).
    byte_tokens: [Option<u32>; 256],
    /// GPT-2 byte -> unicode char table (used for `ByteBpe`).
    byte_to_char: [char; 256],
    pub bos_id: Option<u32>,
    pub eos_id: u32,
    pub eot_ids: Vec<u32>,
    pub unk_id: u32,
    pub add_bos: bool,
    pub add_space_prefix: bool,
}

impl Tokenizer {
    /// Construct a tokenizer directly from zero-copy GGUF metadata spans.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model_str = gguf.meta_str("tokenizer.ggml.model").unwrap_or("llama");
        let kind = match model_str {
            "gpt2" => TokenizerKind::ByteBpe,
            _ => TokenizerKind::SentencePiece,
        };

        let token_iter = gguf
            .meta_string_array_iter("tokenizer.ggml.tokens")
            .ok_or_else(|| PocketError::MissingMetadata("tokenizer.ggml.tokens".into()))?;

        let vocab_len = token_iter.len();
        let mut vocab = Vec::with_capacity(vocab_len);
        let mut token_to_id = HashMap::with_capacity(vocab_len);
        for (idx, raw) in token_iter.enumerate() {
            let s = String::from_utf8_lossy(raw).into_owned();
            token_to_id.entry(s.clone()).or_insert(idx as u32);
            vocab.push(s);
        }

        let scores = gguf
            .meta_f32_array("tokenizer.ggml.scores")
            .unwrap_or_else(|| vec![0.0; vocab_len]);
        let token_types = gguf
            .meta_i32_array("tokenizer.ggml.token_type")
            .unwrap_or_else(|| vec![1; vocab_len]);

        let (byte_to_char, char_to_byte) = gpt2_byte_unicode_tables();

        let mut decoded_bytes = Vec::with_capacity(vocab_len);
        let mut byte_tokens = [None; 256];
        let mut special_tokens = Vec::new();

        for (idx, tok) in vocab.iter().enumerate() {
            let id = idx as u32;
            let ttype = token_types.get(idx).copied().unwrap_or(1);
            let is_special = ttype == 3 || ttype == 4; // CONTROL or USER_DEFINED
            // Preserve `<think>` / `</think>` reasoning delimiters so UIs can render collapsible thought blocks.
            let passthrough_special = is_special && matches!(tok.as_str(), "<think>" | "</think>");

            if is_special && !tok.is_empty() {
                special_tokens.push((tok.clone(), id));
            }

            if kind == TokenizerKind::ByteBpe {
                if passthrough_special {
                    decoded_bytes.push(tok.as_bytes().to_vec());
                } else if is_special {
                    decoded_bytes.push(Vec::new());
                } else {
                    let mut bytes = Vec::with_capacity(tok.len());
                    let mut ok = true;
                    for ch in tok.chars() {
                        if let Some(&b) = char_to_byte.get(&ch) {
                            bytes.push(b);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        if bytes.len() == 1 && byte_tokens[bytes[0] as usize].is_none() {
                            byte_tokens[bytes[0] as usize] = Some(id);
                        }
                        decoded_bytes.push(bytes);
                    } else {
                        decoded_bytes.push(tok.as_bytes().to_vec());
                    }
                }
            } else {
                // SentencePiece decoding: `<0xHH>` -> single byte, `▁` -> ASCII space
                if let Some(b) = parse_spm_byte_token(tok) {
                    byte_tokens[b as usize] = Some(id);
                    decoded_bytes.push(vec![b]);
                } else if passthrough_special {
                    decoded_bytes.push(tok.as_bytes().to_vec());
                } else if is_special {
                    decoded_bytes.push(Vec::new());
                } else {
                    decoded_bytes.push(tok.replace('\u{2581}', " ").into_bytes());
                }
            }
        }

        // Sort special tokens longest-first so `<|start_header_id|>` matches before shorter prefixes.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        // Parse BPE merges into compact `(left_id, right_id) -> (rank, merged_id)` lookup table.
        let mut merges = HashMap::new();
        if let Some(merge_iter) = gguf.meta_string_array_iter("tokenizer.ggml.merges") {
            merges.reserve(merge_iter.len());
            for (rank, raw) in merge_iter.enumerate() {
                if let Ok(line) = std::str::from_utf8(raw) {
                    if let Some((a, b)) = line.split_once(' ') {
                        if let (Some(&aid), Some(&bid)) = (token_to_id.get(a), token_to_id.get(b)) {
                            let mut combined = String::with_capacity(a.len() + b.len());
                            combined.push_str(a);
                            combined.push_str(b);
                            if let Some(&mid) = token_to_id.get(&combined) {
                                merges.entry((aid, bid)).or_insert((rank as u32, mid));
                            }
                        }
                    }
                }
            }
        }

        let bos_id = gguf.meta_u64("tokenizer.ggml.bos_token_id").map(|v| v as u32);
        let eos_id = gguf
            .meta_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32)
            .unwrap_or(2);
        let unk_id = gguf
            .meta_u64("tokenizer.ggml.unknown_token_id")
            .map(|v| v as u32)
            .unwrap_or(0);

        let add_bos = gguf
            .meta_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(kind == TokenizerKind::SentencePiece && bos_id.is_some());
        let add_space_prefix = gguf
            .meta_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(kind == TokenizerKind::SentencePiece);

        // Collect all end-of-turn / stop token IDs present in this vocab.
        let mut eot_ids = vec![eos_id];
        if let Some(eot_meta) = gguf.meta_u64("tokenizer.ggml.eot_token_id") {
            let eid = eot_meta as u32;
            if !eot_ids.contains(&eid) {
                eot_ids.push(eid);
            }
        }
        for stop_tok in [
            "<|eot_id|>",
            "<|im_end|>",
            "<end_of_turn>",
            "<|end|>",
            "<|endoftext|>",
            "<|eot|>",
            "<|content_model_end_sampling|>",
            "</s>",
        ] {
            if let Some(&id) = token_to_id.get(stop_tok) {
                if !eot_ids.contains(&id) {
                    eot_ids.push(id);
                }
            }
        }

        let chat_template = detect_chat_template(gguf, &token_to_id);
        if chat_template == ChatTemplate::MuseGlimmer {
            if let Some(&id) = token_to_id.get("<|start|>") {
                if !eot_ids.contains(&id) {
                    eot_ids.push(id);
                }
            }
        }
        if chat_template == ChatTemplate::Inkling2 {
            if let Some(&id) = token_to_id.get("<|end_message|>") {
                if !eot_ids.contains(&id) {
                    eot_ids.push(id);
                }
            }
        }

        Ok(Self {
            kind,
            chat_template,
            vocab,
            decoded_bytes,
            token_to_id,
            scores,
            merges,
            special_tokens,
            byte_tokens,
            byte_to_char,
            bos_id,
            eos_id,
            eot_ids,
            unk_id,
            add_bos,
            add_space_prefix,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn token_str(&self, id: u32) -> &str {
        self.vocab
            .get(id as usize)
            .map(|s| s.as_str())
            .unwrap_or("")
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.decoded_bytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.eot_ids.contains(&id)
    }

    /// Encode text into token IDs. Honors embedded special tokens (e.g. `<|im_start|>`).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if add_bos {
            if let Some(bos) = self.bos_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }

        // Split around exact special tokens first.
        let mut cursor = 0usize;
        let mut first_plain_segment = true;
        while cursor < text.len() {
            if let Some((pos, len, sid)) = self.find_next_special(&text[cursor..]) {
                if pos > 0 {
                    self.encode_plain(&text[cursor..cursor + pos], first_plain_segment, &mut out);
                }
                out.push(sid);
                cursor += pos + len;
                first_plain_segment = false;
            } else {
                self.encode_plain(&text[cursor..], first_plain_segment, &mut out);
                break;
            }
        }
        out
    }

    fn find_next_special(&self, s: &str) -> Option<(usize, usize, u32)> {
        if self.special_tokens.is_empty() || !s.contains('<') && !s.contains('[') {
            return None;
        }
        let mut best: Option<(usize, usize, u32)> = None;
        for (tok, id) in &self.special_tokens {
            if let Some(pos) = s.find(tok.as_str()) {
                match best {
                    None => best = Some((pos, tok.len(), *id)),
                    Some((bpos, blen, _)) if pos < bpos || (pos == bpos && tok.len() > blen) => {
                        best = Some((pos, tok.len(), *id));
                    }
                    _ => {}
                }
                if pos == 0 {
                    // special_tokens are sorted longest-first, so pos==0 is optimal.
                    break;
                }
            }
        }
        best
    }

    fn encode_plain(&self, text: &str, is_start: bool, out: &mut Vec<u32>) {
        match self.kind {
            TokenizerKind::SentencePiece => self.encode_spm(text, is_start, out),
            TokenizerKind::ByteBpe => self.encode_bpe(text, out),
        }
    }

    fn encode_spm(&self, text: &str, is_start: bool, out: &mut Vec<u32>) {
        let mut normalized = String::with_capacity(text.len() + 8);
        if is_start && self.add_space_prefix && !text.starts_with('\u{2581}') {
            normalized.push('\u{2581}');
        }
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push('\u{2581}');
            } else {
                normalized.push(ch);
            }
        }

        // Build doubly-linked symbol list over initial UTF-8 chars (or byte fallback).
        #[derive(Clone)]
        struct Sym {
            text: String,
            id: u32,
            prev: isize,
            next: isize,
            alive: bool,
        }

        let mut syms: Vec<Sym> = Vec::with_capacity(normalized.len());
        let mut buf = [0u8; 4];
        for ch in normalized.chars() {
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.token_to_id.get(s) {
                let idx = syms.len() as isize;
                syms.push(Sym {
                    text: s.to_owned(),
                    id,
                    prev: idx - 1,
                    next: idx + 1,
                    alive: true,
                });
            } else {
                for &b in s.as_bytes() {
                    let id = self.byte_tokens[b as usize].unwrap_or(self.unk_id);
                    let idx = syms.len() as isize;
                    syms.push(Sym {
                        text: self.vocab.get(id as usize).cloned().unwrap_or_default(),
                        id,
                        prev: idx - 1,
                        next: idx + 1,
                        alive: true,
                    });
                }
            }
        }
        if syms.is_empty() {
            return;
        }
        syms.last_mut().unwrap().next = -1;

        #[derive(Clone, Copy)]
        struct Candidate {
            score: f32,
            left: usize,
            right: usize,
            left_len: usize,
            right_len: usize,
            merged_id: u32,
        }
        impl PartialEq for Candidate {
            fn eq(&self, other: &Self) -> bool {
                self.score.to_bits() == other.score.to_bits() && self.left == other.left
            }
        }
        impl Eq for Candidate {}
        impl PartialOrd for Candidate {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Candidate {
            fn cmp(&self, other: &Self) -> Ordering {
                self.score
                    .total_cmp(&other.score)
                    .then_with(|| other.left.cmp(&self.left))
            }
        }

        let mut heap = BinaryHeap::with_capacity(syms.len());
        let mut combined = String::new();
        let try_push = |left: usize,
                        right: usize,
                        syms: &[Sym],
                        combined: &mut String,
                        heap: &mut BinaryHeap<Candidate>| {
            combined.clear();
            combined.push_str(&syms[left].text);
            combined.push_str(&syms[right].text);
            if let Some(&mid) = self.token_to_id.get(combined.as_str()) {
                let score = self.scores.get(mid as usize).copied().unwrap_or(0.0);
                heap.push(Candidate {
                    score,
                    left,
                    right,
                    left_len: syms[left].text.len(),
                    right_len: syms[right].text.len(),
                    merged_id: mid,
                });
            }
        };

        for i in 0..syms.len().saturating_sub(1) {
            try_push(i, i + 1, &syms, &mut combined, &mut heap);
        }

        while let Some(cand) = heap.pop() {
            if !syms[cand.left].alive
                || !syms[cand.right].alive
                || syms[cand.left].next != cand.right as isize
                || syms[cand.left].text.len() != cand.left_len
                || syms[cand.right].text.len() != cand.right_len
            {
                continue;
            }
            let right_text = std::mem::take(&mut syms[cand.right].text);
            syms[cand.left].text.push_str(&right_text);
            syms[cand.left].id = cand.merged_id;
            syms[cand.right].alive = false;

            let next = syms[cand.right].next;
            syms[cand.left].next = next;
            if next >= 0 {
                syms[next as usize].prev = cand.left as isize;
                try_push(cand.left, next as usize, &syms, &mut combined, &mut heap);
            }
            let prev = syms[cand.left].prev;
            if prev >= 0 {
                try_push(prev as usize, cand.left, &syms, &mut combined, &mut heap);
            }
        }

        let mut idx = 0isize;
        while idx >= 0 {
            let s = &syms[idx as usize];
            if s.alive {
                out.push(s.id);
            }
            idx = s.next;
        }
    }

    fn encode_bpe(&self, text: &str, out: &mut Vec<u32>) {
        // Fast pre-tokenization matching GPT-2 / Llama-3 / Qwen2 word + whitespace + number chunks.
        for chunk in pretokenize_bpe(text) {
            self.encode_bpe_chunk(chunk, out);
        }
    }

    fn encode_bpe_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        // Fast path: whole mapped chunk exists directly in vocab!
        let mut mapped = String::with_capacity(chunk.len() * 2);
        for &b in chunk.as_bytes() {
            mapped.push(self.byte_to_char[b as usize]);
        }
        if let Some(&id) = self.token_to_id.get(&mapped) {
            out.push(id);
            return;
        }

        let mut ids: Vec<u32> = Vec::with_capacity(chunk.len());
        for &b in chunk.as_bytes() {
            if let Some(id) = self.byte_tokens[b as usize] {
                ids.push(id);
            } else {
                let mut tmp = [0u8; 4];
                let s = self.byte_to_char[b as usize].encode_utf8(&mut tmp);
                ids.push(*self.token_to_id.get(s).unwrap_or(&self.unk_id));
            }
        }

        if ids.len() < 2 || self.merges.is_empty() {
            out.extend_from_slice(&ids);
            return;
        }

        // Standard BPE merge loop on token IDs (chunks are short words, typically < 16 bytes).
        loop {
            let mut best_rank = u32::MAX;
            let mut best_pos = usize::MAX;
            let mut best_merged = 0u32;

            for i in 0..ids.len() - 1 {
                if let Some(&(rank, mid)) = self.merges.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = i;
                        best_merged = mid;
                    }
                }
            }

            if best_pos == usize::MAX {
                break;
            }
            ids[best_pos] = best_merged;
            ids.remove(best_pos + 1);
            if ids.len() < 2 {
                break;
            }
        }

        out.extend_from_slice(&ids);
    }

    /// Decode a full sequence of token IDs into a UTF-8 string.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Format a conversation using the auto-detected chat template.
    pub fn format_chat(&self, messages: &[ChatMessage]) -> String {
        match self.chat_template {
            ChatTemplate::ChatMl => {
                let mut s = String::new();
                for m in messages {
                    s.push_str("<|im_start|>");
                    s.push_str(&m.role);
                    s.push('\n');
                    s.push_str(&m.content);
                    s.push_str("<|im_end|>\n");
                }
                s.push_str("<|im_start|>assistant\n");
                s
            }
            ChatTemplate::Lfm3 => {
                let think_mode = std::env::var("POCKET_THINK").ok().as_deref() == Some("1");
                let mut s = String::from("<|startoftext|>");
                for m in messages {
                    s.push_str("<|im_start|>");
                    s.push_str(&m.role);
                    s.push('\n');
                    if m.role == "assistant" && !think_mode && !m.content.starts_with("<think>") {
                        s.push_str("<think></think>");
                    }
                    s.push_str(&m.content);
                    s.push_str("<|im_end|>\n");
                }
                // LFM3 supports both direct non-thinking (`<think></think>`) and thinking (`<think>`) modes.
                if think_mode {
                    s.push_str("<|im_start|>assistant\n<think>");
                } else {
                    s.push_str("<|im_start|>assistant\n<think></think>");
                }
                s
            }
            ChatTemplate::MiniCpm5 => {
                // Official MiniCPM5-15B-A2.5B ChatML template with explicit thinking / non-thinking
                // mode support (`enable_thinking=false` -> `<think>\n\n</think>\n\n`,
                // `enable_thinking=true` -> `<think>\n` when `POCKET_THINK=1` or user ends with `/think`).
                let env_think = std::env::var("POCKET_THINK").ok().as_deref() == Some("1");
                let last_user_think = messages
                    .iter()
                    .rev()
                    .find(|m| m.role == "user")
                    .is_some_and(|m| m.content.trim_end().ends_with("/think"));
                let think_mode = env_think || last_user_think;

                let mut s = String::new();
                for m in messages {
                    s.push_str("<|im_start|>");
                    s.push_str(&m.role);
                    s.push('\n');
                    if m.role == "assistant" {
                        if !m.content.contains("<think>") && !m.content.contains("</think>") {
                            s.push_str("<think>\n\n</think>\n\n");
                            s.push_str(m.content.trim_start_matches('\n'));
                        } else {
                            s.push_str(&m.content);
                        }
                    } else if m.role == "user" && last_user_think && m.content.trim_end().ends_with("/think") {
                        let stripped = m.content.trim_end().trim_end_matches("/think").trim_end();
                        s.push_str(stripped);
                    } else {
                        s.push_str(&m.content);
                    }
                    s.push_str("<|im_end|>\n");
                }
                if think_mode {
                    s.push_str("<|im_start|>assistant\n<think>\n");
                } else {
                    s.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
                }
                s
            }
            ChatTemplate::Llama3 => {
                let mut s = String::from("<|begin_of_text|>");
                for m in messages {
                    s.push_str("<|start_header_id|>");
                    s.push_str(&m.role);
                    s.push_str("<|end_header_id|>\n\n");
                    s.push_str(&m.content);
                    s.push_str("<|eot_id|>");
                }
                s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                s
            }
            ChatTemplate::Gemma => {
                let mut s = String::new();
                let mut sys_prefix = String::new();
                for m in messages {
                    if m.role == "system" {
                        sys_prefix.push_str(&m.content);
                        sys_prefix.push_str("\n\n");
                        continue;
                    }
                    let role = if m.role == "assistant" {
                        "model"
                    } else {
                        "user"
                    };
                    s.push_str("<start_of_turn>");
                    s.push_str(role);
                    s.push('\n');
                    if role == "user" && !sys_prefix.is_empty() {
                        s.push_str(&sys_prefix);
                        sys_prefix.clear();
                    }
                    s.push_str(&m.content);
                    s.push_str("<end_of_turn>\n");
                }
                s.push_str("<start_of_turn>model\n");
                s
            }
            ChatTemplate::Mistral => {
                let mut s = String::new();
                let mut sys = String::new();
                for m in messages {
                    if m.role == "system" {
                        sys = m.content.clone();
                    } else if m.role == "user" {
                        s.push_str("[INST] ");
                        if !sys.is_empty() {
                            s.push_str(&sys);
                            s.push_str("\n\n");
                            sys.clear();
                        }
                        s.push_str(&m.content);
                        s.push_str(" [/INST]");
                    } else {
                        s.push_str(&m.content);
                        s.push_str("</s>");
                    }
                }
                s
            }
            ChatTemplate::Phi3 => {
                let mut s = String::new();
                for m in messages {
                    s.push_str("<|");
                    s.push_str(&m.role);
                    s.push_str("|>\n");
                    s.push_str(&m.content);
                    s.push_str("<|end|>\n");
                }
                s.push_str("<|assistant|>\n");
                s
            }
            ChatTemplate::MuseGlimmer => {
                // Direct-reply Q&A format for Muse Glimmer 1.5 Mobile (`w15872-IQ2_M`):
                // per the model card, free-form `to=self` CoT without tools has a 2.5%
                // termination rate on `w15872-IQ2_M`, so direct-reply mode yields crisp,
                // immediate answers on mobile while stopping cleanly at `<|eot|>` / `<|start|>`.
                let mut s = String::new();
                for m in messages {
                    if m.role == "system" {
                        if !m.content.trim().is_empty() {
                            s.push_str(m.content.trim());
                            s.push_str("\n\n");
                        }
                    } else if m.role == "assistant" {
                        s.push_str("Answer: ");
                        s.push_str(m.content.trim());
                        s.push_str("\n\n");
                    } else {
                        s.push_str("Question: ");
                        s.push_str(m.content.trim());
                        s.push('\n');
                    }
                }
                s.push_str("Answer:");
                s
            }
            ChatTemplate::Inkling2 => {
                // Official Thinking Machines Lab Inkling-2 chat template with native
                // `Thinking effort level: 0` for fast, direct on-device replies.
                let mut s = String::new();
                let mut effort_emitted = false;
                for m in messages {
                    if m.role == "system" {
                        s.push_str("<|message_system|><|content_text|>");
                        s.push_str(&m.content);
                        s.push_str("<|end_message|>");
                    } else {
                        if !effort_emitted {
                            s.push_str("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>");
                            effort_emitted = true;
                        }
                        if m.role == "assistant" {
                            s.push_str("<|message_model|><|content_text|>");
                            s.push_str(&m.content);
                            s.push_str("<|end_message|><|content_model_end_sampling|>");
                        } else {
                            s.push_str("<|message_user|><|content_text|>");
                            s.push_str(&m.content);
                            s.push_str("<|end_message|>");
                        }
                    }
                }
                if !effort_emitted {
                    s.push_str("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>");
                }
                s.push_str("<|message_model|><|content_text|>");
                s
            }
            ChatTemplate::Raw => {
                let mut s = String::new();
                for m in messages {
                    if m.role == "system" {
                        s.push_str(&m.content);
                        s.push_str("\n\n");
                    } else if m.role == "user" {
                        s.push_str("User: ");
                        s.push_str(&m.content);
                        s.push('\n');
                    } else {
                        s.push_str("Assistant: ");
                        s.push_str(&m.content);
                        s.push('\n');
                    }
                }
                s.push_str("Assistant:");
                s
            }
        }
    }
}

/// Incremental streaming UTF-8 token decoder so multi-byte characters (emoji, CJK) never tear.
#[derive(Default)]
pub struct DecodeStream {
    pending: Vec<u8>,
}

impl DecodeStream {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    pub fn push(&mut self, tokenizer: &Tokenizer, token_id: u32) -> String {
        self.pending
            .extend_from_slice(tokenizer.token_bytes(token_id));
        match std::str::from_utf8(&self.pending) {
            Ok(valid) => {
                let out = valid.to_owned();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                let mut out = String::new();
                if valid_up_to > 0 {
                    out.push_str(std::str::from_utf8(&self.pending[..valid_up_to]).unwrap_or(""));
                    self.pending.drain(..valid_up_to);
                }
                if let Some(err_len) = e.error_len() {
                    // Truly invalid byte sequence, emit replacement char and skip it.
                    out.push('\u{FFFD}');
                    self.pending.drain(..err_len.min(self.pending.len()));
                }
                out
            }
        }
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            String::new()
        } else {
            let s = String::from_utf8_lossy(&self.pending).into_owned();
            self.pending.clear();
            s
        }
    }
}

fn detect_chat_template(gguf: &GgufFile, token_to_id: &HashMap<String, u32>) -> ChatTemplate {
    if let Some(arch) = gguf.meta_str("general.architecture") {
        if arch == "muse-glimmer" {
            return ChatTemplate::MuseGlimmer;
        }
        if arch == "inkling2" || arch == "inkling2_loop" {
            return ChatTemplate::Inkling2;
        }
        if arch == "lfm3" {
            return ChatTemplate::Lfm3;
        }
        if arch == "minicpm5_moe" {
            return ChatTemplate::MiniCpm5;
        }
    }
    if let Some(tmpl) = gguf.meta_str("tokenizer.chat_template") {
        if tmpl.contains("<|start_header_id|>") {
            return ChatTemplate::Llama3;
        }
        if tmpl.contains("<|im_start|>") {
            return ChatTemplate::ChatMl;
        }
        if tmpl.contains("<start_of_turn>") {
            return ChatTemplate::Gemma;
        }
        if tmpl.contains("<|assistant|>") && tmpl.contains("<|end|>") {
            return ChatTemplate::Phi3;
        }
        if tmpl.contains("[INST]") {
            return ChatTemplate::Mistral;
        }
    }
    if token_to_id.contains_key("<|start_header_id|>") && token_to_id.contains_key("<|eot_id|>") {
        return ChatTemplate::Llama3;
    }
    if token_to_id.contains_key("<|im_start|>") && token_to_id.contains_key("<|im_end|>") {
        return ChatTemplate::ChatMl;
    }
    if token_to_id.contains_key("<start_of_turn>") {
        return ChatTemplate::Gemma;
    }
    if token_to_id.contains_key("<|assistant|>") && token_to_id.contains_key("<|end|>") {
        return ChatTemplate::Phi3;
    }
    if let Some(arch) = gguf.meta_str("general.architecture") {
        if arch.starts_with("gemma") {
            return ChatTemplate::Gemma;
        }
        if arch == "phi3" || arch == "phi4" {
            return ChatTemplate::Phi3;
        }
    }
    ChatTemplate::Raw
}

fn parse_spm_byte_token(tok: &str) -> Option<u8> {
    if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

/// Official GPT-2 byte <-> printable Unicode mapping.
fn gpt2_byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut is_direct = [false; 256];

    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }

    let mut next_cp = 256u32;
    for b in 0..=255u8 {
        let ch = if is_direct[b as usize] {
            b as char
        } else {
            let c = char::from_u32(next_cp).unwrap();
            next_cp += 1;
            c
        };
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

/// Regex-free fast BPE pre-tokenizer aligned with Llama-3 / Qwen2 / GPT-2 rules:
/// - Contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`)
/// - Optional leading single space + Unicode letters
/// - 1-3 digit number runs (Llama-3 / Qwen2 style)
/// - Punctuation runs (with optional leading space)
/// - Whitespace & newline runs
fn pretokenize_bpe(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let rest = &text[i..];

        // 1. English contractions starting with apostrophe
        if bytes[i] == b'\'' {
            if let Some(len) = match_contraction(rest) {
                chunks.push(&text[i..i + len]);
                i += len;
                continue;
            }
        }

        // 2. Newline runs (possibly preceded by horizontal spaces)
        if bytes[i] == b'\r' || bytes[i] == b'\n' {
            let start = i;
            while i < bytes.len() && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                i += 1;
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // 3. Space followed by letters/punctuation, OR standalone whitespace run
        let first_char = rest.chars().next().unwrap();
        if first_char == ' ' {
            let after_space = &text[i + 1..];
            if let Some(next_ch) = after_space.chars().next() {
                if next_ch.is_alphabetic() {
                    let start = i;
                    i += 1;
                    while i < bytes.len() {
                        let c = text[i..].chars().next().unwrap();
                        if c.is_alphabetic() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[start..i]);
                    continue;
                } else if !next_ch.is_whitespace() && !next_ch.is_numeric() {
                    let start = i;
                    i += 1;
                    while i < bytes.len() {
                        let c = text[i..].chars().next().unwrap();
                        if !c.is_whitespace() && !c.is_alphanumeric() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[start..i]);
                    continue;
                }
            }
            // Multiple spaces: keep trailing space attached to next token if followed by word
            let start = i;
            while i < bytes.len() && bytes[i] == b' ' {
                i += 1;
            }
            if i - start > 1 && i < bytes.len() && text[i..].chars().next().is_some_and(|c| !c.is_whitespace()) {
                i -= 1;
            }
            chunks.push(&text[start..i]);
            continue;
        }

        if first_char.is_whitespace() {
            let start = i;
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_whitespace() && c != '\r' && c != '\n' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // 4. Letter word
        if first_char.is_alphabetic() {
            let start = i;
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // 5. Digits (chunked up to 3 digits like Llama-3/Qwen2)
        if first_char.is_numeric() {
            let start = i;
            let mut count = 0;
            while i < bytes.len() && count < 3 {
                let c = text[i..].chars().next().unwrap();
                if c.is_numeric() {
                    i += c.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // 6. Punctuation / symbols
        let start = i;
        while i < bytes.len() {
            let c = text[i..].chars().next().unwrap();
            if !c.is_whitespace() && !c.is_alphanumeric() {
                i += c.len_utf8();
            } else {
                break;
            }
        }
        chunks.push(&text[start..i]);
    }

    chunks
}

fn match_contraction(s: &str) -> Option<usize> {
    let lower = s.as_bytes();
    if lower.len() >= 3 {
        let a = lower[1].to_ascii_lowercase();
        let b = lower[2].to_ascii_lowercase();
        if matches!((a, b), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    if lower.len() >= 2 {
        let a = lower[1].to_ascii_lowercase();
        if matches!(a, b's' | b't' | b'm' | b'd') {
            return Some(2);
        }
    }
    None
}
