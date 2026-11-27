//! Prompt rendering with the model's own Jinja chat template (from GGUF
//! metadata), tokenizer abstraction, and output parsing (reasoning blocks,
//! tool calls).

use anyhow::{Context, Result};
use ft_gguf::{Gguf, Value};
use serde_json::{json, Value as Json};

pub trait Codec: Send + Sync {
    fn encode(&self, text: &str) -> Vec<u32>;
    fn token_bytes(&self, id: u32) -> Vec<u8>;
    fn is_stop(&self, id: u32) -> bool;
    fn bos_text(&self) -> String;
    fn eos_text(&self) -> String;
}

impl Codec for ft_llm::bpe::BpeTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        ft_llm::bpe::BpeTokenizer::encode(self, text)
    }
    fn token_bytes(&self, id: u32) -> Vec<u8> {
        ft_llm::bpe::BpeTokenizer::token_bytes(self, id)
    }
    fn is_stop(&self, id: u32) -> bool {
        self.stops.contains(&id)
    }
    fn bos_text(&self) -> String {
        self.bos.map(|b| self.vocab[b as usize].clone()).unwrap_or_default()
    }
    fn eos_text(&self) -> String {
        self.vocab[self.eos as usize].clone()
    }
}

pub struct ChatTemplate {
    env: minijinja::Environment<'static>,
}

fn raise_exception(msg: String) -> std::result::Result<String, minijinja::Error> {
    Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
}

impl ChatTemplate {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let src = g
            .meta
            .get("tokenizer.chat_template")
            .and_then(Value::as_str)
            .context("GGUF has no tokenizer.chat_template")?
            .to_string();
        Self::from_source(src)
    }
    pub fn from_source(src: String) -> Result<Self> {
        let mut env = minijinja::Environment::new();
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", |fmt: String| -> String {
            let _ = fmt;
            "2026-11-27".to_string()
        });
        env.add_template_owned("chat", src)?;
        Ok(Self { env })
    }
    pub fn render(&self, messages: &Json, tools: Option<&Json>, enable_thinking: bool, codec: &dyn Codec) -> Result<String> {
        let t = self.env.get_template("chat")?;
        let ctx = json!({
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": true,
            "enable_thinking": enable_thinking,
            "bos_token": codec.bos_text(),
            "eos_token": codec.eos_text(),
        });
        Ok(t.render(minijinja::Value::from_serialize(&ctx))?)
    }
}

/// Normalize OpenAI message content (string or array of parts) to plain
/// text parts the templates understand; keep tool_calls/arguments as
/// objects (templates iterate them).
pub fn normalize_messages(msgs: &Json) -> Json {
    let mut out = Vec::new();
    for m in msgs.as_array().cloned().unwrap_or_default() {
        let mut m = m;
        if let Some(arr) = m.get("content").and_then(Json::as_array) {
            let text: String = arr
                .iter()
                .filter_map(|p| p.get("text").and_then(Json::as_str))
                .collect::<Vec<_>>()
                .join("");
            m["content"] = Json::String(text);
        }
        if m.get("content").map_or(true, Json::is_null) {
            m["content"] = Json::String(String::new());
        }
        if let Some(tcs) = m.get_mut("tool_calls").and_then(Json::as_array_mut) {
            for tc in tcs {
                if let Some(f) = tc.get_mut("function") {
                    if let Some(s) = f.get("arguments").and_then(Json::as_str) {
                        if let Ok(v) = serde_json::from_str::<Json>(s) {
                            f["arguments"] = v;
                        }
                    }
                }
            }
        }
        out.push(m);
    }
    Json::Array(out)
}

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}

/// Parse tool calls in either Qwen3.5 XML form
///   <tool_call><function=NAME><parameter=P>v</parameter></function></tool_call>
/// or Hermes JSON form <tool_call>{"name":..,"arguments":{..}}</tool_call>.
/// Returns (content before the first call, calls).
pub fn parse_tool_calls(text: &str) -> (String, Vec<ToolCall>) {
    let Some(first) = text.find("<tool_call>") else {
        return (text.to_string(), vec![]);
    };
    let content = text[..first].trim_end().to_string();
    let mut calls = Vec::new();
    let mut rest = &text[first..];
    while let Some(s) = rest.find("<tool_call>") {
        let body_start = s + "<tool_call>".len();
        let end = rest[body_start..].find("</tool_call>").map(|e| body_start + e).unwrap_or(rest.len());
        let body = rest[body_start..end].trim();
        if let Some(fs) = body.find("<function=") {
            let after = &body[fs + "<function=".len()..];
            let name_end = after.find('>').unwrap_or(after.len());
            let name = after[..name_end].trim().to_string();
            let mut args = serde_json::Map::new();
            let mut p = &after[name_end.min(after.len())..];
            while let Some(ps) = p.find("<parameter=") {
                let a = &p[ps + "<parameter=".len()..];
                let ne = a.find('>').unwrap_or(a.len());
                let pname = a[..ne].trim().to_string();
                let v = &a[(ne + 1).min(a.len())..];
                let ve = v.find("</parameter>").unwrap_or(v.len());
                let raw = v[..ve].trim_matches('\n');
                let val = serde_json::from_str::<Json>(raw).unwrap_or_else(|_| Json::String(raw.to_string()));
                args.insert(pname, val);
                p = &v[ve..];
            }
            calls.push(ToolCall { name, arguments: Json::Object(args).to_string() });
        } else if let Ok(v) = serde_json::from_str::<Json>(body) {
            let name = v.get("name").and_then(Json::as_str).unwrap_or("").to_string();
            let args = v.get("arguments").cloned().unwrap_or(json!({}));
            let arguments = if let Some(s) = args.as_str() { s.to_string() } else { args.to_string() };
            calls.push(ToolCall { name, arguments });
        }
        rest = &rest[(end + "</tool_call>".len()).min(rest.len())..];
    }
    (content, calls)
}

/// Streaming splitter for `<think>…</think>` reasoning. `in_think` starts
/// true when the prompt already opened the block.
pub struct ThinkSplitter {
    pub in_think: bool,
    buf: String,
}

pub enum Piece {
    Reasoning(String),
    Content(String),
}

impl ThinkSplitter {
    pub fn new(in_think: bool) -> Self {
        Self { in_think, buf: String::new() }
    }
    /// Feed text; returns pieces safe to emit (holds back a possible
    /// partial tag).
    pub fn push(&mut self, s: &str, out: &mut Vec<Piece>) {
        self.buf.push_str(s);
        loop {
            let tag = if self.in_think { "</think>" } else { "<think>" };
            if let Some(i) = self.buf.find(tag) {
                let before = self.buf[..i].to_string();
                self.emit(before, out);
                self.buf.drain(..i + tag.len());
                self.in_think = !self.in_think;
                if !self.in_think {
                    // drop the blank lines after </think>
                    let trimmed = self.buf.trim_start_matches('\n').to_string();
                    self.buf = trimmed;
                }
                continue;
            }
            // hold back a suffix that could start the tag
            let mut keep = 0;
            for k in 1..tag.len() {
                if self.buf.ends_with(&tag[..k]) {
                    keep = k;
                }
            }
            let cut = self.buf.len() - keep;
            if cut > 0 && self.buf.is_char_boundary(cut) {
                let emit = self.buf[..cut].to_string();
                self.buf.drain(..cut);
                self.emit(emit, out);
            }
            break;
        }
    }
    pub fn finish(&mut self, out: &mut Vec<Piece>) {
        let rest = std::mem::take(&mut self.buf);
        self.emit(rest, out);
    }
    fn emit(&self, s: String, out: &mut Vec<Piece>) {
        if s.is_empty() {
            return;
        }
        out.push(if self.in_think { Piece::Reasoning(s) } else { Piece::Content(s) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qwen_xml_tool_call() {
        let t = "Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let (c, calls) = parse_tool_calls(t);
        assert_eq!(c, "Let me check.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        let a: Json = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(a["city"], "Paris");
        assert_eq!(a["days"], 3);
    }

    #[test]
    fn parses_hermes_json_tool_call() {
        let t = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 1}}\n</tool_call>";
        let (_, calls) = parse_tool_calls(t);
        assert_eq!(calls[0].name, "f");
        assert_eq!(calls[0].arguments, "{\"x\":1}");
    }

    #[test]
    fn think_splitter_streams_across_tag_boundaries() {
        let mut s = ThinkSplitter::new(true);
        let mut out = vec![];
        for ch in ["Hmm, ", "let me th", "ink.</th", "ink>\n\nThe answer", " is 4."] {
            s.push(ch, &mut out);
        }
        s.finish(&mut out);
        let (mut r, mut c) = (String::new(), String::new());
        for p in out {
            match p {
                Piece::Reasoning(x) => r += &x,
                Piece::Content(x) => c += &x,
            }
        }
        assert_eq!(r, "Hmm, let me think.");
        assert_eq!(c, "The answer is 4.");
    }
}
