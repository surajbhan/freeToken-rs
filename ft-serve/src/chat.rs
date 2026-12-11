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
    /// chat-marker token: the tokens before it never depend on later text
    fn is_special(&self, _id: u32) -> bool {
        false
    }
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
    fn is_special(&self, id: u32) -> bool {
        ft_llm::bpe::BpeTokenizer::is_special(self, id)
    }
}

pub struct ChatTemplate {
    env: minijinja::Environment<'static>,
    off_word: &'static str,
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
        let src = strip_generation_tags(&src);
        let mut env = minijinja::Environment::new();
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", |fmt: String| -> String {
            let _ = fmt;
            "2026-11-27".to_string()
        });
        env.add_filter("tojson", py_tojson);
        // how the template spells "no reasoning": Qwen4 uses 'off', Inkling 'none'
        let off_word = if src.contains("'off'") { "off" } else { "none" };
        env.add_template_owned("chat", src)?;
        Ok(Self { env, off_word })
    }
    pub fn render(
        &self,
        messages: &Json,
        tools: Option<&Json>,
        enable_thinking: bool,
        reasoning_effort: Option<&Json>,
        codec: &dyn Codec,
    ) -> Result<String> {
        let t = self.env.get_template("chat")?;
        let mut ctx = json!({
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": true,
            "enable_thinking": enable_thinking,
            "bos_token": codec.bos_text(),
            "eos_token": codec.eos_text(),
        });
        if let Some(e) = reasoning_effort {
            // the OpenAI-style "none" / "off" map onto the template's own word
            ctx["reasoning_effort"] = match e.as_str() {
                Some("none") | Some("off") => json!(self.off_word),
                _ => e.clone(),
            };
        }
        Ok(t.render(minijinja::Value::from_serialize(&ctx))?)
    }
}

/// HF `{% generation %}` / `{% endgeneration %}` only mark assistant spans
/// for training masks; they render their body unchanged.
fn strip_generation_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(i) = rest.find("{%") {
        let Some(j) = rest[i..].find("%}") else { break };
        let inner = rest[i + 2..i + j].trim_matches(|c: char| c == '-' || c.is_whitespace());
        out.push_str(&rest[..i]);
        if inner != "generation" && inner != "endgeneration" {
            out.push_str(&rest[i..i + j + 2]);
        }
        rest = &rest[i + j + 2..];
    }
    out.push_str(rest);
    out
}

/// Python/HF-compatible `tojson`: honours `sort_keys`, `separators` and
/// `indent` keyword arguments (minijinja's builtin only knows `indent`).
fn py_tojson(v: minijinja::Value, kwargs: minijinja::value::Kwargs) -> std::result::Result<minijinja::Value, minijinja::Error> {
    let sort: bool = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let seps: Option<Vec<String>> = kwargs.get("separators")?;
    let indent: Option<usize> = kwargs.get("indent")?;
    kwargs.assert_all_used()?;
    let j: Json = serde_json::to_value(&v).map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))?;
    let (item, key) = match &seps {
        Some(s) if s.len() == 2 => (s[0].clone(), s[1].clone()),
        _ if indent.is_some() => (",".to_string(), ": ".to_string()),
        _ => (", ".to_string(), ": ".to_string()),
    };
    fn w(j: &Json, sort: bool, item: &str, key: &str, indent: Option<usize>, depth: usize, out: &mut String) {
        let nl = |out: &mut String, d: usize| {
            if let Some(n) = indent {
                out.push('\n');
                out.push_str(&" ".repeat(n * d));
            }
        };
        match j {
            Json::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push_str(item);
                    }
                    nl(out, depth + 1);
                    w(x, sort, item, key, indent, depth + 1, out);
                }
                if !a.is_empty() {
                    nl(out, depth);
                }
                out.push(']');
            }
            Json::Object(m) => {
                out.push('{');
                let mut ks: Vec<&String> = m.keys().collect();
                if sort {
                    ks.sort();
                }
                for (i, k) in ks.iter().enumerate() {
                    if i > 0 {
                        out.push_str(item);
                    }
                    nl(out, depth + 1);
                    out.push_str(&Json::String((*k).clone()).to_string());
                    out.push_str(key);
                    w(&m[*k], sort, item, key, indent, depth + 1, out);
                }
                if !m.is_empty() {
                    nl(out, depth);
                }
                out.push('}');
            }
            other => out.push_str(&other.to_string()),
        }
    }
    let mut s = String::new();
    w(&j, sort, &item, &key, indent, 0, &mut s);
    Ok(minijinja::Value::from_safe_string(s))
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
    Tool(ToolCall),
}

/// Streaming parser from raw generated text to reasoning / content /
/// tool-call pieces; one implementation per chat format family.
pub trait OutParser: Send {
    fn push(&mut self, s: &str, out: &mut Vec<Piece>);
    fn finish(&mut self, out: &mut Vec<Piece>);
}

/// `<think>…</think>` reasoning + `<tool_call>` blocks in content (Qwen,
/// Hermes-style models).
pub struct ThinkToolParser {
    split: ThinkSplitter,
    tools: bool,
    tool_buf: Option<String>,
}

impl ThinkToolParser {
    pub fn new(opened: bool, tools: bool) -> Self {
        Self { split: ThinkSplitter::new(opened), tools, tool_buf: None }
    }
    fn route(&mut self, pieces: Vec<Piece>, out: &mut Vec<Piece>) {
        for p in pieces {
            match p {
                Piece::Content(s) => {
                    if let Some(b) = self.tool_buf.as_mut() {
                        b.push_str(&s);
                    } else if self.tools && s.contains("<tool_call>") {
                        let i = s.find("<tool_call>").unwrap();
                        if i > 0 {
                            out.push(Piece::Content(s[..i].to_string()));
                        }
                        self.tool_buf = Some(s[i..].to_string());
                    } else {
                        out.push(Piece::Content(s));
                    }
                }
                other => out.push(other),
            }
        }
    }
}

impl OutParser for ThinkToolParser {
    fn push(&mut self, s: &str, out: &mut Vec<Piece>) {
        let mut p = vec![];
        self.split.push(s, &mut p);
        self.route(p, out);
    }
    fn finish(&mut self, out: &mut Vec<Piece>) {
        let mut p = vec![];
        self.split.finish(&mut p);
        self.route(p, out);
        if let Some(buf) = self.tool_buf.take() {
            let (c, calls) = parse_tool_calls(&buf);
            if !c.is_empty() {
                out.push(Piece::Content(c));
            }
            out.extend(calls.into_iter().map(Piece::Tool));
        }
    }
}

/// Inkling block format: `<|message_model|>[NAME]<|content_KIND|>…<|end_message|>`
/// with KIND = thinking | text | invoke_tool_json.
pub struct InklingParser {
    buf: String,
    state: InkState,
    name: String,
    tool: String,
}

#[derive(PartialEq)]
enum InkState {
    Idle,
    Header,
    Thinking,
    Text,
    Tool,
}

impl InklingParser {
    pub fn new() -> Self {
        Self { buf: String::new(), state: InkState::Idle, name: String::new(), tool: String::new() }
    }
    fn text(&mut self, s: &str, out: &mut Vec<Piece>) {
        if s.is_empty() {
            return;
        }
        match self.state {
            InkState::Thinking => out.push(Piece::Reasoning(s.to_string())),
            InkState::Text | InkState::Idle => out.push(Piece::Content(s.to_string())),
            InkState::Header => self.name.push_str(s),
            InkState::Tool => self.tool.push_str(s),
        }
    }
    fn marker(&mut self, m: &str, out: &mut Vec<Piece>) {
        match m {
            "<|message_model|>" => {
                self.state = InkState::Header;
                self.name.clear();
            }
            "<|content_thinking|>" => self.state = InkState::Thinking,
            "<|content_text|>" => self.state = InkState::Text,
            "<|content_invoke_tool_json|>" => {
                self.state = InkState::Tool;
                self.tool.clear();
            }
            "<|end_message|>" => {
                if self.state == InkState::Tool {
                    let v: Json = serde_json::from_str(self.tool.trim()).unwrap_or(Json::Null);
                    let name = v.get("name").and_then(Json::as_str).map(str::to_string).unwrap_or_else(|| self.name.trim().to_string());
                    let args = v.get("args").or_else(|| v.get("arguments")).cloned().unwrap_or(json!({}));
                    out.push(Piece::Tool(ToolCall { name, arguments: args.to_string() }));
                }
                self.state = InkState::Idle;
            }
            _ => {} // <|content_model_end_sampling|> and other control markers
        }
    }
}

impl Default for InklingParser {
    fn default() -> Self {
        Self::new()
    }
}

impl OutParser for InklingParser {
    fn push(&mut self, s: &str, out: &mut Vec<Piece>) {
        self.buf.push_str(s);
        loop {
            match self.buf.find("<|") {
                Some(i) => match self.buf[i..].find("|>") {
                    Some(j) => {
                        let before = self.buf[..i].to_string();
                        let m = self.buf[i..i + j + 2].to_string();
                        self.buf.drain(..i + j + 2);
                        self.text(&before, out);
                        self.marker(&m, out);
                    }
                    None => {
                        // incomplete marker: emit what precedes it, hold the rest
                        let before = self.buf[..i].to_string();
                        self.buf.drain(..i);
                        self.text(&before, out);
                        break;
                    }
                },
                None => {
                    // a trailing '<' may start a marker
                    let keep = if self.buf.ends_with('<') { 1 } else { 0 };
                    let cut = self.buf.len() - keep;
                    let t = self.buf[..cut].to_string();
                    self.buf.drain(..cut);
                    self.text(&t, out);
                    break;
                }
            }
        }
    }
    fn finish(&mut self, out: &mut Vec<Piece>) {
        let rest = std::mem::take(&mut self.buf);
        self.text(&rest, out);
        if self.state == InkState::Tool {
            self.marker("<|end_message|>", out);
        }
    }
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
    fn inkling_blocks_parse_streaming() {
        let mut p = InklingParser::new();
        let mut out = vec![];
        let stream = "<|message_model|><|content_thinking|>Need weather.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|><|content_model_end_sampling|>";
        for ch in stream.as_bytes().chunks(7) {
            p.push(std::str::from_utf8(ch).unwrap(), &mut out);
        }
        p.finish(&mut out);
        let (mut r, mut tools) = (String::new(), vec![]);
        for x in out {
            match x {
                Piece::Reasoning(s) => r += &s,
                Piece::Tool(t) => tools.push(t),
                Piece::Content(c) => assert!(c.trim().is_empty(), "unexpected content {c:?}"),
            }
        }
        assert_eq!(r, "Need weather.");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_weather");
        assert_eq!(tools[0].arguments, "{\"city\":\"Paris\"}");
    }

    #[test]
    fn py_tojson_matches_python() {
        let t = ChatTemplate::from_source(
            "{{ x | tojson(sort_keys=true, separators=(\",\", \":\")) }}|{{ x | tojson }}{% generation %}!{% endgeneration %}".into(),
        )
        .unwrap();
        let env = &t.env;
        let out = env
            .get_template("chat")
            .unwrap()
            .render(minijinja::context! { x => serde_json::json!({"b": 1, "a": [1, "z"]}) })
            .unwrap();
        assert_eq!(out, "{\"a\":[1,\"z\"],\"b\":1}|{\"a\": [1, \"z\"], \"b\": 1}!");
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
                Piece::Tool(_) => {}
            }
        }
        assert_eq!(r, "Hmm, let me think.");
        assert_eq!(c, "The answer is 4.");
    }
}
