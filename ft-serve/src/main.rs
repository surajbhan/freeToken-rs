//! ft-serve: OpenAI-compatible HTTP server.
//!
//! Endpoints: POST /v1/chat/completions (stream / non-stream, tools,
//! reasoning), POST /v1/completions, GET /v1/models, GET /health,
//! GET /metrics (Prometheus).
//!
//! /v1/models reports the context window (`context_length`, `max_model_len`).
//! A prompt over it gets OpenAI's 400 `context_length_exceeded`, the limit
//! named in the message, so clients can compact the conversation and retry.
//!
//! Configuration: `key=value` args or FT_<KEY> env vars (args win):
//!   model=/models/x.gguf  port=8000  host=0.0.0.0  batch=8  ctx=8192
//!   chunk=64 (prefill tokens per step; 2048 with metal)  busy_chunk=512 (the
//!   same while other sequences are decoding)  threads=<cores>  name=<served id>
//!   think=0 (default for enable_thinking)  api_key=<bearer token>
//!   max_tokens=2048 (default completion budget)
//!   prompt_cache_dir=~/.cache/ft-serve/prompts (none: RAM only)
//!   prompt_cache_ram_gb=4  prompt_cache_disk_gb=50
//!
//! Prompt cache (engines with exportable state, e.g. qwen4 on metal/cuda):
//!   POST /v1/cache {"name": "<agent id>", "messages": [system...], "tools": [...]}
//!     prefills the agent's fixed prefix (system prompt + tools, rendered
//!     by the chat template) without generating, and stores the state in
//!     RAM and on disk. Later chat requests whose prompt starts with it
//!     prefill only the rest (usage.prompt_tokens_details.cached_tokens).
//!     Re-posting a name replaces its entry. "open_end": true marks the
//!     last message's text as only the start of what turns send (static
//!     system prompt; per-turn sections follow). {"prompt": "<raw text>"}
//!     caches a raw prefix instead.
//!   GET /v1/cache lists entries; DELETE /v1/cache/<name> removes one.
//!   A chat request loads the longest stored prefix of its prompt, matched
//!   by tokens. It saves its own system message (prompt + tools) under the
//!   hash of those tokens: at once when it names "prompt_cache_key" (kaman
//!   sends the agent id, which then labels the entry), else the second time
//!   the same prefix is seen.

mod chat;
mod engine;
mod promptcache;
#[cfg(feature = "cuda")]
mod gpu;
#[cfg(any(feature = "cuda", feature = "metal"))]
mod qwen4gpu;
mod scheduler;

use axum::{
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{
        sse::{Event as SseEvent, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use chat::{ChatTemplate, Codec, InklingParser, OutParser, Piece, ThinkToolParser, ToolCall};
use engine::SamplingParams;
use futures::stream::Stream;
use scheduler::{Event, Job, Metrics};
use serde_json::{json, Value};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{mpsc, Arc};
use std::time::{SystemTime, UNIX_EPOCH};

fn opt(name: &str) -> Option<String> {
    std::env::args()
        .find_map(|a| a.strip_prefix(&format!("{name}=")).map(str::to_string))
        .or_else(|| std::env::var(format!("FT_{}", name.to_uppercase())).ok())
        .filter(|s| !s.is_empty())
}
fn opt_or<T: std::str::FromStr>(name: &str, d: T) -> T {
    opt(name).and_then(|s| s.parse().ok()).unwrap_or(d)
}

struct App {
    jobs: std::sync::Mutex<mpsc::Sender<Job>>,
    codec: Arc<dyn Codec>,
    template: ChatTemplate,
    /// Inkling block output format (else <think> + <tool_call> tags)
    inkling: bool,
    model: String,
    metrics: Arc<Metrics>,
    think_default: bool,
    max_tokens_default: usize,
    api_key: Option<String>,
    store: Arc<std::sync::Mutex<promptcache::PromptStore>>,
    /// the engine supports the prompt cache API
    prompt_cache: bool,
    /// context window in tokens (prompt + completion)
    context_length: usize,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

fn err(code: StatusCode, msg: impl std::fmt::Display) -> Response {
    (code, Json(json!({"error": {"message": msg.to_string(), "type": "invalid_request_error"}}))).into_response()
}

/// OpenAI's error for a prompt over the context window (code
/// `context_length_exceeded`, the limit named in the message), so clients
/// that handle OpenAI's can compact the conversation and retry.
fn too_long(app: &App, n: usize) -> Option<Response> {
    (n + 1 >= app.context_length).then(|| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {
                "message": format!(
                    "This model's maximum context length is {} tokens. However, your messages resulted in {n} tokens. Please reduce the length of the messages.",
                    app.context_length
                ),
                "type": "invalid_request_error",
                "param": "messages",
                "code": "context_length_exceeded",
            }})),
        )
            .into_response()
    })
}

fn sampling(req: &Value) -> SamplingParams {
    let f = |k: &str, d: f64| req.get(k).and_then(Value::as_f64).unwrap_or(d) as f32;
    SamplingParams {
        temperature: f("temperature", 0.7),
        top_p: f("top_p", 1.0),
        top_k: req.get("top_k").and_then(Value::as_u64).unwrap_or(0) as usize,
        presence_penalty: f("presence_penalty", 0.0),
        frequency_penalty: f("frequency_penalty", 0.0),
        seed: req.get("seed").and_then(Value::as_u64).unwrap_or(0),
    }
}

fn stops(req: &Value) -> Vec<String> {
    match req.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
        _ => vec![],
    }
}

impl App {
    fn submit(&self, prompt: Vec<u32>, req: &Value) -> tokio::sync::mpsc::UnboundedReceiver<Event> {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let max_new = req
            .get("max_completion_tokens")
            .or_else(|| req.get("max_tokens"))
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(self.max_tokens_default);
        self.metrics.requests.fetch_add(1, Relaxed);
        self.metrics.queued.fetch_add(1, Relaxed);
        // OpenAI's name for it; kaman sends the agent id
        let cache_key = req.get("prompt_cache_key").and_then(Value::as_str).map(str::to_string);
        let job = Job { prompt, max_new, sampling: sampling(req), stop: stops(req), tx, store: None, cache_key, queued_at: std::time::Instant::now() };
        let _ = self.jobs.lock().unwrap().send(job);
        rx
    }
}

async fn auth(State(app): State<Arc<App>>, headers: HeaderMap, req: Request, next: Next) -> Response {
    if let Some(key) = &app.api_key {
        let ok = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .map_or(false, |v| v == key);
        if !ok {
            return err(StatusCode::UNAUTHORIZED, "invalid or missing API key");
        }
    }
    next.run(req).await
}

/// Thinking switch and reasoning effort of a chat request.
fn think_effort(app: &App, req: &Value) -> (bool, Option<Value>) {
    let think_kw = req
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(Value::as_bool);
    let effort_req = req.get("reasoning_effort").cloned();
    let think = think_kw
        .or_else(|| effort_req.as_ref().and_then(Value::as_str).map(|e| e != "none"))
        .unwrap_or(app.think_default);
    // templates with an effort knob (Inkling): explicit effort wins, else
    // map the thinking switch onto it
    let effort = effort_req.or_else(|| if think { None } else { Some(json!("none")) });
    (think, effort)
}

/// Tokens of a chat's fixed prefix: the messages (and tools) as the
/// template renders them ahead of a following user turn, cut after the
/// last chat-marker token, so every chat that continues these messages
/// tokenizes to the same prefix whatever comes next.
///
/// `open_end`: the last message's text is only the start of what real
/// requests send (e.g. a static system prompt followed by per-turn
/// sections); the prefix then ends inside it, at the longest token prefix
/// that stays the same whatever text follows.
fn chat_prefix(app: &App, req: &Value) -> Result<Vec<u32>, String> {
    const MARK: &str = "\u{E000}ft-prompt-cache\u{E000}";
    let open_end = req.get("open_end").and_then(Value::as_bool).unwrap_or(false);
    let mut messages = chat::normalize_messages(req.get("messages").ok_or("messages or prompt required")?);
    let arr = messages.as_array_mut().ok_or("messages must be an array")?;
    if open_end {
        let last = arr.last_mut().ok_or("open_end needs a message")?;
        let text = last.get("content").and_then(Value::as_str).ok_or("open_end: last message content must be a string")?;
        last["content"] = json!(format!("{text}{MARK}"));
    } else {
        arr.push(json!({"role": "user", "content": MARK}));
    }
    let tools = req.get("tools").filter(|t| t.as_array().map_or(false, |a| !a.is_empty()));
    let (think, effort) = think_effort(app, req);
    let text = app
        .template
        .render(&messages, tools, think, effort.as_ref(), app.codec.as_ref())
        .map_err(|e| format!("chat template: {e:#}"))?;
    let cut = text.find(MARK).ok_or("chat template dropped the marked message")?;
    let head = &text[..cut];
    let mut toks = app.codec.encode(head);
    if open_end {
        // keep what no continuation can re-tokenize: the common prefix of
        // the head followed by typical continuations (a new section, more
        // words, the end of the message)
        for probe in ["\n\n[Skills]\n", "\n\nThe", "\n\n", "\n", " and", ".", "<|im_end|>\n<|im_start|>user\nhi"] {
            let t = app.codec.encode(&format!("{head}{probe}"));
            let lcp = toks.iter().zip(&t).take_while(|(a, b)| a == b).count();
            toks.truncate(lcp);
        }
    } else {
        while toks.last().is_some_and(|&t| !app.codec.is_special(t)) {
            toks.pop();
        }
        if !app.codec.encode(&text).starts_with(&toks) {
            return Err("chat template prefix does not tokenize stably".into());
        }
    }
    if toks.is_empty() {
        return Err("no cacheable prefix".into());
    }
    Ok(toks)
}

async fn cache_create(State(app): State<Arc<App>>, Json(req): Json<Value>) -> Response {
    if !app.prompt_cache {
        return err(StatusCode::NOT_IMPLEMENTED, "this engine does not support the prompt cache");
    }
    let toks = match req.get("prompt").and_then(Value::as_str) {
        Some(p) => app.codec.encode(p),
        None => match chat_prefix(&app, &req) {
            Ok(t) => t,
            Err(e) => return err(StatusCode::BAD_REQUEST, e),
        },
    };
    if let Some(r) = too_long(&app, toks.len()) {
        return r;
    }
    let name = req
        .get("name")
        .or_else(|| req.get("agent_id"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| format!("{:016x}", promptcache::fnv(&toks)));
    let n = toks.len();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    app.metrics.queued.fetch_add(1, Relaxed);
    let job = Job { prompt: toks, max_new: 0, sampling: SamplingParams::default(), stop: vec![], tx, store: Some(name.clone()), cache_key: None, queued_at: std::time::Instant::now() };
    let _ = app.jobs.lock().unwrap().send(job);
    let t0 = std::time::Instant::now();
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Text(_) => {}
            Event::Done { reason, cached_tokens, .. } => {
                return Json(json!({
                    "object": "prompt_cache", "name": name, "tokens": n,
                    "already_cached": reason == "cached" && cached_tokens == n && t0.elapsed().as_millis() < 50,
                    "reused_tokens": cached_tokens,
                    "seconds": t0.elapsed().as_secs_f64(),
                }))
                .into_response();
            }
            Event::Error(e) => return err(StatusCode::BAD_REQUEST, e),
        }
    }
    err(StatusCode::INTERNAL_SERVER_ERROR, "engine stopped")
}

async fn cache_list(State(app): State<Arc<App>>) -> Json<Value> {
    Json(app.store.lock().unwrap().list())
}

async fn cache_delete(State(app): State<Arc<App>>, axum::extract::Path(name): axum::extract::Path<String>) -> Response {
    let n = app.store.lock().unwrap().remove(&name);
    if n == 0 {
        return err(StatusCode::NOT_FOUND, format!("no prompt cache entry {name:?}"));
    }
    Json(json!({"deleted": n, "name": name})).into_response()
}

async fn chat_completions(State(app): State<Arc<App>>, Json(req): Json<Value>) -> Response {
    let Some(messages) = req.get("messages") else {
        return err(StatusCode::BAD_REQUEST, "messages required");
    };
    let messages = chat::normalize_messages(messages);
    let tools = req.get("tools").filter(|t| t.as_array().map_or(false, |a| !a.is_empty()));
    let (think, effort) = think_effort(&app, &req);
    let prompt_text = match app.template.render(&messages, tools, think, effort.as_ref(), app.codec.as_ref()) {
        Ok(t) => t,
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("chat template: {e:#}")),
    };
    // reasoning is open at generation start if the prompt ends inside <think>
    let opened = prompt_text.trim_end().ends_with("<think>");
    let has_tools = tools.is_some();
    let parser: Box<dyn OutParser> = if app.inkling {
        Box::new(InklingParser::new())
    } else {
        Box::new(ThinkToolParser::new(opened, has_tools))
    };
    let prompt = app.codec.encode(&prompt_text);
    if let Some(r) = too_long(&app, prompt.len()) {
        return r;
    }
    let mut rx = app.submit(prompt, &req);
    let id = format!("chatcmpl-{:x}", now() ^ (rand_u64() << 20));
    let model = app.model.clone();

    if req.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        let include_usage = req
            .get("stream_options")
            .and_then(|o| o.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        return Sse::new(chat_stream(rx, id, model, parser, include_usage)).into_response();
    }

    let mut parser = parser;
    let mut pieces = vec![];
    let (mut reason, mut pt, mut ct, mut cached) = ("stop", 0, 0, 0);
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Text(t) => parser.push(&t, &mut pieces),
            Event::Done { reason: r, prompt_tokens, completion_tokens, cached_tokens } => {
                reason = r;
                pt = prompt_tokens;
                ct = completion_tokens;
                cached = cached_tokens;
                break;
            }
            Event::Error(e) => return err(StatusCode::BAD_REQUEST, e),
        }
    }
    parser.finish(&mut pieces);
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::<ToolCall>::new());
    for p in pieces {
        match p {
            Piece::Reasoning(s) => reasoning += &s,
            Piece::Content(s) => content += &s,
            Piece::Tool(t) => calls.push(t),
        }
    }
    let content = content.trim();
    let mut message = json!({"role": "assistant", "content": content});
    if !reasoning.trim().is_empty() {
        message["reasoning_content"] = json!(reasoning.trim());
    }
    let mut finish = reason;
    if !calls.is_empty() {
        if content.is_empty() {
            message["content"] = Value::Null;
        }
        message["tool_calls"] = json!(calls
            .iter()
            .enumerate()
            .map(|(i, tc)| json!({"id": format!("call_{i}_{:x}", rand_u64()), "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments}}))
            .collect::<Vec<_>>());
        finish = "tool_calls";
    }
    Json(json!({
        "id": id, "object": "chat.completion", "created": now(), "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
                  "prompt_tokens_details": {"cached_tokens": cached}}
    }))
    .into_response()
}

fn rand_u64() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().subsec_nanos() as u64
}

fn chunk(id: &str, model: &str, delta: Value, finish: Option<&str>) -> SseEvent {
    SseEvent::default().data(
        json!({"id": id, "object": "chat.completion.chunk", "created": now(), "model": model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        .to_string(),
    )
}

fn chat_stream(
    rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
    id: String,
    model: String,
    parser: Box<dyn OutParser>,
    include_usage: bool,
) -> impl Stream<Item = Result<SseEvent, std::convert::Infallible>> {
    struct St {
        rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
        parser: Box<dyn OutParser>,
        queue: std::collections::VecDeque<SseEvent>,
        started: bool,
        done: bool,
        n_tools: usize,
    }
    let st = St { rx, parser, queue: Default::default(), started: false, done: false, n_tools: 0 };
    futures::stream::unfold(st, move |mut st| {
        let (id, model) = (id.clone(), model.clone());
        async move {
            loop {
                if let Some(ev) = st.queue.pop_front() {
                    return Some((Ok(ev), st));
                }
                if st.done {
                    return None;
                }
                if !st.started {
                    st.started = true;
                    st.queue.push_back(chunk(&id, &model, json!({"role": "assistant", "content": ""}), None));
                    continue;
                }
                let mut pieces = vec![];
                let mut end: Option<(&'static str, usize, usize, usize)> = None;
                match st.rx.recv().await {
                    Some(Event::Text(t)) => st.parser.push(&t, &mut pieces),
                    Some(Event::Done { reason, prompt_tokens, completion_tokens, cached_tokens }) => {
                        st.parser.finish(&mut pieces);
                        end = Some((reason, prompt_tokens, completion_tokens, cached_tokens));
                    }
                    Some(Event::Error(e)) => {
                        st.queue.push_back(SseEvent::default().data(json!({"error": {"message": e}}).to_string()));
                        st.queue.push_back(SseEvent::default().data("[DONE]"));
                        st.done = true;
                        continue;
                    }
                    None => return None,
                }
                for p in pieces {
                    let d = match p {
                        Piece::Reasoning(s) => json!({"reasoning_content": s}),
                        Piece::Content(s) => json!({"content": s}),
                        Piece::Tool(tc) => {
                            let i = st.n_tools;
                            st.n_tools += 1;
                            json!({"tool_calls": [{"index": i, "id": format!("call_{i}_{:x}", rand_u64()), "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments}}]})
                        }
                    };
                    st.queue.push_back(chunk(&id, &model, d, None));
                }
                if let Some((reason, pt, ct, cached)) = end {
                    let finish = if st.n_tools > 0 { "tool_calls" } else { reason };
                    st.queue.push_back(chunk(&id, &model, json!({}), Some(finish)));
                    if include_usage {
                        st.queue.push_back(SseEvent::default().data(
                            json!({"id": id, "object": "chat.completion.chunk", "created": now(), "model": model,
                                   "choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
                                   "prompt_tokens_details": {"cached_tokens": cached}}})
                            .to_string(),
                        ));
                    }
                    st.queue.push_back(SseEvent::default().data("[DONE]"));
                    st.done = true;
                }
            }
        }
    })
}

async fn completions(State(app): State<Arc<App>>, Json(req): Json<Value>) -> Response {
    let Some(p) = req.get("prompt").and_then(Value::as_str) else {
        return err(StatusCode::BAD_REQUEST, "prompt (string) required");
    };
    let prompt = app.codec.encode(p);
    if let Some(r) = too_long(&app, prompt.len()) {
        return r;
    }
    let mut rx = app.submit(prompt, &req);
    let id = format!("cmpl-{:x}", rand_u64());
    let model = app.model.clone();
    if req.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        type Ev = Result<SseEvent, std::convert::Infallible>;
        let s = futures::stream::unfold((rx, false), move |(mut rx, done)| {
            let (id, model) = (id.clone(), model.clone());
            async move {
                if done {
                    return None;
                }
                let mk = |text: &str, fin: Option<&str>| {
                    SseEvent::default().data(
                        json!({"id": id, "object": "text_completion", "created": now(), "model": model,
                               "choices": [{"index": 0, "text": text, "finish_reason": fin}]})
                        .to_string(),
                    )
                };
                let (evs, end): (Vec<Ev>, bool) = match rx.recv().await {
                    Some(Event::Text(t)) => (vec![Ok(mk(&t, None))], false),
                    Some(Event::Done { reason, .. }) => {
                        (vec![Ok(mk("", Some(reason))), Ok(SseEvent::default().data("[DONE]"))], true)
                    }
                    Some(Event::Error(e)) => (
                        vec![
                            Ok(SseEvent::default().data(json!({"error": {"message": e}}).to_string())),
                            Ok(SseEvent::default().data("[DONE]")),
                        ],
                        true,
                    ),
                    None => return None,
                };
                Some((futures::stream::iter(evs), (rx, end)))
            }
        });
        use futures::StreamExt;
        return Sse::new(s.flatten()).into_response();
    }
    let mut text = String::new();
    let (mut reason, mut pt, mut ct) = ("stop", 0, 0);
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Text(t) => text.push_str(&t),
            Event::Done { reason: r, prompt_tokens, completion_tokens, .. } => {
                (reason, pt, ct) = (r, prompt_tokens, completion_tokens);
                break;
            }
            Event::Error(e) => return err(StatusCode::BAD_REQUEST, e),
        }
    }
    Json(json!({
        "id": id, "object": "text_completion", "created": now(), "model": model,
        "choices": [{"index": 0, "text": text, "finish_reason": reason}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
    }))
    .into_response()
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    // clients detect the prompt cache API (POST /v1/cache) and the context
    // window from here (`context_length` as OpenRouter names it,
    // `max_model_len` as vLLM does)
    Json(json!({"object": "list", "data": [{"id": app.model, "object": "model", "created": now(), "owned_by": "freetoken-rs",
        "context_length": app.context_length, "max_model_len": app.context_length,
        "capabilities": {"prompt_cache": app.prompt_cache}}]}))
}

async fn health() -> &'static str {
    "ok"
}

async fn metrics_handler(State(app): State<Arc<App>>) -> String {
    app.metrics.prometheus(&app.model)
}

fn template_src_is_inkling(g: &ft_gguf::Gguf) -> bool {
    g.meta
        .get("tokenizer.chat_template")
        .and_then(ft_gguf::Value::as_str)
        .map_or(false, |t| t.contains("<|message_user|>") && t.contains("<|content_text|>"))
}

fn main() -> anyhow::Result<()> {
    #[cfg(target_arch = "x86_64")]
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        anyhow::bail!("this build requires an x86-64-v3 CPU (AVX2 + FMA; Intel Haswell / AMD Excavator or newer)");
    }
    let path = opt("model").ok_or_else(|| anyhow::anyhow!("model=<path.gguf> (or FT_MODEL) required"))?;
    if let Some(t) = opt("threads").and_then(|s| s.parse::<usize>().ok()) {
        rayon::ThreadPoolBuilder::new().num_threads(t).build_global()?;
    }
    let port: u16 = opt_or("port", 8000);
    let host = opt("host").unwrap_or_else(|| "0.0.0.0".into());
    let batch: usize = opt_or("batch", 8);
    let ctx: usize = opt_or("ctx", 8192);
    // prefill tokens per step: larger on Metal, where prompt GEMMs need
    // wide batches. A step stalls the sequences that are decoding for its
    // duration, so while any is, a step prefills at most busy_chunk tokens
    // (on the M4 Pro an 8k-token prompt: 483 tok/s at 512, 658 at 2048)
    let chunk: usize = opt_or("chunk", if cfg!(feature = "metal") { 2048 } else { 64 });
    let busy_chunk: usize = opt_or("busy_chunk", chunk.min(512));
    let name = opt("name").unwrap_or_else(|| {
        std::path::Path::new(&path).file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string()
    });

    eprintln!("ft-serve: loading {path}");
    let g = Arc::new(ft_gguf::Gguf::open(&path)?);
    let template = ChatTemplate::from_gguf(&g)?;
    let arch = g.arch().to_string();
    let (engine, codec): (Box<dyn engine::Engine>, Arc<dyn Codec>) = match arch.as_str() {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        "qwen4exp" if opt("device").as_deref() != Some("cpu") => {
            let tok = Arc::new(ft_llm::bpe::BpeTokenizer::from_gguf(&g)?);
            (qwen4gpu::load_qwen4(g.clone(), batch, ctx, chunk)?, tok)
        }
        "qwen35" | "qwen4exp" | "inkling2" | "inkling2_loop" => {
            let tok = Arc::new(ft_llm::bpe::BpeTokenizer::from_gguf(&g)?);
            let m = ft_llm::CpuModel::load(g.clone(), batch, ctx)?;
            (Box::new(engine::CpuEngine { m, chunk }), tok)
        }
        #[cfg(feature = "cuda")]
        "gemma4" => gpu::load_gemma4(g.clone(), batch)?,
        a => anyhow::bail!("unsupported architecture {a:?} (this build supports: {}{})", ft_llm::CpuModel::supported(),
            if cfg!(feature = "cuda") { ", gemma4" } else { "" }),
    };
    eprintln!("ft-serve: engine {}", engine.describe());

    let metrics = Arc::new(Metrics::default());
    let prompt_cache = engine.state_export();
    let context_length = engine.max_seq();
    // persistent prompt cache; entries are tagged with the model file
    let cache_dir = match opt("prompt_cache_dir").as_deref() {
        Some("none") | Some("0") => None,
        Some(d) => Some(std::path::PathBuf::from(d)),
        None => std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache/ft-serve/prompts")),
    };
    let model_tag = {
        let len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let fname = std::path::Path::new(&path).file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
        let mut v: Vec<u32> = fname.bytes().map(u32::from).collect();
        v.extend([len as u32, (len >> 32) as u32]);
        promptcache::fnv(&v)
    };
    let gb = |k: &str, d: f64| (opt_or(k, d) * 1e9) as usize;
    let store = Arc::new(std::sync::Mutex::new(promptcache::PromptStore::open(
        cache_dir,
        model_tag,
        gb("prompt_cache_ram_gb", 4.0),
        gb("prompt_cache_disk_gb", 50.0),
    )));
    let (jtx, jrx) = mpsc::channel::<Job>();
    {
        let (codec, metrics, store) = (codec.clone(), metrics.clone(), store.clone());
        std::thread::Builder::new()
            .name("ft-engine".into())
            .spawn(move || scheduler::run(engine, codec, jrx, metrics, store, busy_chunk))?;
    }
    let app = Arc::new(App {
        jobs: std::sync::Mutex::new(jtx),
        codec,
        inkling: template_src_is_inkling(&g),
        template,
        model: name.clone(),
        metrics,
        think_default: opt("think").map_or(false, |v| v == "1" || v == "true"),
        max_tokens_default: opt_or("max_tokens", 2048),
        api_key: opt("api_key"),
        store,
        prompt_cache,
        context_length,
    });

    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    rt.block_on(async move {
        let api = Router::new()
            .route("/v1/chat/completions", post(chat_completions))
            .route("/v1/completions", post(completions))
            .route("/v1/models", get(models))
            .route("/v1/cache", post(cache_create).get(cache_list))
            .route("/v1/cache/{name}", axum::routing::delete(cache_delete))
            .route_layer(middleware::from_fn_with_state(app.clone(), auth));
        let router = Router::new()
            .merge(api)
            .route("/health", get(health))
            .route("/metrics", get(metrics_handler))
            .with_state(app);
        let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
        eprintln!("ft-serve: serving {name} on http://{host}:{port}/v1");
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok::<(), anyhow::Error>(())
    })
}
