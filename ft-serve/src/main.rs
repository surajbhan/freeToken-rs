//! ft-serve: OpenAI-compatible HTTP server.
//!
//! Endpoints: POST /v1/chat/completions (stream / non-stream, tools,
//! reasoning), POST /v1/completions, GET /v1/models, GET /health,
//! GET /metrics (Prometheus).
//!
//! Configuration: `key=value` args or FT_<KEY> env vars (args win):
//!   model=/models/x.gguf  port=8000  host=0.0.0.0  batch=8  ctx=8192
//!   chunk=64 (prefill tokens per step)  threads=<cores>  name=<served id>
//!   think=0 (default for enable_thinking)  api_key=<bearer token>
//!   max_tokens=2048 (default completion budget)

mod chat;
mod engine;
#[cfg(feature = "cuda")]
mod gpu;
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
use chat::{parse_tool_calls, ChatTemplate, Codec, Piece, ThinkSplitter};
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
    model: String,
    metrics: Arc<Metrics>,
    think_default: bool,
    max_tokens_default: usize,
    api_key: Option<String>,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

fn err(code: StatusCode, msg: impl std::fmt::Display) -> Response {
    (code, Json(json!({"error": {"message": msg.to_string(), "type": "invalid_request_error"}}))).into_response()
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
        let job = Job { prompt, max_new, sampling: sampling(req), stop: stops(req), tx };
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

async fn chat_completions(State(app): State<Arc<App>>, Json(req): Json<Value>) -> Response {
    let Some(messages) = req.get("messages") else {
        return err(StatusCode::BAD_REQUEST, "messages required");
    };
    let messages = chat::normalize_messages(messages);
    let tools = req.get("tools").filter(|t| t.as_array().map_or(false, |a| !a.is_empty()));
    let think = req
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(Value::as_bool)
        .or_else(|| req.get("reasoning_effort").and_then(Value::as_str).map(|e| e != "none"))
        .unwrap_or(app.think_default);
    let prompt_text = match app.template.render(&messages, tools, think, app.codec.as_ref()) {
        Ok(t) => t,
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("chat template: {e:#}")),
    };
    // reasoning is open at generation start if the prompt ends inside <think>
    let opened = prompt_text.trim_end().ends_with("<think>");
    let prompt = app.codec.encode(&prompt_text);
    let mut rx = app.submit(prompt, &req);
    let id = format!("chatcmpl-{:x}", now() ^ (rand_u64() << 20));
    let model = app.model.clone();
    let has_tools = tools.is_some();

    if req.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        let include_usage = req
            .get("stream_options")
            .and_then(|o| o.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        return Sse::new(chat_stream(rx, id, model, opened, has_tools, include_usage)).into_response();
    }

    let mut text = String::new();
    let (mut reason, mut pt, mut ct) = ("stop", 0, 0);
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Text(t) => text.push_str(&t),
            Event::Done { reason: r, prompt_tokens, completion_tokens } => {
                reason = r;
                pt = prompt_tokens;
                ct = completion_tokens;
                break;
            }
            Event::Error(e) => return err(StatusCode::BAD_REQUEST, e),
        }
    }
    let mut split = ThinkSplitter::new(opened);
    let mut pieces = vec![];
    split.push(&text, &mut pieces);
    split.finish(&mut pieces);
    let (mut reasoning, mut content) = (String::new(), String::new());
    for p in pieces {
        match p {
            Piece::Reasoning(s) => reasoning += &s,
            Piece::Content(s) => content += &s,
        }
    }
    let mut message = json!({"role": "assistant", "content": content.trim()});
    if !reasoning.trim().is_empty() {
        message["reasoning_content"] = json!(reasoning.trim());
    }
    let mut finish = reason;
    if has_tools {
        let (c, calls) = parse_tool_calls(&content);
        if !calls.is_empty() {
            message["content"] = if c.is_empty() { Value::Null } else { json!(c) };
            message["tool_calls"] = json!(calls
                .iter()
                .enumerate()
                .map(|(i, tc)| json!({"id": format!("call_{i}_{:x}", rand_u64()), "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments}}))
                .collect::<Vec<_>>());
            finish = "tool_calls";
        }
    }
    Json(json!({
        "id": id, "object": "chat.completion", "created": now(), "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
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
    opened: bool,
    has_tools: bool,
    include_usage: bool,
) -> impl Stream<Item = Result<SseEvent, std::convert::Infallible>> {
    struct St {
        rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
        split: ThinkSplitter,
        queue: std::collections::VecDeque<SseEvent>,
        started: bool,
        done: bool,
        tool_buf: Option<String>,
    }
    let st = St {
        rx,
        split: ThinkSplitter::new(opened),
        queue: Default::default(),
        started: false,
        done: false,
        tool_buf: None,
    };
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
                match st.rx.recv().await {
                    Some(Event::Text(t)) => st.split.push(&t, &mut pieces),
                    Some(Event::Done { reason, prompt_tokens, completion_tokens }) => {
                        st.split.finish(&mut pieces);
                        let mut finish = reason;
                        let mut tail = vec![];
                        Self_emit(&mut st.tool_buf, has_tools, pieces, &mut tail);
                        for d in tail {
                            st.queue.push_back(chunk(&id, &model, d, None));
                        }
                        if let Some(buf) = st.tool_buf.take() {
                            let (c, calls) = parse_tool_calls(&buf);
                            if !c.is_empty() {
                                st.queue.push_back(chunk(&id, &model, json!({"content": c}), None));
                            }
                            if !calls.is_empty() {
                                finish = "tool_calls";
                                let tcs: Vec<Value> = calls
                                    .iter()
                                    .enumerate()
                                    .map(|(i, tc)| json!({"index": i, "id": format!("call_{i}_{:x}", rand_u64()), "type": "function",
                                        "function": {"name": tc.name, "arguments": tc.arguments}}))
                                    .collect();
                                st.queue.push_back(chunk(&id, &model, json!({"tool_calls": tcs}), None));
                            }
                        }
                        st.queue.push_back(chunk(&id, &model, json!({}), Some(finish)));
                        if include_usage {
                            st.queue.push_back(SseEvent::default().data(
                                json!({"id": id, "object": "chat.completion.chunk", "created": now(), "model": model,
                                       "choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                       "total_tokens": prompt_tokens + completion_tokens}})
                                .to_string(),
                            ));
                        }
                        st.queue.push_back(SseEvent::default().data("[DONE]"));
                        st.done = true;
                        continue;
                    }
                    Some(Event::Error(e)) => {
                        st.queue.push_back(SseEvent::default().data(json!({"error": {"message": e}}).to_string()));
                        st.queue.push_back(SseEvent::default().data("[DONE]"));
                        st.done = true;
                        continue;
                    }
                    None => return None,
                }
                let mut deltas = vec![];
                Self_emit(&mut st.tool_buf, has_tools, pieces, &mut deltas);
                for d in deltas {
                    st.queue.push_back(chunk(&id, &model, d, None));
                }
            }
        }
    })
}

/// Route split pieces to deltas; once a `<tool_call>` appears in content,
/// buffer the rest for parsing at the end.
#[allow(non_snake_case)]
fn Self_emit(tool_buf: &mut Option<String>, has_tools: bool, pieces: Vec<Piece>, out: &mut Vec<Value>) {
    for p in pieces {
        match p {
            Piece::Reasoning(s) => out.push(json!({"reasoning_content": s})),
            Piece::Content(s) => {
                if let Some(b) = tool_buf.as_mut() {
                    b.push_str(&s);
                } else if has_tools && s.contains("<tool_call>") {
                    let i = s.find("<tool_call>").unwrap();
                    if i > 0 {
                        out.push(json!({"content": &s[..i]}));
                    }
                    *tool_buf = Some(s[i..].to_string());
                } else {
                    out.push(json!({"content": s}));
                }
            }
        }
    }
}

async fn completions(State(app): State<Arc<App>>, Json(req): Json<Value>) -> Response {
    let Some(p) = req.get("prompt").and_then(Value::as_str) else {
        return err(StatusCode::BAD_REQUEST, "prompt (string) required");
    };
    let prompt = app.codec.encode(p);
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
            Event::Done { reason: r, prompt_tokens, completion_tokens } => {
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
    Json(json!({"object": "list", "data": [{"id": app.model, "object": "model", "created": now(), "owned_by": "freetoken-rs"}]}))
}

async fn health() -> &'static str {
    "ok"
}

async fn metrics_handler(State(app): State<Arc<App>>) -> String {
    app.metrics.prometheus(&app.model)
}

fn main() -> anyhow::Result<()> {
    let path = opt("model").ok_or_else(|| anyhow::anyhow!("model=<path.gguf> (or FT_MODEL) required"))?;
    if let Some(t) = opt("threads").and_then(|s| s.parse::<usize>().ok()) {
        rayon::ThreadPoolBuilder::new().num_threads(t).build_global()?;
    }
    let port: u16 = opt_or("port", 8000);
    let host = opt("host").unwrap_or_else(|| "0.0.0.0".into());
    let batch: usize = opt_or("batch", 8);
    let ctx: usize = opt_or("ctx", 8192);
    let chunk: usize = opt_or("chunk", 64);
    let name = opt("name").unwrap_or_else(|| {
        std::path::Path::new(&path).file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string()
    });

    eprintln!("ft-serve: loading {path}");
    let g = Arc::new(ft_gguf::Gguf::open(&path)?);
    let template = ChatTemplate::from_gguf(&g)?;
    let arch = g.arch().to_string();
    let (engine, codec): (Box<dyn engine::Engine>, Arc<dyn Codec>) = match arch.as_str() {
        "qwen35" | "inkling2" | "inkling2_loop" => {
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
    let (jtx, jrx) = mpsc::channel::<Job>();
    {
        let (codec, metrics) = (codec.clone(), metrics.clone());
        std::thread::Builder::new()
            .name("ft-engine".into())
            .spawn(move || scheduler::run(engine, codec, jrx, metrics))?;
    }
    let app = Arc::new(App {
        jobs: std::sync::Mutex::new(jtx),
        codec,
        template,
        model: name.clone(),
        metrics,
        think_default: opt("think").map_or(false, |v| v == "1" || v == "true"),
        max_tokens_default: opt_or("max_tokens", 2048),
        api_key: opt("api_key"),
    });

    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    rt.block_on(async move {
        let api = Router::new()
            .route("/v1/chat/completions", post(chat_completions))
            .route("/v1/completions", post(completions))
            .route("/v1/models", get(models))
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
