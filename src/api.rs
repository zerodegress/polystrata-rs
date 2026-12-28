use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::middleware;
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use serde::Deserialize;
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};
use tokio_stream::Stream;
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

use crate::cancel::{CancelOnDrop, Cancellation};
use crate::config::{request_limit, Config};
use crate::engine::{Engine, GenerationEvent, GenerationResult, QueuePermit};
use crate::error::AppError;
use crate::tokenizer::Tokenizer;
use crate::tools::{CompletionOutput, EmitCallback};
use crate::types::{
    decode_single, ChatChoice, ChatMessage, ChatRequest, ChunkDelta, Response as ChatResponse,
    ToolCall, ToolDelta, Usage,
};
use crate::vision::VisionEncoder;

pub struct CompleteOutput {
    pub result: GenerationResult,
    pub tool_calls: Vec<ToolCall>,
}

pub struct Api {
    vision: VisionEncoder,
    default_penalties: Option<crate::types::PenaltyDefaults>,
    default_sampling: Option<crate::types::SamplingDefaults>,
    default_tokens: i64,
    body_limit: i64,
    model: String,
    engine: Arc<Engine>,
    tok: Arc<Tokenizer>,
    next_id: AtomicU64,
    prep_sem: Arc<Semaphore>,
}

impl Api {
    pub fn new(config: &Config, engine: Arc<Engine>, tok: Arc<Tokenizer>) -> Self {
        let vision = VisionEncoder::new(config.vision.clone(), engine.progress_timeout());
        Self {
            vision,
            default_penalties: config.default_penalties.clone(),
            default_sampling: config.default_sampling.clone(),
            default_tokens: config.default_tokens,
            body_limit: config.body_limit,
            model: config.model.clone(),
            engine,
            tok,
            next_id: AtomicU64::new(0),
            prep_sem: Arc::new(Semaphore::new(2)),
        }
    }

    pub fn routes(self: &Arc<Self>) -> Router {
        let posts = Router::new()
            .route("/v1/chat/completions", post(chat))
            .route("/tokenize", post(tokenize))
            .route("/detokenize", post(detokenize))
            .layer(RequestBodyLimitLayer::new(
                request_limit(self.body_limit) as usize
            ))
            .layer(middleware::map_response(rewrite_limit_response));
        let gets = Router::new()
            .route("/health", get(health))
            .route("/stats", get(stats))
            .route("/v1/models", get(models));
        Router::new()
            .merge(posts)
            .merge(gets)
            .layer(TraceLayer::new_for_http())
            .with_state(self.clone())
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tok
    }

    pub async fn complete(
        &self,
        input: &mut ChatRequest,
        id: &str,
        emit: EmitCallback<'_>,
    ) -> Result<CompleteOutput, AppError> {
        self.complete_with_cancel(input, id, emit, Cancellation::new())
            .await
    }

    pub async fn complete_with_cancel(
        &self,
        input: &mut ChatRequest,
        id: &str,
        emit: EmitCallback<'_>,
        cancel: Cancellation,
    ) -> Result<CompleteOutput, AppError> {
        let prep_permit = self.acquire_prep(&cancel).await?;
        let reserve = input.max_tokens.unwrap_or(1);
        let max_context = self.engine.max_context();
        let limit = (max_context - reserve) as isize;
        let _cleanup = self.vision.encode_images(input, limit).await?;
        let ids = if let Some(raw_prompt) = input.raw_prompt.as_deref() {
            let mut ids = Vec::new();
            self.tok
                .encode_text(&mut ids, raw_prompt, limit, &|| cancel.is_cancelled())?;
            ids
        } else {
            self.tok
                .request_prompt(input, limit, &|| cancel.is_cancelled())?
        };
        let n = if let Some(max_tokens) = input.max_tokens {
            max_tokens
        } else {
            let default = if self.default_tokens == 0 {
                65536
            } else {
                self.default_tokens
            };
            default.min(max_context - ids.len() as i64)
        };
        if let Some(sampling) = &self.default_sampling {
            sampling.apply(input);
        }
        if let Some(penalties) = &self.default_penalties {
            penalties.apply(input);
        }
        let command_ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        let command = input.command_bytes(&command_ids, n);
        let thinking = input.effort != "off" && input.policy.forced.is_empty();
        let mut output = CompletionOutput::new(
            &self.tok,
            thinking,
            input.stop.0.clone(),
            id,
            &input.policy,
            &input.policy.forced,
            emit,
        );
        drop(prep_permit);
        let lane = self.engine.acquire_lane(&cancel).await?;
        let generation = self
            .engine
            .start_generation(command, lane, cancel.clone())?;
        let mut events = generation.events;
        let mut output_err: Option<AppError> = None;
        loop {
            match events.recv().await {
                Some(GenerationEvent::Token(id)) => {
                    if output_err.is_none() {
                        match output.accept(id as i64) {
                            Ok(true) => generation.stop.cancel(),
                            Ok(false) => {}
                            Err(err) => {
                                output_err = Some(err);
                                generation.cancel.cancel();
                            }
                        }
                    }
                }
                Some(GenerationEvent::Finished(Ok(result))) => {
                    if let Some(err) = output_err {
                        return Err(err);
                    }
                    let mut result = result;
                    result.finish = output.finish(&result.finish)?;
                    let tool_calls = output.into_calls();
                    return Ok(CompleteOutput { result, tool_calls });
                }
                Some(GenerationEvent::Finished(Err(err))) => {
                    return Err(match output_err {
                        Some(output_err) => output_err,
                        None => self.map_generation_error(err),
                    });
                }
                None => return Err(AppError::unavailable()),
            }
        }
    }

    async fn acquire_prep(&self, cancel: &Cancellation) -> Result<OwnedSemaphorePermit, AppError> {
        let shutdown = self.engine.shutdown_token();
        tokio::select! {
            permit = self.prep_sem.clone().acquire_owned() => permit.map_err(|_| AppError::unavailable()),
            _ = cancel.cancelled() => Err(AppError::Canceled),
            _ = shutdown.cancelled() => Err(AppError::unavailable()),
        }
    }

    fn map_generation_error(&self, err: AppError) -> AppError {
        if err.is_canceled() || err.is_stalled() {
            return err;
        }
        if err.is_unavailable() || !self.engine.healthy() {
            return AppError::unavailable();
        }
        err
    }

    pub async fn close(&self) {
        self.vision.close().await;
    }
}

async fn rewrite_limit_response(response: Response) -> Response {
    if response.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "http: request body too large",
        );
    }
    response
}

fn json_response<T: serde::Serialize>(status: StatusCode, value: &T) -> Response {
    match serde_json::to_string(value) {
        Ok(text) => Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(text))
            .unwrap_or_else(|_| Response::new(Body::empty())),
        Err(err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "engine_error",
            &err.to_string(),
        ),
    }
}

fn error_response(status: StatusCode, kind: &str, message: &str) -> Response {
    let value = serde_json::json!({"error": {"message": message, "type": kind}});
    json_response(status, &value)
}

fn empty_response() -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .body(Body::empty())
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn chat_error_response(err: &AppError) -> Response {
    match err {
        AppError::PromptTooLong | AppError::ImageInput(_) => error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &err.to_string(),
        ),
        AppError::Canceled => empty_response(),
        AppError::QueueFull => error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "engine_error",
            &err.to_string(),
        ),
        AppError::Stalled(_) => error_response(
            StatusCode::GATEWAY_TIMEOUT,
            "engine_error",
            &err.to_string(),
        ),
        AppError::Unavailable(_) => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_error",
            &err.to_string(),
        ),
        AppError::Other(_) => {
            error_response(StatusCode::BAD_GATEWAY, "engine_error", &err.to_string())
        }
    }
}

async fn read_body(body: Body) -> Result<Bytes, String> {
    match axum::body::to_bytes(body, usize::MAX).await {
        Ok(bytes) => Ok(bytes),
        Err(err) => {
            let message = err.to_string();
            if message.contains("length limit exceeded") || message.contains("body too large") {
                Err("http: request body too large".to_string())
            } else {
                Err(message)
            }
        }
    }
}

fn parse_single<T: serde::de::DeserializeOwned>(body: &[u8]) -> Result<T, String> {
    let text = String::from_utf8_lossy(body);
    let message = match decode_single::<T>(&text) {
        Ok(value) => return Ok(value),
        Err(message) => message,
    };
    if let Some(rest) = message.strip_prefix("unknown field `") {
        if let Some(end) = rest.find('`') {
            return Err(format!("json: unknown field \"{}\"", &rest[..end]));
        }
    }
    Err(message)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizeRequest {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DetokenizeRequest {
    #[serde(default)]
    tokens: Option<Vec<i64>>,
}

async fn health(State(api): State<Arc<Api>>) -> Response {
    if !api.engine.healthy() {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_unavailable",
            &AppError::unavailable().to_string(),
        );
    }
    let body = serde_json::json!({"status": "ok", "context_size": api.engine.max_context()});
    json_response(StatusCode::OK, &body)
}

async fn stats(State(api): State<Arc<Api>>) -> Response {
    let last = match api.engine.last_completion() {
        Some(metrics) => serde_json::to_value(metrics.as_ref()).unwrap_or(serde_json::Value::Null),
        None => serde_json::Value::Null,
    };
    let body = serde_json::json!({"model": api.model(), "last_completion": last});
    json_response(StatusCode::OK, &body)
}

async fn models(State(api): State<Arc<Api>>) -> Response {
    let body = serde_json::json!({
        "object": "list",
        "data": [{"id": api.model(), "object": "model", "owned_by": "local"}],
    });
    json_response(StatusCode::OK, &body)
}

async fn tokenize(State(api): State<Arc<Api>>, request: Request) -> Response {
    let bytes = match read_body(request.into_body()).await {
        Ok(bytes) => bytes,
        Err(message) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &message)
        }
    };
    let request: TokenizeRequest = match parse_single(&bytes) {
        Ok(request) => request,
        Err(message) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &message)
        }
    };
    let content = request.content.unwrap_or_default();
    let limit = api.engine.max_context() as isize;
    let mut ids = Vec::new();
    match api.tok.encode_text(&mut ids, &content, limit, &|| false) {
        Ok(()) => {
            let body = serde_json::json!({"tokens": ids, "count": ids.len()});
            json_response(StatusCode::OK, &body)
        }
        Err(err) => error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &err.to_string(),
        ),
    }
}

async fn detokenize(State(api): State<Arc<Api>>, request: Request) -> Response {
    let bytes = match read_body(request.into_body()).await {
        Ok(bytes) => bytes,
        Err(message) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &message)
        }
    };
    let request: DetokenizeRequest = match parse_single(&bytes) {
        Ok(request) => request,
        Err(message) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &message)
        }
    };
    match api.tok.decode_ids(&request.tokens.unwrap_or_default()) {
        Ok(content) => {
            let body = serde_json::json!({"content": content});
            json_response(StatusCode::OK, &body)
        }
        Err(err) => error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &err.to_string(),
        ),
    }
}

async fn chat(State(api): State<Arc<Api>>, request: Request) -> Response {
    let permit = match api.engine.admit() {
        Ok(permit) => permit,
        Err(err) => return chat_error_response(&err),
    };
    let bytes = match read_body(request.into_body()).await {
        Ok(bytes) => bytes,
        Err(message) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &message)
        }
    };
    let mut input: ChatRequest = match parse_single(&bytes) {
        Ok(input) => input,
        Err(message) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &message)
        }
    };
    if let Err(message) = input.validate(api.model()) {
        return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &message);
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let created = now.as_secs() as i64;
    let nanos = now.as_nanos() as i64;
    let counter = api.next_id.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    let id = format!("chatcmpl-{:x}-{:x}", nanos, counter);
    let model = api.model().to_string();
    if input.stream {
        start_stream_chat(api, input, id, model, created, permit).await
    } else {
        start_plain_chat(api, input, id, model, created, permit).await
    }
}

async fn start_plain_chat(
    api: Arc<Api>,
    mut input: ChatRequest,
    id: String,
    model: String,
    created: i64,
    permit: QueuePermit,
) -> Response {
    let cancel = Cancellation::new();
    let _guard = CancelOnDrop::new(cancel.clone());
    let (tx, rx) = oneshot::channel::<Response>();
    tokio::spawn(async move {
        let _permit = permit;
        let content = Arc::new(Mutex::new(String::new()));
        let reasoning = Arc::new(Mutex::new(String::new()));
        let content_emit = content.clone();
        let reasoning_emit = reasoning.clone();
        let emit = Box::new(move |text: &str, thinking: bool| -> Result<(), AppError> {
            let target = if thinking {
                &reasoning_emit
            } else {
                &content_emit
            };
            let mut target = target
                .lock()
                .map_err(|_| AppError::other("response buffer lock poisoned"))?;
            target.push_str(text);
            Ok(())
        });
        let response = match api
            .complete_with_cancel(&mut input, &id, emit, cancel)
            .await
        {
            Ok(output) => {
                let content = content
                    .lock()
                    .map(|value| value.clone())
                    .unwrap_or_default();
                let reasoning = reasoning
                    .lock()
                    .map(|value| value.clone())
                    .unwrap_or_default();
                let usage = Usage {
                    prompt_tokens: output.result.prompt_tokens,
                    completion_tokens: output.result.tokens,
                    total_tokens: output.result.prompt_tokens + output.result.tokens,
                };
                let response = ChatResponse {
                    id: id.clone(),
                    object: "chat.completion".to_string(),
                    created,
                    model: model.clone(),
                    choices: vec![ChatChoice {
                        index: 0,
                        message: Some(ChatMessage {
                            tool_calls: output.tool_calls,
                            tool_call_id: String::new(),
                            role: "assistant".to_string(),
                            content,
                            reasoning,
                            parts: Vec::new(),
                        }),
                        delta: None,
                        finish_reason: Some(output.result.finish.clone()),
                    }],
                    usage: Some(usage),
                };
                json_response(StatusCode::OK, &response)
            }
            Err(err) => chat_error_response(&err),
        };
        let _ = tx.send(response);
    });
    match rx.await {
        Ok(response) => response,
        Err(_) => error_response(
            StatusCode::BAD_GATEWAY,
            "engine_error",
            &AppError::unavailable().to_string(),
        ),
    }
}

enum StreamMessage {
    Started,
    Chunk(Bytes),
    Rejected(AppError),
    Cancelled,
}

struct SseStream {
    rx: mpsc::UnboundedReceiver<StreamMessage>,
    _guard: CancelOnDrop,
    first: Option<Bytes>,
}

impl Stream for SseStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if let Some(first) = this.first.take() {
            return Poll::Ready(Some(Ok(first)));
        }
        loop {
            match this.rx.poll_recv(cx) {
                Poll::Ready(Some(StreamMessage::Chunk(bytes))) => {
                    return Poll::Ready(Some(Ok(bytes)));
                }
                Poll::Ready(Some(_)) => continue,
                Poll::Ready(None) => return Poll::Ready(None),
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

async fn start_stream_chat(
    api: Arc<Api>,
    mut input: ChatRequest,
    id: String,
    model: String,
    created: i64,
    permit: QueuePermit,
) -> Response {
    let cancel = Cancellation::new();
    let guard = CancelOnDrop::new(cancel.clone());
    let (msg_tx, mut msg_rx) = mpsc::unbounded_channel::<StreamMessage>();
    let started = Arc::new(AtomicBool::new(false));
    let started_emit = started.clone();
    let tx_emit = msg_tx.clone();
    let id_emit = id.clone();
    let model_emit = model.clone();
    let emit = Box::new(move |text: &str, thinking: bool| -> Result<(), AppError> {
        if !started_emit.swap(true, Ordering::SeqCst) {
            let _ = tx_emit.send(StreamMessage::Started);
            let role = role_chunk_event(&id_emit, created, &model_emit);
            if tx_emit
                .send(StreamMessage::Chunk(Bytes::from(role)))
                .is_err()
            {
                return Err(AppError::Canceled);
            }
        }
        let event = delta_event(&id_emit, created, &model_emit, text, thinking);
        tx_emit
            .send(StreamMessage::Chunk(Bytes::from(event)))
            .map_err(|_| AppError::Canceled)
    });
    let cancel_task = cancel.clone();
    let cancel_check = cancel.clone();
    let started_task = started.clone();
    let tx_task = msg_tx.clone();
    let id_task = id.clone();
    let model_task = model.clone();
    tokio::spawn(async move {
        let _permit = permit;
        let result = api
            .complete_with_cancel(&mut input, &id_task, emit, cancel_task)
            .await;
        match result {
            Ok(output) => {
                if !started_task.swap(true, Ordering::SeqCst) {
                    let _ = tx_task.send(StreamMessage::Started);
                    let role = role_chunk_event(&id_task, created, &model_task);
                    let _ = tx_task.send(StreamMessage::Chunk(Bytes::from(role)));
                }
                for (index, call) in output.tool_calls.iter().enumerate() {
                    let event = tool_call_event(&id_task, created, &model_task, index, call);
                    let _ = tx_task.send(StreamMessage::Chunk(Bytes::from(event)));
                }
                let finish = finish_event(&id_task, created, &model_task, &output.result.finish);
                let _ = tx_task.send(StreamMessage::Chunk(Bytes::from(finish)));
                if input.stream_options.include_usage {
                    let usage = Usage {
                        prompt_tokens: output.result.prompt_tokens,
                        completion_tokens: output.result.tokens,
                        total_tokens: output.result.prompt_tokens + output.result.tokens,
                    };
                    let event = usage_event(&id_task, created, &model_task, &usage);
                    let _ = tx_task.send(StreamMessage::Chunk(Bytes::from(event)));
                }
                let _ = tx_task.send(StreamMessage::Chunk(Bytes::from_static(
                    b"data: [DONE]\n\n",
                )));
            }
            Err(err) => {
                if started_task.load(Ordering::SeqCst) {
                    if !cancel_check.is_cancelled() && !err.is_canceled() {
                        let event = sse_error_event(&err);
                        let _ = tx_task.send(StreamMessage::Chunk(Bytes::from(event)));
                    }
                } else if cancel_check.is_cancelled() || err.is_canceled() {
                    let _ = tx_task.send(StreamMessage::Cancelled);
                } else {
                    let _ = tx_task.send(StreamMessage::Rejected(err));
                }
            }
        }
    });
    match msg_rx.recv().await {
        Some(StreamMessage::Started) => {
            let stream = SseStream {
                rx: msg_rx,
                _guard: guard,
                first: None,
            };
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .header(header::CACHE_CONTROL, "no-cache")
                .body(Body::from_stream(stream))
                .unwrap_or_else(|_| Response::new(Body::empty()))
        }
        Some(StreamMessage::Rejected(err)) => chat_error_response(&err),
        Some(StreamMessage::Cancelled) => empty_response(),
        Some(StreamMessage::Chunk(bytes)) => {
            let stream = SseStream {
                rx: msg_rx,
                _guard: guard,
                first: Some(bytes),
            };
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .header(header::CACHE_CONTROL, "no-cache")
                .body(Body::from_stream(stream))
                .unwrap_or_else(|_| Response::new(Body::empty()))
        }
        None => error_response(
            StatusCode::BAD_GATEWAY,
            "engine_error",
            &AppError::unavailable().to_string(),
        ),
    }
}

fn go_escape_json(text: &str) -> String {
    if !text.contains('<')
        && !text.contains('>')
        && !text.contains('&')
        && !text.contains('\u{2028}')
        && !text.contains('\u{2029}')
    {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            other => out.push(other),
        }
    }
    out
}

fn sse_data(json: &str) -> String {
    format!("data: {}\n\n", go_escape_json(json))
}

fn role_chunk_event(id: &str, created: i64, model: &str) -> String {
    let response = ChatResponse {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: vec![ChatChoice {
            index: 0,
            message: None,
            delta: Some(ChunkDelta {
                role: "assistant".to_string(),
                ..ChunkDelta::default()
            }),
            finish_reason: None,
        }],
        usage: None,
    };
    sse_data(&serde_json::to_string(&response).unwrap_or_default())
}

fn delta_event(id: &str, created: i64, model: &str, text: &str, thinking: bool) -> String {
    let mut out = String::with_capacity(text.len() + 192);
    out.push_str("data: {\"id\":");
    out.push_str(&serde_json::to_string(id).unwrap_or_default());
    out.push_str(",\"object\":\"chat.completion.chunk\",\"created\":");
    out.push_str(&created.to_string());
    out.push_str(",\"model\":");
    out.push_str(&serde_json::to_string(model).unwrap_or_default());
    out.push_str(",\"choices\":[{\"index\":0,\"delta\":{\"");
    if thinking {
        out.push_str("reasoning_content");
    } else {
        out.push_str("content");
    }
    out.push_str("\":");
    out.push_str(&serde_json::to_string(text).unwrap_or_default());
    out.push_str("}}]}\n\n");
    go_escape_json(&out)
}

fn tool_call_event(id: &str, created: i64, model: &str, index: usize, call: &ToolCall) -> String {
    let response = ChatResponse {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: vec![ChatChoice {
            index: 0,
            message: None,
            delta: Some(ChunkDelta {
                tool_calls: vec![ToolDelta {
                    index: index as i64,
                    call: call.clone(),
                }],
                ..ChunkDelta::default()
            }),
            finish_reason: None,
        }],
        usage: None,
    };
    sse_data(&serde_json::to_string(&response).unwrap_or_default())
}

fn finish_event(id: &str, created: i64, model: &str, finish: &str) -> String {
    let response = ChatResponse {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: vec![ChatChoice {
            index: 0,
            message: None,
            delta: Some(ChunkDelta::default()),
            finish_reason: Some(finish.to_string()),
        }],
        usage: None,
    };
    sse_data(&serde_json::to_string(&response).unwrap_or_default())
}

fn usage_event(id: &str, created: i64, model: &str, usage: &Usage) -> String {
    let response = ChatResponse {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: Vec::new(),
        usage: Some(usage.clone()),
    };
    sse_data(&serde_json::to_string(&response).unwrap_or_default())
}

fn sse_error_event(err: &AppError) -> String {
    let value = serde_json::json!({"error": {"message": err.to_string(), "type": "engine_error"}});
    sse_data(&value.to_string())
}
