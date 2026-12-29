use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::value::RawValue;
use serde_json::Value;
use tokio::sync::{mpsc, oneshot, RwLock};
use tokio_stream::Stream;
use tonic::{Request, Response, Status};

use crate::api::{Api, CompleteOutput};
use crate::cancel::{CancelOnDrop, Cancellation};
use crate::config::{self, Config};
use crate::engine::LaunchError;
use crate::error::AppError;
use crate::proto;
use crate::proto::backend_server::{Backend as BackendService, BackendServer};
use crate::runtime::{self, LoadedModel};
use crate::tokenizer::Tokenizer;
use crate::types::{
    ChatMessage, ChatRequest, ContentPart, FunctionCall, StopSequences, ToolCall, ToolDefinition,
    ToolFunction,
};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

fn link_shutdown(shutdown: &Cancellation, cancel: &Cancellation) -> AbortOnDrop {
    let shutdown = shutdown.clone();
    let cancel = cancel.clone();
    AbortOnDrop(tokio::spawn(async move {
        shutdown.cancelled().await;
        cancel.cancel();
    }))
}

pub struct PredictStreamBody {
    rx: mpsc::Receiver<Result<proto::Reply, Status>>,
    _guard: CancelOnDrop,
    _shutdown_link: AbortOnDrop,
    first: Option<Result<proto::Reply, Status>>,
}

impl Stream for PredictStreamBody {
    type Item = Result<proto::Reply, Status>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if let Some(first) = this.first.take() {
            return Poll::Ready(Some(first));
        }
        this.rx.poll_recv(cx)
    }
}

pub struct Backend {
    base: Config,
    current: Arc<RwLock<Option<LoadedModel>>>,
    shutdown: Cancellation,
}

impl Backend {
    pub fn new(base: Config) -> Self {
        Self {
            base,
            current: Arc::new(RwLock::new(None)),
            shutdown: Cancellation::new(),
        }
    }

    pub fn with_current(base: Config, current: Option<LoadedModel>) -> Self {
        Self {
            base,
            current: Arc::new(RwLock::new(current)),
            shutdown: Cancellation::new(),
        }
    }

    pub fn cancel_all(&self) {
        self.shutdown.cancel();
        if let Ok(guard) = self.current.try_read() {
            if let Some(loaded) = guard.as_ref() {
                loaded.api.engine().mark_unavailable();
            }
        }
    }

    pub async fn release(&self) {
        let mut guard = self.current.write().await;
        if let Some(loaded) = guard.take() {
            loaded.close().await;
        }
    }

    fn model<'a>(current: &'a Option<LoadedModel>, identity: &str) -> Result<&'a Arc<Api>, Status> {
        let loaded = current
            .as_ref()
            .ok_or_else(|| Status::failed_precondition("load a model first"))?;
        let api = &loaded.api;
        if !identity.is_empty() && api.model() != identity {
            return Err(Status::failed_precondition("model identity mismatch"));
        }
        Ok(api)
    }
}

fn next_completion_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    format!("{nanos:x}-{}", NEXT_ID.fetch_add(1, Ordering::Relaxed))
}

fn complete_error(err: AppError) -> Status {
    if err.is_image_input() || err.is_prompt_too_long() {
        Status::invalid_argument(err.to_string())
    } else if err.is_canceled() {
        Status::cancelled(err.to_string())
    } else {
        Status::unknown(err.to_string())
    }
}

fn launch_error(err: LaunchError) -> Status {
    match err {
        LaunchError::Timeout(message) => Status::deadline_exceeded(message),
        LaunchError::Canceled(message) => Status::cancelled(message),
        LaunchError::Other(message) => Status::unknown(message),
    }
}

fn lookup_field<'a>(map: &'a BTreeMap<String, Box<RawValue>>, field: &str) -> Option<&'a str> {
    let mut found = None;
    for (key, value) in map {
        if key.eq_ignore_ascii_case(field) {
            if key == field {
                return Some(value.get());
            }
            found = Some(value.get());
        }
    }
    found
}

fn parse_lenient_string(raw: Option<&str>) -> Result<String, String> {
    let Some(raw) = raw else {
        return Ok(String::new());
    };
    let trimmed = raw.trim();
    if trimmed == "null" {
        return Ok(String::new());
    }
    serde_json::from_str::<String>(trimmed).map_err(|err| err.to_string())
}

fn parse_lenient_bool(raw: Option<&str>) -> Result<bool, String> {
    let Some(raw) = raw else {
        return Ok(false);
    };
    let trimmed = raw.trim();
    if trimmed == "null" {
        return Ok(false);
    }
    serde_json::from_str::<bool>(trimmed).map_err(|err| err.to_string())
}

fn parse_localai_tool_calls(raw: &str) -> Result<Vec<ToolCall>, String> {
    let trimmed = raw.trim();
    if trimmed == "null" {
        return Ok(Vec::new());
    }
    let items: Vec<Box<RawValue>> = serde_json::from_str(trimmed).map_err(|err| err.to_string())?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let item_raw = item.get().trim();
        if item_raw == "null" {
            out.push(ToolCall::default());
            continue;
        }
        let map: BTreeMap<String, Box<RawValue>> =
            serde_json::from_str(item_raw).map_err(|err| err.to_string())?;
        let id = parse_lenient_string(lookup_field(&map, "id"))?;
        let kind = parse_lenient_string(lookup_field(&map, "type"))?;
        let function = match lookup_field(&map, "function").map(str::trim) {
            None | Some("null") => FunctionCall::default(),
            Some(fn_raw) => {
                let fn_map: BTreeMap<String, Box<RawValue>> =
                    serde_json::from_str(fn_raw).map_err(|err| err.to_string())?;
                FunctionCall {
                    name: parse_lenient_string(lookup_field(&fn_map, "name"))?,
                    arguments: parse_lenient_string(lookup_field(&fn_map, "arguments"))?,
                }
            }
        };
        out.push(ToolCall { id, kind, function });
    }
    Ok(out)
}

fn parse_localai_tools(raw: &str) -> Result<Vec<ToolDefinition>, String> {
    let trimmed = raw.trim();
    if trimmed == "null" {
        return Ok(Vec::new());
    }
    let items: Vec<Box<RawValue>> = serde_json::from_str(trimmed).map_err(|err| err.to_string())?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let item_raw = item.get().trim();
        if item_raw == "null" {
            out.push(ToolDefinition::default());
            continue;
        }
        let map: BTreeMap<String, Box<RawValue>> =
            serde_json::from_str(item_raw).map_err(|err| err.to_string())?;
        let kind = parse_lenient_string(lookup_field(&map, "type"))?;
        let function = match lookup_field(&map, "function").map(str::trim) {
            None | Some("null") => ToolFunction::default(),
            Some(fn_raw) => {
                let fn_map: BTreeMap<String, Box<RawValue>> =
                    serde_json::from_str(fn_raw).map_err(|err| err.to_string())?;
                let parameters = match lookup_field(&fn_map, "parameters") {
                    None => None,
                    Some(param_raw) => Some(
                        RawValue::from_string(param_raw.to_string())
                            .map_err(|err| err.to_string())?,
                    ),
                };
                ToolFunction {
                    name: parse_lenient_string(lookup_field(&fn_map, "name"))?,
                    description: parse_lenient_string(lookup_field(&fn_map, "description"))?,
                    parameters,
                    strict: parse_lenient_bool(lookup_field(&fn_map, "strict"))?,
                }
            }
        };
        out.push(ToolDefinition { kind, function });
    }
    Ok(out)
}

fn parse_localai_logit_bias(raw: &str) -> Result<BTreeMap<i64, f64>, String> {
    let trimmed = raw.trim();
    if trimmed == "null" {
        return Ok(BTreeMap::new());
    }
    let map: BTreeMap<String, Value> =
        serde_json::from_str(trimmed).map_err(|err| err.to_string())?;
    let mut out = BTreeMap::new();
    for (key, value) in map {
        let id = key
            .parse::<i64>()
            .map_err(|err| format!("invalid logit_bias key {key:?}: {err}"))?;
        let bias = match value {
            Value::Null => 0.0,
            Value::Number(num) => num
                .as_f64()
                .ok_or_else(|| format!("invalid logit_bias value for {key:?}"))?,
            _ => return Err(format!("invalid logit_bias value for {key:?}")),
        };
        out.insert(id, bias);
    }
    Ok(out)
}

fn family_matches(family: &str, architecture: &str) -> bool {
    family.is_empty()
        || (family == "inkling" && (architecture == "inkling2" || architecture == "inkling2_loop"))
        || (family == "qwen4" && architecture == "qwen4exp")
        || family == architecture
}

fn final_reply(output: CompleteOutput, text: &str, thinking: &str) -> proto::Reply {
    let mut reply = proto::Reply {
        message: text.as_bytes().to_vec(),
        tokens: output.result.tokens as i32,
        prompt_tokens: output.result.prompt_tokens as i32,
        ..Default::default()
    };
    if !text.is_empty() || !thinking.is_empty() || !output.tool_calls.is_empty() {
        let tool_calls = output
            .tool_calls
            .iter()
            .enumerate()
            .map(|(index, call)| proto::ToolCallDelta {
                index: index as i32,
                id: call.id.clone(),
                name: call.function.name.clone(),
                arguments: call.function.arguments.clone(),
            })
            .collect();
        reply.chat_deltas = vec![proto::ChatDelta {
            content: text.to_string(),
            reasoning_content: thinking.to_string(),
            tool_calls,
        }];
    }
    reply
}

pub fn predict_request(
    options: &proto::PredictOptions,
    model: &str,
) -> Result<ChatRequest, String> {
    if !options.grammar.is_empty()
        || !options.audios.is_empty()
        || !options.videos.is_empty()
        || options.logprobs != 0
        || options.top_logprobs != 0
        || options.ignore_eos
    {
        return Err("unsupported grammar, media, logprobs or ignore_eos".to_string());
    }
    let mut r = ChatRequest {
        model: model.to_string(),
        stop: StopSequences(options.stop_prompts.clone()),
        effort: options
            .metadata
            .get("reasoning_effort")
            .cloned()
            .unwrap_or_default(),
        ..Default::default()
    };
    for message in &options.messages {
        let mut tool_calls = Vec::new();
        if !message.tool_calls.is_empty() {
            tool_calls = parse_localai_tool_calls(&message.tool_calls)?;
        }
        r.messages.push(ChatMessage {
            tool_calls,
            tool_call_id: message.tool_call_id.clone(),
            role: message.role.clone(),
            content: message.content.clone(),
            reasoning: message.reasoning_content.clone(),
            parts: Vec::new(),
        });
    }
    if !options.tools.is_empty() {
        r.tools = parse_localai_tools(&options.tools)?;
    }
    if !options.tool_choice.is_empty() {
        let raw = match serde_json::from_str::<Box<RawValue>>(&options.tool_choice) {
            Ok(raw) => raw,
            Err(_) => serde_json::value::to_raw_value(&options.tool_choice)
                .map_err(|err| err.to_string())?,
        };
        r.tool_choice = Some(raw);
    }
    if !options.images.is_empty() {
        if r.messages.is_empty() {
            r.messages.push(ChatMessage {
                role: "user".to_string(),
                content: options.prompt.clone(),
                ..Default::default()
            });
        }
        let Some(index) = r
            .messages
            .iter()
            .rposition(|message| message.role == "user")
        else {
            return Err("images require a user message".to_string());
        };
        let message = &mut r.messages[index];
        if !message.content.is_empty() {
            message.parts.push(ContentPart {
                text: message.content.clone(),
                source: String::new(),
                image: false,
                rows: 0,
            });
        }
        for source in &options.images {
            message.parts.push(ContentPart {
                text: String::new(),
                source: source.clone(),
                image: true,
                rows: 0,
            });
        }
    }
    if r.messages.is_empty() {
        if options.prompt.is_empty() || !r.tools.is_empty() {
            return Err("provide messages for tool calling or a nonempty prompt".to_string());
        }
        r.raw_prompt = Some(options.prompt.clone());
    }
    if options.tokens > 0 {
        r.max_tokens = Some(options.tokens as i64);
    }
    if options.seed > 0 {
        r.seed = Some(options.seed as u64);
    }
    if options.top_k > 0 {
        r.top_k = Some(options.top_k as i64);
    }
    if options.repeat > 0 {
        r.last_n = Some(options.repeat as i64);
    }
    r.temperature = Some(options.temperature as f64);
    if options.top_p != 0.0 {
        r.top_p = Some(options.top_p as f64);
    }
    if options.min_p != 0.0 {
        r.min_p = Some(options.min_p as f64);
    }
    if options.penalty != 0.0 {
        r.repeat_penalty = Some(options.penalty as f64);
    }
    if options.frequency_penalty != 0.0 {
        r.frequency_penalty = Some(options.frequency_penalty as f64);
    }
    if options.presence_penalty != 0.0 {
        r.presence_penalty = Some(options.presence_penalty as f64);
    }
    if !options.logit_bias.is_empty() {
        r.bias = parse_localai_logit_bias(&options.logit_bias)?;
    }
    r.validate(model)?;
    Ok(r)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

pub async fn serve_backend(addr: &str, path: &str) -> Result<(), String> {
    let listener = config::bind_loopback(addr, "gRPC requires a loopback IP").await?;
    let config = config::read_config(path, true)?;
    let backend = Arc::new(Backend::new(config.clone()));
    let service = BackendServer::from_arc(backend.clone())
        .max_decoding_message_size(config::request_limit(config.body_limit) as usize);
    let incoming = tonic::transport::server::TcpIncoming::from(listener)
        .with_nodelay(Some(true))
        .with_keepalive(Some(Duration::from_secs(15)));
    let result = tokio::select! {
        res = tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming(incoming) => res,
        _ = shutdown_signal() => Ok(()),
    };
    backend.cancel_all();
    backend.release().await;
    result.map_err(|err| err.to_string())
}

#[tonic::async_trait]
impl BackendService for Backend {
    type PredictStreamStream = PredictStreamBody;

    async fn health(
        &self,
        _request: Request<proto::HealthMessage>,
    ) -> Result<Response<proto::Reply>, Status> {
        Ok(Response::new(proto::Reply {
            message: b"OK".to_vec(),
            ..Default::default()
        }))
    }

    async fn free(
        &self,
        _request: Request<proto::HealthMessage>,
    ) -> Result<Response<proto::Result>, Status> {
        self.release().await;
        Ok(Response::new(proto::Result {
            success: true,
            ..Default::default()
        }))
    }

    async fn status(
        &self,
        _request: Request<proto::HealthMessage>,
    ) -> Result<Response<proto::StatusResponse>, Status> {
        let state = match self.current.try_read() {
            Err(_) => proto::status_response::State::Busy,
            Ok(guard) => match guard.as_ref() {
                None => proto::status_response::State::Uninitialized,
                Some(loaded) => {
                    let engine = loaded.api.engine();
                    if !engine.healthy() {
                        proto::status_response::State::Error
                    } else if engine.queue_len() > 0 {
                        proto::status_response::State::Busy
                    } else {
                        proto::status_response::State::Ready
                    }
                }
            },
        };
        Ok(Response::new(proto::StatusResponse {
            state: state as i32,
            ..Default::default()
        }))
    }

    async fn load_model(
        &self,
        request: Request<proto::ModelOptions>,
    ) -> Result<Response<proto::Result>, Status> {
        let options = request.into_inner();
        let cancel = Cancellation::new();
        let _guard = CancelOnDrop::new(cancel.clone());
        let _shutdown_link = link_shutdown(&self.shutdown, &cancel);
        let mut guard = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(Status::cancelled("context canceled")),
            guard = self.current.clone().write_owned() => guard,
        };
        let base = self.base.clone();
        let shutdown = self.shutdown.clone();
        let cancel_task = cancel.clone();
        let (tx, rx) = oneshot::channel();
        tokio::spawn(async move {
            let outcome = async {
                let prepared = tokio::task::spawn_blocking(move || {
                    let config =
                        config::model_config(&base, &options).map_err(Status::invalid_argument)?;
                    let metadata = crate::gguf::read_tokenizer_metadata(&config.tokenizer)
                        .map_err(Status::invalid_argument)?;
                    if !family_matches(&config.family, &metadata.architecture) {
                        return Err(Status::invalid_argument("model family does not match GGUF"));
                    }
                    let tokenizer = Arc::new(
                        Tokenizer::new(metadata.clone()).map_err(Status::invalid_argument)?,
                    );
                    Ok::<_, Status>((config, metadata, tokenizer))
                })
                .await
                .map_err(|err| Status::internal(err.to_string()))??;
                if cancel_task.is_cancelled() || shutdown.is_cancelled() {
                    return Err(Status::cancelled("context canceled"));
                }
                let (config, metadata, tokenizer) = prepared;
                if let Some(loaded) = guard.take() {
                    loaded.close().await;
                }
                let loaded =
                    runtime::launch_with_cancel(&config, &metadata, tokenizer, cancel_task)
                        .await
                        .map_err(launch_error)?;
                *guard = Some(loaded);
                Ok(())
            }
            .await;
            let _ = tx.send(outcome);
        });
        match rx.await {
            Ok(Ok(())) => Ok(Response::new(proto::Result {
                success: true,
                ..Default::default()
            })),
            Ok(Err(status)) => Err(status),
            Err(_) => Err(Status::cancelled("context canceled")),
        }
    }

    async fn tokenize_string(
        &self,
        request: Request<proto::PredictOptions>,
    ) -> Result<Response<proto::TokenizationResponse>, Status> {
        let options = request.into_inner();
        let guard = self.current.read().await;
        let api = Self::model(&guard, &options.model_identity)?;
        let tok = api.tokenizer().clone();
        let max_context = api.engine().max_context() as isize;
        let prompt = options.prompt;
        let cancel = Cancellation::new();
        let _guard = CancelOnDrop::new(cancel.clone());
        let shutdown = self.shutdown.clone();
        let cancel_task = cancel.clone();
        let result = tokio::task::spawn_blocking(move || {
            let mut ids = Vec::new();
            tok.encode_text(&mut ids, &prompt, max_context, &|| {
                cancel_task.is_cancelled() || shutdown.is_cancelled()
            })
            .map(|()| ids)
        })
        .await
        .map_err(|err| Status::internal(err.to_string()))?;
        let ids = result.map_err(|err| {
            if err.is_canceled() {
                Status::cancelled(err.to_string())
            } else {
                Status::invalid_argument(err.to_string())
            }
        })?;
        let tokens: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
        Ok(Response::new(proto::TokenizationResponse {
            length: tokens.len() as i32,
            tokens,
        }))
    }

    async fn detokenize(
        &self,
        request: Request<proto::DetokenizeRequest>,
    ) -> Result<Response<proto::DetokenizeResponse>, Status> {
        let options = request.into_inner();
        let guard = self.current.read().await;
        let api = Self::model(&guard, "")?;
        let tok = api.tokenizer().clone();
        let ids: Vec<i64> = options.tokens.iter().map(|&id| id as i64).collect();
        let content = tokio::task::spawn_blocking(move || tok.decode_ids(&ids))
            .await
            .map_err(|err| Status::internal(err.to_string()))?
            .map_err(|err| Status::invalid_argument(err.to_string()))?;
        Ok(Response::new(proto::DetokenizeResponse { content }))
    }

    async fn predict(
        &self,
        request: Request<proto::PredictOptions>,
    ) -> Result<Response<proto::Reply>, Status> {
        let options = request.into_inner();
        let cancel = Cancellation::new();
        let _guard = CancelOnDrop::new(cancel.clone());
        let _shutdown_link = link_shutdown(&self.shutdown, &cancel);
        let guard = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(Status::cancelled("context canceled")),
            guard = self.current.clone().read_owned() => guard,
        };
        let api = Self::model(&guard, &options.model_identity)?.clone();
        let permit = api
            .engine()
            .admit()
            .map_err(|err| Status::resource_exhausted(err.to_string()))?;
        let mut input = predict_request(&options, api.model()).map_err(Status::invalid_argument)?;
        let id = next_completion_id();
        let cancel_task = cancel.clone();
        let (tx, rx) = oneshot::channel();
        tokio::spawn(async move {
            let _guard = guard;
            let _permit = permit;
            let mut text = String::new();
            let mut thinking = String::new();
            let emit_text = &mut text;
            let emit_thinking = &mut thinking;
            let emit: Box<dyn FnMut(&str, bool) -> Result<(), AppError> + Send + '_> =
                Box::new(move |s: &str, reason: bool| -> Result<(), AppError> {
                    if s.is_empty() {
                        return Ok(());
                    }
                    if reason {
                        emit_thinking.push_str(s);
                    } else {
                        emit_text.push_str(s);
                    }
                    Ok(())
                });
            let result = api
                .complete_with_cancel(&mut input, &id, emit, cancel_task)
                .await
                .map(|output| final_reply(output, &text, &thinking))
                .map_err(complete_error);
            let _ = tx.send(result);
        });
        match rx.await {
            Ok(Ok(reply)) => Ok(Response::new(reply)),
            Ok(Err(status)) => Err(status),
            Err(_) => Err(Status::cancelled("context canceled")),
        }
    }

    async fn predict_stream(
        &self,
        request: Request<proto::PredictOptions>,
    ) -> Result<Response<Self::PredictStreamStream>, Status> {
        let options = request.into_inner();
        let cancel = Cancellation::new();
        let guard_cancel = CancelOnDrop::new(cancel.clone());
        let shutdown_link = link_shutdown(&self.shutdown, &cancel);
        let guard = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(Status::cancelled("context canceled")),
            guard = self.current.clone().read_owned() => guard,
        };
        let api = Self::model(&guard, &options.model_identity)?.clone();
        let permit = api
            .engine()
            .admit()
            .map_err(|err| Status::resource_exhausted(err.to_string()))?;
        let mut input = predict_request(&options, api.model()).map_err(Status::invalid_argument)?;
        let id = next_completion_id();
        let (tx, mut rx) = mpsc::channel::<Result<proto::Reply, Status>>(4);
        let pending_replies: Arc<Mutex<Vec<proto::Reply>>> = Arc::new(Mutex::new(Vec::new()));
        let emit_pending = pending_replies.clone();
        let tx_flush = tx.clone();
        let cancel_task = cancel.clone();
        let cancel_flush = cancel.clone();
        let shutdown_flush = self.shutdown.clone();
        let pending_flush = pending_replies.clone();
        tokio::spawn(async move {
            let _guard = guard;
            let _permit = permit;
            let emit: Box<dyn FnMut(&str, bool) -> Result<(), AppError> + Send + '_> =
                Box::new(move |s: &str, reason: bool| -> Result<(), AppError> {
                    if s.is_empty() {
                        return Ok(());
                    }
                    let (content, reasoning) = if reason {
                        (String::new(), s.to_string())
                    } else {
                        (s.to_string(), String::new())
                    };
                    let delta = proto::ChatDelta {
                        content: content.clone(),
                        reasoning_content: reasoning,
                        tool_calls: Vec::new(),
                    };
                    let reply = proto::Reply {
                        message: content.into_bytes(),
                        chat_deltas: vec![delta],
                        ..Default::default()
                    };
                    emit_pending
                        .lock()
                        .map_err(|_| AppError::other("stream buffer lock poisoned"))?
                        .push(reply);
                    Ok(())
                });
            let result = api
                .complete_with_flush(&mut input, &id, emit, cancel_task, || {
                    let drained = match pending_flush.lock() {
                        Ok(mut pending) => std::mem::take(&mut *pending),
                        Err(_) => Vec::new(),
                    };
                    let tx_inner = tx_flush.clone();
                    let cancel_inner = cancel_flush.clone();
                    let shutdown_inner = shutdown_flush.clone();
                    async move {
                        for reply in drained {
                            tokio::select! {
                                biased;
                                _ = shutdown_inner.cancelled() => return Err(AppError::unavailable()),
                                _ = cancel_inner.cancelled() => return Err(AppError::Canceled),
                                res = tx_inner.send(Ok(reply)) => {
                                    if res.is_err() {
                                        return Err(AppError::Canceled);
                                    }
                                }
                            }
                        }
                        Ok(())
                    }
                })
                .await;
            match result {
                Ok(output) => {
                    let last = final_reply(output, "", "");
                    if !last.chat_deltas.is_empty() {
                        let first = proto::Reply {
                            message: last.message.clone(),
                            chat_deltas: last.chat_deltas.clone(),
                            ..Default::default()
                        };
                        if tx.send(Ok(first)).await.is_err() {
                            return;
                        }
                    }
                    let mut final_reply = last;
                    final_reply.chat_deltas.clear();
                    final_reply.message.clear();
                    let _ = tx.send(Ok(final_reply)).await;
                }
                Err(err) => {
                    let _ = tx.send(Err(complete_error(err))).await;
                }
            }
        });
        match rx.recv().await {
            Some(Err(status)) => Err(status),
            Some(Ok(first)) => Ok(Response::new(PredictStreamBody {
                rx,
                _guard: guard_cancel,
                _shutdown_link: shutdown_link,
                first: Some(Ok(first)),
            })),
            None => Err(Status::cancelled("context canceled")),
        }
    }

    async fn embedding(
        &self,
        _request: tonic::Request<crate::proto::PredictOptions>,
    ) -> std::result::Result<tonic::Response<crate::proto::EmbeddingResult>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method Embedding not implemented",
        ))
    }
    async fn generate_image(
        &self,
        _request: tonic::Request<crate::proto::GenerateImageRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::Result>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method GenerateImage not implemented",
        ))
    }
    async fn upscale_image(
        &self,
        _request: tonic::Request<crate::proto::UpscaleImageRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::Result>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method UpscaleImage not implemented",
        ))
    }
    async fn generate_video(
        &self,
        _request: tonic::Request<crate::proto::GenerateVideoRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::Result>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method GenerateVideo not implemented",
        ))
    }
    async fn generate3_d(
        &self,
        _request: tonic::Request<crate::proto::Generate3DRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::Result>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method Generate3D not implemented",
        ))
    }
    type MotionStreamStream =
        tokio_stream::wrappers::ReceiverStream<Result<crate::proto::MotionResponse, tonic::Status>>;
    async fn motion_stream(
        &self,
        _request: tonic::Request<tonic::Streaming<crate::proto::MotionRequest>>,
    ) -> std::result::Result<tonic::Response<Self::MotionStreamStream>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method MotionStream not implemented",
        ))
    }
    async fn animate3_d(
        &self,
        _request: tonic::Request<crate::proto::Animate3DRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::Result>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method Animate3D not implemented",
        ))
    }
    async fn audio_transcription(
        &self,
        _request: tonic::Request<crate::proto::TranscriptRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::TranscriptResult>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method AudioTranscription not implemented",
        ))
    }
    type AudioTranscriptionStreamStream = tokio_stream::wrappers::ReceiverStream<
        Result<crate::proto::TranscriptStreamResponse, tonic::Status>,
    >;
    async fn audio_transcription_stream(
        &self,
        _request: tonic::Request<crate::proto::TranscriptRequest>,
    ) -> std::result::Result<tonic::Response<Self::AudioTranscriptionStreamStream>, tonic::Status>
    {
        Err(tonic::Status::unimplemented(
            "method AudioTranscriptionStream not implemented",
        ))
    }
    type AudioTranscriptionLiveStream = tokio_stream::wrappers::ReceiverStream<
        Result<crate::proto::TranscriptLiveResponse, tonic::Status>,
    >;
    async fn audio_transcription_live(
        &self,
        _request: tonic::Request<tonic::Streaming<crate::proto::TranscriptLiveRequest>>,
    ) -> std::result::Result<tonic::Response<Self::AudioTranscriptionLiveStream>, tonic::Status>
    {
        Err(tonic::Status::unimplemented(
            "method AudioTranscriptionLive not implemented",
        ))
    }
    async fn tts(
        &self,
        _request: tonic::Request<crate::proto::TtsRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::Result>, tonic::Status> {
        Err(tonic::Status::unimplemented("method TTS not implemented"))
    }
    type TTSStreamStream =
        tokio_stream::wrappers::ReceiverStream<Result<crate::proto::Reply, tonic::Status>>;
    async fn tts_stream(
        &self,
        _request: tonic::Request<crate::proto::TtsRequest>,
    ) -> std::result::Result<tonic::Response<Self::TTSStreamStream>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method TTSStream not implemented",
        ))
    }
    type TTSLiveStream =
        tokio_stream::wrappers::ReceiverStream<Result<crate::proto::Reply, tonic::Status>>;
    async fn tts_live(
        &self,
        _request: tonic::Request<tonic::Streaming<crate::proto::TtsRequest>>,
    ) -> std::result::Result<tonic::Response<Self::TTSLiveStream>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method TTSLive not implemented",
        ))
    }
    async fn sound_generation(
        &self,
        _request: tonic::Request<crate::proto::SoundGenerationRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::Result>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method SoundGeneration not implemented",
        ))
    }
    async fn load_progress(
        &self,
        _request: tonic::Request<crate::proto::HealthMessage>,
    ) -> std::result::Result<tonic::Response<crate::proto::LoadProgressResponse>, tonic::Status>
    {
        Err(tonic::Status::unimplemented(
            "method LoadProgress not implemented",
        ))
    }
    async fn detect(
        &self,
        _request: tonic::Request<crate::proto::DetectOptions>,
    ) -> std::result::Result<tonic::Response<crate::proto::DetectResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method Detect not implemented",
        ))
    }
    async fn sound_detection(
        &self,
        _request: tonic::Request<crate::proto::SoundDetectionRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::SoundDetectionResponse>, tonic::Status>
    {
        Err(tonic::Status::unimplemented(
            "method SoundDetection not implemented",
        ))
    }
    async fn depth(
        &self,
        _request: tonic::Request<crate::proto::DepthRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::DepthResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("method Depth not implemented"))
    }
    async fn forecast(
        &self,
        _request: tonic::Request<crate::proto::ForecastRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::ForecastResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method Forecast not implemented",
        ))
    }
    async fn face_verify(
        &self,
        _request: tonic::Request<crate::proto::FaceVerifyRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::FaceVerifyResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method FaceVerify not implemented",
        ))
    }
    async fn face_analyze(
        &self,
        _request: tonic::Request<crate::proto::FaceAnalyzeRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::FaceAnalyzeResponse>, tonic::Status>
    {
        Err(tonic::Status::unimplemented(
            "method FaceAnalyze not implemented",
        ))
    }
    async fn voice_verify(
        &self,
        _request: tonic::Request<crate::proto::VoiceVerifyRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::VoiceVerifyResponse>, tonic::Status>
    {
        Err(tonic::Status::unimplemented(
            "method VoiceVerify not implemented",
        ))
    }
    async fn voice_analyze(
        &self,
        _request: tonic::Request<crate::proto::VoiceAnalyzeRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::VoiceAnalyzeResponse>, tonic::Status>
    {
        Err(tonic::Status::unimplemented(
            "method VoiceAnalyze not implemented",
        ))
    }
    async fn voice_embed(
        &self,
        _request: tonic::Request<crate::proto::VoiceEmbedRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::VoiceEmbedResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method VoiceEmbed not implemented",
        ))
    }
    async fn stores_set(
        &self,
        _request: tonic::Request<crate::proto::StoresSetOptions>,
    ) -> std::result::Result<tonic::Response<crate::proto::Result>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method StoresSet not implemented",
        ))
    }
    async fn stores_delete(
        &self,
        _request: tonic::Request<crate::proto::StoresDeleteOptions>,
    ) -> std::result::Result<tonic::Response<crate::proto::Result>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method StoresDelete not implemented",
        ))
    }
    async fn stores_get(
        &self,
        _request: tonic::Request<crate::proto::StoresGetOptions>,
    ) -> std::result::Result<tonic::Response<crate::proto::StoresGetResult>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method StoresGet not implemented",
        ))
    }
    async fn stores_find(
        &self,
        _request: tonic::Request<crate::proto::StoresFindOptions>,
    ) -> std::result::Result<tonic::Response<crate::proto::StoresFindResult>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method StoresFind not implemented",
        ))
    }
    async fn rerank(
        &self,
        _request: tonic::Request<crate::proto::RerankRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::RerankResult>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method Rerank not implemented",
        ))
    }
    async fn token_classify(
        &self,
        _request: tonic::Request<crate::proto::TokenClassifyRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::TokenClassifyResponse>, tonic::Status>
    {
        Err(tonic::Status::unimplemented(
            "method TokenClassify not implemented",
        ))
    }
    async fn score(
        &self,
        _request: tonic::Request<crate::proto::ScoreRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::ScoreResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("method Score not implemented"))
    }
    async fn get_metrics(
        &self,
        _request: tonic::Request<crate::proto::MetricsRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::MetricsResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method GetMetrics not implemented",
        ))
    }
    async fn slot_cache(
        &self,
        _request: tonic::Request<crate::proto::SlotCacheRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::SlotCacheResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method SlotCache not implemented",
        ))
    }
    async fn vad(
        &self,
        _request: tonic::Request<crate::proto::VadRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::VadResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("method VAD not implemented"))
    }
    async fn diarize(
        &self,
        _request: tonic::Request<crate::proto::DiarizeRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::DiarizeResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method Diarize not implemented",
        ))
    }
    async fn audio_encode(
        &self,
        _request: tonic::Request<crate::proto::AudioEncodeRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::AudioEncodeResult>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method AudioEncode not implemented",
        ))
    }
    async fn audio_decode(
        &self,
        _request: tonic::Request<crate::proto::AudioDecodeRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::AudioDecodeResult>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method AudioDecode not implemented",
        ))
    }
    async fn audio_transform(
        &self,
        _request: tonic::Request<crate::proto::AudioTransformRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::AudioTransformResult>, tonic::Status>
    {
        Err(tonic::Status::unimplemented(
            "method AudioTransform not implemented",
        ))
    }
    type AudioTransformStreamStream = tokio_stream::wrappers::ReceiverStream<
        Result<crate::proto::AudioTransformFrameResponse, tonic::Status>,
    >;
    async fn audio_transform_stream(
        &self,
        _request: tonic::Request<tonic::Streaming<crate::proto::AudioTransformFrameRequest>>,
    ) -> std::result::Result<tonic::Response<Self::AudioTransformStreamStream>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method AudioTransformStream not implemented",
        ))
    }
    type AudioToAudioStreamStream = tokio_stream::wrappers::ReceiverStream<
        Result<crate::proto::AudioToAudioResponse, tonic::Status>,
    >;
    async fn audio_to_audio_stream(
        &self,
        _request: tonic::Request<tonic::Streaming<crate::proto::AudioToAudioRequest>>,
    ) -> std::result::Result<tonic::Response<Self::AudioToAudioStreamStream>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method AudioToAudioStream not implemented",
        ))
    }
    async fn model_metadata(
        &self,
        _request: tonic::Request<crate::proto::ModelOptions>,
    ) -> std::result::Result<tonic::Response<crate::proto::ModelMetadataResponse>, tonic::Status>
    {
        Err(tonic::Status::unimplemented(
            "method ModelMetadata not implemented",
        ))
    }
    async fn start_fine_tune(
        &self,
        _request: tonic::Request<crate::proto::FineTuneRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::FineTuneJobResult>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method StartFineTune not implemented",
        ))
    }
    type FineTuneProgressStream = tokio_stream::wrappers::ReceiverStream<
        Result<crate::proto::FineTuneProgressUpdate, tonic::Status>,
    >;
    async fn fine_tune_progress(
        &self,
        _request: tonic::Request<crate::proto::FineTuneProgressRequest>,
    ) -> std::result::Result<tonic::Response<Self::FineTuneProgressStream>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method FineTuneProgress not implemented",
        ))
    }
    async fn stop_fine_tune(
        &self,
        _request: tonic::Request<crate::proto::FineTuneStopRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::Result>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method StopFineTune not implemented",
        ))
    }
    async fn list_checkpoints(
        &self,
        _request: tonic::Request<crate::proto::ListCheckpointsRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::ListCheckpointsResponse>, tonic::Status>
    {
        Err(tonic::Status::unimplemented(
            "method ListCheckpoints not implemented",
        ))
    }
    async fn export_model(
        &self,
        _request: tonic::Request<crate::proto::ExportModelRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::Result>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method ExportModel not implemented",
        ))
    }
    async fn start_quantization(
        &self,
        _request: tonic::Request<crate::proto::QuantizationRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::QuantizationJobResult>, tonic::Status>
    {
        Err(tonic::Status::unimplemented(
            "method StartQuantization not implemented",
        ))
    }
    type QuantizationProgressStream = tokio_stream::wrappers::ReceiverStream<
        Result<crate::proto::QuantizationProgressUpdate, tonic::Status>,
    >;
    async fn quantization_progress(
        &self,
        _request: tonic::Request<crate::proto::QuantizationProgressRequest>,
    ) -> std::result::Result<tonic::Response<Self::QuantizationProgressStream>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method QuantizationProgress not implemented",
        ))
    }
    async fn stop_quantization(
        &self,
        _request: tonic::Request<crate::proto::QuantizationStopRequest>,
    ) -> std::result::Result<tonic::Response<crate::proto::Result>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method StopQuantization not implemented",
        ))
    }
    type ForwardStream =
        tokio_stream::wrappers::ReceiverStream<Result<crate::proto::ForwardReply, tonic::Status>>;
    async fn forward(
        &self,
        _request: tonic::Request<tonic::Streaming<crate::proto::ForwardRequest>>,
    ) -> std::result::Result<tonic::Response<Self::ForwardStream>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "method Forward not implemented",
        ))
    }
}
