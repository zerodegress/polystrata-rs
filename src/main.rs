#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fmt;
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, Response};
use hyper::body::{Body as HyperBody, Frame, SizeHint};
use hyper::server::conn::http1;
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::service::TowerToHyperService;
use polystrata_rs::cancel::Cancellation;
use polystrata_rs::config;
use polystrata_rs::gguf;
use polystrata_rs::localai;
use polystrata_rs::runtime;
use polystrata_rs::tokenizer::Tokenizer;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinSet;
use tokio::time::{Instant, Sleep};
use tracing_subscriber::EnvFilter;

const READ_HEADER_TIMEOUT: Duration = Duration::from_secs(10);
const IDLE_TIMEOUT: Duration = Duration::from_secs(90);
const DRAIN_TIMEOUT: Duration = Duration::from_secs(25);

#[derive(Debug)]
struct Cli {
    config: String,
    check_config: bool,
    addr: String,
}

#[derive(Debug)]
enum CliAction {
    Run(Cli),
    Help,
    Error(String),
}

fn parse_go_bool(value: &str) -> Option<bool> {
    match value {
        "1" | "t" | "T" | "TRUE" | "true" | "True" => Some(true),
        "0" | "f" | "F" | "FALSE" | "false" | "False" => Some(false),
        _ => None,
    }
}

fn parse_cli_args<I: IntoIterator<Item = OsString>>(args: I) -> CliAction {
    let mut iter = args.into_iter();
    let _program = iter.next();
    let mut config = "config.json".to_string();
    let mut check_config = false;
    let mut addr = String::new();

    while let Some(arg) = iter.next() {
        let Some(text) = arg.to_str() else {
            // Non-flag non-UTF-8 positional argument stops Go flag parsing.
            break;
        };
        if text.len() < 2 || !text.starts_with('-') {
            break;
        }
        if text == "--" {
            break;
        }
        let mut num_minuses = 1;
        if text.as_bytes()[1] == b'-' {
            num_minuses = 2;
            if text.len() == 2 {
                break;
            }
        }
        let name_part = &text[num_minuses..];
        if name_part.is_empty() || name_part.starts_with('-') || name_part.starts_with('=') {
            return CliAction::Error(format!("bad flag syntax: {text}"));
        }
        let (name, has_value, value) = match name_part.split_once('=') {
            Some((name, value)) => (name, true, Some(value)),
            None => (name_part, false, None),
        };
        if name == "h" || name == "help" {
            return CliAction::Help;
        }
        match name {
            "config" => {
                if has_value {
                    config = value.unwrap_or_default().to_string();
                } else {
                    let Some(next) = iter.next() else {
                        return CliAction::Error(format!("flag needs an argument: -{name}"));
                    };
                    config = next.to_string_lossy().into_owned();
                }
            }
            "addr" => {
                if has_value {
                    addr = value.unwrap_or_default().to_string();
                } else {
                    let Some(next) = iter.next() else {
                        return CliAction::Error(format!("flag needs an argument: -{name}"));
                    };
                    addr = next.to_string_lossy().into_owned();
                }
            }
            "check-config" => {
                if has_value {
                    let raw = value.unwrap_or_default();
                    let Some(parsed) = parse_go_bool(raw) else {
                        return CliAction::Error(format!(
                            "invalid boolean value {raw:?} for -{name}: parse error"
                        ));
                    };
                    check_config = parsed;
                } else {
                    check_config = true;
                }
            }
            _ => {
                return CliAction::Error(format!("flag provided but not defined: -{name}"));
            }
        }
    }

    CliAction::Run(Cli {
        config,
        check_config,
        addr,
    })
}

fn print_usage(program: &str) {
    eprintln!("Usage of {program}:");
    eprintln!("  -addr string");
    eprintln!("        LocalAI gRPC loopback address");
    eprintln!("  -check-config");
    eprintln!("        check configuration and read the GGUF tokenizer");
    eprintln!("  -config string");
    eprintln!("        JSON service configuration (default \"config.json\")");
}

#[derive(Debug)]
enum ServiceError {
    EngineExit(String),
    Other(String),
}

impl fmt::Display for ServiceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EngineExit(message) | Self::Other(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ServiceError {}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_ansi(false)
        .with_writer(std::io::stderr)
        .try_init();
}

async fn wait_for_signal() {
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

struct InFlightGuard(Arc<AtomicBool>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct InFlightBody {
    inner: Body,
    _guard: InFlightGuard,
}

impl HyperBody for InFlightBody {
    type Data = <Body as HyperBody>::Data;
    type Error = <Body as HyperBody>::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

#[derive(Clone)]
struct TrackingService<S> {
    inner: S,
    in_flight: Arc<AtomicBool>,
}

impl<S> hyper::service::Service<Request<hyper::body::Incoming>> for TrackingService<S>
where
    S: hyper::service::Service<Request<hyper::body::Incoming>, Response = Response<Body>> + Clone,
    S::Future: Send + 'static,
{
    type Response = Response<InFlightBody>;
    type Error = S::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn call(&self, req: Request<hyper::body::Incoming>) -> Self::Future {
        let in_flight = self.in_flight.clone();
        in_flight.store(true, Ordering::Release);
        let guard = InFlightGuard(in_flight);
        let fut = self.inner.call(req);
        Box::pin(async move {
            let response = fut.await?;
            Ok(response.map(|body| InFlightBody {
                inner: body,
                _guard: guard,
            }))
        })
    }
}

struct IdleTimeoutStream {
    inner: TcpStream,
    in_flight: Arc<AtomicBool>,
    idle_timeout: Duration,
    sleep: Pin<Box<Sleep>>,
    armed: bool,
}

impl IdleTimeoutStream {
    fn new(inner: TcpStream, in_flight: Arc<AtomicBool>, idle_timeout: Duration) -> Self {
        Self {
            inner,
            in_flight,
            idle_timeout,
            sleep: Box::pin(tokio::time::sleep(idle_timeout)),
            armed: false,
        }
    }
}

impl AsyncRead for IdleTimeoutStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let before = buf.filled().len();
        match Pin::new(&mut self.inner).poll_read(cx, buf) {
            Poll::Ready(result) => {
                if buf.filled().len() > before {
                    self.armed = false;
                }
                Poll::Ready(result)
            }
            Poll::Pending => {
                if self.in_flight.load(Ordering::Acquire) {
                    self.armed = false;
                    return Poll::Pending;
                }
                if !self.armed {
                    let deadline = Instant::now() + self.idle_timeout;
                    self.sleep.as_mut().reset(deadline);
                    self.armed = true;
                }
                if self.sleep.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "idle timeout",
                    )));
                }
                Poll::Pending
            }
        }
    }
}

impl AsyncWrite for IdleTimeoutStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

async fn serve_http(
    listener: TcpListener,
    routes: axum::Router,
    shutdown: Cancellation,
) -> Result<(), String> {
    let mut connections: JoinSet<()> = JoinSet::new();
    let accept_error = loop {
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => break None,
            _ = connections.join_next(), if !connections.is_empty() => continue,
            accepted = listener.accept() => match accepted {
                Ok((stream, _peer)) => {
                    let _ = stream.set_nodelay(true);
                    let in_flight = Arc::new(AtomicBool::new(false));
                    let io = TokioIo::new(IdleTimeoutStream::new(stream, in_flight.clone(), IDLE_TIMEOUT));
                    let service = TrackingService {
                        inner: TowerToHyperService::new(routes.clone()),
                        in_flight,
                    };
                    let conn_shutdown = shutdown.clone();
                    connections.spawn(async move {
                        let mut builder = http1::Builder::new();
                        builder
                            .timer(TokioTimer::new())
                            .header_read_timeout(READ_HEADER_TIMEOUT);
                        let conn = builder.serve_connection(io, service);
                        tokio::pin!(conn);
                        tokio::select! {
                            _ = &mut conn => {}
                            _ = conn_shutdown.cancelled() => {
                                conn.as_mut().graceful_shutdown();
                                let _ = conn.await;
                            }
                        }
                    });
                }
                Err(err) => break Some(err.to_string()),
            }
        }
    };
    drop(listener);
    if !connections.is_empty() {
        let drained = tokio::time::timeout(DRAIN_TIMEOUT, async {
            while connections.join_next().await.is_some() {}
        })
        .await;
        if drained.is_err() {
            connections.abort_all();
            while connections.join_next().await.is_some() {}
            return match accept_error {
                Some(err) => Err(format!("{err}\ncontext deadline exceeded")),
                None => Err("context deadline exceeded".to_string()),
            };
        }
    }
    match accept_error {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

async fn drain_server(
    mut handle: tokio::task::JoinHandle<Result<(), String>>,
) -> Result<(), ServiceError> {
    match tokio::time::timeout(DRAIN_TIMEOUT + Duration::from_secs(1), &mut handle).await {
        Ok(Ok(Ok(()))) => Ok(()),
        Ok(Ok(Err(err))) => Err(ServiceError::Other(err)),
        Ok(Err(err)) => Err(ServiceError::Other(err.to_string())),
        Err(_) => {
            handle.abort();
            let _ = (&mut handle).await;
            Err(ServiceError::Other("context deadline exceeded".to_string()))
        }
    }
}

fn join_errors(
    exit_error: Option<ServiceError>,
    drain: Result<(), ServiceError>,
) -> Result<(), ServiceError> {
    match (exit_error, drain) {
        (None, Ok(())) => Ok(()),
        (None, Err(err)) => Err(err),
        (Some(err), Ok(())) => Err(err),
        (Some(ServiceError::EngineExit(message)), Err(drain_err)) => {
            Err(ServiceError::EngineExit(format!("{message}\n{drain_err}")))
        }
        (Some(ServiceError::Other(message)), Err(drain_err)) => {
            Err(ServiceError::Other(format!("{message}\n{drain_err}")))
        }
    }
}

async fn run_service(path: &str, check: bool, signals: Cancellation) -> Result<(), ServiceError> {
    let config = config::load_config(path).map_err(ServiceError::Other)?;
    let metadata = gguf::read_tokenizer_metadata(&config.tokenizer).map_err(|err| {
        ServiceError::Other(format!("read tokenizer from {}: {err}", config.tokenizer))
    })?;
    let tokenizer = Arc::new(Tokenizer::new(metadata.clone()).map_err(ServiceError::Other)?);
    if check {
        println!(
            "{} tokenizer loaded from {} ({} tokens)",
            metadata.pre,
            config.tokenizer,
            tokenizer.token_count()
        );
        return Ok(());
    }

    init_tracing();
    let listener = config::bind_loopback(&config.listen, &format!("listen {}", config.listen))
        .await
        .map_err(ServiceError::Other)?;
    let addr = listener
        .local_addr()
        .map_err(|err| ServiceError::Other(err.to_string()))?;

    let loaded =
        match runtime::launch_with_cancel(&config, &metadata, tokenizer, signals.clone()).await {
            Ok(loaded) => loaded,
            Err(err) => {
                if signals.is_cancelled() {
                    return Ok(());
                }
                return Err(ServiceError::Other(err.to_string()));
            }
        };
    let api = loaded.api.clone();
    let engine = api.engine().clone();
    let shutdown = Cancellation::new();
    let routes = api.routes();
    let mut server_handle: tokio::task::JoinHandle<Result<(), String>> =
        tokio::spawn(serve_http(listener, routes, shutdown.clone()));
    tracing::info!(
        "serving {} at http://{}/v1 (context {})",
        config.model,
        addr,
        engine.max_context()
    );

    let mut server_done = false;
    let exit_error = tokio::select! {
        result = &mut server_handle => {
            server_done = true;
            match result {
                Ok(Ok(())) => None,
                Ok(Err(err)) => Some(ServiceError::Other(err)),
                Err(err) => Some(ServiceError::Other(err.to_string())),
            }
        }
        _ = engine.wait_closed() => {
            let wait_error = engine.exit_error().unwrap_or_else(|| "<nil>".to_string());
            Some(ServiceError::EngineExit(format!(
                "strata-poly exited: {wait_error}\n{}",
                engine.log_tail()
            )))
        }
        _ = signals.cancelled() => None,
    };

    engine.mark_unavailable();
    shutdown.cancel();
    let drain = if server_done {
        Ok(())
    } else {
        drain_server(server_handle).await
    };
    loaded.close().await;
    join_errors(exit_error, drain)
}

#[tokio::main]
async fn main() {
    let raw_args: Vec<OsString> = std::env::args_os().collect();
    let program = raw_args
        .first()
        .and_then(|value| value.to_str())
        .unwrap_or("polystrata-rs")
        .to_string();
    let cli = match parse_cli_args(raw_args) {
        CliAction::Run(cli) => cli,
        CliAction::Help => {
            print_usage(&program);
            return;
        }
        CliAction::Error(message) => {
            eprintln!("{message}");
            print_usage(&program);
            std::process::exit(2);
        }
    };
    if !cli.addr.is_empty() {
        init_tracing();
        if let Err(err) = localai::serve_backend(&cli.addr, &cli.config).await {
            eprintln!("{err}");
            std::process::exit(1);
        }
        return;
    }
    let signals = Cancellation::new();
    let signal_token = signals.clone();
    tokio::spawn(async move {
        wait_for_signal().await;
        signal_token.cancel();
    });
    for attempt in 0..=3 {
        match run_service(&cli.config, cli.check_config, signals.clone()).await {
            Ok(()) => return,
            Err(ServiceError::EngineExit(message)) if attempt < 3 => {
                eprintln!("{message}; restarting engine");
                tokio::select! {
                    biased;
                    _ = signals.cancelled() => return,
                    _ = tokio::time::sleep(Duration::from_secs(1u64 << attempt)) => {}
                }
            }
            Err(err) => {
                eprintln!("{err}");
                std::process::exit(1);
            }
        }
    }
}
