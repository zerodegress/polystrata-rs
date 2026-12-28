#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use polystrata_rs::cancel::Cancellation;
use polystrata_rs::config;
use polystrata_rs::gguf;
use polystrata_rs::localai;
use polystrata_rs::runtime;
use polystrata_rs::tokenizer::Tokenizer;
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "polystrata-rs",
    version,
    about = "PolyStrata service and LocalAI gRPC backend"
)]
struct Cli {
    #[arg(
        long,
        default_value = "config.json",
        help = "JSON service configuration"
    )]
    config: String,
    #[arg(long, help = "check configuration and read the GGUF tokenizer")]
    check_config: bool,
    #[arg(long, default_value = "", help = "LocalAI gRPC loopback address")]
    addr: String,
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

fn normalize_args<I: IntoIterator<Item = OsString>>(args: I) -> Vec<OsString> {
    args.into_iter()
        .enumerate()
        .filter_map(|(index, arg)| {
            if index == 0 {
                return Some(arg);
            }
            let Some(text) = arg.to_str() else {
                return Some(arg);
            };
            let Some(rest) = text.strip_prefix('-') else {
                return Some(arg);
            };
            if rest.starts_with('-') {
                if let Some((name, value)) = rest.trim_start_matches('-').split_once('=') {
                    if name == "check-config" {
                        match value.to_ascii_lowercase().as_str() {
                            "true" | "1" | "t" => return Some(OsString::from("--check-config")),
                            "false" | "0" | "f" => return None,
                            _ => return Some(arg),
                        }
                    }
                }
                return Some(arg);
            }
            if let Some((name, value)) = rest.split_once('=') {
                if name == "check-config" {
                    match value.to_ascii_lowercase().as_str() {
                        "true" | "1" | "t" => return Some(OsString::from("--check-config")),
                        "false" | "0" | "f" => return None,
                        _ => return Some(arg),
                    }
                }
            }
            let name = rest.split('=').next().unwrap_or("");
            if matches!(name, "config" | "check-config" | "addr") {
                Some(OsString::from(format!("-{text}")))
            } else {
                Some(arg)
            }
        })
        .collect()
}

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

async fn drain_server(
    mut handle: tokio::task::JoinHandle<Result<(), String>>,
) -> Result<(), ServiceError> {
    match tokio::time::timeout(Duration::from_secs(25), &mut handle).await {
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

async fn run_service(path: &str, check: bool) -> Result<(), ServiceError> {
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
    let listener = TcpListener::bind(&config.listen)
        .await
        .map_err(|err| ServiceError::Other(err.to_string()))?;
    let addr = listener
        .local_addr()
        .map_err(|err| ServiceError::Other(err.to_string()))?;
    let signals = Cancellation::new();
    let signal_token = signals.clone();
    tokio::spawn(async move {
        wait_for_signal().await;
        signal_token.cancel();
    });

    let loaded = runtime::launch(&config, &metadata, tokenizer)
        .await
        .map_err(ServiceError::Other)?;
    let api = loaded.api.clone();
    let engine = api.engine().clone();
    let shutdown = Cancellation::new();
    let shutdown_token = shutdown.clone();
    let routes = api.routes();
    let mut server_handle: tokio::task::JoinHandle<Result<(), String>> = tokio::spawn(async move {
        axum::serve(listener, routes)
            .with_graceful_shutdown(async move { shutdown_token.cancelled().await })
            .await
            .map_err(|err| err.to_string())
    });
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
    let cli = Cli::parse_from(normalize_args(std::env::args_os()));
    if !cli.addr.is_empty() {
        if let Err(err) = localai::serve_backend(&cli.addr, &cli.config).await {
            eprintln!("{err}");
            std::process::exit(1);
        }
        return;
    }
    for attempt in 0..=3 {
        match run_service(&cli.config, cli.check_config).await {
            Ok(()) => return,
            Err(ServiceError::EngineExit(message)) if attempt < 3 => {
                eprintln!("{message}; restarting engine");
                tokio::time::sleep(Duration::from_secs(1u64 << attempt)).await;
            }
            Err(err) => {
                eprintln!("{err}");
                std::process::exit(1);
            }
        }
    }
}
