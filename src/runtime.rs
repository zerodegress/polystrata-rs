use std::sync::Arc;
use std::time::Duration;

use crate::api::Api;
use crate::config::Config;
use crate::engine::Engine;
use crate::gguf::TokenizerMetadata;
use crate::optimization::prepare_optimization;
use crate::profile_lock::ProfileLease;
use crate::token_frequency::FrequencyWriter;
use crate::tokenizer::Tokenizer;

pub struct LoadedModel {
    pub api: Arc<Api>,
    pub lease: Option<Arc<ProfileLease>>,
    pub flush: Option<FrequencyWriter>,
}

impl LoadedModel {
    pub async fn close(self) {
        let LoadedModel { api, lease, flush } = self;
        api.close().await;
        api.engine().close().await;
        if let Some(flush) = flush {
            flush.stop().await;
        }
        drop(lease);
    }
}

pub async fn launch(
    config: &Config,
    metadata: &TokenizerMetadata,
    tok: Arc<Tokenizer>,
) -> Result<LoadedModel, String> {
    let (engine_config, lease) = prepare_optimization(config, metadata, Some(tok.as_ref()));
    let frequency = engine_config.frequency.clone();
    let startup_timeout = Duration::from_secs(config.start_time.max(0) as u64);
    let engine = match Engine::start(engine_config, startup_timeout).await {
        Ok(engine) => engine,
        Err(err) => {
            drop(lease);
            return Err(err);
        }
    };
    if config.progress_timeout > 0 {
        engine.set_progress_timeout(Duration::from_secs(config.progress_timeout as u64));
    }
    let api = Arc::new(Api::new(config, engine, tok));
    let flush = frequency.as_ref().map(|frequency| frequency.start());
    Ok(LoadedModel { api, lease, flush })
}
