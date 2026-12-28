use std::path::PathBuf;
use std::time::Duration;

use crate::config::VisionConfig;
use crate::error::AppError;
use crate::types::ChatRequest;

#[derive(Debug, Default)]
pub struct VisionCleanup {
    _path: Option<PathBuf>,
}

pub struct VisionEncoder {}

impl VisionEncoder {
    pub fn new(_cfg: VisionConfig, _timeout: Duration) -> Self { Self {} }
    pub async fn encode_images(&self, request: &mut ChatRequest, limit: isize) -> Result<VisionCleanup, AppError> {
        let has_images = request.messages.iter().any(|m| m.parts.iter().any(|p| p.image));
        if has_images {
            return Err(AppError::image_input("image input requires an enabled vision encoder and projector"));
        }
        let _ = limit;
        Ok(VisionCleanup::default())
    }
    pub async fn close(&self) {}
}
