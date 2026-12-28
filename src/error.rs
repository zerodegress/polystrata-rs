use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppError {
    QueueFull,
    Unavailable(String),
    Stalled(String),
    PromptTooLong,
    ImageInput(String),
    Canceled,
    Other(String),
}

impl AppError {
    pub fn unavailable() -> Self {
        Self::Unavailable("inference engine is unavailable".to_string())
    }

    pub fn other(message: impl Into<String>) -> Self {
        Self::Other(message.into())
    }

    pub fn image_input(reason: impl Into<String>) -> Self {
        Self::ImageInput(reason.into())
    }

    pub fn stalled() -> Self {
        Self::Stalled("strata-poly stopped making progress".to_string())
    }

    pub fn is_unavailable(&self) -> bool {
        matches!(self, Self::Unavailable(_))
    }

    pub fn is_stalled(&self) -> bool {
        matches!(self, Self::Stalled(_))
    }

    pub fn is_prompt_too_long(&self) -> bool {
        matches!(self, Self::PromptTooLong)
    }

    pub fn is_image_input(&self) -> bool {
        matches!(self, Self::ImageInput(_))
    }

    pub fn is_queue_full(&self) -> bool {
        matches!(self, Self::QueueFull)
    }

    pub fn is_canceled(&self) -> bool {
        matches!(self, Self::Canceled)
    }

    pub fn with_unavailable(self) -> Self {
        match self {
            Self::Stalled(_) => self,
            _ => Self::unavailable(),
        }
    }
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QueueFull => f.write_str("inference queue is full"),
            Self::Unavailable(message) | Self::Stalled(message) | Self::Other(message) => {
                f.write_str(message)
            }
            Self::PromptTooLong => {
                f.write_str("prompt and generation budget exceed the model context window")
            }
            Self::ImageInput(reason) => write!(f, "invalid image input: {reason}"),
            Self::Canceled => f.write_str("context canceled"),
        }
    }
}

impl std::error::Error for AppError {}

impl From<std::io::Error> for AppError {
    fn from(value: std::io::Error) -> Self {
        Self::Other(value.to_string())
    }
}

pub const ERR_PROMPT_TOO_LONG: &str = "prompt and generation budget exceed the model context window";
