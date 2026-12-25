use thiserror::Error;

#[derive(Debug, Error)]
pub enum PocketError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Invalid GGUF file: {0}")]
    InvalidGguf(String),

    #[error("Unsupported architecture: {0}")]
    UnsupportedArch(String),

    #[error("Unsupported quantization type: {0}")]
    UnsupportedQuant(String),

    #[error("Missing required tensor: {0}")]
    MissingTensor(String),

    #[error("Missing required metadata key: {0}")]
    MissingMetadata(String),

    #[error("Shape mismatch for {tensor}: expected {expected}, got {actual}")]
    ShapeMismatch {
        tensor: String,
        expected: String,
        actual: String,
    },

    #[error("Tokenizer error: {0}")]
    Tokenizer(String),

    #[error("Context length exceeded ({pos} >= {max_ctx})")]
    ContextExceeded { pos: usize, max_ctx: usize },

    #[error("Download error: {0}")]
    Download(String),

    #[error("Engine error: {0}")]
    Engine(String),
}

pub type Result<T> = std::result::Result<T, PocketError>;
