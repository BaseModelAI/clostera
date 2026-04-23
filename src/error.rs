use ndarray::ShapeError;
use ndarray_linalg::error::LinalgError;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, PqkError>;

#[derive(Debug, Error)]
pub enum PqkError {
    #[error("{0}")]
    InvalidArgument(String),
    #[error("shape error: {0}")]
    Shape(#[from] ShapeError),
    #[error("linear algebra error: {0}")]
    Linalg(#[from] LinalgError),
}

pub fn invalid_argument(message: impl Into<String>) -> PqkError {
    PqkError::InvalidArgument(message.into())
}
