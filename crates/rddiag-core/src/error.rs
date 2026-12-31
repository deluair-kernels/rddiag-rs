//! Error types for `rddiag-core`.

use std::fmt;

/// Error type returned by all `rddiag-core` operations.
#[derive(Debug, Clone, PartialEq)]
pub enum RddiagError {
    /// Invalid user parameter or mismatched array dimensions.
    InvalidInput(String),
    /// Insufficient observations inside a bandwidth or window.
    InsufficientData(String),
    /// Linear algebra system is singular or numerically rank-deficient.
    SingularMatrix(String),
    /// Iterative root-finder or optimizer failed to converge.
    ConvergenceFailure(String),
    /// JSON or CSV parsing error.
    ParseError(String),
    /// Underlying I/O error message.
    IoError(String),
}

impl fmt::Display for RddiagError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::InsufficientData(msg) => write!(f, "insufficient data: {msg}"),
            Self::SingularMatrix(msg) => write!(f, "singular matrix: {msg}"),
            Self::ConvergenceFailure(msg) => write!(f, "convergence failure: {msg}"),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
            Self::IoError(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for RddiagError {}

impl From<std::io::Error> for RddiagError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}
