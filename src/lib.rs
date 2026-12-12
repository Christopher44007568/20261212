//! Incremental parser for the header of NetCDF classic (CDF-1/CDF-2) files.

mod error;
mod json;
mod model;
mod parser;

pub use error::{Issue, ParseError, Result};
pub use json::to_json;
pub use model::{Attribute, Dimension, FileFormat, Header, RecordLayout, Variable};
pub use parser::{HeaderParser, PushOutcome};

/// Parse one in-memory classic header.  The buffer length is supplied as the
/// file length so STREAMING record counts can be resolved when data is present.
pub fn parse_bytes(bytes: &[u8]) -> Header {
    let mut parser = HeaderParser::new();
    let _ = parser.push(bytes);
    parser.finish(Some(bytes.len() as u64))
}
