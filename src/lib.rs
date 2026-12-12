//! Incremental parser for concatenated Bitcoin blocks.
//!
//! The parser never publishes a transaction before its locktime has been
//! consumed.  It keeps only a small parse buffer and the current transaction's
//! hash states, so callers may feed arbitrary chunk boundaries.

mod parser;
mod sha256;

pub use parser::{
    BlockEnd, BlockStreamParser, ErrorKind, Event, ParseError, RangeInfo, TransactionInfo,
};
