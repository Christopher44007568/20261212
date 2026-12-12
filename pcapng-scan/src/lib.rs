//! Streaming pcapng scanner.
//!
//! Reads a pcapng stream block-by-block from any `io::Read`, tracking
//! section/interface state so that empty packets, interface deletion
//! (new section), truncated tails, alignment padding and arbitrary
//! chunking never rewrite already-confirmed state.

pub mod reader;
pub mod scanner;
pub mod types;

pub use scanner::{ScanSummary, Scanner};
pub use types::*;
