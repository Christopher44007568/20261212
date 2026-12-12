//! Error type: the first decoding error and its byte position.

use core::fmt;

/// The first decoding error. Decoding stops at this point; no bytes at or
/// after `pos` are interpreted as part of any item.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodeError {
    /// Absolute byte offset in the input stream where the error was detected.
    pub pos: u64,
    /// What went wrong.
    pub kind: ErrorKind,
}

/// The kind of a decoding error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// A declared length cannot be represented: `payload_start + length`
    /// overflows `u64` (e.g. `0xbf` followed by eight `0xff` bytes).
    /// `pos` is the offset of the item's prefix byte.
    LengthOverflow,
    /// An item's declared end exceeds the end of its enclosing list, i.e. a
    /// truncated length that would otherwise consume bytes belonging to the
    /// *next* object. The decoder never reads past the enclosing list's
    /// boundary. `pos` is the offset of the item's prefix byte.
    Truncated,
    /// The input ended in the middle of an item (or no item was seen at all
    /// in single-value mode). `pos` is the offset where more bytes were
    /// needed, i.e. the total number of bytes fed.
    UnexpectedEnd,
    /// Extra bytes follow a complete top-level value in single-value mode.
    /// `pos` is the offset of the first trailing byte.
    TrailingBytes,
    /// Nesting deeper than the configured maximum depth. `pos` is the offset
    /// of the offending list's prefix byte.
    NestingTooDeep,
}

impl ErrorKind {
    fn description(self) -> &'static str {
        match self {
            ErrorKind::LengthOverflow => "declared length overflows u64",
            ErrorKind::Truncated => "item length exceeds enclosing list boundary",
            ErrorKind::UnexpectedEnd => "unexpected end of input",
            ErrorKind::TrailingBytes => "trailing bytes after top-level value",
            ErrorKind::NestingTooDeep => "nesting too deep",
        }
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RLP decode error at byte {}: {}", self.pos, self.kind.description())
    }
}

impl std::error::Error for DecodeError {}
