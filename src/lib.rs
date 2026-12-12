//! Streaming RLP (Recursive Length Prefix) decoder.
//!
//! # What it produces
//!
//! - **Value tree** — [`Node`] / [`Value`] via [`decode`], [`decode_sequence`]
//!   or the chunked [`TreeBuilder`].
//! - **Empty-value kinds** — the empty string `0x80` ([`Value::Bytes`]) and
//!   the empty list `0xc0` ([`Value::List`]) are distinct and never merged.
//! - **Raw byte ranges** — every node carries `start..end`, the exact input
//!   range of the item (header + payload).
//! - **Nesting depth** — every node/event carries its depth (root = 0).
//! - **First error position** — [`DecodeError`] reports the exact offset and
//!   [`ErrorKind`] of the first problem; decoding stops there.
//!
//! # Streaming guarantees
//!
//! The [`Decoder`] consumes arbitrarily chunked input. The event sequence —
//! including the terminal error — is a pure function of the byte stream:
//! any chunking of the same bytes yields exactly the same events as parsing
//! the whole buffer at once. Decoder bookkeeping is bounded (one 32-byte
//! frame per open list plus a 9-byte header buffer, far below 128 KiB at
//! the default depth limit); string payloads are drained in bulk without
//! per-byte work, which keeps decoding above 300 MB/s.
//!
//! # Error semantics
//!
//! - [`ErrorKind::LengthOverflow`] — declared length overflows `u64`
//!   (e.g. `0xbf` followed by eight `0xff` bytes).
//! - [`ErrorKind::Truncated`] — an item's declared end crosses the end of
//!   its enclosing list. The decoder never reads those missing bytes, so a
//!   truncated length cannot consume the next object.
//! - [`ErrorKind::TrailingBytes`] — bytes after a complete top-level value
//!   in single-value mode.
//! - [`ErrorKind::UnexpectedEnd`] — input ended mid-item (reported by
//!   [`Decoder::finish`]).
//! - [`ErrorKind::NestingTooDeep`] — nesting past the depth limit.
//!
//! Length prefixes are verified structurally; non-minimal ("non-canonical")
//! long forms are accepted.
//!
//! # Object identity
//!
//! Every item gets a unique `id` in decode order. Duplicate objects — same
//! bytes appearing repeatedly — decode to distinct nodes with distinct ids
//! and distinct raw ranges; nothing is deduplicated or merged.

mod decoder;
mod error;
mod event;
mod tree;

pub use decoder::{Decoder, Sink, DEFAULT_MAX_DEPTH};
pub use error::{DecodeError, ErrorKind};
pub use event::Event;
pub use tree::{decode, decode_sequence, Node, TreeBuilder, Value};
