//! Value tree built on top of the streaming decoder.
//!
//! The tree is the *output* of decoding: it owns the decoded payloads, so
//! its size tracks the input. The [`Decoder`](crate::Decoder) itself stays
//! tiny; use it directly with a [`Sink`](crate::Sink) for bounded-memory
//! streaming.

use crate::{DecodeError, Decoder, Event, Sink};

/// A decoded RLP value.
///
/// The empty string (`0x80`) and the empty list (`0xc0`) are distinct
/// values and are never merged: `Bytes(vec![])` vs `List(vec![])`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    /// Payload bytes of a string item (empty for `0x80`).
    Bytes(Vec<u8>),
    /// Children of a list item (empty for `0xc0`).
    List(Vec<Node>),
}

/// One decoded item: its value plus identity, raw byte range and depth.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    /// Unique object identity, assigned in decode order. Two items with
    /// identical bytes are still distinct objects with distinct ids.
    pub id: u64,
    /// Raw range of the whole item (header + payload) in the input.
    pub start: u64,
    pub end: u64,
    /// Nesting depth: 0 for the top-level value, +1 per enclosing list.
    pub depth: u32,
    pub value: Value,
}

impl Node {
    /// Deepest nesting level reachable from this node (its own depth counts).
    pub fn max_depth(&self) -> u32 {
        match &self.value {
            Value::Bytes(_) => self.depth,
            Value::List(children) => {
                children.iter().map(Node::max_depth).max().unwrap_or(self.depth)
            }
        }
    }

    /// True for the empty string `0x80` (never for the empty list `0xc0`).
    pub fn is_empty_string(&self) -> bool {
        matches!(&self.value, Value::Bytes(b) if b.is_empty())
    }

    /// True for the empty list `0xc0` (never for the empty string `0x80`).
    pub fn is_empty_list(&self) -> bool {
        matches!(&self.value, Value::List(c) if c.is_empty())
    }
}

struct PartialList {
    id: u64,
    start: u64,
    depth: u32,
    children: Vec<Node>,
}

/// Sink side of the builder: keeps the raw input so string payloads can be
/// copied out when an item completes.
struct Builder {
    input: Vec<u8>,
    roots: Vec<Node>,
    open: Vec<PartialList>,
}

impl Builder {
    fn attach(&mut self, node: Node) {
        match self.open.last_mut() {
            Some(top) => top.children.push(node),
            None => self.roots.push(node),
        }
    }
}

impl Sink for Builder {
    fn event(&mut self, ev: Event) {
        match ev {
            Event::String { id, start, end, payload_start, depth } => {
                let bytes = self.input[payload_start as usize..end as usize].to_vec();
                self.attach(Node { id, start, end, depth, value: Value::Bytes(bytes) });
            }
            Event::ListBegin { id, start, depth } => {
                self.open.push(PartialList { id, start, depth, children: Vec::new() });
            }
            Event::ListEnd { id, start, end, depth } => {
                let part = self.open.pop().expect("decoder emits balanced events");
                debug_assert_eq!(part.id, id);
                debug_assert_eq!(part.start, start);
                debug_assert_eq!(part.depth, depth);
                self.attach(Node { id, start, end, depth, value: Value::List(part.children) });
            }
        }
    }
}

/// Builds a value tree from arbitrarily chunked input.
///
/// A half-finished list is never committed: it only becomes part of the
/// tree when its `ListEnd` arrives, and [`finish`](Self::finish) fails if
/// any list is still open.
pub struct TreeBuilder {
    dec: Decoder,
    b: Builder,
}

impl Default for TreeBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl TreeBuilder {
    /// Builder for exactly one top-level value.
    pub fn new() -> Self {
        Self::with_decoder(Decoder::new())
    }

    /// Builder for a stream of concatenated top-level values.
    pub fn sequence() -> Self {
        Self::with_decoder(Decoder::sequence())
    }

    /// Single-value builder with a custom nesting depth limit.
    pub fn with_max_depth(max_depth: u32) -> Self {
        Self::with_decoder(Decoder::with_max_depth(max_depth))
    }

    fn with_decoder(dec: Decoder) -> Self {
        TreeBuilder { dec, b: Builder { input: Vec::new(), roots: Vec::new(), open: Vec::new() } }
    }

    /// Feed one chunk. Chunk boundaries never change the resulting tree.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<(), DecodeError> {
        self.b.input.extend_from_slice(bytes);
        self.dec.feed(bytes, &mut self.b)
    }

    /// Finish single-value decoding and return the root node.
    pub fn finish(mut self) -> Result<Node, DecodeError> {
        self.dec.finish(&mut self.b)?;
        match self.b.roots.len() {
            1 => Ok(self.b.roots.pop().expect("one root")),
            // Unreachable: the decoder only reports success with exactly one
            // completed top-level value.
            _ => Err(DecodeError { pos: self.dec.position(), kind: crate::ErrorKind::UnexpectedEnd }),
        }
    }

    /// Finish sequence decoding and return all top-level values.
    pub fn finish_sequence(mut self) -> Result<Vec<Node>, DecodeError> {
        self.dec.finish(&mut self.b)?;
        Ok(self.b.roots)
    }
}

/// Decode exactly one RLP value from a complete buffer.
pub fn decode(bytes: &[u8]) -> Result<Node, DecodeError> {
    let mut b = TreeBuilder::new();
    b.feed(bytes)?;
    b.finish()
}

/// Decode a stream of concatenated RLP values from a complete buffer.
pub fn decode_sequence(bytes: &[u8]) -> Result<Vec<Node>, DecodeError> {
    let mut b = TreeBuilder::sequence();
    b.feed(bytes)?;
    b.finish_sequence()
}
