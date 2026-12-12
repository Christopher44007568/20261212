//! The streaming RLP decoder state machine.
//!
//! The decoder consumes arbitrarily chunked input and emits a sequence of
//! [`Event`]s that depends only on the byte stream, never on chunk
//! boundaries. Its bookkeeping state is bounded: one 32-byte frame per open
//! list plus a 9-byte header scratch buffer, far below 128 KiB at the
//! default depth limit.

use crate::{DecodeError, ErrorKind, Event};

/// Default maximum nesting depth. Each open list costs one 32-byte frame,
/// so 1024 levels keep decoder state near 32 KiB.
pub const DEFAULT_MAX_DEPTH: u32 = 1024;

/// 1 prefix byte + up to 8 big-endian length bytes.
const MAX_HEADER: usize = 9;

/// Receives decoding events. Implemented for `Vec<Event>` and for any
/// `FnMut(Event)`, and monomorphized so a hot-path sink is zero-cost.
pub trait Sink {
    fn event(&mut self, ev: Event);
}

impl Sink for Vec<Event> {
    #[inline]
    fn event(&mut self, ev: Event) {
        self.push(ev);
    }
}

impl<F: FnMut(Event)> Sink for F {
    #[inline]
    fn event(&mut self, ev: Event) {
        self(ev)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Exactly one top-level value; anything after it is trailing garbage.
    Single,
    /// A stream of concatenated top-level values (batch decoding).
    Sequence,
}

/// One open list: the absolute offset at which its payload ends, plus the
/// identity reported by its `ListBegin`/`ListEnd` events.
#[derive(Clone, Copy, Debug)]
struct Frame {
    end: u64,
    id: u64,
    start: u64,
    depth: u32,
}

/// A string item whose header is complete but whose payload is still
/// arriving. Only the bookkeeping below is kept, never the payload bytes.
#[derive(Clone, Copy, Debug)]
struct PendingString {
    id: u64,
    start: u64,
    payload_start: u64,
    depth: u32,
    remaining: u64,
}

/// A long-form header split across chunk boundaries (at most 9 bytes).
#[derive(Clone, Copy, Debug)]
struct PendingHeader {
    start: u64,
    len_len: u8,
    got: u8,
    is_list: bool,
}

/// Streaming RLP decoder. See the crate docs for the decoding rules.
pub struct Decoder {
    /// Absolute offset of the next unprocessed byte.
    pos: u64,
    /// Open lists, innermost last.
    stack: Vec<Frame>,
    pending_string: Option<PendingString>,
    pending_header: Option<PendingHeader>,
    header_buf: [u8; MAX_HEADER],
    next_id: u64,
    max_depth: u32,
    mode: Mode,
    /// A top-level value has completed (used by single-value mode).
    top_done: bool,
    /// Sticky first error: once set, all further calls return it.
    error: Option<DecodeError>,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// Decoder for exactly one top-level value. Bytes after it are a
    /// [`ErrorKind::TrailingBytes`] error.
    pub fn new() -> Self {
        Self::with_mode(Mode::Single, DEFAULT_MAX_DEPTH)
    }

    /// Decoder for a stream of concatenated top-level values.
    pub fn sequence() -> Self {
        Self::with_mode(Mode::Sequence, DEFAULT_MAX_DEPTH)
    }

    /// Single-value decoder with a custom nesting depth limit.
    pub fn with_max_depth(max_depth: u32) -> Self {
        Self::with_mode(Mode::Single, max_depth)
    }

    fn with_mode(mode: Mode, max_depth: u32) -> Self {
        Decoder {
            pos: 0,
            stack: Vec::new(),
            pending_string: None,
            pending_header: None,
            header_buf: [0; MAX_HEADER],
            next_id: 0,
            max_depth,
            mode,
            top_done: false,
            error: None,
        }
    }

    /// Absolute offset of the next unprocessed byte.
    pub fn position(&self) -> u64 {
        self.pos
    }

    /// Current open-list nesting depth.
    pub fn depth(&self) -> u32 {
        self.stack.len() as u32
    }

    /// Live bookkeeping state in bytes (struct + open-list stack). Does not
    /// count emitted events or trees, which are the caller's output.
    pub fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>() + self.stack.capacity() * core::mem::size_of::<Frame>()
    }

    /// Feed one chunk of input. Events are delivered to `sink`. On the first
    /// error the decoder stops; the error is sticky and returned by all
    /// subsequent calls.
    pub fn feed<S: Sink>(&mut self, bytes: &[u8], sink: &mut S) -> Result<(), DecodeError> {
        if let Some(e) = self.error {
            return Err(e);
        }
        match self.run(bytes, sink) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.error = Some(e);
                Err(e)
            }
        }
    }

    /// Signal end of input. Flushes list completions and verifies that no
    /// item is left incomplete and (single-value mode) that a value was seen.
    pub fn finish<S: Sink>(&mut self, sink: &mut S) -> Result<(), DecodeError> {
        if let Some(e) = self.error {
            return Err(e);
        }
        self.pop_completed(sink);
        let incomplete =
            self.pending_string.is_some() || self.pending_header.is_some() || !self.stack.is_empty();
        if incomplete || (self.mode == Mode::Single && !self.top_done) {
            let e = DecodeError { pos: self.pos, kind: ErrorKind::UnexpectedEnd };
            self.error = Some(e);
            return Err(e);
        }
        Ok(())
    }

    fn run<S: Sink>(&mut self, bytes: &[u8], sink: &mut S) -> Result<(), DecodeError> {
        let n = bytes.len();
        let mut i = 0usize;
        while i < n {
            // Drain a pending string payload in bulk: O(chunk), no per-byte work.
            if let Some(mut ps) = self.pending_string {
                let take = ps.remaining.min((n - i) as u64);
                i += take as usize;
                self.pos += take;
                ps.remaining -= take;
                if ps.remaining > 0 {
                    self.pending_string = Some(ps);
                    break;
                }
                self.pending_string = None;
                sink.event(Event::String {
                    id: ps.id,
                    start: ps.start,
                    end: self.pos,
                    payload_start: ps.payload_start,
                    depth: ps.depth,
                });
                if self.stack.is_empty() {
                    self.top_done = true;
                }
                continue;
            }
            // Assemble a split long-form header (at most 9 bytes).
            if let Some(mut ph) = self.pending_header {
                let need = 1 + ph.len_len;
                while ph.got < need && i < n {
                    self.header_buf[ph.got as usize] = bytes[i];
                    i += 1;
                    self.pos += 1;
                    ph.got += 1;
                }
                if ph.got < need {
                    self.pending_header = Some(ph);
                    break;
                }
                self.pending_header = None;
                let len = read_len(&self.header_buf[1..1 + ph.len_len as usize]);
                self.begin_item(ph.start, len, ph.is_list, sink)?;
                continue;
            }
            // Close lists whose payload ends exactly here (cascades).
            self.pop_completed(sink);
            // In single-value mode, anything after the top-level value is
            // trailing garbage.
            if self.mode == Mode::Single && self.top_done {
                return Err(self.fail(ErrorKind::TrailingBytes));
            }
            // Parse the next item header.
            let p = self.pos;
            let b = bytes[i];
            let limit = self.stack.last().map_or(u64::MAX, |f| f.end);
            if b < 0x80 {
                // Single byte < 0x80 is its own encoding. p < limit, so the
                // one-byte item can never cross the enclosing list's end.
                let id = self.alloc_id();
                i += 1;
                self.pos += 1;
                sink.event(Event::String { id, start: p, end: p + 1, payload_start: p, depth: self.depth() });
                if self.stack.is_empty() {
                    self.top_done = true;
                }
            } else if b <= 0xb7 {
                // Short string: 1-byte header, 0..=55 payload bytes.
                i += 1;
                self.pos += 1;
                self.begin_string(p, (b - 0x80) as u64, limit, sink)?;
            } else if b <= 0xbf {
                // Long string: 1..=8 big-endian length bytes, then payload.
                let len_len = b - 0xb7;
                i = self.long_header(bytes, i, p, len_len, false, limit, sink)?;
            } else if b <= 0xf7 {
                // Short list.
                i += 1;
                self.pos += 1;
                self.begin_list(p, (b - 0xc0) as u64, limit, sink)?;
            } else {
                // Long list.
                let len_len = b - 0xf7;
                i = self.long_header(bytes, i, p, len_len, true, limit, sink)?;
            }
        }
        Ok(())
    }

    /// Handle a long-form prefix byte at `p` (`bytes[i]`): parse the length
    /// inline when the chunk has it, otherwise buffer what is available and
    /// wait for more. Never reads past the enclosing list's end.
    #[allow(clippy::too_many_arguments)]
    fn long_header<S: Sink>(
        &mut self,
        bytes: &[u8],
        mut i: usize,
        p: u64,
        len_len: u8,
        is_list: bool,
        limit: u64,
        sink: &mut S,
    ) -> Result<usize, DecodeError> {
        let need = 1 + len_len as u64;
        // The header itself must fit inside the enclosing list; a truncated
        // length must not consume bytes that belong to the next object.
        if p.checked_add(need).is_none_or(|e| e > limit) {
            return Err(self.fail_at(p, ErrorKind::Truncated));
        }
        let n = bytes.len();
        if n - i >= need as usize {
            let len = read_len(&bytes[i + 1..i + 1 + len_len as usize]);
            i += need as usize;
            self.pos += need;
            self.begin_item(p, len, is_list, sink)?;
        } else {
            self.header_buf[0] = bytes[i];
            let mut got = 1u8;
            i += 1;
            self.pos += 1;
            while got < 1 + len_len && i < n {
                self.header_buf[got as usize] = bytes[i];
                i += 1;
                self.pos += 1;
                got += 1;
            }
            self.pending_header = Some(PendingHeader { start: p, len_len, got, is_list });
        }
        Ok(i)
    }

    /// Length known: run the checks and open the item.
    fn begin_item<S: Sink>(
        &mut self,
        start: u64,
        len: u64,
        is_list: bool,
        sink: &mut S,
    ) -> Result<(), DecodeError> {
        let limit = self.stack.last().map_or(u64::MAX, |f| f.end);
        if is_list {
            self.begin_list(start, len, limit, sink)
        } else {
            self.begin_string(start, len, limit, sink)
        }
    }

    /// Open a string item whose header is consumed (`self.pos` is the
    /// payload start). Emits immediately for empty payloads, otherwise arms
    /// the bulk-drain state.
    fn begin_string<S: Sink>(
        &mut self,
        start: u64,
        len: u64,
        limit: u64,
        sink: &mut S,
    ) -> Result<(), DecodeError> {
        let end = match self.pos.checked_add(len) {
            Some(e) => e,
            None => return Err(self.fail_at(start, ErrorKind::LengthOverflow)),
        };
        if end > limit {
            return Err(self.fail_at(start, ErrorKind::Truncated));
        }
        let id = self.alloc_id();
        let depth = self.depth();
        if len == 0 {
            sink.event(Event::String { id, start, end, payload_start: self.pos, depth });
            if self.stack.is_empty() {
                self.top_done = true;
            }
        } else {
            self.pending_string =
                Some(PendingString { id, start, payload_start: self.pos, depth, remaining: len });
        }
        Ok(())
    }

    /// Open a list item whose header is consumed (`self.pos` is the payload
    /// start). Emits `ListBegin` and pushes a frame; an empty list is closed
    /// by the next `pop_completed` pass.
    fn begin_list<S: Sink>(
        &mut self,
        start: u64,
        len: u64,
        limit: u64,
        sink: &mut S,
    ) -> Result<(), DecodeError> {
        let end = match self.pos.checked_add(len) {
            Some(e) => e,
            None => return Err(self.fail_at(start, ErrorKind::LengthOverflow)),
        };
        if end > limit {
            return Err(self.fail_at(start, ErrorKind::Truncated));
        }
        let depth = self.depth();
        if depth >= self.max_depth {
            return Err(self.fail_at(start, ErrorKind::NestingTooDeep));
        }
        let id = self.alloc_id();
        sink.event(Event::ListBegin { id, start, depth });
        self.stack.push(Frame { end, id, start, depth });
        Ok(())
    }

    /// Emit `ListEnd` for every list whose payload ends at the current
    /// position. Completion of a child can complete its parent, so this
    /// cascades.
    fn pop_completed<S: Sink>(&mut self, sink: &mut S) {
        while let Some(top) = self.stack.last() {
            if top.end != self.pos {
                break;
            }
            let f = self.stack.pop().expect("stack is non-empty");
            sink.event(Event::ListEnd { id: f.id, start: f.start, end: self.pos, depth: f.depth });
            if self.stack.is_empty() {
                self.top_done = true;
            }
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn fail(&self, kind: ErrorKind) -> DecodeError {
        DecodeError { pos: self.pos, kind }
    }

    fn fail_at(&self, pos: u64, kind: ErrorKind) -> DecodeError {
        DecodeError { pos, kind }
    }
}

/// Big-endian length of 1..=8 bytes.
fn read_len(bytes: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in bytes {
        v = (v << 8) | b as u64;
    }
    v
}
