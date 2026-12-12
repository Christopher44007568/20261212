use crate::message::parse_message_at;
use crate::model::{ErrorKind, FrameReport, MessageReport, ParseError};

const LENGTH_PREFIX_LEN: usize = 2;

/// Incremental DNS-over-TCP stream parser.
///
/// The only retained wire bytes are the current length prefix and the current
/// DNS message payload. Completed frames are parsed independently and their
/// reports are returned to the caller; no compression state is carried between
/// messages.
#[derive(Debug, Default)]
pub struct DnsStream {
    input_seen: usize,
    frame_index: usize,
    frame_start: usize,
    message_start: usize,
    length_header: [u8; LENGTH_PREFIX_LEN],
    header_have: usize,
    declared_length: usize,
    payload: Vec<u8>,
    finished: bool,
}

impl DnsStream {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn frame_count(&self) -> usize {
        self.frame_index
    }

    pub fn buffered_bytes(&self) -> usize {
        self.header_have + self.payload.len()
    }

    /// Approximate parser-owned heap/object state for one active frame.
    /// Output reports are owned by the caller and are not retained here.
    pub fn state_estimate_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.payload.capacity()
    }

    pub fn feed(&mut self, chunk: &[u8]) -> Vec<FrameReport> {
        if self.finished || chunk.is_empty() {
            return Vec::new();
        }

        let chunk_base = self.input_seen;
        self.input_seen += chunk.len();
        let mut chunk_position = 0;
        let mut reports = Vec::new();

        while chunk_position < chunk.len() || self.frame_ready() {
            if self.header_have < LENGTH_PREFIX_LEN {
                if chunk_position >= chunk.len() {
                    break;
                }
                if self.header_have == 0 {
                    self.frame_start = chunk_base + chunk_position;
                }
                let take = (LENGTH_PREFIX_LEN - self.header_have).min(chunk.len() - chunk_position);
                self.length_header[self.header_have..self.header_have + take]
                    .copy_from_slice(&chunk[chunk_position..chunk_position + take]);
                self.header_have += take;
                chunk_position += take;

                if self.header_have == LENGTH_PREFIX_LEN {
                    self.declared_length = u16::from_be_bytes(self.length_header) as usize;
                    self.message_start = self.frame_start + LENGTH_PREFIX_LEN;
                    if self.payload.capacity() < self.declared_length {
                        self.payload.reserve(self.declared_length);
                    }
                }
                continue;
            }

            if self.payload.len() < self.declared_length {
                if chunk_position >= chunk.len() {
                    break;
                }
                let take =
                    (self.declared_length - self.payload.len()).min(chunk.len() - chunk_position);
                self.payload
                    .extend_from_slice(&chunk[chunk_position..chunk_position + take]);
                chunk_position += take;

                if self.payload.len() == self.declared_length {
                    reports.push(self.complete_frame());
                    self.reset_frame();
                }
                continue;
            }

            reports.push(self.complete_frame());
            self.reset_frame();
        }

        reports
    }

    /// Close the stream. A complete trailing frame has already been emitted by
    /// `feed`; a partial prefix or payload is returned once as an incomplete
    /// frame report rather than being published earlier.
    pub fn finish(mut self) -> Option<FrameReport> {
        if self.finished {
            return None;
        }
        self.finished = true;

        if self.header_have == 0 && self.payload.is_empty() {
            return None;
        }

        if self.header_have < LENGTH_PREFIX_LEN {
            let report = MessageReport {
                base: 0,
                header: None,
                questions: Vec::new(),
                records: Vec::new(),
                error: Some(ParseError {
                    offset: self.input_seen,
                    kind: ErrorKind::StreamHeaderTruncated {
                        available: self.header_have,
                    },
                    pointer_path: Vec::new(),
                }),
            };
            return Some(FrameReport {
                index: self.frame_index,
                frame_start: self.frame_start,
                message_start: self.frame_start + LENGTH_PREFIX_LEN,
                declared_length: None,
                available_length: self.header_have,
                complete_frame: false,
                report,
            });
        }

        let available_length = self.payload.len();
        let report = parse_message_at(&self.payload, self.message_start);
        Some(FrameReport {
            index: self.frame_index,
            frame_start: self.frame_start,
            message_start: self.message_start,
            declared_length: Some(self.declared_length),
            available_length,
            complete_frame: available_length == self.declared_length,
            report,
        })
    }

    fn frame_ready(&self) -> bool {
        self.header_have == LENGTH_PREFIX_LEN && self.payload.len() == self.declared_length
    }

    fn complete_frame(&self) -> FrameReport {
        let report = parse_message_at(&self.payload, self.message_start);
        FrameReport {
            index: self.frame_index,
            frame_start: self.frame_start,
            message_start: self.message_start,
            declared_length: Some(self.declared_length),
            available_length: self.declared_length,
            complete_frame: true,
            report,
        }
    }

    fn reset_frame(&mut self) {
        self.frame_index += 1;
        self.frame_start = 0;
        self.message_start = 0;
        self.header_have = 0;
        self.declared_length = 0;
        self.length_header = [0; LENGTH_PREFIX_LEN];
        self.payload.clear();
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamParseResult {
    pub frames: Vec<FrameReport>,
    pub input_bytes: usize,
    pub incomplete_trailing: bool,
}

pub fn parse_tcp_stream(input: &[u8]) -> StreamParseResult {
    let mut parser = DnsStream::new();
    let mut frames = parser.feed(input);
    let trailing = parser.finish();
    let incomplete_trailing = trailing.is_some();
    if let Some(trailing) = trailing {
        frames.push(trailing);
    }
    StreamParseResult {
        frames,
        input_bytes: input.len(),
        incomplete_trailing,
    }
}

pub fn parse_chunk_sequence(chunks: &[&[u8]]) -> StreamParseResult {
    let mut parser = DnsStream::new();
    let mut frames = Vec::new();
    let mut input_bytes = 0usize;
    for chunk in chunks {
        input_bytes += chunk.len();
        frames.extend(parser.feed(chunk));
    }
    let trailing = parser.finish();
    let incomplete_trailing = trailing.is_some();
    if let Some(trailing) = trailing {
        frames.push(trailing);
    }
    StreamParseResult {
        frames,
        input_bytes,
        incomplete_trailing,
    }
}
