pub mod json;
pub mod json_frame;
pub mod message;
pub mod model;
pub mod name;
pub mod stream;

pub use json::{hex_lower, json_string};
pub use json_frame::{error_code, frame_json, frames_json, frames_ndjson};
pub use message::parse_message;
pub use model::type_name;
pub use model::{
    ByteRange, DnsHeader, ErrorKind, FrameReport, MessageReport, ParseError, PointerHop, Question,
    ResourceRecord, Section,
};
pub use name::parse_name;
pub use stream::{parse_chunk_sequence, parse_tcp_stream, DnsStream, StreamParseResult};

/// Parse a complete DNS TCP byte stream whose frames use the standard
/// two-byte big-endian length prefix.
pub fn parse_stream(input: &[u8]) -> StreamParseResult {
    parse_tcp_stream(input)
}

/// Parse the same logical stream after splitting it into arbitrary chunks.
/// The result is coordinate-identical to parsing the concatenated bytes.
pub fn parse_split_stream(chunks: &[&[u8]]) -> StreamParseResult {
    parse_chunk_sequence(chunks)
}
