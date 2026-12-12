//! Decoding events emitted by the streaming decoder.

/// A decoding event.
///
/// The event sequence is a pure function of the input byte stream: feeding
/// the same bytes in any chunk sizes yields exactly the same events (and the
/// same terminal error, if any) as parsing the whole buffer at once.
///
/// `id` is a monotonically increasing object identity: every decoded item
/// (string or list) gets a fresh id, so two items with identical bytes are
/// still distinct objects with distinct ids and distinct raw ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Event {
    /// A byte-string item completed.
    ///
    /// `start..end` is the raw range of the whole item (header + payload);
    /// `payload_start..end` is the payload (the actual string bytes).
    /// For an empty string, `payload_start == end`.
    String {
        id: u64,
        start: u64,
        end: u64,
        payload_start: u64,
        depth: u32,
    },
    /// A list item started. `start` is the offset of its prefix byte.
    /// The list is only *committed* by the matching [`Event::ListEnd`];
    /// a truncated list never produces one.
    ListBegin { id: u64, start: u64, depth: u32 },
    /// A list item completed. `start..end` is the raw range of the whole
    /// item (header + payload).
    ListEnd { id: u64, start: u64, end: u64, depth: u32 },
}
