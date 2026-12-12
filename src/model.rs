#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Range {
    pub start: u64,
    pub end: u64,
}

impl Range {
    pub const fn new(start: u64, end: u64) -> Self {
        Self { start, end }
    }

    pub fn len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeywordId {
    bytes: [u8; 8],
    len: u8,
}

impl KeywordId {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut field = [b' '; 8];
        let len = bytes.len().min(8);
        field[..len].copy_from_slice(&bytes[..len]);
        Self {
            bytes: field,
            len: len as u8,
        }
    }

    pub fn from_text(text: &str) -> Self {
        Self::from_bytes(text.as_bytes())
    }

    pub fn empty() -> Self {
        Self {
            bytes: [b' '; 8],
            len: 0,
        }
    }

    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }
}

impl PartialEq<&str> for KeywordId {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<str> for KeywordId {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardKind {
    Value,
    Comment,
    History,
    Continue,
    End,
    Padding,
    Bad,
}

impl CardKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Value => "value",
            Self::Comment => "comment",
            Self::History => "history",
            Self::Continue => "continue",
            Self::End => "end",
            Self::Padding => "padding",
            Self::Bad => "bad",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueType {
    Null,
    Boolean,
    Integer,
    Float,
    Complex,
    String,
    Comment,
    Invalid,
}

impl ValueType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Boolean => "boolean",
            Self::Integer => "integer",
            Self::Float => "float",
            Self::Complex => "complex",
            Self::String => "string",
            Self::Comment => "comment",
            Self::Invalid => "invalid",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Boolean(bool),
    Integer(i128),
    Float(f64),
    Complex { real: f64, imaginary: f64 },
    String(String),
    Invalid(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardError {
    pub code: String,
    pub message: String,
    pub card_index: u64,
    pub offset: u64,
    pub column: Option<u32>,
    pub expected_length: Option<usize>,
    pub actual_length: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuplicateInfo {
    pub key: KeywordId,
    pub occurrence: u32,
    pub first_card_index: u64,
    pub first_offset: u64,
    pub previous_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuationInfo {
    pub group_id: String,
    pub target_card_index: u64,
    pub target_keyword: KeywordId,
    pub sequence: u32,
    pub attached: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CardRecord {
    pub card_index: u64,
    pub offset: u64,
    pub end: u64,
    pub card_length: usize,
    pub kind: CardKind,
    pub keyword: KeywordId,
    pub keyword_field: [u8; 8],
    pub keyword_field_range: Range,
    pub keyword_range: Range,
    pub indicator_offset: Option<u64>,
    pub value_type: ValueType,
    pub value: Value,
    pub value_field_range: Option<Range>,
    pub value_range: Option<Range>,
    pub comment: Option<String>,
    pub comment_text_range: Option<Range>,
    pub comment_field_range: Option<Range>,
    pub comment_separator_offset: Option<u64>,
    pub continuation: Option<ContinuationInfo>,
    pub duplicate: Option<DuplicateInfo>,
    pub error: Option<CardError>,
    pub flags: Vec<&'static str>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuationGroup {
    pub group_id: String,
    pub keyword: KeywordId,
    pub target_card_index: u64,
    pub target_offset: u64,
    pub continuation_card_indices: Vec<u64>,
    pub continuation_offsets: Vec<u64>,
    pub fragments: Vec<String>,
    pub merged_text: String,
    pub complete: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeywordIdentity {
    pub key: KeywordId,
    pub first_card_index: u64,
    pub first_offset: u64,
    pub occurrence_count: u32,
    pub card_indices: Vec<u64>,
    pub offsets: Vec<u64>,
    pub value_types: Vec<ValueType>,
    pub latest_card_index: u64,
    pub latest_offset: u64,
    pub duplicate: bool,
    pub type_changes: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ParseStats {
    pub bytes_seen: u64,
    pub complete_cards: u64,
    pub keyword_count: usize,
    pub duplicate_keyword_count: usize,
    pub continuation_groups: usize,
    pub continuation_cards: usize,
    pub diagnostic_count: usize,
    pub peak_retained_bytes: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeaderReport {
    pub stats: ParseStats,
    pub cards: Vec<CardRecord>,
    pub keywords: Vec<KeywordIdentity>,
    pub continuations: Vec<ContinuationGroup>,
    pub errors: Vec<CardError>,
    pub first_bad_card: Option<CardError>,
    pub end_card_index: Option<u64>,
    pub header_end_offset: Option<u64>,
    pub truncated_tail: Option<CardError>,
    pub ok: bool,
}

impl HeaderReport {
    pub fn card_by_index(&self, index: u64) -> Option<&CardRecord> {
        self.cards.iter().find(|card| card.card_index == index)
    }
}
