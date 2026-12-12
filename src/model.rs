use crate::Issue;

/// A half-open byte interval in the original file.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ByteRange {
    pub start: u64,
    pub end: u64,
}

impl ByteRange {
    pub fn new(start: u64, end: u64) -> Self {
        Self { start, end }
    }

    pub fn len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FileFormat {
    pub version: u8,
    pub name: &'static str,
    /// Width of the `begin`/variable-offset field.
    pub offset_size: u8,
}

impl FileFormat {
    pub(crate) fn from_version(version: u8) -> Option<Self> {
        match version {
            1 => Some(Self {
                version,
                name: "classic",
                offset_size: 4,
            }),
            2 => Some(Self {
                version,
                name: "64-bit-offset",
                offset_size: 8,
            }),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Attribute {
    pub index: u32,
    pub name: String,
    pub type_code: u32,
    pub type_name: &'static str,
    pub length: u64,
    /// Includes the name, type, length, values, and header padding.
    pub range: ByteRange,
    /// Covers only the encoded value bytes (without padding).
    pub value_range: ByteRange,
    pub type_offset: u64,
    pub length_offset: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Dimension {
    /// Zero-based index and dimension identity used by `dimid`.
    pub index: u32,
    pub name: String,
    /// The value encoded in the classic header.  Zero identifies the record
    /// dimension.
    pub declared_length: u64,
    /// Record dimensions have this set to the actual record count when it is
    /// known; fixed dimensions use `declared_length`.
    pub effective_length: Option<u64>,
    pub unlimited: bool,
    pub zero_length: bool,
    pub name_range: ByteRange,
    pub length_offset: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Variable {
    pub index: u32,
    pub name: String,
    pub rank: u32,
    pub dimids: Vec<u32>,
    pub dimension_names: Vec<String>,
    pub attributes: Vec<Attribute>,
    pub type_code: u32,
    pub type_name: &'static str,
    pub element_size: u8,
    /// Value stored in the header.
    pub declared_vsize: u64,
    /// Independent calculation from dimensions and type.
    pub computed_vsize: u64,
    /// Unpadded bytes for one fixed variable or one record slab.
    pub value_bytes: u64,
    /// Offset stored in the header.  This is deliberately not normalized.
    pub begin: u64,
    pub begin_offset: u64,
    pub record: bool,
    pub record_offset: u64,
    pub record_slab_size: u64,
    /// Allocated bytes for a fixed variable, or one record slab for a record
    /// variable.  The end is derived from `begin` and the computed size.
    pub data_range: ByteRange,
    pub name_range: ByteRange,
    pub type_offset: u64,
    pub vsize_offset: u64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RecordLayout {
    pub dimension: Option<u32>,
    pub count: Option<u64>,
    pub streaming: bool,
    /// Bytes from the first record-variable slab to the next record.
    pub size: u64,
    /// Absolute offset of record zero, or zero when there are no record vars.
    pub start: u64,
    /// Total bytes occupied by all complete records, if known.
    pub span: Option<u64>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Header {
    pub format: FileFormat,
    pub numrecs_raw: u32,
    pub numrecs: Option<u64>,
    pub header_end: u64,
    pub dimensions: Vec<Dimension>,
    pub global_attributes: Vec<Attribute>,
    pub variables: Vec<Variable>,
    pub record: RecordLayout,
    pub first_error: Option<Issue>,
}

impl Header {
    pub fn record_dimension(&self) -> Option<&Dimension> {
        self.record
            .dimension
            .and_then(|id| self.dimensions.get(id as usize))
    }

    pub fn to_json(&self, pretty: bool) -> String {
        crate::to_json(self, pretty)
    }
}
