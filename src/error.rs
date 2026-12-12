use std::fmt;

/// The first error found in a byte stream.
///
/// `offset` is the absolute file offset of the first invalid byte.  For a
/// truncated field it is the offset one past the last available byte.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Issue {
    pub offset: u64,
    pub field_offset: u64,
    pub field: &'static str,
    pub code: &'static str,
    pub message: String,
}

impl Issue {
    pub(crate) fn at(
        offset: u64,
        field_offset: u64,
        field: &'static str,
        code: &'static str,
        message: impl Into<String>,
    ) -> Self {
        Self {
            offset,
            field_offset,
            field,
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for Issue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} at byte {} ({}): {}",
            self.code, self.offset, self.field, self.message
        )
    }
}

/// Errors returned by the public parser API.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ParseError {
    /// The byte stream does not contain a complete header yet.
    Incomplete(Issue),
    /// The stream violates the classic NetCDF format.
    Invalid(Issue),
    /// A hard parser resource limit was reached.
    Limit(Issue),
}

impl ParseError {
    pub fn issue(&self) -> &Issue {
        match self {
            Self::Incomplete(issue) | Self::Invalid(issue) | Self::Limit(issue) => issue,
        }
    }

    pub fn into_issue(self) -> Issue {
        match self {
            Self::Incomplete(issue) | Self::Invalid(issue) | Self::Limit(issue) => issue,
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.issue().fmt(f)
    }
}

impl std::error::Error for ParseError {}

pub type Result<T> = std::result::Result<T, ParseError>;
