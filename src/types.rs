use std::fmt;
use std::ops::Range;

/// Identity of one socket connection. Every emitted event carries it, so
/// data from different sockets can never be attributed to the wrong peer.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ConnIdentity {
    pub id: u64,
    pub family: u16,
    pub version: u16,
}

impl fmt::Display for ConnIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "conn#{}(family={},v={})", self.id, self.family, self.version)
    }
}

/// Message type resolved against the connection's family table.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Action {
    Known { ty: u16, name: &'static str },
    Unknown { ty: u16 },
}

impl Action {
    pub fn ty(&self) -> u16 {
        match *self {
            Action::Known { ty, .. } | Action::Unknown { ty } => ty,
        }
    }
}

impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Action::Known { ty, name } => write!(f, "{}({})", name, ty),
            Action::Unknown { ty } => write!(f, "unknown({})", ty),
        }
    }
}

use crate::MAX_NEST_DEPTH;

/// Nesting path of an attribute, e.g. `7.3.1` (top-level type 7, then
/// nested type 3, then nested type 1). Inline storage: no heap allocation.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct AttrPath {
    segs: [u16; MAX_NEST_DEPTH],
    len: u8,
}

impl AttrPath {
    pub fn new() -> Self {
        AttrPath {
            segs: [0; MAX_NEST_DEPTH],
            len: 0,
        }
    }

    pub fn push(&mut self, seg: u16) {
        self.segs[self.len as usize] = seg;
        self.len += 1;
    }

    pub fn pop(&mut self) {
        self.len -= 1;
    }

    pub fn segments(&self) -> &[u16] {
        &self.segs[..self.len as usize]
    }
}

impl Default for AttrPath {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for AttrPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, seg) in self.segments().iter().enumerate() {
            if i > 0 {
                f.write_str(".")?;
            }
            write!(f, "{}", seg)?;
        }
        Ok(())
    }
}

/// One parsed attribute. Nested attributes appear as a container entry
/// followed by their children with extended paths.
#[derive(Clone, PartialEq, Debug)]
pub struct Attr {
    pub path: AttrPath,
    pub ty: u16,
    pub nested: bool,
    /// Aligned on-wire range, connection-relative, clamped to the message.
    pub raw_range: Range<usize>,
    /// Value bytes only: attribute header and alignment padding excluded.
    pub value_range: Range<usize>,
    pub value: Vec<u8>,
}

/// A complete, fully validated Netlink message.
#[derive(Clone, PartialEq, Debug)]
pub struct ParsedMessage {
    pub conn: ConnIdentity,
    pub seq: u32,
    pub msg_type: u16,
    pub action: Action,
    pub flags: u16,
    pub port_id: u32,
    /// Aligned on-wire range of the whole message, connection-relative.
    pub raw_range: Range<usize>,
    pub attrs: Vec<Attr>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ErrorKind {
    MsgLenTooSmall { len: u32 },
    MsgLenTooLarge { len: u32 },
    AttrHeaderTruncated { remaining: usize },
    AttrLenTooSmall { len: u16 },
    AttrOverrun { len: u16, remaining: usize },
    NestingTooDeep { depth: usize },
}

/// A parse failure. `offset` is the exact connection-relative byte offset
/// of the offending header field.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ParseError {
    pub conn: ConnIdentity,
    pub offset: usize,
    pub kind: ErrorKind,
}

/// Output of feeding bytes into a connection.
#[derive(Clone, PartialEq, Debug)]
pub enum Event {
    Message(ParsedMessage),
    Error(ParseError),
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ConnError {
    UnsupportedVersion {
        family: u16,
        version: u16,
        supported: &'static [u16],
    },
}

impl fmt::Display for ConnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConnError::UnsupportedVersion {
                family,
                version,
                supported,
            } => write!(
                f,
                "family {} does not support version {} (supported: {:?})",
                family, version, supported
            ),
        }
    }
}

impl std::error::Error for ConnError {}
