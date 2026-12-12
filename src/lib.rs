//! Streaming Netlink parser with strict per-connection isolation.
//!
//! Each connection owns its receive buffer, stream offsets and sequence
//! tracking, so concurrently fed sockets can never leak sequence numbers,
//! message types or nested attributes into one another. Only complete,
//! fully validated messages are published; truncated input stays buffered
//! inside its own connection until the rest arrives or the connection is
//! reset via reconnect.

mod conn;
mod family;
mod types;

pub use conn::Connection;
pub use family::{lookup, FamilySpec, NETLINK_GENERIC, NETLINK_ROUTE};
pub use types::{
    Action, Attr, AttrPath, ConnError, ConnIdentity, ErrorKind, Event, ParseError, ParsedMessage,
};

/// Netlink message alignment (NLMSG_ALIGNTO).
pub const NLMSG_ALIGNTO: usize = 4;
/// Netlink attribute alignment (NLA_ALIGNTO).
pub const NLA_ALIGNTO: usize = 4;
/// `struct nlmsghdr` size.
pub const NLMSG_HDR_LEN: usize = 16;
/// `struct nlattr` header size.
pub const NLA_HDR_LEN: usize = 4;

pub const NLA_F_NESTED: u16 = 0x8000;
pub const NLA_F_NET_BYTEORDER: u16 = 0x4000;
pub const NLA_TYPE_MASK: u16 = 0x3fff;

/// Largest accepted `nlmsg_len`; keeps per-connection buffering bounded.
pub const MAX_MSG_LEN: usize = 64 * 1024;
/// Deepest accepted nested-attribute recursion.
pub const MAX_NEST_DEPTH: usize = 32;
/// Hard cap on a connection's retained receive buffer capacity.
pub const MAX_BUF_CAP: usize = 96 * 1024;
/// Guaranteed upper bound for total per-connection state.
pub const MAX_CONN_STATE: usize = 128 * 1024;

/// 4-byte alignment used for both message and attribute framing.
pub const fn align4(n: usize) -> usize {
    (n + 3) & !3
}
