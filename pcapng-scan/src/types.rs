//! Shared types describing parsed pcapng blocks and packet metadata.

/// Well-known pcapng block types.
pub const BT_SHB: u32 = 0x0A0D_0D0A;
pub const BT_IDB: u32 = 0x0000_0001;
pub const BT_PB: u32 = 0x0000_0002;
pub const BT_SPB: u32 = 0x0000_0003;
pub const BT_NRB: u32 = 0x0000_0004;
pub const BT_ISB: u32 = 0x0000_0005;
pub const BT_EPB: u32 = 0x0000_0006;
pub const BT_CUSTOM_1: u32 = 0x0000_0BAD;
pub const BT_CUSTOM_2: u32 = 0x4000_0BAD;

/// Human-readable name for a block type.
pub fn block_type_name(t: u32) -> &'static str {
    match t {
        BT_SHB => "SHB",
        BT_IDB => "IDB",
        BT_PB => "PB",
        BT_SPB => "SPB",
        BT_NRB => "NRB",
        BT_ISB => "ISB",
        BT_EPB => "EPB",
        BT_CUSTOM_1 | BT_CUSTOM_2 => "CUSTOM",
        _ => "UNKNOWN",
    }
}

/// Identity of an interface: which section generation defined it and its
/// index within that section. An interface index alone is never stable
/// across sections, so the generation must travel with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IfaceId {
    pub section_gen: u64,
    pub index: u32,
}

/// Packet direction taken from EPB `epb_flags` (2 LSBs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Unknown,
    Inbound,
    Outbound,
}

impl Direction {
    pub fn from_flags(flags: u32) -> Self {
        match flags & 0x3 {
            1 => Direction::Inbound,
            2 => Direction::Outbound,
            _ => Direction::Unknown,
        }
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            Direction::Unknown => "unknown",
            Direction::Inbound => "inbound",
            Direction::Outbound => "outbound",
        }
    }
}

/// Packet-specific metadata for EPB/SPB/PB blocks.
#[derive(Debug, Clone)]
pub struct PacketInfo {
    /// Interface this packet is bound to. `None` when the referenced
    /// interface does not exist in the current section (dangling ref).
    pub iface: Option<IfaceId>,
    /// Linktype of the bound interface, when known.
    pub linktype: Option<u16>,
    /// Snaplen of the bound interface, when known.
    pub snaplen: Option<u32>,
    pub direction: Direction,
    /// Absolute stream offset of the first captured byte.
    pub data_offset: u64,
    /// Captured length in bytes (0 for empty packets — still valid).
    pub cap_len: u32,
    /// Original (on-wire) length.
    pub orig_len: u32,
    /// Raw timestamp value as stored in the block, if any.
    pub timestamp_raw: Option<u64>,
    /// Timestamp scaled to nanoseconds using the interface's tsresol.
    pub timestamp_ns: Option<u64>,
}

/// One scanned block.
#[derive(Debug, Clone)]
pub struct BlockEvent {
    /// Absolute stream offset where this block starts.
    pub offset: u64,
    pub block_type: u32,
    /// Total block length as declared (and trailer-verified).
    pub total_len: u32,
    pub packet: Option<PacketInfo>,
    /// Non-fatal problem detected while parsing this block.
    pub error: Option<String>,
}

impl BlockEvent {
    pub fn type_name(&self) -> &'static str {
        block_type_name(self.block_type)
    }
}
