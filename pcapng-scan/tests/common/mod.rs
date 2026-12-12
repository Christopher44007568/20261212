//! Helpers to build synthetic pcapng streams for tests.
/// Pad `n` up to a 4-byte boundary.
pub fn pad4(n: usize) -> usize {
    (n + 3) & !3
}

/// Append a block (header + body + trailer) to `out`.
pub fn block(out: &mut Vec<u8>, block_type: u32, body: &[u8]) {
    let total = 12 + pad4(body.len());
    out.extend_from_slice(&block_type.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(body);
    out.resize(out.len() + (pad4(body.len()) - body.len()), 0);
    out.extend_from_slice(&(total as u32).to_le_bytes());
}

/// SHB body (little-endian section).
pub fn shb_body() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&0x1A2B3C4Du32.to_le_bytes()); // BOM
    b.extend_from_slice(&1u16.to_le_bytes()); // major
    b.extend_from_slice(&0u16.to_le_bytes()); // minor
    b.extend_from_slice(&(-1i64).to_le_bytes()); // section length
    b
}

/// SHB body with big-endian byte order.
pub fn shb_body_be() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&0x1A2B3C4Du32.to_be_bytes()); // BOM
    b.extend_from_slice(&1u16.to_be_bytes());
    b.extend_from_slice(&0u16.to_be_bytes());
    b.extend_from_slice(&(-1i64).to_be_bytes());
    b
}

/// IDB body: linktype + snaplen, no options.
pub fn idb_body(linktype: u16, snaplen: u32) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&linktype.to_le_bytes());
    b.extend_from_slice(&0u16.to_le_bytes()); // reserved
    b.extend_from_slice(&snaplen.to_le_bytes());
    b
}

/// IDB body with an if_tsresol option.
pub fn idb_body_tsresol(linktype: u16, snaplen: u32, tsresol: u8) -> Vec<u8> {
    let mut b = idb_body(linktype, snaplen);
    b.extend_from_slice(&9u16.to_le_bytes()); // if_tsresol
    b.extend_from_slice(&1u16.to_le_bytes()); // len
    b.push(tsresol);
    b.extend_from_slice(&[0, 0, 0]); // pad
    b.extend_from_slice(&0u16.to_le_bytes()); // opt_endofopt
    b.extend_from_slice(&0u16.to_le_bytes());
    b
}

/// EPB body.
pub fn epb_body(
    iface: u32,
    ts_hi: u32,
    ts_lo: u32,
    cap: &[u8],
    orig_len: u32,
    flags: Option<u32>,
) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&iface.to_le_bytes());
    b.extend_from_slice(&ts_hi.to_le_bytes());
    b.extend_from_slice(&ts_lo.to_le_bytes());
    b.extend_from_slice(&(cap.len() as u32).to_le_bytes());
    b.extend_from_slice(&orig_len.to_le_bytes());
    b.extend_from_slice(cap);
    b.resize(b.len() + (pad4(cap.len()) - cap.len()), 0);
    if let Some(f) = flags {
        b.extend_from_slice(&2u16.to_le_bytes()); // epb_flags
        b.extend_from_slice(&4u16.to_le_bytes());
        b.extend_from_slice(&f.to_le_bytes());
    }
    b.extend_from_slice(&0u16.to_le_bytes()); // opt_endofopt
    b.extend_from_slice(&0u16.to_le_bytes());
    b
}

/// SPB body.
pub fn spb_body(orig_len: u32, cap: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&orig_len.to_le_bytes());
    b.extend_from_slice(cap);
    b
}

/// ISB body closing interface `iface`.
pub fn isb_body(iface: u32) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&iface.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes()); // end timestamp
    b
}

/// A well-formed stream: SHB + IDB + given extra blocks.
pub fn base_stream(extra: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    block(&mut out, 0x0A0D0D0A, &shb_body());
    block(&mut out, 1, &idb_body(1, 65535));
    for (t, body) in extra {
        block(&mut out, *t, body);
    }
    out
}
