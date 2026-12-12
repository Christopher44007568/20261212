//! Streaming pcapng block scanner.
//!
//! The scanner walks a pcapng stream block-by-block, maintaining
//! section/interface state across block boundaries. Key invariants:
//! a block is only confirmed after its trailing length matches the
//! leading length; nothing it contained mutates state before that.
//! A bad block (bad length, bad trailer, truncation) is recorded once
//! via `first_bad_offset` and never blocks later valid blocks: the
//! scanner resynchronizes on the next plausible block header.
//! A new SHB starts a new section generation and clears the interface
//! table, so packets from an old section can never rebind to
//! interfaces of a deleted (reset) generation.
//! Empty packets (cap_len == 0) are valid and never disturb state.

use std::io::{self, Read};

use crate::reader::StreamReader;
use crate::types::*;

/// Maximum plausible block body we accept while scanning forward.
/// Guards against garbage lengths without rejecting legitimate blocks.
const MAX_BLOCK_LEN: u32 = 1 << 26;

/// pcapng option codes we interpret.
const OPT_IF_TSRESOL: u16 = 9;
const OPT_EPB_FLAGS: u16 = 2;

/// State changes a block wants to make, applied only after the block's
/// trailer has been confirmed.
#[derive(Debug, Default)]
struct Pending {
    /// SHB confirmed: start a new section with this byte order.
    new_section: Option<bool>,
    /// IDB confirmed: append this interface to the current section.
    new_iface: Option<IfaceState>,
    /// ISB confirmed: mark this interface index closed.
    close_iface: Option<u32>,
}

/// Per-interface state kept for the current section only.
#[derive(Debug, Clone)]
struct IfaceState {
    linktype: u16,
    snaplen: u32,
    /// Timestamp resolution: value v means 10^-v s (MSB clear) or
    /// 2^-(v & 0x7f) s (MSB set). Default 6 (microseconds).
    tsresol: u8,
    /// Set when an ISB for this interface was seen: the interface is
    /// closed for further packets but its identity stays readable.
    closed: bool,
}

impl IfaceState {
    /// Scale a raw timestamp to nanoseconds (saturating).
    fn ts_to_ns(&self, raw: u64) -> u64 {
        let v = self.tsresol;
        if v & 0x80 != 0 {
            let k = (v & 0x7f) as u32;
            let scaled = (raw as u128) * 1_000_000_000u128;
            (scaled >> k).min(u64::MAX as u128) as u64
        } else {
            let k = v as u32;
            let scaled = (raw as u128) * 1_000_000_000u128;
            let div = 10u128.checked_pow(k).unwrap_or(u128::MAX);
            (scaled / div).min(u64::MAX as u128) as u64
        }
    }
}

/// Running summary of a scan.
#[derive(Debug, Clone, Default)]
pub struct ScanSummary {
    pub blocks_total: u64,
    pub packets_total: u64,
    pub empty_packets: u64,
    pub sections: u64,
    pub interfaces: u64,
    pub bad_blocks: u64,
    /// Absolute offset of the first bad block, if any. Once set it is
    /// never overwritten by later errors.
    pub first_bad_offset: Option<u64>,
    /// Bytes skipped while resynchronizing after bad blocks.
    pub resync_bytes: u64,
}

/// The pcapng stream scanner.
pub struct Scanner<R: Read> {
    r: StreamReader<R>,
    section_gen: u64,
    ifaces: Vec<IfaceState>,
    summary: ScanSummary,
    /// Byte order of the current section (pcapng allows per-section).
    little_endian: bool,
    /// True once at least one SHB was confirmed.
    in_section: bool,
}

impl<R: Read> Scanner<R> {
    pub fn new(inner: R) -> Self {
        Scanner {
            r: StreamReader::new(inner),
            section_gen: 0,
            ifaces: Vec::new(),
            summary: ScanSummary::default(),
            little_endian: true,
            in_section: false,
        }
    }

    pub fn summary(&self) -> &ScanSummary {
        &self.summary
    }

    /// Scan the whole stream, invoking `on_block` for every block
    /// (valid or bad). Returns the final summary.
    pub fn scan_all<F: FnMut(&BlockEvent)>(
        mut self,
        mut on_block: F,
    ) -> io::Result<ScanSummary> {
        while let Some(ev) = self.next_block()? {
            on_block(&ev);
        }
        Ok(self.summary)
    }

    /// Parse the next block. Returns `None` at clean end-of-stream.
    /// Bad blocks are reported as events with `error` set; scanning
    /// continues with the next valid block afterwards.
    pub fn next_block(&mut self) -> io::Result<Option<BlockEvent>> {
        loop {
            let offset = self.r.position();
            let mut hdr = [0u8; 8];
            match self.r.read_exact(&mut hdr)? {
                false => {
                    if self.r.position() == offset {
                        return Ok(None); // clean EOF on block boundary
                    }
                    // Truncated tail: fewer than 8 header bytes left.
                    return Ok(Some(self.bad_block(
                        offset,
                        0,
                        "truncated tail: partial block header".into(),
                    )));
                }
                true => {}
            }
            let block_type = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
            let total_len_raw =
                u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);

            // SHB magic is endianness-independent; byte order comes from
            // the BOM inside the body.
            let (block_type, total_len) = if block_type == BT_SHB {
                (block_type, total_len_raw)
            } else if self.little_endian {
                (block_type, total_len_raw)
            } else {
                (block_type.swap_bytes(), total_len_raw.swap_bytes())
            };

            if let Some(ev) = self.parse_block(offset, block_type, total_len)? {
                return Ok(Some(ev));
            }
            // parse_block returned None: header was implausible and we
            // resynchronized internally; loop to parse the block we
            // landed on.
        }
    }

    /// Parse one block whose 8-byte header was already consumed.
    /// Returns `Ok(None)` when the header was implausible and the stream
    /// was resynchronized (caller retries at the new position).
    ///
    /// Two-phase commit: the body is parsed into a `Pending` plus an
    /// event, the length trailer is verified, and only then does the
    /// pending state get applied. A bad block therefore never rewrites
    /// already-confirmed section/interface state.
    fn parse_block(
        &mut self,
        offset: u64,
        block_type: u32,
        total_len: u32,
    ) -> io::Result<Option<BlockEvent>> {
        // Structural validation before touching any state.
        if total_len < 12 || total_len % 4 != 0 || total_len > MAX_BLOCK_LEN {
            self.resync_after_bad_header(offset)?;
            // Emit the bad block once; scanning resumes at the next
            // plausible header the resync landed on.
            // resync_after_bad_header already recorded the bad block and
            // its sticky offset, so build the event without recounting.
            return Ok(Some(BlockEvent {
                offset,
                block_type: 0,
                total_len,
                packet: None,
                error: Some(format!("implausible block header (len {})", total_len)),
            }));
        }

        let mut pending = Pending::default();
        let mut ev = BlockEvent {
            offset,
            block_type,
            total_len,
            packet: None,
            error: None,
        };

        // Phase 1: parse the body. Returns false on truncation.
        if !self.parse_body(block_type, total_len, &mut pending, &mut ev)? {
            return Ok(Some(self.bad_block(offset, total_len, "truncated block".into())));
        }

        // Phase 2: verify the length trailer.
        let mut trailer = [0u8; 4];
        if !self.r.read_exact(&mut trailer)? {
            return Ok(Some(self.bad_block(
                offset,
                total_len,
                "truncated block trailer".into(),
            )));
        }
        let trailer_len = u32::from_le_bytes(trailer);
        if trailer_len != total_len && trailer_len.swap_bytes() != total_len {
            return Ok(Some(self.bad_block(
                offset,
                total_len,
                format!(
                    "length trailer mismatch: header {} vs trailer {}",
                    total_len, trailer_len
                ),
            )));
        }

        // Phase 3: trailer confirmed — commit. From here the block is
        // real; semantic problems are reported on the event but never
        // roll back structural progress.
        self.summary.blocks_total += 1;
        // Packet identity is only bound after the trailer confirmed the
        // block: a truncated or mis-framed block never produces a
        // packet, and a packet never rebinds to a deleted section.
        if ev.packet.is_some() {
            self.summary.packets_total += 1;
            if ev.packet.as_ref().map(|p| p.cap_len) == Some(0) {
                self.summary.empty_packets += 1;
            }
        }
        if ev.error.is_some() {
            self.summary.bad_blocks += 1;
            if self.summary.first_bad_offset.is_none() {
                self.summary.first_bad_offset = Some(offset);
            }
        } else {
            self.commit(pending);
        }
        Ok(Some(ev))
    }

    /// Record a bad block once and emit its event. The first bad offset
    /// is sticky: later errors never overwrite it.
    fn bad_block(&mut self, offset: u64, total_len: u32, msg: String) -> BlockEvent {
        self.summary.bad_blocks += 1;
        if self.summary.first_bad_offset.is_none() {
            self.summary.first_bad_offset = Some(offset);
        }
        BlockEvent {
            offset,
            block_type: 0,
            total_len,
            packet: None,
            error: Some(msg),
        }
    }

    /// The header at `offset` is implausible. Record the bad block once,
    /// then scan forward byte-by-byte for the next plausible block start
    /// (SHB magic or a known block type with a sane length) so that one
    /// bad block never blocks the rest of the stream.
    fn resync_after_bad_header(&mut self, offset: u64) -> io::Result<()> {
        self.summary.bad_blocks += 1;
        if self.summary.first_bad_offset.is_none() {
            self.summary.first_bad_offset = Some(offset);
        }
        // We already consumed the 8-byte header. Search from offset+1
        // for the next candidate; the bytes of the bad header itself may
        // contain a valid start.
        let rewind = self.r.position() - (offset + 1);
        self.r.rewind(rewind);
        let mut scanned: u64 = 0;
        loop {
            let win = self.r.peek(8)?;
            if win.len() < 8 {
                // EOF while resyncing: nothing more to find.
                self.summary.resync_bytes += scanned + win.len() as u64;
                let n = win.len() as u64;
                self.r.skip(n)?;
                return Ok(());
            }
            let t = u32::from_le_bytes([win[0], win[1], win[2], win[3]]);
            let l = u32::from_le_bytes([win[4], win[5], win[6], win[7]]);
            let plausible = if t == BT_SHB {
                l >= 28 && l % 4 == 0 && l <= MAX_BLOCK_LEN
            } else {
                let known = matches!(
                    t,
                    BT_IDB | BT_PB | BT_SPB | BT_NRB | BT_ISB | BT_EPB
                        | BT_CUSTOM_1 | BT_CUSTOM_2
                );
                known && l >= 12 && l % 4 == 0 && l <= MAX_BLOCK_LEN
            };
            if plausible {
                self.summary.resync_bytes += scanned;
                return Ok(());
            }
            self.r.consume(1);
            scanned += 1;
        }
    }

    /// Parse the body of a block (header already consumed). Consumes
    /// exactly `total_len - 12` body bytes, leaving the stream on the
    /// trailer. Returns false on truncation. All state changes are
    /// written to `pending`, never directly to `self`.
    fn parse_body(
        &mut self,
        block_type: u32,
        total_len: u32,
        pending: &mut Pending,
        ev: &mut BlockEvent,
    ) -> io::Result<bool> {
        let body_len = (total_len - 12) as u64;
        match block_type {
            BT_SHB => self.parse_shb(body_len, pending, ev),
            BT_IDB => self.parse_idb(body_len, pending, ev),
            BT_EPB => self.parse_epb(body_len, ev),
            BT_SPB => self.parse_spb(body_len, ev),
            BT_PB => self.parse_pb(body_len, ev),
            BT_ISB => self.parse_isb(body_len, pending, ev),
            // NRB, ISB-less stats, custom and unknown blocks: no state
            // impact, just consume the body.
            _ => {
                let skipped = self.r.skip(body_len)?;
                Ok(skipped == body_len)
            }
        }
    }

    /// Apply a confirmed block's state changes.
    fn commit(&mut self, pending: Pending) {
        if let Some(little) = pending.new_section {
            // New section: the whole interface table is deleted. Old
            // interface identities (section_gen, index) can never be
            // produced again, so stale packets cannot rebind.
            self.section_gen += 1;
            self.little_endian = little;
            self.ifaces.clear();
            self.in_section = true;
            self.summary.sections += 1;
        }
        if let Some(iface) = pending.new_iface {
            self.ifaces.push(iface);
            self.summary.interfaces += 1;
        }
        if let Some(idx) = pending.close_iface {
            if let Some(iface) = self.ifaces.get_mut(idx as usize) {
                iface.closed = true;
            }
        }
    }

    /// Read a u16 in the current section's byte order.
    fn read_u16(&mut self) -> io::Result<Option<u16>> {
        let mut b = [0u8; 2];
        if !self.r.read_exact(&mut b)? {
            return Ok(None);
        }
        Ok(Some(if self.little_endian {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        }))
    }

    /// Read a u32 in the current section's byte order.
    fn read_u32(&mut self) -> io::Result<Option<u32>> {
        let mut b = [0u8; 4];
        if !self.r.read_exact(&mut b)? {
            return Ok(None);
        }
        Ok(Some(if self.little_endian {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        }))
    }

    /// Iterate over a pcapng options area of `left` bytes. The callback
    /// receives (code, value-bytes) for each option; values longer than
    /// 256 bytes are truncated (the remainder is still skipped so the
    /// stream stays aligned). Stops at opt_endofopt or when the area is
    /// exhausted. Returns false on truncation.
    fn for_each_option<F: FnMut(u16, &[u8])>(
        &mut self,
        mut left: u64,
        mut f: F,
    ) -> io::Result<bool> {
        while left >= 4 {
            let code = match self.read_u16()? {
                Some(v) => v,
                None => return Ok(false),
            };
            let len = match self.read_u16()? {
                Some(v) => v as u64,
                None => return Ok(false),
            };
            left -= 4;
            let padded = (len + 3) & !3;
            if padded > left {
                // Option value runs past the block: structurally bad.
                // Skip whatever remains so the trailer check still runs
                // at the declared position.
                let _ = self.r.skip(left)?;
                return Ok(true);
            }
            if code == 0 {
                // opt_endofopt: consume its own (usually empty) value,
                // then the rest of the area is padding.
                let _ = self.r.skip(padded)?;
                let _ = self.r.skip(left - padded)?;
                return Ok(true);
            }
            let keep = len.min(256) as usize;
            let mut buf = [0u8; 256];
            if !self.r.read_exact(&mut buf[..keep])? {
                return Ok(false);
            }
            let _ = self.r.skip(padded - keep as u64)?;
            left -= padded;
            f(code, &buf[..keep]);
        }
        if left > 0 {
            let _ = self.r.skip(left)?;
        }
        Ok(true)
    }

    /// Parse an SHB body: BOM, version, section length, options.
    /// `body_len` counts the bytes after the 12-byte header.
    fn parse_shb(
        &mut self,
        body_len: u64,
        pending: &mut Pending,
        ev: &mut BlockEvent,
    ) -> io::Result<bool> {
        if body_len < 16 {
            ev.error = Some("SHB body too short".into());
            let _ = self.r.skip(body_len)?;
            return Ok(true);
        }
        let mut bom = [0u8; 4];
        if !self.r.read_exact(&mut bom)? {
            return Ok(false);
        }
        let little = match &bom {
            [0x4d, 0x3c, 0x2b, 0x1a] => true,
            [0x1a, 0x2b, 0x3c, 0x4d] => false,
            _ => {
                ev.error = Some("SHB bad byte-order magic".into());
                let _ = self.r.skip(body_len - 4)?;
                return Ok(true);
            }
        };
        // From here on this block's fields use the section byte order.
        let saved = self.little_endian;
        self.little_endian = little;
        let mut hdr = [0u8; 12];
        if !self.r.read_exact(&mut hdr)? {
            self.little_endian = saved;
            return Ok(false);
        }
        let major = self.u16_of(&hdr[0..2]);
        let minor = self.u16_of(&hdr[2..4]);
        if major != 1 {
            ev.error = Some(format!("unsupported pcapng version {}.{}", major, minor));
        }
        // Options: only shb_hardware/shb_os matter for identity; we
        // consume them to keep the stream aligned.
        let _ = self.for_each_option(body_len - 16, |_, _| {})?;
        self.little_endian = saved;
        // A confirmed SHB starts a new section generation and deletes
        // every interface of the previous one.
        pending.new_section = Some(little);
        Ok(true)
    }

    /// Parse an IDB body: linktype, snaplen, options (tsresol).
    fn parse_idb(
        &mut self,
        body_len: u64,
        pending: &mut Pending,
        ev: &mut BlockEvent,
    ) -> io::Result<bool> {
        if !self.in_section {
            ev.error = Some("IDB outside any section".into());
            let _ = self.r.skip(body_len)?;
            return Ok(true);
        }
        if body_len < 8 {
            ev.error = Some("IDB body too short".into());
            let _ = self.r.skip(body_len)?;
            return Ok(true);
        }
        let mut hdr = [0u8; 8];
        if !self.r.read_exact(&mut hdr)? {
            return Ok(false);
        }
        let linktype = self.u16_of(&hdr[0..2]);
        let snaplen = self.u32_of(&hdr[4..8]);
        let mut tsresol: u8 = 6;
        let _ = self.for_each_option(body_len - 8, |code, val| {
            if code == OPT_IF_TSRESOL && !val.is_empty() {
                tsresol = val[0];
            }
        })?;
        pending.new_iface = Some(IfaceState {
            linktype,
            snaplen,
            tsresol,
            closed: false,
        });
        Ok(true)
    }

    /// Parse an EPB body: interface ref, timestamp, data range, flags.
    fn parse_epb(
        &mut self,
        body_len: u64,
        ev: &mut BlockEvent,
    ) -> io::Result<bool> {
        if body_len < 20 {
            ev.error = Some("EPB body too short".into());
            let _ = self.r.skip(body_len)?;
            return Ok(true);
        }
        let mut hdr = [0u8; 20];
        if !self.r.read_exact(&mut hdr)? {
            return Ok(false);
        }
        let iface_idx = self.u32_of(&hdr[0..4]);
        let ts_hi = self.u32_of(&hdr[4..8]);
        let ts_lo = self.u32_of(&hdr[8..12]);
        let cap_len = self.u32_of(&hdr[12..16]);
        let orig_len = self.u32_of(&hdr[16..20]);
        let ts_raw = ((ts_hi as u64) << 32) | ts_lo as u64;

        let data_offset = self.r.position();
        let padded = ((cap_len as u64) + 3) & !3;
        let remaining = body_len - 20;
        if padded > remaining {
            ev.error = Some(format!(
                "EPB cap_len {} exceeds block body {}",
                cap_len, remaining
            ));
            let _ = self.r.skip(remaining)?;
            return Ok(true);
        }
        // Stream past the captured bytes without buffering them.
        let skipped = self.r.skip(padded)?;
        if skipped < padded {
            return Ok(false);
        }
        let mut flags: u32 = 0;
        let _ = self.for_each_option(remaining - padded, |code, val| {
            if code == OPT_EPB_FLAGS && val.len() >= 4 {
                flags = u32::from_le_bytes([val[0], val[1], val[2], val[3]]);
            }
        })?;

        let pkt = self.bind_packet(
            iface_idx,
            cap_len,
            orig_len,
            data_offset,
            Some(ts_raw),
            Direction::from_flags(flags),
            ev,
        );
        ev.packet = Some(pkt);
        Ok(true)
    }

    /// Parse an SPB body: original length + data. Binds to interface 0
    /// of the current section per spec.
    fn parse_spb(
        &mut self,
        body_len: u64,
        ev: &mut BlockEvent,
    ) -> io::Result<bool> {
        if body_len < 4 {
            ev.error = Some("SPB body too short".into());
            let _ = self.r.skip(body_len)?;
            return Ok(true);
        }
        let orig_len = match self.read_u32()? {
            Some(v) => v,
            None => return Ok(false),
        };
        let data_offset = self.r.position();
        // SPB has no options: everything after the length field is data
        // (padded). cap_len is derived from the block size.
        let cap_len = (body_len - 4) as u32;
        let skipped = self.r.skip(body_len - 4)?;
        if skipped < body_len - 4 {
            return Ok(false);
        }
        let pkt = self.bind_packet(
            0,
            cap_len,
            orig_len,
            data_offset,
            None,
            Direction::Unknown,
            ev,
        );
        ev.packet = Some(pkt);
        Ok(true)
    }

    /// Parse a PB (obsolete Packet Block) body.
    fn parse_pb(
        &mut self,
        body_len: u64,
        ev: &mut BlockEvent,
    ) -> io::Result<bool> {
        if body_len < 20 {
            ev.error = Some("PB body too short".into());
            let _ = self.r.skip(body_len)?;
            return Ok(true);
        }
        let mut hdr = [0u8; 20];
        if !self.r.read_exact(&mut hdr)? {
            return Ok(false);
        }
        let iface_idx = self.u16_of(&hdr[0..2]) as u32;
        let ts_hi = self.u32_of(&hdr[4..8]);
        let ts_lo = self.u32_of(&hdr[8..12]);
        let cap_len = self.u32_of(&hdr[12..16]);
        let orig_len = self.u32_of(&hdr[16..20]);
        let ts_raw = ((ts_hi as u64) << 32) | ts_lo as u64;
        let data_offset = self.r.position();
        let padded = ((cap_len as u64) + 3) & !3;
        let remaining = body_len - 20;
        if padded > remaining {
            ev.error = Some("PB cap_len exceeds block body".into());
            let _ = self.r.skip(remaining)?;
            return Ok(true);
        }
        let skipped = self.r.skip(padded)?;
        if skipped < padded {
            return Ok(false);
        }
        let _ = self.for_each_option(remaining - padded, |_, _| {})?;
        let pkt = self.bind_packet(
            iface_idx,
            cap_len,
            orig_len,
            data_offset,
            Some(ts_raw),
            Direction::Unknown,
            ev,
        );
        ev.packet = Some(pkt);
        Ok(true)
    }

    /// Parse an ISB body: marks the interface closed for new packets
    /// without erasing its identity.
    fn parse_isb(
        &mut self,
        body_len: u64,
        pending: &mut Pending,
        ev: &mut BlockEvent,
    ) -> io::Result<bool> {
        if body_len < 12 {
            ev.error = Some("ISB body too short".into());
            let _ = self.r.skip(body_len)?;
            return Ok(true);
        }
        let mut hdr = [0u8; 12];
        if !self.r.read_exact(&mut hdr)? {
            return Ok(false);
        }
        let iface_idx = self.u32_of(&hdr[0..4]);
        let _ = self.for_each_option(body_len - 12, |_, _| {})?;
        if (iface_idx as usize) < self.ifaces.len() {
            pending.close_iface = Some(iface_idx);
        } else {
            ev.error = Some(format!(
                "ISB references unknown interface {} (section gen {})",
                iface_idx, self.section_gen
            ));
        }
        Ok(true)
    }

    /// Decode a u16 from a byte slice in the current section byte order.
    fn u16_of(&self, b: &[u8]) -> u16 {
        if self.little_endian {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        }
    }

    /// Decode a u32 from a byte slice in the current section byte order.
    fn u32_of(&self, b: &[u8]) -> u32 {
        if self.little_endian {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        }
    }

    /// Bind a packet to its interface and produce its metadata.
    ///
    /// Binding is by identity, not by index alone: the interface index
    /// is resolved only against the *current* section generation, so a
    /// packet can never rebind to an interface of a deleted (reset)
    /// section. A dangling reference is reported on the event but never
    /// creates an interface implicitly. Empty packets (cap_len 0) are
    /// valid and counted separately.
    fn bind_packet(
        &mut self,
        iface_idx: u32,
        cap_len: u32,
        orig_len: u32,
        data_offset: u64,
        ts_raw: Option<u64>,
        direction: Direction,
        ev: &mut BlockEvent,
    ) -> PacketInfo {
        let iface = self.ifaces.get(iface_idx as usize);
        let (bound, linktype, snaplen, ts_ns) = match iface {
            Some(state) => {
                if state.closed {
                    // ISB closed this interface: the packet keeps its
                    // identity but is flagged, never rebound elsewhere.
                    ev.error = Some(format!(
                        "packet on closed interface {} (section gen {})",
                        iface_idx, self.section_gen
                    ));
                }
                (
                    Some(IfaceId {
                        section_gen: self.section_gen,
                        index: iface_idx,
                    }),
                    Some(state.linktype),
                    Some(state.snaplen),
                    ts_raw.map(|t| state.ts_to_ns(t)),
                )
            }
            None => {
                // Dangling reference: report it, but never invent an
                // interface and never let a later IDB retroactively
                // claim this packet.
                ev.error = Some(format!(
                    "packet references unknown interface {} (section gen {})",
                    iface_idx, self.section_gen
                ));
                (None, None, None, None)
            }
        };
        PacketInfo {
            iface: bound,
            linktype,
            snaplen,
            direction,
            data_offset,
            cap_len,
            orig_len,
            timestamp_raw: ts_raw,
            timestamp_ns: ts_ns,
        }
    }
}
