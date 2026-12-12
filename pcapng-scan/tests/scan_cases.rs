//! Integration tests for the streaming pcapng scanner.

mod common;

use common::*;
use pcapng_scan::{Direction, Scanner};

fn scan(data: &[u8]) -> (pcapng_scan::ScanSummary, Vec<pcapng_scan::BlockEvent>) {
    let mut events = Vec::new();
    let summary = Scanner::new(data)
        .scan_all(|ev| events.push(ev.clone()))
        .expect("scan");
    (summary, events)
}

#[test]
fn well_formed_stream_with_empty_packet() {
    // An empty packet (cap_len 0) is valid and must not disturb state.
    let epb = epb_body(0, 0, 1000, &[], 0, None);
    let data = base_stream(&[(6, epb)]);
    let (s, evs) = scan(&data);
    assert_eq!(s.blocks_total, 3);
    assert_eq!(s.packets_total, 1);
    assert_eq!(s.empty_packets, 1);
    assert_eq!(s.bad_blocks, 0);
    let pkt = evs[2].packet.as_ref().expect("packet info");
    assert_eq!(pkt.cap_len, 0);
    assert_eq!(pkt.iface.map(|i| i.index), Some(0));
    assert_eq!(pkt.iface.map(|i| i.section_gen), Some(1));
}

#[test]
fn direction_and_timestamp_binding() {
    // if_tsresol = 9 (nanoseconds); epb_flags direction = inbound.
    let mut out = Vec::new();
    block(&mut out, 0x0A0D0D0A, &shb_body());
    block(&mut out, 1, &idb_body_tsresol(1, 65535, 9));
    block(&mut out, 6, &epb_body(0, 0, 42, &[1, 2, 3], 3, Some(1)));
    let (s, evs) = scan(&out);
    assert_eq!(s.bad_blocks, 0);
    let pkt = evs[2].packet.as_ref().unwrap();
    assert_eq!(pkt.direction, Direction::Inbound);
    assert_eq!(pkt.timestamp_raw, Some(42));
    assert_eq!(pkt.timestamp_ns, Some(42));
    assert_eq!(pkt.linktype, Some(1));
}

#[test]
fn interface_deletion_resets_binding() {
    // Two sections. A packet in section 2 referencing interface 0 must
    // bind to the *new* interface 0 (gen 2), never to the deleted one.
    let mut out = Vec::new();
    block(&mut out, 0x0A0D0D0A, &shb_body());
    block(&mut out, 1, &idb_body(1, 65535));
    block(&mut out, 6, &epb_body(0, 0, 7, &[9], 1, None));
    // New SHB: old interface table is deleted.
    block(&mut out, 0x0A0D0D0A, &shb_body());
    block(&mut out, 1, &idb_body(147, 65535));
    block(&mut out, 6, &epb_body(0, 0, 8, &[9], 1, None));
    let (s, evs) = scan(&out);
    assert_eq!(s.sections, 2);
    assert_eq!(s.interfaces, 2);
    assert_eq!(s.packets_total, 2);
    assert_eq!(s.bad_blocks, 0);
    let p1 = evs[2].packet.as_ref().unwrap();
    let p2 = evs[5].packet.as_ref().unwrap();
    assert_eq!(p1.iface.map(|i| (i.section_gen, i.index)), Some((1, 0)));
    assert_eq!(p1.linktype, Some(1));
    assert_eq!(p2.iface.map(|i| (i.section_gen, i.index)), Some((2, 0)));
    assert_eq!(p2.linktype, Some(147));
}

#[test]
fn dangling_interface_reference_is_reported_not_rebound() {
    // EPB references interface 3 which does not exist: dangling ref,
    // counted once, never creates an interface implicitly.
    let data = base_stream(&[(6, epb_body(3, 0, 1, &[0], 1, None))]);
    let (s, evs) = scan(&data);
    assert_eq!(s.packets_total, 1);
    assert_eq!(s.bad_blocks, 1);
    assert_eq!(s.first_bad_offset, Some(evs[2].offset));
    let pkt = evs[2].packet.as_ref().unwrap();
    assert!(pkt.iface.is_none());
    assert!(evs[2].error.as_ref().unwrap().contains("unknown interface"));
}

#[test]
fn isb_closes_interface_without_erasing_identity() {
    let mut out = Vec::new();
    block(&mut out, 0x0A0D0D0A, &shb_body());
    block(&mut out, 1, &idb_body(1, 65535));
    block(&mut out, 6, &epb_body(0, 0, 1, &[1], 1, None));
    block(&mut out, 5, &isb_body(0)); // ISB closes interface 0
    block(&mut out, 6, &epb_body(0, 0, 2, &[2], 1, None));
    let (s, evs) = scan(&out);
    assert_eq!(s.packets_total, 2);
    assert_eq!(s.bad_blocks, 1); // only the post-close packet is flagged
    // Identity is preserved: still bound to the same interface id.
    let pkt = evs[4].packet.as_ref().unwrap();
    assert_eq!(pkt.iface.map(|i| (i.section_gen, i.index)), Some((1, 0)));
    assert!(evs[4].error.as_ref().unwrap().contains("closed interface"));
}

#[test]
fn bad_block_does_not_block_later_valid_blocks() {
    // A corrupt block in the middle: scanner must resync and keep
    // parsing later valid blocks.
    let mut out = Vec::new();
    block(&mut out, 0x0A0D0D0A, &shb_body());
    block(&mut out, 1, &idb_body(1, 65535));
    block(&mut out, 6, &epb_body(0, 0, 1, &[1], 1, None));
    // Corrupt block: garbage type and implausible length.
    out.extend_from_slice(&0xDEADBEEFu32.to_le_bytes());
    out.extend_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
    out.extend_from_slice(&[0xAA; 8]);
    // Valid blocks afterwards must still be found.
    block(&mut out, 6, &epb_body(0, 0, 2, &[2], 1, None));
    block(&mut out, 6, &epb_body(0, 0, 3, &[3], 1, None));
    let (s, evs) = scan(&out);
    assert_eq!(s.packets_total, 3, "later packets must still be found");
    assert!(s.bad_blocks >= 1);
    assert!(s.resync_bytes > 0);
    // First bad offset is the corrupt block's offset, and it is sticky.
    let first_bad = evs.iter().find(|e| e.error.is_some()).unwrap().offset;
    assert_eq!(s.first_bad_offset, Some(first_bad));
    // Packets after the bad block still bind to the same interface.
    let last = evs.last().unwrap().packet.as_ref().unwrap();
    assert_eq!(last.iface.map(|i| (i.section_gen, i.index)), Some((1, 0)));
}

#[test]
fn first_bad_offset_is_sticky() {
    // Two bad blocks: the summary keeps the FIRST bad offset.
    let mut out = Vec::new();
    block(&mut out, 0x0A0D0D0A, &shb_body());
    block(&mut out, 1, &idb_body(1, 65535));
    let first_bad = out.len() as u64;
    out.extend_from_slice(&0xBAD0_0001u32.to_le_bytes()); // unknown type
    out.extend_from_slice(&12u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // trailer mismatch
    block(&mut out, 6, &epb_body(0, 0, 1, &[1], 1, None));
    out.extend_from_slice(&0xBAD0_0002u32.to_le_bytes());
    out.extend_from_slice(&12u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    block(&mut out, 6, &epb_body(0, 0, 2, &[2], 1, None));
    let (s, _) = scan(&out);
    assert_eq!(s.first_bad_offset, Some(first_bad));
    assert!(s.bad_blocks >= 2);
    assert_eq!(s.packets_total, 2);
}

#[test]
fn truncated_tail_block_is_reported_once() {
    // Cut the stream in the middle of the last block.
    let mut data = base_stream(&[(6, epb_body(0, 0, 1, &[1, 2, 3, 4], 4, None))]);
    let full_len = data.len();
    data.truncate(full_len - 6); // cut inside the EPB body
    let (s, evs) = scan(&data);
    assert_eq!(s.bad_blocks, 1);
    assert_eq!(s.packets_total, 0, "truncated packet must not commit");
    assert!(evs.last().unwrap().error.is_some());
    // The good blocks before the truncation are intact.
    assert_eq!(s.sections, 1);
    assert_eq!(s.interfaces, 1);
}

#[test]
fn arbitrary_chunking_does_not_change_results() {
    // Feed the same stream in every chunk size from 1 byte up to the
    // full buffer: the event stream and summary must be identical.
    let data = base_stream(&[
        (6, epb_body(0, 0, 1, &[1, 2, 3], 3, None)),
        (3, spb_body(4, &[9, 9, 9, 9])),
        (6, epb_body(0, 0, 2, &[], 0, None)), // empty packet
        (5, isb_body(0)),
        (6, epb_body(0, 0, 3, &[7], 1, None)), // on closed iface
    ]);
    let (ref_summary, ref_events) = scan(&data);
    for chunk in [1usize, 2, 3, 5, 7, 13, 64, 1024, 1 << 16] {
        let mut events = Vec::new();
        let chunked = ChunkedReader {
            inner: std::io::Cursor::new(&data),
            chunk,
        };
        let summary = Scanner::new(chunked)
            .scan_all(|ev| events.push(ev.clone()))
            .expect("chunked scan");
        assert_eq!(
            summary.blocks_total, ref_summary.blocks_total,
            "chunk {} blocks",
            chunk
        );
        assert_eq!(
            summary.packets_total, ref_summary.packets_total,
            "chunk {} packets",
            chunk
        );
        assert_eq!(
            summary.bad_blocks, ref_summary.bad_blocks,
            "chunk {} bad",
            chunk
        );
        assert_eq!(
            summary.first_bad_offset, ref_summary.first_bad_offset,
            "chunk {} first bad",
            chunk
        );
        assert_eq!(events.len(), ref_events.len(), "chunk {} events", chunk);
        for (a, b) in events.iter().zip(ref_events.iter()) {
            assert_eq!(a.offset, b.offset, "chunk {} offset", chunk);
            assert_eq!(a.block_type, b.block_type, "chunk {} type", chunk);
            assert_eq!(a.error, b.error, "chunk {} error", chunk);
            match (&a.packet, &b.packet) {
                (Some(pa), Some(pb)) => {
                    assert_eq!(pa.iface, pb.iface, "chunk {} iface", chunk);
                    assert_eq!(pa.cap_len, pb.cap_len, "chunk {} caplen", chunk);
                    assert_eq!(pa.data_offset, pb.data_offset, "chunk {} doff", chunk);
                    assert_eq!(pa.timestamp_ns, pb.timestamp_ns, "chunk {} ts", chunk);
                    assert_eq!(pa.direction, pb.direction, "chunk {} dir", chunk);
                }
                (None, None) => {}
                _ => panic!("chunk {} packet mismatch", chunk),
            }
        }
    }
}

/// A reader that never returns more than `chunk` bytes per read call,
/// simulating adversarial chunking of the underlying stream.
struct ChunkedReader<R: std::io::Read> {
    inner: R,
    chunk: usize,
}

impl<R: std::io::Read> std::io::Read for ChunkedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = buf.len().min(self.chunk);
        self.inner.read(&mut buf[..n])
    }
}

#[test]
fn resync_recovers_after_garbage_region() {
    // A garbage region (not a block at all) between valid blocks must
    // not block later valid blocks, and must be counted once.
    let mut out = Vec::new();
    block(&mut out, 0x0A0D0D0A, &shb_body());
    block(&mut out, 1, &idb_body(1, 65535));
    block(&mut out, 6, &epb_body(0, 0, 1, &[1], 1, None));
    let garbage_at = out.len() as u64;
    out.extend_from_slice(&[0x55u8; 37]); // 37 bytes of garbage
    block(&mut out, 6, &epb_body(0, 0, 2, &[2], 1, None));
    block(&mut out, 6, &epb_body(0, 0, 3, &[3], 1, None));
    let (s, evs) = scan(&out);
    assert_eq!(s.packets_total, 3, "all three packets must be found");
    assert_eq!(s.bad_blocks, 1, "garbage region counted once");
    assert_eq!(s.first_bad_offset, Some(garbage_at));
    assert!(s.resync_bytes > 0);
    // Events for the two later packets carry correct interface identity.
    let pkts: Vec<_> = evs.iter().filter_map(|e| e.packet.as_ref()).collect();
    assert_eq!(pkts.len(), 3);
    for p in pkts {
        assert_eq!(p.iface.map(|i| (i.section_gen, i.index)), Some((1, 0)));
    }
}

#[test]
fn packet_count_alone_is_not_enough() {
    // Two streams with identical packet counts but different interface
    // bindings and timestamps must produce different packet identities.
    let mk = |linktype: u16, ts: u32| {
        let mut out = Vec::new();
        block(&mut out, 0x0A0D0D0A, &shb_body());
        block(&mut out, 1, &idb_body(linktype, 65535));
        block(&mut out, 6, &epb_body(0, 0, ts, &[1, 2, 3], 3, None));
        out
    };
    let (_, a) = scan(&mk(1, 100));
    let (_, b) = scan(&mk(147, 200));
    let pa = a[2].packet.as_ref().unwrap();
    let pb = b[2].packet.as_ref().unwrap();
    assert_eq!(pa.cap_len, pb.cap_len); // same count/length...
    assert_ne!(pa.linktype, pb.linktype); // ...but different identity
    assert_ne!(pa.timestamp_raw, pb.timestamp_raw);
}

#[test]
fn multiple_sections_keep_identities_separate() {
    // Interface 0 of section 1 and interface 0 of section 2 are
    // different identities; packets bind to their own generation.
    let mut out = Vec::new();
    block(&mut out, 0x0A0D0D0A, &shb_body());
    block(&mut out, 1, &idb_body(1, 65535));
    block(&mut out, 6, &epb_body(0, 0, 1, &[1], 1, None));
    block(&mut out, 0x0A0D0D0A, &shb_body());
    block(&mut out, 1, &idb_body(147, 65535));
    block(&mut out, 6, &epb_body(0, 0, 2, &[2], 1, None));
    let (s, evs) = scan(&out);
    assert_eq!(s.sections, 2);
    assert_eq!(s.packets_total, 2);
    let p1 = evs[2].packet.as_ref().unwrap();
    let p2 = evs[5].packet.as_ref().unwrap();
    assert_eq!(p1.iface.map(|i| i.section_gen), Some(1));
    assert_eq!(p2.iface.map(|i| i.section_gen), Some(2));
    assert_eq!(p1.linktype, Some(1));
    assert_eq!(p2.linktype, Some(147));
}
