//! Performance and memory guarantees: sustained throughput >= 500 MB/s
//! and a single-stream memory footprint well below 256 KB, regardless
//! of block sizes or input chunking.

mod common;

use common::*;
use pcapng_scan::Scanner;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Allocator that tracks the high-water mark of live bytes.
struct CountingAlloc;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = System.alloc(l);
        if !p.is_null() {
            let live = LIVE.fetch_add(l.size(), Ordering::SeqCst) + l.size();
            PEAK.fetch_max(live, Ordering::SeqCst);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Ordering::SeqCst);
        System.dealloc(p, l)
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

/// Build a large in-memory stream of `n` EPB blocks (~64 B each).
fn big_stream(n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 64 + 4096);
    block(&mut out, 0x0A0D0D0A, &shb_body());
    block(&mut out, 1, &idb_body(1, 65535));
    let body = epb_body(0, 0, 1, &[0u8; 16], 16, None);
    for _ in 0..n {
        block(&mut out, 6, &body);
    }
    out
}

#[test]
fn throughput_is_at_least_500mb_per_sec() {
    // 4M packets * 64 B/block ≈ 256 MB of stream.
    let data = big_stream(4_000_000);
    let len = data.len() as f64;
    let start = std::time::Instant::now();
    let summary = Scanner::new(std::io::Cursor::new(&data))
        .scan_all(|_| {})
        .expect("scan");
    let secs = start.elapsed().as_secs_f64();
    let mbps = len / 1e6 / secs;
    eprintln!(
        "scanned {:.0} MB in {:.2}s = {:.0} MB/s ({} packets)",
        len / 1e6,
        secs,
        mbps,
        summary.packets_total
    );
    assert_eq!(summary.packets_total, 4_000_000);
    assert_eq!(summary.bad_blocks, 0);
    assert!(
        mbps >= 500.0,
        "throughput {:.0} MB/s below 500 MB/s",
        mbps
    );
}

#[test]
fn memory_stays_bounded_regardless_of_block_size() {
    // A 16 MiB single block must not make the scanner buffer it: the
    // scanner's live allocations during the scan must stay below 256 KB
    // even though the block itself is 64k times larger.
    let mut out = Vec::new();
    block(&mut out, 0x0A0D0D0A, &shb_body());
    block(&mut out, 1, &idb_body(1, 65535));
    // One EPB with a 16 MiB payload.
    let payload = vec![0xABu8; 16 * 1024 * 1024];
    let body = epb_body(0, 0, 7, &payload, payload.len() as u32, None);
    block(&mut out, 6, &body);
    block(&mut out, 6, &epb_body(0, 0, 8, &[1], 1, None));
    // Baseline: the input buffer itself is live but not the scanner's.
    let before = LIVE.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    let summary = Scanner::new(std::io::Cursor::new(&out))
        .scan_all(|_| {})
        .expect("scan");
    let scanner_peak = PEAK.load(Ordering::SeqCst) - before;
    eprintln!(
        "scanner live allocations peaked at {} bytes (limit 256 KB)",
        scanner_peak
    );
    assert_eq!(summary.packets_total, 2);
    assert_eq!(summary.bad_blocks, 0);
    assert!(
        scanner_peak < 256 * 1024,
        "scanner used {} bytes, over the 256 KB budget",
        scanner_peak
    );
}
