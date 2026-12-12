//! Throughput benchmark: `cargo run --release --bin bench`.
//!
//! Length verification and object-identity tracking are always on; the
//! sink counts every event and folds positions into a checksum so nothing
//! is optimized away.

use rlp_stream::{Decoder, Event};
use std::time::Instant;

struct Count {
    events: u64,
    checksum: u64,
}

impl rlp_stream::Sink for Count {
    #[inline(always)]
    fn event(&mut self, ev: Event) {
        self.events += 1;
        let (a, b) = match ev {
            Event::String { id, start, end, payload_start, depth } => {
                (id ^ start ^ payload_start, end ^ depth as u64)
            }
            Event::ListBegin { id, start, depth } => (id ^ start, depth as u64),
            Event::ListEnd { id, start, end, depth } => (id ^ start, end ^ depth as u64),
        };
        self.checksum = self.checksum.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(a ^ b);
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
}

fn enc_string(out: &mut Vec<u8>, payload: &[u8]) {
    if payload.len() == 1 && payload[0] < 0x80 {
        out.push(payload[0]);
    } else if payload.len() <= 55 {
        out.push(0x80 + payload.len() as u8);
        out.extend_from_slice(payload);
    } else {
        let lb = (payload.len() as u64).to_be_bytes();
        let n = lb.iter().position(|&b| b != 0).unwrap();
        out.push(0xb7 + (8 - n) as u8);
        out.extend_from_slice(&lb[n..]);
        out.extend_from_slice(payload);
    }
}

fn enc_list(out: &mut Vec<u8>, payload: &[u8]) {
    if payload.len() <= 55 {
        out.push(0xc0 + payload.len() as u8);
    } else {
        let lb = (payload.len() as u64).to_be_bytes();
        let n = lb.iter().position(|&b| b != 0).unwrap();
        out.push(0xf7 + (8 - n) as u8);
        out.extend_from_slice(&lb[n..]);
    }
    out.extend_from_slice(payload);
}

/// A batch of transactions: list of lists of 9 string fields each.
fn gen_tx_batch(txs: usize) -> Vec<u8> {
    let mut rng = Rng(0xB17C4);
    let mut payload = Vec::with_capacity(txs * 260);
    let mut field = Vec::with_capacity(256);
    for _ in 0..txs {
        let mut tx = Vec::with_capacity(260);
        for f in 0..9 {
            field.clear();
            let len = match f {
                0 => 1 + (rng.next() % 6) as usize,
                1 => 1 + (rng.next() % 4) as usize,
                2 => 1 + (rng.next() % 3) as usize,
                3 => 20,
                4 => 1 + (rng.next() % 8) as usize,
                5 => (rng.next() % 200) as usize,
                6 => 1,
                _ => 32,
            };
            field.extend((0..len).map(|_| rng.next() as u8));
            enc_string(&mut tx, &field);
        }
        enc_list(&mut payload, &tx);
    }
    let mut out = Vec::with_capacity(payload.len() + 9);
    enc_list(&mut out, &payload);
    out
}

/// One list of many single-byte strings: the per-item worst case.
fn gen_tiny_items(items: usize) -> Vec<u8> {
    let payload = vec![0x01u8; items];
    let mut out = Vec::with_capacity(items + 9);
    enc_list(&mut out, &payload);
    out
}

/// A few huge strings: the bulk-drain path.
fn gen_bulk_strings(count: usize, size: usize) -> Vec<u8> {
    let mut payload = Vec::with_capacity(count * (size + 9));
    let body = vec![0xA5u8; size];
    for _ in 0..count {
        enc_string(&mut payload, &body);
    }
    let mut out = Vec::with_capacity(payload.len() + 9);
    enc_list(&mut out, &payload);
    out
}

fn bench(name: &str, input: &[u8], chunk: usize) -> f64 {
    let mut dec = Decoder::new();
    let mut sink = Count { events: 0, checksum: 0 };
    let t = Instant::now();
    if chunk == 0 {
        dec.feed(input, &mut sink).unwrap();
    } else {
        for c in input.chunks(chunk) {
            dec.feed(c, &mut sink).unwrap();
        }
    }
    dec.finish(&mut sink).unwrap();
    let secs = t.elapsed().as_secs_f64();
    let mbps = input.len() as f64 / secs / 1e6;
    println!(
        "{name:<28} {:>8.1} MB  {:>9.1} MB/s  {:>10} events  (checksum {:016x})",
        input.len() as f64 / 1e6,
        mbps,
        sink.events,
        sink.checksum
    );
    mbps
}

fn main() {
    let batch = gen_tx_batch(600_000);
    let tiny = gen_tiny_items(100_000_000);
    let bulk = gen_bulk_strings(64, 1 << 20);

    let results = [
        bench("tx batch (whole)", &batch, 0),
        bench("tx batch (64 KiB chunks)", &batch, 64 * 1024),
        bench("tiny 1-byte items (whole)", &tiny, 0),
        bench("tiny 1-byte items (64 KiB)", &tiny, 64 * 1024),
        bench("bulk 1 MiB strings (whole)", &bulk, 0),
        bench("bulk 1 MiB strings (64 KiB)", &bulk, 64 * 1024),
    ];

    let min = results.iter().cloned().fold(f64::INFINITY, f64::min);
    println!("worst case: {min:.1} MB/s (target >= 300 MB/s)");
    if min < 300.0 {
        std::process::exit(1);
    }
}
