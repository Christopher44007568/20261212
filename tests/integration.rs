//! Conformance, error-semantics and chunk-equivalence tests.

use rlp_stream::{
    decode, decode_sequence, DecodeError, Decoder, ErrorKind, Event, TreeBuilder, Value,
};

fn err(pos: u64, kind: ErrorKind) -> DecodeError {
    DecodeError { pos, kind }
}

/// Parse `chunks` with a fresh single-value decoder; return events + result.
fn run_chunks(chunks: &[&[u8]]) -> (Vec<Event>, Result<(), DecodeError>) {
    let mut dec = Decoder::new();
    let mut evs = Vec::new();
    for c in chunks {
        if let Err(e) = dec.feed(c, &mut evs) {
            return (evs, Err(e));
        }
    }
    let r = dec.finish(&mut evs);
    (evs, r)
}

fn run_whole(bytes: &[u8]) -> (Vec<Event>, Result<(), DecodeError>) {
    run_chunks(&[bytes])
}

/// All chunkings of `bytes` into fixed `sizes`, plus the whole buffer.
fn split<'a>(bytes: &'a [u8], sizes: &[usize]) -> Vec<Vec<&'a [u8]>> {
    let mut out = vec![vec![bytes]];
    for &s in sizes {
        let mut v = Vec::new();
        let mut rest = bytes;
        while !rest.is_empty() {
            let k = s.min(rest.len());
            v.push(&rest[..k]);
            rest = &rest[k..];
        }
        out.push(v);
    }
    out
}

/// Deterministic xorshift64* for reproducible random splits.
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

fn random_splits(bytes: &[u8], iters: usize, seed: u64) -> Vec<Vec<&[u8]>> {
    let mut rng = Rng(seed.max(1));
    let mut out = Vec::new();
    for _ in 0..iters {
        let mut cuts: Vec<usize> =
            (0..bytes.len().min(16)).map(|_| (rng.next() as usize) % (bytes.len() + 1)).collect();
        cuts.sort_unstable();
        cuts.dedup();
        let mut v = Vec::new();
        let mut prev = 0;
        for c in cuts {
            v.push(&bytes[prev..c]);
            prev = c;
        }
        v.push(&bytes[prev..]);
        out.push(v);
    }
    out
}

fn enc_string(payload: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    if payload.len() == 1 && payload[0] < 0x80 {
        v.push(payload[0]);
    } else if payload.len() <= 55 {
        v.push(0x80 + payload.len() as u8);
        v.extend_from_slice(payload);
    } else {
        let lb = (payload.len() as u64).to_be_bytes();
        let n = lb.iter().position(|&b| b != 0).unwrap();
        v.push(0xb7 + (8 - n) as u8);
        v.extend_from_slice(&lb[n..]);
        v.extend_from_slice(payload);
    }
    v
}

fn enc_list_payload(payload: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    if payload.len() <= 55 {
        v.push(0xc0 + payload.len() as u8);
    } else {
        let lb = (payload.len() as u64).to_be_bytes();
        let n = lb.iter().position(|&b| b != 0).unwrap();
        v.push(0xf7 + (8 - n) as u8);
        v.extend_from_slice(&lb[n..]);
    }
    v.extend_from_slice(payload);
    v
}

fn enc_node(value: &Value) -> Vec<u8> {
    match value {
        Value::Bytes(b) => enc_string(b),
        Value::List(children) => {
            let mut payload = Vec::new();
            for c in children {
                payload.extend(enc_node(&c.value));
            }
            enc_list_payload(&payload)
        }
    }
}

#[test]
fn empty_string_and_empty_list_are_distinct() {
    let s = decode(&[0x80]).unwrap();
    assert!(s.is_empty_string());
    assert!(!s.is_empty_list());
    assert_eq!(s.value, Value::Bytes(vec![]));
    assert_eq!((s.start, s.end, s.depth), (0, 1, 0));

    let l = decode(&[0xc0]).unwrap();
    assert!(l.is_empty_list());
    assert!(!l.is_empty_string());
    assert_eq!(l.value, Value::List(vec![]));
    assert_eq!((l.start, l.end, l.depth), (0, 1, 0));

    assert_ne!(s.value, l.value);
}

#[test]
fn single_byte_and_short_string() {
    let n = decode(&[0x2a]).unwrap();
    assert_eq!(n.value, Value::Bytes(vec![0x2a]));
    assert_eq!((n.start, n.end), (0, 1));

    let n = decode(b"\x83dog").unwrap();
    assert_eq!(n.value, Value::Bytes(b"dog".to_vec()));
    assert_eq!((n.start, n.end), (0, 4));
}

#[test]
fn long_string_ranges() {
    let payload = vec![0xabu8; 56];
    let input = enc_string(&payload);
    assert_eq!(input[0], 0xb8);
    assert_eq!(input[1], 56);
    let n = decode(&input).unwrap();
    assert_eq!(n.value, Value::Bytes(payload));
    assert_eq!((n.start, n.end), (0, input.len() as u64));
}

#[test]
fn nested_list_tree_ranges_and_depths() {
    // [ [], [[]], [[], [[]]] ] — the classic RLP spec example.
    let input = [0xc7, 0xc0, 0xc1, 0xc0, 0xc3, 0xc0, 0xc1, 0xc0];
    let root = decode(&input).unwrap();
    assert_eq!((root.start, root.end, root.depth), (0, 8, 0));
    assert_eq!(root.max_depth(), 3);
    let kids = match &root.value {
        Value::List(k) => k,
        _ => panic!("root is a list"),
    };
    assert_eq!(kids.len(), 3);
    assert!(kids[0].is_empty_list());
    assert_eq!((kids[0].start, kids[0].end, kids[0].depth), (1, 2, 1));
    assert_eq!((kids[1].start, kids[1].end, kids[1].depth), (2, 4, 1));
    assert_eq!((kids[2].start, kids[2].end, kids[2].depth), (4, 8, 1));
    let grand = match &kids[2].value {
        Value::List(k) => k,
        _ => panic!("expected list"),
    };
    assert_eq!((grand[0].start, grand[0].end, grand[0].depth), (5, 6, 2));
    assert_eq!((grand[1].start, grand[1].end, grand[1].depth), (6, 8, 2));
    let gg = match &grand[1].value {
        Value::List(k) => k,
        _ => panic!("expected list"),
    };
    assert_eq!((gg[0].start, gg[0].end, gg[0].depth), (7, 8, 3));
}

#[test]
fn long_list_roundtrip() {
    let payload: Vec<u8> = (0..60).map(|_| 0x80u8).collect(); // 60 empty strings
    let input = enc_list_payload(&payload);
    assert_eq!(input[0], 0xf8);
    let n = decode(&input).unwrap();
    match &n.value {
        Value::List(kids) => assert_eq!(kids.len(), 60),
        _ => panic!("expected list"),
    }
    assert_eq!((n.start, n.end), (0, input.len() as u64));
}

#[test]
fn duplicate_objects_keep_distinct_identities() {
    // ["cat", "cat"]: identical bytes, twice.
    let input = enc_list_payload(b"\x83cat\x83cat");
    let root = decode(&input).unwrap();
    let kids = match &root.value {
        Value::List(k) => k,
        _ => panic!("expected list"),
    };
    assert_eq!(kids.len(), 2);
    assert_eq!(kids[0].value, kids[1].value);
    assert_ne!(kids[0].id, kids[1].id);
    assert_eq!((kids[0].start, kids[0].end), (1, 5));
    assert_eq!((kids[1].start, kids[1].end), (5, 9));

    // Identical nested lists twice, in a sequence stream.
    let one = enc_list_payload(b"\x83cat");
    let mut seq = Vec::new();
    seq.extend_from_slice(&one);
    seq.extend_from_slice(&one);
    let roots = decode_sequence(&seq).unwrap();
    assert_eq!(roots.len(), 2);
    // Same bytes, same shape — but distinct identities and ranges.
    assert_eq!(enc_node(&roots[0].value), enc_node(&roots[1].value));
    assert_ne!(roots[0].id, roots[1].id);
    assert_eq!((roots[0].start, roots[0].end), (0, 5));
    assert_eq!((roots[1].start, roots[1].end), (5, 10));
}

// ---------- error semantics ----------

#[test]
fn length_overflow_is_reported_at_item_start() {
    // 0xbf + 8 x 0xff declares a u64::MAX payload: start + len overflows.
    let mut input = vec![0xbf];
    input.extend_from_slice(&[0xff; 8]);
    let (evs, r) = run_whole(&input);
    assert!(evs.is_empty());
    assert_eq!(r, Err(err(0, ErrorKind::LengthOverflow)));

    // Same for a long list.
    let mut input = vec![0xff];
    input.extend_from_slice(&[0xff; 8]);
    assert_eq!(run_whole(&input).1, Err(err(0, ErrorKind::LengthOverflow)));

    // Overflow inside a list: error position is the item's prefix byte.
    let mut inner = vec![0xbf];
    inner.extend_from_slice(&[0xff; 8]);
    let input = enc_list_payload(&inner);
    let (evs, r) = run_whole(&input);
    assert_eq!(evs, vec![Event::ListBegin { id: 0, start: 0, depth: 0 }]);
    assert_eq!(r, Err(err(1, ErrorKind::LengthOverflow)));
}

#[test]
fn trailing_bytes_after_top_level_value() {
    let (evs, r) = run_whole(&[0x80, 0x80]);
    assert_eq!(
        evs,
        vec![Event::String { id: 0, start: 0, end: 1, payload_start: 1, depth: 0 }]
    );
    assert_eq!(r, Err(err(1, ErrorKind::TrailingBytes)));

    // Sequence mode accepts the same bytes as two objects.
    let roots = decode_sequence(&[0x80, 0x80]).unwrap();
    assert_eq!(roots.len(), 2);
    assert!(roots.iter().all(|n| n.is_empty_string()));
}

#[test]
fn truncated_length_never_reads_next_object() {
    // List declares 3 payload bytes; the child string claims 3 payload
    // bytes but only 2 fit inside the list. The decoder must stop at the
    // list boundary instead of absorbing the following object's bytes.
    let input = [0xc3, 0x83, 0x01, 0x02, 0x80];
    let (evs, r) = run_whole(&input);
    assert_eq!(evs, vec![Event::ListBegin { id: 0, start: 0, depth: 0 }]);
    assert_eq!(r, Err(err(1, ErrorKind::Truncated)));

    // The long-form header itself crosses the list boundary.
    let input = [0xc1, 0xb8, 0x05, 0x80];
    let (evs, r) = run_whole(&input);
    assert_eq!(evs, vec![Event::ListBegin { id: 0, start: 0, depth: 0 }]);
    assert_eq!(r, Err(err(1, ErrorKind::Truncated)));

    // Declared payload crosses the boundary; bytes of the "next object"
    // (0x80 at offset 3) are never consumed as payload.
    let input = [0xc2, 0xb8, 0x05, 0x80];
    let (evs, r) = run_whole(&input);
    assert_eq!(evs, vec![Event::ListBegin { id: 0, start: 0, depth: 0 }]);
    assert_eq!(r, Err(err(1, ErrorKind::Truncated)));
}

#[test]
fn unexpected_end_positions() {
    // Empty input.
    assert_eq!(run_whole(&[]).1, Err(err(0, ErrorKind::UnexpectedEnd)));
    // String payload cut short: error where more bytes were needed.
    assert_eq!(run_whole(&[0x83, 0x01]).1, Err(err(2, ErrorKind::UnexpectedEnd)));
    // Half a long-form header.
    assert_eq!(run_whole(&[0xb8]).1, Err(err(1, ErrorKind::UnexpectedEnd)));
    // Half-open list.
    assert_eq!(run_whole(&[0xc3, 0x01, 0x02]).1, Err(err(3, ErrorKind::UnexpectedEnd)));
}

#[test]
fn half_list_is_never_committed() {
    // A truncated list must not produce a ListEnd or a partial tree.
    let input = [0xc3, 0x01, 0x02];
    let (evs, r) = run_whole(&input);
    assert_eq!(
        evs,
        vec![
            Event::ListBegin { id: 0, start: 0, depth: 0 },
            Event::String { id: 1, start: 1, end: 2, payload_start: 1, depth: 1 },
            Event::String { id: 2, start: 2, end: 3, payload_start: 2, depth: 1 },
        ]
    );
    assert!(r.is_err());
    assert!(!evs.iter().any(|e| matches!(e, Event::ListEnd { .. })));

    let mut b = TreeBuilder::new();
    assert!(b.feed(&input).is_ok());
    assert!(matches!(b.finish(), Err(e) if e.kind == ErrorKind::UnexpectedEnd));
}

#[test]
fn nesting_depth_limit() {
    // Nested empty lists, depth 0..n-1.
    let nest = |n: usize| -> Vec<u8> {
        let mut v = vec![0xc0];
        for _ in 1..n {
            v = enc_list_payload(&v);
        }
        v
    };
    assert!(decode(&nest(1024)).is_ok());
    let e = decode(&nest(1025)).unwrap_err();
    assert_eq!(e.kind, ErrorKind::NestingTooDeep);

    let mut b = TreeBuilder::with_max_depth(2);
    assert!(b.feed(&[0xc2, 0xc1, 0xc0]).is_err());
    let e = b.feed(&[]).unwrap_err(); // sticky error
    assert_eq!(e, err(2, ErrorKind::NestingTooDeep));
}

#[test]
fn decoder_state_stays_under_128kb() {
    // Deepest allowed nesting: state must remain well below 128 KiB.
    let mut v = vec![0xc0];
    for _ in 1..1024 {
        v = enc_list_payload(&v);
    }
    let mut dec = Decoder::new();
    let mut evs = Vec::new();
    dec.feed(&v, &mut evs).unwrap();
    assert!(dec.state_bytes() < 128 * 1024, "state = {} bytes", dec.state_bytes());
    dec.finish(&mut evs).unwrap();
}

#[test]
fn non_minimal_long_form_is_accepted_leniently() {
    // 0xb9 0x00 0x38 + 56 bytes: structurally fine, non-canonical.
    let mut input = vec![0xb9, 0x00, 56];
    input.extend_from_slice(&[0x07; 56]);
    let n = decode(&input).unwrap();
    assert_eq!(n.value, Value::Bytes(vec![0x07; 56]));
    assert_eq!((n.start, n.end), (0, 59));
}

// ---------- chunk-boundary equivalence ----------

fn corpus() -> Vec<Vec<u8>> {
    let mut c: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x80],
        vec![0xc0],
        vec![0x2a],
        b"\x83dog".to_vec(),
        enc_string(&[0x11; 55]),
        enc_string(&[0x22; 56]),
        enc_string(&vec![0x33; 300]),
        vec![0xc7, 0xc0, 0xc1, 0xc0, 0xc3, 0xc0, 0xc1, 0xc0],
        enc_list_payload(b"\x83cat\x83cat"), // duplicate objects
        enc_list_payload(&enc_string(&[0x44; 100])),
        enc_list_payload(&enc_list_payload(&enc_list_payload(&[0xc0]))),
        // length overflow
        [vec![0xbf], vec![0xff; 8]].concat(),
        [vec![0xff], vec![0xff; 8]].concat(),
        // trailing bytes
        vec![0x80, 0x80],
        vec![0xc0, 0x01],
        // truncated vs. enclosing list
        vec![0xc3, 0x83, 0x01, 0x02, 0x80],
        vec![0xc1, 0xb8, 0x05, 0x80],
        vec![0xc2, 0xb8, 0x05, 0x80],
        // unexpected end
        vec![0x83, 0x01],
        vec![0xb8],
        vec![0xc3, 0x01, 0x02],
        vec![0xf8, 0x10],
        // lenient non-minimal long form
        [vec![0xb9, 0x00, 0x03], b"abc".to_vec()].concat(),
    ];
    // Deep nesting (64 levels) with mixed payloads.
    let mut deep = enc_string(b"leaf");
    for i in 0..64 {
        let mut payload = deep.clone();
        if i % 3 == 0 {
            payload.extend_from_slice(&enc_string(b"x"));
        }
        deep = enc_list_payload(&payload);
    }
    c.push(deep);
    c
}

#[test]
fn chunking_never_changes_events_or_errors() {
    let sizes = [1usize, 2, 3, 5, 7, 13, 64];
    for (ci, input) in corpus().iter().enumerate() {
        let (want_evs, want_res) = run_whole(input);
        for chunks in split(input, &sizes) {
            let (evs, res) = run_chunks(&chunks);
            assert_eq!((&evs, &res), (&want_evs, &want_res), "corpus #{ci} fixed split");
        }
        for chunks in random_splits(input, 40, ci as u64 + 1) {
            let (evs, res) = run_chunks(&chunks);
            assert_eq!((&evs, &res), (&want_evs, &want_res), "corpus #{ci} random split");
        }
    }
}

#[test]
fn chunking_never_changes_the_tree() {
    for (ci, input) in corpus().iter().enumerate() {
        let want = decode(input);
        for chunks in split(input, &[1, 3, 7]) {
            let mut b = TreeBuilder::new();
            let mut res = Ok(());
            for c in chunks {
                if let Err(e) = b.feed(c) {
                    res = Err(e);
                    break;
                }
            }
            let got = match res {
                Ok(()) => b.finish(),
                Err(e) => Err(e),
            };
            match (&want, &got) {
                (Ok(w), Ok(g)) => assert_eq!(w, g, "corpus #{ci}"),
                (Err(w), Err(g)) => assert_eq!(w, g, "corpus #{ci}"),
                _ => panic!("corpus #{ci}: chunked/whole disagree"),
            }
        }
    }
}

// ---------- randomized round-trip ----------

fn gen_value(rng: &mut Rng, depth: u32, out: &mut Vec<u8>) {
    let choice = rng.next() % 100;
    if depth >= 6 || choice < 55 {
        let kind = rng.next() % 10;
        let len = match kind {
            0 => 0,
            1 => 1,
            2 => 55,
            3 => 56,
            4 => 57,
            5 => 255,
            _ => (rng.next() % 64) as usize,
        };
        let payload: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        out.extend_from_slice(&enc_string(&payload));
    } else {
        let nkids = (rng.next() % 5) as usize;
        let mut payload = Vec::new();
        for _ in 0..nkids {
            gen_value(rng, depth + 1, &mut payload);
        }
        out.extend_from_slice(&enc_list_payload(&payload));
    }
}

fn check_ranges(node: &rlp_stream::Node, input: &[u8]) {
    // The node's raw range must re-encode to exactly these bytes.
    assert_eq!(&input[node.start as usize..node.end as usize], enc_node(&node.value).as_slice());
    if let Value::List(kids) = &node.value {
        for k in kids {
            assert_eq!(k.depth, node.depth + 1);
            check_ranges(k, input);
        }
    }
}

#[test]
fn random_valid_inputs_roundtrip_and_chunk_equiv() {
    let mut rng = Rng(0x5eed);
    for case in 0..120 {
        let mut input = Vec::new();
        gen_value(&mut rng, 0, &mut input);
        let tree = decode(&input).unwrap();
        // Range exactness: every node's raw slice re-encodes to itself.
        check_ranges(&tree, &input);
        // Whole-buffer tree re-encodes to the input.
        assert_eq!(enc_node(&tree.value), input);
        // Chunked events == whole-buffer events.
        let (want_evs, want_res) = run_whole(&input);
        assert!(want_res.is_ok());
        for chunks in random_splits(&input, 10, case + 99) {
            let (evs, res) = run_chunks(&chunks);
            assert_eq!((&evs, &res), (&want_evs, &want_res));
        }
    }
}

#[test]
fn sequence_mode_streams_objects() {
    let mut input = Vec::new();
    input.extend_from_slice(&enc_string(b"one"));
    input.extend_from_slice(&enc_list_payload(b"\x83two"));
    input.extend_from_slice(&[0xc0]);
    input.extend_from_slice(&[0x80]);
    let roots = decode_sequence(&input).unwrap();
    assert_eq!(roots.len(), 4);
    assert_eq!(roots[0].value, Value::Bytes(b"one".to_vec()));
    assert!(roots[2].is_empty_list());
    assert!(roots[3].is_empty_string());
    // Ranges tile the whole input.
    let mut at = 0u64;
    for r in &roots {
        assert_eq!(r.start, at);
        at = r.end;
    }
    assert_eq!(at as usize, input.len());
}
