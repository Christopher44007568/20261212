use netlink_isolate::*;
use std::time::Instant;

fn build_stream(target_bytes: usize) -> (Vec<u8>, u64) {
    let mut stream = Vec::with_capacity(target_bytes + 1024);
    let mut seq = 0u32;
    while stream.len() < target_bytes {
        let mut payload = Vec::new();
        let mut inner = Vec::new();
        inner.extend_from_slice(&8u16.to_ne_bytes());
        inner.extend_from_slice(&1u16.to_ne_bytes());
        inner.extend_from_slice(&seq.to_ne_bytes());
        inner.extend_from_slice(&28u16.to_ne_bytes());
        inner.extend_from_slice(&2u16.to_ne_bytes());
        inner.extend_from_slice(&[7u8; 24]);
        payload.extend_from_slice(&((4 + inner.len()) as u16).to_ne_bytes());
        payload.extend_from_slice(&(18u16 | NLA_F_NESTED).to_ne_bytes());
        payload.extend_from_slice(&inner);

        let len = NLMSG_HDR_LEN + payload.len();
        stream.extend_from_slice(&(len as u32).to_ne_bytes());
        stream.extend_from_slice(&16u16.to_ne_bytes()); // RTM_NEWLINK
        stream.extend_from_slice(&0u16.to_ne_bytes());
        stream.extend_from_slice(&seq.to_ne_bytes());
        stream.extend_from_slice(&0u32.to_ne_bytes());
        stream.extend_from_slice(&payload);
        while stream.len() % NLMSG_ALIGNTO != 0 {
            stream.push(0);
        }
        seq += 1;
    }
    (stream, seq as u64)
}

fn main() {
    let target = 512 * 1024 * 1024usize;
    let (stream, expected_msgs) = build_stream(target);
    let total = stream.len();
    println!(
        "stream: {:.1} MiB, {} messages",
        total as f64 / (1 << 20) as f64,
        expected_msgs
    );

    let mut conn = Connection::new(1, NETLINK_ROUTE, 0).unwrap();
    let mut messages = 0u64;
    let mut attrs = 0u64;
    let start = Instant::now();
    // Awkward chunk size forces messages to split across feeds.
    for chunk in stream.chunks(8191) {
        for event in conn.feed(chunk) {
            match event {
                Event::Message(m) => {
                    messages += 1;
                    attrs += m.attrs.len() as u64;
                }
                Event::Error(e) => panic!("unexpected error at {}: {:?}", e.offset, e.kind),
            }
        }
    }
    let elapsed = start.elapsed();
    let mbps = total as f64 / elapsed.as_secs_f64() / (1 << 20) as f64;
    println!(
        "parsed {} messages ({} attrs) in {:?}",
        messages, attrs, elapsed
    );
    println!("throughput: {:.0} MB/s", mbps);
    println!(
        "per-connection state: {} bytes (limit {})",
        conn.state_bytes(),
        MAX_CONN_STATE
    );
    assert_eq!(messages, expected_msgs);
    assert!(mbps >= 400.0, "throughput below 400 MB/s");
    assert!(conn.state_bytes() < MAX_CONN_STATE);
}
