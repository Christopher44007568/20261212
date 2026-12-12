mod common;

use dns_stream::{parse_chunk_sequence, parse_tcp_stream};

#[test]
fn deterministic_random_streams_never_panic_and_chunk_equivalence_holds() {
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut next_byte = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 32) as u8
    };

    for _ in 0..1_000 {
        let length = (next_byte() as usize) * 3 + (next_byte() as usize);
        let data: Vec<u8> = (0..length).map(|_| next_byte()).collect();
        let whole = parse_tcp_stream(&data);

        for chunk_size in [1usize, 2, 3, 17, 64, 257] {
            let chunks: Vec<Vec<u8>> = data.chunks(chunk_size).map(<[u8]>::to_vec).collect();
            let references: Vec<&[u8]> = chunks.iter().map(Vec::as_slice).collect();
            let split = parse_chunk_sequence(&references);
            assert_eq!(split.frames, whole.frames, "chunk size {chunk_size}");
            assert_eq!(split.input_bytes, whole.input_bytes);
        }
    }
}
