mod common;

use common::{chunked_equivalence, tcp_frame, DnsBuilder};
use dns_stream::{DnsStream, PointerHop};

fn sample_stream() -> Vec<u8> {
    let mut builder = DnsBuilder::new(0x4242, 0x8180);
    let question = DnsBuilder::encode_name(&["stream", "example", "test"]);
    builder.add_question(&question, 1, 1);
    builder.add_record(1, &DnsBuilder::pointer(12), 1, 1, 120, &[10, 0, 0, 1]);
    let txt = common::txt_rdata(&[&[b'x'; 200], b"tail"]);
    let owner = {
        let mut owner = vec![3u8];
        owner.extend_from_slice(b"txt");
        owner.extend_from_slice(&DnsBuilder::pointer(12));
        owner
    };
    builder.add_record(1, &owner, 16, 1, 30, &txt);
    tcp_frame(&builder.finish())
}

#[test]
fn every_prefix_without_full_frame_emits_nothing() {
    let stream = sample_stream();
    for cut in 1..stream.len() {
        let mut parser = DnsStream::new();
        let early = parser.feed(&stream[..cut]);
        assert!(early.is_empty(), "prefix {cut} published {early:?}");
        let rest = parser.feed(&stream[cut..]);
        assert_eq!(rest.len(), 1, "cut {cut} did not complete one frame");
        assert!(
            rest[0].report.is_ok(),
            "cut {cut}: {:?}",
            rest[0].report.error
        );
    }
}

#[test]
fn arbitrary_chunking_is_coordinate_identical_to_block_stream() {
    let stream = sample_stream();
    chunked_equivalence(&stream);

    let one_byte: Vec<&[u8]> = stream.iter().map(std::slice::from_ref).collect();
    let split = dns_stream::parse_chunk_sequence(&one_byte);
    let whole = dns_stream::parse_tcp_stream(&stream);
    assert_eq!(split.frames, whole.frames);
    assert_eq!(split.frames.len(), 1);
    assert_eq!(split.frames[0].report.questions.len(), 1);
    assert_eq!(split.frames[0].report.records.len(), 2);
}

#[test]
fn messages_do_not_share_compression_cache() {
    let mut first = DnsBuilder::new(1, 0x8180);
    let first_q = DnsBuilder::encode_name(&["first", "example", "com"]);
    first.add_question(&first_q, 1, 1);
    first.add_record(1, &DnsBuilder::pointer(12), 1, 1, 10, &[1, 1, 1, 1]);
    let first_frame = tcp_frame(&first.finish());

    let mut second = DnsBuilder::new(2, 0x8180);
    let second_q = DnsBuilder::encode_name(&["second", "example", "com"]);
    second.add_question(&second_q, 1, 1);
    second.add_record(1, &DnsBuilder::pointer(12), 1, 1, 10, &[2, 2, 2, 2]);
    let second_frame = tcp_frame(&second.finish());

    let mut stream = first_frame;
    stream.extend_from_slice(&second_frame);
    let result = dns_stream::parse_tcp_stream(&stream);
    assert_eq!(result.frames.len(), 2);
    assert!(result.frames[0].report.is_ok());
    assert!(result.frames[1].report.is_ok());
    assert_eq!(
        result.frames[0].report.questions[0].name.display_name(),
        "first.example.com"
    );
    assert_eq!(
        result.frames[1].report.questions[0].name.display_name(),
        "second.example.com"
    );
    assert_eq!(
        result.frames[0].report.records[0].name.pointer_path,
        vec![PointerHop {
            offset: 35,
            target: 12
        }]
    );
    assert_eq!(
        result.frames[1].report.records[0].name.pointer_path,
        vec![PointerHop {
            offset: 36,
            target: 12
        }]
    );
}

#[test]
fn multi_hop_forward_pointer_path_is_fully_recorded() {
    let mut builder = DnsBuilder::new(9, 0x8180);
    let base_name = DnsBuilder::encode_name(&["base", "example", "com"]);
    builder.add_record(1, &base_name, 1, 1, 0, &[1, 2, 3, 4]);
    builder.add_record(1, &DnsBuilder::pointer(12), 1, 1, 0, &[5, 6, 7, 8]);
    builder.add_record(1, &DnsBuilder::pointer(44), 1, 1, 0, &[9, 10, 11, 12]);
    let message = builder.finish();
    let report = dns_stream::parse_message(&message);
    assert!(report.is_ok(), "{:?}", report.error);
    assert_eq!(report.records.len(), 3);

    let intermediate = &report.records[1];
    assert_eq!(
        intermediate.name.pointer_path,
        vec![PointerHop {
            offset: 44,
            target: 12
        }]
    );
    assert_eq!(intermediate.name.display_name(), "base.example.com");

    let chained = &report.records[2];
    assert_eq!(
        chained.name.pointer_path,
        vec![
            PointerHop {
                offset: 60,
                target: 44
            },
            PointerHop {
                offset: 44,
                target: 12
            }
        ]
    );
    assert_eq!(
        chained.name.labels,
        vec![b"base".to_vec(), b"example".to_vec(), b"com".to_vec()]
    );
    assert_eq!(
        chained.name.wire_range,
        dns_stream::model::ByteRange::new(60, 62)
    );

    let stream = tcp_frame(&message);
    chunked_equivalence(&stream);
}
