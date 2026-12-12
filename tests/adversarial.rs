mod common;

use common::{tcp_frame, DnsBuilder};
use dns_stream::{parse_tcp_stream, ErrorKind, PointerHop};

fn legal_follow_up() -> Vec<u8> {
    let mut builder = DnsBuilder::new(0x77, 0x8180);
    let question = DnsBuilder::encode_name(&["after", "bad", "example"]);
    builder.add_question(&question, 1, 1);
    builder.add_record(1, &DnsBuilder::pointer(12), 1, 1, 5, &[8, 8, 8, 8]);
    tcp_frame(&builder.finish())
}

#[test]
fn compression_cycle_reports_path_and_does_not_swallow_next_frame() {
    let mut bad = DnsBuilder::new(1, 0x8180);
    let cycle_owner = [0xc0, 0x0e, 0xc0, 0x0c];
    bad.add_record(1, &cycle_owner, 1, 1, 0, &[]);
    let bad_frame = tcp_frame(&bad.finish());
    assert_eq!(bad_frame.len(), 28);

    let mut stream = bad_frame;
    let good_frame = legal_follow_up();
    let good_message_start = stream.len();
    stream.extend_from_slice(&good_frame);

    let result = parse_tcp_stream(&stream);
    assert_eq!(result.frames.len(), 2);

    let bad_frame_report = &result.frames[0];
    let error = bad_frame_report
        .report
        .error
        .as_ref()
        .expect("bad frame must error");
    assert_eq!(error.offset, 14);
    assert!(matches!(
        error.kind,
        ErrorKind::PointerCycle {
            offset: 14,
            target: 12
        }
    ));
    assert_eq!(
        error.pointer_path,
        vec![
            PointerHop {
                offset: 12,
                target: 14
            },
            PointerHop {
                offset: 14,
                target: 12
            }
        ]
    );
    assert_eq!(bad_frame_report.first_bad_offset(), Some(16));

    let good = &result.frames[1];
    assert_eq!(good.frame_start, good_message_start);
    assert!(good.report.is_ok(), "{:?}", good.report.error);
    assert_eq!(
        good.report.questions[0].name.display_name(),
        "after.bad.example"
    );
    assert_eq!(good.report.records.len(), 1);

    common::chunked_equivalence(&stream);
}

#[test]
fn pointer_out_of_bounds_is_first_bad_offset() {
    let mut builder = DnsBuilder::new(2, 0x8180);
    builder.add_record(1, &[0xc0, 0x7f], 1, 1, 0, &[]);
    let message = builder.finish();
    assert_eq!(message.len(), 24);
    let report = dns_stream::parse_message(&message);
    let error = report.error.expect("pointer target is out of bounds");
    assert_eq!(error.offset, 12);
    assert!(matches!(
        error.kind,
        ErrorKind::PointerOutOfBounds {
            offset: 12,
            target: 127
        }
    ));
    assert_eq!(
        error.pointer_path,
        vec![PointerHop {
            offset: 12,
            target: 127
        }]
    );
}

#[test]
fn unknown_rdlength_overrun_is_contained_and_next_frame_parses() {
    let mut bad_message = vec![0u8; 12];
    bad_message[6..8].copy_from_slice(&1u16.to_be_bytes());
    bad_message.push(0);
    bad_message.extend_from_slice(&65_280u16.to_be_bytes());
    bad_message.extend_from_slice(&1u16.to_be_bytes());
    bad_message.extend_from_slice(&0u32.to_be_bytes());
    bad_message.extend_from_slice(&50u16.to_be_bytes());
    bad_message.extend(std::iter::repeat_n(0x5a, 10));
    assert_eq!(bad_message.len(), 33);

    let mut stream = tcp_frame(&bad_message);
    let good_frame = legal_follow_up();
    stream.extend_from_slice(&good_frame);

    let result = parse_tcp_stream(&stream);
    assert_eq!(result.frames.len(), 2);
    let error = result.frames[0].report.error.as_ref().unwrap();
    assert!(matches!(error.kind, ErrorKind::RdataOverrun { .. }));
    assert_eq!(error.offset, 23);
    assert!(result.frames[1].report.is_ok());
}

#[test]
fn incomplete_payload_and_length_prefix_are_reported_only_at_finish() {
    let good_frame = legal_follow_up();
    let mut payload_tail = good_frame.clone();
    payload_tail.extend_from_slice(&[0, 100]);
    payload_tail.extend(std::iter::repeat_n(0x41, 12));

    let result = parse_tcp_stream(&payload_tail);
    assert!(result.incomplete_trailing);
    assert_eq!(result.frames.len(), 2);
    let trailing = &result.frames[1];
    assert!(!trailing.complete_frame);
    assert_eq!(trailing.declared_length, Some(100));
    assert_eq!(trailing.available_length, 12);
    assert_eq!(trailing.first_bad_offset(), Some(payload_tail.len()));

    let mut prefix_tail = good_frame;
    prefix_tail.push(0);
    let result = parse_tcp_stream(&prefix_tail);
    assert!(result.incomplete_trailing);
    assert_eq!(result.frames.len(), 2);
    let trailing = &result.frames[1];
    assert!(!trailing.complete_frame);
    assert_eq!(trailing.declared_length, None);
    assert_eq!(trailing.first_bad_offset(), Some(prefix_tail.len()));
}
