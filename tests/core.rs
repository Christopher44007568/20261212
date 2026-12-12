mod common;

use common::{chunked_equivalence, tcp_frame, txt_rdata, DnsBuilder};
use dns_stream::{model::PointerHop, parse_message, Section};

#[test]
fn multi_questions_long_txt_unknown_and_duplicates_are_exact() {
    let mut builder = DnsBuilder::new(0x1234, 0x8180);

    let q1_name = DnsBuilder::encode_name(&["example", "com"]);
    builder.add_question(&q1_name, 1, 1);

    let q2_name = DnsBuilder::encode_name(&["multi", "example", "org"]);
    builder.add_question(&q2_name, 28, 1);

    let q1_pointer = DnsBuilder::pointer(12);
    builder.add_record(1, &q1_pointer, 1, 1, 300, &[192, 0, 2, 1]);

    let mut long_txt_owner = vec![4u8];
    long_txt_owner.extend_from_slice(b"long");
    long_txt_owner.extend_from_slice(&DnsBuilder::pointer(12));
    let long_txt = txt_rdata(&[&[b'a'; 255], &[b'b'; 100], &[]]);
    builder.add_record(1, &long_txt_owner, 16, 1, 60, &long_txt);
    builder.add_record(1, &long_txt_owner, 16, 1, 60, &long_txt);

    let unknown_rdata: Vec<u8> = (0..100u8).collect();
    builder.add_record(1, &[0], 65_280, 1, 0, &unknown_rdata);

    let q2_pointer = DnsBuilder::pointer(29);
    let aaaa_rdata = [0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
    builder.add_record(1, &q2_pointer, 28, 1, 900, &aaaa_rdata);

    let message = builder.finish();
    assert_eq!(message.len(), 957);
    let report = parse_message(&message);
    assert!(report.is_ok(), "unexpected parse error: {:?}", report.error);

    assert_eq!(report.questions.len(), 2);
    let question_one = &report.questions[0];
    assert_eq!(question_one.qtype, 1);
    assert_eq!(question_one.qclass, 1);
    assert_eq!(
        question_one.name.labels,
        vec![b"example".to_vec(), b"com".to_vec()]
    );
    assert_eq!(question_one.name.wire_range.start, 12);
    assert_eq!(question_one.name.wire_range.end, 25);
    assert!(question_one.name.pointer_path.is_empty());
    assert_eq!(
        question_one.range,
        dns_stream::model::ByteRange::new(12, 29)
    );

    let question_two = &report.questions[1];
    assert_eq!(question_two.qtype, 28);
    assert_eq!(
        question_two.name.labels,
        vec![b"multi".to_vec(), b"example".to_vec(), b"org".to_vec()]
    );
    assert_eq!(
        question_two.name.wire_range,
        dns_stream::model::ByteRange::new(29, 48)
    );
    assert_eq!(
        question_two.range,
        dns_stream::model::ByteRange::new(29, 52)
    );

    assert_eq!(report.records.len(), 5);
    let answer_a = &report.records[0];
    assert_eq!(answer_a.section, Section::Answer);
    assert_eq!(answer_a.ordinal, 0);
    assert_eq!(
        answer_a.name.pointer_path,
        vec![PointerHop {
            offset: 52,
            target: 12
        }]
    );
    assert_eq!(
        answer_a.name.wire_range,
        dns_stream::model::ByteRange::new(52, 54)
    );
    assert_eq!(answer_a.range, dns_stream::model::ByteRange::new(52, 68));
    assert_eq!(
        answer_a.rdata_range,
        dns_stream::model::ByteRange::new(64, 68)
    );
    assert_eq!(answer_a.data.raw, [192, 0, 2, 1]);

    let long_txt_record = &report.records[1];
    assert_eq!(long_txt_record.rtype, 16);
    assert_eq!(
        long_txt_record.name.labels,
        vec![b"long".to_vec(), b"example".to_vec(), b"com".to_vec()]
    );
    assert_eq!(
        long_txt_record.name.pointer_path,
        vec![PointerHop {
            offset: 73,
            target: 12
        }]
    );
    assert_eq!(
        long_txt_record.name.wire_range,
        dns_stream::model::ByteRange::new(68, 75)
    );
    assert_eq!(
        long_txt_record.range,
        dns_stream::model::ByteRange::new(68, 443)
    );
    assert_eq!(
        long_txt_record.rdata_range,
        dns_stream::model::ByteRange::new(85, 443)
    );
    assert_eq!(long_txt_record.data.txt_chunks.len(), 3);
    assert_eq!(long_txt_record.data.txt_chunks[0].bytes.len(), 255);
    assert_eq!(
        long_txt_record.data.txt_chunks[0].range,
        dns_stream::model::ByteRange::new(85, 341)
    );
    assert_eq!(long_txt_record.data.txt_chunks[1].bytes.len(), 100);
    assert_eq!(
        long_txt_record.data.txt_chunks[1].range,
        dns_stream::model::ByteRange::new(341, 442)
    );
    assert!(long_txt_record.data.txt_chunks[2].bytes.is_empty());
    assert_eq!(
        long_txt_record.data.txt_chunks[2].range,
        dns_stream::model::ByteRange::new(442, 443)
    );

    let duplicate_txt = &report.records[2];
    assert_eq!(duplicate_txt.range.start, 443);
    assert_eq!(duplicate_txt.range.end, 818);
    assert_eq!(
        duplicate_txt.name.pointer_path,
        vec![PointerHop {
            offset: 448,
            target: 12
        }]
    );
    assert_eq!(duplicate_txt.data.txt_chunks.len(), 3);
    assert_eq!(duplicate_txt.data.raw, long_txt_record.data.raw);

    let unknown = &report.records[3];
    assert_eq!(unknown.rtype, 65_280);
    assert_eq!(dns_stream::type_name(unknown.rtype), "UNKNOWN");
    assert_eq!(unknown.rdlength, 100);
    assert_eq!(unknown.range, dns_stream::model::ByteRange::new(818, 929));
    assert_eq!(
        unknown.rdata_range,
        dns_stream::model::ByteRange::new(829, 929)
    );
    assert_eq!(unknown.data.raw, unknown_rdata);
    assert!(unknown.data.txt_chunks.is_empty());
    assert!(unknown.data.name.is_none());

    let aaaa = &report.records[4];
    assert_eq!(aaaa.rtype, 28);
    assert_eq!(
        aaaa.name.pointer_path,
        vec![PointerHop {
            offset: 929,
            target: 29
        }]
    );
    assert_eq!(aaaa.range, dns_stream::model::ByteRange::new(929, 957));
    assert_eq!(aaaa.data.raw, aaaa_rdata);

    let stream = tcp_frame(&message);
    chunked_equivalence(&stream);
}

#[test]
fn root_question_and_zero_length_txt_are_preserved() {
    let mut builder = DnsBuilder::new(7, 0x8180);
    builder.add_question(&[0], 1, 1);
    let txt = txt_rdata(&[&[]]);
    builder.add_record(1, &[0], 16, 1, 10, &txt);
    let message = builder.finish();
    let report = parse_message(&message);
    assert!(report.is_ok(), "{:?}", report.error);
    assert_eq!(report.questions[0].name.labels.len(), 0);
    assert_eq!(
        report.questions[0].name.wire_range,
        dns_stream::model::ByteRange::new(12, 13)
    );
    assert_eq!(report.records[0].data.txt_chunks.len(), 1);
    assert!(report.records[0].data.txt_chunks[0].bytes.is_empty());
    assert_eq!(
        report.records[0].rdata_range,
        dns_stream::model::ByteRange::new(28, 29)
    );
}
