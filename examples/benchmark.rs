use std::hint::black_box;
use std::time::Instant;

use dns_stream::DnsStream;

fn encode_name(labels: &[&str]) -> Vec<u8> {
    let mut name = Vec::new();
    for label in labels {
        let bytes = label.as_bytes();
        name.push(bytes.len() as u8);
        name.extend_from_slice(bytes);
    }
    name.push(0);
    name
}

fn pointer(target: usize) -> [u8; 2] {
    (0xc000 | target as u16).to_be_bytes()
}

fn question(name: &[u8], qtype: u16) -> Vec<u8> {
    let mut item = name.to_vec();
    item.extend_from_slice(&qtype.to_be_bytes());
    item.extend_from_slice(&1u16.to_be_bytes());
    item
}

fn record(name: &[u8], rtype: u16, rdata: &[u8], ttl: u32) -> Vec<u8> {
    let mut item = name.to_vec();
    item.extend_from_slice(&rtype.to_be_bytes());
    item.extend_from_slice(&1u16.to_be_bytes());
    item.extend_from_slice(&ttl.to_be_bytes());
    item.extend_from_slice(&(rdata.len() as u16).to_be_bytes());
    item.extend_from_slice(rdata);
    item
}

fn txt(chunks: &[&[u8]]) -> Vec<u8> {
    let mut rdata = Vec::new();
    for chunk in chunks {
        rdata.push(chunk.len() as u8);
        rdata.extend_from_slice(chunk);
    }
    rdata
}

fn tcp_frame(message: &[u8]) -> Vec<u8> {
    let mut frame = (message.len() as u16).to_be_bytes().to_vec();
    frame.extend_from_slice(message);
    frame
}

fn build_template(target_message_bytes: usize) -> Vec<u8> {
    let q1 = encode_name(&["example", "com"]);
    let q2 = encode_name(&["long-txt", "example", "com"]);
    let q3_owner = {
        let mut owner = vec![1u8, b'q'];
        owner.extend_from_slice(&pointer(12));
        owner
    };

    let mut questions = Vec::new();
    questions.extend(question(&q1, 1));
    questions.extend(question(&q2, 16));
    questions.extend(question(&q3_owner, 28));

    let txt_long = txt(&[&[b'a'; 255], &[b'b'; 255], &[b'c'; 255], &[b'd'; 200], &[]]);
    let txt_owner = {
        let mut owner = vec![1u8, b't'];
        owner.extend_from_slice(&pointer(12));
        owner
    };
    let srv_rdata = {
        let mut rdata = Vec::new();
        rdata.extend_from_slice(&0u16.to_be_bytes());
        rdata.extend_from_slice(&0u16.to_be_bytes());
        rdata.extend_from_slice(&8080u16.to_be_bytes());
        rdata.extend_from_slice(&pointer(12));
        rdata
    };

    let mut answers = Vec::new();
    answers.extend(record(&pointer(12), 1, &[192, 0, 2, 1], 60));
    answers.extend(record(
        &pointer(12),
        28,
        &[0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        60,
    ));
    answers.extend(record(&txt_owner, 16, &txt_long, 120));
    answers.extend(record(&txt_owner, 16, &txt(&[b"duplicate-txt"]), 120));
    answers.extend(record(&txt_owner, 5, &pointer(12), 60));
    answers.extend(record(
        &pointer(12),
        15,
        &{
            let mut rdata = vec![0, 10];
            rdata.extend_from_slice(&pointer(12));
            rdata
        },
        60,
    ));
    answers.extend(record(&pointer(12), 33, &srv_rdata, 60));
    answers.extend(record(&pointer(12), 2, &pointer(12), 60));
    answers.extend(record(&pointer(12), 12, &pointer(12), 60));
    answers.extend(record(
        &encode_name(&["uncompressed", "record", "example", "com"]),
        1,
        &[10, 0, 0, 1],
        60,
    ));
    answers.extend(record(&pointer(29), 16, &txt(&[b"q2-pointer-txt"]), 60));

    let mut message = Vec::new();
    message.extend_from_slice(&0x0123u16.to_be_bytes());
    message.extend_from_slice(&0x8180u16.to_be_bytes());
    message.extend_from_slice(&3u16.to_be_bytes());
    message.extend_from_slice(&12u16.to_be_bytes());
    message.extend_from_slice(&0u16.to_be_bytes());
    message.extend_from_slice(&0u16.to_be_bytes());
    message.extend_from_slice(&questions);
    message.extend_from_slice(&answers);

    let padding_rr_overhead = 11usize;
    let padding_length = target_message_bytes
        .checked_sub(message.len() + padding_rr_overhead)
        .expect("target message is too small for the generated template");
    assert!(padding_length <= u16::MAX as usize);
    message.push(0);
    message.extend_from_slice(&65_280u16.to_be_bytes());
    message.extend_from_slice(&1u16.to_be_bytes());
    message.extend_from_slice(&0u32.to_be_bytes());
    message.extend_from_slice(&(padding_length as u16).to_be_bytes());
    message.extend(std::iter::repeat_n(0x5a, padding_length));
    assert_eq!(message.len(), target_message_bytes);
    message
}

fn parse_args() -> (usize, usize, usize, Option<String>) {
    let mut frames = 8_101usize;
    let mut chunk_size = 4_096usize;
    let mut target_message_bytes = 16_564usize;
    let mut output = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--frames" => frames = args.next().unwrap().parse().unwrap(),
            "--chunk-size" => chunk_size = args.next().unwrap().parse().unwrap(),
            "--target-message-bytes" => {
                target_message_bytes = args.next().unwrap().parse().unwrap()
            }
            "--output" => output = Some(args.next().unwrap()),
            _ => panic!("unknown argument: {arg}"),
        }
    }
    (frames, chunk_size, target_message_bytes, output)
}

fn main() {
    let (frame_count, chunk_size, target_message_bytes, output) = parse_args();
    let template = build_template(target_message_bytes);
    let one_frame = tcp_frame(&template);
    let stream = one_frame.repeat(frame_count);

    let mut parser = DnsStream::new();
    let mut parsed_frames = 0usize;
    let mut questions = 0usize;
    let mut records = 0usize;
    let mut errors = 0usize;
    let mut chunk_calls = 0usize;

    let started = Instant::now();
    for chunk in stream.chunks(chunk_size) {
        chunk_calls += 1;
        let reports = parser.feed(chunk);
        for report in &reports {
            parsed_frames += 1;
            questions += report.report.questions.len();
            records += report.report.records.len();
            if report.report.error.is_some() || !report.complete_frame {
                errors += 1;
            }
            black_box(report);
        }
    }
    let parser_state_bytes = parser.state_estimate_bytes();
    if parser.finish().is_some() {
        errors += 1;
    }
    let elapsed = started.elapsed().as_secs_f64();
    let bytes = stream.len();
    let frame_bytes = target_message_bytes + 2;
    let mb_per_second = bytes as f64 / elapsed / 1_000_000.0;
    let mib_per_second = bytes as f64 / elapsed / 1_048_576.0;
    let state_within_limit = bool_to_json(parser_state_bytes < 65_536);

    let json = format!(
        "{{\"bytes\":{bytes},\"elapsed_seconds\":{elapsed:.6},\"mib_per_second\":{mib_per_second:.3},\"mb_per_second\":{mb_per_second:.3},\"chunk_size\":{chunk_size},\"message_bytes\":{target_message_bytes},\"frame_bytes\":{frame_bytes},\"frames\":{parsed_frames},\"requested_frames\":{frame_count},\"questions\":{questions},\"records\":{records},\"errors\":{errors},\"chunk_calls\":{chunk_calls},\"state_limit_bytes\":65536,\"parser_state_estimate_bytes\":{parser_state_bytes},\"state_within_limit\":{state_within_limit}}}"
    );

    if let Some(path) = output {
        std::fs::write(&path, &json).expect("write benchmark output");
    }
    println!("{json}");

    assert_eq!(parsed_frames, frame_count);
    assert_eq!(errors, 0);
    assert!(parser_state_bytes < 65_536);
    assert!(
        mb_per_second >= 350.0,
        "throughput {mb_per_second:.1} MB/s is below 350 MB/s"
    );
}

fn bool_to_json(value: bool) -> &'static str {
    if value {
        "true"
    } else {
        "false"
    }
}
