use ncstream::{HeaderParser, PushOutcome, to_json};

fn be32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn name(out: &mut Vec<u8>, value: &str) {
    be32(out, value.len() as u32);
    out.extend_from_slice(value.as_bytes());
    while out.len() % 4 != 0 {
        out.push(0);
    }
}

fn attr_char(out: &mut Vec<u8>, attr_name: &str, value: &str) {
    attr(out, attr_name, 2, 1, value.as_bytes());
}

fn attr_float(out: &mut Vec<u8>, attr_name: &str, value: f32) {
    attr(out, attr_name, 5, 4, &value.to_bits().to_be_bytes());
}

fn attr(out: &mut Vec<u8>, attr_name: &str, type_code: u32, width: usize, values: &[u8]) {
    name(out, attr_name);
    be32(out, type_code);
    be32(out, (values.len() / width) as u32);
    out.extend_from_slice(values);
    while out.len() % 4 != 0 {
        out.push(0);
    }
}

fn absent(out: &mut Vec<u8>) {
    be32(out, 0);
    be32(out, 0);
}

fn build_full_header() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"CDF\x01");
    be32(&mut out, 4);

    be32(&mut out, 10);
    be32(&mut out, 3);
    name(&mut out, "time");
    be32(&mut out, 0);
    name(&mut out, "lat");
    be32(&mut out, 3);
    name(&mut out, "empty");
    be32(&mut out, 0);

    be32(&mut out, 12);
    be32(&mut out, 3);
    attr_char(&mut out, "history", "");
    attr_char(&mut out, "title", "abc");
    attr_float(&mut out, "scale", 2.5);

    let header_len = 0; // `begin` is intentionally parsed as an exact value.
    be32(&mut out, 11);
    be32(&mut out, 3);

    name(&mut out, "scalar");
    be32(&mut out, 0);
    absent(&mut out);
    be32(&mut out, 4);
    be32(&mut out, 4);
    be32(&mut out, header_len + 100);

    name(&mut out, "temp");
    be32(&mut out, 2);
    be32(&mut out, 0);
    be32(&mut out, 1);
    be32(&mut out, 12);
    be32(&mut out, 3);
    attr_char(&mut out, "units", "kelvin");
    attr_float(&mut out, "scale", 1.5);
    attr_float(&mut out, "_FillValue", -999.0);
    be32(&mut out, 5);
    be32(&mut out, 12);
    be32(&mut out, header_len + 104);

    name(&mut out, "empty_fixed");
    be32(&mut out, 1);
    be32(&mut out, 2);
    be32(&mut out, 12);
    be32(&mut out, 1);
    attr_char(&mut out, "note", "zero");
    be32(&mut out, 6);
    be32(&mut out, 0);
    be32(&mut out, header_len + 116);
    out
}

fn parse_in_chunks(bytes: &[u8], chunk: usize) -> String {
    let mut parser = HeaderParser::new();
    for piece in bytes.chunks(chunk) {
        parser.push(piece).unwrap();
    }
    to_json(&parser.finish(Some(bytes.len() as u64)), true)
}

fn parse_out_of_order(bytes: &[u8], chunk: usize) -> String {
    let pieces: Vec<_> = bytes
        .chunks(chunk)
        .enumerate()
        .map(|(index, data)| ((index * chunk) as u64, data))
        .collect();
    let mut parser = HeaderParser::new();
    for &(offset, data) in pieces.iter().rev() {
        parser.push_at(offset, data).unwrap();
    }
    to_json(&parser.finish(Some(bytes.len() as u64)), true)
}

#[test]
fn full_header_fields_are_distinct() {
    let bytes = build_full_header();
    let mut parser = HeaderParser::new();
    assert_eq!(parser.push(&bytes).unwrap(), PushOutcome::HeaderComplete);
    let header = parser.finish(Some(bytes.len() as u64));
    assert!(header.first_error.is_none());
    assert_eq!(header.header_end, bytes.len() as u64);
    assert_eq!(header.dimensions.len(), 3);
    assert!(header.dimensions[0].unlimited);
    assert!(!header.dimensions[0].zero_length);
    assert!(!header.dimensions[2].unlimited);
    assert!(header.dimensions[2].zero_length);
    assert_eq!(header.dimensions[1].declared_length, 3);
    assert_eq!(header.record.size, 12);
    assert_eq!(header.variables[1].dimids, vec![0, 1]);
    assert_eq!(header.variables[1].attributes.len(), 3);
    assert_eq!(header.variables[1].attributes[0].name, "units");
    assert_eq!(header.variables[1].attributes[1].name, "scale");
    assert_eq!(header.variables[1].attributes[2].name, "_FillValue");
    assert_eq!(header.variables[2].attributes[0].name, "note");
    assert_eq!(header.variables[1].begin, 104);
    assert_eq!(header.variables[2].begin, 116);
}

#[test]
fn every_sequential_split_matches_whole_header() {
    let bytes = build_full_header();
    let expected = parse_in_chunks(&bytes, bytes.len());
    for chunk in 1..=bytes.len() {
        assert_eq!(parse_in_chunks(&bytes, chunk), expected, "chunk={chunk}");
    }
}

#[test]
fn reverse_chunk_order_matches_whole_header() {
    let bytes = build_full_header();
    let expected = parse_in_chunks(&bytes, bytes.len());
    for chunk in 1..=bytes.len().min(48) {
        assert_eq!(parse_out_of_order(&bytes, chunk), expected, "chunk={chunk}");
    }
}

#[test]
fn truncation_reports_the_first_missing_byte() {
    let bytes = build_full_header();
    for cut in 0..bytes.len() {
        let mut parser = HeaderParser::new();
        let _ = parser.push(&bytes[..cut]);
        let header = parser.finish(None);
        let issue = header.first_error.expect("truncated header must fail");
        assert_eq!(issue.offset, cut as u64, "cut={cut}");
        assert_eq!(issue.code, "truncated");
    }
}

#[test]
fn unknown_attribute_type_reports_its_field_offset() {
    let mut bytes = build_full_header();
    let needle = b"scale";
    let pos = bytes
        .windows(needle.len())
        .position(|window| window == needle)
        .unwrap();
    let type_offset = pos + needle.len() + 3;
    bytes[type_offset..type_offset + 4].copy_from_slice(&99u32.to_be_bytes());
    let mut parser = HeaderParser::new();
    assert!(parser.push(&bytes).is_err());
    let header = parser.finish(None);
    let issue = header.first_error.unwrap();
    assert_eq!(issue.offset, type_offset as u64);
    assert_eq!(issue.code, "unknown_type");
}

fn build_char_record_header(numrecs: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"CDF\x01");
    be32(&mut out, numrecs);
    be32(&mut out, 10);
    be32(&mut out, 2);
    name(&mut out, "time");
    be32(&mut out, 0);
    name(&mut out, "n");
    be32(&mut out, 3);
    absent(&mut out);
    be32(&mut out, 11);
    be32(&mut out, 1);
    name(&mut out, "text");
    be32(&mut out, 2);
    be32(&mut out, 0);
    be32(&mut out, 1);
    absent(&mut out);
    be32(&mut out, 2);
    be32(&mut out, 4);
    be32(&mut out, 1000);
    out
}

#[test]
fn empty_record_set_keeps_record_geometry() {
    let bytes = build_char_record_header(0);
    let mut parser = HeaderParser::new();
    parser.push(&bytes).unwrap();
    let header = parser.finish(Some(bytes.len() as u64));
    assert_eq!(header.record.count, Some(0));
    assert_eq!(header.record.size, 3);
    assert_eq!(header.record.span, Some(0));
    assert_eq!(header.record.dimension, Some(0));
    assert_eq!(header.dimensions[0].effective_length, Some(0));
}

#[test]
fn sole_short_record_variable_uses_unpadded_record_stride() {
    let bytes = build_char_record_header(2);
    let mut parser = HeaderParser::new();
    parser.push(&bytes).unwrap();
    let header = parser.finish(Some(bytes.len() as u64 + 6));
    assert_eq!(header.variables[0].type_name, "char");
    assert_eq!(header.variables[0].value_bytes, 3);
    assert_eq!(header.variables[0].computed_vsize, 4);
    assert_eq!(header.variables[0].record_slab_size, 3);
    assert_eq!(header.record.size, 3);
    assert_eq!(header.record.span, Some(6));
}

#[test]
fn cdf2_uses_eight_byte_data_offsets() {
    let mut out = Vec::new();
    out.extend_from_slice(b"CDF\x02");
    be32(&mut out, 0);
    absent(&mut out);
    absent(&mut out);
    be32(&mut out, 11);
    be32(&mut out, 1);
    name(&mut out, "x");
    be32(&mut out, 0);
    absent(&mut out);
    be32(&mut out, 4);
    be32(&mut out, 4);
    out.extend_from_slice(&123456789u64.to_be_bytes());
    let mut parser = HeaderParser::new();
    parser.push(&out).unwrap();
    let header = parser.finish(None);
    assert_eq!(header.format.version, 2);
    assert_eq!(header.format.offset_size, 8);
    assert_eq!(header.variables[0].begin, 123456789);
}

#[test]
fn repeated_dimension_ids_do_not_get_rectangularized() {
    let mut bytes = build_full_header();
    let pos = bytes
        .windows(4)
        .position(|window| window == b"temp")
        .unwrap();
    let dimids = pos + 8;
    bytes[dimids..dimids + 8].copy_from_slice(&[0, 0, 0, 1, 0, 0, 0, 1]);
    let mut parser = HeaderParser::new();
    parser.push(&bytes).unwrap();
    let header = parser.finish(None);
    assert!(header.first_error.is_none());
    assert_eq!(header.variables[1].dimids, vec![1, 1]);
    assert_eq!(header.variables[1].value_bytes, 36);
    assert!(!header.variables[1].record);
    assert_eq!(header.record.size, 0);
}

#[test]
fn exact_begin_offset_is_not_normalized() {
    let bytes = build_full_header();
    let mut first = HeaderParser::new();
    first.push(&bytes).unwrap();
    let parsed = first.finish(None);
    let begin_offset = parsed.variables[1].begin_offset as usize;
    let original_begin = parsed.variables[1].begin;

    let mut changed = bytes.clone();
    changed[begin_offset..begin_offset + 4].copy_from_slice(&777u32.to_be_bytes());
    let mut second = HeaderParser::new();
    second.push(&changed).unwrap();
    let reparsed = second.finish(None);
    assert_ne!(reparsed.variables[1].begin, original_begin);
    assert_eq!(reparsed.variables[1].begin, 777);
    assert_eq!(
        reparsed.variables[1].value_bytes,
        parsed.variables[1].value_bytes
    );
}

#[test]
fn attribute_ranges_stay_with_their_own_variable() {
    let bytes = build_full_header();
    let mut parser = HeaderParser::new();
    parser.push(&bytes).unwrap();
    let header = parser.finish(None);
    let temp_attrs = &header.variables[1].attributes;
    let empty_attrs = &header.variables[2].attributes;
    assert_eq!(temp_attrs.len(), 3);
    assert_eq!(empty_attrs.len(), 1);
    for left in temp_attrs {
        for right in empty_attrs {
            assert!(left.range.end <= right.range.start || right.range.end <= left.range.start);
        }
    }
    assert_eq!(temp_attrs[0].range.start, temp_attrs[0].type_offset - 12);
    assert_eq!(temp_attrs[0].value_range.len(), 6);
    assert_eq!(temp_attrs[0].range.len(), 28);
}

#[test]
fn large_attribute_values_are_skipped_with_bounded_state() {
    let mut out = Vec::new();
    out.extend_from_slice(b"CDF\x01");
    be32(&mut out, 0);
    absent(&mut out);
    be32(&mut out, 12);
    be32(&mut out, 1);
    name(&mut out, "payload");
    be32(&mut out, 2);
    be32(&mut out, 1024 * 1024);
    out.resize(out.len() + 1024 * 1024, b'x');
    while out.len() % 4 != 0 {
        out.push(0);
    }
    absent(&mut out);
    let mut parser = HeaderParser::new();
    assert_eq!(parser.push(&out).unwrap(), PushOutcome::HeaderComplete);
    let peak = parser.peak_state_bytes();
    let header = parser.finish(None);
    assert!(header.first_error.is_none());
    assert_eq!(header.global_attributes[0].length, 1024 * 1024);
    assert_eq!(header.global_attributes[0].value_range.len(), 1024 * 1024);
    assert!(peak < 512 * 1024, "peak state was {peak}");
}

#[test]
fn a_two_hundred_megabyte_tail_does_not_enter_parser_state() {
    let mut out = build_full_header();
    out.resize(200 * 1024 * 1024, 0);
    let mut parser = HeaderParser::new();
    assert_eq!(parser.push(&out).unwrap(), PushOutcome::HeaderComplete);
    assert!(parser.peak_state_bytes() < 512 * 1024);
    let header = parser.finish(Some(out.len() as u64));
    assert!(header.first_error.is_none());
    assert_eq!(header.header_end, build_full_header().len() as u64);
}

#[test]
fn negative_fields_fail_at_the_encoded_value() {
    let mut bytes = build_full_header();
    let dim_length_offset = 24;
    bytes[dim_length_offset..dim_length_offset + 4].copy_from_slice(&0x8000_0001u32.to_be_bytes());
    let mut parser = HeaderParser::new();
    assert!(parser.push(&bytes).is_err());
    let issue = parser.finish(None).first_error.unwrap();
    assert_eq!(issue.offset, dim_length_offset as u64);
    assert_eq!(issue.code, "negative_value");
}

#[test]
fn unknown_dimension_fails_at_the_dimid() {
    let mut bytes = build_full_header();
    let pos = bytes
        .windows(4)
        .position(|window| window == b"temp")
        .unwrap();
    let dimids = pos + 8;
    bytes[dimids..dimids + 4].copy_from_slice(&17u32.to_be_bytes());
    let mut parser = HeaderParser::new();
    assert!(parser.push(&bytes).is_err());
    let issue = parser.finish(None).first_error.unwrap();
    assert_eq!(issue.offset, dimids as u64);
    assert_eq!(issue.code, "unknown_dimension");
}

#[test]
fn conflicting_overlapping_chunks_are_rejected() {
    let bytes = build_full_header();
    let mut parser = HeaderParser::new();
    parser.push(&bytes[..2]).unwrap();
    let mut wrong = bytes[1..6].to_vec();
    wrong[0] ^= 0xff;
    let err = parser.push_at(1, &wrong).unwrap_err();
    assert_eq!(err.issue().code, "chunk_conflict");
    assert_eq!(err.issue().offset, 1);
}

#[test]
fn streaming_record_count_uses_file_length_without_touching_records() {
    let bytes = build_char_record_header(u32::MAX);
    let mut parser = HeaderParser::new();
    parser.push(&bytes).unwrap();
    let header = parser.finish(Some(1006));
    assert!(header.record.streaming);
    assert_eq!(header.numrecs, Some(2));
    assert_eq!(header.record.count, Some(2));
    assert_eq!(header.record.span, Some(6));
    assert_eq!(header.record.size, 3);
}

#[test]
fn arbitrary_inputs_do_not_panic() {
    let mut state = 0x1234_5678u64;
    for length in 0..512 {
        let mut bytes = vec![0u8; length];
        for byte in &mut bytes {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *byte = (state >> 32) as u8;
        }
        let mut parser = HeaderParser::new();
        let _ = parser.push(&bytes);
        let _ = parser.finish(Some(bytes.len() as u64));
    }
}

#[test]
fn empty_definition_has_no_synthetic_record_dimension() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"CDF\x01");
    be32(&mut bytes, 0);
    absent(&mut bytes);
    absent(&mut bytes);
    absent(&mut bytes);
    let mut parser = HeaderParser::new();
    parser.push(&bytes).unwrap();
    let header = parser.finish(None);
    assert!(header.first_error.is_none());
    assert_eq!(header.header_end, 32);
    assert!(header.dimensions.is_empty());
    assert!(header.variables.is_empty());
    assert_eq!(header.record.dimension, None);
    assert_eq!(header.record.count, None);
    assert_eq!(header.record.size, 0);
}
