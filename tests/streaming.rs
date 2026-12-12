use fitshead::{parse_header, report_to_json, HeaderParser, Value, ValueType};

fn value_card(keyword: &str, value: &str, comment: Option<&str>) -> Vec<u8> {
    let mut text = match comment {
        Some(comment) => format!("{keyword:<8}= {value:<20} / {comment}"),
        None => format!("{keyword:<8}= {value}"),
    };
    text.truncate(80);
    let mut card = vec![b' '; 80];
    card[..text.len()].copy_from_slice(text.as_bytes());
    card
}

fn text_card(keyword: &str, body: &str) -> Vec<u8> {
    let mut text = format!("{keyword:<8}{body}");
    text.truncate(80);
    let mut card = vec![b' '; 80];
    card[..text.len()].copy_from_slice(text.as_bytes());
    card
}

fn rich_header() -> Vec<u8> {
    let cards = vec![
        value_card("SIMPLE", "T", Some("FITS standard")),
        value_card("BITPIX", "8", Some("byte pixels")),
        value_card("NAXIS", "0", Some("zero dimensions")),
        value_card("EMPTY", "", Some("explicit null")),
        value_card("BOOLT", "T", Some("true")),
        value_card("BOOLF", "F", Some("false")),
        value_card("BADNUM", "12.3.4", Some("digits in comment 999")),
        value_card("AFTERBAD", "42", Some("next legal card")),
        value_card("LONGSTR", "'alpha &'", Some("start continuation")),
        text_card("CONTINUE", "  'beta &'"),
        text_card("CONTINUE", "  'gamma'"),
        value_card("DUPKEY", "1", Some("first confirmed value")),
        value_card("DUPKEY", "2.5", Some("duplicate changed type")),
        text_card("COMMENT", "comment numbers 123 456"),
        value_card("URL", "'https://example/a/b'", Some("slash in quote 789")),
        value_card("NUM", "7", None),
        text_card("CONTINUE", "orphan fragment"),
        value_card("END", "", Some("end")),
    ];
    cards.concat()
}

fn parse_every_byte(data: &[u8]) -> fitshead::HeaderReport {
    let mut parser = HeaderParser::new();
    let mut cards = Vec::new();
    for byte in data {
        parser.push_into(std::slice::from_ref(byte), &mut cards);
    }
    parser.finish(cards)
}

#[test]
fn parses_core_values_comments_and_diagnostics() {
    let report = parse_header(&rich_header());
    assert!(!report.ok);
    assert_eq!(report.stats.complete_cards, 18);
    assert_eq!(report.first_bad_card.as_ref().unwrap().code, "bad_numeric");
    assert_eq!(report.first_bad_card.as_ref().unwrap().card_index, 6);
    assert_eq!(report.first_bad_card.as_ref().unwrap().offset, 6 * 80);

    let by_key = |key: &str| {
        report
            .cards
            .iter()
            .find(|card| card.keyword == key && card.kind == fitshead::CardKind::Value)
            .unwrap()
    };
    assert_eq!(by_key("SIMPLE").value_type, ValueType::Boolean);
    assert_eq!(by_key("SIMPLE").value, Value::Boolean(true));
    assert_eq!(by_key("EMPTY").value_type, ValueType::Null);
    assert_eq!(by_key("EMPTY").value, Value::Null);
    assert_eq!(by_key("BOOLF").value, Value::Boolean(false));
    assert_eq!(by_key("BITPIX").value_type, ValueType::Integer);
    assert_eq!(by_key("BITPIX").value, Value::Integer(8));
    assert_eq!(by_key("AFTERBAD").value, Value::Integer(42));

    let bad = &report.cards[6];
    assert_eq!(bad.kind, fitshead::CardKind::Bad);
    assert_eq!(bad.value_type, ValueType::Invalid);
    assert_eq!(bad.comment.as_deref(), Some("digits in comment 999"));
    assert!(bad.value_range.is_some());

    let comment_card = &report.cards[13];
    assert_eq!(comment_card.kind, fitshead::CardKind::Comment);
    assert_eq!(
        comment_card.comment.as_deref(),
        Some("comment numbers 123 456")
    );

    let url = by_key("URL");
    assert_eq!(url.comment.as_deref(), Some("slash in quote 789"));
    assert_eq!(url.value, Value::String("https://example/a/b".into()));
}

#[test]
fn continuation_is_attributed_to_open_string_keyword() {
    let report = parse_header(&rich_header());
    assert_eq!(report.continuations.len(), 1);
    let group = &report.continuations[0];
    assert_eq!(group.keyword, "LONGSTR");
    assert_eq!(group.target_card_index, 8);
    assert_eq!(group.continuation_card_indices, vec![9, 10]);
    assert_eq!(group.merged_text, "alpha beta gamma");
    assert!(group.complete);

    let first_continue = &report.cards[9];
    let attribution = first_continue.continuation.as_ref().unwrap();
    assert!(attribution.attached);
    assert_eq!(attribution.target_card_index, 8);
    assert_eq!(attribution.sequence, 1);
    assert_eq!(report.cards[10].continuation.as_ref().unwrap().sequence, 2);

    let orphan = &report.cards[16];
    assert_eq!(orphan.kind, fitshead::CardKind::Bad);
    assert_eq!(orphan.error.as_ref().unwrap().code, "orphan_continue");
    assert!(orphan.continuation.is_none());
    assert_eq!(report.cards[17].keyword, "END");
}

#[test]
fn duplicate_keywords_keep_every_identity_and_do_not_overwrite() {
    let report = parse_header(&rich_header());
    let first = &report.cards[11];
    let second = &report.cards[12];
    assert!(first.duplicate.is_none());
    let duplicate = second.duplicate.as_ref().unwrap();
    assert_eq!(duplicate.key, "DUPKEY");
    assert_eq!(duplicate.occurrence, 2);
    assert_eq!(duplicate.first_card_index, 11);
    assert_eq!(duplicate.previous_count, 1);
    assert_eq!(first.value, Value::Integer(1));
    assert_eq!(second.value, Value::Float(2.5));

    let identity = report
        .keywords
        .iter()
        .find(|item| item.key == "DUPKEY")
        .unwrap();
    assert!(identity.duplicate);
    assert!(identity.type_changes);
    assert_eq!(identity.card_indices, vec![11, 12]);
    assert_eq!(
        identity.value_types,
        vec![ValueType::Integer, ValueType::Float]
    );
    assert_eq!(identity.latest_card_index, 12);
}

#[test]
fn truncated_tail_reports_position_without_losing_prefix() {
    let mut data = rich_header();
    let prefix_len = data.len();
    data.extend_from_slice(b"TAILKEY = 12");
    let report = parse_header(&data);
    let tail = report.truncated_tail.as_ref().unwrap();
    assert_eq!(tail.code, "truncated_tail_card");
    assert_eq!(tail.card_index, 18);
    assert_eq!(tail.offset, prefix_len as u64);
    assert_eq!(tail.actual_length, Some(12));
    assert_eq!(report.cards.len(), 19);
    assert_eq!(report.cards[17].keyword, "END");
    assert_eq!(report.first_bad_card.as_ref().unwrap().card_index, 6);
}

#[test]
fn empty_and_blank_headers_are_deterministic() {
    let empty = parse_header(b"");
    assert!(empty.ok);
    assert!(empty.cards.is_empty());
    assert_eq!(empty.stats.bytes_seen, 0);
    assert!(report_to_json(&empty, true).contains("\"ok\":true"));

    let blank = parse_header(&[b' '; 2880]);
    assert!(blank.ok);
    assert_eq!(blank.cards.len(), 36);
    assert!(blank
        .cards
        .iter()
        .all(|card| card.kind == fitshead::CardKind::Padding));
}

fn parse_fixed_chunks(data: &[u8], chunk_size: usize) -> fitshead::HeaderReport {
    let mut parser = HeaderParser::new();
    let mut cards = Vec::new();
    let mut offset = 0;
    while offset < data.len() {
        let end = (offset + chunk_size).min(data.len());
        parser.push_into(&data[offset..end], &mut cards);
        offset = end;
    }
    parser.finish(cards)
}

fn parse_irregular_chunks(data: &[u8], seed: u64) -> fitshead::HeaderReport {
    let mut parser = HeaderParser::new();
    let mut cards = Vec::new();
    let mut offset = 0;
    let mut state = seed;
    while offset < data.len() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let size = 1 + (state % 97) as usize;
        let end = (offset + size).min(data.len());
        parser.push_into(&data[offset..end], &mut cards);
        offset = end;
    }
    parser.finish(cards)
}

#[test]
fn every_split_and_many_chunk_shapes_match_whole_header() {
    let rich = rich_header();
    let whole = parse_header(&rich);

    for split in 0..=rich.len() {
        let mut parser = HeaderParser::new();
        let mut cards = Vec::new();
        parser.push_into(&rich[..split], &mut cards);
        parser.push_into(&rich[split..], &mut cards);
        let streamed = parser.finish(cards);
        assert_eq!(streamed, whole, "two-way split at byte {split}");
        assert_eq!(
            report_to_json(&streamed, true),
            report_to_json(&whole, true),
            "JSON mismatch at split {split}"
        );
    }

    assert_eq!(parse_every_byte(&rich), whole);
    for size in [
        1usize, 2, 3, 7, 8, 16, 31, 79, 80, 81, 100, 2880, 4096, 65536,
    ] {
        assert_eq!(parse_fixed_chunks(&rich, size), whole, "fixed chunk {size}");
    }
    for seed in [1u64, 42, 123456789, u64::MAX] {
        assert_eq!(
            parse_irregular_chunks(&rich, seed),
            whole,
            "irregular seed {seed}"
        );
    }

    let mut truncated = rich.clone();
    truncated.extend_from_slice(b"TAILKEY = 12");
    let truncated_whole = parse_header(&truncated);
    for split in [
        0,
        1,
        10,
        79,
        80,
        81,
        rich.len() - 1,
        rich.len(),
        rich.len() + 5,
        truncated.len(),
    ] {
        let split = split.min(truncated.len());
        let mut parser = HeaderParser::new();
        let mut cards = Vec::new();
        parser.push_into(&truncated[..split], &mut cards);
        parser.push_into(&truncated[split..], &mut cards);
        assert_eq!(
            parser.finish(cards),
            truncated_whole,
            "truncated split {split}"
        );
    }
    assert_eq!(parse_every_byte(&truncated), truncated_whole);
}

#[test]
fn same_keyword_table_but_type_or_range_change_is_visible() {
    let integer_card = value_card("SAMEKEY", "100", None);
    let float_card = value_card("SAMEKEY", "100.0", None);
    let integer_report = parse_header(&integer_card);
    let float_report = parse_header(&float_card);

    assert_eq!(
        integer_report.cards[0].keyword,
        float_report.cards[0].keyword
    );
    assert_ne!(
        integer_report.cards[0].value_type,
        float_report.cards[0].value_type
    );
    assert_ne!(
        integer_report.cards[0].value_range,
        float_report.cards[0].value_range
    );
    assert_ne!(
        report_to_json(&integer_report, true),
        report_to_json(&float_report, true)
    );

    let shifted_comment = value_card("SAMEKEY", "100", Some("x"));
    let comment_report = parse_header(&shifted_comment);
    assert_ne!(
        integer_report.cards[0].comment_text_range,
        comment_report.cards[0].comment_text_range
    );
}

#[test]
fn rich_header_working_state_is_below_256_kib() {
    let report = parse_header(&rich_header());
    assert!(report.stats.peak_retained_bytes < 256 * 1024);
}
