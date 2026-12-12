use crate::model::{CardError, CardKind, CardRecord, KeywordId, Range, Value, ValueType};

pub const CARD_LEN: usize = 80;
pub const BLOCK_LEN: usize = 2880;

pub fn lossy_ascii(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn fixed_keyword_field(card: &[u8; CARD_LEN]) -> [u8; 8] {
    let mut field = [0u8; 8];
    field.copy_from_slice(&card[0..8]);
    field
}

pub fn trim_spaces(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|byte| *byte != b' ')
        .unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|byte| *byte != b' ')
        .map(|index| index + 1)
        .unwrap_or(start);
    &bytes[start..end]
}

fn absolute_range(base: u64, local_start: usize, local_end: usize) -> Range {
    Range::new(base + local_start as u64, base + local_end as u64)
}

fn error(
    code: &str,
    message: impl Into<String>,
    card_index: u64,
    offset: u64,
    column: Option<u32>,
    actual_length: Option<usize>,
) -> CardError {
    CardError {
        code: code.to_owned(),
        message: message.into(),
        card_index,
        offset,
        column,
        expected_length: Some(CARD_LEN),
        actual_length,
    }
}

fn valid_keyword(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && bytes.iter().all(|byte| {
            byte.is_ascii_alphabetic() || byte.is_ascii_digit() || *byte == b'_' || *byte == b'-'
        })
}

fn parse_quoted_string(token: &[u8]) -> Result<String, String> {
    if token.len() < 2 || token[0] != b'\'' || token[token.len() - 1] != b'\'' {
        return Err("string must be enclosed in single quotes".into());
    }
    let inner = &token[1..token.len() - 1];
    let mut decoded = Vec::with_capacity(inner.len());
    let mut index = 0;
    while index < inner.len() {
        if inner[index] == b'\'' {
            if index + 1 < inner.len() && inner[index + 1] == b'\'' {
                decoded.push(b'\'');
                index += 2;
            } else {
                return Err("unescaped single quote in string".into());
            }
        } else {
            decoded.push(inner[index]);
            index += 1;
        }
    }
    Ok(String::from_utf8_lossy(&decoded).into_owned())
}

fn is_integer_token(token: &[u8]) -> bool {
    let digits = if matches!(token.first(), Some(b'+' | b'-')) {
        &token[1..]
    } else {
        token
    };
    !digits.is_empty() && digits.iter().all(u8::is_ascii_digit)
}

fn is_float_token(token: &[u8]) -> bool {
    let bytes = token;
    let mut index = 0;
    if matches!(bytes.first(), Some(b'+' | b'-')) {
        index = 1;
    }
    let mantissa_start = index;
    let mut saw_digit = false;
    while index < bytes.len() && bytes[index].is_ascii_digit() {
        saw_digit = true;
        index += 1;
    }
    if index < bytes.len() && bytes[index] == b'.' {
        index += 1;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            saw_digit = true;
            index += 1;
        }
    }
    if !saw_digit || index == mantissa_start {
        return false;
    }
    if index < bytes.len() && matches!(bytes[index], b'e' | b'E' | b'd' | b'D') {
        index += 1;
        if matches!(bytes.get(index), Some(b'+' | b'-')) {
            index += 1;
        }
        let exponent_start = index;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        if index == exponent_start {
            return false;
        }
    }
    index == bytes.len()
}

fn parse_number(token: &[u8]) -> Result<(ValueType, Value), String> {
    let text = lossy_ascii(token);
    if is_integer_token(token) {
        match text.parse::<i128>() {
            Ok(number) => Ok((ValueType::Integer, Value::Integer(number))),
            Err(_) => Err("integer is outside supported range".into()),
        }
    } else if is_float_token(token) {
        text.parse::<f64>()
            .map(|number| (ValueType::Float, Value::Float(number)))
            .map_err(|_| "invalid floating-point number".into())
    } else {
        Err("invalid numeric literal".into())
    }
}

fn parse_value_token(token: &[u8]) -> (ValueType, Value, Option<CardError>) {
    if token.is_empty() {
        return (ValueType::Null, Value::Null, None);
    }
    let upper = lossy_ascii(token).to_ascii_uppercase();
    if matches!(upper.as_str(), "T" | "F" | "TRUE" | "FALSE" | ".T." | ".F.") {
        let boolean = matches!(upper.as_str(), "T" | "TRUE" | ".T.");
        return (ValueType::Boolean, Value::Boolean(boolean), None);
    }
    if token[0] == b'\'' {
        return match parse_quoted_string(token) {
            Ok(text) => (ValueType::String, Value::String(text), None),
            Err(message) => (
                ValueType::Invalid,
                Value::Invalid(lossy_ascii(token)),
                Some(error(
                    "unterminated_string",
                    message,
                    0,
                    0,
                    None,
                    Some(token.len()),
                )),
            ),
        };
    }
    if token[0] == b'(' && token.last() == Some(&b')') {
        let inside = &token[1..token.len() - 1];
        let parts: Vec<&[u8]> = inside.split(|byte| *byte == b',').collect();
        if parts.len() == 2 {
            let real_token = trim_spaces(parts[0]);
            let imaginary_token = trim_spaces(parts[1]);
            let as_f64 = |value: &Value| match value {
                Value::Integer(value) => Some(*value as f64),
                Value::Float(value) => Some(*value),
                _ => None,
            };
            if let (Ok((_, real_value)), Ok((_, imaginary_value))) =
                (parse_number(real_token), parse_number(imaginary_token))
            {
                if let (Some(real), Some(imaginary)) =
                    (as_f64(&real_value), as_f64(&imaginary_value))
                {
                    return (ValueType::Complex, Value::Complex { real, imaginary }, None);
                }
            }
        }
    }
    match parse_number(token) {
        Ok((value_type, value)) => (value_type, value, None),
        Err(message) => (
            ValueType::Invalid,
            Value::Invalid(lossy_ascii(token)),
            Some(error(
                "bad_numeric",
                message,
                0,
                0,
                Some(1),
                Some(token.len()),
            )),
        ),
    }
}

fn trimmed_span(bytes: &[u8]) -> (usize, usize) {
    let start = bytes
        .iter()
        .position(|byte| *byte != b' ')
        .unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|byte| *byte != b' ')
        .map(|index| index + 1)
        .unwrap_or(start);
    (start, end)
}

fn annotation_record(
    card: &[u8; CARD_LEN],
    offset: u64,
    card_index: u64,
    kind: CardKind,
    keyword: &str,
) -> CardRecord {
    let region = &card[8..CARD_LEN];
    let (local_start, local_end) = trimmed_span(region);
    let text = lossy_ascii(&region[local_start..local_end]);
    let is_continue = kind == CardKind::Continue;
    CardRecord {
        card_index,
        offset,
        end: offset + CARD_LEN as u64,
        card_length: CARD_LEN,
        kind,
        keyword: KeywordId::from_text(keyword),
        keyword_field: fixed_keyword_field(card),
        keyword_field_range: Range::new(offset, offset + 8),
        keyword_range: Range::new(offset, offset + 8),
        indicator_offset: None,
        value_type: if is_continue {
            ValueType::String
        } else {
            ValueType::Comment
        },
        value: if is_continue {
            Value::String(text.clone())
        } else {
            Value::Null
        },
        value_field_range: if is_continue {
            Some(Range::new(offset + 8, offset + CARD_LEN as u64))
        } else {
            None
        },
        value_range: if is_continue && !text.is_empty() {
            Some(Range::new(
                offset + 8 + local_start as u64,
                offset + 8 + local_end as u64,
            ))
        } else {
            None
        },
        comment: if is_continue { None } else { Some(text) },
        comment_text_range: if !is_continue && local_end > local_start {
            Some(Range::new(
                offset + 8 + local_start as u64,
                offset + 8 + local_end as u64,
            ))
        } else {
            None
        },
        comment_field_range: if is_continue {
            None
        } else {
            Some(Range::new(offset + 8, offset + CARD_LEN as u64))
        },
        comment_separator_offset: None,
        continuation: None,
        duplicate: None,
        error: None,
        flags: Vec::new(),
    }
}

fn base_value_record(
    card: &[u8; CARD_LEN],
    offset: u64,
    card_index: u64,
    keyword: &str,
) -> CardRecord {
    CardRecord {
        card_index,
        offset,
        end: offset + CARD_LEN as u64,
        card_length: CARD_LEN,
        kind: CardKind::Value,
        keyword: KeywordId::from_text(keyword),
        keyword_field: fixed_keyword_field(card),
        keyword_field_range: Range::new(offset, offset + 8),
        keyword_range: Range::new(offset, offset + 8),
        indicator_offset: None,
        value_type: ValueType::Null,
        value: Value::Null,
        value_field_range: None,
        value_range: None,
        comment: None,
        comment_text_range: None,
        comment_field_range: None,
        comment_separator_offset: None,
        continuation: None,
        duplicate: None,
        error: None,
        flags: Vec::new(),
    }
}

pub fn parse_card(card: &[u8; CARD_LEN], offset: u64, card_index: u64) -> CardRecord {
    if card.iter().all(|byte| matches!(byte, b' ' | 0)) {
        return CardRecord {
            card_index,
            offset,
            end: offset + CARD_LEN as u64,
            card_length: CARD_LEN,
            kind: CardKind::Padding,
            keyword: KeywordId::empty(),
            keyword_field: fixed_keyword_field(card),
            keyword_field_range: Range::new(offset, offset + 8),
            keyword_range: Range::new(offset, offset + 8),
            indicator_offset: None,
            value_type: ValueType::Null,
            value: Value::Null,
            value_field_range: None,
            value_range: None,
            comment: None,
            comment_text_range: None,
            comment_field_range: None,
            comment_separator_offset: None,
            continuation: None,
            duplicate: None,
            error: None,
            flags: vec!["padding"],
        };
    }

    let field = &card[0..8];
    let (kw_start, kw_end) = trimmed_span(field);
    let keyword_bytes = &field[kw_start..kw_end];
    let keyword = lossy_ascii(keyword_bytes).to_ascii_uppercase();
    let mut record = base_value_record(card, offset, card_index, &keyword);
    record.keyword_range = absolute_range(offset, kw_start, kw_end);

    if !valid_keyword(keyword_bytes) {
        record.kind = CardKind::Bad;
        record.error = Some(error(
            "invalid_keyword",
            "keyword must contain only ASCII letters, digits, '_' or '-'",
            card_index,
            offset,
            Some((kw_start as u32) + 1),
            Some(CARD_LEN),
        ));
        return record;
    }

    if card[8] != b'=' {
        match keyword.as_str() {
            "COMMENT" => {
                return annotation_record(card, offset, card_index, CardKind::Comment, &keyword);
            }
            "HISTORY" => {
                let mut history =
                    annotation_record(card, offset, card_index, CardKind::History, &keyword);
                history.flags.push("history");
                return history;
            }
            "CONTINUE" => {
                return parse_continue_record(card, offset, card_index, &keyword);
            }
            "END" => {
                let mut end = annotation_record(card, offset, card_index, CardKind::End, &keyword);
                end.value_type = ValueType::Null;
                end.value = Value::Null;
                end.comment = None;
                end.comment_text_range = None;
                end.comment_field_range = None;
                end.flags.push("end_marker");
                return end;
            }
            _ => {
                let mut text_card =
                    annotation_record(card, offset, card_index, CardKind::Bad, &keyword);
                text_card.error = Some(error(
                    "missing_value_indicator",
                    "expected '=' in column 9 for a keyword card",
                    card_index,
                    offset,
                    Some(9),
                    Some(CARD_LEN),
                ));
                return text_card;
            }
        }
    }

    parse_value_card(card, offset, card_index, record)
}

fn parse_continue_record(
    card: &[u8; CARD_LEN],
    offset: u64,
    card_index: u64,
    keyword: &str,
) -> CardRecord {
    let mut record = annotation_record(card, offset, card_index, CardKind::Continue, keyword);
    let payload = trim_spaces(&card[8..CARD_LEN]);
    if payload.is_empty() {
        record.error = Some(error(
            "empty_continuation",
            "CONTINUE card has no fragment",
            card_index,
            offset,
            Some(11),
            Some(CARD_LEN),
        ));
        record.kind = CardKind::Bad;
        return record;
    }

    if payload[0] == b'\'' {
        let (value_type, value, parse_error) = parse_value_token(payload);
        record.value_type = value_type;
        record.value = value;
        if let Some(mut diagnostic) = parse_error {
            diagnostic.card_index = card_index;
            diagnostic.offset = offset;
            diagnostic.column = Some(9);
            record.error = Some(diagnostic);
            record.kind = CardKind::Bad;
        }
    } else {
        record.value_type = ValueType::String;
        record.value = Value::String(lossy_ascii(payload));
    }
    record
}

fn parse_value_card(
    card: &[u8; CARD_LEN],
    offset: u64,
    card_index: u64,
    mut record: CardRecord,
) -> CardRecord {
    record.indicator_offset = Some(offset + 8);
    record.comment = None;
    record.comment_text_range = None;
    record.comment_field_range = None;
    record.comment_separator_offset = None;
    let value_start = if card[9] == b' ' { 10 } else { 9 };
    if card[9] != b' ' {
        record.flags.push("nonstandard_value_spacing");
    }

    let mut inside_quote = false;
    let mut slash_local: Option<usize> = None;
    for (local, byte) in card.iter().enumerate().skip(value_start) {
        match *byte {
            b'\'' => inside_quote = !inside_quote,
            b'/' if !inside_quote => {
                slash_local = Some(local);
                break;
            }
            _ => {}
        }
    }

    let value_end = slash_local.unwrap_or(CARD_LEN);
    record.value_field_range = Some(Range::new(
        offset + value_start as u64,
        offset + value_end as u64,
    ));

    if let Some(slash) = slash_local {
        record.comment_separator_offset = Some(offset + slash as u64);
        record.comment_field_range = Some(Range::new(
            offset + slash as u64 + 1,
            offset + CARD_LEN as u64,
        ));
        let comment_region = &card[slash + 1..CARD_LEN];
        let (comment_start, comment_end) = trimmed_span(comment_region);
        if comment_end > comment_start {
            record.comment = Some(lossy_ascii(&comment_region[comment_start..comment_end]));
            record.comment_text_range = Some(Range::new(
                offset + (slash + 1 + comment_start) as u64,
                offset + (slash + 1 + comment_end) as u64,
            ));
        }
    }

    let value_bytes = &card[value_start..value_end];
    let (token_start, token_end) = trimmed_span(value_bytes);
    let token = &value_bytes[token_start..token_end];
    record.value_range = if token.is_empty() {
        None
    } else {
        Some(Range::new(
            offset + (value_start + token_start) as u64,
            offset + (value_start + token_end) as u64,
        ))
    };

    let (value_type, value, mut parse_error) = parse_value_token(token);
    record.value_type = value_type;
    record.value = value;
    if let Some(diagnostic) = parse_error.take() {
        record.error = Some(CardError {
            card_index,
            offset,
            column: Some((value_start + token_start) as u32 + 1),
            expected_length: Some(CARD_LEN),
            actual_length: Some(token.len()),
            ..diagnostic
        });
        record.kind = CardKind::Bad;
    } else if record.keyword == "END" {
        record.kind = CardKind::End;
        record.flags.push("end_marker");
    } else {
        record.kind = CardKind::Value;
    }
    record
}
