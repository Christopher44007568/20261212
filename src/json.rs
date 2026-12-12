use crate::model::{
    CardError, CardRecord, ContinuationGroup, DuplicateInfo, HeaderReport, KeywordIdentity, Range,
};

pub fn write_json_string(out: &mut String, text: &str) {
    out.push('"');
    for byte in text.bytes() {
        match byte {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x0c => out.push_str("\\f"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            byte if byte < 0x20 => out.push_str(&format!("\\u{byte:04x}")),
            byte => out.push(byte as char),
        }
    }
    out.push('"');
}

fn write_range(out: &mut String, range: Option<Range>) {
    match range {
        Some(range) => out.push_str(&format!(
            "{{\"start\":{},\"end\":{}}}",
            range.start, range.end
        )),
        None => out.push_str("null"),
    }
}

fn write_error(out: &mut String, error: Option<&CardError>) {
    match error {
        Some(error) => {
            out.push_str("{\"code\":");
            write_json_string(out, &error.code);
            out.push_str(",\"message\":");
            write_json_string(out, &error.message);
            out.push_str(&format!(
                ",\"card_index\":{},\"offset\":{},\"column\":",
                error.card_index, error.offset
            ));
            match error.column {
                Some(column) => out.push_str(&column.to_string()),
                None => out.push_str("null"),
            }
            out.push_str(",\"expected_length\":");
            match error.expected_length {
                Some(length) => out.push_str(&length.to_string()),
                None => out.push_str("null"),
            }
            out.push_str(",\"actual_length\":");
            match error.actual_length {
                Some(length) => out.push_str(&length.to_string()),
                None => out.push_str("null"),
            }
            out.push('}');
        }
        None => out.push_str("null"),
    }
}

pub fn error_to_json(error: Option<&CardError>) -> String {
    let mut out = String::new();
    write_error(&mut out, error);
    out
}

fn write_duplicate(out: &mut String, duplicate: Option<&DuplicateInfo>) {
    match duplicate {
        Some(info) => {
            out.push_str("{\"key\":");
            write_json_string(out, info.key.as_str());
            out.push_str(",\"group_id\":");
            let group_id = format!("{}:card-{:08}", info.key.as_str(), info.first_card_index);
            write_json_string(out, &group_id);
            out.push_str(&format!(
                ",\"occurrence\":{},\"first_card_index\":{},\"first_offset\":{},\"previous_count\":{}",
                info.occurrence, info.first_card_index, info.first_offset, info.previous_count
            ));
            out.push('}');
        }
        None => out.push_str("null"),
    }
}

fn write_value(out: &mut String, record: &CardRecord) {
    use crate::model::Value;
    match &record.value {
        Value::Null => out.push_str("null"),
        Value::Boolean(value) => out.push_str(if *value { "true" } else { "false" }),
        Value::Integer(value) => out.push_str(&value.to_string()),
        Value::Float(value) => {
            if value.is_finite() {
                out.push_str(&format!("{value}"));
            } else {
                out.push_str("null");
            }
        }
        Value::Complex {
            real, imaginary, ..
        } => {
            out.push_str(&format!(
                "{{\"type\":\"complex\",\"real\":{real},\"imaginary\":{imaginary}}}"
            ));
        }
        Value::String(text) | Value::Invalid(text) => write_json_string(out, text),
    }
}

pub fn record_to_json(record: &CardRecord, compact: bool) -> String {
    let _ = compact;
    let mut out = String::with_capacity(512);
    out.push_str("{\"identity\":");
    let identity = format!("card-{:08}", record.card_index);
    write_json_string(&mut out, &identity);
    out.push_str(&format!(
        ",\"card_index\":{},\"offset\":{},\"end\":{},\"card_length\":{}",
        record.card_index, record.offset, record.end, record.card_length
    ));
    out.push_str(",\"kind\":");
    write_json_string(&mut out, record.kind.as_str());
    out.push_str(",\"keyword\":");
    write_json_string(&mut out, record.keyword.as_str());
    out.push_str(",\"keyword_field\":");
    write_json_string(&mut out, &String::from_utf8_lossy(&record.keyword_field));
    out.push_str(",\"keyword_field_range\":");
    write_range(&mut out, Some(record.keyword_field_range));
    out.push_str(",\"keyword_range\":");
    write_range(&mut out, Some(record.keyword_range));
    out.push_str(",\"indicator_offset\":");
    match record.indicator_offset {
        Some(offset) => out.push_str(&offset.to_string()),
        None => out.push_str("null"),
    }
    out.push_str(",\"value_type\":");
    write_json_string(&mut out, record.value_type.as_str());
    out.push_str(",\"value\":");
    write_value(&mut out, record);
    out.push_str(",\"value_field_range\":");
    write_range(&mut out, record.value_field_range);
    out.push_str(",\"value_range\":");
    write_range(&mut out, record.value_range);
    out.push_str(",\"comment\":");
    match &record.comment {
        Some(comment) => write_json_string(&mut out, comment),
        None => out.push_str("null"),
    }
    out.push_str(",\"comment_text_range\":");
    write_range(&mut out, record.comment_text_range);
    out.push_str(",\"comment_field_range\":");
    write_range(&mut out, record.comment_field_range);
    out.push_str(",\"comment_separator_offset\":");
    match record.comment_separator_offset {
        Some(offset) => out.push_str(&offset.to_string()),
        None => out.push_str("null"),
    }
    out.push_str(",\"continuation\":");
    match &record.continuation {
        Some(info) => {
            out.push_str("{\"group_id\":");
            write_json_string(&mut out, &info.group_id);
            out.push_str(&format!(
                ",\"target_card_index\":{},\"target_identity\":",
                info.target_card_index
            ));
            let target_identity = format!("card-{:08}", info.target_card_index);
            write_json_string(&mut out, &target_identity);
            out.push_str(",\"target_keyword\":");
            write_json_string(&mut out, info.target_keyword.as_str());
            out.push_str(&format!(
                ",\"sequence\":{},\"attached\":{}",
                info.sequence, info.attached
            ));
            out.push('}');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"duplicate\":");
    write_duplicate(&mut out, record.duplicate.as_ref());
    out.push_str(",\"error\":");
    write_error(&mut out, record.error.as_ref());
    out.push_str(",\"flags\":[");
    for (index, flag) in record.flags.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write_json_string(&mut out, flag);
    }
    out.push_str("]}");
    out
}

fn write_keyword(out: &mut String, keyword: &KeywordIdentity) {
    out.push_str("{\"key\":");
    write_json_string(out, keyword.key.as_str());
    out.push_str(",\"group_id\":");
    let group_id = format!(
        "{}:card-{:08}",
        keyword.key.as_str(),
        keyword.first_card_index
    );
    write_json_string(out, &group_id);
    out.push_str(&format!(
        ",\"first_card_index\":{},\"first_offset\":{},\"occurrence_count\":{},\"latest_card_index\":{},\"latest_offset\":{},\"duplicate\":{},\"type_changes\":{},\"card_indices\":[",
        keyword.first_card_index,
        keyword.first_offset,
        keyword.occurrence_count,
        keyword.latest_card_index,
        keyword.latest_offset,
        keyword.duplicate,
        keyword.type_changes
    ));
    for (index, value) in keyword.card_indices.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&value.to_string());
    }
    out.push_str("],\"offsets\":[");
    for (index, value) in keyword.offsets.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&value.to_string());
    }
    out.push_str("],\"value_types\":[");
    for (index, value) in keyword.value_types.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write_json_string(out, value.as_str());
    }
    out.push_str("]}");
}

fn write_continuation_group(out: &mut String, group: &ContinuationGroup) {
    out.push_str("{\"group_id\":");
    write_json_string(out, &group.group_id);
    out.push_str(",\"keyword\":");
    write_json_string(out, group.keyword.as_str());
    out.push_str(&format!(
        ",\"target_card_index\":{},\"target_offset\":{},\"complete\":{},\"continuation_card_indices\":[",
        group.target_card_index, group.target_offset, group.complete
    ));
    for (index, value) in group.continuation_card_indices.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&value.to_string());
    }
    out.push_str("],\"continuation_offsets\":[");
    for (index, value) in group.continuation_offsets.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&value.to_string());
    }
    out.push_str("],\"fragments\":[");
    for (index, fragment) in group.fragments.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write_json_string(out, fragment);
    }
    out.push_str("],\"merged_text\":");
    write_json_string(out, &group.merged_text);
    out.push('}');
}

pub fn report_to_json(report: &HeaderReport, compact: bool) -> String {
    let _ = compact;
    let mut out = String::with_capacity(4096);
    out.push_str("{\"ok\":");
    out.push_str(if report.ok { "true" } else { "false" });
    out.push_str(",\"stats\":{");
    out.push_str(&format!(
        "\"bytes_seen\":{},\"complete_cards\":{},\"keyword_count\":{},\"duplicate_keyword_count\":{},\"continuation_groups\":{},\"continuation_cards\":{},\"diagnostic_count\":{},\"peak_retained_bytes\":{}",
        report.stats.bytes_seen,
        report.stats.complete_cards,
        report.stats.keyword_count,
        report.stats.duplicate_keyword_count,
        report.stats.continuation_groups,
        report.stats.continuation_cards,
        report.stats.diagnostic_count,
        report.stats.peak_retained_bytes
    ));
    out.push_str("},\"first_bad_card\":");
    write_error(&mut out, report.first_bad_card.as_ref());
    out.push_str(",\"truncated_tail\":");
    write_error(&mut out, report.truncated_tail.as_ref());
    out.push_str(&format!(
        ",\"end_card_index\":{},\"header_end_offset\":",
        report
            .end_card_index
            .map(|value| value.to_string())
            .unwrap_or_else(|| "null".into())
    ));
    match report.header_end_offset {
        Some(offset) => out.push_str(&offset.to_string()),
        None => out.push_str("null"),
    }
    out.push_str(",\"keywords\":[");
    for (index, keyword) in report.keywords.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write_keyword(&mut out, keyword);
    }
    out.push_str("],\"continuations\":[");
    for (index, group) in report.continuations.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write_continuation_group(&mut out, group);
    }
    out.push_str("],\"errors\":[");
    for (index, error) in report.errors.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write_error(&mut out, Some(error));
    }
    out.push_str("],\"cards\":[");
    for (index, card) in report.cards.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&record_to_json(card, true));
    }
    out.push_str("]}");
    out
}
