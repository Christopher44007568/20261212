use crate::model::{ByteRange, NameInfo, PointerHop, Question, ResourceRecord};

pub fn hex_lower(bytes: &[u8]) -> String {
    const TABLE: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(TABLE[(byte >> 4) as usize] as char);
        output.push(TABLE[(byte & 0x0f) as usize] as char);
    }
    output
}

pub fn json_string(value: &str) -> String {
    let mut output = String::with_capacity(value.len() + 2);
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{08}' => output.push_str("\\b"),
            '\u{0c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                output.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => output.push(c),
        }
    }
    output.push('"');
    output
}

pub fn range_json(range: ByteRange) -> String {
    format!("[{},{}]", range.start, range.end)
}

pub fn shifted_range_json(range: ByteRange, base: usize) -> String {
    range_json(range.shifted(base))
}

pub fn pointer_path_json(path: &[PointerHop], base: usize) -> String {
    let mut output = String::from("[");
    for (index, hop) in path.iter().enumerate() {
        if index > 0 {
            output.push(',');
        }
        output.push_str(&format!(
            r#"{{"offset":{},"target":{},"absolute_offset":{},"absolute_target":{}}}"#,
            hop.offset,
            hop.target,
            base + hop.offset,
            base + hop.target
        ));
    }
    output.push(']');
    output
}

pub fn name_json(name: &NameInfo, base: usize) -> String {
    let labels = name
        .labels
        .iter()
        .map(|label| json_string(&label.iter().map(|&byte| byte as char).collect::<String>()))
        .collect::<Vec<_>>()
        .join(",");
    let labels_hex = name
        .labels
        .iter()
        .map(|label| json_string(&hex_lower(label)))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        r#"{{"name":{},"labels":[{}],"labels_hex":[{}],"compressed":{},"pointer_path":{},"message_range":{},"raw_range":{}}}"#,
        json_string(&name.display_name()),
        labels,
        labels_hex,
        name.compressed,
        pointer_path_json(&name.pointer_path, base),
        range_json(name.wire_range),
        shifted_range_json(name.wire_range, base)
    )
}

pub fn question_json(question: &Question, base: usize, ordinal: usize) -> String {
    let name = name_json(&question.name, base);
    format!(
        r#"{{"ordinal":{},"name":{name},"qtype":{},"qtype_name":{},"qclass":{},"message_range":{},"raw_range":{}}}"#,
        ordinal,
        question.qtype,
        json_string(crate::model::type_name(question.qtype)),
        question.qclass,
        range_json(question.range),
        shifted_range_json(question.range, base)
    )
}

pub fn record_json(record: &ResourceRecord, base: usize, ordinal: usize) -> String {
    let name = name_json(&record.name, base);
    let txt = record
        .data
        .txt_chunks
        .iter()
        .map(|chunk| {
            format!(
                r#"{{"message_range":{},"raw_range":{},"hex":{},"text":{}}}"#,
                range_json(chunk.range),
                shifted_range_json(chunk.range, base),
                json_string(&hex_lower(&chunk.bytes)),
                json_string(
                    &chunk
                        .bytes
                        .iter()
                        .map(|&byte| byte as char)
                        .collect::<String>()
                )
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    let rdata_name = match &record.data.name {
        Some(rdata_name) => format!(
            r#","rdata_name":{{"message_range":{},"raw_range":{},"name":{}}}"#,
            range_json(rdata_name.range),
            shifted_range_json(rdata_name.range, base),
            name_json(&rdata_name.name, base)
        ),
        None => String::new(),
    };

    format!(
        r#"{{"global_index":{},"ordinal":{},"section_ordinal":{},"section":{},"name":{name},"type":{},"type_name":{},"class":{},"ttl":{},"rdlength":{},"message_range":{},"raw_range":{},"name_message_range":{},"name_raw_range":{},"rdata_message_range":{},"rdata_raw_range":{},"rdata_hex":{},"txt_chunks":[{}]{rdata_name}}}"#,
        ordinal,
        record.ordinal,
        record.ordinal,
        json_string(record.section.as_str()),
        record.rtype,
        json_string(crate::model::type_name(record.rtype)),
        record.rclass,
        record.ttl,
        record.rdlength,
        range_json(record.range),
        shifted_range_json(record.range, base),
        range_json(record.name_range),
        shifted_range_json(record.name_range, base),
        range_json(record.rdata_range),
        shifted_range_json(record.rdata_range, base),
        json_string(&hex_lower(&record.data.raw)),
        txt
    )
}
