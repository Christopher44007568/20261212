use crate::json::{json_string, pointer_path_json, question_json, record_json};
use crate::model::{ErrorKind, FrameReport, ParseError};

pub fn error_code(kind: &ErrorKind) -> &'static str {
    match kind {
        ErrorKind::HeaderTruncated { .. } => "header_truncated",
        ErrorKind::CountMismatch { .. } => "count_mismatch",
        ErrorKind::NameTruncated { .. } => "name_truncated",
        ErrorKind::LabelTooLong { .. } => "label_too_long",
        ErrorKind::ReservedLabelTag { .. } => "reserved_label_tag",
        ErrorKind::PointerOutOfBounds { .. } => "pointer_out_of_bounds",
        ErrorKind::PointerCycle { .. } => "pointer_cycle",
        ErrorKind::QuestionHeaderTruncated { .. } => "question_header_truncated",
        ErrorKind::RecordHeaderTruncated { .. } => "record_header_truncated",
        ErrorKind::RdataOverrun { .. } => "rdata_overrun",
        ErrorKind::TxtLengthOverrun { .. } => "txt_length_overrun",
        ErrorKind::TrailingBytes { .. } => "trailing_bytes",
        ErrorKind::StreamHeaderTruncated { .. } => "stream_header_truncated",
    }
}

pub fn error_json(error: &ParseError, base: usize) -> String {
    format!(
        r#"{{"offset":{},"absolute_offset":{},"code":{},"message":{},"pointer_path":{}}}"#,
        error.offset,
        base + error.offset,
        json_string(error_code(&error.kind)),
        json_string(&error.to_string()),
        pointer_path_json(&error.pointer_path, base)
    )
}

fn header_json(frame: &FrameReport) -> String {
    match frame.report.header {
        Some(header) => format!(
            r#"{{"id":{},"flags":{},"qr":{},"opcode":{},"aa":{},"tc":{},"rd":{},"ra":{},"z":{},"rcode":{},"qdcount":{},"ancount":{},"nscount":{},"arcount":{}}}"#,
            header.id,
            header.flags,
            u8::from(header.is_response()),
            (header.flags >> 11) & 0x0f,
            u8::from(header.flags & 0x0400 != 0),
            u8::from(header.flags & 0x0200 != 0),
            u8::from(header.flags & 0x0100 != 0),
            u8::from(header.flags & 0x0080 != 0),
            (header.flags >> 4) & 0x07,
            header.rcode(),
            header.qdcount,
            header.ancount,
            header.nscount,
            header.arcount
        ),
        None => "null".to_string(),
    }
}

pub fn frame_json(frame: &FrameReport) -> String {
    let base = frame.report.base;
    let status = if frame.report.error.is_some() {
        "error"
    } else if !frame.complete_frame {
        "incomplete"
    } else {
        "ok"
    };

    let questions = frame
        .report
        .questions
        .iter()
        .enumerate()
        .map(|(index, question)| question_json(question, base, index))
        .collect::<Vec<_>>()
        .join(",");

    let records = frame
        .report
        .records
        .iter()
        .enumerate()
        .map(|(global_index, record)| record_json(record, base, global_index))
        .collect::<Vec<_>>()
        .join(",");

    let error = match &frame.report.error {
        Some(error) => error_json(error, base),
        None => "null".to_string(),
    };

    let declared = match frame.declared_length {
        Some(length) => length.to_string(),
        None => "null".to_string(),
    };

    format!(
        r#"{{"kind":"dns-tcp-frame","index":{},"status":{},"complete":{},"frame_start":{},"length_prefix_range":[{},{}],"message_start":{},"message_range":[{},{}],"declared_length":{},"available_length":{},"first_bad_offset":{},"first_bad_message_offset":{},"header":{},"questions":[{}],"records":[{}],"error":{}}}"#,
        frame.index,
        json_string(status),
        frame.complete_frame,
        frame.frame_start,
        frame.frame_start,
        frame.frame_start + 2,
        frame.message_start,
        frame.message_start,
        frame.message_start + frame.available_length,
        declared,
        frame.available_length,
        frame
            .first_bad_offset()
            .map(|offset| offset.to_string())
            .unwrap_or_else(|| "null".to_string()),
        frame
            .report
            .first_bad_message_offset()
            .map(|offset| offset.to_string())
            .unwrap_or_else(|| "null".to_string()),
        header_json(frame),
        questions,
        records,
        error
    )
}

pub fn frames_json(frames: &[FrameReport]) -> String {
    let body = frames.iter().map(frame_json).collect::<Vec<_>>().join(",");
    format!("[{body}]")
}

pub fn frames_ndjson(frames: &[FrameReport]) -> String {
    frames.iter().map(frame_json).collect::<Vec<_>>().join("\n")
}
