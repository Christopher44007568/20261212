use crate::model::{
    ByteRange, DnsHeader, ErrorKind, MessageReport, ParseError, Question, RDataName, RecordData,
    ResourceRecord, Section, TxtChunk,
};
use crate::name::parse_name;

const HEADER_LEN: usize = 12;
const QUESTION_FIXED_LEN: usize = 4;
const RR_FIXED_LEN: usize = 10;

pub fn parse_message(message: &[u8]) -> MessageReport {
    parse_message_at(message, 0)
}

pub fn parse_message_at(message: &[u8], base: usize) -> MessageReport {
    let mut report = MessageReport {
        base,
        ..MessageReport::default()
    };

    if message.len() < HEADER_LEN {
        report.error = Some(ParseError {
            offset: message.len(),
            kind: ErrorKind::HeaderTruncated {
                available: message.len(),
                needed: HEADER_LEN,
            },
            pointer_path: Vec::new(),
        });
        return report;
    }

    let header = DnsHeader {
        id: u16::from_be_bytes([message[0], message[1]]),
        flags: u16::from_be_bytes([message[2], message[3]]),
        qdcount: u16::from_be_bytes([message[4], message[5]]),
        ancount: u16::from_be_bytes([message[6], message[7]]),
        nscount: u16::from_be_bytes([message[8], message[9]]),
        arcount: u16::from_be_bytes([message[10], message[11]]),
    };
    report.header = Some(header);

    let mut position = HEADER_LEN;
    let sections = [
        (Section::Question, header.qdcount),
        (Section::Answer, header.ancount),
        (Section::Authority, header.nscount),
        (Section::Additional, header.arcount),
    ];

    for (section, count) in sections {
        for ordinal in 0..count as usize {
            let result = match section {
                Section::Question => parse_question(message, &mut position, &mut report),
                Section::Answer | Section::Authority | Section::Additional => {
                    parse_record(message, section, ordinal, &mut position, &mut report)
                }
            };
            if let Err(error) = result {
                report.error = Some(error);
                return report;
            }
        }
    }

    if position != message.len() {
        report.error = Some(ParseError {
            offset: position,
            kind: ErrorKind::TrailingBytes {
                offset: position,
                remaining: message.len() - position,
            },
            pointer_path: Vec::new(),
        });
    }

    report
}

fn parse_question(
    message: &[u8],
    position: &mut usize,
    report: &mut MessageReport,
) -> Result<(), ParseError> {
    let start = *position;
    let name = parse_name(message, start)?;
    *position = name.wire_range.end;

    if *position + QUESTION_FIXED_LEN > message.len() {
        return Err(ParseError {
            offset: *position,
            kind: ErrorKind::QuestionHeaderTruncated { offset: *position },
            pointer_path: Vec::new(),
        });
    }

    let qtype = u16::from_be_bytes([message[*position], message[*position + 1]]);
    let qclass = u16::from_be_bytes([message[*position + 2], message[*position + 3]]);
    *position += QUESTION_FIXED_LEN;

    report.questions.push(Question {
        name,
        qtype,
        qclass,
        range: ByteRange::new(start, *position),
    });
    Ok(())
}

fn parse_record(
    message: &[u8],
    section: Section,
    ordinal: usize,
    position: &mut usize,
    report: &mut MessageReport,
) -> Result<(), ParseError> {
    let start = *position;
    let name = parse_name(message, start)?;
    let name_range = name.wire_range;
    *position = name_range.end;

    if *position + RR_FIXED_LEN > message.len() {
        return Err(ParseError {
            offset: *position,
            kind: ErrorKind::RecordHeaderTruncated { offset: *position },
            pointer_path: Vec::new(),
        });
    }

    let type_position = *position;
    let rtype = u16::from_be_bytes([message[type_position], message[type_position + 1]]);
    let rclass = u16::from_be_bytes([message[type_position + 2], message[type_position + 3]]);
    let ttl = u32::from_be_bytes([
        message[type_position + 4],
        message[type_position + 5],
        message[type_position + 6],
        message[type_position + 7],
    ]);
    let rdlength =
        u16::from_be_bytes([message[type_position + 8], message[type_position + 9]]) as usize;

    let rdata_start = type_position + RR_FIXED_LEN;
    let rdata_end = rdata_start + rdlength;
    if rdata_end > message.len() {
        return Err(ParseError {
            offset: rdata_start,
            kind: ErrorKind::RdataOverrun {
                offset: rdata_start,
                rdlength,
                available: message.len().saturating_sub(rdata_start),
            },
            pointer_path: Vec::new(),
        });
    }

    let raw = message[rdata_start..rdata_end].to_vec();
    let mut data = RecordData {
        raw,
        ..RecordData::default()
    };
    parse_rdata(message, rtype, rdata_start, rdata_end, &mut data)?;

    *position = rdata_end;
    report.records.push(ResourceRecord {
        section,
        ordinal,
        name,
        rtype,
        rclass,
        ttl,
        rdlength: rdlength as u16,
        range: ByteRange::new(start, *position),
        name_range,
        rdata_range: ByteRange::new(rdata_start, rdata_end),
        data,
    });
    Ok(())
}

fn parse_rdata(
    message: &[u8],
    rtype: u16,
    start: usize,
    end: usize,
    data: &mut RecordData,
) -> Result<(), ParseError> {
    match rtype {
        2 | 5 | 12 => {
            let name = parse_bounded_rdata_name(message, start, end)?;
            data.name = Some(RDataName {
                range: name.wire_range,
                name,
            });
        }
        6 => {
            let mname = parse_bounded_rdata_name(message, start, end)?;
            let rname_start = start + mname.wire_range.len();
            let _rname = parse_bounded_rdata_name(message, rname_start, end)?;
            data.name = Some(RDataName {
                range: mname.wire_range,
                name: mname,
            });
        }
        15 => {
            if end < start + 2 {
                return Err(rdata_truncated(start, end));
            }
            let name = parse_bounded_rdata_name(message, start + 2, end)?;
            data.name = Some(RDataName {
                range: name.wire_range,
                name,
            });
        }
        33 => {
            if end < start + 6 {
                return Err(rdata_truncated(start, end));
            }
            let name = parse_bounded_rdata_name(message, start + 6, end)?;
            data.name = Some(RDataName {
                range: name.wire_range,
                name,
            });
        }
        16 => parse_txt(message, start, end, data)?,
        _ => {}
    }
    Ok(())
}

fn parse_bounded_rdata_name(
    message: &[u8],
    start: usize,
    rdata_end: usize,
) -> Result<crate::model::NameInfo, ParseError> {
    let name = parse_name(message, start)?;
    if name.wire_range.end > rdata_end {
        return Err(ParseError {
            offset: rdata_end,
            kind: ErrorKind::NameTruncated { offset: rdata_end },
            pointer_path: name.pointer_path,
        });
    }
    Ok(name)
}

fn rdata_truncated(start: usize, end: usize) -> ParseError {
    ParseError {
        offset: end,
        kind: ErrorKind::RdataOverrun {
            offset: start,
            rdlength: end.saturating_sub(start),
            available: end.saturating_sub(start),
        },
        pointer_path: Vec::new(),
    }
}

fn parse_txt(
    message: &[u8],
    start: usize,
    end: usize,
    data: &mut RecordData,
) -> Result<(), ParseError> {
    let mut position = start;
    while position < end {
        let length = message[position] as usize;
        let chunk_start = position + 1;
        let chunk_end = chunk_start + length;
        if chunk_end > end {
            return Err(ParseError {
                offset: position,
                kind: ErrorKind::TxtLengthOverrun {
                    offset: position,
                    length,
                    remaining: end.saturating_sub(chunk_start),
                },
                pointer_path: Vec::new(),
            });
        }
        data.txt_chunks.push(TxtChunk {
            range: ByteRange::new(position, chunk_end),
            bytes: message[chunk_start..chunk_end].to_vec(),
        });
        position = chunk_end;
    }
    Ok(())
}
