use crate::model::{ByteRange, ErrorKind, NameInfo, ParseError, PointerHop};

fn name_error(offset: usize, kind: ErrorKind, path: Vec<PointerHop>) -> ParseError {
    ParseError {
        offset,
        kind,
        pointer_path: path,
    }
}

/// Resolve one DNS wire name. Offsets are relative to the containing message.
pub fn parse_name(message: &[u8], start: usize) -> Result<NameInfo, ParseError> {
    let mut labels: Vec<Vec<u8>> = Vec::new();
    let mut pointer_path: Vec<PointerHop> = Vec::new();
    let mut visited_offsets: Vec<usize> = Vec::new();
    let mut position = start;
    let mut wire_end: Option<usize> = None;

    loop {
        if position >= message.len() {
            return Err(name_error(
                position,
                ErrorKind::NameTruncated { offset: position },
                pointer_path,
            ));
        }

        let tag = message[position];
        if tag == 0 {
            if pointer_path.is_empty() {
                wire_end = Some(position + 1);
            }
            break;
        }

        if tag & 0xc0 == 0xc0 {
            if position + 1 >= message.len() {
                return Err(name_error(
                    position,
                    ErrorKind::NameTruncated { offset: position },
                    pointer_path,
                ));
            }
            let target = (((tag & 0x3f) as usize) << 8) | message[position + 1] as usize;
            pointer_path.push(PointerHop {
                offset: position,
                target,
            });

            if visited_offsets.contains(&target) || visited_offsets.contains(&position) {
                return Err(name_error(
                    position,
                    ErrorKind::PointerCycle {
                        offset: position,
                        target,
                    },
                    pointer_path,
                ));
            }
            visited_offsets.push(position);

            if target >= message.len() {
                return Err(name_error(
                    position,
                    ErrorKind::PointerOutOfBounds {
                        offset: position,
                        target,
                    },
                    pointer_path,
                ));
            }

            if pointer_path.len() == 1 {
                wire_end = Some(position + 2);
            }
            position = target;
            continue;
        }

        if tag & 0xc0 != 0x00 {
            return Err(name_error(
                position,
                ErrorKind::ReservedLabelTag {
                    offset: position,
                    tag,
                },
                pointer_path,
            ));
        }

        let label_length = tag as usize;
        if label_length > 63 {
            return Err(name_error(
                position,
                ErrorKind::LabelTooLong {
                    offset: position,
                    length: tag,
                },
                pointer_path,
            ));
        }

        let label_start = position + 1;
        let label_end = label_start + label_length;
        if label_end > message.len() {
            return Err(name_error(
                position,
                ErrorKind::NameTruncated { offset: position },
                pointer_path,
            ));
        }
        labels.push(message[label_start..label_end].to_vec());
        position = label_end;
    }

    let end = wire_end.ok_or_else(|| {
        name_error(
            start,
            ErrorKind::NameTruncated { offset: start },
            pointer_path.clone(),
        )
    })?;

    let compressed = !pointer_path.is_empty();
    Ok(NameInfo {
        labels,
        wire_range: ByteRange::new(start, end),
        pointer_path,
        compressed,
    })
}
