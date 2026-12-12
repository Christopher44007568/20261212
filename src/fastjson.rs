//! Fast flat-JSONL scanner that builds a contract record directly.
//!
//! Nested JSON or unsupported syntax returns [`FastJsonError::Unsupported`] so
//! the caller can use the strict generic JSON parser.

use crate::contract::{FastRecordBuilder, Record, Scalar};

#[derive(Debug)]
pub enum FastJsonError {
    Unsupported,
    Invalid(String),
}

struct Scanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

pub fn parse_flat_record(line: &str, line_number: usize) -> Result<Record, FastJsonError> {
    let mut scanner = Scanner {
        bytes: line.as_bytes(),
        pos: 0,
    };
    scanner.skip_whitespace();
    if scanner.next_byte() != Some(b'{') {
        return Err(FastJsonError::Unsupported);
    }
    scanner.skip_whitespace();

    let mut builder = FastRecordBuilder::default();
    if scanner.peek_byte() == Some(b'}') {
        scanner.next_byte();
        return builder.finish(line_number).map_err(FastJsonError::Invalid);
    }

    loop {
        scanner.skip_whitespace();
        let key = scanner.parse_string().map_err(|message| {
            FastJsonError::Invalid(format!("line {line_number}: invalid JSON key: {message}"))
        })?;
        scanner.skip_whitespace();
        scanner.expect_byte(b':', "expected ':' after JSON key", line_number)?;
        scanner.skip_whitespace();
        let value = scanner.parse_value(line_number)?;
        builder.set_raw(&key, value);
        scanner.skip_whitespace();
        match scanner.next_byte() {
            Some(b',') => continue,
            Some(b'}') => break,
            other => {
                return Err(FastJsonError::Invalid(format!(
                    "line {line_number}: expected ',' or '}}' but found {other:?}"
                )))
            }
        }
    }

    builder.finish(line_number).map_err(FastJsonError::Invalid)
}

impl<'a> Scanner<'a> {
    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Option<u8> {
        let value = self.peek_byte();
        if value.is_some() {
            self.pos += 1;
        }
        value
    }

    fn skip_whitespace(&mut self) {
        while let Some(byte) = self.peek_byte() {
            if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(
        &mut self,
        expected: u8,
        message: &str,
        line_number: usize,
    ) -> Result<(), FastJsonError> {
        match self.next_byte() {
            Some(byte) if byte == expected => Ok(()),
            Some(byte) => Err(FastJsonError::Invalid(format!(
                "line {line_number}: {message}, found {byte:?}"
            ))),
            None => Err(FastJsonError::Invalid(format!(
                "line {line_number}: {message} at end of line"
            ))),
        }
    }

    fn parse_value(&mut self, line_number: usize) -> Result<Scalar, FastJsonError> {
        match self.peek_byte() {
            Some(b'"') => Ok(Scalar::Text(self.parse_string().map_err(|message| {
                FastJsonError::Invalid(format!(
                    "line {line_number}: invalid JSON string: {message}"
                ))
            })?)),
            Some(b't') => self.consume_literal("true").map(|_| Scalar::Bool(true)),
            Some(b'f') => self.consume_literal("false").map(|_| Scalar::Bool(false)),
            Some(b'n') => self.consume_literal("null").map(|_| Scalar::Null),
            Some(b'-') => self.parse_number(),
            Some(byte) if byte.is_ascii_digit() => self.parse_number(),
            Some(b'[') | Some(b'{') => Err(FastJsonError::Unsupported),
            Some(byte) => Err(FastJsonError::Invalid(format!(
                "line {line_number}: unexpected JSON value byte {byte:?}"
            ))),
            None => Err(FastJsonError::Invalid(format!(
                "line {line_number}: unexpected end of JSON value"
            ))),
        }
    }

    fn consume_literal(&mut self, literal: &str) -> Result<(), FastJsonError> {
        let start = self.pos;
        for expected in literal.bytes() {
            if self.next_byte() != Some(expected) {
                self.pos = start;
                return Err(FastJsonError::Invalid("invalid JSON literal".into()));
            }
        }
        Ok(())
    }

    fn parse_number(&mut self) -> Result<Scalar, FastJsonError> {
        let start = self.pos;
        if self.peek_byte() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(byte) = self.peek_byte() {
            if byte.is_ascii_digit() || matches!(byte, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let token = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|error| FastJsonError::Invalid(format!("invalid number UTF-8: {error}")))?;
        token.parse::<f64>().map(Scalar::Number).map_err(|error| {
            FastJsonError::Invalid(format!("invalid JSON number {token:?}: {error}"))
        })
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.next_byte() != Some(b'"') {
            return Err("expected opening quote".into());
        }
        let mut output = String::new();
        while let Some(byte) = self.next_byte() {
            match byte {
                b'"' => return Ok(output),
                b'\\' => {
                    let escape = self.next_byte().ok_or("unterminated escape")?;
                    match escape {
                        b'"' => output.push('"'),
                        b'\\' => output.push('\\'),
                        b'/' => output.push('/'),
                        b'b' => output.push('\u{0008}'),
                        b'f' => output.push('\u{000C}'),
                        b'n' => output.push('\n'),
                        b'r' => output.push('\r'),
                        b't' => output.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.next_byte() != Some(b'\\') || self.next_byte() != Some(b'u')
                                {
                                    return Err("invalid UTF-16 surrogate pair".into());
                                }
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid low surrogate".into());
                                }
                                let codepoint =
                                    0x1_0000 + (((code - 0xD800) << 10) + (low - 0xDC00));
                                if let Some(character) = char::from_u32(codepoint) {
                                    output.push(character);
                                }
                            } else if let Some(character) = char::from_u32(code) {
                                output.push(character);
                            }
                        }
                        other => return Err(format!("invalid string escape \\{other:?}")),
                    }
                }
                byte if byte < 0x80 => output.push(byte as char),
                _ => {
                    let length = utf8_length(byte);
                    let end = (self.pos - 1 + length).min(self.bytes.len());
                    let text = std::str::from_utf8(&self.bytes[self.pos - 1..end])
                        .map_err(|error| format!("invalid UTF-8 string: {error}"))?;
                    output.push_str(text);
                    self.pos = end;
                }
            }
        }
        Err("unterminated string".into())
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let mut value = 0_u32;
        for _ in 0..4 {
            let byte = self.next_byte().ok_or("expected four hex digits")?;
            let digit = (byte as char).to_digit(16).ok_or("invalid hex digit")?;
            value = value * 16 + digit;
        }
        Ok(value)
    }
}

fn utf8_length(leading: u8) -> usize {
    if leading >= 0xF0 {
        4
    } else if leading >= 0xE0 {
        3
    } else if leading >= 0xC0 {
        2
    } else {
        1
    }
}
