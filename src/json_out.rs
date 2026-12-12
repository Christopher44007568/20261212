//! Deterministic JSON serialization for the small JSON value model.

use crate::json_min::JsonValue;

pub fn stringify(value: &JsonValue) -> String {
    let mut output = String::with_capacity(256);
    write_value(&mut output, value);
    output
}

pub fn pretty(value: &JsonValue) -> String {
    let mut output = String::with_capacity(1024);
    write_pretty(&mut output, value, 0);
    output
}

fn write_pretty(output: &mut String, value: &JsonValue, depth: usize) {
    match value {
        JsonValue::Object(entries) => {
            if entries.is_empty() {
                output.push_str("{}");
                return;
            }
            output.push_str("{\n");
            for (index, (key, child)) in entries.iter().enumerate() {
                indent(output, depth + 1);
                write_string(output, key);
                output.push_str(": ");
                write_pretty(output, child, depth + 1);
                if index + 1 < entries.len() {
                    output.push(',');
                }
                output.push('\n');
            }
            indent(output, depth);
            output.push('}');
        }
        JsonValue::Array(values) => {
            if values.is_empty() {
                output.push_str("[]");
                return;
            }
            output.push_str("[\n");
            for (index, child) in values.iter().enumerate() {
                indent(output, depth + 1);
                write_pretty(output, child, depth + 1);
                if index + 1 < values.len() {
                    output.push(',');
                }
                output.push('\n');
            }
            indent(output, depth);
            output.push(']');
        }
        _ => write_value(output, value),
    }
}

fn indent(output: &mut String, depth: usize) {
    for _ in 0..depth {
        output.push_str("  ");
    }
}

fn write_value(output: &mut String, value: &JsonValue) {
    match value {
        JsonValue::Null => output.push_str("null"),
        JsonValue::Bool(true) => output.push_str("true"),
        JsonValue::Bool(false) => output.push_str("false"),
        JsonValue::Number(number) => {
            if number.is_finite() && number.fract() == 0.0 && number.abs() < 9.0e18 {
                output.push_str(&format!("{}", *number as i64));
            } else {
                output.push_str(&format!("{number}"));
            }
        }
        JsonValue::String(text) => write_string(output, text),
        JsonValue::Array(values) => {
            output.push('[');
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    output.push(',');
                }
                write_value(output, value);
            }
            output.push(']');
        }
        JsonValue::Object(entries) => {
            output.push('{');
            for (index, (key, value)) in entries.iter().enumerate() {
                if index > 0 {
                    output.push(',');
                }
                write_string(output, key);
                output.push(':');
                write_value(output, value);
            }
            output.push('}');
        }
    }
}

fn write_string(output: &mut String, text: &str) {
    output.push('"');
    for character in text.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{08}' => output.push_str("\\b"),
            '\u{0C}' => output.push_str("\\f"),
            character if (character as u32) < 0x20 => {
                output.push_str(&format!("\\u{:04x}", character as u32));
            }
            character => output.push(character),
        }
    }
    output.push('"');
}
