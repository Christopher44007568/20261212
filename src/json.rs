use crate::model::{Attribute, ByteRange, Dimension, Header, Variable};

pub fn to_json(header: &Header, pretty: bool) -> String {
    let mut out = String::with_capacity(4096);
    let mut writer = JsonWriter::new(&mut out, pretty);
    writer.object(header);
    out
}

struct JsonWriter<'a> {
    out: &'a mut String,
    pretty: bool,
    depth: usize,
}

impl<'a> JsonWriter<'a> {
    fn new(out: &'a mut String, pretty: bool) -> Self {
        Self {
            out,
            pretty,
            depth: 0,
        }
    }

    fn object(&mut self, header: &Header) {
        self.open('{');
        self.key("ok");
        self.raw(if header.first_error.is_none() {
            "true"
        } else {
            "false"
        });
        self.key("format");
        self.string(header.format.name);
        self.key("magic");
        self.string(if header.format.version == 2 {
            "CDF2"
        } else {
            "CDF1"
        });
        self.key("version");
        self.number(header.format.version as u64);
        self.key("offset_size");
        self.number(header.format.offset_size as u64);
        self.key("numrecs");
        self.optional_number(header.numrecs);
        self.key("record_length");
        self.optional_number(header.record.count);
        self.key("record_count");
        self.optional_number(header.record.count);
        self.key("record_size");
        self.number(header.record.size);
        self.key("record_length_bytes");
        self.number(header.record.size);
        self.key("streaming");
        self.raw(if header.record.streaming {
            "true"
        } else {
            "false"
        });
        self.key("header");
        self.header_range(header.header_end);
        self.key("record");
        self.record(header);
        self.key("dimensions");
        self.dimensions(&header.dimensions);
        self.key("global_attributes");
        self.attributes(&header.global_attributes);
        self.key("variables");
        self.variables(&header.variables);
        self.key("first_error");
        self.error(header);
        self.key("error");
        self.error(header);
        self.close('}');
        if self.pretty {
            self.out.push('\n');
        }
    }

    fn header_range(&mut self, end: u64) {
        self.open('{');
        self.key("start");
        self.number(0);
        self.key("end");
        self.number(end);
        self.key("bytes");
        self.number(end);
        self.close('}');
    }

    fn record(&mut self, header: &Header) {
        self.open('{');
        self.key("dimension");
        self.optional_number(header.record.dimension.map(u64::from));
        self.key("count");
        self.optional_number(header.record.count);
        self.key("length");
        self.optional_number(header.record.count);
        self.key("streaming");
        self.raw(if header.record.streaming {
            "true"
        } else {
            "false"
        });
        self.key("size");
        self.number(header.record.size);
        self.key("byte_size");
        self.number(header.record.size);
        self.key("start");
        self.number(header.record.start);
        self.key("span");
        self.optional_number(header.record.span);
        self.close('}');
    }

    fn dimensions(&mut self, dimensions: &[Dimension]) {
        self.open('[');
        for dimension in dimensions {
            self.open('{');
            self.key("id");
            self.number(dimension.index as u64);
            self.key("index");
            self.number(dimension.index as u64);
            self.key("name");
            self.string(&dimension.name);
            self.key("length");
            self.number(
                dimension
                    .effective_length
                    .unwrap_or(dimension.declared_length),
            );
            self.key("declared_length");
            self.number(dimension.declared_length);
            self.key("effective_length");
            self.optional_number(dimension.effective_length);
            self.key("unlimited");
            self.raw(if dimension.unlimited { "true" } else { "false" });
            self.key("record");
            self.raw(if dimension.unlimited { "true" } else { "false" });
            self.key("zero_length");
            self.raw(if dimension.zero_length {
                "true"
            } else {
                "false"
            });
            self.key("kind");
            self.string(if dimension.unlimited {
                "unlimited"
            } else if dimension.declared_length == 0 {
                "zero-length"
            } else {
                "fixed"
            });
            self.key("name_range");
            self.range(dimension.name_range);
            self.key("length_offset");
            self.number(dimension.length_offset);
            self.close('}');
        }
        self.close(']');
    }

    fn variables(&mut self, variables: &[Variable]) {
        self.open('[');
        for variable in variables {
            self.variable(variable);
        }
        self.close(']');
    }

    fn variable(&mut self, variable: &Variable) {
        self.open('{');
        self.key("id");
        self.number(variable.index as u64);
        self.key("index");
        self.number(variable.index as u64);
        self.key("name");
        self.string(&variable.name);
        self.key("rank");
        self.number(variable.rank as u64);
        self.key("dimensions");
        self.number_array(&variable.dimids);
        self.key("dimids");
        self.number_array(&variable.dimids);
        self.key("dimension_names");
        self.string_array(&variable.dimension_names);
        self.key("type");
        self.string(variable.type_name);
        self.key("type_code");
        self.number(variable.type_code as u64);
        self.key("element_size");
        self.number(variable.element_size as u64);
        self.key("vsize");
        self.number(variable.declared_vsize);
        self.key("declared_vsize");
        self.number(variable.declared_vsize);
        self.key("computed_vsize");
        self.number(variable.computed_vsize);
        self.key("value_bytes");
        self.number(variable.value_bytes);
        self.key("begin");
        self.number(variable.begin);
        self.key("begin_offset");
        self.number(variable.begin_offset);
        self.key("record");
        self.raw(if variable.record { "true" } else { "false" });
        self.key("is_record");
        self.raw(if variable.record { "true" } else { "false" });
        self.key("record_offset");
        self.number(variable.record_offset);
        self.key("record_slab_size");
        self.number(variable.record_slab_size);
        self.key("data_range");
        self.range(variable.data_range);
        self.key("name_range");
        self.range(variable.name_range);
        self.key("type_offset");
        self.number(variable.type_offset);
        self.key("vsize_offset");
        self.number(variable.vsize_offset);
        self.key("attributes");
        self.attributes(&variable.attributes);
        self.close('}');
    }

    fn attributes(&mut self, attributes: &[Attribute]) {
        self.open('[');
        for attribute in attributes {
            self.open('{');
            self.key("id");
            self.number(attribute.index as u64);
            self.key("index");
            self.number(attribute.index as u64);
            self.key("name");
            self.string(&attribute.name);
            self.key("type");
            self.string(attribute.type_name);
            self.key("type_code");
            self.number(attribute.type_code as u64);
            self.key("length");
            self.number(attribute.length);
            self.key("range");
            self.range(attribute.range);
            self.key("value_range");
            self.range(attribute.value_range);
            self.key("type_offset");
            self.number(attribute.type_offset);
            self.key("length_offset");
            self.number(attribute.length_offset);
            self.close('}');
        }
        self.close(']');
    }

    fn error(&mut self, header: &Header) {
        let Some(issue) = &header.first_error else {
            self.raw("null");
            return;
        };
        self.open('{');
        self.key("offset");
        self.number(issue.offset);
        self.key("field_offset");
        self.number(issue.field_offset);
        self.key("field");
        self.string(issue.field);
        self.key("code");
        self.string(issue.code);
        self.key("message");
        self.string(&issue.message);
        self.close('}');
    }

    fn range(&mut self, range: ByteRange) {
        self.open('{');
        self.key("start");
        self.number(range.start);
        self.key("end");
        self.number(range.end);
        self.close('}');
    }

    fn number_array(&mut self, values: &[u32]) {
        self.open('[');
        for (index, value) in values.iter().enumerate() {
            if index > 0 {
                self.out.push(',');
                self.space();
            }
            self.number(*value as u64);
        }
        self.close(']');
    }

    fn string_array(&mut self, values: &[String]) {
        self.open('[');
        for (index, value) in values.iter().enumerate() {
            if index > 0 {
                self.out.push(',');
                self.space();
            }
            self.string(value);
        }
        self.close(']');
    }

    fn key(&mut self, key: &str) {
        if !self.out.ends_with('{') && !self.out.ends_with('[') {
            self.out.push(',');
        }
        self.newline();
        self.string(key);
        self.out.push(':');
        self.space();
    }

    fn string(&mut self, value: &str) {
        self.out.push('"');
        for ch in value.chars() {
            match ch {
                '"' => self.out.push_str("\\\""),
                '\\' => self.out.push_str("\\\\"),
                '\n' => self.out.push_str("\\n"),
                '\r' => self.out.push_str("\\r"),
                '\t' => self.out.push_str("\\t"),
                '\u{08}' => self.out.push_str("\\b"),
                '\u{0c}' => self.out.push_str("\\f"),
                c if c < '\u{20}' => {
                    use std::fmt::Write;
                    let _ = write!(self.out, "\\u{:04x}", c as u32);
                }
                c => self.out.push(c),
            }
        }
        self.out.push('"');
    }

    fn number(&mut self, value: u64) {
        use std::fmt::Write;
        let _ = write!(self.out, "{value}");
    }

    fn optional_number(&mut self, value: Option<u64>) {
        match value {
            Some(value) => self.number(value),
            None => self.raw("null"),
        }
    }

    fn raw(&mut self, value: &str) {
        self.out.push_str(value);
    }

    fn open(&mut self, ch: char) {
        self.out.push(ch);
        self.depth += 1;
    }

    fn close(&mut self, ch: char) {
        self.depth = self.depth.saturating_sub(1);
        if self.pretty && !self.out.ends_with('[') && !self.out.ends_with('{') {
            self.newline();
        }
        self.out.push(ch);
    }

    fn newline(&mut self) {
        if !self.pretty {
            return;
        }
        self.out.push('\n');
        for _ in 0..self.depth {
            self.out.push_str("  ");
        }
    }

    fn space(&mut self) {
        if self.pretty {
            self.out.push(' ');
        }
    }
}
