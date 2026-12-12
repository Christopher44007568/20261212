use std::collections::BTreeMap;

use crate::error::{Issue, ParseError, Result};
use crate::model::{Attribute, ByteRange, Dimension, FileFormat, Header, RecordLayout, Variable};

const MAGIC_DIMENSION: u32 = 10;
const MAGIC_VARIABLE: u32 = 11;
const MAGIC_ATTRIBUTE: u32 = 12;
const STREAMING_RECORDS: u32 = u32::MAX;

// The parser keeps one contiguous reassembly window and one bounded set of
// out-of-order chunks.  Values larger than a name are skipped, not buffered.
const MAX_BUFFER: usize = 320 * 1024;
const MAX_PENDING: usize = 160 * 1024;
const MAX_NAME: u64 = 64 * 1024;
const MAX_ITEMS: u32 = 1 << 20;
const MAX_RANK: u32 = 1 << 20;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PushOutcome {
    NeedMore,
    HeaderComplete,
}

#[derive(Clone, Debug)]
struct AttrDraft {
    index: u32,
    name: String,
    type_code: u32,
    type_name: &'static str,
    length: u64,
    range_start: u64,
    value_start: u64,
    value_end: u64,
    range_end: u64,
    type_offset: u64,
    length_offset: u64,
}

#[derive(Clone, Debug)]
struct VarDraft {
    index: u32,
    name: String,
    rank: u32,
    dimids: Vec<u32>,
    attributes: Vec<Attribute>,
    name_range: ByteRange,
}

#[derive(Clone, Debug)]
enum Stage {
    Magic,
    NumRecs,
    DimList,
    Dims {
        remaining: u32,
        next: u32,
        field_start: u64,
    },
    GlobalAttrs,
    GlobalAttrItems {
        remaining: u32,
        next: u32,
        field_start: u64,
    },
    GlobalAttrValues {
        draft: AttrDraft,
        left: u64,
        remaining: u32,
        next: u32,
    },
    VarList,
    VarInit {
        index: u32,
        field_start: u64,
    },
    VarDims {
        draft: VarDraft,
        remaining: u32,
        field_start: u64,
    },
    VarAttrs {
        draft: VarDraft,
        remaining: u32,
        next: u32,
        field_start: u64,
    },
    VarAttrList {
        draft: VarDraft,
    },
    VarAttrValues {
        draft: VarDraft,
        attr: AttrDraft,
        left: u64,
        remaining: u32,
        next: u32,
    },
    VarTail {
        draft: VarDraft,
        field_start: u64,
    },
    Done,
    Failed,
}

pub struct HeaderParser {
    buf: Vec<u8>,
    /// Absolute file offset corresponding to `buf[0]`.
    base: u64,
    /// Number of parsed bytes at the front of `buf`.
    cursor: usize,
    pending: BTreeMap<u64, Vec<u8>>,
    pending_bytes: usize,
    stage: Stage,
    first_error: Option<Issue>,
    format: Option<FileFormat>,
    numrecs_raw: u32,
    dimensions: Vec<Dimension>,
    global_attributes: Vec<Attribute>,
    variables: Vec<Variable>,
    record_dim: Option<u32>,
    header_end: Option<u64>,
    vars_remaining: u32,
    peak_state_bytes: usize,
}

impl HeaderParser {
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(16 * 1024),
            base: 0,
            cursor: 0,
            pending: BTreeMap::new(),
            pending_bytes: 0,
            stage: Stage::Magic,
            first_error: None,
            format: None,
            numrecs_raw: 0,
            dimensions: Vec::new(),
            global_attributes: Vec::new(),
            variables: Vec::new(),
            record_dim: None,
            header_end: None,
            vars_remaining: 0,
            peak_state_bytes: 0,
        }
    }

    /// Feed the next contiguous bytes.
    pub fn push(&mut self, bytes: &[u8]) -> Result<PushOutcome> {
        let offset = self.stream_end();
        self.push_at(offset, bytes)
    }

    /// Feed a chunk at its absolute file offset.  Chunks may arrive in any
    /// order as long as the bounded reassembly window is not exceeded.
    pub fn push_at(&mut self, offset: u64, bytes: &[u8]) -> Result<PushOutcome> {
        if let Some(issue) = &self.first_error {
            return Err(match issue.code {
                "buffer_limit" | "pending_limit" | "too_many_items" => {
                    ParseError::Limit(issue.clone())
                }
                _ => ParseError::Invalid(issue.clone()),
            });
        }
        if matches!(self.stage, Stage::Done) {
            return Ok(PushOutcome::HeaderComplete);
        }
        let mut position = offset;
        let mut remaining = bytes;
        while !remaining.is_empty() {
            if self.buf.len() >= MAX_BUFFER {
                self.force_compact();
                self.pump()?;
                if matches!(self.stage, Stage::Done) {
                    break;
                }
                if self.buf.len() >= MAX_BUFFER {
                    let issue = Issue::at(
                        position,
                        self.current_field_start(),
                        "input_window",
                        "buffer_limit",
                        "parser cannot make progress within its bounded buffer",
                    );
                    self.first_error = Some(issue.clone());
                    self.stage = Stage::Failed;
                    return Err(ParseError::Limit(issue));
                }
            }
            let room = MAX_BUFFER - self.buf.len();
            let take = room.min(remaining.len());
            self.insert_chunk(position, &remaining[..take])?;
            self.pump()?;
            position += take as u64;
            remaining = &remaining[take..];
            if matches!(self.stage, Stage::Done | Stage::Failed) {
                break;
            }
        }
        self.observe_state();
        if matches!(self.stage, Stage::Done) {
            Ok(PushOutcome::HeaderComplete)
        } else {
            Ok(PushOutcome::NeedMore)
        }
    }

    /// Complete the parse.  `file_len` is optional and is used only to resolve
    /// the STREAMING record count.  A header already present in the stream is
    /// not rejected because data bytes follow it.
    pub fn finish(mut self, file_len: Option<u64>) -> Header {
        if !matches!(self.stage, Stage::Done | Stage::Failed) {
            let offset = self.stream_end();
            let field_offset = self.current_field_start();
            let issue = Issue::at(
                offset,
                field_offset,
                self.current_field(),
                "truncated",
                "stream ended before the header was complete",
            );
            self.first_error = Some(issue);
            self.stage = Stage::Failed;
        }
        self.build_header(file_len)
    }

    pub fn is_done(&self) -> bool {
        matches!(self.stage, Stage::Done)
    }

    pub fn has_error(&self) -> bool {
        self.first_error.is_some()
    }

    pub fn bytes_consumed(&self) -> u64 {
        self.base + self.cursor as u64
    }

    pub fn peak_state_bytes(&self) -> usize {
        self.peak_state_bytes
    }

    pub fn issue(&self) -> Option<&Issue> {
        self.first_error.as_ref()
    }

    fn abs(&self) -> u64 {
        self.base + self.cursor as u64
    }

    fn avail(&self) -> usize {
        self.buf.len() - self.cursor
    }

    fn stream_end(&self) -> u64 {
        self.base + self.buf.len() as u64
    }

    fn peek_u32(&self) -> Option<u32> {
        let bytes = self.buf.get(self.cursor..self.cursor + 4)?;
        Some(u32::from_be_bytes(bytes.try_into().ok()?))
    }

    fn consume(&mut self, n: usize) {
        self.cursor += n;
        self.compact();
    }

    fn compact(&mut self) {
        if self.cursor >= 64 * 1024 || (self.cursor > 0 && self.cursor == self.buf.len()) {
            self.buf.drain(..self.cursor);
            self.base += self.cursor as u64;
            self.cursor = 0;
        }
    }

    fn force_compact(&mut self) {
        if self.cursor > 0 {
            self.buf.drain(..self.cursor);
            self.base += self.cursor as u64;
            self.cursor = 0;
        }
    }

    fn observe_state(&mut self) {
        let pending: usize = self.pending.values().map(Vec::len).sum();
        let state = self.buf.len() + pending + self.pending.len() * 48;
        self.peak_state_bytes = self.peak_state_bytes.max(state);
    }

    fn insert_chunk(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let end = self.stream_end();
        if offset > end {
            let key = offset;
            if self.pending_bytes + bytes.len() > MAX_PENDING {
                let issue = Issue::at(
                    offset,
                    offset,
                    "input_window",
                    "pending_limit",
                    "out-of-order chunks exceed the bounded reassembly window",
                );
                self.first_error = Some(issue.clone());
                self.stage = Stage::Failed;
                return Err(ParseError::Limit(issue));
            }
            let entry = self.pending.entry(key).or_default();
            let old_len = entry.len();
            for i in 0..bytes.len().min(old_len) {
                if entry[i] != bytes[i] {
                    return self.conflicting_chunk(offset + i as u64);
                }
            }
            if bytes.len() > old_len {
                entry.extend_from_slice(&bytes[old_len..]);
                self.pending_bytes += bytes.len() - old_len;
            }
            return Ok(());
        }

        let mut start = offset;
        let mut data = bytes;
        if start < end {
            let overlap_end = offset.saturating_add(bytes.len() as u64).min(end);
            if overlap_end > start {
                let retained_start = self.base;
                let cmp_start = start.max(retained_start);
                if cmp_start < overlap_end {
                    let buf_off = (cmp_start - self.base) as usize;
                    let data_off = (cmp_start - offset) as usize;
                    let count = (overlap_end - cmp_start) as usize;
                    for i in 0..count {
                        if self.buf[buf_off + i] != data[data_off + i] {
                            return self.conflicting_chunk(cmp_start + i as u64);
                        }
                    }
                }
                if overlap_end < end {
                    start = overlap_end;
                    data = &bytes[(overlap_end - offset) as usize..];
                } else {
                    start = end;
                    data = &[];
                }
            }
        }

        if start == self.stream_end() && !data.is_empty() {
            if self.buf.len() + data.len() > MAX_BUFFER {
                let issue = Issue::at(
                    start,
                    self.current_field_start(),
                    "input_window",
                    "buffer_limit",
                    "contiguous parser buffer would exceed its hard limit",
                );
                self.first_error = Some(issue.clone());
                self.stage = Stage::Failed;
                return Err(ParseError::Limit(issue));
            }
            self.buf.extend_from_slice(data);
        }
        self.attach_pending()
    }

    fn attach_pending(&mut self) -> Result<()> {
        loop {
            let end = self.stream_end();
            let Some((&start, _)) = self.pending.first_key_value() else {
                break;
            };
            if start > end {
                break;
            }
            let mut data = self.pending.remove(&start).unwrap_or_default();
            self.pending_bytes = self.pending_bytes.saturating_sub(data.len());
            if start < end {
                let overlap_end = start.saturating_add(data.len() as u64).min(end);
                let cmp_start = start.max(self.base);
                if cmp_start < overlap_end {
                    let buf_off = (cmp_start - self.base) as usize;
                    let data_off = (cmp_start - start) as usize;
                    for i in 0..(overlap_end - cmp_start) as usize {
                        if self.buf[buf_off + i] != data[data_off + i] {
                            return self.conflicting_chunk(cmp_start + i as u64);
                        }
                    }
                }
                if overlap_end == end {
                    data = data[(overlap_end - start) as usize..].to_vec();
                    if data.is_empty() {
                        continue;
                    }
                }
            }
            if start <= end {
                let skip = (end - start) as usize;
                if skip < data.len() {
                    let tail = &data[skip..];
                    if self.buf.len() + tail.len() > MAX_BUFFER {
                        let issue = Issue::at(
                            end,
                            self.current_field_start(),
                            "input_window",
                            "buffer_limit",
                            "contiguous parser buffer would exceed its hard limit",
                        );
                        self.first_error = Some(issue.clone());
                        self.stage = Stage::Failed;
                        return Err(ParseError::Limit(issue));
                    }
                    self.buf.extend_from_slice(tail);
                }
            }
        }
        Ok(())
    }

    fn conflicting_chunk(&mut self, offset: u64) -> Result<()> {
        let issue = Issue::at(
            offset,
            offset,
            "input",
            "chunk_conflict",
            "overlapping chunks contain different bytes",
        );
        self.first_error = Some(issue.clone());
        self.stage = Stage::Failed;
        Err(ParseError::Invalid(issue))
    }

    fn current_field(&self) -> &'static str {
        match &self.stage {
            Stage::Magic => "magic",
            Stage::NumRecs => "numrecs",
            Stage::DimList => "dim_list",
            Stage::Dims { .. } => "dimension",
            Stage::GlobalAttrs => "global_attrs",
            Stage::GlobalAttrItems { .. } => "global_attr",
            Stage::GlobalAttrValues { .. } => "global_attr.values",
            Stage::VarList => "var_list",
            Stage::VarInit { .. } => "variable.name",
            Stage::VarDims { .. } => "variable.dimids",
            Stage::VarAttrs { .. } => "variable.attrs",
            Stage::VarAttrList { .. } => "variable.attrs",
            Stage::VarAttrValues { .. } => "variable.attr.values",
            Stage::VarTail { .. } => "variable.tail",
            Stage::Done => "header",
            Stage::Failed => "header",
        }
    }

    fn current_field_start(&self) -> u64 {
        match &self.stage {
            Stage::Magic => 0,
            Stage::NumRecs => 4,
            Stage::DimList => self.abs(),
            Stage::Dims { field_start, .. }
            | Stage::VarInit { field_start, .. }
            | Stage::VarDims { field_start, .. }
            | Stage::VarAttrs { field_start, .. }
            | Stage::VarTail { field_start, .. } => *field_start,
            Stage::GlobalAttrs => self.abs(),
            Stage::GlobalAttrItems { field_start, .. } => *field_start,
            Stage::GlobalAttrValues { draft, .. } => draft.range_start,
            Stage::VarList => self.abs(),
            Stage::VarAttrList { .. } => self.abs(),
            Stage::VarAttrValues { attr, .. } => attr.range_start,
            Stage::Done | Stage::Failed => self.abs(),
        }
    }

    fn pump(&mut self) -> Result<()> {
        loop {
            if matches!(self.stage, Stage::Done | Stage::Failed) {
                return Ok(());
            }
            if !self.step()? {
                return Ok(());
            }
        }
    }

    fn step(&mut self) -> Result<bool> {
        let stage = std::mem::replace(&mut self.stage, Stage::Failed);
        let (progress, next) = match stage {
            Stage::Magic => self.step_magic()?,
            Stage::NumRecs => self.step_numrecs()?,
            Stage::DimList => self.step_dim_list()?,
            Stage::Dims {
                remaining,
                next,
                field_start,
            } => self.step_dimension(remaining, next, field_start)?,
            Stage::GlobalAttrs => self.step_global_attrs()?,
            Stage::GlobalAttrItems {
                remaining,
                next,
                field_start,
            } => self.step_global_attr_items(remaining, next, field_start)?,
            Stage::GlobalAttrValues {
                draft,
                left,
                remaining,
                next,
            } => self.step_global_attr_values(draft, left, remaining, next)?,
            Stage::VarList => self.step_var_list()?,
            Stage::VarInit { index, field_start } => self.step_var_init(index, field_start)?,
            Stage::VarDims {
                draft,
                remaining,
                field_start,
            } => self.step_var_dims(draft, remaining, field_start)?,
            Stage::VarAttrList { draft } => self.step_var_attr_list(draft)?,
            Stage::VarAttrs {
                draft,
                remaining,
                next,
                field_start,
            } => self.step_var_attrs(draft, remaining, next, field_start)?,
            Stage::VarAttrValues {
                draft,
                attr,
                left,
                remaining,
                next,
            } => self.step_var_attr_values(draft, attr, left, remaining, next)?,
            Stage::VarTail { draft, field_start } => self.step_var_tail(draft, field_start)?,
            Stage::Done => (false, Stage::Done),
            Stage::Failed => (false, Stage::Failed),
        };
        self.stage = next;
        Ok(progress)
    }

    fn step_magic(&mut self) -> Result<(bool, Stage)> {
        if self.avail() < 4 {
            return Ok((false, Stage::Magic));
        }
        let bytes = &self.buf[self.cursor..self.cursor + 4];
        for (i, expected) in (*b"CDF").into_iter().enumerate() {
            if bytes[i] != expected {
                return Err(self.invalid(i as u64, 0, "magic", "bad_magic", "not a NetCDF file"));
            }
        }
        let Some(format) = FileFormat::from_version(bytes[3]) else {
            return Err(self.invalid(
                3,
                0,
                "magic.version",
                "unsupported_version",
                format!("unsupported NetCDF version byte {}", bytes[3]),
            ));
        };
        self.format = Some(format);
        self.consume(4);
        Ok((true, Stage::NumRecs))
    }

    fn step_numrecs(&mut self) -> Result<(bool, Stage)> {
        let Some(raw) = self.peek_u32() else {
            return Ok((false, Stage::NumRecs));
        };
        if raw != STREAMING_RECORDS && raw & 0x8000_0000 != 0 {
            return Err(self.invalid(
                self.abs(),
                4,
                "numrecs",
                "negative_value",
                "numrecs must be non-negative or the streaming sentinel",
            ));
        }
        self.numrecs_raw = raw;
        self.consume(4);
        Ok((true, Stage::DimList))
    }

    fn step_dim_list(&mut self) -> Result<(bool, Stage)> {
        if self.avail() < 8 {
            return Ok((false, Stage::DimList));
        }
        let start = self.abs();
        let tag = self.peek_u32().unwrap();
        let count = u32::from_be_bytes(
            self.buf[self.cursor + 4..self.cursor + 8]
                .try_into()
                .unwrap(),
        );
        if count & 0x8000_0000 != 0 {
            return Err(self.invalid(
                start + 4,
                start,
                "dim_list.count",
                "negative_value",
                "dimension count must be non-negative",
            ));
        }
        if tag == 0 && count == 0 {
            self.consume(8);
            return Ok((true, Stage::GlobalAttrs));
        }
        if tag != MAGIC_DIMENSION {
            return Err(self.invalid(
                start,
                start,
                "dim_list.tag",
                "bad_tag",
                format!("expected dimension-list tag 10, got {tag}"),
            ));
        }
        if count > MAX_ITEMS {
            return Err(self.limit(
                start,
                start,
                "dim_list.count",
                "too_many_items",
                "dimension count exceeds parser limit",
            ));
        }
        self.consume(8);
        if count == 0 {
            Ok((true, Stage::GlobalAttrs))
        } else {
            Ok((
                true,
                Stage::Dims {
                    remaining: count,
                    next: 0,
                    field_start: self.abs(),
                },
            ))
        }
    }

    fn step_dimension(
        &mut self,
        remaining: u32,
        next: u32,
        field_start: u64,
    ) -> Result<(bool, Stage)> {
        let Some((name, name_range, name_field_len)) =
            self.peek_name(field_start, "dimension.name")?
        else {
            return Ok((
                false,
                Stage::Dims {
                    remaining,
                    next,
                    field_start,
                },
            ));
        };
        if self.avail() < name_field_len + 4 {
            return Ok((
                false,
                Stage::Dims {
                    remaining,
                    next,
                    field_start,
                },
            ));
        }
        let length_offset = self.abs() + name_field_len as u64;
        let declared = u32::from_be_bytes(
            self.buf[self.cursor + name_field_len..self.cursor + name_field_len + 4]
                .try_into()
                .unwrap(),
        ) as u64;
        if declared & 0x8000_0000 != 0 {
            return Err(self.invalid(
                length_offset,
                field_start,
                "dimension.length",
                "negative_value",
                "dimension length must be non-negative",
            ));
        }
        self.consume(name_field_len + 4);

        let unlimited = declared == 0 && self.record_dim.is_none();
        if unlimited {
            self.record_dim = Some(next);
        }
        let dimension = Dimension {
            index: next,
            name,
            declared_length: declared,
            effective_length: if unlimited {
                self.record_count()
            } else {
                Some(declared)
            },
            unlimited,
            zero_length: declared == 0 && !unlimited,
            name_range,
            length_offset,
        };
        self.dimensions.push(dimension);
        let remaining = remaining - 1;
        if remaining == 0 {
            Ok((true, Stage::GlobalAttrs))
        } else {
            Ok((
                true,
                Stage::Dims {
                    remaining,
                    next: next + 1,
                    field_start: self.abs(),
                },
            ))
        }
    }

    fn step_global_attrs(&mut self) -> Result<(bool, Stage)> {
        if self.avail() < 8 {
            return Ok((false, Stage::GlobalAttrs));
        }
        let start = self.abs();
        let tag = self.peek_u32().unwrap();
        let count = u32::from_be_bytes(
            self.buf[self.cursor + 4..self.cursor + 8]
                .try_into()
                .unwrap(),
        );
        if count & 0x8000_0000 != 0 {
            return Err(self.invalid(
                start + 4,
                start,
                "global_attrs.count",
                "negative_value",
                "attribute count must be non-negative",
            ));
        }
        if tag == 0 && count == 0 {
            self.consume(8);
            return Ok((true, Stage::VarList));
        }
        if tag != MAGIC_ATTRIBUTE {
            return Err(self.invalid(
                start,
                start,
                "global_attrs.tag",
                "bad_tag",
                format!("expected attribute-list tag 12, got {tag}"),
            ));
        }
        if count > MAX_ITEMS {
            return Err(self.limit(
                start,
                start,
                "global_attrs.count",
                "too_many_items",
                "global attribute count exceeds parser limit",
            ));
        }
        self.consume(8);
        if count == 0 {
            Ok((true, Stage::VarList))
        } else {
            Ok((
                true,
                Stage::GlobalAttrItems {
                    remaining: count,
                    next: 0,
                    field_start: self.abs(),
                },
            ))
        }
    }

    fn step_global_attr_items(
        &mut self,
        remaining: u32,
        next: u32,
        field_start: u64,
    ) -> Result<(bool, Stage)> {
        match self.try_parse_attr(next, field_start)? {
            AttrParse::NeedMore => Ok((
                false,
                Stage::GlobalAttrItems {
                    remaining,
                    next,
                    field_start,
                },
            )),
            AttrParse::Pending(draft, left) => Ok((
                true,
                Stage::GlobalAttrValues {
                    draft,
                    left,
                    remaining: remaining - 1,
                    next: next + 1,
                },
            )),
            AttrParse::Complete(attr) => {
                self.global_attributes.push(attr);
                let remaining = remaining - 1;
                if remaining == 0 {
                    Ok((true, Stage::VarList))
                } else {
                    Ok((
                        true,
                        Stage::GlobalAttrItems {
                            remaining,
                            next: next + 1,
                            field_start: self.abs(),
                        },
                    ))
                }
            }
        }
    }

    fn step_global_attr_values(
        &mut self,
        draft: AttrDraft,
        left: u64,
        remaining: u32,
        next: u32,
    ) -> Result<(bool, Stage)> {
        let take = left.min(self.avail() as u64);
        self.consume(take as usize);
        let left = left - take;
        if left != 0 {
            return Ok((
                take > 0,
                Stage::GlobalAttrValues {
                    draft,
                    left,
                    remaining,
                    next,
                },
            ));
        }
        self.global_attributes.push(finish_attr(draft));
        if remaining == 0 {
            Ok((true, Stage::VarList))
        } else {
            Ok((
                true,
                Stage::GlobalAttrItems {
                    remaining,
                    next,
                    field_start: self.abs(),
                },
            ))
        }
    }

    fn step_var_list(&mut self) -> Result<(bool, Stage)> {
        if self.avail() < 8 {
            return Ok((false, Stage::VarList));
        }
        let start = self.abs();
        let tag = self.peek_u32().unwrap();
        let count = u32::from_be_bytes(
            self.buf[self.cursor + 4..self.cursor + 8]
                .try_into()
                .unwrap(),
        );
        if count & 0x8000_0000 != 0 {
            return Err(self.invalid(
                start + 4,
                start,
                "var_list.count",
                "negative_value",
                "variable count must be non-negative",
            ));
        }
        if tag == 0 && count == 0 {
            self.consume(8);
            return Ok((true, Stage::Done));
        }
        if tag != MAGIC_VARIABLE {
            return Err(self.invalid(
                start,
                start,
                "var_list.tag",
                "bad_tag",
                format!("expected variable-list tag 11, got {tag}"),
            ));
        }
        if count > MAX_ITEMS {
            return Err(self.limit(
                start,
                start,
                "var_list.count",
                "too_many_items",
                "variable count exceeds parser limit",
            ));
        }
        self.consume(8);
        self.vars_remaining = count;
        if count == 0 {
            Ok((true, Stage::Done))
        } else {
            Ok((
                true,
                Stage::VarInit {
                    index: 0,
                    field_start: self.abs(),
                },
            ))
        }
    }

    fn step_var_init(&mut self, index: u32, field_start: u64) -> Result<(bool, Stage)> {
        let Some((name, name_range, name_field_len)) =
            self.peek_name(field_start, "variable.name")?
        else {
            return Ok((false, Stage::VarInit { index, field_start }));
        };
        if self.avail() < name_field_len + 4 {
            return Ok((false, Stage::VarInit { index, field_start }));
        }
        let rank = u32::from_be_bytes(
            self.buf[self.cursor + name_field_len..self.cursor + name_field_len + 4]
                .try_into()
                .unwrap(),
        );
        if rank & 0x8000_0000 != 0 {
            return Err(self.invalid(
                self.abs() + name_field_len as u64,
                field_start,
                "variable.rank",
                "negative_value",
                "variable rank must be non-negative",
            ));
        }
        if rank > MAX_RANK {
            return Err(self.limit(
                self.abs() + name_field_len as u64,
                field_start,
                "variable.rank",
                "rank_limit",
                "variable rank exceeds parser limit",
            ));
        }
        self.consume(name_field_len + 4);
        let draft = VarDraft {
            index,
            name,
            rank,
            dimids: Vec::with_capacity(rank.min(64) as usize),
            attributes: Vec::new(),
            name_range,
        };
        if rank == 0 {
            Ok((true, Stage::VarAttrList { draft }))
        } else {
            Ok((
                true,
                Stage::VarDims {
                    draft,
                    remaining: rank,
                    field_start: self.abs(),
                },
            ))
        }
    }

    fn step_var_dims(
        &mut self,
        mut draft: VarDraft,
        remaining: u32,
        field_start: u64,
    ) -> Result<(bool, Stage)> {
        if remaining == 0 {
            return Ok((true, Stage::VarAttrList { draft }));
        }
        if self.avail() < 4 {
            return Ok((
                false,
                Stage::VarDims {
                    draft,
                    remaining,
                    field_start,
                },
            ));
        }
        let dimid = self.peek_u32().unwrap();
        if dimid & 0x8000_0000 != 0 {
            return Err(self.invalid(
                self.abs(),
                field_start,
                "variable.dimid",
                "negative_value",
                "dimension id must be non-negative",
            ));
        }
        if dimid as usize >= self.dimensions.len() {
            return Err(self.invalid(
                self.abs(),
                field_start,
                "variable.dimid",
                "unknown_dimension",
                format!(
                    "dimension id {dimid} does not identify one of {} dimensions",
                    self.dimensions.len()
                ),
            ));
        }
        self.consume(4);
        draft.dimids.push(dimid);
        let remaining = remaining - 1;
        if remaining == 0 {
            Ok((true, Stage::VarAttrList { draft }))
        } else {
            Ok((
                true,
                Stage::VarDims {
                    draft,
                    remaining,
                    field_start: self.abs(),
                },
            ))
        }
    }

    fn step_var_attr_list(&mut self, draft: VarDraft) -> Result<(bool, Stage)> {
        if self.avail() < 8 {
            return Ok((false, Stage::VarAttrList { draft }));
        }
        let start = self.abs();
        let tag = self.peek_u32().unwrap();
        let count = u32::from_be_bytes(
            self.buf[self.cursor + 4..self.cursor + 8]
                .try_into()
                .unwrap(),
        );
        if tag == 0 && count == 0 {
            self.consume(8);
            return Ok((
                true,
                Stage::VarTail {
                    draft,
                    field_start: self.abs(),
                },
            ));
        }
        if tag != MAGIC_ATTRIBUTE {
            return Err(self.invalid(
                start,
                start,
                "variable.attrs.tag",
                "bad_tag",
                format!("expected variable attribute-list tag 12, got {tag}"),
            ));
        }
        if count > MAX_ITEMS {
            return Err(self.limit(
                start,
                start,
                "variable.attrs.count",
                "too_many_items",
                "variable attribute count exceeds parser limit",
            ));
        }
        self.consume(8);
        if count == 0 {
            Ok((
                true,
                Stage::VarTail {
                    draft,
                    field_start: self.abs(),
                },
            ))
        } else {
            Ok((
                true,
                Stage::VarAttrs {
                    draft,
                    remaining: count,
                    next: 0,
                    field_start: self.abs(),
                },
            ))
        }
    }

    fn step_var_attrs(
        &mut self,
        mut draft: VarDraft,
        remaining: u32,
        next: u32,
        field_start: u64,
    ) -> Result<(bool, Stage)> {
        match self.try_parse_attr(next, field_start)? {
            AttrParse::NeedMore => Ok((
                false,
                Stage::VarAttrs {
                    draft,
                    remaining,
                    next,
                    field_start,
                },
            )),
            AttrParse::Pending(attr, left) => Ok((
                true,
                Stage::VarAttrValues {
                    draft,
                    attr,
                    left,
                    remaining: remaining - 1,
                    next: next + 1,
                },
            )),
            AttrParse::Complete(attr) => {
                draft.attributes.push(attr);
                let remaining = remaining - 1;
                if remaining == 0 {
                    Ok((
                        true,
                        Stage::VarTail {
                            draft,
                            field_start: self.abs(),
                        },
                    ))
                } else {
                    Ok((
                        true,
                        Stage::VarAttrs {
                            draft,
                            remaining,
                            next: next + 1,
                            field_start: self.abs(),
                        },
                    ))
                }
            }
        }
    }

    fn step_var_attr_values(
        &mut self,
        mut draft: VarDraft,
        attr: AttrDraft,
        left: u64,
        remaining: u32,
        next: u32,
    ) -> Result<(bool, Stage)> {
        let take = left.min(self.avail() as u64);
        self.consume(take as usize);
        let left = left - take;
        if left != 0 {
            return Ok((
                take > 0,
                Stage::VarAttrValues {
                    draft,
                    attr,
                    left,
                    remaining,
                    next,
                },
            ));
        }
        draft.attributes.push(finish_attr(attr));
        if remaining == 0 {
            Ok((
                true,
                Stage::VarTail {
                    draft,
                    field_start: self.abs(),
                },
            ))
        } else {
            Ok((
                true,
                Stage::VarAttrs {
                    draft,
                    remaining,
                    next,
                    field_start: self.abs(),
                },
            ))
        }
    }

    fn step_var_tail(&mut self, draft: VarDraft, field_start: u64) -> Result<(bool, Stage)> {
        let offset_size = self.format.map_or(4, |f| f.offset_size as usize);
        let needed = 8 + offset_size;
        if self.avail() < needed {
            return Ok((false, Stage::VarTail { draft, field_start }));
        }
        let type_offset = self.abs();
        let type_code = self.peek_u32().unwrap();
        let Some((type_name, element_size)) = type_info(type_code) else {
            return Err(self.invalid(
                type_offset,
                field_start,
                "variable.type",
                "unknown_type",
                format!("unknown NetCDF type code {type_code}"),
            ));
        };
        let vsize_offset = type_offset + 4;
        let declared_vsize = u32::from_be_bytes(
            self.buf[self.cursor + 4..self.cursor + 8]
                .try_into()
                .unwrap(),
        ) as u64;
        if declared_vsize & 0x8000_0000 != 0 && declared_vsize != u32::MAX as u64 {
            return Err(self.invalid(
                vsize_offset,
                field_start,
                "variable.vsize",
                "negative_value",
                "vsize must be non-negative or the large-variable sentinel",
            ));
        }
        let begin = if offset_size == 4 {
            let value = u32::from_be_bytes(
                self.buf[self.cursor + 8..self.cursor + 12]
                    .try_into()
                    .unwrap(),
            ) as u64;
            if value & 0x8000_0000 != 0 {
                return Err(self.invalid(
                    type_offset + 8,
                    field_start,
                    "variable.begin",
                    "negative_value",
                    "classic data offset must be non-negative",
                ));
            }
            value
        } else {
            let value = u64::from_be_bytes(
                self.buf[self.cursor + 8..self.cursor + 16]
                    .try_into()
                    .unwrap(),
            );
            if value & (1u64 << 63) != 0 {
                return Err(self.invalid(
                    type_offset + 8,
                    field_start,
                    "variable.begin",
                    "negative_value",
                    "64-bit data offset must be non-negative",
                ));
            }
            value
        };
        let begin_offset = type_offset + 8;
        self.consume(needed);

        let record = draft
            .dimids
            .first()
            .is_some_and(|id| Some(*id) == self.record_dim);
        let value_bytes = self.variable_value_bytes(&draft.dimids, element_size, record)?;
        let computed_vsize = round4(value_bytes);
        let record_slab_size = computed_vsize;
        let dimension_names = draft
            .dimids
            .iter()
            .map(|id| self.dimensions[*id as usize].name.clone())
            .collect();
        let variable = Variable {
            index: draft.index,
            name: draft.name,
            rank: draft.rank,
            dimids: draft.dimids,
            dimension_names,
            attributes: draft.attributes,
            type_code,
            type_name,
            element_size,
            declared_vsize,
            computed_vsize,
            value_bytes,
            begin,
            begin_offset,
            record,
            record_offset: 0,
            record_slab_size,
            data_range: ByteRange::new(begin, begin.saturating_add(computed_vsize)),
            name_range: draft.name_range,
            type_offset,
            vsize_offset,
        };
        self.variables.push(variable);
        self.vars_remaining -= 1;
        if self.vars_remaining == 0 {
            Ok((true, Stage::Done))
        } else {
            Ok((
                true,
                Stage::VarInit {
                    index: draft.index + 1,
                    field_start: self.abs(),
                },
            ))
        }
    }

    fn peek_name(
        &mut self,
        field_start: u64,
        field: &'static str,
    ) -> Result<Option<(String, ByteRange, usize)>> {
        if self.avail() < 4 {
            return Ok(None);
        }
        let length_offset = self.abs();
        let length = self.peek_u32().unwrap() as u64;
        if length > MAX_NAME {
            return Err(self.limit(
                length_offset,
                field_start,
                field,
                "name_limit",
                "name exceeds the bounded parser name limit",
            ));
        }
        let field_len = 4usize
            .checked_add(length as usize)
            .and_then(|n| n.checked_add(padding(length) as usize))
            .ok_or_else(|| {
                self.limit(
                    length_offset,
                    field_start,
                    field,
                    "size_overflow",
                    "name length overflows the address space",
                )
            })?;
        if self.avail() < field_len {
            return Ok(None);
        }
        let raw = &self.buf[self.cursor + 4..self.cursor + 4 + length as usize];
        let name = match std::str::from_utf8(raw) {
            Ok(name) => name.to_owned(),
            Err(err) => {
                let offset = self.abs() + 4 + err.valid_up_to() as u64;
                return Err(self.invalid(
                    offset,
                    field_start,
                    field,
                    "invalid_utf8",
                    "name is not valid UTF-8",
                ));
            }
        };
        let end = self.abs() + field_len as u64;
        Ok(Some((name, ByteRange::new(field_start, end), field_len)))
    }

    fn try_parse_attr(&mut self, index: u32, field_start: u64) -> Result<AttrParse> {
        let Some((name, _name_range, name_field_len)) =
            self.peek_name(field_start, "attribute.name")?
        else {
            return Ok(AttrParse::NeedMore);
        };
        if self.avail() < name_field_len + 8 {
            return Ok(AttrParse::NeedMore);
        }
        let type_offset = self.abs() + name_field_len as u64;
        let length_offset = type_offset + 4;
        let type_code = u32::from_be_bytes(
            self.buf[self.cursor + name_field_len..self.cursor + name_field_len + 4]
                .try_into()
                .unwrap(),
        );
        let Some((type_name, element_size)) = type_info(type_code) else {
            return Err(self.invalid(
                type_offset,
                field_start,
                "attribute.type",
                "unknown_type",
                format!("unknown NetCDF type code {type_code}"),
            ));
        };
        let length = u32::from_be_bytes(
            self.buf[self.cursor + name_field_len + 4..self.cursor + name_field_len + 8]
                .try_into()
                .unwrap(),
        ) as u64;
        if length & 0x8000_0000 != 0 {
            return Err(self.invalid(
                length_offset,
                field_start,
                "attribute.length",
                "negative_value",
                "attribute length must be non-negative",
            ));
        }
        let value_bytes = length.checked_mul(element_size as u64).ok_or_else(|| {
            self.limit(
                length_offset,
                field_start,
                "attribute.length",
                "size_overflow",
                "attribute value size overflows a 64-bit offset",
            )
        })?;
        let padded = round4(value_bytes);
        let value_start = self.abs() + name_field_len as u64 + 8;
        let range_end = value_start.checked_add(padded).ok_or_else(|| {
            self.limit(
                length_offset,
                field_start,
                "attribute.length",
                "size_overflow",
                "attribute end offset overflows a 64-bit offset",
            )
        })?;
        let draft = AttrDraft {
            index,
            name,
            type_code,
            type_name,
            length,
            range_start: field_start,
            value_start,
            value_end: value_start.saturating_add(value_bytes),
            range_end,
            type_offset,
            length_offset,
        };
        let total = name_field_len as u64 + 8 + padded;
        if (self.avail() as u64) >= total {
            self.consume(total as usize);
            return Ok(AttrParse::Complete(finish_attr(draft)));
        }

        self.consume(name_field_len + 8);
        let take = padded.min(self.avail() as u64);
        self.consume(take as usize);
        Ok(AttrParse::Pending(draft, padded - take))
    }

    fn variable_value_bytes(&self, dimids: &[u32], element_size: u8, record: bool) -> Result<u64> {
        let mut product = 1u128;
        for (position, dimid) in dimids.iter().enumerate() {
            if record && position == 0 {
                continue;
            }
            product = product
                .checked_mul(self.dimensions[*dimid as usize].declared_length as u128)
                .ok_or_else(|| {
                    self.size_error("variable dimensions overflow a 64-bit byte count")
                })?;
        }
        let bytes = product
            .checked_mul(element_size as u128)
            .ok_or_else(|| self.size_error("variable size overflows 64 bits"))?;
        u64::try_from(bytes).map_err(|_| self.size_error("variable size exceeds 64-bit offsets"))
    }

    fn size_error(&self, message: &'static str) -> ParseError {
        ParseError::Limit(Issue::at(
            self.abs(),
            self.current_field_start(),
            "variable.size",
            "size_overflow",
            message,
        ))
    }

    fn invalid(
        &mut self,
        offset: u64,
        field_offset: u64,
        field: &'static str,
        code: &'static str,
        message: impl Into<String>,
    ) -> ParseError {
        let issue = Issue::at(offset, field_offset, field, code, message);
        self.first_error = Some(issue.clone());
        self.stage = Stage::Failed;
        ParseError::Invalid(issue)
    }

    fn limit(
        &mut self,
        offset: u64,
        field_offset: u64,
        field: &'static str,
        code: &'static str,
        message: impl Into<String>,
    ) -> ParseError {
        let issue = Issue::at(offset, field_offset, field, code, message);
        self.first_error = Some(issue.clone());
        self.stage = Stage::Failed;
        ParseError::Limit(issue)
    }

    fn record_count(&self) -> Option<u64> {
        if self.numrecs_raw == STREAMING_RECORDS {
            None
        } else {
            Some(self.numrecs_raw as u64)
        }
    }

    fn build_header(mut self, file_len: Option<u64>) -> Header {
        let mut dimensions = std::mem::take(&mut self.dimensions);
        let mut variables = std::mem::take(&mut self.variables);
        let streaming = self.numrecs_raw == STREAMING_RECORDS;
        let mut numrecs = self.record_count();

        let record_indices: Vec<usize> = variables
            .iter()
            .enumerate()
            .filter_map(|(index, var)| var.record.then_some(index))
            .collect();
        let single_special = record_indices.len() == 1
            && matches!(variables[record_indices[0]].type_code, 1 | 2 | 3);
        let mut record_size = 0u64;
        for &index in &record_indices {
            let slab = if single_special {
                variables[index].value_bytes
            } else {
                variables[index].computed_vsize
            };
            variables[index].record_slab_size = slab;
            variables[index].record_offset = record_size;
            variables[index].data_range = ByteRange::new(
                variables[index].begin,
                variables[index].begin.saturating_add(slab),
            );
            record_size = record_size.saturating_add(slab);
        }

        let record_start = record_indices
            .first()
            .map(|&index| variables[index].begin)
            .unwrap_or(0);
        if streaming {
            if let (Some(file_len), true) = (file_len, record_size > 0) {
                if file_len >= record_start {
                    numrecs = Some((file_len - record_start) / record_size);
                } else {
                    numrecs = Some(0);
                }
            }
        }
        let record_dim = self.record_dim;
        if let Some(id) = record_dim {
            if let Some(dim) = dimensions.get_mut(id as usize) {
                dim.effective_length = numrecs;
            }
        }
        let span = numrecs.map(|count| count.saturating_mul(record_size));
        let record = RecordLayout {
            dimension: record_dim,
            count: if record_dim.is_some() { numrecs } else { None },
            streaming,
            size: record_size,
            start: record_start,
            span,
        };

        Header {
            format: self.format.unwrap_or(FileFormat {
                version: 1,
                name: "classic",
                offset_size: 4,
            }),
            numrecs_raw: self.numrecs_raw,
            numrecs,
            header_end: self
                .header_end
                .unwrap_or_else(|| self.base + self.cursor as u64),
            dimensions,
            global_attributes: std::mem::take(&mut self.global_attributes),
            variables,
            record,
            first_error: self.first_error,
        }
    }
}

impl Default for HeaderParser {
    fn default() -> Self {
        Self::new()
    }
}

enum AttrParse {
    NeedMore,
    Pending(AttrDraft, u64),
    Complete(Attribute),
}

fn finish_attr(draft: AttrDraft) -> Attribute {
    Attribute {
        index: draft.index,
        name: draft.name,
        type_code: draft.type_code,
        type_name: draft.type_name,
        length: draft.length,
        range: ByteRange::new(draft.range_start, draft.range_end),
        value_range: ByteRange::new(draft.value_start, draft.value_end),
        type_offset: draft.type_offset,
        length_offset: draft.length_offset,
    }
}

fn type_info(code: u32) -> Option<(&'static str, u8)> {
    match code {
        1 => Some(("byte", 1)),
        2 => Some(("char", 1)),
        3 => Some(("short", 2)),
        4 => Some(("int", 4)),
        5 => Some(("float", 4)),
        6 => Some(("double", 8)),
        _ => None,
    }
}

fn padding(length: u64) -> u64 {
    (4 - length % 4) % 4
}

fn round4(value: u64) -> u64 {
    value.saturating_add(padding(value))
}
