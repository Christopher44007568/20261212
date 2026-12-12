use std::collections::HashMap;

use crate::card::{parse_card, BLOCK_LEN, CARD_LEN};
use crate::model::{
    CardError, CardRecord, ContinuationGroup, ContinuationInfo, DuplicateInfo, HeaderReport,
    KeywordId, KeywordIdentity, ParseStats, Value, ValueType,
};

#[derive(Debug, Clone)]
struct KeywordState {
    first_card_index: u64,
    first_offset: u64,
    count: u32,
    latest_card_index: u64,
    latest_offset: u64,
    seen_types: Vec<ValueType>,
}

impl KeywordState {
    fn new(record: &CardRecord) -> Self {
        Self {
            first_card_index: record.card_index,
            first_offset: record.offset,
            count: 0,
            latest_card_index: record.card_index,
            latest_offset: record.offset,
            seen_types: vec![record.value_type],
        }
    }
}

#[derive(Debug)]
pub struct HeaderParser {
    frame: [u8; CARD_LEN],
    frame_len: usize,
    stream_offset: u64,
    bytes_seen: u64,
    complete_cards: u64,
    registries: HashMap<KeywordId, KeywordState>,
    registry_order: Vec<KeywordId>,
    groups: Vec<ContinuationGroup>,
    active_target: Option<CardRecord>,
    active_group: Option<usize>,
    active_sequence: u32,
    errors: Vec<CardError>,
    first_bad: Option<CardError>,
    truncated_tail: Option<CardError>,
    end_card_index: Option<u64>,
    end_offset: Option<u64>,
    peak_retained_bytes: usize,
}

impl HeaderParser {
    pub fn new() -> Self {
        Self {
            frame: [0; CARD_LEN],
            frame_len: 0,
            stream_offset: 0,
            bytes_seen: 0,
            complete_cards: 0,
            registries: HashMap::new(),
            registry_order: Vec::new(),
            groups: Vec::new(),
            active_target: None,
            active_group: None,
            active_sequence: 0,
            errors: Vec::new(),
            first_bad: None,
            truncated_tail: None,
            end_card_index: None,
            end_offset: None,
            peak_retained_bytes: 0,
        }
    }

    pub fn retained_bytes(&self) -> usize {
        let registry_bytes = self
            .registries
            .values()
            .map(|state| {
                std::mem::size_of::<KeywordId>()
                    + state.seen_types.capacity() * std::mem::size_of::<ValueType>()
                    + 64
            })
            .sum::<usize>();
        let group_bytes = self
            .groups
            .iter()
            .map(|group| {
                group.group_id.capacity()
                    + std::mem::size_of::<KeywordId>()
                    + group.merged_text.capacity()
                    + group
                        .fragments
                        .iter()
                        .map(|text| text.capacity())
                        .sum::<usize>()
                    + group.continuation_card_indices.capacity() * std::mem::size_of::<u64>()
            })
            .sum::<usize>();
        CARD_LEN
            + self.errors.capacity() * std::mem::size_of::<CardError>()
            + registry_bytes
            + group_bytes
    }

    fn note_peak(&mut self) {
        self.peak_retained_bytes = self.peak_retained_bytes.max(self.retained_bytes());
    }

    pub fn push_into(&mut self, chunk: &[u8], output: &mut Vec<CardRecord>) {
        self.bytes_seen = self.bytes_seen.saturating_add(chunk.len() as u64);
        let mut chunk_pos = 0;
        while chunk_pos < chunk.len() {
            let needed = CARD_LEN - self.frame_len;
            let take = needed.min(chunk.len() - chunk_pos);
            self.frame[self.frame_len..self.frame_len + take]
                .copy_from_slice(&chunk[chunk_pos..chunk_pos + take]);
            self.frame_len += take;
            self.stream_offset = self.stream_offset.saturating_add(take as u64);
            chunk_pos += take;

            if self.frame_len == CARD_LEN {
                let card_offset = self.stream_offset - CARD_LEN as u64;
                let card_index = self.complete_cards;
                let mut record = parse_card(&self.frame, card_offset, card_index);
                self.complete_cards += 1;
                self.register_keyword(&mut record);
                self.apply_continuation(&mut record);
                self.record_diagnostic(&record);
                if record.kind == crate::model::CardKind::End {
                    self.end_card_index = Some(card_index);
                    self.end_offset = Some(card_offset);
                }
                output.push(record);
                self.frame_len = 0;
                self.note_peak();
            }
        }
        self.note_peak();
    }

    fn record_diagnostic(&mut self, record: &CardRecord) {
        if let Some(error) = &record.error {
            if self.first_bad.is_none() {
                self.first_bad = Some(error.clone());
            }
            self.errors.push(error.clone());
        }
    }

    fn register_keyword(&mut self, record: &mut CardRecord) {
        if record.kind == crate::model::CardKind::Padding || record.keyword.as_str().is_empty() {
            return;
        }
        let key = record.keyword;
        let state = self.registries.entry(key).or_insert_with(|| {
            self.registry_order.push(key);
            KeywordState::new(record)
        });
        let occurrence = state.count + 1;
        state.count = occurrence;
        state.latest_card_index = record.card_index;
        state.latest_offset = record.offset;
        if !state.seen_types.contains(&record.value_type) {
            state.seen_types.push(record.value_type);
        }
        if occurrence > 1 {
            record.duplicate = Some(DuplicateInfo {
                key,
                occurrence,
                first_card_index: state.first_card_index,
                first_offset: state.first_offset,
                previous_count: occurrence - 1,
            });
        }
    }

    fn apply_continuation(&mut self, record: &mut CardRecord) {
        if record.kind == crate::model::CardKind::Continue {
            let fragment = match &record.value {
                Value::String(text) => text.clone(),
                _ => String::new(),
            };
            let Some(target) = self.active_target.clone() else {
                record.error.get_or_insert_with(|| CardError {
                    code: "orphan_continue".to_owned(),
                    message: "CONTINUE card has no preceding open string keyword".to_owned(),
                    card_index: record.card_index,
                    offset: record.offset,
                    column: None,
                    expected_length: Some(CARD_LEN),
                    actual_length: Some(record.card_length),
                });
                if record.error.is_some()
                    && record.error.as_ref().unwrap().code == "orphan_continue"
                {
                    record.kind = crate::model::CardKind::Bad;
                }
                return;
            };

            if let Some(group_index) = self.active_group {
                let group = &mut self.groups[group_index];
                group.continuation_card_indices.push(record.card_index);
                group.continuation_offsets.push(record.offset);
                group.fragments.push(fragment.clone());
                group.merged_text = join_continuation_text(&target.value, &group.fragments);
                self.active_sequence += 1;
                record.continuation = Some(ContinuationInfo {
                    group_id: group.group_id.clone(),
                    target_card_index: target.card_index,
                    target_keyword: target.keyword,
                    sequence: self.active_sequence,
                    attached: true,
                });
            } else {
                let group_id = format!("continuation:card-{:08}", target.card_index);
                let group = ContinuationGroup {
                    group_id: group_id.clone(),
                    keyword: target.keyword,
                    target_card_index: target.card_index,
                    target_offset: target.offset,
                    continuation_card_indices: vec![record.card_index],
                    continuation_offsets: vec![record.offset],
                    fragments: vec![fragment.clone()],
                    merged_text: join_continuation_text(&target.value, &[fragment]),
                    complete: false,
                };
                self.groups.push(group);
                self.active_group = Some(self.groups.len() - 1);
                self.active_sequence = 1;
                record.continuation = Some(ContinuationInfo {
                    group_id,
                    target_card_index: target.card_index,
                    target_keyword: target.keyword,
                    sequence: 1,
                    attached: true,
                });
            }
            return;
        }

        if let Some(group_index) = self.active_group.take() {
            self.groups[group_index].complete = true;
        }
        self.active_sequence = 0;
        if record.kind == crate::model::CardKind::Value && record.value_type == ValueType::String {
            self.active_target = Some(record.clone());
        } else {
            self.active_target = None;
        }
    }

    fn append_truncated_tail(&mut self, cards: &mut Vec<CardRecord>) {
        if self.frame_len == 0 {
            return;
        }
        let tail_offset = self.stream_offset - self.frame_len as u64;
        let card_index = self.complete_cards;
        let mut padded = [b' '; CARD_LEN];
        padded[..self.frame_len].copy_from_slice(&self.frame[..self.frame_len]);
        let mut record = parse_card(&padded, tail_offset, card_index);
        record.card_length = self.frame_len;
        record.end = self.stream_offset;
        record.kind = crate::model::CardKind::Bad;
        record.flags.push("truncated_tail");
        let error = CardError {
            code: "truncated_tail_card".to_owned(),
            message: format!(
                "final card is truncated: {}/{} bytes",
                self.frame_len, CARD_LEN
            ),
            card_index,
            offset: tail_offset,
            column: None,
            expected_length: Some(CARD_LEN),
            actual_length: Some(self.frame_len),
        };
        record.error = Some(error.clone());
        self.truncated_tail = Some(error.clone());
        if self.first_bad.is_none() {
            self.first_bad = Some(error);
        }
        self.errors.push(record.error.clone().unwrap());
        cards.push(record);
        self.frame_len = 0;
    }

    pub fn finish(mut self, mut cards: Vec<CardRecord>) -> HeaderReport {
        self.append_truncated_tail(&mut cards);
        if let Some(group_index) = self.active_group.take() {
            self.groups[group_index].complete = true;
        }

        let mut keywords = Vec::with_capacity(self.registry_order.len());
        for key in &self.registry_order {
            let state = &self.registries[key];
            let related: Vec<&CardRecord> =
                cards.iter().filter(|card| card.keyword == *key).collect();
            let value_types = related.iter().map(|card| card.value_type).collect();
            keywords.push(KeywordIdentity {
                key: *key,
                first_card_index: state.first_card_index,
                first_offset: state.first_offset,
                occurrence_count: state.count,
                card_indices: related.iter().map(|card| card.card_index).collect(),
                offsets: related.iter().map(|card| card.offset).collect(),
                value_types,
                latest_card_index: state.latest_card_index,
                latest_offset: state.latest_offset,
                duplicate: state.count > 1,
                type_changes: state.seen_types.len() > 1,
            });
        }

        let header_end_offset = match self.end_offset {
            Some(end_offset) => {
                let block_end = (end_offset / BLOCK_LEN as u64 + 1) * BLOCK_LEN as u64;
                if self.bytes_seen >= block_end {
                    Some(block_end)
                } else {
                    Some(end_offset + CARD_LEN as u64)
                }
            }
            None => None,
        };
        self.note_peak();
        let duplicate_keyword_count = self
            .registries
            .values()
            .filter(|state| state.count > 1)
            .count();
        let continuation_cards = cards
            .iter()
            .filter(|card| card.kind == crate::model::CardKind::Continue)
            .count();

        let ok = self.first_bad.is_none();
        HeaderReport {
            stats: ParseStats {
                bytes_seen: self.bytes_seen,
                complete_cards: self.complete_cards,
                keyword_count: self.registries.len(),
                duplicate_keyword_count,
                continuation_groups: self.groups.len(),
                continuation_cards,
                diagnostic_count: self.errors.len(),
                peak_retained_bytes: self.peak_retained_bytes,
            },
            cards,
            keywords,
            continuations: self.groups,
            errors: self.errors,
            first_bad_card: self.first_bad,
            end_card_index: self.end_card_index,
            header_end_offset,
            truncated_tail: self.truncated_tail,
            ok,
        }
    }
}

fn strip_continuation_marker(text: &str) -> &str {
    text.strip_suffix('&').unwrap_or(text)
}

fn join_continuation_text(target_value: &Value, fragments: &[String]) -> String {
    let base = match target_value {
        Value::String(text) => text.to_owned(),
        _ => String::new(),
    };
    let mut merged = strip_continuation_marker(&base).to_owned();
    for fragment in fragments {
        merged.push_str(strip_continuation_marker(fragment));
    }
    merged
}

impl Default for HeaderParser {
    fn default() -> Self {
        Self::new()
    }
}

pub fn parse_header(bytes: &[u8]) -> HeaderReport {
    let mut parser = HeaderParser::new();
    let mut cards = Vec::new();
    parser.push_into(bytes, &mut cards);
    parser.finish(cards)
}
