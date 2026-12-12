use std::collections::HashSet;
use std::mem;

use crate::sha256::{Sha256, sha256};

const HEADER_LEN: usize = 80;
const FEED_CHUNK: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    TruncatedBlockHeader,
    TruncatedTxCount,
    TruncatedTransaction,
    NonCanonicalVarint,
    InvalidWitnessFlag,
    EmptyInputs,
    EmptyOutputs,
    DuplicateTxid,
}

impl ErrorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TruncatedBlockHeader => "truncated_block_header",
            Self::TruncatedTxCount => "truncated_tx_count",
            Self::TruncatedTransaction => "truncated_transaction",
            Self::NonCanonicalVarint => "non_canonical_varint",
            Self::InvalidWitnessFlag => "invalid_witness_flag",
            Self::EmptyInputs => "empty_inputs",
            Self::EmptyOutputs => "empty_outputs",
            Self::DuplicateTxid => "duplicate_txid",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub offset: u64,
    pub block: u64,
    pub tx_index: Option<u64>,
    pub tx_start: Option<u64>,
    pub kind: ErrorKind,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RangeInfo {
    pub count: u64,
    pub count_offset: u64,
    pub start: u64,
    pub end: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransactionInfo {
    pub ordinal: u64,
    pub block: u64,
    pub index: u64,
    pub txid: [u8; 32],
    pub wtxid: [u8; 32],
    pub coinbase: bool,
    pub segwit: bool,
    pub start: u64,
    pub end: u64,
    pub locktime_start: u64,
    pub inputs: RangeInfo,
    pub outputs: RangeInfo,
    pub witness: Option<RangeInfo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockEnd {
    pub block: u64,
    pub start: u64,
    pub end: u64,
    pub tx_count: u64,
    pub empty: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    Transaction(TransactionInfo),
    BlockEnd(BlockEnd),
    Error(ParseError),
    End {
        offset: u64,
        blocks: u64,
        transactions: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    BlockHeader,
    TxCount,
    TxVersion,
    InputCountOrMarker,
    SegwitFlag,
    InputCountAfterMarker,
    InputPrevHash,
    InputPrevIndex,
    InputScriptLen,
    InputScript,
    InputSequence,
    OutputCount,
    OutputValue,
    OutputScriptLen,
    OutputScript,
    WitnessLoop,
    WitnessItemCount,
    WitnessItemLen,
    WitnessItem,
    Locktime,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HashMode {
    None,
    Common,
    FullOnly,
}

enum VarintRead {
    Value { value: u64 },
    NeedMore,
    Invalid,
}

enum Step {
    Continue,
    NeedMore,
}

pub struct BlockStreamParser {
    phase: Phase,
    buf: Vec<u8>,
    pos: usize,
    offset: u64,
    block: u64,
    block_start: u64,
    block_tx_count: u64,
    tx_index: u64,
    tx_start: u64,
    input_count: u64,
    input_count_offset: u64,
    inputs_start: u64,
    inputs_end: u64,
    inputs_done: u64,
    first_prev_zero: bool,
    first_prev_index_max: bool,
    output_count: u64,
    output_count_offset: u64,
    outputs_start: u64,
    outputs_done: u64,
    outputs_end: u64,
    witness_start: u64,
    witness_done: u64,
    witness_items_remaining: u64,
    payload_remaining: u64,
    segwit: bool,
    marker_offset: u64,
    full_hash: Sha256,
    stripped_hash: Sha256,
    seen_txids: HashSet<[u8; 32]>,
    total_transactions: u64,
    finished: bool,
}

impl Default for BlockStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl BlockStreamParser {
    pub fn new() -> Self {
        Self {
            phase: Phase::BlockHeader,
            buf: Vec::with_capacity(FEED_CHUNK),
            pos: 0,
            offset: 0,
            block: 0,
            block_start: 0,
            block_tx_count: 0,
            tx_index: 0,
            tx_start: 0,
            input_count: 0,
            input_count_offset: 0,
            inputs_start: 0,
            inputs_end: 0,
            inputs_done: 0,
            first_prev_zero: false,
            first_prev_index_max: false,
            output_count: 0,
            output_count_offset: 0,
            outputs_start: 0,
            outputs_done: 0,
            outputs_end: 0,
            witness_start: 0,
            witness_done: 0,
            witness_items_remaining: 0,
            payload_remaining: 0,
            segwit: false,
            marker_offset: 0,
            full_hash: Sha256::new(),
            stripped_hash: Sha256::new(),
            seen_txids: HashSet::new(),
            total_transactions: 0,
            finished: false,
        }
    }

    /// Feed an arbitrary byte slice. Complete transactions are returned only
    /// after their locktime and witness data have both been consumed.
    pub fn feed(&mut self, input: &[u8]) -> Vec<Event> {
        let mut events = Vec::new();
        if self.finished || self.phase == Phase::Failed {
            return events;
        }

        for chunk in input.chunks(FEED_CHUNK) {
            self.compact_buffer();
            self.buf.extend_from_slice(chunk);
            self.pump(&mut events);
            if self.phase == Phase::Failed {
                break;
            }
        }
        events
    }

    /// Signal end of input and obtain the final `End` or `Error` event.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        if self.finished || self.phase == Phase::Failed {
            return events;
        }

        self.pump(&mut events);
        if self.phase == Phase::Failed {
            return events;
        }

        if self.phase == Phase::BlockHeader && self.buffered_bytes() == 0 {
            self.finished = true;
            events.push(Event::End {
                offset: self.offset,
                blocks: self.block,
                transactions: self.total_transactions,
            });
        } else {
            let kind = match self.phase {
                Phase::BlockHeader => ErrorKind::TruncatedBlockHeader,
                Phase::TxCount => ErrorKind::TruncatedTxCount,
                _ => ErrorKind::TruncatedTransaction,
            };
            let offset = self.offset + self.buffered_bytes() as u64;
            self.fail(&mut events, kind, offset, "input ended inside a block");
        }
        events
    }

    pub fn buffered_bytes(&self) -> usize {
        self.buf.len() - self.pos
    }

    pub fn byte_offset(&self) -> u64 {
        self.offset
    }

    fn pump(&mut self, events: &mut Vec<Event>) {
        while self.phase != Phase::Failed {
            let step = match self.phase {
                Phase::BlockHeader | Phase::TxCount | Phase::TxVersion => {
                    self.step_block_and_version(events)
                }
                Phase::InputCountOrMarker => self.step_input_count(events),
                Phase::SegwitFlag => self.step_segwit_flag(events),
                Phase::InputCountAfterMarker => self.step_witness_input_count(events),
                Phase::InputPrevHash
                | Phase::InputPrevIndex
                | Phase::InputScriptLen
                | Phase::InputScript
                | Phase::InputSequence => self.step_input(events),
                Phase::OutputCount
                | Phase::OutputValue
                | Phase::OutputScriptLen
                | Phase::OutputScript => self.step_output(events),
                Phase::WitnessLoop
                | Phase::WitnessItemCount
                | Phase::WitnessItemLen
                | Phase::WitnessItem => self.step_witness(events),
                Phase::Locktime => self.step_locktime(events),
                Phase::Failed => break,
            };
            if matches!(step, Step::NeedMore) {
                break;
            }
        }
    }

    fn compact_buffer(&mut self) {
        if self.pos == 0 {
            return;
        }
        if self.pos == self.buf.len() {
            self.buf.clear();
            self.pos = 0;
        } else {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
    }

    fn step_block_and_version(&mut self, events: &mut Vec<Event>) -> Step {
        match self.phase {
            Phase::BlockHeader => {
                if self.take_bytes::<HEADER_LEN>().is_none() {
                    return Step::NeedMore;
                }
                self.block_start = self.offset - HEADER_LEN as u64;
                self.phase = Phase::TxCount;
                Step::Continue
            }
            Phase::TxCount => match self.read_varint(HashMode::None) {
                VarintRead::NeedMore => Step::NeedMore,
                VarintRead::Invalid => {
                    self.fail(
                        events,
                        ErrorKind::NonCanonicalVarint,
                        self.offset,
                        "non-canonical transaction count",
                    );
                    Step::NeedMore
                }
                VarintRead::Value { value, .. } => {
                    self.block_tx_count = value;
                    self.tx_index = 0;
                    self.seen_txids.clear();
                    if value == 0 {
                        self.emit_block_end(events);
                    } else {
                        self.phase = Phase::TxVersion;
                    }
                    Step::Continue
                }
            },
            Phase::TxVersion => {
                let Some(version) = self.take_bytes::<4>() else {
                    return Step::NeedMore;
                };
                self.begin_transaction();
                self.hash_common(&version);
                self.phase = Phase::InputCountOrMarker;
                Step::Continue
            }
            _ => unreachable!("phase dispatch"),
        }
    }

    fn step_input_count(&mut self, events: &mut Vec<Event>) -> Step {
        let start = self.offset;
        match self.read_varint(HashMode::None) {
            VarintRead::NeedMore => Step::NeedMore,
            VarintRead::Invalid => {
                self.fail(
                    events,
                    ErrorKind::NonCanonicalVarint,
                    start,
                    "non-canonical input count",
                );
                Step::NeedMore
            }
            VarintRead::Value { value: 0, .. } => {
                self.marker_offset = start;
                self.phase = Phase::SegwitFlag;
                Step::Continue
            }
            VarintRead::Value { value, .. } => {
                self.hash_u64_varint_common(value);
                self.set_input_count(value, start);
                Step::Continue
            }
        }
    }

    fn step_segwit_flag(&mut self, events: &mut Vec<Event>) -> Step {
        let flag_offset = self.offset;
        let Some(flag) = self.take_bytes::<1>().map(|bytes| bytes[0]) else {
            return Step::NeedMore;
        };
        if flag == 0 {
            self.fail(
                events,
                ErrorKind::EmptyInputs,
                self.marker_offset,
                "transaction has an empty input list",
            );
            return Step::NeedMore;
        }
        if flag != 1 {
            self.fail(
                events,
                ErrorKind::InvalidWitnessFlag,
                flag_offset,
                "unsupported witness flag",
            );
            return Step::NeedMore;
        }
        self.segwit = true;
        self.full_hash.update(&[0, flag]);
        self.phase = Phase::InputCountAfterMarker;
        Step::Continue
    }

    fn step_witness_input_count(&mut self, events: &mut Vec<Event>) -> Step {
        let start = self.offset;
        match self.read_varint(HashMode::Common) {
            VarintRead::NeedMore => Step::NeedMore,
            VarintRead::Invalid => {
                self.fail(
                    events,
                    ErrorKind::NonCanonicalVarint,
                    start,
                    "non-canonical witness input count",
                );
                Step::NeedMore
            }
            VarintRead::Value { value: 0, .. } => {
                self.fail(
                    events,
                    ErrorKind::EmptyInputs,
                    start,
                    "witness transaction has an empty input list",
                );
                Step::NeedMore
            }
            VarintRead::Value { value, .. } => {
                self.set_input_count(value, start);
                Step::Continue
            }
        }
    }

    fn step_input(&mut self, _events: &mut Vec<Event>) -> Step {
        match self.phase {
            Phase::InputPrevHash => {
                let Some(prev_hash) = self.take_bytes::<32>() else {
                    return Step::NeedMore;
                };
                self.hash_common(&prev_hash);
                if self.inputs_done == 0 {
                    self.first_prev_zero = prev_hash.iter().all(|byte| *byte == 0);
                }
                self.phase = Phase::InputPrevIndex;
                Step::Continue
            }
            Phase::InputPrevIndex => {
                let Some(raw) = self.take_bytes::<4>() else {
                    return Step::NeedMore;
                };
                self.hash_common(&raw);
                if self.inputs_done == 0 {
                    self.first_prev_index_max = u32::from_le_bytes(raw) == u32::MAX;
                }
                self.phase = Phase::InputScriptLen;
                Step::Continue
            }
            Phase::InputScriptLen => {
                let start = self.offset;
                match self.read_varint(HashMode::Common) {
                    VarintRead::NeedMore => Step::NeedMore,
                    VarintRead::Invalid => {
                        self.fail(
                            _events,
                            ErrorKind::NonCanonicalVarint,
                            start,
                            "non-canonical scriptSig length",
                        );
                        Step::NeedMore
                    }
                    VarintRead::Value { value, .. } => {
                        self.payload_remaining = value;
                        self.phase = if value == 0 {
                            Phase::InputSequence
                        } else {
                            Phase::InputScript
                        };
                        Step::Continue
                    }
                }
            }
            Phase::InputScript => {
                if self.consume_payload(HashMode::Common) {
                    if self.payload_remaining == 0 {
                        self.phase = Phase::InputSequence;
                    }
                    Step::Continue
                } else {
                    Step::NeedMore
                }
            }
            Phase::InputSequence => {
                let Some(raw) = self.take_bytes::<4>() else {
                    return Step::NeedMore;
                };
                self.hash_common(&raw);
                self.inputs_done += 1;
                if self.inputs_done == self.input_count {
                    self.inputs_end = self.offset;
                    self.phase = Phase::OutputCount;
                } else {
                    self.phase = Phase::InputPrevHash;
                }
                Step::Continue
            }
            _ => unreachable!("input phase dispatch"),
        }
    }

    fn set_input_count(&mut self, value: u64, offset: u64) {
        self.input_count = value;
        self.input_count_offset = offset;
        self.inputs_start = self.offset;
        self.inputs_done = 0;
        self.first_prev_zero = false;
        self.first_prev_index_max = false;
        self.phase = Phase::InputPrevHash;
    }

    fn step_output(&mut self, events: &mut Vec<Event>) -> Step {
        match self.phase {
            Phase::OutputCount => {
                let start = self.offset;
                match self.read_varint(HashMode::Common) {
                    VarintRead::NeedMore => Step::NeedMore,
                    VarintRead::Invalid => {
                        self.fail(
                            events,
                            ErrorKind::NonCanonicalVarint,
                            start,
                            "non-canonical output count",
                        );
                        Step::NeedMore
                    }
                    VarintRead::Value { value: 0, .. } => {
                        self.fail(
                            events,
                            ErrorKind::EmptyOutputs,
                            start,
                            "transaction has an empty output list",
                        );
                        Step::NeedMore
                    }
                    VarintRead::Value { value, .. } => {
                        self.output_count = value;
                        self.output_count_offset = start;
                        self.outputs_start = self.offset;
                        self.outputs_done = 0;
                        self.phase = Phase::OutputValue;
                        Step::Continue
                    }
                }
            }
            Phase::OutputValue => {
                let Some(value) = self.take_bytes::<8>() else {
                    return Step::NeedMore;
                };
                self.hash_common(&value);
                self.phase = Phase::OutputScriptLen;
                Step::Continue
            }
            Phase::OutputScriptLen => {
                let start = self.offset;
                match self.read_varint(HashMode::Common) {
                    VarintRead::NeedMore => Step::NeedMore,
                    VarintRead::Invalid => {
                        self.fail(
                            events,
                            ErrorKind::NonCanonicalVarint,
                            start,
                            "non-canonical scriptPubKey length",
                        );
                        Step::NeedMore
                    }
                    VarintRead::Value { value, .. } => {
                        self.payload_remaining = value;
                        self.phase = if value == 0 {
                            Phase::OutputValue
                        } else {
                            Phase::OutputScript
                        };
                        if value == 0 {
                            self.finish_output();
                        }
                        Step::Continue
                    }
                }
            }
            Phase::OutputScript => {
                if self.consume_payload(HashMode::Common) {
                    if self.payload_remaining == 0 {
                        self.finish_output();
                    }
                    Step::Continue
                } else {
                    Step::NeedMore
                }
            }
            _ => unreachable!("output phase dispatch"),
        }
    }

    fn finish_output(&mut self) {
        self.outputs_done += 1;
        if self.outputs_done < self.output_count {
            self.phase = Phase::OutputValue;
            return;
        }

        self.outputs_end = self.offset;
        if self.segwit {
            self.witness_start = self.offset;
            self.witness_done = 0;
            self.phase = Phase::WitnessLoop;
        } else {
            self.phase = Phase::Locktime;
        }
    }

    fn step_witness(&mut self, events: &mut Vec<Event>) -> Step {
        match self.phase {
            Phase::WitnessLoop => {
                if self.witness_done == self.input_count {
                    self.phase = Phase::Locktime;
                } else {
                    self.phase = Phase::WitnessItemCount;
                }
                Step::Continue
            }
            Phase::WitnessItemCount => {
                let start = self.offset;
                match self.read_varint(HashMode::FullOnly) {
                    VarintRead::NeedMore => Step::NeedMore,
                    VarintRead::Invalid => {
                        self.fail(
                            events,
                            ErrorKind::NonCanonicalVarint,
                            start,
                            "non-canonical witness item count",
                        );
                        Step::NeedMore
                    }
                    VarintRead::Value { value, .. } => {
                        self.witness_items_remaining = value;
                        if value == 0 {
                            self.finish_witness_stack();
                        } else {
                            self.phase = Phase::WitnessItemLen;
                        }
                        Step::Continue
                    }
                }
            }
            Phase::WitnessItemLen => {
                let start = self.offset;
                match self.read_varint(HashMode::FullOnly) {
                    VarintRead::NeedMore => Step::NeedMore,
                    VarintRead::Invalid => {
                        self.fail(
                            events,
                            ErrorKind::NonCanonicalVarint,
                            start,
                            "non-canonical witness item length",
                        );
                        Step::NeedMore
                    }
                    VarintRead::Value { value, .. } => {
                        self.payload_remaining = value;
                        self.phase = Phase::WitnessItem;
                        Step::Continue
                    }
                }
            }
            Phase::WitnessItem => {
                if self.consume_payload(HashMode::FullOnly) {
                    if self.payload_remaining == 0 {
                        self.witness_items_remaining -= 1;
                        if self.witness_items_remaining == 0 {
                            self.finish_witness_stack();
                        } else {
                            self.phase = Phase::WitnessItemLen;
                        }
                    }
                    Step::Continue
                } else {
                    Step::NeedMore
                }
            }
            _ => unreachable!("witness phase dispatch"),
        }
    }

    fn finish_witness_stack(&mut self) {
        self.witness_done += 1;
        self.phase = Phase::WitnessLoop;
    }

    fn step_locktime(&mut self, _events: &mut Vec<Event>) -> Step {
        let Some(locktime) = self.take_bytes::<4>() else {
            return Step::NeedMore;
        };
        self.hash_common(&locktime);
        self.finish_transaction(_events);
        Step::Continue
    }

    fn begin_transaction(&mut self) {
        self.tx_start = self.offset - 4;
        self.input_count = 0;
        self.input_count_offset = 0;
        self.inputs_start = 0;
        self.inputs_end = 0;
        self.inputs_done = 0;
        self.first_prev_zero = false;
        self.first_prev_index_max = false;
        self.output_count = 0;
        self.output_count_offset = 0;
        self.outputs_start = 0;
        self.outputs_done = 0;
        self.outputs_end = 0;
        self.witness_start = 0;
        self.witness_done = 0;
        self.witness_items_remaining = 0;
        self.payload_remaining = 0;
        self.segwit = false;
        self.full_hash = Sha256::new();
        self.stripped_hash = Sha256::new();
    }

    fn finish_transaction(&mut self, events: &mut Vec<Event>) {
        let full_first = mem::replace(&mut self.full_hash, Sha256::new()).finalize();
        let stripped_first = mem::replace(&mut self.stripped_hash, Sha256::new()).finalize();
        let wtxid = sha256(&full_first);
        let txid = sha256(&stripped_first);
        let end = self.offset;
        let locktime_start = end - 4;
        let witness = if self.segwit {
            Some(RangeInfo {
                count: self.input_count,
                count_offset: self.witness_start,
                start: self.witness_start,
                end: locktime_start,
            })
        } else {
            None
        };
        let info = TransactionInfo {
            ordinal: self.total_transactions,
            block: self.block,
            index: self.tx_index,
            txid,
            wtxid,
            coinbase: self.input_count == 1 && self.first_prev_zero && self.first_prev_index_max,
            segwit: self.segwit,
            start: self.tx_start,
            end,
            locktime_start,
            inputs: RangeInfo {
                count: self.input_count,
                count_offset: self.input_count_offset,
                start: self.inputs_start,
                end: self.inputs_end,
            },
            outputs: RangeInfo {
                count: self.output_count,
                count_offset: self.output_count_offset,
                start: self.outputs_start,
                end: self.outputs_end,
            },
            witness,
        };

        if !self.seen_txids.insert(txid) {
            self.fail(
                events,
                ErrorKind::DuplicateTxid,
                self.tx_start,
                "duplicate transaction identity in block",
            );
            return;
        }

        events.push(Event::Transaction(info));
        self.total_transactions += 1;
        self.tx_index += 1;
        if self.tx_index == self.block_tx_count {
            self.emit_block_end(events);
        } else {
            self.phase = Phase::TxVersion;
        }
    }

    fn emit_block_end(&mut self, events: &mut Vec<Event>) {
        events.push(Event::BlockEnd(BlockEnd {
            block: self.block,
            start: self.block_start,
            end: self.offset,
            tx_count: self.block_tx_count,
            empty: self.block_tx_count == 0,
        }));
        self.block += 1;
        self.block_start = self.offset;
        self.block_tx_count = 0;
        self.tx_index = 0;
        self.seen_txids.clear();
        self.phase = Phase::BlockHeader;
    }

    fn read_varint(&mut self, mode: HashMode) -> VarintRead {
        let available = &self.buf[self.pos..];
        let Some(first) = available.first().copied() else {
            return VarintRead::NeedMore;
        };
        let (len, value) = match first {
            0x00..=0xfc => (1, first as u64),
            0xfd => {
                if available.len() < 3 {
                    return VarintRead::NeedMore;
                }
                let value = u16::from_le_bytes([available[1], available[2]]) as u64;
                if value < 0xfd {
                    return VarintRead::Invalid;
                }
                (3, value)
            }
            0xfe => {
                if available.len() < 5 {
                    return VarintRead::NeedMore;
                }
                let value =
                    u32::from_le_bytes([available[1], available[2], available[3], available[4]])
                        as u64;
                if value <= 0xffff {
                    return VarintRead::Invalid;
                }
                (5, value)
            }
            0xff => {
                if available.len() < 9 {
                    return VarintRead::NeedMore;
                }
                let value = u64::from_le_bytes([
                    available[1],
                    available[2],
                    available[3],
                    available[4],
                    available[5],
                    available[6],
                    available[7],
                    available[8],
                ]);
                if value <= 0xffff_ffff {
                    return VarintRead::Invalid;
                }
                (9, value)
            }
        };

        match mode {
            HashMode::None => {}
            HashMode::Common => {
                self.full_hash.update(&available[..len]);
                self.stripped_hash.update(&available[..len]);
            }
            HashMode::FullOnly => self.full_hash.update(&available[..len]),
        }
        self.pos += len;
        self.offset += len as u64;
        VarintRead::Value { value }
    }

    fn hash_u64_varint_common(&mut self, value: u64) {
        let mut bytes = [0u8; 9];
        let len = if value < 0xfd {
            bytes[0] = value as u8;
            1
        } else if value <= 0xffff {
            bytes[0] = 0xfd;
            bytes[1..3].copy_from_slice(&(value as u16).to_le_bytes());
            3
        } else if value <= 0xffff_ffff {
            bytes[0] = 0xfe;
            bytes[1..5].copy_from_slice(&(value as u32).to_le_bytes());
            5
        } else {
            bytes[0] = 0xff;
            bytes[1..9].copy_from_slice(&value.to_le_bytes());
            9
        };
        self.hash_common(&bytes[..len]);
    }

    fn take_bytes<const N: usize>(&mut self) -> Option<[u8; N]> {
        if self.buffered_bytes() < N {
            return None;
        }
        let bytes: [u8; N] = self.buf[self.pos..self.pos + N]
            .try_into()
            .expect("checked byte count");
        self.pos += N;
        self.offset += N as u64;
        Some(bytes)
    }

    fn consume_payload(&mut self, mode: HashMode) -> bool {
        if self.payload_remaining == 0 {
            return true;
        }
        let available = self.buffered_bytes();
        if available == 0 {
            return false;
        }
        let take = available.min(self.payload_remaining as usize);
        let end = self.pos + take;
        match mode {
            HashMode::None => {}
            HashMode::Common => {
                self.full_hash.update(&self.buf[self.pos..end]);
                self.stripped_hash.update(&self.buf[self.pos..end]);
            }
            HashMode::FullOnly => self.full_hash.update(&self.buf[self.pos..end]),
        }
        self.pos = end;
        self.offset += take as u64;
        self.payload_remaining -= take as u64;
        true
    }

    fn hash_common(&mut self, bytes: &[u8]) {
        self.full_hash.update(bytes);
        self.stripped_hash.update(bytes);
    }

    fn fail(&mut self, events: &mut Vec<Event>, kind: ErrorKind, offset: u64, message: &str) {
        let at_block_boundary = matches!(self.phase, Phase::BlockHeader | Phase::TxCount);
        self.phase = Phase::Failed;
        events.push(Event::Error(ParseError {
            offset,
            block: self.block,
            tx_index: (!at_block_boundary).then_some(self.tx_index),
            tx_start: (!at_block_boundary).then_some(self.tx_start),
            kind,
            message: message.to_owned(),
        }));
    }
}
