use blockstream_parser::{BlockStreamParser, Event, RangeInfo, TransactionInfo};

fn varint(value: u64) -> Vec<u8> {
    match value {
        0..=0xfc => vec![value as u8],
        0xfd..=0xffff => {
            let mut out = vec![0xfd];
            out.extend_from_slice(&(value as u16).to_le_bytes());
            out
        }
        0x1_0000..=0xffff_ffff => {
            let mut out = vec![0xfe];
            out.extend_from_slice(&(value as u32).to_le_bytes());
            out
        }
        _ => {
            let mut out = vec![0xff];
            out.extend_from_slice(&value.to_le_bytes());
            out
        }
    }
}

fn append_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&varint(bytes.len() as u64));
    out.extend_from_slice(bytes);
}

fn coinbase_tx() -> Vec<u8> {
    let mut tx = Vec::new();
    tx.extend_from_slice(&1u32.to_le_bytes());
    tx.push(1);
    tx.extend_from_slice(&[0u8; 32]);
    tx.extend_from_slice(&u32::MAX.to_le_bytes());
    append_bytes(&mut tx, &[1, 2, 3]);
    tx.extend_from_slice(&u32::MAX.to_le_bytes());
    tx.push(1);
    tx.extend_from_slice(&1u64.to_le_bytes());
    append_bytes(&mut tx, &[0x51, 0x51]);
    tx.extend_from_slice(&0u32.to_le_bytes());
    tx
}

fn segwit_tx() -> Vec<u8> {
    segwit_tx_with_witness_swapped(false)
}

fn segwit_tx_with_witness_swapped(swapped: bool) -> Vec<u8> {
    let mut tx = Vec::new();
    tx.extend_from_slice(&2u32.to_le_bytes());
    tx.extend_from_slice(&[0, 1]);
    tx.push(2);

    tx.extend_from_slice(&[0x11; 32]);
    tx.extend_from_slice(&1u32.to_le_bytes());
    append_bytes(&mut tx, &[]);
    tx.extend_from_slice(&u32::MAX.to_le_bytes());

    tx.extend_from_slice(&[0x22; 32]);
    tx.extend_from_slice(&2u32.to_le_bytes());
    append_bytes(&mut tx, &[0xaa, 0xbb]);
    tx.extend_from_slice(&(u32::MAX - 1).to_le_bytes());

    tx.push(1);
    tx.extend_from_slice(&2u64.to_le_bytes());
    append_bytes(&mut tx, &[0x00, 0x14, 0xaa]);

    if swapped {
        tx.push(1);
        append_bytes(&mut tx, &[1, 2, 3]);
        tx.push(2);
        append_bytes(&mut tx, &[0xaa]);
        append_bytes(&mut tx, &[0xbb, 0xbb]);
    } else {
        tx.push(2);
        append_bytes(&mut tx, &[0xaa]);
        append_bytes(&mut tx, &[0xbb, 0xbb]);
        tx.push(1);
        append_bytes(&mut tx, &[1, 2, 3]);
    }
    tx.extend_from_slice(&0u32.to_le_bytes());
    tx
}

fn header_and_count(tx_count: u64) -> Vec<u8> {
    let mut block = vec![0u8; 80];
    block.extend_from_slice(&varint(tx_count));
    block
}

fn two_tx_block() -> Vec<u8> {
    let mut block = header_and_count(2);
    block.extend_from_slice(&coinbase_tx());
    block.extend_from_slice(&segwit_tx());
    block
}

fn parse_all(parser: &mut BlockStreamParser, data: &[u8], step: usize) -> Vec<Event> {
    let mut events = Vec::new();
    for chunk in data.chunks(step) {
        events.extend(parser.feed(chunk));
    }
    events.extend(parser.finish());
    events
}

fn transactions(events: &[Event]) -> Vec<TransactionInfo> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Transaction(tx) => Some(*tx),
            _ => None,
        })
        .collect()
}

#[test]
fn empty_block_is_a_complete_block() {
    let block = header_and_count(0);
    let events = parse_all(&mut BlockStreamParser::new(), &block, block.len());
    assert_eq!(
        events,
        vec![
            Event::BlockEnd(blockstream_parser::BlockEnd {
                block: 0,
                start: 0,
                end: 81,
                tx_count: 0,
                empty: true,
            }),
            Event::End {
                offset: 81,
                blocks: 1,
                transactions: 0,
            },
        ]
    );
}

#[test]
fn transaction_identity_ranges_and_coinbase_are_exact() {
    assert_eq!(
        hex(&coinbase_tx()),
        "01000000010000000000000000000000000000000000000000000000000000000000000000ffffffff03010203ffffffff01010000000000000002515100000000"
    );
    let block = two_tx_block();
    let events = parse_all(&mut BlockStreamParser::new(), &block, block.len());
    let txs = transactions(&events);
    assert_eq!(txs.len(), 2);

    let coinbase = txs[0];
    assert_eq!(coinbase.block, 0);
    assert_eq!(coinbase.index, 0);
    assert_eq!(
        hex_rev(&coinbase.txid),
        "c9bde565740f61cdccf5b72530f2b74d5d83920da28211ba1baaee5e3ac98537"
    );
    assert_eq!(hex_rev(&coinbase.wtxid), hex_rev(&coinbase.txid));
    assert!(coinbase.coinbase);
    assert!(!coinbase.segwit);
    assert_eq!(
        coinbase.inputs,
        RangeInfo {
            count: 1,
            count_offset: 85,
            start: 86,
            end: 130,
        }
    );
    assert_eq!(
        coinbase.outputs,
        RangeInfo {
            count: 1,
            count_offset: 130,
            start: 131,
            end: 142,
        }
    );
    assert_eq!(coinbase.witness, None);
    assert_eq!(coinbase.locktime_start, 142);
    assert_eq!(coinbase.end, 146);

    let spend = txs[1];
    assert_eq!(spend.index, 1);
    assert!(!spend.coinbase);
    assert!(spend.segwit);
    assert_eq!(
        hex_rev(&spend.txid),
        "00b2c55d3670e32f3b57de13dd1afff6d04ff8b257d25eb95201295f1adea11c"
    );
    assert_eq!(
        hex_rev(&spend.wtxid),
        "6ded59727a8e3718996d6d26f684d910183d473b3399e3175b7dca7045d04558"
    );
    assert_eq!(
        spend.inputs,
        RangeInfo {
            count: 2,
            count_offset: 152,
            start: 153,
            end: 237,
        }
    );
    assert_eq!(
        spend.outputs,
        RangeInfo {
            count: 1,
            count_offset: 237,
            start: 238,
            end: 250,
        }
    );
    assert_eq!(
        spend.witness,
        Some(RangeInfo {
            count: 2,
            count_offset: 250,
            start: 250,
            end: 261,
        })
    );
    assert_eq!(spend.locktime_start, 261);
    assert_eq!(spend.end, 265);
}

fn hex_rev(bytes: &[u8]) -> String {
    bytes
        .iter()
        .rev()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn every_chunk_boundary_produces_identical_events() {
    let block = two_tx_block();
    let whole = parse_all(&mut BlockStreamParser::new(), &block, block.len());
    for step in [1, 2, 3, 7, 16, 64] {
        let split = parse_all(&mut BlockStreamParser::new(), &block, step);
        assert_eq!(split, whole, "chunk size {step}");
    }
    assert_eq!(transactions(&whole).len(), 2);
}

#[test]
fn incomplete_transaction_is_not_published() {
    let block = two_tx_block();
    let cut = 146 + segwit_tx().len() - 1;
    let mut parser = BlockStreamParser::new();
    let first = parser.feed(&block[..cut]);
    assert_eq!(transactions(&first).len(), 1);
    assert!(first.iter().all(|event| !matches!(event, Event::Error(_))));

    let after = parser.finish();
    assert_eq!(transactions(&after).len(), 0);
    assert!(matches!(
        &after[..],
        [Event::Error(error)]
            if error.kind == blockstream_parser::ErrorKind::TruncatedTransaction
                && error.offset == cut as u64
                && error.tx_index == Some(1)
    ));
}

#[test]
fn resumed_chunks_keep_transaction_numbering() {
    let first = {
        let mut block = header_and_count(1);
        block.extend_from_slice(&coinbase_tx());
        block
    };
    let second = {
        let mut block = header_and_count(1);
        let mut tx = coinbase_tx();
        tx[50] ^= 1;
        block.extend_from_slice(&tx);
        block
    };
    let mut parser = BlockStreamParser::new();
    let mut events = parser.feed(&first[..91]);
    assert!(transactions(&events).is_empty());
    events.extend(parser.feed(&first[91..]));
    events.extend(parser.feed(&second[..73]));
    events.extend(parser.feed(&second[73..]));
    events.extend(parser.finish());

    let txs = transactions(&events);
    assert_eq!(txs.len(), 2);
    assert_eq!((txs[0].ordinal, txs[0].block, txs[0].index), (0, 0, 0));
    assert_eq!((txs[1].ordinal, txs[1].block, txs[1].index), (1, 1, 0));
}

#[test]
fn duplicate_identity_is_rejected_at_the_second_transaction() {
    let mut block = header_and_count(2);
    block.extend_from_slice(&coinbase_tx());
    block.extend_from_slice(&coinbase_tx());
    let events = parse_all(&mut BlockStreamParser::new(), &block, 13);
    assert_eq!(transactions(&events).len(), 1);
    assert!(matches!(
        events.last(),
        Some(Event::Error(error))
            if error.kind == blockstream_parser::ErrorKind::DuplicateTxid
                && error.offset == 146
                && error.tx_index == Some(1)
    ));
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::BlockEnd(_)))
    );
}

#[test]
fn empty_input_lists_never_succeed() {
    let mut legacy = header_and_count(1);
    legacy.extend_from_slice(&1u32.to_le_bytes());
    legacy.extend_from_slice(&[0, 0]);
    let events = parse_all(&mut BlockStreamParser::new(), &legacy, 5);
    assert!(matches!(
        events.last(),
        Some(Event::Error(error))
            if error.kind == blockstream_parser::ErrorKind::EmptyInputs
                && error.offset == 85
    ));

    let mut witness = header_and_count(1);
    witness.extend_from_slice(&1u32.to_le_bytes());
    witness.extend_from_slice(&[0, 1, 0]);
    let events = parse_all(&mut BlockStreamParser::new(), &witness, 2);
    assert!(matches!(
        events.last(),
        Some(Event::Error(error))
            if error.kind == blockstream_parser::ErrorKind::EmptyInputs
                && error.offset == 87
    ));
    assert!(transactions(&events).is_empty());
}

#[test]
fn truncated_tail_reports_eof_without_partial_publish() {
    let mut block = header_and_count(1);
    let tx = coinbase_tx();
    block.extend_from_slice(&tx[..tx.len() - 2]);
    let events = parse_all(&mut BlockStreamParser::new(), &block, 29);
    assert!(transactions(&events).is_empty());
    assert!(matches!(
        events.last(),
        Some(Event::Error(error))
            if error.kind == blockstream_parser::ErrorKind::TruncatedTransaction
                && error.offset == block.len() as u64
                && error.tx_start == Some(81)
    ));
}

#[test]
fn non_canonical_varints_are_rejected_at_their_first_byte() {
    let mut block = vec![0u8; 80];
    block.extend_from_slice(&[0xfd, 0x01, 0x00]);
    let events = parse_all(&mut BlockStreamParser::new(), &block, 4);
    assert!(matches!(
        events.last(),
        Some(Event::Error(error))
            if error.kind == blockstream_parser::ErrorKind::NonCanonicalVarint
                && error.offset == 80
    ));
}

#[test]
fn multi_byte_varints_drive_script_ranges() {
    let script_sig = vec![0xa5; 253];
    let script_pubkey = vec![0x51; 65_536];
    let mut tx = Vec::new();
    tx.extend_from_slice(&1u32.to_le_bytes());
    tx.push(1);
    tx.extend_from_slice(&[0u8; 32]);
    tx.extend_from_slice(&u32::MAX.to_le_bytes());
    append_bytes(&mut tx, &script_sig);
    tx.extend_from_slice(&u32::MAX.to_le_bytes());
    tx.push(1);
    tx.extend_from_slice(&1u64.to_le_bytes());
    append_bytes(&mut tx, &script_pubkey);
    tx.extend_from_slice(&0u32.to_le_bytes());

    let mut block = header_and_count(1);
    block.extend_from_slice(&tx);
    let mut parser = BlockStreamParser::new();
    let mut events = Vec::new();
    for chunk in block.chunks(4093) {
        events.extend(parser.feed(chunk));
        assert!(parser.buffered_bytes() < 128 * 1024);
    }
    events.extend(parser.finish());
    let txs = transactions(&events);
    assert_eq!(txs.len(), 1);
    assert_eq!(txs[0].inputs.count_offset, 85);
    assert_eq!(txs[0].inputs.start, 86);
    assert_eq!(txs[0].inputs.end, 382);
    assert_eq!(txs[0].outputs.count_offset, 382);
    assert_eq!(txs[0].outputs.start, 383);
    assert_eq!(txs[0].outputs.end, 65_932);
    assert!(matches!(events.last(), Some(Event::End { .. })));
}

#[test]
fn witness_reassignment_changes_wtxid_but_not_txid() {
    let original = {
        let mut block = header_and_count(1);
        block.extend_from_slice(&segwit_tx_with_witness_swapped(false));
        block
    };
    let swapped = {
        let mut block = header_and_count(1);
        block.extend_from_slice(&segwit_tx_with_witness_swapped(true));
        block
    };
    let first = parse_all(&mut BlockStreamParser::new(), &original, 11);
    let second = parse_all(&mut BlockStreamParser::new(), &swapped, 13);
    let first = transactions(&first)[0];
    let second = transactions(&second)[0];
    assert_eq!(first.txid, second.txid);
    assert_ne!(first.wtxid, second.wtxid);
    assert_eq!(first.witness.unwrap(), second.witness.unwrap());
}
