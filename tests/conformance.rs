use netlink_isolate::*;

fn msg(ty: u16, seq: u32, port: u32, payload: &[u8]) -> Vec<u8> {
    let len = NLMSG_HDR_LEN + payload.len();
    let mut v = Vec::new();
    v.extend_from_slice(&(len as u32).to_ne_bytes());
    v.extend_from_slice(&ty.to_ne_bytes());
    v.extend_from_slice(&0u16.to_ne_bytes());
    v.extend_from_slice(&seq.to_ne_bytes());
    v.extend_from_slice(&port.to_ne_bytes());
    v.extend_from_slice(payload);
    while v.len() % NLMSG_ALIGNTO != 0 {
        v.push(0);
    }
    v
}

fn attr(ty: u16, value: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&((NLA_HDR_LEN + value.len()) as u16).to_ne_bytes());
    v.extend_from_slice(&ty.to_ne_bytes());
    v.extend_from_slice(value);
    while v.len() % NLA_ALIGNTO != 0 {
        v.push(0);
    }
    v
}

fn nested(ty: u16, children: &[u8]) -> Vec<u8> {
    attr(ty | NLA_F_NESTED, children)
}

fn messages_of(events: &[Event], conn_id: u64) -> Vec<&ParsedMessage> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Message(m) if m.conn.id == conn_id => Some(m),
            _ => None,
        })
        .collect()
}

fn errors_of(events: &[Event]) -> Vec<&ParseError> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Error(e) => Some(e),
            _ => None,
        })
        .collect()
}

#[test]
fn interleaved_connections_stay_isolated() {
    let mut a = Connection::new(1, NETLINK_ROUTE, 0).unwrap();
    let mut b = Connection::new(2, NETLINK_GENERIC, 2).unwrap();

    let mut stream_a = Vec::new();
    let mut stream_b = Vec::new();
    for i in 0..50u32 {
        let payload = nested(18, &attr(1, &i.to_ne_bytes()));
        stream_a.extend_from_slice(&msg(16, 1000 + i, 11, &payload));
        stream_b.extend_from_slice(&msg(1, 2000 + i, 22, &attr(2, b"name")));
    }

    // Interleave awkward chunk sizes so messages split across feeds.
    let mut events = Vec::new();
    let (mut ia, mut ib) = (0usize, 0usize);
    let mut turn_a = true;
    while ia < stream_a.len() || ib < stream_b.len() {
        let (stream, idx, conn): (&Vec<u8>, &mut usize, &mut Connection) = if turn_a {
            (&stream_a, &mut ia, &mut a)
        } else {
            (&stream_b, &mut ib, &mut b)
        };
        let n = (7 + *idx % 29).min(stream.len() - *idx);
        events.extend(conn.feed(&stream[*idx..*idx + n]));
        *idx += n;
        turn_a = !turn_a;
    }

    let ma = messages_of(&events, 1);
    let mb = messages_of(&events, 2);
    assert_eq!(ma.len(), 50);
    assert_eq!(mb.len(), 50);
    for (i, m) in ma.iter().enumerate() {
        assert_eq!(m.conn, ConnIdentity { id: 1, family: 0, version: 0 });
        assert_eq!(m.seq, 1000 + i as u32);
        assert_eq!(m.action, Action::Known { ty: 16, name: "RTM_NEWLINK" });
        assert_eq!(m.attrs[0].path.to_string(), "18");
        assert_eq!(m.attrs[1].path.to_string(), "18.1");
        assert_eq!(m.attrs[1].value, (i as u32).to_ne_bytes());
    }
    for (i, m) in mb.iter().enumerate() {
        assert_eq!(m.conn, ConnIdentity { id: 2, family: 16, version: 2 });
        assert_eq!(m.seq, 2000 + i as u32);
        assert_eq!(m.action, Action::Known { ty: 1, name: "CTRL_CMD_NEWFAMILY" });
    }
    assert!(errors_of(&events).is_empty());
    assert_eq!(a.last_seq(), Some(1049));
    assert_eq!(b.last_seq(), Some(2049));
}

#[test]
fn zero_length_payload_and_attribute() {
    let mut c = Connection::new(1, NETLINK_ROUTE, 0).unwrap();
    let mut stream = msg(18, 1, 0, &[]); // no payload at all
    stream.extend_from_slice(&msg(17, 2, 0, &attr(3, &[]))); // empty attr value
    let events = c.feed(&stream);
    let msgs = messages_of(&events, 1);
    assert_eq!(msgs.len(), 2);
    assert!(msgs[0].attrs.is_empty());
    assert_eq!(msgs[0].raw_range, 0..16);
    assert_eq!(msgs[1].attrs.len(), 1);
    assert_eq!(msgs[1].attrs[0].value_range, 16 + 16 + 4..16 + 16 + 4);
    assert!(msgs[1].attrs[0].value.is_empty());
}

#[test]
fn unknown_family_parses_generically() {
    let mut c = Connection::new(9, 42, 7).unwrap();
    let events = c.feed(&msg(500, 1, 0, &attr(1, b"x")));
    let msgs = messages_of(&events, 9);
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].action, Action::Unknown { ty: 500 });
    assert_eq!(msgs[0].conn.family, 42);
    assert_eq!(msgs[0].conn.version, 7);
}

#[test]
fn unsupported_version_rejected() {
    let err = Connection::new(1, NETLINK_GENERIC, 9).unwrap_err();
    assert_eq!(
        err,
        ConnError::UnsupportedVersion {
            family: NETLINK_GENERIC,
            version: 9,
            supported: &[1, 2],
        }
    );
}

#[test]
fn deep_nesting_paths_and_ranges() {
    let inner = attr(4, b"x");
    let payload = nested(7, &nested(3, &nested(1, &inner)));
    let mut c = Connection::new(1, NETLINK_ROUTE, 0).unwrap();
    let events = c.feed(&msg(24, 5, 0, &payload));
    let msgs = messages_of(&events, 1);
    assert_eq!(msgs.len(), 1);
    let paths: Vec<String> = msgs[0].attrs.iter().map(|a| a.path.to_string()).collect();
    assert_eq!(paths, ["7", "7.3", "7.3.1", "7.3.1.4"]);
    let leaf = &msgs[0].attrs[3];
    assert_eq!(leaf.value, b"x");
    // Leaf value bytes must be covered by its own value range.
    assert_eq!(leaf.value_range.end - leaf.value_range.start, 1);
    // Every container's raw range covers its children.
    for w in msgs[0].attrs.windows(2) {
        assert!(w[0].raw_range.start <= w[1].raw_range.start);
        assert!(w[0].raw_range.end >= w[1].raw_range.end);
    }
}

#[test]
fn nesting_depth_limit_reports_offset() {
    // 33 nested containers exceed MAX_NEST_DEPTH (32).
    let mut payload = attr(1, b"z");
    for _ in 0..33 {
        payload = nested(2, &payload);
    }
    let mut c = Connection::new(1, NETLINK_ROUTE, 0).unwrap();
    let events = c.feed(&msg(24, 5, 0, &payload));
    assert!(messages_of(&events, 1).is_empty()); // no half message
    let errs = errors_of(&events);
    assert_eq!(errs.len(), 1);
    // Depth 32 container starts at 16 + 31 * 4 = 140.
    assert_eq!(errs[0].offset, 16 + 31 * 4);
    assert_eq!(errs[0].kind, ErrorKind::NestingTooDeep { depth: 32 });
    assert_eq!(errs[0].conn.id, 1);
}

#[test]
fn truncated_message_waits_and_stays_isolated() {
    let mut a = Connection::new(1, NETLINK_ROUTE, 0).unwrap();
    let mut b = Connection::new(2, NETLINK_ROUTE, 0).unwrap();
    let full = msg(16, 77, 0, &attr(1, b"hello"));
    let cut = full.len() - 3;
    assert!(a.feed(&full[..cut]).is_empty());
    assert_eq!(a.pending_bytes(), cut);
    // The other connection is unaffected by a's partial message.
    let events_b = b.feed(&msg(17, 88, 0, &[]));
    assert_eq!(messages_of(&events_b, 2).len(), 1);
    // Completing a's message emits exactly one message with the right seq.
    let events_a = a.feed(&full[cut..]);
    let msgs = messages_of(&events_a, 1);
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].seq, 77);
    assert_eq!(msgs[0].raw_range, 0..full.len());
    assert_eq!(a.pending_bytes(), 0);
}

#[test]
fn reconnect_resets_offsets_and_pending() {
    let mut c = Connection::new(1, NETLINK_ROUTE, 0).unwrap();
    let partial = &msg(16, 1, 0, &attr(1, b"abcdef"))[..20];
    assert!(c.feed(partial).is_empty());
    assert!(c.pending_bytes() > 0);
    c.reconnect();
    assert_eq!(c.pending_bytes(), 0);
    assert_eq!(c.last_seq(), None);
    let events = c.feed(&msg(16, 2, 0, &attr(1, b"q")));
    let msgs = messages_of(&events, 1);
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].seq, 2);
    assert_eq!(msgs[0].raw_range, 0..24); // offsets restart at zero
}

#[test]
fn padding_never_enters_value_ranges() {
    // Value of 5 bytes -> 3 padding bytes follow inside the aligned range.
    let payload = attr(9, b"12345");
    let mut c = Connection::new(1, NETLINK_ROUTE, 0).unwrap();
    let events = c.feed(&msg(20, 9, 0, &payload));
    let msgs = messages_of(&events, 1);
    let a = &msgs[0].attrs[0];
    assert_eq!(a.value, b"12345");
    assert_eq!(a.value_range, 20..25); // header 16 + attr header 4
    assert_eq!(a.raw_range, 16..28); // aligned: 4 + 5 -> 12
    assert_eq!(msgs[0].raw_range, 0..28);
}

#[test]
fn error_offsets_are_connection_relative() {
    let good = msg(16, 1, 0, &attr(1, b"ab")); // 24 bytes aligned
    assert_eq!(good.len(), 24);
    // Bad attr: claims 40 bytes but only 8 remain in the payload.
    let mut bad_payload = Vec::new();
    bad_payload.extend_from_slice(&40u16.to_ne_bytes());
    bad_payload.extend_from_slice(&5u16.to_ne_bytes());
    bad_payload.extend_from_slice(b"xy");
    bad_payload.extend_from_slice(&[0, 0]);
    let bad = msg(17, 2, 0, &bad_payload);

    let mut c = Connection::new(3, NETLINK_ROUTE, 0).unwrap();
    let mut stream = good;
    stream.extend_from_slice(&bad);
    let events = c.feed(&stream);
    assert_eq!(messages_of(&events, 3).len(), 1); // only the good message
    let errs = errors_of(&events);
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].offset, 24 + 16); // second message's first attr
    assert_eq!(
        errs[0].kind,
        ErrorKind::AttrOverrun { len: 40, remaining: 8 }
    );
    assert_eq!(errs[0].conn.id, 3);
}

#[test]
fn tiny_attr_length_is_an_error() {
    let mut payload = Vec::new();
    payload.extend_from_slice(&2u16.to_ne_bytes()); // nla_len < header
    payload.extend_from_slice(&1u16.to_ne_bytes());
    let mut c = Connection::new(1, NETLINK_ROUTE, 0).unwrap();
    let events = c.feed(&msg(16, 1, 0, &payload));
    assert!(messages_of(&events, 1).is_empty());
    let errs = errors_of(&events);
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].offset, 16);
    assert_eq!(errs[0].kind, ErrorKind::AttrLenTooSmall { len: 2 });
}

#[test]
fn per_connection_state_stays_under_limit() {
    let mut c = Connection::new(1, NETLINK_ROUTE, 0).unwrap();
    // Push a large, awkwardly chunked stream through one connection.
    let mut stream = Vec::new();
    for i in 0..2000u32 {
        stream.extend_from_slice(&msg(16, i, 0, &attr(1, &[0u8; 100])));
    }
    for chunk in stream.chunks(8191) {
        c.feed(chunk);
        assert!(c.state_bytes() < MAX_CONN_STATE, "state={}", c.state_bytes());
    }
    // A permanently truncated tail is bounded too.
    let big = msg(16, 1, 0, &[0u8; 60_000]);
    c.feed(&big[..big.len() - 1]);
    assert!(c.pending_bytes() <= MAX_MSG_LEN);
    assert!(c.state_bytes() < MAX_CONN_STATE);
}
