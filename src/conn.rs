use crate::family::{self, FamilySpec};
use crate::types::*;
use crate::{
    align4, NLA_F_NESTED, NLA_HDR_LEN, NLA_TYPE_MASK, NLMSG_ALIGNTO, NLMSG_HDR_LEN, MAX_BUF_CAP,
    MAX_MSG_LEN, MAX_NEST_DEPTH,
};

/// One socket's parser state. All buffers, stream offsets and sequence
/// tracking live here, so concurrent connections are fully isolated.
#[derive(Debug)]
pub struct Connection {
    ident: ConnIdentity,
    spec: Option<&'static FamilySpec>,
    buf: Vec<u8>,
    /// Stream offset of `buf[0]`; all reported ranges are relative to it.
    base: usize,
    /// Alignment padding bytes of the previous message not yet consumed.
    pad: usize,
    last_seq: Option<u32>,
}

impl Connection {
    /// Creates a connection. Known families verify the negotiated version.
    pub fn new(id: u64, family: u16, version: u16) -> Result<Self, ConnError> {
        let spec = family::lookup(family);
        if let Some(spec) = spec {
            if !spec.versions.contains(&version) {
                return Err(ConnError::UnsupportedVersion {
                    family,
                    version,
                    supported: spec.versions,
                });
            }
        }
        Ok(Connection {
            ident: ConnIdentity { id, family, version },
            spec,
            buf: Vec::new(),
            base: 0,
            pad: 0,
            last_seq: None,
        })
    }

    pub fn identity(&self) -> ConnIdentity {
        self.ident
    }

    /// Bytes still buffered because the current message is incomplete.
    pub fn pending_bytes(&self) -> usize {
        self.buf.len()
    }

    pub fn last_seq(&self) -> Option<u32> {
        self.last_seq
    }

    /// Approximate retained state; always below `MAX_CONN_STATE`.
    pub fn state_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.buf.capacity()
    }

    /// Socket reconnect: drops any partial message and restarts stream
    /// offsets and sequence tracking from zero. Other connections are
    /// unaffected by construction.
    pub fn reconnect(&mut self) {
        self.buf.clear();
        self.base = 0;
        self.pad = 0;
        self.last_seq = None;
    }

    /// Feeds received bytes, returning events for every message that
    /// became complete and for every validation error. A truncated tail
    /// stays buffered; no half message is ever published.
    pub fn feed(&mut self, data: &[u8]) -> Vec<Event> {
        self.buf.extend_from_slice(data);
        let mut events = Vec::new();
        self.drain(&mut events);
        if self.buf.capacity() > MAX_BUF_CAP {
            let mut shrunk = Vec::with_capacity(MAX_BUF_CAP);
            shrunk.extend_from_slice(&self.buf);
            self.buf = shrunk;
        }
        events
    }

    fn drain(&mut self, events: &mut Vec<Event>) {
        let mut pos = 0usize;
        loop {
            if self.pad > 0 {
                let take = self.pad.min(self.buf.len() - pos);
                pos += take;
                self.pad -= take;
                if self.pad > 0 {
                    break;
                }
            }
            let avail = self.buf.len() - pos;
            if avail < NLMSG_HDR_LEN {
                break;
            }
            let len = u32::from_ne_bytes(self.buf[pos..pos + 4].try_into().unwrap()) as usize;
            if len < NLMSG_HDR_LEN {
                events.push(self.error(self.base + pos, ErrorKind::MsgLenTooSmall { len: len as u32 }));
                pos += NLMSG_ALIGNTO;
                continue;
            }
            if len > MAX_MSG_LEN {
                events.push(self.error(self.base + pos, ErrorKind::MsgLenTooLarge { len: len as u32 }));
                pos += NLMSG_ALIGNTO;
                continue;
            }
            if avail < len {
                break; // truncated message: wait for the rest
            }
            self.parse_message(pos, len, events);
            let aligned = align4(len);
            let take = aligned.min(self.buf.len() - pos);
            pos += take;
            self.pad = aligned - take;
        }
        self.buf.drain(..pos);
        self.base += pos;
    }

    fn error(&self, offset: usize, kind: ErrorKind) -> Event {
        Event::Error(ParseError {
            conn: self.ident,
            offset,
            kind,
        })
    }

    fn parse_message(&mut self, start: usize, len: usize, events: &mut Vec<Event>) {
        let hdr = &self.buf[start..start + NLMSG_HDR_LEN];
        let msg_type = u16::from_ne_bytes(hdr[4..6].try_into().unwrap());
        let flags = u16::from_ne_bytes(hdr[6..8].try_into().unwrap());
        let seq = u32::from_ne_bytes(hdr[8..12].try_into().unwrap());
        let port_id = u32::from_ne_bytes(hdr[12..16].try_into().unwrap());

        let mut attrs = Vec::new();
        let mut path = AttrPath::new();
        if self
            .parse_attrs(start + len, start + NLMSG_HDR_LEN, start + len, 0, &mut path, &mut attrs, events)
            .is_err()
        {
            return; // error already reported; message is not published
        }

        self.last_seq = Some(seq);
        events.push(Event::Message(ParsedMessage {
            conn: self.ident,
            seq,
            msg_type,
            action: family::resolve_action(self.spec, msg_type),
            flags,
            port_id,
            raw_range: self.base + start..self.base + start + align4(len),
            attrs,
        }));
    }

    #[allow(clippy::too_many_arguments)]
    fn parse_attrs(
        &self,
        msg_end: usize,
        mut pos: usize,
        end: usize,
        depth: usize,
        path: &mut AttrPath,
        out: &mut Vec<Attr>,
        events: &mut Vec<Event>,
    ) -> Result<(), ()> {
        while pos < end {
            let remaining = end - pos;
            if remaining < NLA_HDR_LEN {
                events.push(self.error(
                    self.base + pos,
                    ErrorKind::AttrHeaderTruncated { remaining },
                ));
                return Err(());
            }
            let nla_len =
                u16::from_ne_bytes(self.buf[pos..pos + 2].try_into().unwrap()) as usize;
            let nla_type = u16::from_ne_bytes(self.buf[pos + 2..pos + 4].try_into().unwrap());
            if nla_len < NLA_HDR_LEN {
                events.push(self.error(
                    self.base + pos,
                    ErrorKind::AttrLenTooSmall { len: nla_len as u16 },
                ));
                return Err(());
            }
            if nla_len > remaining {
                events.push(self.error(
                    self.base + pos,
                    ErrorKind::AttrOverrun {
                        len: nla_len as u16,
                        remaining,
                    },
                ));
                return Err(());
            }
            let ty = nla_type & NLA_TYPE_MASK;
            let nested = (nla_type & NLA_F_NESTED) != 0 || family::is_nested(self.spec, ty);
            let raw_end = (pos + align4(nla_len)).min(msg_end);
            path.push(ty);
            out.push(Attr {
                path: path.clone(),
                ty,
                nested,
                raw_range: self.base + pos..self.base + raw_end,
                value_range: self.base + pos + NLA_HDR_LEN..self.base + pos + nla_len,
                value: self.buf[pos + NLA_HDR_LEN..pos + nla_len].to_vec(),
            });
            if nested {
                if depth + 1 >= MAX_NEST_DEPTH {
                    events.push(self.error(
                        self.base + pos,
                        ErrorKind::NestingTooDeep { depth: depth + 1 },
                    ));
                    return Err(());
                }
                self.parse_attrs(msg_end, pos + NLA_HDR_LEN, pos + nla_len, depth + 1, path, out, events)?;
            }
            path.pop();
            pos = (pos + align4(nla_len)).min(end);
        }
        Ok(())
    }
}
