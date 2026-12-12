use std::fmt;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByteRange {
    pub start: usize,
    pub end: usize,
}

impl ByteRange {
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    pub fn shifted(self, delta: usize) -> Self {
        Self {
            start: self.start + delta,
            end: self.end + delta,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointerHop {
    /// Message-relative offset of the two-byte compression pointer.
    pub offset: usize,
    /// Message-relative target carried by that pointer.
    pub target: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NameInfo {
    /// Raw labels, preserving every byte. JSON output renders these as
    /// Latin-1 strings and also includes hexadecimal labels.
    pub labels: Vec<Vec<u8>>,
    /// Complete encoded name field, message-relative. The end includes the
    /// first compression pointer or the root zero byte.
    pub wire_range: ByteRange,
    /// Every pointer edge followed while resolving this name, in order.
    pub pointer_path: Vec<PointerHop>,
    pub compressed: bool,
}

impl NameInfo {
    pub fn display_name(&self) -> String {
        self.labels
            .iter()
            .map(|label| label.iter().map(|&byte| byte as char).collect::<String>())
            .collect::<Vec<_>>()
            .join(".")
    }

    pub fn labels_hex(&self) -> Vec<String> {
        self.labels
            .iter()
            .map(|label| hex::encode_lower(label))
            .collect()
    }
}

pub mod hex {
    pub fn encode_lower(bytes: &[u8]) -> String {
        const TABLE: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            out.push(TABLE[(byte >> 4) as usize] as char);
            out.push(TABLE[(byte & 0x0f) as usize] as char);
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    Question,
    Answer,
    Authority,
    Additional,
}

impl Section {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Question => "question",
            Self::Answer => "answer",
            Self::Authority => "authority",
            Self::Additional => "additional",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DnsHeader {
    pub id: u16,
    pub flags: u16,
    pub qdcount: u16,
    pub ancount: u16,
    pub nscount: u16,
    pub arcount: u16,
}

impl DnsHeader {
    pub fn is_response(self) -> bool {
        self.flags & 0x8000 != 0
    }

    pub fn rcode(self) -> u8 {
        (self.flags & 0x000f) as u8
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Question {
    pub name: NameInfo,
    pub qtype: u16,
    pub qclass: u16,
    pub range: ByteRange,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RDataName {
    pub name: NameInfo,
    pub range: ByteRange,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TxtChunk {
    pub range: ByteRange,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecordData {
    pub raw: Vec<u8>,
    pub name: Option<RDataName>,
    pub txt_chunks: Vec<TxtChunk>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceRecord {
    pub section: Section,
    /// Zero-based ordinal within its section.
    pub ordinal: usize,
    pub name: NameInfo,
    pub rtype: u16,
    pub rclass: u16,
    pub ttl: u32,
    pub rdlength: u16,
    /// Whole RR from NAME through RDATA, message-relative.
    pub range: ByteRange,
    pub name_range: ByteRange,
    pub rdata_range: ByteRange,
    pub data: RecordData,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    HeaderTruncated {
        available: usize,
        needed: usize,
    },
    CountMismatch {
        section: Section,
        declared: u16,
        parsed: usize,
    },
    NameTruncated {
        offset: usize,
    },
    LabelTooLong {
        offset: usize,
        length: u8,
    },
    ReservedLabelTag {
        offset: usize,
        tag: u8,
    },
    PointerOutOfBounds {
        offset: usize,
        target: usize,
    },
    PointerCycle {
        offset: usize,
        target: usize,
    },
    QuestionHeaderTruncated {
        offset: usize,
    },
    RecordHeaderTruncated {
        offset: usize,
    },
    RdataOverrun {
        offset: usize,
        rdlength: usize,
        available: usize,
    },
    TxtLengthOverrun {
        offset: usize,
        length: usize,
        remaining: usize,
    },
    TrailingBytes {
        offset: usize,
        remaining: usize,
    },
    StreamHeaderTruncated {
        available: usize,
    },
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HeaderTruncated { available, needed } => write!(
                f,
                "DNS header truncated: {available} bytes available, {needed} required"
            ),
            Self::CountMismatch {
                section,
                declared,
                parsed,
            } => write!(
                f,
                "{} count declares {declared} but only {parsed} complete items parsed",
                section.as_str()
            ),
            Self::NameTruncated { offset } => {
                write!(f, "name encoding truncated at offset {offset}")
            }
            Self::LabelTooLong { offset, length } => {
                write!(f, "label length {length} at offset {offset} exceeds 63")
            }
            Self::ReservedLabelTag { offset, tag } => {
                write!(f, "reserved label tag 0x{tag:02x} at offset {offset}")
            }
            Self::PointerOutOfBounds { offset, target } => {
                write!(
                    f,
                    "pointer at {offset} targets out-of-range offset {target}"
                )
            }
            Self::PointerCycle { offset, target } => {
                write!(f, "compression pointer cycle at {offset} -> {target}")
            }
            Self::QuestionHeaderTruncated { offset } => {
                write!(f, "question TYPE/CLASS truncated at offset {offset}")
            }
            Self::RecordHeaderTruncated { offset } => {
                write!(f, "RR TYPE/CLASS/TTL/RDLENGTH truncated at offset {offset}")
            }
            Self::RdataOverrun {
                offset,
                rdlength,
                available,
            } => write!(
                f,
                "RDATA at {offset} declares {rdlength} bytes but only {available} remain"
            ),
            Self::TxtLengthOverrun {
                offset,
                length,
                remaining,
            } => write!(
                f,
                "TXT character string length {length} at {offset} exceeds {remaining} remaining"
            ),
            Self::TrailingBytes { offset, remaining } => write!(
                f,
                "{remaining} trailing byte(s) remain after declared sections at offset {offset}"
            ),
            Self::StreamHeaderTruncated { available } => {
                write!(f, "TCP length prefix truncated after {available} bytes")
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    /// Message-relative offset of the first invalid or unreadable position.
    pub offset: usize,
    pub kind: ErrorKind,
    pub pointer_path: Vec<PointerHop>,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "offset {}: {}", self.offset, self.kind)
    }
}

impl std::error::Error for ParseError {}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MessageReport {
    /// Absolute stream offset corresponding to message byte zero. For a
    /// standalone block parse this is zero.
    pub base: usize,
    pub header: Option<DnsHeader>,
    pub questions: Vec<Question>,
    pub records: Vec<ResourceRecord>,
    pub error: Option<ParseError>,
}

impl MessageReport {
    pub fn is_ok(&self) -> bool {
        self.error.is_none()
    }

    /// Absolute first bad offset in the enclosing byte stream.
    pub fn first_bad_offset(&self) -> Option<usize> {
        self.error.as_ref().map(|error| self.base + error.offset)
    }

    /// Message-relative first bad offset.
    pub fn first_bad_message_offset(&self) -> Option<usize> {
        self.error.as_ref().map(|error| error.offset)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameReport {
    pub index: usize,
    /// Absolute offset of the two-byte TCP length prefix.
    pub frame_start: usize,
    /// Absolute offset of DNS message byte zero.
    pub message_start: usize,
    pub declared_length: Option<usize>,
    pub available_length: usize,
    pub complete_frame: bool,
    pub report: MessageReport,
}

impl FrameReport {
    pub fn first_bad_offset(&self) -> Option<usize> {
        self.report.first_bad_offset().or_else(|| {
            (!self.complete_frame).then_some(self.message_start + self.available_length)
        })
    }
}

pub fn type_name(rtype: u16) -> &'static str {
    match rtype {
        1 => "A",
        2 => "NS",
        3 => "MD",
        4 => "MF",
        5 => "CNAME",
        6 => "SOA",
        7 => "MB",
        8 => "MG",
        9 => "MR",
        10 => "NULL",
        11 => "WKS",
        12 => "PTR",
        13 => "HINFO",
        14 => "MINFO",
        15 => "MX",
        16 => "TXT",
        17 => "RP",
        18 => "AFSDB",
        24 => "SIG",
        25 => "KEY",
        28 => "AAAA",
        29 => "LOC",
        33 => "SRV",
        35 => "NAPTR",
        36 => "KX",
        37 => "CERT",
        39 => "DNAME",
        41 => "OPT",
        42 => "APL",
        43 => "DS",
        44 => "SSHFP",
        45 => "IPSECKEY",
        46 => "RRSIG",
        47 => "NSEC",
        48 => "DNSKEY",
        49 => "DHCID",
        50 => "NSEC3",
        51 => "NSEC3PARAM",
        52 => "TLSA",
        53 => "SMIMEA",
        55 => "HIP",
        59 => "CDS",
        60 => "CDNSKEY",
        61 => "OPENPGPKEY",
        62 => "CSYNC",
        63 => "ZONEMD",
        64 => "SVCB",
        65 => "HTTPS",
        99 => "SPF",
        108 => "EUI48",
        109 => "EUI64",
        249 => "TKEY",
        250 => "TSIG",
        251 => "IXFR",
        252 => "AXFR",
        255 => "ANY",
        256 => "URI",
        257 => "CAA",
        32768 => "TA",
        32769 => "DLV",
        _ => "UNKNOWN",
    }
}
