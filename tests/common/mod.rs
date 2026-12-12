#![allow(dead_code)]

use dns_stream::{parse_chunk_sequence, parse_tcp_stream};

pub struct DnsBuilder {
    buf: Vec<u8>,
    counts: [u16; 4],
}

impl DnsBuilder {
    pub fn new(id: u16, flags: u16) -> Self {
        let mut buf = vec![0u8; 12];
        buf[0..2].copy_from_slice(&id.to_be_bytes());
        buf[2..4].copy_from_slice(&flags.to_be_bytes());
        Self {
            buf,
            counts: [0; 4],
        }
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn append(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    pub fn encode_name(labels: &[&str]) -> Vec<u8> {
        let mut name = Vec::new();
        for label in labels {
            let bytes = label.as_bytes();
            assert!(bytes.len() <= 63, "label too long: {label}");
            name.push(bytes.len() as u8);
            name.extend_from_slice(bytes);
        }
        name.push(0);
        name
    }

    pub fn add_name(&mut self, labels: &[&str]) -> usize {
        let offset = self.len();
        self.append(&Self::encode_name(labels));
        offset
    }

    pub fn add_bytes(&mut self, bytes: &[u8]) -> usize {
        let offset = self.len();
        self.append(bytes);
        offset
    }

    pub fn pointer(target: usize) -> [u8; 2] {
        assert!(target < 0x4000);
        (0xc000 | target as u16).to_be_bytes()
    }

    pub fn add_pointer(&mut self, target: usize) -> usize {
        let offset = self.len();
        self.append(&Self::pointer(target));
        offset
    }

    pub fn add_question(&mut self, name: &[u8], qtype: u16, qclass: u16) -> usize {
        let offset = self.len();
        self.append(name);
        self.append(&qtype.to_be_bytes());
        self.append(&qclass.to_be_bytes());
        self.counts[0] += 1;
        offset
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_record(
        &mut self,
        section: usize,
        name: &[u8],
        rtype: u16,
        rclass: u16,
        ttl: u32,
        rdata: &[u8],
    ) -> usize {
        let offset = self.len();
        self.append(name);
        self.append(&rtype.to_be_bytes());
        self.append(&rclass.to_be_bytes());
        self.append(&ttl.to_be_bytes());
        self.append(&(rdata.len() as u16).to_be_bytes());
        self.append(rdata);
        self.counts[section] += 1;
        offset
    }

    pub fn finish(mut self) -> Vec<u8> {
        for (index, count) in self.counts.iter().enumerate() {
            let start = 4 + index * 2;
            self.buf[start..start + 2].copy_from_slice(&count.to_be_bytes());
        }
        self.buf
    }
}

pub fn tcp_frame(message: &[u8]) -> Vec<u8> {
    let mut frame = (message.len() as u16).to_be_bytes().to_vec();
    frame.extend_from_slice(message);
    frame
}

pub fn chunked_equivalence(data: &[u8]) {
    let whole = parse_tcp_stream(data);
    for size in [1usize, 2, 3, 5, 7, 16, 64, 257, 1024, 4096] {
        let chunks: Vec<Vec<u8>> = data.chunks(size).map(<[u8]>::to_vec).collect();
        let refs: Vec<&[u8]> = chunks.iter().map(Vec::as_slice).collect();
        let split = parse_chunk_sequence(&refs);
        assert_eq!(
            split.frames, whole.frames,
            "chunk size {size} changed reports"
        );
        assert_eq!(split.input_bytes, whole.input_bytes);
    }

    let mut cuts = vec![0usize];
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut position = 0usize;
    while position < data.len() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let step = 1 + (state >> 33) as usize % 19;
        position = (position + step).min(data.len());
        cuts.push(position);
    }
    let chunks: Vec<&[u8]> = cuts
        .windows(2)
        .map(|window| &data[window[0]..window[1]])
        .collect();
    let split = parse_chunk_sequence(&chunks);
    assert_eq!(split.frames, whole.frames, "random cuts changed reports");
}

pub fn txt_rdata(chunks: &[&[u8]]) -> Vec<u8> {
    let mut rdata = Vec::new();
    for chunk in chunks {
        assert!(chunk.len() <= 255);
        rdata.push(chunk.len() as u8);
        rdata.extend_from_slice(chunk);
    }
    rdata
}
