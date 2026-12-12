//! Fixed-buffer streaming reader over any `io::Read`.
//!
//! The reader never grows its buffer: callers read small fixed-size
//! headers into stack arrays and `skip` large bodies, so memory stays
//! bounded regardless of block size or input chunking.
use std::io::{self, Read};

pub const BUF_CAP: usize = 64 * 1024;

/// Buffered cursor over a byte stream with absolute position tracking.
pub struct StreamReader<R: Read> {
    inner: R,
    buf: Box<[u8; BUF_CAP]>,
    head: usize,
    tail: usize,
    consumed: u64,
    eof: bool,
}

impl<R: Read> StreamReader<R> {
    pub fn new(inner: R) -> Self {
        StreamReader {
            inner,
            buf: Box::new([0u8; BUF_CAP]),
            head: 0,
            tail: 0,
            consumed: 0,
            eof: false,
        }
    }

    /// Absolute offset of the next byte to be consumed.
    pub fn position(&self) -> u64 {
        self.consumed
    }

    fn available(&self) -> usize {
        self.tail - self.head
    }

    fn refill(&mut self) -> io::Result<()> {
        if self.eof {
            return Ok(());
        }
        if self.head > 0 {
            self.buf.copy_within(self.head..self.tail, 0);
            self.tail -= self.head;
            self.head = 0;
        }
        while self.tail < BUF_CAP {
            let n = self.inner.read(&mut self.buf[self.tail..])?;
            if n == 0 {
                self.eof = true;
                break;
            }
            self.tail += n;
        }
        Ok(())
    }

    /// Copy exactly `out.len()` bytes into `out`. Returns false on EOF
    /// before the buffer is filled (bytes consumed so far stay consumed).
    pub fn read_exact(&mut self, out: &mut [u8]) -> io::Result<bool> {
        let mut filled = 0usize;
        while filled < out.len() {
            if self.available() == 0 {
                self.refill()?;
                if self.available() == 0 {
                    return Ok(false);
                }
            }
            let take = (out.len() - filled).min(self.available());
            out[filled..filled + take]
                .copy_from_slice(&self.buf[self.head..self.head + take]);
            self.head += take;
            self.consumed += take as u64;
            filled += take;
        }
        Ok(true)
    }

    /// Discard `n` bytes without copying them anywhere.
    pub fn skip(&mut self, mut n: u64) -> io::Result<u64> {
        let mut skipped = 0u64;
        while n > 0 {
            if self.available() == 0 {
                self.refill()?;
                if self.available() == 0 {
                    break;
                }
            }
            let take = (n as usize).min(self.available());
            self.head += take;
            self.consumed += take as u64;
            n -= take as u64;
            skipped += take as u64;
        }
        Ok(skipped)
    }

    /// Look at up to `n` bytes ahead without consuming. Returns the
    /// number of bytes actually visible (may be less near EOF).
    pub fn peek(&mut self, n: usize) -> io::Result<&[u8]> {
        if self.available() < n && !self.eof {
            self.refill()?;
        }
        let end = self.head + n.min(self.available());
        Ok(&self.buf[self.head..end])
    }

    /// Consume `n` previously peeked bytes.
    pub fn consume(&mut self, n: usize) {
        debug_assert!(n <= self.available());
        self.head += n;
        self.consumed += n as u64;
    }

    /// Move the read position back by `n` bytes. Only valid while the
    /// bytes are still inside the buffer (i.e. `n` does not exceed the
    /// number of bytes consumed since the last refill compaction).
    pub fn rewind(&mut self, n: u64) {
        let n = n as usize;
        debug_assert!(n <= self.head);
        self.head -= n;
        self.consumed -= n as u64;
    }
}
