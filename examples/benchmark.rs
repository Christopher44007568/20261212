use std::env;
use std::fs::File;
use std::io::{Read, stdin};
use std::time::Instant;

use blockstream_parser::{BlockStreamParser, Event};

fn main() -> std::io::Result<()> {
    let path = env::args().nth(1);
    let mut reader: Box<dyn Read> = match path {
        Some(path) => Box::new(File::open(path)?),
        None => Box::new(stdin()),
    };
    let mut parser = BlockStreamParser::new();
    let mut buffer = vec![0u8; 256 * 1024];
    let mut bytes = 0u64;
    let mut failed = false;
    let started = Instant::now();

    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        bytes += read as u64;
        for event in parser.feed(&buffer[..read]) {
            failed |= matches!(event, Event::Error(_));
        }
    }
    for event in parser.finish() {
        failed |= matches!(event, Event::Error(_));
    }

    let elapsed = started.elapsed().as_secs_f64();
    eprintln!(
        "{:.2} MiB/s, {:.3} s, {} bytes{}",
        bytes as f64 / (1024.0 * 1024.0) / elapsed,
        elapsed,
        bytes,
        if failed { ", failed" } else { "" }
    );
    Ok(())
}
