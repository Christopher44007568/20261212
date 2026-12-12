use std::env;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::process::ExitCode;

use blockstream_parser::{BlockStreamParser, Event, RangeInfo, TransactionInfo};

const BUFFER_SIZE: usize = 64 * 1024;

fn main() -> ExitCode {
    let options = match Options::parse(env::args().skip(1)) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("blockstream-scan: {message}");
            eprintln!("try 'blockstream-scan --help'");
            return ExitCode::from(1);
        }
    };
    if options.help {
        print_help();
        return ExitCode::SUCCESS;
    }

    let mut reader: Box<dyn Read> = match options.input {
        Some(path) => match File::open(&path) {
            Ok(file) => Box::new(file),
            Err(error) => {
                eprintln!("blockstream-scan: {path}: {error}");
                return ExitCode::from(1);
            }
        },
        None => Box::new(io::stdin().lock()),
    };

    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(BUFFER_SIZE, stdout.lock());
    let mut parser = BlockStreamParser::new();
    let mut input = vec![0u8; BUFFER_SIZE];
    let mut failed = false;

    loop {
        let read = match reader.read(&mut input) {
            Ok(0) => break,
            Ok(read) => read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => {
                eprintln!("blockstream-scan: read: {error}");
                return ExitCode::from(1);
            }
        };
        for event in parser.feed(&input[..read]) {
            failed |= matches!(event, Event::Error(_));
            if let Err(error) = write_event(&mut out, &event) {
                if error.kind() != io::ErrorKind::BrokenPipe {
                    eprintln!("blockstream-scan: write: {error}");
                }
                return ExitCode::from(1);
            }
        }
    }

    for event in parser.finish() {
        failed |= matches!(event, Event::Error(_));
        if let Err(error) = write_event(&mut out, &event) {
            if error.kind() != io::ErrorKind::BrokenPipe {
                eprintln!("blockstream-scan: write: {error}");
            }
            return ExitCode::from(1);
        }
    }
    if let Err(error) = out.flush()
        && error.kind() != io::ErrorKind::BrokenPipe
    {
        eprintln!("blockstream-scan: flush: {error}");
        return ExitCode::from(1);
    }

    if failed {
        ExitCode::from(2)
    } else {
        ExitCode::SUCCESS
    }
}

struct Options {
    input: Option<String>,
    help: bool,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            input: None,
            help: false,
        };
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "-h" | "--help" => options.help = true,
                "-i" | "--input" => {
                    let path = args.next().ok_or("missing path after --input")?;
                    if options.input.replace(path).is_some() {
                        return Err("more than one input was supplied".to_owned());
                    }
                }
                "--" => {
                    if let Some(path) = args.next()
                        && options.input.replace(path).is_some()
                    {
                        return Err("more than one input was supplied".to_owned());
                    }
                    if args.next().is_some() {
                        return Err("more than one input was supplied".to_owned());
                    }
                }
                "-" => {
                    if options.input.replace("-".to_owned()).is_some() {
                        return Err("more than one input was supplied".to_owned());
                    }
                }
                _ if arg.starts_with('-') => return Err(format!("unknown option: {arg}")),
                _ => {
                    if options.input.replace(arg).is_some() {
                        return Err("more than one input was supplied".to_owned());
                    }
                }
            }
        }
        Ok(options)
    }
}

fn print_help() {
    println!(
        "Usage: blockstream-scan [-i FILE] [FILE]\n\
         \n\
         Parse one or more concatenated Bitcoin blocks from FILE (or stdin).\n\
         Output is newline-delimited JSON. Absolute byte offsets are zero-based.\n\
         Exit status: 0 complete, 1 I/O/usage error, 2 malformed or truncated input."
    );
}

fn write_event<W: Write>(out: &mut W, event: &Event) -> io::Result<()> {
    match event {
        Event::Transaction(tx) => write_transaction(out, tx),
        Event::BlockEnd(block) => writeln!(
            out,
            concat!(
                "{{\"type\":\"block_end\",\"block\":{},\"start\":{},",
                "\"end\":{},\"tx_count\":{},\"empty\":{}}}"
            ),
            block.block, block.start, block.end, block.tx_count, block.empty
        ),
        Event::Error(error) => {
            write!(
                out,
                concat!(
                    "{{\"type\":\"error\",\"offset\":{},\"first_bad_offset\":{},",
                    "\"block\":{},\"tx_index\":"
                ),
                error.offset, error.offset, error.block
            )?;
            match error.tx_index {
                Some(index) => write!(out, "{index}")?,
                None => write!(out, "null")?,
            }
            write!(out, ",\"tx_start\":")?;
            match error.tx_start {
                Some(offset) => write!(out, "{offset}")?,
                None => write!(out, "null")?,
            }
            write!(out, ",\"kind\":\"{}\",\"message\":", error.kind.as_str())?;
            write_json_string(out, &error.message)?;
            writeln!(out, "}}")
        }
        Event::End {
            offset,
            blocks,
            transactions,
        } => writeln!(
            out,
            concat!(
                "{{\"type\":\"end\",\"offset\":{},\"blocks\":{},",
                "\"transactions\":{}}}"
            ),
            offset, blocks, transactions
        ),
    }
}

fn write_transaction<W: Write>(out: &mut W, tx: &TransactionInfo) -> io::Result<()> {
    write!(
        out,
        concat!(
            "{{\"type\":\"tx\",\"ordinal\":{},\"block\":{},\"index\":{},",
            "\"txid\":"
        ),
        tx.ordinal, tx.block, tx.index
    )?;
    write_hex_rev(out, &tx.txid)?;
    write!(out, ",\"wtxid\":")?;
    write_hex_rev(out, &tx.wtxid)?;
    write!(
        out,
        concat!(
            ",\"coinbase\":{},",
            "\"segwit\":{},\"start\":{},\"end\":{},",
            "\"locktime_start\":{},\"inputs\":"
        ),
        tx.coinbase, tx.segwit, tx.start, tx.end, tx.locktime_start
    )?;
    write_range(out, &tx.inputs)?;
    write!(out, ",\"outputs\":")?;
    write_range(out, &tx.outputs)?;
    write!(out, ",\"witness\":")?;
    match &tx.witness {
        Some(witness) => write_range(out, witness)?,
        None => write!(out, "null")?,
    }
    writeln!(out, "}}")
}

fn write_range<W: Write>(out: &mut W, range: &RangeInfo) -> io::Result<()> {
    write!(
        out,
        concat!(
            "{{\"count\":{},\"count_offset\":{},",
            "\"start\":{},\"end\":{}}}"
        ),
        range.count, range.count_offset, range.start, range.end
    )
}

fn write_hex_rev<W: Write>(out: &mut W, bytes: &[u8]) -> io::Result<()> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = [0u8; 64];
    assert!(bytes.len() <= encoded.len() / 2);
    for (index, byte) in bytes.iter().rev().enumerate() {
        encoded[index * 2] = HEX[(byte >> 4) as usize];
        encoded[index * 2 + 1] = HEX[(byte & 0x0f) as usize];
    }
    out.write_all(b"\"")?;
    out.write_all(&encoded[..bytes.len() * 2])?;
    out.write_all(b"\"")
}

fn write_json_string<W: Write>(out: &mut W, value: &str) -> io::Result<()> {
    out.write_all(b"\"")?;
    for ch in value.chars() {
        match ch {
            '"' => out.write_all(b"\\\"")?,
            '\\' => out.write_all(b"\\\\")?,
            '\n' => out.write_all(b"\\n")?,
            '\r' => out.write_all(b"\\r")?,
            '\t' => out.write_all(b"\\t")?,
            ch if ch < '\u{20}' => write!(out, "\\u{:04x}", ch as u32)?,
            ch => write!(out, "{ch}")?,
        }
    }
    out.write_all(b"\"")
}
