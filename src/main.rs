use std::fs::File;
use std::io::{self, Read, Write};
use std::time::Instant;

use ncstream::{HeaderParser, PushOutcome, to_json};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Command {
    Inspect,
    Bench,
}

struct Options {
    command: Command,
    path: String,
    chunk_size: usize,
    reverse: bool,
    compact: bool,
    stats: bool,
}

fn main() {
    let code = match run() {
        Ok(code) => code,
        Err(message) => {
            eprintln!("ncstream: {message}");
            1
        }
    };
    std::process::exit(code);
}

fn run() -> Result<i32, String> {
    let options = parse_args()?;
    match options.command {
        Command::Inspect => inspect(options),
        Command::Bench => bench(options),
    }
}

fn parse_args() -> Result<Options, String> {
    let mut command = Command::Inspect;
    let mut path = None;
    let mut chunk_size = 64 * 1024;
    let mut reverse = false;
    let mut compact = false;
    let mut stats = false;
    let mut args = std::env::args().skip(1);
    let mut positional = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!("ncstream {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "inspect" if positional.is_empty() => command = Command::Inspect,
            "bench" if positional.is_empty() => command = Command::Bench,
            "--chunk-size" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--chunk-size requires a value".to_owned())?;
                chunk_size = parse_size(&value)?;
            }
            "--reverse" => reverse = true,
            "--compact" => compact = true,
            "--stats" => stats = true,
            "-" => positional.push(arg),
            _ if arg.starts_with('-') => {
                return Err(format!("unknown option {arg}; use --help"));
            }
            _ => positional.push(arg),
        }
    }
    if !positional.is_empty() {
        path = Some(positional.remove(0));
    }
    if !positional.is_empty() {
        return Err("only one input file may be specified".to_owned());
    }
    let path = path.ok_or_else(|| "missing input file (use - for stdin)".to_owned())?;
    if chunk_size == 0 {
        return Err("--chunk-size must be positive".to_owned());
    }
    Ok(Options {
        command,
        path,
        chunk_size,
        reverse,
        compact,
        stats,
    })
}

fn parse_size(value: &str) -> Result<usize, String> {
    let (number, multiplier) = match value.as_bytes().last().copied() {
        Some(b'k' | b'K') => (&value[..value.len() - 1], 1024usize),
        Some(b'm' | b'M') => (&value[..value.len() - 1], 1024usize * 1024),
        Some(b'g' | b'G') => (&value[..value.len() - 1], 1024usize * 1024 * 1024),
        _ => (value, 1),
    };
    number
        .parse::<usize>()
        .ok()
        .and_then(|n| n.checked_mul(multiplier))
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("invalid byte size {value}"))
}

fn inspect(options: Options) -> Result<i32, String> {
    let (mut reader, file_len) = open_input(&options.path)?;
    let mut parser = HeaderParser::new();
    let mut buffer = vec![0u8; options.chunk_size];
    let mut chunks = Vec::new();
    let mut total_read = 0u64;
    let mut parse_error = None;

    loop {
        let count = reader
            .read(&mut buffer)
            .map_err(|err| format!("read {}: {err}", options.path))?;
        if count == 0 {
            break;
        }
        total_read += count as u64;
        if options.reverse {
            chunks.push(buffer[..count].to_vec());
            match parser.push(&buffer[..count]) {
                Ok(PushOutcome::HeaderComplete) => break,
                Ok(PushOutcome::NeedMore) => {}
                Err(err) => {
                    parse_error = Some(err.issue().clone());
                    break;
                }
            }
        } else {
            match parser.push(&buffer[..count]) {
                Ok(PushOutcome::HeaderComplete) => break,
                Ok(PushOutcome::NeedMore) => {}
                Err(err) => {
                    parse_error = Some(err.issue().clone());
                    break;
                }
            }
        }
    }

    if options.reverse && !chunks.is_empty() && parse_error.is_none() {
        let end = parser.bytes_consumed().min(total_read);
        let mut replay = HeaderParser::new();
        let mut offset = 0u64;
        let mut pieces = Vec::new();
        for chunk in &chunks {
            if offset >= end {
                break;
            }
            let take = (end - offset).min(chunk.len() as u64) as usize;
            pieces.push((offset, chunk[..take].to_vec()));
            offset += take as u64;
        }
        for (piece_offset, data) in pieces.into_iter().rev() {
            match replay.push_at(piece_offset, &data) {
                Ok(PushOutcome::HeaderComplete) => break,
                Ok(PushOutcome::NeedMore) => {}
                Err(err) => {
                    parse_error = Some(err.issue().clone());
                    break;
                }
            }
        }
        parser = replay;
    }

    let peak_state = parser.peak_state_bytes();
    let header = parser.finish(file_len);
    let json = to_json(&header, !options.compact);
    write_stdout(&json)?;
    if options.stats {
        eprintln!(
            "ncstream: read={} header_end={} parser_peak={}",
            total_read, header.header_end, peak_state
        );
    }
    let failed = parse_error.is_some() || header.first_error.is_some();
    Ok(if failed { 2 } else { 0 })
}

fn bench(options: Options) -> Result<i32, String> {
    let (mut reader, _) = open_input(&options.path)?;
    let mut parser = HeaderParser::new();
    let mut buffer = vec![0u8; options.chunk_size];
    let start = Instant::now();
    let mut total = 0u64;
    let mut header_end = None;
    loop {
        let count = reader
            .read(&mut buffer)
            .map_err(|err| format!("read {}: {err}", options.path))?;
        if count == 0 {
            break;
        }
        total += count as u64;
        if header_end.is_none() {
            match parser.push(&buffer[..count]) {
                Ok(PushOutcome::HeaderComplete) => {
                    header_end = Some(parser.bytes_consumed());
                }
                Ok(PushOutcome::NeedMore) => {}
                Err(err) => {
                    let issue = err.issue();
                    return Err(format!("{} at byte {}", issue.code, issue.offset));
                }
            }
        }
    }
    let elapsed = start.elapsed();
    let seconds = elapsed.as_secs_f64();
    let mib = total as f64 / (1024.0 * 1024.0);
    let rate = if seconds > 0.0 { mib / seconds } else { 0.0 };
    let header_end = header_end.unwrap_or_else(|| parser.bytes_consumed());
    println!(
        "{{\"bytes\":{},\"seconds\":{:.9},\"mib_per_second\":{:.3},\"header_end\":{}}}",
        total, seconds, rate, header_end
    );
    Ok(0)
}

fn open_input(path: &str) -> Result<(Box<dyn Read>, Option<u64>), String> {
    if path == "-" {
        return Ok((Box::new(io::stdin()), None));
    }
    let file = File::open(path).map_err(|err| format!("open {path}: {err}"))?;
    let len = file
        .metadata()
        .map_err(|err| format!("stat {path}: {err}"))?
        .len();
    Ok((Box::new(file), Some(len)))
}

fn write_stdout(text: &str) -> Result<(), String> {
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(text.as_bytes())
        .and_then(|_| stdout.flush())
        .map_err(|err| format!("write stdout: {err}"))
}

fn print_help() {
    println!(
        "\
ncstream - streaming NetCDF classic header inspector

USAGE:
  ncstream [inspect] [OPTIONS] <FILE|->
  ncstream bench [OPTIONS] <FILE|->

OPTIONS:
  --chunk-size <BYTES|K|M|G>  input/reassembly chunk size (default 64K)
  --reverse                   replay the header chunks in reverse order
  --compact                   emit single-line JSON
  --stats                     print parser counters to stderr
  -h, --help                  show this help
  -V, --version               show the version

OUTPUT:
  JSON describing dimensions, variable bindings, attribute byte ranges,
  record layout, exact data offsets, and the first error offset.
  Exit status is 0 for a complete valid header, 2 for a parse error.
"
    );
}
