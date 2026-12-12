use std::io::{Read, Write};
use std::process::ExitCode;

use dns_stream::{frames_json, frames_ndjson, parse_tcp_stream, DnsStream};

const HELP: &str = r#"dns-stream — strict streaming DNS-over-TCP parser

USAGE:
  dns-stream [OPTIONS] [FILE]

FILE:
  Path to a concatenated DNS-over-TCP byte stream. Use "-" or omit FILE
  to read binary stdin.

OPTIONS:
  --format ndjson|json   Output one frame object per line (default) or a JSON array.
  --chunk-size N         Feed input in N-byte arbitrary chunks (default: 65536).
  --whole                Parse the complete buffer through the block-equivalent API.
  -h, --help             Show this help.

OUTPUT FIELDS:
  Questions and records include resolved names, type names, message-relative
  and absolute raw ranges, compression pointer paths, and first bad offsets.

EXIT CODES:
  0  All framed messages parsed successfully.
  2  Command-line or input error.
  3  At least one frame has a parse/truncation error; JSON output is still emitted.
"#;

fn main() -> ExitCode {
    match run() {
        Ok(bad_frames) => {
            if bad_frames > 0 {
                ExitCode::from(3)
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(error) => {
            eprintln!("dns-stream: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<usize, String> {
    let mut arguments = std::env::args().skip(1);
    let mut input_path: Option<String> = None;
    let mut format = "ndjson".to_string();
    let mut chunk_size = 65_536usize;
    let mut whole = false;

    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(0);
            }
            "--whole" => whole = true,
            "--format" => {
                format = arguments
                    .next()
                    .ok_or_else(|| "missing value for --format".to_string())?;
            }
            "--chunk-size" => {
                let value = arguments
                    .next()
                    .ok_or_else(|| "missing value for --chunk-size".to_string())?;
                chunk_size = parse_chunk_size(&value)?;
            }
            value if value.starts_with("--format=") => {
                format = value["--format=".len()..].to_string();
            }
            value if value.starts_with("--chunk-size=") => {
                chunk_size = parse_chunk_size(&value["--chunk-size=".len()..])?;
            }
            "-" => input_path = Some("-".to_string()),
            value if value.starts_with('-') => {
                return Err(format!("unknown option: {value}"));
            }
            value => input_path = Some(value.to_string()),
        }
    }

    if format != "ndjson" && format != "json" {
        return Err(format!(
            "unsupported format: {format} (expected ndjson or json)"
        ));
    }

    let input = read_input(input_path.as_deref())?;
    let frames = if whole {
        parse_tcp_stream(&input).frames
    } else {
        parse_in_chunks(&input, chunk_size)
    };

    let output = if format == "json" {
        frames_json(&frames)
    } else {
        frames_ndjson(&frames)
    };
    let stdout = std::io::stdout();
    let mut handle = stdout.lock();
    if !output.is_empty() {
        handle
            .write_all(output.as_bytes())
            .map_err(|error| format!("write stdout: {error}"))?;
        handle
            .write_all(b"\n")
            .map_err(|error| format!("write stdout: {error}"))?;
    }

    Ok(frames
        .iter()
        .filter(|frame| frame.report.error.is_some() || !frame.complete_frame)
        .count())
}

fn parse_chunk_size(value: &str) -> Result<usize, String> {
    let size = value
        .parse::<usize>()
        .map_err(|error| format!("invalid chunk size {value:?}: {error}"))?;
    if size == 0 {
        return Err("chunk size must be greater than zero".to_string());
    }
    Ok(size)
}

fn read_input(path: Option<&str>) -> Result<Vec<u8>, String> {
    match path {
        Some("-") | None => {
            let mut input = Vec::new();
            std::io::stdin()
                .read_to_end(&mut input)
                .map_err(|error| format!("read stdin: {error}"))?;
            Ok(input)
        }
        Some(path) => std::fs::read(path).map_err(|error| format!("read {path}: {error}")),
    }
}

fn parse_in_chunks(input: &[u8], chunk_size: usize) -> Vec<dns_stream::FrameReport> {
    let mut parser = DnsStream::new();
    let mut frames = Vec::new();
    for chunk in input.chunks(chunk_size) {
        frames.extend(parser.feed(chunk));
    }
    if let Some(trailing) = parser.finish() {
        frames.push(trailing);
    }
    frames
}
