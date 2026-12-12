use std::env;
use std::fs::File;
use std::io::{self, Read};
use std::process::ExitCode;

use fitshead::{error_to_json, record_to_json, report_to_json, HeaderParser};

const HELP: &str = "\
fitshead — streaming FITS header card parser

USAGE:
  fitshead [OPTIONS] [INPUT]
  fitshead --help

INPUT:
  PATH             FITS header card bytes; '-' or omitted reads stdin.

OPTIONS:
  --chunk-size N   Read/chunk size in bytes; suffixes K, M, G are accepted
                   (default: 65536). The parser also accepts every byte split.
  --ndjson         Print one JSON object per card, then one summary object.
  --stats          Print parser retained-state statistics to stderr.
  --keep-exit-zero Always exit 0, even when recovered bad cards are reported.
  -h, --help       Show this help.

EXIT CODES:
  0  Header parsed without diagnostics.
  3  Parsing completed but one or more bad/truncated cards were recovered.
  1  I/O or command-line error.
";

fn parse_size(value: &str) -> Result<usize, String> {
    let bytes = value.as_bytes();
    let (number, multiplier) = match bytes.last() {
        Some(b'K' | b'k') => (&value[..value.len() - 1], 1024usize),
        Some(b'M' | b'm') => (&value[..value.len() - 1], 1024 * 1024),
        Some(b'G' | b'g') => (&value[..value.len() - 1], 1024 * 1024 * 1024),
        _ => (value, 1),
    };
    let value = number
        .parse::<usize>()
        .map_err(|error| format!("invalid chunk size number: {error}"))?;
    value
        .checked_mul(multiplier)
        .ok_or_else(|| "chunk size overflow".to_owned())
}

fn read_header(reader: &mut dyn Read, chunk_size: usize) -> fitshead::HeaderReport {
    let mut parser = HeaderParser::new();
    let mut cards = Vec::new();
    let mut buffer = vec![0u8; chunk_size.max(80)];
    loop {
        let read = reader.read(&mut buffer).expect("reading input failed");
        if read == 0 {
            break;
        }
        parser.push_into(&buffer[..read], &mut cards);
    }
    parser.finish(cards)
}

fn run() -> Result<ExitCode, String> {
    let args: Vec<String> = env::args().collect();
    let mut input: Option<String> = None;
    let mut chunk_size = 64 * 1024;
    let mut ndjson = false;
    let mut stats = false;
    let mut bad_exit = true;

    let mut index = 1;
    while index < args.len() {
        let arg = &args[index];
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(ExitCode::from(0));
            }
            "--ndjson" => ndjson = true,
            "--stats" => stats = true,
            "--keep-exit-zero" => bad_exit = false,
            "--chunk-size" => {
                index += 1;
                let value = args.get(index).ok_or("--chunk-size requires a value")?;
                chunk_size = parse_size(value)?;
            }
            value if value.starts_with("--chunk-size=") => {
                chunk_size = parse_size(&value["--chunk-size=".len()..])?;
            }
            "-" => input = Some("-".to_owned()),
            value if value.starts_with('-') => return Err(format!("unknown option: {value}")),
            path => {
                if input.is_some() {
                    return Err("more than one input path was provided".to_owned());
                }
                input = Some(path.to_owned());
            }
        }
        index += 1;
    }

    let report = match input.as_deref() {
        Some("-") | None => read_header(&mut io::stdin().lock(), chunk_size),
        Some(path) => {
            let file = File::open(path).map_err(|error| format!("cannot open {path}: {error}"))?;
            read_header(&mut &file, chunk_size)
        }
    };

    if stats {
        eprintln!(
            "{{\"bytes_seen\":{},\"complete_cards\":{},\"peak_retained_bytes\":{},\"diagnostics\":{}}}",
            report.stats.bytes_seen,
            report.stats.complete_cards,
            report.stats.peak_retained_bytes,
            report.stats.diagnostic_count
        );
    }

    if ndjson {
        for card in &report.cards {
            println!("{}", record_to_json(card, true));
        }
        println!(
            "{{\"record\":\"summary\",\"ok\":{},\"first_bad_card\":{}}}",
            report.ok,
            error_to_json(report.first_bad_card.as_ref())
        );
    } else {
        println!("{}", report_to_json(&report, true));
    }

    if !report.ok && bad_exit {
        return Ok(ExitCode::from(3));
    }
    Ok(ExitCode::from(0))
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(message) => {
            eprintln!("fitshead: {message}");
            ExitCode::from(1)
        }
    }
}
