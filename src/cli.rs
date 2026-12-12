//! Command-line interface for shard-safe attributable fraction auditing.

use crate::contract::parse_record;
use crate::engine::Auditor;
use crate::fastjson::{parse_flat_record, FastJsonError};
use crate::json_min::{parse as parse_json, JsonValue};
use crate::json_out::{pretty, stringify};
use std::fs;
use std::io::Read;
use std::time::Instant;

struct Options {
    command: String,
    inputs: Vec<String>,
    output: Option<String>,
    confidence: f64,
    compact: bool,
    records: u64,
    rounds: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            command: "estimate".to_owned(),
            inputs: Vec::new(),
            output: None,
            confidence: 0.95,
            compact: false,
            records: 1_200_000,
            rounds: 3,
        }
    }
}

pub fn run(argv: Vec<String>) -> i32 {
    match execute(argv) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("attributable-audit: {error}");
            2
        }
    }
}

fn execute(argv: Vec<String>) -> Result<(), String> {
    if argv.iter().any(|arg| arg == "--help" || arg == "-h") {
        print_help();
        return Ok(());
    }

    let mut options = Options::default();
    let mut index = 1_usize;
    if let Some(first) = argv.get(1) {
        if first == "estimate" || first == "bench" {
            options.command = first.clone();
            index = 2;
        }
    }

    while index < argv.len() {
        let argument = &argv[index];
        let (key, inline_value) = match argument.split_once('=') {
            Some((key, value)) => (key.to_owned(), Some(value.to_owned())),
            None => (argument.clone(), None),
        };
        let takes_value = matches!(
            key.as_str(),
            "--input" | "-i" | "--output" | "-o" | "--confidence" | "--records" | "--rounds"
        );
        let value = match inline_value {
            Some(value) => Some(value),
            None if takes_value => {
                index += 1;
                Some(
                    argv.get(index)
                        .cloned()
                        .ok_or_else(|| format!("missing value for {key}"))?,
                )
            }
            None => None,
        };

        match key.as_str() {
            "--input" | "-i" => options.inputs.push(required_value(&key, value)?),
            "--output" | "-o" => options.output = Some(required_value(&key, value)?),
            "--confidence" => {
                options.confidence = required_value(&key, value)?
                    .parse::<f64>()
                    .map_err(|_| format!("{key} must be numeric"))?;
                if !matches!(options.confidence, 0.90 | 0.95 | 0.99) {
                    return Err("--confidence currently supports 0.90, 0.95, and 0.99".into());
                }
            }
            "--records" => {
                options.records = required_value(&key, value)?
                    .parse::<u64>()
                    .map_err(|_| format!("{key} must be a positive integer"))?;
                if options.records == 0 {
                    return Err("--records must be positive".into());
                }
            }
            "--rounds" => {
                options.rounds = required_value(&key, value)?
                    .parse::<u32>()
                    .map_err(|_| format!("{key} must be a positive integer"))?;
                if options.rounds == 0 {
                    return Err("--rounds must be positive".into());
                }
            }
            "--compact" => options.compact = true,
            other if !other.starts_with('-') => options.inputs.push(other.to_owned()),
            other => return Err(format!("unknown option: {other}")),
        }
        index += 1;
    }

    if options.command == "bench" {
        return run_bench(&options);
    }
    run_estimate(&options)
}

fn required_value(key: &str, value: Option<String>) -> Result<String, String> {
    value.ok_or_else(|| format!("missing value for {key}"))
}

fn run_estimate(options: &Options) -> Result<(), String> {
    let mut auditor = Auditor::new();

    if options.inputs.is_empty() {
        let mut text = String::new();
        std::io::stdin()
            .read_to_string(&mut text)
            .map_err(|error| format!("read stdin: {error}"))?;
        process_source(&text, "<stdin>", &mut auditor)?;
    } else {
        for path in &options.inputs {
            let text = if path == "-" {
                let mut buffer = String::new();
                std::io::stdin()
                    .read_to_string(&mut buffer)
                    .map_err(|error| format!("read stdin: {error}"))?;
                buffer
            } else {
                fs::read_to_string(path).map_err(|error| format!("read {path}: {error}"))?
            };
            process_source(&text, path, &mut auditor)?;
        }
    }

    let report = auditor.report_json(options.confidence);
    let rendered = if options.compact {
        stringify(&report)
    } else {
        pretty(&report)
    };

    match &options.output {
        Some(path) => {
            fs::write(path, rendered + "\n").map_err(|error| format!("write {path}: {error}"))?;
        }
        None => println!("{rendered}"),
    }
    Ok(())
}

fn process_source(text: &str, source: &str, auditor: &mut Auditor) -> Result<u64, String> {
    let trimmed = text.trim_start();
    if trimmed.starts_with('[') {
        let value = parse_json(text).map_err(|error| format!("{source}: {error}"))?;
        let JsonValue::Array(records) = value else {
            return Err(format!("{source}: expected a JSON array of records"));
        };
        let record_count = records.len() as u64;
        for (index, value) in records.into_iter().enumerate() {
            let record =
                parse_record(index + 1, value).map_err(|error| format!("{source}: {error}"))?;
            auditor.add_record(record);
        }
        return Ok(record_count);
    }

    let mut count = 0_u64;
    for (line_index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let line_number = line_index + 1;
        let record = match parse_flat_record(line, line_number) {
            Ok(record) => record,
            Err(FastJsonError::Unsupported) => {
                let value =
                    parse_json(line).map_err(|error| format!("{source}:{line_number}: {error}"))?;
                parse_record(line_number, value).map_err(|error| format!("{source}:{error}"))?
            }
            Err(FastJsonError::Invalid(message)) => return Err(format!("{source}:{message}")),
        };
        auditor.add_record(record);
        count += 1;
    }
    Ok(count)
}

fn run_bench(options: &Options) -> Result<(), String> {
    let fixture = generate_bench_fixture(options.records);
    let mut rounds = Vec::with_capacity(options.rounds as usize);

    for round in 0..options.rounds {
        let mut auditor = Auditor::new();
        let started = Instant::now();
        let count = process_source(&fixture, "<bench-fixture>", &mut auditor)?;
        let elapsed = started.elapsed();
        let seconds = elapsed.as_secs_f64();
        let rps = count as f64 / seconds;
        rounds.push(JsonValue::Object(vec![
            ("round".into(), JsonValue::Number((round + 1) as f64)),
            ("records".into(), JsonValue::Number(count as f64)),
            ("elapsed_seconds".into(), JsonValue::Number(seconds)),
            ("records_per_second".into(), JsonValue::Number(rps)),
            (
                "unique_persons".into(),
                JsonValue::Number(auditor.unique_persons() as f64),
            ),
        ]));
    }

    let rates: Vec<f64> = rounds
        .iter()
        .filter_map(|value| value.get("records_per_second").and_then(JsonValue::as_f64))
        .collect();
    let mut sorted = rates.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = if sorted.is_empty() {
        0.0
    } else if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2]
    } else {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    };

    let report = JsonValue::Object(vec![
        (
            "bench".into(),
            JsonValue::String("attributable_audit_update".into()),
        ),
        ("records".into(), JsonValue::Number(options.records as f64)),
        ("rounds".into(), JsonValue::Array(rounds)),
        (
            "median_records_per_second".into(),
            JsonValue::Number(median),
        ),
        (
            "gate_records_per_second".into(),
            JsonValue::Number(1_200_000.0),
        ),
        ("passed".into(), JsonValue::Bool(median >= 1_200_000.0)),
        (
            "measurement_scope".into(),
            JsonValue::String(
                "JSONL parsing, identity/version checks, deduplication, and state updates".into(),
            ),
        ),
    ]);
    let rendered = pretty(&report);
    match &options.output {
        Some(path) => {
            fs::write(path, rendered + "\n").map_err(|error| format!("write {path}: {error}"))?
        }
        None => println!("{rendered}"),
    }
    Ok(())
}

fn generate_bench_fixture(records: u64) -> String {
    let mut text = String::with_capacity((records as usize) * 96);
    for index in 0..records {
        let person = if index % 10 == 0 {
            index % 1_080_000
        } else {
            index
        };
        let group = index % 8;
        let exposed = index & 1 == 1;
        let event = index % 13 == 0;
        text.push_str(&format!(
            "{{\"person_id\":\"p{person}\",\"group\":\"g{group}\",\"group_version\":1,\"exposed\":{exposed},\"event\":{event},\"version\":1}}\n"
        ));
    }
    text
}

fn print_help() {
    println!(
        "attributable-audit — shard-safe attributable fraction audit\n\
         \n\
         USAGE:\n\
           attributable-audit estimate [--input FILE]... [--output FILE] [--confidence 0.95] [--compact]\n\
           attributable-audit bench [--records 1200000] [--rounds 3] [--output FILE]\n\
         \n\
         Input is JSONL or a JSON array. Accepted identity fields include person_id,\n\
         individual_id, identity, user_id, and id. Group fields include group_id,\n\
         stratum, cohort, and event_group. Exposure and event values accept JSON\n\
         booleans, 0/1, and common true/false tokens. Missing groups are retained\n\
         as __missing_group__."
    );
}
