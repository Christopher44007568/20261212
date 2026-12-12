mod common;

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use common::{tcp_frame, DnsBuilder};

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_dns-stream"))
}

fn temp_path(name: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!("dns-stream-cli-{}-{name}", std::process::id()));
    path
}

#[test]
fn help_lists_usage() {
    let output = binary().arg("--help").output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("dns-stream"));
    assert!(stdout.contains("--chunk-size"));
}

#[test]
fn valid_stream_emits_ndjson_and_zero_exit() {
    let mut builder = DnsBuilder::new(1, 0x8180);
    let question = DnsBuilder::encode_name(&["cli", "example", "com"]);
    builder.add_question(&question, 1, 1);
    builder.add_record(1, &DnsBuilder::pointer(12), 1, 1, 10, &[1, 2, 3, 4]);
    let path = temp_path("valid.bin");
    fs::write(&path, tcp_frame(&builder.finish())).unwrap();

    let output = binary()
        .args(["--format", "ndjson", "--chunk-size", "1"])
        .arg(&path)
        .output()
        .unwrap();
    let _ = fs::remove_file(path);

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("\"status\":\"ok\""));
    assert!(stdout.contains("\"name\":\"cli.example.com\""));
    assert!(stdout.contains(
        "\"pointer_path\":[{\"offset\":33,\"target\":12,\"absolute_offset\":35,\"absolute_target\":14}]"
    ));
    assert!(stdout.contains("\"raw_range\":[35,51]"));
}

#[test]
fn bad_cycle_emits_report_and_exit_code_three() {
    let mut builder = DnsBuilder::new(2, 0x8180);
    builder.add_record(1, &[0xc0, 0x0e, 0xc0, 0x0c], 1, 1, 0, &[]);
    let path = temp_path("cycle.bin");
    fs::write(&path, tcp_frame(&builder.finish())).unwrap();

    let output = binary()
        .args(["--format", "json", "--chunk-size", "7"])
        .arg(&path)
        .output()
        .unwrap();
    let _ = fs::remove_file(path);

    assert_eq!(output.status.code(), Some(3));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("\"code\":\"pointer_cycle\""));
    assert!(stdout.contains("\"first_bad_offset\":16"));
}
