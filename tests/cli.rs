use std::io::Write;
use std::process::{Command, Stdio};

fn card(keyword: &str, value: &str) -> Vec<u8> {
    let mut text = format!("{keyword:<8}= {value:<20}");
    text.truncate(80);
    let mut card = vec![b' '; 80];
    card[..text.len()].copy_from_slice(text.as_bytes());
    card
}

fn run_cli(args: &[&str], input: &[u8]) -> (i32, String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_fitshead"));
    command
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().expect("spawn fitshead");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(input)
        .expect("write stdin");
    drop(child.stdin.take());
    let output = child.wait_with_output().expect("wait fitshead");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn help_is_available() {
    let (code, stdout, stderr) = run_cli(&["--help"], b"");
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("USAGE:"));
    assert!(stdout.contains("--chunk-size"));
}

#[test]
fn valid_stdin_reports_boolean_json() {
    let input = card("SIMPLE", "T");
    let (code, stdout, stderr) = run_cli(&["--keep-exit-zero", "-"], &input);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("\"ok\":true"));
    assert!(stdout.contains("\"keyword\":\"SIMPLE\""));
    assert!(stdout.contains("\"value_type\":\"boolean\""));
    assert!(stdout.contains("\"value\":true"));
}

#[test]
fn bad_card_reports_position_exit_three_and_keeps_next_card() {
    let mut input = card("BADNUM", "12.3.4");
    input.extend(card("AFTERBAD", "42"));
    let (code, stdout, stderr) = run_cli(&["-"], &input);
    assert_eq!(code, 3, "stderr: {stderr}");
    assert!(stdout.contains("\"ok\":false"));
    assert!(stdout.contains("\"code\":\"bad_numeric\""));
    assert!(stdout.contains("\"card_index\":0"));
    assert!(stdout.contains("\"offset\":0"));
    assert!(stdout.contains("\"keyword\":\"AFTERBAD\""));
    assert!(stdout.contains("\"card_index\":1"));
    assert!(stdout.contains("\"value_type\":\"integer\""));
}

#[test]
fn ndjson_emits_one_card_per_line() {
    let input = card("SIMPLE", "T");
    let (code, stdout, stderr) = run_cli(&["--keep-exit-zero", "--ndjson", "-"], &input);
    assert_eq!(code, 0, "stderr: {stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2);
    assert!(!lines[0].contains("\"record\""));
    assert!(lines[0].contains("\"keyword\":\"SIMPLE\""));
    assert!(lines[1].contains("\"record\":\"summary\""));
    assert!(lines[1].contains("\"ok\":true"));
}
