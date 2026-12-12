use std::io::Write;
use std::process::{Command, Stdio};

fn run(input: &[u8]) -> (i32, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_blockstream-scan"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn CLI");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(input)
        .expect("write input");
    let output = child.wait_with_output().expect("wait for CLI");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8(output.stdout).expect("UTF-8 output"),
    )
}

#[test]
fn cli_reports_empty_blocks_and_end() {
    let mut input = vec![0u8; 80];
    input.push(0);
    let (status, output) = run(&input);
    assert_eq!(status, 0);
    assert!(output.contains("\"type\":\"block_end\""));
    assert!(output.contains("\"empty\":true"));
    assert!(output.contains("\"type\":\"end\""));
}

#[test]
fn cli_emits_bad_offset_and_exit_2() {
    let mut input = vec![0u8; 80];
    input.extend_from_slice(&[1, 1, 0, 0, 0, 0, 0]);
    let (status, output) = run(&input);
    assert_eq!(status, 2);
    assert!(output.contains("\"kind\":\"empty_inputs\""));
    assert!(output.contains("\"first_bad_offset\":85"));
}
