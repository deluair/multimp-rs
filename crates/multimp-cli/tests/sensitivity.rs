use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn reference_switch_grid() {
    let mut data = String::new();
    for i in 0..80 {
        let group = if i < 40 { "0," } else { "1,1" };
        let endpoint = if i % 4 == 0 {
            ".".to_string()
        } else {
            (i % 9).to_string()
        };
        data.push_str(&format!("{group},{},{endpoint}\n", i % 5));
    }
    for strategy in ["cr", "j2r", "cir"] {
        let mut proc = Command::new(env!("CARGO_BIN_EXE_multimp-cli"))
            .args(["mnar", "20", "42", "10", "2", strategy, "0:0,0:2,1:0,0:0"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        proc.stdin
            .take()
            .unwrap()
            .write_all(data.as_bytes())
            .unwrap();
        let result = proc.wait_with_output().unwrap();
        assert!(result.status.success());
        let csv = String::from_utf8(result.stdout).unwrap();
        let values: Vec<f64> = csv
            .lines()
            .skip(1)
            .map(|s| s.split(',').nth(2).unwrap().parse().unwrap())
            .collect();
        assert_eq!(values[0], values[3]);
        assert!((values[1] - values[0] - 0.5).abs() < 1e-12);
        assert!((values[2] - values[0] + 0.25).abs() < 1e-12);
    }
}
