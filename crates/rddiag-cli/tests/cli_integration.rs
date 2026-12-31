use std::io::Write;
use std::process::{Command, Stdio};

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_rddiag")
}

#[test]
fn cli_help_and_invalid_command_exit_codes() {
    let help = Command::new(bin_path())
        .arg("--help")
        .output()
        .expect("run help");
    assert!(help.status.success());
    let stdout = String::from_utf8_lossy(&help.stdout);
    assert!(stdout.contains("rddensity"));

    let bad = Command::new(bin_path())
        .args(["bogus_cmd"])
        .stdin(Stdio::piped())
        .output()
        .expect("run bogus");
    assert!(!bad.status.success());
}

#[test]
fn cli_suite_runs_all_subcommands_via_stdin() {
    let payload = r#"{
        "rddensity": { "x": [-0.9,-0.8,-0.7,-0.6,-0.5,-0.4,-0.3,-0.25,-0.2,-0.15,-0.1,-0.05,-0.02,0.02,0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7,0.8,0.9], "cutoff": 0.0 },
        "mccrary": { "x": [-0.9,-0.8,-0.7,-0.6,-0.5,-0.4,-0.3,-0.25,-0.2,-0.15,-0.1,-0.05,-0.02,0.02,0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7,0.8,0.9], "cutoff": 0.0 },
        "rdpower": { "tau": 0.4, "se_rbc": 0.12, "alpha": 0.05 },
        "rdsampsi": { "tau": 0.4, "n_ref": 400, "se_ref": 0.18, "target_power": 0.8 },
        "rdrandinf": { "x": [-0.4,-0.3,-0.2,-0.1,0.1,0.2,0.3,0.4], "y": [1.0,1.1,0.9,1.0,2.1,2.2,2.0,2.3], "w_left": -0.5, "w_right": 0.5, "stat": "diffmeans" },
        "rdwinselect": { "x": [-0.4,-0.3,-0.2,-0.1,0.1,0.2,0.3,0.4], "covs": [[0.1,0.2,-0.1,0.0,0.05,-0.05,0.1,0.0]], "windows": [0.25, 0.45], "reps": 100 },
        "rdsensitivity": { "x": [-0.4,-0.3,-0.2,-0.1,0.1,0.2,0.3,0.4], "y": [1.0,1.1,0.9,1.0,2.1,2.2,2.0,2.3], "windows": [0.45], "gammas": [1.0, 2.0] }
    }"#;

    let mut child = Command::new(bin_path())
        .args(["suite", "--input", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn suite");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(payload.as_bytes())
        .expect("write payload");
    let out = child.wait_with_output().expect("wait suite");
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let txt = String::from_utf8_lossy(&out.stdout);
    assert!(txt.contains("\"rddensity\""));
    assert!(txt.contains("\"mccrary\""));
    assert!(txt.contains("\"rdpower\""));
    assert!(txt.contains("\"rdsampsi\""));
    assert!(txt.contains("\"rdrandinf\""));
    assert!(txt.contains("\"rdwinselect\""));
    assert!(txt.contains("\"rdsensitivity\""));
}
