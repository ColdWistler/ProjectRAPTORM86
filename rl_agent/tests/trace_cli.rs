//! End-to-end: a CLI training run writes telemetry v2 trace/conformance keys,
//! and `--no-trace` writes a v1-shaped record.

use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rl_agent")
}

fn config_path() -> String {
    if std::path::Path::new("aircraft.toml").exists() {
        "aircraft.toml".into()
    } else {
        "../aircraft.toml".into()
    }
}

fn run_dir(tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("raptor-trace-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

fn find_run_dir(root: &std::path::Path) -> std::path::PathBuf {
    for entry in std::fs::read_dir(root).expect("run root") {
        let path = entry.expect("entry").path();
        if path.is_dir() && path.join("metrics.jsonl").exists() {
            return path;
        }
    }
    panic!("no run dir under {}", root.display());
}

#[test]
fn training_run_emits_trace_and_conformance() {
    let root = run_dir("on");
    let guidelines = root.join("guidelines.toml");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(
        &guidelines,
        r#"
[[rule]]
id = "always-fire"
severity = "warning"
description = "Always fire for testing"
all = [{ metric = "airspeed", op = "greater", value = 0.0 }]
"#,
    )
    .unwrap();

    let out = Command::new(bin())
        .args([
            "--mode",
            "train",
            "--algo",
            "ppo",
            "--backend",
            "cpu",
            "--iterations",
            "1",
            "--rollout",
            "32",
            "--env-max-steps",
            "32",
            "--seed",
            "42",
            "--telemetry",
            "on",
            "--stream",
            "off",
            "--trace-samples",
            "3",
            "--trace-top-k",
            "3",
            "--run-dir",
        ])
        .arg(&root)
        .arg("--checkpoint")
        .arg(root.join("ckpt"))
        .arg("--guidelines")
        .arg(&guidelines)
        .arg("--config")
        .arg(config_path())
        .output()
        .expect("run rl_agent");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");

    let dir = find_run_dir(&root);
    let text = std::fs::read_to_string(dir.join("metrics.jsonl")).unwrap();
    let line: serde_json::Value =
        serde_json::from_str(text.lines().next().expect("record")).unwrap();

    let trace = line.get("decision_trace").expect("decision_trace present");
    assert!(trace["sample_steps"].as_array().map(Vec::len).unwrap_or(0) <= 3);
    assert_eq!(
        trace["sample_steps"].as_array().map(Vec::len),
        trace["topk_features"].as_array().map(Vec::len)
    );
    assert!(line.get("conformance").is_some(), "conformance present");
    let violations = line["conformance"]["violations_per_rule"]
        .as_array()
        .expect("per-rule");
    assert!(
        violations.iter().any(|v| v[0] == "always-fire"),
        "{violations:?}"
    );
    // The rule catalog carries what the rule actually asks for, so a viewer
    // can explain a violation without the trainer's guidelines file.
    let rules = line["conformance"]["rules"]
        .as_array()
        .expect("rule catalog");
    let rule = rules
        .iter()
        .find(|r| r["id"] == "always-fire")
        .expect("catalog");
    assert_eq!(rule["description"], "Always fire for testing");
    assert_eq!(rule["severity"], "warning");

    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("run.json")).unwrap()).unwrap();
    assert_eq!(
        manifest["feature_names"].as_array().map(Vec::len),
        Some(rl_agent::AVIONICS_OBS_DIM),
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn no_trace_run_omits_the_v2_keys() {
    let root = run_dir("off");
    std::fs::create_dir_all(&root).unwrap();

    let out = Command::new(bin())
        .args([
            "--mode",
            "train",
            "--algo",
            "ppo",
            "--backend",
            "cpu",
            "--iterations",
            "1",
            "--rollout",
            "32",
            "--env-max-steps",
            "32",
            "--seed",
            "42",
            "--telemetry",
            "on",
            "--stream",
            "off",
            "--no-trace",
            "--guidelines",
            "",
            "--run-dir",
        ])
        .arg(&root)
        .arg("--checkpoint")
        .arg(root.join("ckpt"))
        .arg("--config")
        .arg(config_path())
        .output()
        .expect("run rl_agent");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");

    let dir = find_run_dir(&root);
    let text = std::fs::read_to_string(dir.join("metrics.jsonl")).unwrap();
    let line: serde_json::Value =
        serde_json::from_str(text.lines().next().expect("record")).unwrap();
    assert!(line.get("decision_trace").is_none(), "{line}");
    assert!(line.get("conformance").is_none(), "{line}");

    let _ = std::fs::remove_dir_all(&root);
}
