//! Heuristic imitation warm-start for mission PPO.
//!
//! From-scratch PPO on the 32-channel mission adapter spends its first many
//! thousands of steps learning not to crash, and never reaches the pickup.
//! A short supervised warm-start on heuristic demonstrations must be visible
//! in the CLI output and must be reflected in the saved expert card's step
//! count, so a checkpoint cannot claim to be trained when it was only cloned.

use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rl_agent")
}

fn mission_config() -> String {
    if std::path::Path::new("m_sweep_mini.toml").exists() {
        "m_sweep_mini.toml".into()
    } else {
        "../m_sweep_mini.toml".into()
    }
}

#[test]
fn imitation_warm_start_is_used_and_recorded() {
    let dir = std::env::temp_dir().join("rl_agent_imitation_cli");
    let _ = std::fs::remove_dir_all(&dir);
    let dir_s = dir.to_str().expect("utf-8 temp dir").to_string();

    let out = Command::new(bin())
        .args([
            "--mode",
            "train",
            "--mission",
            "mission",
            "--algo",
            "ppo",
            "--backend",
            "cpu",
            "--iterations",
            "1",
            "--rollout",
            "256",
            "--env-max-steps",
            "4500",
            "--imitate-episodes",
            "1",
            "--seed",
            "42",
            "--telemetry",
            "off",
            "--save-every",
            "1",
            "--config",
        ])
        .arg(mission_config())
        .arg("--checkpoint")
        .arg(&dir_s)
        .output()
        .expect("run rl_agent");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "imitation training failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("[rl_agent] imitation"),
        "imitation warm-start must be reported, got:\n{stdout}"
    );

    let expert: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("expert.json")).expect("expert.json"),
    )
    .expect("valid expert.json");
    let trained = expert["trained_steps"].as_u64().expect("trained_steps");
    assert!(
        trained >= 256,
        "expert card must count real PPO steps, got {trained}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
