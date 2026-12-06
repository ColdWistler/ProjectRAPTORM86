//! End-to-end check that `--mode train --mission mission` trains on the
//! 35-channel mission adapter instead of the 19-channel avionics environment.
//!
//! The bug this guards: the CLI built a 35-channel network (because
//! `--mission mission` raised `ncfg.obs_dim`) but still handed the trainer an
//! `AvionicsEnv`, so the first normalizer update panicked with an
//! observation-width mismatch.

use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rl_agent")
}
/// Config path resolved relative to the crate dir: cargo runs integration
/// tests with `rl_agent/` as the working directory, while the CLI's mission
/// default (`m_sweep_mini.toml`) assumes the repository root.
fn mission_config() -> String {
    if std::path::Path::new("m_sweep_mini.toml").exists() {
        "m_sweep_mini.toml".into()
    } else {
        "../m_sweep_mini.toml".into()
    }
}

#[test]
fn mission_training_run_completes_and_writes_a_32_channel_checkpoint() {
    let dir = std::env::temp_dir().join(format!("raptor-mission-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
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
            "64",
            "--env-max-steps",
            "64",
            "--seed",
            "42",
            "--telemetry",
            "off",
            "--config",
        ])
        .arg(mission_config())
        .arg("--checkpoint")
        .arg(&dir)
        .output()
        .expect("run rl_agent");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        !stderr.contains("observation dimension mismatch"),
        "stderr:\n{stderr}"
    );
    assert!(stdout.contains("training complete"), "stdout:\n{stdout}");
    let net: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("net.json")).unwrap()).unwrap();
    assert_eq!(net["obs_dim"], rl_agent::contracts::MISSION_OBS_DIM as u64);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mission_training_telemetry_records_capture_counters() {
    let dir = std::env::temp_dir().join(format!("raptor-mission-telemetry-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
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
            "64",
            "--env-max-steps",
            "64",
            "--seed",
            "42",
            "--telemetry",
            "on",
            "--run-dir",
        ])
        .arg(&dir)
        .arg("--checkpoint")
        .arg(&dir)
        .arg("--config")
        .arg(mission_config())
        .output()
        .expect("run rl_agent");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");

    // The writer puts metrics in `<run-dir>/<run-id>/metrics.jsonl`.
    let mut metrics_path = None;
    for entry in std::fs::read_dir(&dir).expect("run dir") {
        let path = entry.expect("entry").path();
        if path.is_dir() && path.join("metrics.jsonl").exists() {
            metrics_path = Some(path.join("metrics.jsonl"));
            break;
        }
    }
    let metrics_path = metrics_path.expect("mission run must write metrics.jsonl");
    let text = std::fs::read_to_string(&metrics_path).expect("read metrics.jsonl");
    let line: serde_json::Value =
        serde_json::from_str(text.lines().next().expect("at least one record")).expect("json line");

    for key in [
        "mission_captures",
        "mission_returns",
        "mission_successes",
        "mean_phase_steps",
    ] {
        assert!(
            line.get(key).is_some(),
            "mission record is missing `{key}`: {line}"
        );
    }
    assert_eq!(
        line["mean_phase_steps"].as_array().map(Vec::len),
        Some(3),
        "mean_phase_steps must cover outbound/capture/return: {line}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mission_training_streams_v3_frames_with_mission_geometry() {
    let dir = std::env::temp_dir().join(format!("raptor-mission-stream-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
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
            "128",
            "--env-max-steps",
            "64",
            "--seed",
            "42",
            "--telemetry",
            "on",
            "--stream",
            "on",
            "--run-dir",
        ])
        .arg(&dir)
        .arg("--checkpoint")
        .arg(&dir)
        .arg("--config")
        .arg(mission_config())
        .output()
        .expect("run rl_agent");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");

    // The trainer writes stream artifacts into `<run-dir>/<run-id>/`.
    let mut run_dir = None;
    for entry in std::fs::read_dir(&dir).expect("run dir") {
        let path = entry.expect("entry").path();
        if path.is_dir() && path.join("frames.bin").exists() {
            run_dir = Some(path);
            break;
        }
    }
    let run_dir = run_dir.expect("mission run must stream frames.bin");

    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(run_dir.join("stream.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["schema"], "rl_agent.stream.v3");
    assert_eq!(manifest["frame_bytes"], 160);
    // v3 adds the observation sidecar; its manifest keys must describe the
    // mission-width observations the policy actually consumed.
    assert_eq!(
        manifest["obs_dim"],
        rl_agent::contracts::MISSION_OBS_DIM as u64
    );
    assert_eq!(
        manifest["obs_bytes_per_frame"],
        rl_agent::stream::OBS_BYTES as u64
    );

    let obs_head_bytes =
        std::fs::read(run_dir.join("obs_head.bin")).expect("observation sidecar head");
    let obs_head = u64::from_le_bytes(obs_head_bytes[..8].try_into().unwrap());
    assert!(obs_head > 0, "mission run wrote no observation records");
    assert!(
        run_dir.join("obs.bin").exists(),
        "mission run must write obs.bin"
    );

    let head_bytes = std::fs::read(run_dir.join("stream_head.bin")).expect("stream head");
    let head = u64::from_le_bytes(head_bytes[..8].try_into().unwrap());
    assert!(head > 0, "mission run wrote no frames");

    let episodes: Vec<_> = std::fs::read_dir(run_dir.join("episodes"))
        .expect("episodes dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "f32"))
        .collect();
    let episode = episodes
        .iter()
        .min()
        .expect("at least one finished episode");

    let bytes = std::fs::read(episode).expect("read episode");
    assert!(bytes.len() >= 160, "episode file is shorter than one frame");
    let phase = u32::from_ne_bytes(bytes[152..156].try_into().unwrap());
    let flags = u32::from_ne_bytes(bytes[156..160].try_into().unwrap());
    let target_north = f32::from_ne_bytes(bytes[132..136].try_into().unwrap());
    let target_east = f32::from_ne_bytes(bytes[136..140].try_into().unwrap());

    assert_ne!(phase, u32::MAX, "mission frame lost its phase");
    assert_ne!(flags & 1, 0, "mission frame lost its has-mission flag");
    assert!(
        target_north != 0.0 || target_east != 0.0,
        "mission frame has no pickup geometry"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
